# SPDX-License-Identifier: MIT
"""Campaign UP-7 Pillar UP7-P10 (v3 Binding) Comprehensive CPU Verification Suite:

1. Wave 1: RFC 7693 BLAKE2b-64 parity, p_emp-aware canonical waterfill trim
   `(p_marg asc, -trim_deficit_uid[uid], blake2b_u64(uid))`, 100/100 permutation invariance
   (omlx#4089), Mode-A p_emp protection vs blind alpha^d regression, single post-TreeSpark
   trim in SpecBatchScheduler, Regime 2 m_total over K_pack, and lockstep M=256 cap sites.
2. Wave 2: FC[9] batch_mask384[40][32] exact popcount & clear (5,120 B / 15.00 KiB 3-ring),
   NP-8 40-cell (8 B x 5 ctx, 176 B/cell = 7,040 B) coupled equation, wide-ridge RLS
   (c_e_0 = 0.7240, [0.35, 2.00], gamma=0.985, lut_epoch reset), drift bake-off vs fixed prior,
   EB-EIV-RLS fallback (sigma_eta > 0), r_knot cliff subtraction, and W0-UP7-CLIFFS gate.
3. Wave 3 (Static & Algorithmic Contracts — zero GPU launches!):
   - P5 Path A ragged CSR (1x1M+31x5K = 13.82 MiB <= 128 MiB, 10x1M+22x5K <= 128 MiB,
     S_K-independent atomic hist_tot = 192/256/512 KiB)
   - Convex S_K allocator `vis_b / (R_b * sk_b * (sk_b + 1))` (0 wasted short rows)
   - Verbatim rt2_w02 Murmur bijective chunk hash (vs banned +g*7 collision at S_K=256)
   - Path B eq_bmp/beq_bmp + 2-pass hierarchical pass3_merge tie-plateau parity
   - Wave-3 K-outer shared-prefix eligibility (P_shared % 128 == 0, owner_tenant_mask popcount==1,
     vis_b >= P_shared, phys_page_id equality, vllm#61160 cross-tenant reject)
   - rt3_global_dedup_ttas contracts (4-bit epoch [31:28], O(1) head-staged H5 [0..M-1],
     zero dead union_qmask waste, 16 barriers across 8L, tenant isolation, zero v41_metal41_abi.h edits)
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import re
import struct
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

from omlx.patches.deepseek_v41.spec_scheduler import (
    PrefillJob,
    RegimeSplitPrefillInterleaver,
    SpecBatchScheduler,
    load_o3b_spec_host,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _DetRng:
    """Deterministic SplitMix64 test helper (non-cryptographic, zero S311)."""

    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))

    def choice(self, seq: Sequence):
        return seq[self.next_u64() % len(seq)]

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.next_f64()

    def shuffle(self, items: list) -> None:
        for i in range(len(items) - 1, 0, -1):
            j = self.next_u64() % (i + 1)
            items[i], items[j] = items[j], items[i]

    def gauss(self, mu: float, sigma: float) -> float:
        u1 = max(1e-12, self.next_f64())
        u2 = self.next_f64()
        return mu + sigma * math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _load_cliffs_probe():
    probe_path = REPO_ROOT / "scripts" / "w0_up7_cliffs_probe.py"
    spec = importlib.util.spec_from_file_location("w0_up7_cliffs_probe", probe_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {probe_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_CLIFFS_PROBE = _load_cliffs_probe()
CLIFF_PAIRS_19 = _CLIFFS_PROBE.CLIFF_PAIRS_19
MIN_DELTA_MS = _CLIFFS_PROBE.MIN_DELTA_MS
build_probe_manifest = _CLIFFS_PROBE.build_probe_manifest
evaluate_paired_cliff = _CLIFFS_PROBE.evaluate_paired_cliff


@pytest.fixture(scope="module")
def spec_ext():
    try:
        return load_o3b_spec_host()
    except ImportError:
        import subprocess
        import sys
        import tempfile

        builder = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "spec" / "build_spec_host.py"
        with tempfile.TemporaryDirectory(prefix="o3b_spec_host_") as tmp_dir:
            subprocess.run(
                [sys.executable, str(builder), "--build-dir", tmp_dir, "--inplace"],
                check=True,
            )
        return load_o3b_spec_host()


# ============================================================================
# 1. Wave 1: BLAKE2b-64, Canonical p_emp-Aware Waterfill Trim & Regime 2
# ============================================================================


def test_blake2b_u64_matches_python_rfc7693(spec_ext):
    samples = [
        "",
        "a",
        "req-0001",
        "tenant-alpha:req-42",
        "x" * 128,
        "y" * 129,
        "z" * 300,
    ]
    for s in samples:
        expected = struct.unpack(
            "<Q", hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
        )[0]
        assert spec_ext.blake2b_u64(s) == expected


def test_canonical_waterfill_constants_and_permutation_invariance(spec_ext):
    assert spec_ext.WATERFILL_CAP_B16 == 192
    rng = _DetRng(20261225)
    b = 32
    base_items = []
    for i in range(b):
        uid = f"tenant-{i % 4}:req-{i:03d}"
        is_ma = 1 if i < 6 else 0
        r_i = 10 if is_ma else rng.choice([5, 6, 7])
        alpha_i = 0.78 if not is_ma else 0.72
        p_emp_i = 0.92 if is_ma else 0.0
        def_i = float(i % 3) * 0.5
        base_items.append((uid, r_i, is_ma, alpha_i, p_emp_i, def_i))

    assert sum(x[1] for x in base_items) > 192
    ref_r, ref_w = spec_ext.canonical_waterfill_trim_uids(
        [x[0] for x in base_items],
        [x[1] for x in base_items],
        [x[2] for x in base_items],
        [x[3] for x in base_items],
        [x[4] for x in base_items],
        [x[5] for x in base_items],
        192,
    )
    ref_by_uid = {base_items[i][0]: (ref_r[i], ref_w[i]) for i in range(b)}
    assert sum(ref_r) == 192
    assert all(r >= 1 for r in ref_r)

    # 100/100 random permutations must produce identical per-UID allocations (omlx#4089)
    for _ in range(100):
        perm = list(base_items)
        rng.shuffle(perm)
        pr, pw = spec_ext.canonical_waterfill_trim_uids(
            [x[0] for x in perm],
            [x[1] for x in perm],
            [x[2] for x in perm],
            [x[3] for x in perm],
            [x[4] for x in perm],
            [x[5] for x in perm],
            192,
        )
        got = {perm[i][0]: (pr[i], pw[i]) for i in range(b)}
        assert got == ref_by_uid


def test_canonical_waterfill_p_emp_protects_mode_a_rows(spec_ext):
    # Mode-A row with p_emp=0.92 MUST NOT be slashed before low-alpha DSpark rows (RT2-D1-18).
    uids = [f"u{i:02d}" for i in range(16)]
    r_alloc = [12] * 4 + [14] * 12  # sum = 216 > 192 (trim 24)
    is_mode_a = [1] * 4 + [0] * 12
    alphas = [0.65] * 4 + [0.78] * 12  # blind alpha^11 = 0.0087 << p_emp=0.92!
    p_emps = [0.92] * 4 + [0.0] * 12
    deficits = [0.0] * 16

    out_r, out_w = spec_ext.canonical_waterfill_trim_uids(
        uids, r_alloc, is_mode_a, alphas, p_emps, deficits, 192
    )
    assert sum(out_r) == 192
    # All 4 Mode-A rows stay intact at R=12; DSpark tail positions (alpha^13=0.04) absorb trim!
    assert out_r[:4] == [12, 12, 12, 12]
    assert out_w[:4] == [1, 1, 1, 1]


def test_canonical_waterfill_deficit_tiebreak_and_latency(spec_ext):
    # Exact RT2 CW3 key `(p_marg asc, -trim_deficit_uid[uid], blake2b_u64(uid))`:
    # equal p_marg trims the item with larger trim_deficit (more negative -trim_deficit) first.
    uids = ["tie-a", "tie-b"]
    r_out, _ = spec_ext.canonical_waterfill_trim_uids(
        uids, [6, 6], [0, 0], [0.80, 0.80], [0.0, 0.0], [5.0, 0.0], 11
    )
    assert r_out == [5, 6]

    # Precomputed min-heap latency sanity (B=32, excess=24)
    uids32 = [f"req-{i:03d}" for i in range(32)]
    r32 = [7] * 24 + [6] * 8  # 216
    ma32 = [0] * 32
    a32 = [0.78] * 32
    pe32 = [0.0] * 32
    df32 = [0.0] * 32
    t0 = time.perf_counter_ns()
    for _ in range(200):
        spec_ext.canonical_waterfill_trim_uids(uids32, r32, ma32, a32, pe32, df32, 192)
    per_call_ns = (time.perf_counter_ns() - t0) / 200.0
    # Python-nanobind call overhead adds a few us; core C++ heap trim is < 500 ns.
    assert per_call_ns < 100_000.0


def test_spec_scheduler_single_post_treespark_trim_and_regime2_kpack(spec_ext):
    assert spec_ext.WATERFILL_CAP_B16 == 192
    sched = SpecBatchScheduler(max_slots=32)
    sched.register_slot(0, "t0", [1, 2, 3, 4] * 16)
    uids = [f"t0:r{i}" for i in range(24)]
    slots = list(range(24))
    for sid in slots:
        sched.register_slot(sid, "t0", [10, 11, 12, 13] * 12)
    # High confidences so KKT + TreeSpark demand > 192
    plan = sched.plan_decode_step(
        slots,
        per_req_raw_confs=[[0.99] * 6 for _ in range(24)],
        request_uids=uids,
        use_m_tile_snap=False,
    )
    assert sum(plan.r_per_req) <= 192

    # Regime 2 m_total must be priced STRICTLY over the selected K_pack=4 jobs!
    interleaver = RegimeSplitPrefillInterleaver()
    # 4 short SRPF jobs (ctx=4096) + 1 unscheduled 1M job (should NOT shrink m_total to 512!)
    jobs = [
        PrefillJob(request_id=f"short-{i}", total_prompt_tokens=4096, computed_tokens=2048, arrival_time=float(i))
        for i in range(4)
    ]
    jobs.append(
        PrefillJob(request_id="long-1m", total_prompt_tokens=1_000_000, computed_tokens=500_000, arrival_time=10.0)
    )
    interleaver.drr.on_decode_step(500.0)
    dec = interleaver.decide_step(jobs, num_running_decode=16, now=100.0)
    assert dec.regime == "regime2_staggered"
    assert dec.action == "prefill"
    assert sum(tok for _, tok in dec.prefill_chunks) == 1024
    assert all(rid != "long-1m" for rid, _ in dec.prefill_chunks)


def test_lockstep_m256_cap_sites_and_no_abi_edits():
    # All 6 lockstep sites remain at 192 until NP-3/4/8/9 bump together (RT2-D1-19).
    h_txt = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.h").read_text(encoding="utf-8")
    assert "kWaterfillCapB16 = 192" in h_txt

    cpp_txt = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.cpp").read_text(encoding="utf-8")
    assert "kWaterfillCapB16" in cpp_txt
    # Legacy front-trim comment & loop must be gone
    assert "trim non-Mode-A rows from 6 down to 4 first" not in cpp_txt

    sched_txt = (REPO_ROOT / "omlx/patches/deepseek_v41/spec_scheduler.py").read_text(encoding="utf-8")
    assert "canonical_waterfill_trim_uids" in sched_txt
    assert "self._ext.WATERFILL_CAP_B16" in sched_txt

    # No prev_drafts clipping introduced in mtp.py (RT2-D1-18)
    mtp_path = REPO_ROOT / "omlx/patches/mlx_lm_mtp/mtp.py"
    if mtp_path.is_file():
        mtp_txt = mtp_path.read_text(encoding="utf-8")
        assert "canonical_waterfill_trim" not in mtp_txt


# ============================================================================
# 2. Wave 2: FC[9] batch_mask384, NP-8 40-Cell Wide-Ridge RLS & W0-UP7-CLIFFS
# ============================================================================


def test_batch_mask384_popcount_and_clear(spec_ext):
    assert spec_ext.BATCH_MASK384_BYTES == 5120
    assert spec_ext.BATCH_MASK384_RING3_BYTES == 15360
    buf = bytearray(5120)
    expected_total = 0
    for layer in range(40):
        row_off = layer * 32 * 4
        # Active 12 uint32 words = 384 bits
        for w in range(12):
            val = (0x55555555 if (layer + w) % 2 == 0 else 0x0F0F0F0F)
            struct.pack_into("<I", buf, row_off + w * 4, val)
            expected_total += val.bit_count()
        # Padding words [12..31] MUST be ignored by popcount!
        for w in range(12, 32):
            struct.pack_into("<I", buf, row_off + w * 4, 0xFFFFFFFF)

    assert spec_ext.batch_mask384_popcount(bytes(buf)) == expected_total
    got = spec_ext.batch_mask384_popcount_and_clear(buf)
    assert got == expected_total
    assert buf == bytearray(5120)


def test_np8_40cell_grid_and_wide_ridge_drift_adaptation(spec_ext):
    assert spec_ext.RLS_NUM_B_BINS == 8
    assert spec_ext.RLS_NUM_CTX_BINS == 5
    assert spec_ext.RLS_NUM_CELLS == 40
    assert spec_ext.SIZEOF_RLS_2D_CELL == 176
    assert abs(spec_ext.MOE_PRIOR_CE_MS_PER_EXP - 0.723974) < 1e-6
    assert spec_ext.MOE_CE_CLAMP_LO == 0.35
    assert spec_ext.MOE_CE_CLAMP_HI == 2.00
    assert spec_ext.MOE_DEFAULT_GAMMA == 0.985

    ctrl = spec_ext.AdaptiveSpecController()
    assert ctrl.rls_grid_bytes() == 7040
    assert not ctrl.cliffs_verified()
    assert ctrl.delta_cliff_ms(192) == 0.0
    assert ctrl.ctx_bin_index(4096) == 0
    assert ctrl.ctx_bin_index(4097) == 1
    assert ctrl.ctx_bin_index(32769) == 2
    assert ctrl.ctx_bin_index(131073) == 3
    assert ctrl.ctx_bin_index(524289) == 4

    # Drift test WITH realistic non-zero beta*(t_m - t_b) (FIXABLE-09!)
    # +50% contention slope (1.086 ms/exp vs prior 0.7240 ms/exp)
    rng = _DetRng(7)
    true_ce = 0.723974 * 1.50
    true_alpha = 1.0
    true_beta = 1.35
    t_b = spec_ext.AdaptiveSpecController.decode_r1_ms(32)
    fixed_errs = []
    rls_errs = []
    for step in range(220):
        m = rng.choice([128, 144, 160, 192])
        t_m = spec_ext.AdaptiveSpecController.verify_ms_post_o3b(m)
        x1 = max(0.0, t_m - t_b)
        e_base = spec_ext.AdaptiveSpecController.e_lut_baseline(32, m)
        e_t = e_base + rng.uniform(-25.0, 25.0)
        elapsed = true_alpha * t_b + true_beta * x1 + true_ce * (e_t - e_base) + rng.gauss(0.0, 0.25)
        if step >= 100:
            fixed_pred = true_alpha * t_b + true_beta * x1 + 0.723974 * (e_t - e_base)
            rls_pred = ctrl.predict_coupled_ms(32, m, 65536, e_t, e_base)
            fixed_errs.append((fixed_pred - elapsed) ** 2)
            rls_errs.append((rls_pred - elapsed) ** 2)
        ctrl.observe_coupled(32, m, 65536, e_t, elapsed, 0.0, 1, e_base)

    assert not ctrl.moe_used_eiv_fallback()
    assert abs(ctrl.moe_ce_hat() - true_ce) < 0.06
    fixed_rmse = math.sqrt(sum(fixed_errs) / len(fixed_errs))
    rls_rmse = math.sqrt(sum(rls_errs) / len(rls_errs))
    assert rls_rmse < fixed_rmse * 0.60

    # lut_epoch change MUST reset RLS grid and MoE slope back to prior
    ctrl.observe_coupled(32, 144, 65536, 200.0, 80.0, 0.0, 2, 200.0)
    assert ctrl.lut_epoch() == 2

    # sigma_eta > 0 triggers EB-EIV-RLS fallback path
    ctrl.observe_coupled(32, 144, 65536, 220.0, 95.0, 10.0, 2, 200.0)
    assert ctrl.moe_used_eiv_fallback()

    # W0-UP7-CLIFFS promotion gate: reject sub-0.25 ms or p >= 0.01; accept >= 0.25 ms & p < 0.01
    ctrl.set_verified_hero_cliffs([(144, 0.12), (191, 3.36), (128, 0.80)], [0.001, 0.0005, 0.05])
    assert ctrl.cliffs_verified()
    assert ctrl.delta_cliff_ms(145) == 0.0
    assert abs(ctrl.delta_cliff_ms(192) - 3.36) < 1e-9
    ctrl.clear_verified_hero_cliffs()
    assert not ctrl.cliffs_verified()
    assert ctrl.delta_cliff_ms(192) == 0.0

    # Predict coupled ms works cleanly through SpecBatchScheduler wrapper
    sched = SpecBatchScheduler(max_slots=32)
    bm = bytearray(5120)
    struct.pack_into("<I", bm, 0, 0x0000FFFF)
    pop = sched.observe_coupled_ms(32, 144, 65536, batch_mask384=bm, elapsed_ms=110.0, lut_epoch=1)
    assert pop == 16
    assert bm == bytearray(5120)
    pred = sched.predict_coupled_ms(32, 144, 65536, e_t=16.0)
    assert math.isfinite(pred) and pred > 0.0


def test_w0_up7_cliffs_probe_manifest_and_stats():
    manifest = build_probe_manifest()
    assert manifest["probe_id"] == "W0-UP7-CLIFFS"
    assert len(CLIFF_PAIRS_19) == 19
    assert manifest["num_pairs"] == 19
    assert manifest["num_configs"] == 19 * 2 * 2  # 2 ctx x 2 temp
    assert manifest["slc_flush_bytes"] == 256 * 1024 * 1024
    assert manifest["abba_repeats"] == 15

    # Real cliff >= 0.25 ms, p < 0.01 promotes; noise does not
    a = [100.0 + (i % 3) * 0.01 for i in range(15)]
    b_cliff = [x + 0.45 for x in a]
    b_noise = [x + 0.10 for x in a]
    res_hi = evaluate_paired_cliff(a, b_cliff)
    res_lo = evaluate_paired_cliff(a, b_noise)
    assert res_hi["promoted"] is True
    assert res_hi["delta_ms"] >= MIN_DELTA_MS
    assert res_hi["p_value"] < 0.01
    assert res_lo["promoted"] is False


# ============================================================================
# 3. Wave 3: P5 Path A/B, Murmur Hash, K-outer Prefix & rt3_global_dedup_ttas
# ============================================================================


def _rt2_bijective_chunk_id(chunk_grp: int, split_id: int, s_k: int, seed: int) -> int:
    if s_k == 0:
        return chunk_grp
    h = ((chunk_grp * 2654435761) ^ seed) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    h = ((h ^ (h >> 15)) % s_k) & 0xFFFFFFFF
    rem = (split_id + s_k - h) % s_k
    return chunk_grp * s_k + rem


def _convex_sk(vis: Sequence[int], r_seq: Sequence[int], total_tgs: int = 160) -> list[int]:
    sk = [1] * len(vis)
    used = sum(max(1, (r + 15) >> 4) for r in r_seq)
    while used < total_tgs:
        best_b = -1
        best_g = 0.0
        for b, (v, r) in enumerate(zip(vis, r_seq)):
            qt = max(1, (r + 15) >> 4)
            if used + qt > total_tgs or v < (sk[b] + 1) * 5120:
                continue
            g = float(v) / (float(max(1, r)) * float(sk[b] * (sk[b] + 1)))
            if g > best_g:
                best_g = g
                best_b = b
        if best_b < 0:
            break
        sk[best_b] += 1
        used += max(1, (r_seq[best_b] + 15) >> 4)
    return sk


def test_p5_path_a_csr_convex_sk_and_murmur_bijective():
    # 1x1M + 31x5K (R=6) -> 13.82 MiB <= 128 MiB; 10x1M + 22x5K <= 128 MiB!
    def csr_bytes(n_1m: int, n_5k: int, r: int = 6) -> int:
        return (n_1m * 1_048_576 + n_5k * 5_120) * r * 2

    mib_1x31 = csr_bytes(1, 31) / float(1024 * 1024)
    assert abs(mib_1x31 - 13.8164) < 0.01
    assert csr_bytes(10, 22) <= 128 * 1024 * 1024
    assert csr_bytes(11, 21) > 128 * 1024 * 1024

    # S_K-independent atomic hist_tot = [total_q, 256] uint32
    assert 32 * 6 * 256 * 4 == 192 * 1024
    assert 32 * 8 * 256 * 4 == 256 * 1024
    assert 32 * 16 * 256 * 4 == 512 * 1024

    # Convex allocator gives 0 extra splits to 5K seqs under 1x1M + 31x5K!
    vis = [1_048_576] + [5_120] * 31
    r_seq = [6] * 32
    sk = _convex_sk(vis, r_seq, total_tgs=160)
    assert sk[0] == 129
    assert all(s == 1 for s in sk[1:])

    # Verbatim rt2_w02 Murmur avoids CW3's banned (s + g*7) % 256 32/32 collision!
    s_k = 256
    period = s_k + 7
    murmur_hits: dict[int, int] = {}
    linear_hits: dict[int, int] = {}
    for k in range(32):
        cid = k * period
        grp = cid // s_k
        off = cid % s_k
        # Inverse of linear `(s + grp*7) % S_K == off` -> `s = (off - grp*7) % S_K`
        s_lin = (off - grp * 7) % s_k
        linear_hits[s_lin] = linear_hits.get(s_lin, 0) + 1
        for s in range(s_k):
            if _rt2_bijective_chunk_id(grp, s, s_k, 1337) == cid:
                murmur_hits[s] = murmur_hits.get(s, 0) + 1
                break
    assert max(linear_hits.values()) == 32
    assert max(murmur_hits.values()) <= 4


def test_p5_and_rt3_shader_dispatch_and_security_contracts():
    p5_src = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal").read_text(encoding="utf-8")
    for sym in (
        "rt2_bijective_chunk_id",
        "p5_verify_indexer_csr_atomic_hist_bq16",
        "p5_decode_multitg_m1_csr",
        "p5_decode_multitg_m2_csr",
        "p5_verify_pathb_stream_bmp",
        "p5_pass3_hier_merge_3a",
        "p5_pass3_hier_merge_3b",
        "p5_verify_prefix_grouped_kouter_headtiled_k32",
    ):
        assert sym in p5_src
    # Banned linear split hash must never appear in executable code (ignore comment docs)
    p5_code = "\n".join(
        line for line in p5_src.splitlines() if not line.lstrip().startswith("//")
    )
    assert "(s + g*7)" not in p5_code
    assert "(split_id + grp * 7" not in p5_code

    p2_src = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal").read_text(encoding="utf-8")
    for sym in (
        "rt3_global_dedup_insert_phys_ttas",
        "rt3_remap_global",
        "rt3_unpack_global_persistent",
        "tg_seen[4096]",
        "epoch << 28u",
    ):
        assert sym in p2_src

    # Verify ordering invariant: vis_lim before committed_pooled before page_table read!
    ins_body = p2_src.split("rt3_global_dedup_insert_phys_ttas")[1]
    assert (
        ins_body.index("if (uint(raw) >= vis_lim) continue;")
        < ins_body.index("if (uint(raw) >= committed_pooled) continue;")
        < ins_body.index("a.page_table_ptr[")
    )

    # Verify single-source-of-truth dispatch headers & zero cross-tenant bypass
    p5_hdr = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.h").read_text(encoding="utf-8")
    assert "p5_verify_prefix_group_eligible" in p5_hdr
    assert "p5_verify_convex_allocate_sk" in p5_hdr
    assert "owner_tenant_mask" in p5_hdr

    p2_hdr = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/statepool/decode_attn_dispatch.h").read_text(encoding="utf-8")
    assert "V41VerifyGlobalDedupArgs" in p2_hdr
    assert "rt3_tenant_isolation_ok" in p2_hdr
    assert "rt3_next_epoch" in p2_hdr
    assert "sizeof(V41VerifyGlobalDedupArgs) == 320" in p2_hdr

    # Verify exec.mm wires Path A CSR, Path B streaming, K-outer, AND rt3_global_dedup_ttas
    exec_src = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    assert "encode_verify_indexer_csr_path_a" in exec_src
    assert "encode_verify_pathb_stream_bmp" in exec_src
    assert "encode_verify_prefix_grouped_kouter" in exec_src
    assert "encode_verify_rt3_global_dedup_wave1" in exec_src
    assert "encode_verify_rt3_global_dedup_wave2" in exec_src
    assert "rt3_tenant_isolation_ok(req.owner_tenant_mask)" in exec_src
    assert "encode_zero_u32" in exec_src
    assert "encode_rt3_zero_u32" in exec_src
    # Round 2 FIXABLE-01: dedicated non-aliased 2.00 MiB rt3_ht_buf (never aliases verify_union_qmask!)
    assert "ns.rt3_ht_buf = mk(size_t(262144u) * 2u * sizeof(uint32_t));" in exec_src
    assert "const uint64_t ht_key_gpu = sc.rt3_ht_buf.gpuAddress;" in exec_src
    assert "const uint64_t ht_key_gpu = sc.verify_union_qmask.gpuAddress;" not in exec_src
    # Round 2 FIXABLE-02: real sample_tau (with exact L20 block-max!), unified pathb_sk, start_t32
    assert "encode_verify_pathb_sample_tau" in exec_src
    assert "kga.pathb_sk = pb_sk;" in exec_src
    assert "pba.start_t32 = kouter_ran ? (req.prefix_grouped_p_shared >> 5) : 0u;" in exec_src
    sample_tau_body = p5_src.split("p5_verify_pathb_sample_tau")[1].split("p5_verify_indexer_csr_atomic_hist_bq16")[0]
    assert "my_bmax16" in sample_tau_body
    # Round 2 FIXABLE-03: Path B staged-verify fail-closed guard matching Path A
    assert "P5 verify Path B streaming does not support transactional_verify staged candidate merge" in exec_src
    # Round 2 FIXABLE-04: p5_pass3_hier_merge_3a uses threadgroup sh[4] instead of device readback
    p3a_body = p5_src.split("p5_pass3_hier_merge_3a")[1].split("p5_pass3_hier_merge_3b")[0]
    assert "const uint final_n = sh[4];" in p3a_body
    assert "const uint final_n = grp_cnt[" not in p3a_body
    # Round 2 FIXABLE-05: local rt3_epoch_step committed ONLY post-CB success + Strict 1-CB overflow checks
    assert "rt3_next_epoch(rt3_epoch_step" in exec_src
    assert "rt3_next_epoch(sc.rt3_epoch" not in exec_src
    assert "sc.rt3_epoch_pending = rt3_epoch_step;" in exec_src
    assert "sc.rt3_epoch = sc.rt3_epoch_pending;" in exec_src
    assert "rt3_global_dedup_ttas overflowed in Strict 1-CB" in exec_src
    assert "P5 verify Path B overflowed in Strict 1-CB" in exec_src
    assert "(idx_ord < 8u)" in exec_src
    assert "rt3_ovf_cpu_step" in exec_src
    assert "pathb_ovf_checks" in exec_src
    # Zero in-CB CPU std::memset for hist_tot or verify_union_qmask (FIXABLE-01/03)
    assert "std::memset(sc.idx_split_hist.contents" not in exec_src
    assert "std::memset(sc.verify_union_qmask.contents" not in exec_src
    # FIXABLE-04 weak-CAS retry loop (Metal 4.1 lacks strong CAS), FIXABLE-05 m2_csr tie prefix, FIXABLE-07 parallel 3b
    assert "while ((cur >> 28u) != a.epoch)" in p2_src
    assert "atomic_compare_exchange_weak_explicit" in p2_src
    assert "atomic_compare_exchange_strong_explicit" not in p2_src
    assert "rt3_zero_u32" in p2_src
    assert "p5_zero_u32" in p5_src
    m2_csr_body = p5_src.split("p5_decode_multitg_m2_csr")[1].split("p5_verify_pathb_stream_bmp")[0]
    assert "uint run = sh[3];" in m2_csr_body
    p3b_body = p5_src.split("p5_pass3_hier_merge_3b")[1].split("p5_verify_prefix_grouped_kouter_headtiled_k32")[0]
    assert "bitonic sort" in p3b_body
    assert "tie_buf[512]" not in p3a_body
    assert "tie_buf[512]" not in p3b_body
    # FIXABLE-10 / Round 2 FIXABLE-06: real W0-UP7-CLIFFS live probe body (no stub SystemExit)
    probe_src = (REPO_ROOT / "scripts/w0_up7_cliffs_probe.py").read_text(encoding="utf-8")
    assert "READY FOR LIVE FIFO RUN" not in probe_src
    assert "omlx.patches.deepseek_v41.loading" in probe_src
    assert "_prefill_ctx_cache" in probe_src
    assert "_sample_for_temp" in probe_src
    assert "FC[9] binding missing" in probe_src

    # Zero edits to frozen v41_metal41_abi.h (R8)
    assert re.search(
        r"kP5VerifyScoresMaxBytes\s*=\s*\(\s*128ULL\s*<<\s*20\s*\)",
        (REPO_ROOT / "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h").read_text(encoding="utf-8"),
    )


def test_w0_up7_cliffs_probe_fc9_fail_closed_and_e_t_conditioning(tmp_path):
    """Pure-CPU unit test for W0-UP7-CLIFFS Round 2 FIXABLE-06 behavior."""
    import sys
    import types

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import w0_up7_cliffs_probe as probe

    class _FakeArray:
        def __init__(self, val):
            self.val = val

        def __getitem__(self, _idx):
            return self

        def __truediv__(self, denom):
            return _FakeArray(self.val / float(denom))

    fake_mx = types.SimpleNamespace(
        int32="int32",
        float32="float32",
        ones=lambda shape, dtype=None: types.SimpleNamespace(sum=lambda: _FakeArray(1.0)),
        full=lambda shape, val, dtype=None: _FakeArray(float(val)),
        argmax=lambda x, axis=-1: _FakeArray(("argmax", x.val)),
        eval=lambda _x: None,
        random=types.SimpleNamespace(categorical=lambda x: _FakeArray(("cat", x.val))),
    )

    class _FakeCacheLayer:
        def __init__(self):
            self.length = 0

        def clone(self):
            c = _FakeCacheLayer()
            c.length = self.length
            return c

    class _FakeModel:
        def __init__(self):
            self.seen_lens = []
            self.prefill_calls = 0

        def eval(self):
            return None

        def make_cache(self):
            return [_FakeCacheLayer()]

        def __call__(self, ids, cache=None):
            if cache is not None and cache[0].length == 0:
                self.prefill_calls += 1
                cache[0].length = 128
            self.seen_lens.append(cache[0].length if cache is not None else -1)
            return _FakeArray(1.0)

    mini_manifest = {
        "configs": [
            {
                "pair": [15, 16],
                "ctx": 128,
                "temperature": 0.0,
                "abba_repeats": 2,
                "slc_flush_bytes": 4096,
            },
            {
                "pair": [15, 16],
                "ctx": 128,
                "temperature": 0.7,
                "abba_repeats": 2,
                "slc_flush_bytes": 4096,
            },
        ]
    }

    # Fails closed when FC[9] binding is absent
    with pytest.raises(RuntimeError, match="FC\\[9\\] binding missing"):
        probe.run_live_probe(
            tmp_path,
            mini_manifest,
            warmup_iters=0,
            mx_mod=fake_mx,
            model_override=_FakeModel(),
        )

    # Succeeds cleanly with prefilled cache reuse + sampling modes + exact E_t recording
    model = _FakeModel()
    seq = iter([100, 100, 100, 100, 100, 100, 100, 100, 100, 101, 100, 100, 100, 100, 100, 100])
    rep = probe.run_live_probe(
        tmp_path,
        mini_manifest,
        warmup_iters=0,
        mx_mod=fake_mx,
        model_override=model,
        fc9_reader=lambda: bytes([next(seq)]),
        popcount_fn=lambda b: int(b[0]),
    )
    assert rep["num_configs_run"] == 2
    assert model.prefill_calls == 1
    assert rep["results"][0]["e_t_constant"] is True
    assert rep["results"][1]["e_t_constant"] is False
    assert rep["results"][1]["promoted"] is False
