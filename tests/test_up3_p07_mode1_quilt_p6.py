# SPDX-License-Identifier: MIT
"""Pure-Python CPU unit tests for Campaign UP-3 Pillar UP3-P7:
  - UP3-P7a: Direct-Paged BQ=1 MODE1, fp4_x4/x8_scale_bf_p2 (MTLMathModeSafe),
             row-0 0.0*NaN PV poison guard, P6Csa2Params 0-defaulted strides,
             full_pool_pin (16.62x L20..L39 gather cut), and exact p6_unpack_pool sizing.
  - UP3-P7b: Overlap-gated QUILT BQ=4 (kP6FlagQuiltBq4) eos_tg infinite-loop hang fix,
             nt_max tail preservation, and SWA-128 w_end underflow guard.

Zero MLX, zero macOS .so, zero GPU imports; runs under `pytest --noconftest`.
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
P6_METAL = REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p6_csa2_w0p2v3.metal"
P6_DISPATCH_H = REPO_ROOT / "omlx/native/deepseek_v41_metal41/csa2/csa2_w0p2v3_dispatch.h"
P6_DISPATCH_MM = REPO_ROOT / "omlx/native/deepseek_v41_metal41/csa2/csa2_w0p2v3_dispatch.mm"
EXEC_MM = REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
FWD_IMPL_H = REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h"

K_IDX_TOPK = 512
K_HEAD_DIM = 512
K_COMP_ROW_BYTES = 288
K_P6_LONG_CTX_THRESHOLD = 262144
K_P6_O_GROUP_STRIDE = 4096
K_P6_O_GROUP_STRIDE_4128 = 4128
K_P6_O_GROUP_STRIDE_4160 = 4160
K_P6_FLAG_PADDED_4128 = 1 << 5
K_P6_FLAG_PADDED_4160 = 1 << 6
K_P6_FLAG_QUILT_BQ4 = 1 << 7


# ---------------------------------------------------------------------------
# 1. Exact IEEE E4M3FN / FP4-E2M1 / BF16 helpers (mirrors v41_ocp_mx_common.h)
# ---------------------------------------------------------------------------

def _f32_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", val))[0])


def _bits_to_f32(bits: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0])


def _f32_to_bf16_bits(val: float) -> int:
    bits = _f32_bits(val)
    if (bits & 0x7F800000) == 0x7F800000 and (bits & 0x007FFFFF) != 0:
        # Preserve NaN sign and quiet bit.
        return ((bits >> 16) | 0x0040) & 0xFFFF
    # Round-to-nearest-even to BF16.
    round_bias = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + round_bias) >> 16) & 0xFFFF


def _v41_e4m3fn_to_f32(code: int) -> float:
    sign = (code & 0x80) << 24
    exp = (code >> 3) & 0xF
    man = code & 0x7
    if exp == 0xF and man == 0x7:
        # Canonical v41_ocp_mx_common.h: 0x7F -> +qNaN (0x7FC00000), 0xFF -> -qNaN (0xFFC00000)
        return _bits_to_f32(sign | 0x7FC00000)
    if exp == 0:
        if man == 0:
            return _bits_to_f32(sign)
        return math.copysign(man * (2.0 ** -9), -1.0 if sign else 1.0)
    return math.copysign((1.0 + man / 8.0) * (2.0 ** (exp - 7)), -1.0 if sign else 1.0)


_FP4_TBL = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _fp16_bits_to_f32(h: int) -> float:
    return float(struct.unpack("<f", struct.pack("<f", struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]))[0])


def _fp4_x4_scale_bf_p2(p16: int, sc_x16384: float) -> list[int]:
    p = p16 & 0xFFFF
    h0 = ((p & 0x0008) << 12) | ((p & 0x0007) << 9)
    h2 = ((p & 0x0800) << 4) | ((p & 0x0700) << 1)
    h1 = ((p & 0x0080) << 8) | ((p & 0x0070) << 5)
    h3 = (p & 0x8000) | ((p & 0x7000) >> 3)
    return [
        _f32_to_bf16_bits(_fp16_bits_to_f32(h0) * sc_x16384),
        _f32_to_bf16_bits(_fp16_bits_to_f32(h1) * sc_x16384),
        _f32_to_bf16_bits(_fp16_bits_to_f32(h2) * sc_x16384),
        _f32_to_bf16_bits(_fp16_bits_to_f32(h3) * sc_x16384),
    ]


def _fp4_x8_scale_bf_p2(p32: int, sc_x16384: float) -> list[int]:
    lanes = []
    for shift in (0, 4, 8, 12):
        q = (p32 >> shift) & 0xFFFFFFFF
        h_lo = ((q & 0x0008) << 12) | ((q & 0x0007) << 9)
        h_hi = (((q >> 16) & 0x0008) << 12) | (((q >> 16) & 0x0007) << 9)
        lanes.append((
            _f32_to_bf16_bits(_fp16_bits_to_f32(h_lo) * sc_x16384),
            _f32_to_bf16_bits(_fp16_bits_to_f32(h_hi) * sc_x16384),
        ))
    return [lanes[i][0] for i in range(4)] + [lanes[i][1] for i in range(4)]


# ---------------------------------------------------------------------------
# 2. Exact eos_tg-fixed QUILT BQ=4 merge loop simulator (mirrors p6_csa2_w0p2v3.metal)
# ---------------------------------------------------------------------------

def _simulate_quilt_bq4_loop(
    topk_rows: list[list[int]],
    t_core: int,
    *,
    use_buggy_done_only: bool = False,
    max_iters: int = 10000,
) -> tuple[bool, int, dict[int, set[int]], dict[int, set[int]]]:
    assert len(topk_rows) == 4
    cur = [0] * 4
    end = [0] * 4
    n_tail = [0] * 4
    rpos = []
    for tr in topk_rows:
        lo, hi = 0, len(tr)
        while lo < hi:
            mid = (lo + hi) >> 1
            if tr[mid] < 0:
                lo = mid + 1
            else:
                hi = mid
        rpos.append(lo)

    sel_buf = [[0] * 64 for _ in range(4)]
    tail_idx = [[0] * 64 for _ in range(4)]
    core_idx = [0] * 64
    core_mask = [0] * 64

    done_tg = 0
    core_seen: dict[int, set[int]] = {q: set() for q in range(4)}
    tail_seen: dict[int, set[int]] = {q: set() for q in range(4)}
    iters = 0

    while done_tg == 0:
        iters += 1
        if iters > max_iters:
            return False, iters, core_seen, tail_seen

        for q_r in range(4):
            if cur[q_r] == end[q_r] and rpos[q_r] < len(topk_rows[q_r]):
                avail = min(64, len(topk_rows[q_r]) - rpos[q_r])
                for i_r in range(avail):
                    sel_buf[q_r][i_r] = topk_rows[q_r][rpos[q_r] + i_r]
                cur[q_r] = 0
                end[q_r] = avail
                rpos[q_r] += avail

        nc = 0
        nt_max = max(n_tail)
        any_left = True
        while nc < 64:
            if any(cur[q] == end[q] and rpos[q] < len(topk_rows[q]) for q in range(4)):
                break
            vals = [sel_buf[q][cur[q]] if cur[q] < end[q] else (1 << 31) - 1 for q in range(4)]
            mn = min(vals)
            if mn == (1 << 31) - 1:
                any_left = any(rpos[q] < len(topk_rows[q]) for q in range(4))
                break
            qmask = 0
            for q in range(4):
                if vals[q] == mn:
                    qmask |= 1 << q
                    cur[q] += 1
            pc = qmask.bit_count()
            if pc >= t_core:
                core_idx[nc] = mn
                core_mask[nc] = qmask
                nc += 1
            else:
                for q in range(4):
                    if (qmask >> q) & 1:
                        nt = n_tail[q]
                        assert nt < 64
                        tail_idx[q][nt] = mn
                        n_tail[q] = nt + 1
                        if n_tail[q] > nt_max:
                            nt_max = n_tail[q]
                if nt_max >= 64:
                    break

        eos_tg = 0 if any_left else 1
        if use_buggy_done_only:
            done_tg = 1 if (eos_tg and nc == 0 and nt_max == 0) else 0
            flush_tail = (nt_max >= 64) or (done_tg != 0 and nt_max > 0)
        else:
            done_tg = 1 if (eos_tg and nc == 0 and nt_max == 0) else 0
            flush_tail = (nt_max >= 64) or (eos_tg != 0 and nt_max > 0)

        for k in range(nc):
            for q in range(4):
                if (core_mask[k] >> q) & 1:
                    assert core_idx[k] not in core_seen[q]
                    core_seen[q].add(core_idx[k])

        if flush_tail:
            for q in range(4):
                for k in range(n_tail[q]):
                    assert tail_idx[q][k] not in tail_seen[q]
                    tail_seen[q].add(tail_idx[q][k])
                n_tail[q] = 0
            nt_max = 0
            if not use_buggy_done_only and eos_tg != 0 and nc == 0:
                done_tg = 1

    assert all(nt == 0 for nt in n_tail)
    return True, iters, core_seen, tail_seen


# ---------------------------------------------------------------------------
# 3. Stride resolver & exact p6_unpack_pool / full_pool_pin helpers
# ---------------------------------------------------------------------------

def _resolve_p6_strides(
    seq_len: int,
    flags: int = 0,
    out_grp_stride_elems: int = 0,
    out_row_stride_elems: int = 0,
    out_total_rows: int = 0,
) -> tuple[int, int, int]:
    if out_grp_stride_elems != 0:
        grp = out_grp_stride_elems
    elif flags & K_P6_FLAG_PADDED_4160:
        grp = K_P6_O_GROUP_STRIDE_4160
    elif flags & K_P6_FLAG_PADDED_4128:
        grp = K_P6_O_GROUP_STRIDE_4128
    else:
        grp = K_P6_O_GROUP_STRIDE
    row = out_row_stride_elems if out_row_stride_elems != 0 else (8 * grp)
    total = out_total_rows if out_total_rows != 0 else max(seq_len, 0)
    return grp, row, total


def _p6_can_use_compact_topk(ratio: int, num_pooled: int, start_pos: int, seq_len: int, topk_k: int) -> bool:
    if ratio == 0 or seq_len == 0 or topk_k == 0:
        return False
    compact = seq_len * topk_k
    if compact > K_P6_LONG_CTX_THRESHOLD:
        return False
    return (num_pooled > compact) and (((start_pos + 1) // ratio) >= compact)


def _p6_should_pin_full_pool(
    enable_full_pool_pin: bool,
    ced_active_l: bool,
    layer_idx: int,
    ced_mid_len: int,
    p_full: int,
) -> bool:
    return (
        enable_full_pool_pin
        and ced_active_l
        and layer_idx >= 20
        and ced_mid_len > 512
        and p_full > K_P6_LONG_CTX_THRESHOLD
    )


class _DetLcg:
    """Deterministic 64-bit LCG (avoids stdlib random / S311)."""

    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u32(self) -> int:
        self._state = (self._state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return (self._state >> 32) & 0xFFFFFFFF

    def randint(self, lo: int, hi: int) -> int:
        return lo + (self.next_u32() % (hi - lo + 1))

    def choice(self, seq: list[int]) -> int:
        return seq[self.next_u32() % len(seq)]

    def sample(self, pop: list[int], k: int) -> list[int]:
        items = list(pop)
        out: list[int] = []
        for i in range(k):
            j = i + (self.next_u32() % (len(items) - i))
            items[i], items[j] = items[j], items[i]
            out.append(items[i])
        return out


def _compute_p6_unpack_pool_bytes(
    *,
    num_seqs: int,
    seq_start_pos: list[int],
    seq_lens: list[int],
    ratios: list[int],
    use_lossless_ced: bool,
    ced_total_l: int,
    ced_a_start: list[int],
    ced_a_len: list[int],
    enable_full_pool_pin: bool,
    use_direct_paged_mode1: bool,
) -> int:
    ced_mid = len(ratios) // 2
    max_rows = 0
    for layer_idx, r in enumerate(ratios):
        if r == 0:
            continue
        layer_rows = 0
        for s in range(num_seqs):
            ced_active_l = use_lossless_ced and layer_idx >= ced_mid
            sp = ced_a_start[layer_idx] if ced_active_l else seq_start_pos[s]
            ln = ced_a_len[layer_idx] if ced_active_l else seq_lens[s]
            if ln == 0:
                continue
            c_end = max(0, seq_start_pos[s]) + seq_lens[s]
            p_full = (min(ced_total_l, c_end) if ced_active_l else c_end) // r
            pin_full = _p6_should_pin_full_pool(
                enable_full_pool_pin, ced_active_l, layer_idx, ced_a_len[ced_mid], p_full
            )
            uc = (not pin_full) and _p6_can_use_compact_topk(r, p_full, sp, ln, K_IDX_TOPK)
            eff = (ln * K_IDX_TOPK) if uc else p_full
            if use_direct_paged_mode1 and (not uc) and p_full > K_P6_LONG_CTX_THRESHOLD:
                continue
            if r > 0 and eff > 0 and eff <= K_P6_LONG_CTX_THRESHOLD:
                layer_rows += eff
        max_rows = max(max_rows, layer_rows)
    if max_rows == 0:
        return 0
    aligned = ((max_rows + 255) // 256) * 256
    return aligned * K_HEAD_DIM * 2


def _assign_unpack_pool_offsets(
    seqs: list[tuple[int, int, bool]],
    *,
    base_addr: int = 0x1000_0000,
) -> list[int]:
    """Mirror v41_integrated_model_exec.mm unpack_pool_row_cur tracking.

    Each tuple is (ratio, eff_pooled, is_mode1).
    """
    unpack_pool_row_cur = 0
    addrs: list[int] = []
    for ratio, eff_pooled, is_mode1 in seqs:
        if is_mode1:
            addrs.append(0)
            continue
        is_short = not (ratio > 0 and eff_pooled > K_P6_LONG_CTX_THRESHOLD)
        uses_unpack_pool = (ratio > 0) and (eff_pooled > 0) and is_short
        if uses_unpack_pool:
            addrs.append(base_addr + unpack_pool_row_cur * K_HEAD_DIM * 2)
            unpack_pool_row_cur += eff_pooled
        else:
            addrs.append(0)
    return addrs


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_quilt_bq4_eos_tg_hang_fix_and_exact_keys() -> None:
    # Edge case where old buggy done_tg-only loop hangs forever:
    # !any_left && nc == 0 && 0 < nt_max < 64.
    hang_case = [[1, 5, 9], [2, 6], [3], [4, 7]]
    buggy_ok, _, _, _ = _simulate_quilt_bq4_loop(hang_case, t_core=2, use_buggy_done_only=True, max_iters=64)
    assert not buggy_ok, "Buggy done_tg-only predicate must deadlock on 0 < nt_max < 64"

    fixed_ok, _, core_s, tail_s = _simulate_quilt_bq4_loop(hang_case, t_core=2, use_buggy_done_only=False)
    assert fixed_ok
    for q in range(4):
        assert (core_s[q] | tail_s[q]) == set(hang_case[q])
        assert not (core_s[q] & tail_s[q])

    # Stress across tail sizes 1, 5, 63, 64, 65, 130, eos+nc>0+nt_max>0, empty all--1 rows, and all t_core in {2,3,4}.
    rng = _DetLcg(20261225)
    cases = [
        [[-1] * K_IDX_TOPK for _ in range(4)],  # all empty
        [[-1] * (K_IDX_TOPK - 1) + [10], [-1] * K_IDX_TOPK, [-1] * K_IDX_TOPK, [-1] * K_IDX_TOPK],  # nt_max=1
        [[-1] * (K_IDX_TOPK - 63) + list(range(63)), [-1] * K_IDX_TOPK, [-1] * K_IDX_TOPK, [-1] * K_IDX_TOPK],  # nt_max=63
        [[-1] * (K_IDX_TOPK - 64) + list(range(64)), [-1] * K_IDX_TOPK, [-1] * K_IDX_TOPK, [-1] * K_IDX_TOPK],  # nt_max=64
        [[-1] * (K_IDX_TOPK - 65) + list(range(65)), [-1] * K_IDX_TOPK, [-1] * K_IDX_TOPK, [-1] * K_IDX_TOPK],  # nt_max=65
        [[-1] * 480 + list(range(0, 32)), [-1] * 480 + list(range(0, 32)), [-1] * 507 + [100, 101, 102, 103, 104], [-1] * K_IDX_TOPK],  # eos + nc>0 + nt_max=5
    ]
    universe = list(range(0, 5000))
    for _ in range(40):
        shared = sorted(rng.sample(universe, rng.choice([0, 12, 64, 180, 350])))
        shared_set = set(shared)
        avail = [x for x in universe if x not in shared_set]
        rows = []
        for _q in range(4):
            uniq_n = rng.randint(0, max(0, K_IDX_TOPK - len(shared)))
            uniq = rng.sample(avail, uniq_n)
            merged = sorted(shared + uniq)[:K_IDX_TOPK]
            rows.append([-1] * (K_IDX_TOPK - len(merged)) + merged)
        cases.append(rows)

    for rows in cases:
        for t_core in (2, 3, 4):
            ok, iters, core_s, tail_s = _simulate_quilt_bq4_loop(rows, t_core=t_core)
            assert ok, f"eos_tg-fixed QUILT BQ=4 failed to terminate (t_core={t_core}, iters={iters})"
            for q in range(4):
                expected = {x for x in rows[q] if x >= 0}
                assert (core_s[q] | tail_s[q]) == expected
                assert not (core_s[q] & tail_s[q])


def test_fp4_x4_x8_scale_bf_p2_exhaustive_non_ftz() -> None:
    diffs_finite = 0
    diffs_neg_zero = 0
    diffs_nan_sign = 0

    for code in range(256):
        sc = _v41_e4m3fn_to_f32(code)
        sc_x16384 = sc * 16384.0
        for lane in range(4):
            for nib in range(16):
                p16 = nib << (4 * lane)
                got = _fp4_x4_scale_bf_p2(p16, sc_x16384)[lane]
                ref = _f32_to_bf16_bits(_FP4_TBL[nib] * sc)
                if code in (0x7F, 0xFF):
                    if (got & 0x8000) != (ref & 0x8000):
                        diffs_nan_sign += 1
                    assert (got & 0x7FC0) == 0x7FC0
                elif got != ref:
                    if (_FP4_TBL[nib] == 0.0 or sc == 0.0) and ((got ^ ref) == 0x8000):
                        diffs_neg_zero += 1
                    else:
                        diffs_finite += 1

    assert diffs_finite == 0
    assert diffs_neg_zero == 0
    assert diffs_nan_sign == 0

    rng = _DetLcg(12345)
    for _ in range(2000):
        p32 = rng.next_u32()
        code = rng.randint(0, 255)
        sc = _v41_e4m3fn_to_f32(code)
        got8 = _fp4_x8_scale_bf_p2(p32, sc * 16384.0)
        for i in range(8):
            nib = (p32 >> (4 * i)) & 0xF
            ref = _f32_to_bf16_bits(_FP4_TBL[nib] * sc)
            if code in (0x7F, 0xFF):
                assert (got8[i] & 0x8000) == (ref & 0x8000)
                assert (got8[i] & 0x7FC0) == 0x7FC0
            else:
                assert got8[i] == ref


def test_row0_nan_guard_semantics() -> None:
    nan_val = _bits_to_f32(0xFFC00000)  # 0xFF -qNaN in row 0
    # Unprotected max(sel, 0) loads row 0 -> 0.0 * NaN = NaN poisoning PV!
    poisoned = 0.0 * nan_val
    assert math.isnan(poisoned)

    # Guarded: sel < 0 returns 0.0 directly without touching row 0.
    def guarded_pv(sel_idx: int, weight: float, row0: float) -> float:
        v = row0 if sel_idx >= 0 else 0.0
        return weight * v

    assert guarded_pv(-1, 0.0, nan_val) == 0.0
    assert not math.isnan(guarded_pv(-1, 0.0, nan_val))


def test_p6_csa2_params_stride_resolvers() -> None:
    assert _resolve_p6_strides(4096) == (4096, 32768, 4096)
    assert _resolve_p6_strides(2541, flags=K_P6_FLAG_PADDED_4128) == (4128, 33024, 2541)
    assert _resolve_p6_strides(2541, flags=K_P6_FLAG_PADDED_4160) == (4160, 33280, 2541)
    assert _resolve_p6_strides(
        509, flags=K_P6_FLAG_PADDED_4128, out_grp_stride_elems=4224, out_row_stride_elems=33792, out_total_rows=1024
    ) == (4224, 33792, 1024)


def test_full_pool_pin_and_exact_unpack_pool_sizing() -> None:
    # 40L canonical ratios: L0..1=0, L2..19=2, L20..39=1
    ratios = [0, 0] + [2] * 18 + [1] * 20

    # Exact 1.0000 GiB (binary) vs 1.0737 GB (decimal) unit proof
    one_m_bytes = 1_048_576 * K_HEAD_DIM * 2
    assert one_m_bytes == 1024 ** 3
    assert round(one_m_bytes / 1e9, 4) == 1.0737

    # 1M B=1 CED wedge tail (L20=2541 -> L36=509 -> L39=128)
    total_l = 1_048_576
    ced_a_len = [0] * 20 + [max(0, 2541 - i * 127) for i in range(20)]
    ced_a_start = [0] * 20 + [total_l - ced_a_len[20 + i] for i in range(20)]
    assert ced_a_len[20] == 2541 and ced_a_len[36] == 509 and ced_a_len[39] == 128

    unpinned = _compute_p6_unpack_pool_bytes(
        num_seqs=1, seq_start_pos=[total_l - 2541], seq_lens=[2541], ratios=ratios,
        use_lossless_ced=True, ced_total_l=total_l, ced_a_start=ced_a_start, ced_a_len=ced_a_len,
        enable_full_pool_pin=False, use_direct_paged_mode1=False,
    )
    assert unpinned == 509 * K_IDX_TOPK * K_HEAD_DIM * 2  # 254.50 MiB! (aligned: 509*512=260608 is /256 exact)
    assert unpinned / (1024 ** 2) == 254.5

    pinned = _compute_p6_unpack_pool_bytes(
        num_seqs=1, seq_start_pos=[total_l - 2541], seq_lens=[2541], ratios=ratios,
        use_lossless_ced=True, ced_total_l=total_l, ced_a_start=ced_a_start, ced_a_len=ced_a_len,
        enable_full_pool_pin=True, use_direct_paged_mode1=False,
    )
    assert pinned == 0

    # Verify 16.62x pooled gather reduction across L20..L39 at 1M
    unpinned_gather_bytes = sum(
        (ced_a_len[layer_idx] * K_IDX_TOPK if (not _p6_should_pin_full_pool(False, True, layer_idx, ced_a_len[20], total_l)
         and _p6_can_use_compact_topk(1, total_l, ced_a_start[layer_idx], ced_a_len[layer_idx], K_IDX_TOPK)) else total_l)
        * K_COMP_ROW_BYTES
        for layer_idx in range(20, 40)
    )
    pinned_gather_bytes = total_l * K_COMP_ROW_BYTES  # gathered ONCE at L20!
    assert round(unpinned_gather_bytes / (1024 ** 3), 4) == 4.6750
    assert pinned_gather_bytes / (1024 ** 2) == 288.0
    assert abs((unpinned_gather_bytes / pinned_gather_bytes) - 16.62) < 0.01

    # 512K B=1 M=4K -> L2..L19 r=2 P=262,144 -> 256.00 MiB exact!
    b1_512k = _compute_p6_unpack_pool_bytes(
        num_seqs=1, seq_start_pos=[524288 - 4096], seq_lens=[4096], ratios=ratios,
        use_lossless_ced=False, ced_total_l=524288, ced_a_start=[0] * 40, ced_a_len=[0] * 40,
        enable_full_pool_pin=True, use_direct_paged_mode1=False,
    )
    assert b1_512k == 262144 * K_HEAD_DIM * 2
    assert b1_512k / (1024 ** 2) == 256.0

    # B=32x256 @ 1M (L20 itself compact!) -> 4.000 GiB unpack_pool (+ 1.125 GiB seq_pool = 5.125 GiB!)
    b32_unpack = _compute_p6_unpack_pool_bytes(
        num_seqs=32, seq_start_pos=[1_048_576 - 256] * 32, seq_lens=[256] * 32, ratios=ratios,
        use_lossless_ced=False, ced_total_l=1_048_576, ced_a_start=[0] * 40, ced_a_len=[0] * 40,
        enable_full_pool_pin=True, use_direct_paged_mode1=False,
    )
    b32_seq_pool = 32 * 256 * K_IDX_TOPK * K_COMP_ROW_BYTES
    assert b32_unpack / (1024 ** 3) == 4.0
    assert (b32_unpack + b32_seq_pool) / (1024 ** 3) == 5.125


def test_mixed_mode1_v3_short_multiseq_unpack_pool_offset() -> None:
    """Regression for BLOCKER #1: MODE1 / V3_64H_PACKED must NOT advance unpack_pool_row_cur."""
    ratios = [0, 0] + [2] * 18 + [1] * 20
    # Seq 0: long context P=524,288 (MODE1 at L20..L39)
    # Seq 1: short context P=8,192 (V3_SHORT at L20..L39)
    # Seq 2: transactional verify long context P=300,000 (V3_64H_PACKED, non-MODE1)
    # Seq 3: short context P=4,096 (V3_SHORT)
    base = 0x2000_0000
    addrs = _assign_unpack_pool_offsets(
        [
            (1, 524_288, True),   # MODE1 -> 0, cursor stays 0
            (1, 8_192, False),    # V3_SHORT -> base + 0, cursor becomes 8192
            (1, 300_000, False),  # V3_64H_PACKED -> 0, cursor stays 8192
            (1, 4_096, False),    # V3_SHORT -> base + 8192 * 512 * 2, cursor becomes 12288
        ],
        base_addr=base,
    )
    assert addrs[0] == 0
    assert addrs[1] == base
    assert addrs[2] == 0
    assert addrs[3] == base + 8_192 * K_HEAD_DIM * 2

    # Exact sizing for the mixed batch with MODE1 enabled matches only V3_SHORT rows
    # (Seq 0: L2..L19 P=524,288 MODE1 & L20..L39 P=1,048,576 MODE1 -> 0 B; Seq 1 max at L20..L39 -> 8,192 rows).
    mixed_bytes = _compute_p6_unpack_pool_bytes(
        num_seqs=2,
        seq_start_pos=[1_048_576 - 4096, 8_192 - 4096],
        seq_lens=[4096, 4096],
        ratios=ratios,
        use_lossless_ced=False,
        ced_total_l=1_048_576,
        ced_a_start=[0] * 40,
        ced_a_len=[0] * 40,
        enable_full_pool_pin=True,
        use_direct_paged_mode1=True,
    )
    assert mixed_bytes == 8_192 * K_HEAD_DIM * 2


def test_straddling_ced_chunk_allocates_unpack_pool() -> None:
    """Regression for BLOCKER #2: ced_total_l > 262,144 with c_end <= 262,144 must NOT return 0 B."""
    ratios = [0, 0] + [2] * 18 + [1] * 20
    ced_total_l = 524_288
    c_start = 258_048
    chunk_len = 4_096  # c_end = 262,144 (exact boundary, NOT > 262,144!)
    assert c_start + chunk_len == K_P6_LONG_CTX_THRESHOLD

    ced_a_len = [0] * 20 + [chunk_len] * 20
    ced_a_start = [0] * 20 + [c_start] * 20

    # With MODE1 enabled, at L20..L39 the chunk only sees c_end = 262,144 -> V3_SHORT!
    # Unpack pool MUST be allocated for 262,144 rows (256.00 MiB), NOT 0 B / nil!
    bytes_needed = _compute_p6_unpack_pool_bytes(
        num_seqs=1,
        seq_start_pos=[c_start],
        seq_lens=[chunk_len],
        ratios=ratios,
        use_lossless_ced=True,
        ced_total_l=ced_total_l,
        ced_a_start=ced_a_start,
        ced_a_len=ced_a_len,
        enable_full_pool_pin=True,
        use_direct_paged_mode1=True,
    )
    assert bytes_needed == K_P6_LONG_CTX_THRESHOLD * K_HEAD_DIM * 2
    assert bytes_needed / (1024 ** 2) == 256.0


def test_static_production_wiring_and_safety_invariants() -> None:
    metal = P6_METAL.read_text(encoding="utf-8")
    disp_h = P6_DISPATCH_H.read_text(encoding="utf-8")
    disp_mm = P6_DISPATCH_MM.read_text(encoding="utf-8")
    exec_mm = EXEC_MM.read_text(encoding="utf-8")
    fwd_h = FWD_IMPL_H.read_text(encoding="utf-8")

    # Zero max(sel, 0) dummy row-0 loads remain (0.0*NaN PV poison fixed!)
    assert "max(sel" not in metal
    # Canonical v41_e4m3fn_to_f32 + vectorized half2 decoder + hoisted rope
    assert "v41_e4m3fn_to_f32" in metal
    assert "fp4_x4_scale_bf_p2" in metal
    assert "fp4_x8_scale_bf_p2" in metal
    assert "hoist_rope_sincos_tg" in metal
    # MODE1 direct-paged & eos_tg-fixed QUILT BQ=4 kernels present
    assert "kernel void p6_csa2_w0p2v3_direct_paged_bq1_bf16" in metal
    assert "kernel void p6_csa2_w0p2v3_direct_paged_bq1_epi_bf16" in metal
    assert "kernel void p6_quilt_v3_bq4_h16_bk64_kfp4" in metal
    assert "tg.eos_tg = eos;" in metal
    assert "tg.n_tail_max_tg >= 64u || (tg.eos_tg != 0u && tg.n_tail_max_tg > 0u)" in metal
    assert "tile_end_abs > win_base" in metal
    # Zero pruned 128-bit PageWeaver Bloom
    assert "bloom128" not in metal.lower()
    # MSL 4.1 address-space-safe stride resolver & ABI static asserts
    assert "V41_P6_PRM_REF" in disp_h
    assert "p6_should_pin_full_pool" in disp_h
    assert "sizeof(P6DirectPagedArgs) == 384" in disp_h
    assert "sizeof(P6QuiltV3Params) == 48" in disp_h
    assert "kP6Mode1SramBytes == 10768u" in disp_h or "kP6Mode1SramBytes         = 10768u" in disp_h
    assert "kP6QuiltBq4SramBytes == 31232u" in disp_h or "kP6QuiltBq4SramBytes      = 31232u" in disp_h
    # Parenthesized QUILT M%8 check & gate
    assert "((params.M % 8u) != 0u && (params.M % 8u) < 4u)" in disp_mm
    assert "if ((params.flags & kP6FlagQuiltBq4) == 0u) return false;" in disp_mm
    # Live production wiring in v41_integrated_model_exec.mm & forward_impl.h
    assert "cap_p6_unpack_pool_total" in fwd_h
    assert "need_p6_unpack_pool_sum" in exec_mm
    assert "FullPoolPinState" in exec_mm
    assert "encode_direct_paged_bq1_mtl4" in exec_mm
    assert "defer_win_ring_write" in exec_mm
    assert "unpack_pool_row_cur" in exec_mm
    assert "std::min(ced_total_L, c_end)" in exec_mm
    assert "if (!encoder || !arg_table || args_gpu_addr == 0ULL) return;" in disp_mm
    assert "if (!encoder || !arg_table || params_gpu_addr == 0ULL) return false;" in disp_mm
    assert "if (params.ratio == 0u || params.P == 0u) return false;" in disp_mm
    assert re.search(r"p6_should_pin_full_pool\(", exec_mm)
    # Zero dspark/ edits check is enforced externally via git diff in CI / review
