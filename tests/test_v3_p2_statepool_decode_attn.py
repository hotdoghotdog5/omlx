# SPDX-License-Identifier: MIT
"""Pillar 2 Verification & Silicon Benchmark Suite:
Canonical BatchedV41StatePool & Live-Proven W0-P2-NAX-BK64 Adaptive Decode Attention.

Run serialized on M5 Ultra GPU:
  /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh p2-test -- \
    /Users/omlx/dsp41-dspine/omlx-venv-085/bin/pytest -v -s tests/test_v3_p2_statepool_decode_attn.py
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from omlx.patches.deepseek_v41.statepool_bridge import (
    COMP_ROW_BYTES,
    ENGRAM_HISTORY_DEPTH,
    HEAD_DIM,
    IDX_TOPK,
    MAX_BATCH,
    MAX_PAGES_PER_SEQ,
    NUM_HEADS,
    NUM_KV_SRC_LAYERS,
    NUM_LAYERS,
    NUM_RATIO2_SRC_LAYERS,
    PAGE_ROWS,
    STATE_POOL_CAP_BYTES,
    WIN_ROW_BYTES,
    WIN_SIZE,
    DecodeAttnRegime,
    LayerKvStage,
    V41StatePoolBridge,
    compute_c_len,
    compute_win_len,
    compute_win_slot,
    layer_compress_ratio,
    layer_kv_src_idx,
)

pytestmark = pytest.mark.gpu

# Exact 8 mixed starts mandated by v3 Pillar 2 verification
MIXED_STARTS_8 = (0, 1, 17, 127, 128, 8192, 1048576, 1048589)

# ---------------------------------------------------------------------------
# Exact IEEE BF16 / E4M3FN / FP4 / UE8M0 NumPy Reference Oracle
# ---------------------------------------------------------------------------

_FP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _build_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = (b >> 7) & 1
        e = (b >> 3) & 0xF
        m = b & 7
        if (b & 0x7F) == 0x7F:
            v = 0.0
        elif e == 0:
            v = m / 512.0
        else:
            v = (1.0 + m * 0.125) * math.ldexp(1.0, e - 7)
        lut[b] = -v if (s and v != 0.0) else v
    return lut


_E4M3_LUT = _build_e4m3_lut()


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    nan_val = ((u >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_val, rounded)


def bf16_u16_to_f32(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def bf16_round_f32(x: np.ndarray) -> np.ndarray:
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def bf16_ulp_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a16 = np.asarray(a, dtype=np.uint16)
    b16 = np.asarray(b, dtype=np.uint16)
    both_zero = ((a16 & np.uint16(0x7FFF)) == 0) & ((b16 & np.uint16(0x7FFF)) == 0)

    def _ord(x: np.ndarray) -> np.ndarray:
        s = x.view(np.int16).astype(np.int32)
        return np.where(s < 0, 0x8000 - (x.astype(np.int32) & 0x7FFF), 0x8000 + x.astype(np.int32))

    diff = np.abs(_ord(a16) - _ord(b16))
    return np.where(both_zero, 0, diff)


def q_e4m3_vec(v: np.ndarray, sc: np.ndarray) -> np.ndarray:
    sv = np.clip(v / sc, -448.0, 448.0).astype(np.float32)
    b = np.minimum(np.abs(sv), np.float32(448.0))
    ub = b.view(np.uint32)
    e = np.maximum(((ub >> np.uint32(23)) & np.uint32(255)).astype(np.int32) - 127 - 3, -9)
    step = ((e + 127).astype(np.uint32) << np.uint32(23)).view(np.float32)
    sgn = np.sign(sv).astype(np.float32)
    q = sgn * np.minimum(np.rint(b / step) * step, np.float32(448.0)) * sc
    return f32_to_bf16_u16(q)


def cpu_reference_decode_attn(
    bridge: V41StatePoolBridge,
    q_u16: np.ndarray,
    attn_sink: np.ndarray,
    rope_cos: np.ndarray,
    rope_sin: np.ndarray,
    layer_idx: int,
    active_slots: Sequence[int],
    do_epilogue: bool,
    round_p_bf16: bool = True,
    split_k: int = 1,
    tile_bk: int = 64,
    tile_online: bool = False,
) -> np.ndarray:
    """Exact FP32 CPU reference oracle matching decode_layer.py:418-463 (unified attn_sink after PV, ROPE_Q=0).

    When `split_k > 1`, models the exact tile-online (`tile_bk`) per-split softmax + FP32 merge used by Split-K NAX.
    """
    B = q_u16.shape[0]
    ratio = layer_compress_ratio(layer_idx)
    kv_src = layer_kv_src_idx(layer_idx)
    scale_q = np.float32(0.04419417382415922)
    out = np.zeros((B, NUM_HEADS, HEAD_DIM), dtype=np.uint16)

    for b in range(B):
        slot_id = int(active_slots[b])
        pos = int(bridge.slot_pos[slot_id])
        wlen = compute_win_len(pos)
        avail_comp = ((pos + 1) // ratio) if (ratio > 0 and pos >= 0) else 0
        plen = min(avail_comp, IDX_TOPK)
        total_k = wlen + plen
        rows_arr = np.zeros((total_k, HEAD_DIM), dtype=np.float32)
        valid_mask = np.zeros((total_k,), dtype=bool)

        # Window rows (FP8 E4M3 * UE8M0 -> bf16)
        for j in range(wlen):
            ws = compute_win_slot(pos, j)
            wp = bridge.win_ring[layer_idx, slot_id, ws]
            vals = _E4M3_LUT[wp[:512]]
            scs = (wp[512:528].astype(np.uint32) << np.uint32(23)).view(np.float32)
            rows_arr[j] = bf16_round_f32(vals * np.repeat(scs, 32))
            valid_mask[j] = True

        # Pooled rows (FP4 E2M1 * E4M3 -> bf16) via layer-major page_table[kv_src, slot_id, lpage]
        if plen > 0 and kv_src < NUM_KV_SRC_LAYERS:
            tk = bridge.topk_idx[b, :plen]
            pt_row = bridge.page_table[kv_src, slot_id]
            for idx_k, cr in enumerate(tk):
                cri = int(cr)
                if 0 <= cri < avail_comp and (cri >> 7) < MAX_PAGES_PER_SEQ:
                    phys = int(pt_row[cri >> 7])
                    if phys >= 0:
                        pp = bridge.kv_page_view(phys)[cri & 127]
                        lo = pp[:256] & np.uint8(0x0F)
                        hi = pp[:256] >> np.uint8(4)
                        nibs = np.empty(512, dtype=np.uint8)
                        nibs[0::2] = lo
                        nibs[1::2] = hi
                        scs = _E4M3_LUT[pp[256:288]]
                        rows_arr[wlen + idx_k] = bf16_round_f32(_FP4_LUT[nibs] * np.repeat(scs, 16))
                        valid_mask[wlen + idx_k] = True

        q_f = bf16_u16_to_f32(q_u16[b])  # [64, 512]
        if total_k > 0 and np.any(valid_mask):
            if split_k <= 1 and not tile_online:
                kv_mat = rows_arr[valid_mask]
                scores = (q_f @ kv_mat.T) * scale_q  # [64, K_valid]
                m_kv = scores.max(axis=1)  # [64] max over keys first (decode_layer.py:418)
                p_f = np.exp(scores - m_kv[:, None]).astype(np.float32)
                p_v = bf16_round_f32(p_f) if round_p_bf16 else p_f
                m_fin = np.maximum(m_kv, attn_sink)
                sc_o = np.exp(m_kv - m_fin).astype(np.float32)
                ltot = p_f.sum(axis=1) * sc_o + np.exp(attn_sink - m_fin).astype(np.float32)
                acc = p_v @ kv_mat  # [64, 512]
                ov = bf16_round_f32((acc * sc_o[:, None]) / ltot[:, None])
            else:
                # Exact Split-K online tile softmax + FP32 merge matching v41_p2_nax_h64_bk64 + v41_p2_splitk_merge
                n_tiles = (total_k + tile_bk - 1) // tile_bk
                t_per_sk = (n_tiles + split_k - 1) // split_k
                part_o = np.zeros((split_k, NUM_HEADS, HEAD_DIM), dtype=np.float32)
                part_m = np.full((split_k, NUM_HEADS), -np.inf, dtype=np.float32)
                part_l = np.zeros((split_k, NUM_HEADS), dtype=np.float32)
                for sk_id in range(split_k):
                    t_start = sk_id * t_per_sk
                    t_end = min(t_start + t_per_sk, n_tiles)
                    if t_start >= t_end:
                        continue
                    m_run = np.full((NUM_HEADS,), -np.inf, dtype=np.float32)
                    l_run = np.zeros((NUM_HEADS,), dtype=np.float32)
                    o_run = np.zeros((NUM_HEADS, HEAD_DIM), dtype=np.float32)
                    for tile in range(t_start, t_end):
                        k0 = tile * tile_bk
                        k1 = min(k0 + tile_bk, total_k)
                        vm = valid_mask[k0:k1]
                        if not np.any(vm):
                            continue
                        kv_t = rows_arr[k0:k1]
                        sc_t = (q_f @ kv_t.T) * scale_q
                        sc_t[:, ~vm] = -np.inf
                        m_loc = sc_t.max(axis=1)
                        m_new = np.maximum(m_run, m_loc)
                        al = np.where(
                            m_run == -np.inf,
                            np.float32(0.0),
                            np.where(m_run == m_new, np.float32(1.0), np.exp(m_run - m_new).astype(np.float32)),
                        )
                        p_t = np.where(
                            (sc_t > -np.inf) & (m_new[:, None] > -np.inf),
                            np.exp(sc_t - m_new[:, None]).astype(np.float32),
                            np.float32(0.0),
                        )
                        p_v = bf16_round_f32(p_t) if round_p_bf16 else p_t
                        o_run = o_run * al[:, None] + (p_v @ kv_t)
                        l_run = l_run * al + p_t.sum(axis=1)
                        m_run = m_new
                    part_o[sk_id] = o_run
                    part_m[sk_id] = m_run
                    part_l[sk_id] = l_run
                m_kv = part_m.max(axis=0)
                m_fin = np.maximum(m_kv, attn_sink)
                w_sk = np.where(part_m > -np.inf, np.exp(part_m - m_fin[None, :]).astype(np.float32), np.float32(0.0))
                ltot = (part_l * w_sk).sum(axis=0) + np.exp(attn_sink - m_fin).astype(np.float32)
                acc = (part_o * w_sk[:, :, None]).sum(axis=0)
                ov = bf16_round_f32(acc / ltot[:, None])
        else:
            ov = np.zeros((NUM_HEADS, HEAD_DIM), dtype=np.float32)

        if not do_epilogue:
            out[b] = f32_to_bf16_u16(ov)
        else:
            # Fused conjugate-RoPE(448..511) + group-32 E4M3FN act_quant
            ct = rope_cos[b]  # [32]
            st = -rope_sin[b]  # [32]
            x0 = ov[:, 448::2].copy()
            x1 = ov[:, 449::2].copy()
            ov[:, 448::2] = bf16_round_f32(x0 * ct[None, :] - x1 * st[None, :])
            ov[:, 449::2] = bf16_round_f32(x0 * st[None, :] + x1 * ct[None, :])

            ov_g = ov.reshape(NUM_HEADS, 16, 32)
            amax = np.maximum(np.abs(ov_g).max(axis=-1), np.float32(1e-4))
            pb = (amax * np.float32(1.0 / 448.0)).view(np.uint32)
            ex = ((pb >> np.uint32(23)) & np.uint32(255)).astype(np.int32) - 127 + (
                (pb & np.uint32(0x7FFFFF)) != 0
            ).astype(np.int32)
            sc = ((ex + 127).astype(np.uint32) << np.uint32(23)).view(np.float32)
            out[b] = q_e4m3_vec(ov_g, sc[:, :, None]).reshape(NUM_HEADS, HEAD_DIM)

    return out


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bridge() -> V41StatePoolBridge:
    b = V41StatePoolBridge(n_kv_pages_cap=16384, n_idx_pages_cap=16384)
    yield b
    b.close()


def _populate_deterministic_pool(bridge: V41StatePoolBridge, n_pages_init: int = 256) -> None:
    """Fill deterministic, non-trivial valid FP8 window & FP4 pooled pages into unified memory."""
    valid_fp8 = np.array(
        [0x28, 0x30, 0x34, 0x38, 0x3C, 0x40, 0x42, 0x44, 0xA8, 0xB0, 0xB4, 0xB8, 0xBC, 0xC0, 0xC2, 0xC4],
        dtype=np.uint8,
    )
    win_tmpl = np.zeros((8, WIN_ROW_BYTES), dtype=np.uint8)
    for t in range(8):
        d = np.arange(512)
        win_tmpl[t, :512] = valid_fp8[(d * 5 + t * 3) & 15]
        g = np.arange(16)
        win_tmpl[t, 512:528] = (120 + ((t + g) & 3)).astype(np.uint8)

    # Fill layers 0, 2, 20 (and all 40 layers for 40L benchmark) cleanly via tiled assignment
    pattern_128 = np.tile(win_tmpl, (16, 1))  # [128, 528]
    bridge.win_ring[:, :, :, :] = pattern_128[None, None, :, :]

    pool_tmpl = np.zeros((8, COMP_ROW_BYTES), dtype=np.uint8)
    for t in range(8):
        idx_b = np.arange(256)
        pool_tmpl[t, :256] = ((((idx_b * 7 + t) & 15) << 4) | ((idx_b * 3 + t + 5) & 15)).astype(np.uint8)
        g = np.arange(32)
        pool_tmpl[t, 256:288] = valid_fp8[(g + t * 2) & 7]
    pool_page_128 = np.tile(pool_tmpl, (16, 1))  # [128, 288]
    for p in range(n_pages_init):
        bridge.kv_page_view(p)[:, :] = pool_page_128


def _make_q_sink_rope(B: int, positions: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    q_f = rng.uniform(-0.8, 0.8, size=(B, NUM_HEADS, HEAD_DIM)).astype(np.float32)
    q_u16 = f32_to_bf16_u16(q_f)
    sink = (-0.35 + 0.015 * np.arange(NUM_HEADS, dtype=np.float32)).astype(np.float32)
    p_idx = np.arange(32, dtype=np.float64)
    freqs = 10000.0 ** (-2.0 * p_idx / 64.0)
    pos_arr = np.asarray(positions, dtype=np.float64)[:, None]
    ang = pos_arr * freqs[None, :]
    cos = np.cos(ang).astype(np.float32)
    sin = np.sin(ang).astype(np.float32)
    return q_u16, sink, cos, sin


# ---------------------------------------------------------------------------
# 1. ABI, Residency Cap & Live MSL 4.1 (MTLMathModeSafe) Compile Verification
# ---------------------------------------------------------------------------

def test_abi_residency_and_msl41_math_safe_compile(bridge: V41StatePoolBridge) -> None:
    m = bridge.metrics()
    info = bridge.pso_info()

    assert info.compiled_msl41_safe is True, "p2_decode_attn_bk64.metal must compile under MTLLanguageVersion4_1 + MTLMathModeSafe"
    assert m.state_pool_set_bytes <= STATE_POOL_CAP_BYTES, (
        f"StatePool residency set {m.state_pool_set_bytes} B exceeds 0.725 GiB cap ({STATE_POOL_CAP_BYTES} B)"
    )

    # Verify canonical shapes & layer-major page_table
    assert bridge.slot_pos.shape == (MAX_BATCH,) and bridge.slot_pos.dtype == np.int32
    assert bridge.engram_hist.shape == (MAX_BATCH, ENGRAM_HISTORY_DEPTH) and bridge.engram_hist.dtype == np.int64
    assert bridge.win_ring.shape == (NUM_LAYERS, MAX_BATCH, WIN_SIZE, WIN_ROW_BYTES)
    assert bridge.win_ring.nbytes == 692_060_160  # 660.0 MiB exact
    assert bridge.page_table.shape == (NUM_KV_SRC_LAYERS, MAX_BATCH, MAX_PAGES_PER_SEQ)  # LAYER-MAJOR!
    assert bridge.page_table.nbytes == 67_108_864  # 64.0 MiB exact
    assert bridge.partial_kv_fp32.shape == (MAX_BATCH, NUM_RATIO2_SRC_LAYERS, 1, HEAD_DIM)
    assert bridge.partial_kv_fp32.nbytes == 1_572_864  # 1.5 MiB (UP6-P8 row-1 trim)
    assert bridge.partial_gate_fp32.nbytes == 1_572_864  # 1.5 MiB (3.0 MiB pair!)
    assert np.all(bridge.engram_hist == -1), "Layer-0 Slot 6 engram_hist must initialize to -1 sentinel"

    # Verify live PSO static threadgroup memory bounds (2 TGs/core for A1_bk64, <= 8.5 KiB for reg_alu_sk)
    assert 0 < info.reg_alu_sk_tgmem_bytes <= 8448, f"reg_alu_sk tgmem={info.reg_alu_sk_tgmem_bytes}"
    assert 0 < info.a1_bk64_tgmem_bytes <= 13312, f"A1_bk64_8sg tgmem={info.a1_bk64_tgmem_bytes}"
    assert info.merge_tgmem_bytes == 0, f"splitk_merge tgmem must be 0, got {info.merge_tgmem_bytes}"

    print(
        f"\n[P2-ABI] StatePool Set23 = {m.state_pool_set_bytes / (1024**3):.5f} GiB (<= 0.725 GiB PASS), "
        f"PSO tgmem: reg_alu={info.reg_alu_sk_tgmem_bytes} B, bk16_hg4={info.bk16_hg4_tgmem_bytes} B, "
        f"nax_h64={info.nax_h64_tgmem_bytes} B, bk128_vec={info.bk128_vec_tgmem_bytes} B, "
        f"A1_bk64={info.a1_bk64_tgmem_bytes} B, merge={info.merge_tgmem_bytes} B"
    )


# ---------------------------------------------------------------------------
# 2. Exact 8-Point win_ring & C_LEN Formula Trace
# ---------------------------------------------------------------------------

def test_c_len_and_win_ring_8point_exact_trace() -> None:
    expected_win = {
        0: (1, [0]),
        1: (2, [0, 1]),
        17: (18, list(range(18))),
        127: (128, list(range(128))),
        128: (128, list(range(1, 128)) + [0]),
        8192: (128, list(range(1, 128)) + [0]),
        1048576: (128, list(range(1, 128)) + [0]),
        1048589: (128, list(range(14, 128)) + list(range(14))),
    }
    for pos, (exp_len, exp_slots) in expected_win.items():
        wlen = compute_win_len(pos)
        assert wlen == exp_len
        got_slots = [compute_win_slot(pos, j) for j in range(wlen)]
        assert got_slots == exp_slots, f"win_ring mismatch at pos={pos}"

        # Exact C_LEN across ratio = {0, 2, 1}
        assert compute_c_len(pos, 0) == 0
        assert compute_c_len(pos, 2) == min(512, (pos + 1) // 2)
        assert compute_c_len(pos, 1) == min(512, pos + 1)

    # Specific edge cases caught in RT2-w04
    assert compute_c_len(0, 2) == 0
    assert compute_c_len(1, 2) == 1
    assert compute_c_len(128, 2) == 64
    assert compute_c_len(0, 1) == 1
    assert compute_c_len(127, 1) == 128


# ---------------------------------------------------------------------------
# 3. Parallel Prefill Circular win_ring Race Guard (if (local_t + 128u >= seq_len))
# ---------------------------------------------------------------------------

def test_prefill_win_ring_parallel_race_guard(bridge: V41StatePoolBridge) -> None:
    seq_lens = [1, 17, 127, 128, 129, 300, 513]
    start_positions = [0, 5, 0, 128, 7, 255, 1024]
    slots = [bridge.allocate_slot() for _ in seq_lens]
    try:
        total_tok = sum(seq_lens)
        rng = np.random.default_rng(123)
        packed = rng.integers(0, 255, size=(total_tok, WIN_ROW_BYTES), dtype=np.uint8)
        layer = 3

        # Clear win_ring for these slots first
        for s in slots:
            bridge.win_ring[layer, s, :, :] = 0

        # Execute GPU race-guarded parallel prefill write
        bridge.prefill_write_win_ring_guarded(packed, seq_lens, start_positions, slots, layer_idx=layer)

        # Verify bit-exact equivalence against sequential token-by-token writes
        off = 0
        for slen, sp, slot_id in zip(seq_lens, start_positions, slots):
            expected_ring = np.zeros((WIN_SIZE, WIN_ROW_BYTES), dtype=np.uint8)
            for lt in range(slen):
                expected_ring[(sp + lt) & 127] = packed[off + lt]
            # Check all final min(slen, 128) written ring positions match bit-exact
            final_pos = sp + slen - 1
            wlen = min(slen, WIN_SIZE)
            for j in range(wlen):
                rslot = (final_pos + 1 - wlen + j) & 127
                np.testing.assert_array_equal(
                    bridge.win_ring[layer, slot_id, rslot],
                    expected_ring[rslot],
                    err_msg=f"Prefill win_ring race detected for seq_len={slen}, start_pos={sp}, rslot={rslot}",
                )
            off += slen
    finally:
        for s in slots:
            bridge.free_slot(s)


# ---------------------------------------------------------------------------
# 4. Strict Layer Stage Order & FP32 Compressor + Layer-0 Slot 6 Engram Hist
# ---------------------------------------------------------------------------

def test_strict_layer_stage_order_and_fp32_compressor(bridge: V41StatePoolBridge) -> None:
    # 4A. Strict stage ordering: Comp(FP32) -> UpdK(Slot 3) -> Idx -> Pool(Slot 2) -> Attn
    bridge.reset_layer_stages()

    # L0 (ratio=0): reject Comp, accept Attn
    with pytest.raises(RuntimeError):
        bridge.begin_layer_stage(0, LayerKvStage.COMP_DONE)
    bridge.begin_layer_stage(0, LayerKvStage.ATTN_DONE)

    # L2 (KV-source): must reject Pool before Idx, Attn before Pool, Idx before UpdK
    with pytest.raises(RuntimeError):
        bridge.begin_layer_stage(2, LayerKvStage.UPDK_DONE)
    bridge.begin_layer_stage(2, LayerKvStage.COMP_DONE)
    with pytest.raises(RuntimeError):
        bridge.begin_layer_stage(2, LayerKvStage.IDX_DONE)
    bridge.begin_layer_stage(2, LayerKvStage.UPDK_DONE)
    with pytest.raises(RuntimeError):
        bridge.begin_layer_stage(2, LayerKvStage.POOL_DONE)
    bridge.begin_layer_stage(2, LayerKvStage.IDX_DONE)
    with pytest.raises(RuntimeError):
        bridge.begin_layer_stage(2, LayerKvStage.ATTN_DONE)
    bridge.begin_layer_stage(2, LayerKvStage.POOL_DONE)
    bridge.begin_layer_stage(2, LayerKvStage.ATTN_DONE)

    # 4B. Exact FP32 ratio=2 Compressor (0.00e+00 / <= 1e-6 error!) + Engram Hist L0 shift
    slots = [bridge.allocate_slot() for _ in range(4)]
    try:
        rng = np.random.default_rng(77)
        kv0 = rng.normal(0.0, 2.0, size=(4, HEAD_DIM)).astype(np.float32)
        g0 = rng.normal(0.0, 1.5, size=(4, HEAD_DIM)).astype(np.float32)
        kv1 = rng.normal(0.0, 2.0, size=(4, HEAD_DIM)).astype(np.float32)
        g1 = rng.normal(0.0, 1.5, size=(4, HEAD_DIM)).astype(np.float32)

        # Even token (pos = 0): writes float32 partials into Slots 4/5
        for s in slots:
            bridge.slot_pos[s] = 0
        bridge.compressor_ratio2_fp32(kv0, g0, ratio2_idx=0, active_slots=slots)
        for idx, s in enumerate(slots):
            np.testing.assert_array_equal(bridge.partial_kv_fp32[s, 0, 0], kv0[idx])
            np.testing.assert_array_equal(bridge.partial_gate_fp32[s, 0, 0], g0[idx])

        # Odd token (pos = 1): combines partial[0] + current in exact FP32
        for s in slots:
            bridge.slot_pos[s] = 1
        got_pooled = bridge.compressor_ratio2_fp32(kv1, g1, ratio2_idx=0, active_slots=slots)
        m = np.maximum(g0, g1)
        w0 = np.exp(g0 - m)
        w1 = np.exp(g1 - m)
        ref_pooled = (w0 * kv0 + w1 * kv1) / (w0 + w1)
        max_abs = float(np.max(np.abs(got_pooled - ref_pooled)))
        assert max_abs <= 1e-6, f"FP32 compressor drift {max_abs:.3e} > 1e-6"

        # Layer-0 Slot 6 engram_hist[slot][3] int64 shift from [-1, -1, -1]
        for s in slots:
            assert bridge.engram_hist[s].tolist() == [-1, -1, -1]
        bridge.update_engram_hist_l0([101, 201, 301, 401], active_slots=slots)
        bridge.update_engram_hist_l0([102, 202, 302, 402], active_slots=slots)
        bridge.update_engram_hist_l0([103, 203, 303, 403], active_slots=slots)
        bridge.update_engram_hist_l0([104, 204, 304, 404], active_slots=slots)
        for idx, s in enumerate(slots):
            base = (idx + 1) * 100
            assert bridge.engram_hist[s].tolist() == [base + 2, base + 3, base + 4]
    finally:
        for s in slots:
            bridge.free_slot(s)


# ---------------------------------------------------------------------------
# 5. Mixed 8-Start Parity ({0, 1, 17, 127, 128, 8192, 1048576, 1048589})
#    Across ALL Live-Proven Kernels (Raw <= 1 BF16 ULP, Epilogue <= 1 E4M3 ULP, 0 OOB)
# ---------------------------------------------------------------------------

def _auto_sk_for_layer(B: int, layer_idx: int, max_pos: int, all_c_len_zero: bool) -> int:
    """Exact Python mirror of select_decode_attn_regime() SK formula for ALL B in [1..256] (DEV-17)."""
    ratio = layer_compress_ratio(layer_idx)
    if (ratio == 0 or all_c_len_zero) and B <= 8:
        if max_pos < 16:
            return 1
        return max(1, min(8, (80 + 4 * B - 1) // (4 * B)))
    if B <= 4:
        if B == 1:
            return 1 if max_pos <= 127 else (8 if max_pos >= 512 else 5)
        return 4 if B == 2 else 2
    if B <= 8:
        return 10
    if B <= 48:
        return max(2, min(10, 128 // B))
    return 1


def test_mixed_8starts_decode_attn_parity_all_regimes(bridge: V41StatePoolBridge) -> None:
    _populate_deterministic_pool(bridge, n_pages_init=256)
    B = len(MIXED_STARTS_8)
    # Use sparse non-identity active_slots to verify StepHeader::active_slots indirection!
    active_slots = [3, 11, 29, 64, 101, 155, 200, 251]
    q_u16, sink, cos, sin = _make_q_sink_rope(B, MIXED_STARTS_8)

    # Populate layer-major page_table[4, slot, lpage] incl. lpage = 8192 for pos=1048576 & 1048589!
    bridge.topk_idx[:B, :] = -1
    for b, (slot_id, pos) in enumerate(zip(active_slots, MIXED_STARTS_8)):
        bridge.slot_pos[slot_id] = pos
        for src in range(NUM_KV_SRC_LAYERS):
            ratio = 2 if src < 3 else 1
            avail = (pos + 1) // ratio
            if avail > 0:
                max_lp = (avail - 1) >> 7
                # Populate pages 0..min(max_lp, 64) AND high page max_lp (8192 at 1M!)
                for lp in range(min(max_lp + 1, 65)):
                    bridge.page_table[src, slot_id, lp] = (slot_id * 17 + lp * 13 + src * 7) & 255
                bridge.page_table[src, slot_id, max_lp] = (slot_id * 19 + src * 11 + 5) & 255

        # Populate topk_idx with valid entries including 1048576 & 1048589 PLUS intentional -1 masks
        max_avail_r1 = pos + 1
        for k in range(IDX_TOPK):
            if k % 31 == 0 and k > 0:
                bridge.topk_idx[b, k] = -1  # intentional masked entry!
            elif pos >= 1048576 and k == 511:
                bridge.topk_idx[b, k] = pos  # hits page 8192!
            elif k < max_avail_r1:
                # Keep logical pages within populated [0..64] or max_lp
                if max_avail_r1 > 8192 and (k & 7) == 0:
                    bridge.topk_idx[b, k] = max_avail_r1 - 1 - (k & 127)
                else:
                    bridge.topk_idx[b, k] = (k * 37 + b * 13) % min(max_avail_r1, 64 * 128)
            else:
                bridge.topk_idx[b, k] = -1

    test_cases = [
        # (label, layer_idx, regime, sk, do_epilogue)
        ("L0_bk16_hg4_raw",      0,  DecodeAttnRegime.BK16_HG4_SWA,  2, False),
        ("L0_bk16_hg4_epi",      0,  DecodeAttnRegime.BK16_HG4_SWA,  2, True),
        ("L0_A1_bk64_raw",       0,  DecodeAttnRegime.A1_BK64_SK1,   1, False),
        ("L2_reg_alu_SK4_raw",   2,  DecodeAttnRegime.REG_ALU_SK,    4, False),
        ("L2_reg_alu_SK4_epi",   2,  DecodeAttnRegime.REG_ALU_SK,    4, True),
        ("L2_nax_h64_SK4_raw",   2,  DecodeAttnRegime.NAX_H64_BK64,  4, False),
        ("L2_nax_h64_SK4_epi",   2,  DecodeAttnRegime.NAX_H64_BK64,  4, True),
        ("L2_bk128_SK1_raw",     2,  DecodeAttnRegime.BK128_VEC_SK1, 1, False),
        ("L2_A1_bk64_SK1_raw",   2,  DecodeAttnRegime.A1_BK64_SK1,   1, False),
        ("L2_A1_bk64_SK1_epi",   2,  DecodeAttnRegime.A1_BK64_SK1,   1, True),
        ("L20_reg_alu_SK1_raw",  20, DecodeAttnRegime.REG_ALU_SK,    1, False),
        ("L20_reg_alu_SK8_raw",  20, DecodeAttnRegime.REG_ALU_SK,    8, False),
        ("L20_reg_alu_SK8_epi",  20, DecodeAttnRegime.REG_ALU_SK,    8, True),
        ("L20_nax_h64_SK1_raw",  20, DecodeAttnRegime.NAX_H64_BK64,  1, False),
        ("L20_nax_h64_SK1_epi",  20, DecodeAttnRegime.NAX_H64_BK64,  1, True),
        ("L20_nax_h64_SK10_raw", 20, DecodeAttnRegime.NAX_H64_BK64, 10, False),
        ("L20_nax_h64_SK10_epi", 20, DecodeAttnRegime.NAX_H64_BK64, 10, True),
        ("L20_bk128_SK1_raw",    20, DecodeAttnRegime.BK128_VEC_SK1, 1, False),
        ("L20_bk128_SK1_epi",    20, DecodeAttnRegime.BK128_VEC_SK1, 1, True),
        ("L20_A1_bk64_SK1_raw",  20, DecodeAttnRegime.A1_BK64_SK1,   1, False),
        ("L20_A1_bk64_SK1_epi",  20, DecodeAttnRegime.A1_BK64_SK1,   1, True),
        ("L20_AUTO_epi",         20, DecodeAttnRegime.AUTO,          0, True),
    ]

    ref_cache: dict[tuple[int, bool, bool], np.ndarray] = {}
    print()
    for label, layer_idx, regime, sk, do_epi in test_cases:
        round_p = (regime != DecodeAttnRegime.REG_ALU_SK)
        key = (layer_idx, do_epi, round_p)
        if key not in ref_cache:
            ref_cache[key] = cpu_reference_decode_attn(
                bridge, q_u16, sink, cos, sin, layer_idx, active_slots, do_epi, round_p_bf16=round_p
            )
        ref = ref_cache[key]
        got = bridge.decode_attention(
            q_u16, sink, cos, sin, layer_idx,
            active_slots=active_slots,
            do_epilogue=do_epi,
            override_regime=regime,
            override_sk=sk,
        )

        got_f = bf16_u16_to_f32(got)
        ref_f = bf16_u16_to_f32(ref)
        assert np.all(np.isfinite(got_f)), f"{label}: NaN/Inf detected!"

        abs_err = np.abs(got_f - ref_f)
        ulps = bf16_ulp_diff(got, ref)
        # Global SK=1 oracle metrics (decode_layer.py:418-463)
        sig_global = abs_err > 1e-3
        sig_major = sig_global & (np.maximum(np.abs(got_f), np.abs(ref_f)) >= 0.25)
        max_ulp_major = int(ulps[sig_major].max()) if np.any(sig_major) else 0
        pct_exact = 100.0 * float(np.mean(got == ref))
        rel_l2 = float(np.linalg.norm(got_f - ref_f) / max(float(np.linalg.norm(ref_f)), 1e-12))

        is_splitk_nax = (
            (sk > 1 and round_p and layer_idx >= 2)
            or (regime == DecodeAttnRegime.AUTO and B > 4 and B <= 48 and layer_idx >= 2)
        )
        max_pos = max(int(bridge.slot_pos[s]) for s in active_slots)
        all_cz = all(compute_c_len(int(bridge.slot_pos[s]), layer_compress_ratio(layer_idx)) == 0 for s in active_slots)
        sk_eff = sk if sk > 0 else _auto_sk_for_layer(B, layer_idx, max_pos, all_cz)
        if is_splitk_nax:
            # Exact Split-K BK=64 oracle for strict 0-1 ULP verification on every element (DEV-13/DEV-18)
            ref_sk = cpu_reference_decode_attn(
                bridge, q_u16, sink, cos, sin, layer_idx, active_slots, do_epi,
                round_p_bf16=True, split_k=sk_eff, tile_bk=64, tile_online=True,
            )
            ref_sk_f = bf16_u16_to_f32(ref_sk)
            ulps_sk = bf16_ulp_diff(got, ref_sk)
            sig_sk = np.abs(got_f - ref_sk_f) > 1e-3
            max_ulp_sig = int(ulps_sk[sig_sk].max()) if np.any(sig_sk) else 0
        else:
            max_ulp_sig = int(ulps[sig_global].max()) if np.any(sig_global) else 0

        if not do_epi:
            pct_le1 = 100.0 * float(np.mean((ulps <= 1) | (abs_err <= 1e-3)))
            print(
                f"  [PARITY-RAW] {label:22s}: max_ulp_sig={max_ulp_sig:2d} (global_major={max_ulp_major:2d}), "
                f"pct_exact={pct_exact:6.2f}%, pct_le1={pct_le1:6.3f}%, rel_l2={rel_l2:.3e}"
            )
            assert max_ulp_sig <= 1, f"{label}: max BF16 ULP {max_ulp_sig} > 1"
            if is_splitk_nax:
                assert max_ulp_major <= 4, f"{label}: global major-val max BF16 ULP {max_ulp_major} > 4"
                assert pct_le1 >= 99.90, f"{label}: pct_le1 {pct_le1:.4f}% < 99.90%"
                assert rel_l2 <= 5e-4, f"{label}: rel_l2 {rel_l2:.3e} > 5e-4"
            else:
                assert pct_le1 >= 99.99, f"{label}: pct_le1 {pct_le1:.4f}% < 99.99%"
        else:
            # 1 E4M3FN ULP = 2^(7-3) = 16 BF16 ULPs (exact)
            pct_le1_e4m3 = 100.0 * float(np.mean((ulps <= 16) | (abs_err <= 1e-3)))
            print(
                f"  [PARITY-EPI] {label:22s}: max_ulp_sig={max_ulp_sig:2d} (global_major={max_ulp_major:2d}), "
                f"pct_exact={pct_exact:6.2f}%, pct_le1_e4m3={pct_le1_e4m3:6.3f}%, rel_l2={rel_l2:.3e}"
            )
            assert max_ulp_sig <= 16, f"{label}: max epilogue BF16 ULP {max_ulp_sig} > 16 (1 E4M3 ULP)"
            assert pct_le1_e4m3 >= 99.95, f"{label}: pct_le1_e4m3 {pct_le1_e4m3:.4f}% < 99.95%"
            if is_splitk_nax:
                assert max_ulp_major <= 16, f"{label}: global major-val max epilogue BF16 ULP {max_ulp_major} > 16"
                assert rel_l2 <= 1e-3, f"{label}: rel_l2 {rel_l2:.3e} > 1e-3"


# ---------------------------------------------------------------------------
# 5B. Exhaustive Live GPU Sweep Over EVERY Integer B = 1..256 (DEV-04 Guard)
# ---------------------------------------------------------------------------

def test_exhaustive_all_batch_sizes_1_to_256_gpu(bridge: V41StatePoolBridge) -> None:
    """Sweeps EVERY SINGLE integer B in [1..256] live on M5 Ultra GPU through AUTO regime selection
    and `encode_decode_attention` (DEV-04 regression guard — zero Split-K slice overflows possible).
    """
    _populate_deterministic_pool(bridge, n_pages_init=256)
    lpages = np.arange(MAX_PAGES_PER_SEQ, dtype=np.int32)[None, None, :]
    slots = np.arange(MAX_BATCH, dtype=np.int32)[None, :, None]
    srcs = np.arange(NUM_KV_SRC_LAYERS, dtype=np.int32)[:, None, None]
    bridge.page_table[:, :, :] = ((slots * 61 + lpages * 13 + srcs * 7) & 255).astype(np.int32)

    positions = [MIXED_STARTS_8[b % 8] for b in range(MAX_BATCH)]
    for b, pos in enumerate(positions):
        bridge.slot_pos[b] = pos
        max_comp = pos + 1
        for k in range(IDX_TOPK):
            if pos >= 1048576 and k == 511:
                bridge.topk_idx[b, k] = pos
            elif k < max_comp:
                bridge.topk_idx[b, k] = (k * 37 + b * 13) % min(max_comp, 64 * 128)
            else:
                bridge.topk_idx[b, k] = -1

    q_full, sink, cos_full, sin_full = _make_q_sink_rope(MAX_BATCH, positions)

    # Audit critical boundary batch sizes (including DEV-04 old overflow range B=13..48)
    parity_check_batches = {1, 4, 5, 8, 9, 12, 13, 16, 17, 31, 32, 33, 42, 43, 47, 48, 49, 64, 96, 97, 128, 256}
    ref_full_l20_tile64 = cpu_reference_decode_attn(
        bridge, q_full, sink, cos_full, sin_full, layer_idx=20,
        active_slots=list(range(MAX_BATCH)), do_epilogue=True, round_p_bf16=True,
        split_k=1, tile_bk=64, tile_online=True,
    )
    ref_l20_fp32p = cpu_reference_decode_attn(
        bridge, q_full[:4], sink, cos_full[:4], sin_full[:4], layer_idx=20,
        active_slots=list(range(4)), do_epilogue=True, round_p_bf16=False,
    )

    # Sweep ALL 256 integer batch sizes live on GPU (L20 ratio=1 + L0 ratio=0 at boundaries)
    for B in range(1, MAX_BATCH + 1):
        out = bridge.decode_attention(
            q_full[:B], sink, cos_full[:B], sin_full[:B],
            layer_idx=20, active_slots=list(range(B)),
            do_epilogue=True, override_regime=DecodeAttnRegime.AUTO,
        )
        out_f = bf16_u16_to_f32(out)
        assert out.shape == (B, NUM_HEADS, HEAD_DIM)
        assert np.all(np.isfinite(out_f)), f"Non-finite output at B={B} (L20 AUTO)"

        if B in parity_check_batches:
            if B <= 4:
                ref_b = ref_l20_fp32p[:B]
            elif B <= 48:
                sk_b = _auto_sk_for_layer(B, 20, max(positions[:B]), False)
                ref_b = cpu_reference_decode_attn(
                    bridge, q_full[:B], sink, cos_full[:B], sin_full[:B], layer_idx=20,
                    active_slots=list(range(B)), do_epilogue=True, round_p_bf16=True,
                    split_k=sk_b, tile_bk=64, tile_online=True,
                )
            elif B <= 96:
                ref_b = cpu_reference_decode_attn(
                    bridge, q_full[:B], sink, cos_full[:B], sin_full[:B], layer_idx=20,
                    active_slots=list(range(B)), do_epilogue=True, round_p_bf16=True,
                    split_k=1, tile_bk=128, tile_online=True,
                )
            else:
                ref_b = ref_full_l20_tile64[:B]
            ref_f = bf16_u16_to_f32(ref_b)
            ulps = bf16_ulp_diff(out, ref_b)
            abs_err = np.abs(out_f - ref_f)
            sig = abs_err > 1e-3
            max_ulp_exact = int(ulps[sig].max()) if np.any(sig) else 0
            pct_le1_e4m3 = 100.0 * float(np.mean((ulps <= 16) | (abs_err <= 1e-3)))
            rel_l2 = float(np.linalg.norm(out_f - ref_f) / max(float(np.linalg.norm(ref_f)), 1e-12))
            assert max_ulp_exact <= 16, f"B={B}: exact max_ulp={max_ulp_exact} > 16 (1 E4M3 ULP)"
            assert pct_le1_e4m3 >= 99.99, f"B={B}: pct_le1_e4m3={pct_le1_e4m3:.4f}% < 99.99%"
            assert rel_l2 <= 1e-3, f"B={B}: rel_l2={rel_l2:.3e} > 1e-3"

    # Also verify L0 (ratio=0, C_LEN==0) across all B=1..16 + regime boundaries up to 256
    for B in list(range(1, 17)) + [32, 48, 49, 64, 96, 97, 128, 256]:
        out0 = bridge.decode_attention(
            q_full[:B], sink, cos_full[:B], sin_full[:B],
            layer_idx=0, active_slots=list(range(B)),
            do_epilogue=True, override_regime=DecodeAttnRegime.AUTO,
        )
        assert np.all(np.isfinite(bf16_u16_to_f32(out0))), f"Non-finite output at B={B} (L0 AUTO)"

    print(f"\n[P2-DEV04] Exhaustive live GPU sweep B=1..256 (all 256 batch sizes, 22 boundary parity checks) PASS!")


# ---------------------------------------------------------------------------
# 5C. Paired KV/Idx Page Pool, Per-Slab Residency Sets & Shared Runtime Injection (DEV-09 / DEV-17)
# ---------------------------------------------------------------------------

def test_paired_kv_idx_page_cap_enforcement_and_set23_budget(bridge: V41StatePoolBridge) -> None:
    # Mismatched KV/Idx page capacities must be rejected immediately (never silently skipped during COW!)
    with pytest.raises(RuntimeError, match="n_idx_pages_cap"):
        V41StatePoolBridge(n_kv_pages_cap=256, n_idx_pages_cap=128)

    # Set 23 (StatePool) size must be invariant regardless of n_kv_pages_cap (refcounts live in Set 24, safe at 4M pages!)
    # Under O3B-P6 Design B Grouped Lazy POT Slabs:
    #   - KV slabs 0..2 group into Set 20, slabs 3..4 group into Set 21 (<= 2 KV residency sets)
    #   - All Idx slabs group into Set 22 (1 Idx residency set)
    #   - bPageRefcount is allocated upfront at 655,360 pages (2.50 MiB) in Set 24 (constant scratch_set_bytes!)
    small = V41StatePoolBridge(n_kv_pages_cap=512, n_idx_pages_cap=512, kv_slab_shift=7, idx_slab_shift=8)
    try:
        m_small = small.metrics()
        m_large = bridge.metrics()
        assert m_small.state_pool_set_bytes == m_large.state_pool_set_bytes
        assert m_small.state_pool_set_bytes <= STATE_POOL_CAP_BYTES
        assert m_large.scratch_set_bytes >= m_small.scratch_set_bytes  # bPageRefcount upfront in Set 24, NOT Set 23!
        kv_sets, idx_sets = small.slab_residency_counts()
        assert kv_sets in (1, 2), f"Expected 1..2 Design-B grouped KV residency sets, got {kv_sets}"
        assert idx_sets == 1, f"Expected 1 Design-B grouped Idx residency set (slabs 0..1), got {idx_sets}"
    finally:
        small.close()

    # Verify DEV-09 shared MTLDevice + MTL4CommandQueue + MTL4Compiler injection live on M5 Ultra GPU
    V41StatePoolBridge.verify_shared_runtime_injection()


# ---------------------------------------------------------------------------
# 5D. Explicit Zero Output on pos < 0 Across ALL SK=1 and SK>1 Kernels (DEV-17)
# ---------------------------------------------------------------------------

def test_pos_negative_zeroes_output_all_kernels(bridge: V41StatePoolBridge) -> None:
    """Verifies that pos < 0 (empty slot) explicitly zeroes out_bf across ALL 5 decode kernels
    (never leaving stale data in out_bf on SK==1 early exit!).
    """
    _populate_deterministic_pool(bridge, n_pages_init=64)
    q, sink, cos, sin = _make_q_sink_rope(2, [17, 17])

    # Step 1: Pre-dirty bOutBf with non-zero output from a valid pos=17 call
    bridge.slot_pos[0] = 17
    bridge.slot_pos[1] = 17
    dirty = bridge.decode_attention(
        q, sink, cos, sin, layer_idx=0, active_slots=[0, 1],
        do_epilogue=False, override_regime=DecodeAttnRegime.A1_BK64_SK1, override_sk=1,
    )
    assert np.any(dirty != 0), "Pre-dirty call must produce non-zero output"

    # Step 2: Set slot_pos = -1 and verify EVERY kernel zeroes out_bf bit-for-bit!
    bridge.slot_pos[0] = -1
    bridge.slot_pos[1] = -1
    cases = [
        (DecodeAttnRegime.REG_ALU_SK,    1, False),
        (DecodeAttnRegime.REG_ALU_SK,    1, True),
        (DecodeAttnRegime.BK16_HG4_SWA,  1, False),
        (DecodeAttnRegime.BK16_HG4_SWA,  1, True),
        (DecodeAttnRegime.NAX_H64_BK64,  1, False),
        (DecodeAttnRegime.NAX_H64_BK64,  1, True),
        (DecodeAttnRegime.NAX_H64_BK64,  4, True),
        (DecodeAttnRegime.BK128_VEC_SK1, 1, False),
        (DecodeAttnRegime.BK128_VEC_SK1, 1, True),
        (DecodeAttnRegime.A1_BK64_SK1,   1, False),
        (DecodeAttnRegime.A1_BK64_SK1,   1, True),
    ]
    for regime, sk, do_epi in cases:
        # Re-dirty bOutBf right before each empty-slot test to guarantee zero stale bleed-through!
        bridge.slot_pos[0] = 17
        bridge.slot_pos[1] = 17
        _ = bridge.decode_attention(
            q, sink, cos, sin, layer_idx=0, active_slots=[0, 1],
            do_epilogue=False, override_regime=DecodeAttnRegime.A1_BK64_SK1, override_sk=1,
        )
        bridge.slot_pos[0] = -1
        bridge.slot_pos[1] = -1
        got = bridge.decode_attention(
            q, sink, cos, sin, layer_idx=0, active_slots=[0, 1],
            do_epilogue=do_epi, override_regime=regime, override_sk=sk,
        )
        assert np.all((got & np.uint16(0x7FFF)) == 0), (
            f"Stale non-zero output detected on pos=-1 for {regime.name} SK={sk} epi={do_epi}!"
        )


# ---------------------------------------------------------------------------
# 6. COW Trailing Partial-Page Clone & Odd-Token Prefix-Cache Bit-Exactness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seq_len", [1, 131, 257, 8209])
def test_cow_trailing_partial_page_and_odd_token_prefix_cache_bit_exact(
    bridge: V41StatePoolBridge, seq_len: int
) -> None:
    parent = bridge.allocate_slot()
    child = bridge.allocate_slot()
    fresh = bridge.allocate_slot()
    try:
        rng = np.random.default_rng(1000 + seq_len)
        pos = seq_len - 1
        bridge.slot_pos[parent] = pos
        bridge.slot_pos[fresh] = pos

        # Populate Layer-0 Slot 6 engram_hist
        hist_vals = np.array([11, 22, 33 + seq_len], dtype=np.int64)
        bridge.engram_hist[parent] = hist_vals
        bridge.engram_hist[fresh] = hist_vals

        # Populate private win_ring across layers
        wlen = compute_win_len(pos)
        win_rows = rng.integers(0, 128, size=(NUM_LAYERS, wlen, WIN_ROW_BYTES), dtype=np.uint8)
        for l_idx in range(NUM_LAYERS):
            for j in range(wlen):
                rs = compute_win_slot(pos, j)
                bridge.win_ring[l_idx, parent, rs] = win_rows[l_idx, j]
                bridge.win_ring[l_idx, fresh, rs] = win_rows[l_idx, j]

        # Populate FP32 odd-token partials (Slots 4/5, row-0 only per UP6-P8)
        pkv = rng.normal(0.0, 1.0, size=(NUM_RATIO2_SRC_LAYERS, 1, HEAD_DIM)).astype(np.float32)
        pgt = rng.normal(0.0, 1.0, size=(NUM_RATIO2_SRC_LAYERS, 1, HEAD_DIM)).astype(np.float32)
        bridge.partial_kv_fp32[parent] = pkv
        bridge.partial_gate_fp32[parent] = pgt
        bridge.partial_kv_fp32[fresh] = pkv
        bridge.partial_gate_fp32[fresh] = pgt

        # Populate physical KV + Idx pages for all 4 KV sources
        ratios = (2, 2, 2, 1)
        parent_pages: dict[tuple[int, int], int] = {}
        expected_clones = 0
        expected_shared = 0
        for src, ratio in enumerate(ratios):
            comp_rows = seq_len // ratio
            if comp_rows == 0:
                continue
            n_pages = (comp_rows + PAGE_ROWS - 1) // PAGE_ROWS
            tail = comp_rows & (PAGE_ROWS - 1)
            for lp in range(n_pages):
                p_parent = bridge.alloc_kv_page()
                p_fresh = bridge.alloc_kv_page()
                page_kv = rng.integers(0, 127, size=(PAGE_ROWS, COMP_ROW_BYTES), dtype=np.uint8)
                page_idx = rng.integers(0, 127, size=(PAGE_ROWS, 68), dtype=np.uint8)
                bridge.kv_page_view(p_parent)[:, :] = page_kv
                bridge.idx_page_view(p_parent)[:, :] = page_idx
                bridge.kv_page_view(p_fresh)[:, :] = page_kv
                bridge.idx_page_view(p_fresh)[:, :] = page_idx
                bridge.set_page_table_entry(src, parent, lp, p_parent)
                bridge.set_page_table_entry(src, fresh, lp, p_fresh)
                parent_pages[(src, lp)] = p_parent
                if lp + 1 == n_pages and tail != 0:
                    expected_clones += 1
                else:
                    expected_shared += 1

        # Execute COW fork: parent -> child
        receipt = bridge.fork_slot_cow(parent, child, seq_len)
        assert receipt.restored_odd_partials is ((seq_len & 1) == 1)
        assert receipt.cloned_trailing_pages == expected_clones
        assert receipt.shared_pages == expected_shared

        # Verify refcounts & COW trailing partial-page isolation
        for src, ratio in enumerate(ratios):
            comp_rows = seq_len // ratio
            if comp_rows == 0:
                continue
            n_pages = (comp_rows + PAGE_ROWS - 1) // PAGE_ROWS
            tail = comp_rows & (PAGE_ROWS - 1)
            for lp in range(n_pages):
                p_par = bridge.get_page_table_entry(src, parent, lp)
                p_chi = bridge.get_page_table_entry(src, child, lp)
                if lp + 1 == n_pages and tail != 0:
                    assert p_chi != p_par, f"Trailing partial page must be COW-cloned (src={src}, lp={lp})"
                    assert bridge.kv_page_refcount(p_chi) == 1
                    assert bridge.kv_page_refcount(p_par) == 1
                    np.testing.assert_array_equal(
                        bridge.kv_page_view(p_chi)[:tail], bridge.kv_page_view(p_par)[:tail]
                    )
                    np.testing.assert_array_equal(
                        bridge.idx_page_view(p_chi)[:tail], bridge.idx_page_view(p_par)[:tail]
                    )
                    # Mutating child's cloned trailing KV & Idx pages must NOT corrupt parent!
                    sentinel = np.full(COMP_ROW_BYTES, 0x5A, dtype=np.uint8)
                    bridge.kv_page_view(p_chi)[tail] = sentinel
                    assert not np.array_equal(bridge.kv_page_view(p_par)[tail], sentinel)
                    idx_sentinel = np.full(68, 0x5A, dtype=np.uint8)
                    bridge.idx_page_view(p_chi)[tail] = idx_sentinel
                    assert not np.array_equal(bridge.idx_page_view(p_par)[tail], idx_sentinel)
                else:
                    assert p_chi == p_par, f"Full page must be zero-copy shared (src={src}, lp={lp})"
                    assert bridge.kv_page_refcount(p_par) == 2

        # Resume next decode token (pos = seq_len, which is EVEN for odd seq_len -> completes ratio=2 pair!)
        next_pos = seq_len
        bridge.slot_pos[child] = next_pos
        bridge.slot_pos[fresh] = next_pos

        kv_next = rng.normal(0.0, 1.0, size=(2, HEAD_DIM)).astype(np.float32)
        gt_next = rng.normal(0.0, 1.0, size=(2, HEAD_DIM)).astype(np.float32)
        kv_next[1] = kv_next[0]
        gt_next[1] = gt_next[0]
        # Verify odd-token compressor resume on child vs fresh is 100% BIT-EXACT
        pooled_both = bridge.compressor_ratio2_fp32(kv_next, gt_next, ratio2_idx=0, active_slots=[child, fresh])
        np.testing.assert_array_equal(pooled_both[0], pooled_both[1])

        # Verify decode win_ring write + decode attention on child vs fresh is 100% BIT-EXACT (0 bit diffs!)
        new_win = rng.integers(0, 127, size=(2, WIN_ROW_BYTES), dtype=np.uint8)
        new_win[1] = new_win[0]
        bridge.decode_write_win_ring(new_win, layer_idx=20, active_slots=[child, fresh])
        # Parent's win_ring at (next_pos & 127) must remain untouched
        q2, sink, cos2, sin2 = _make_q_sink_rope(2, [next_pos, next_pos])
        q2[1] = q2[0]
        bridge.topk_idx[:2, :] = -1
        c_len = compute_c_len(next_pos, 1)
        for k in range(min(c_len, seq_len)):
            bridge.topk_idx[0, k] = k
            bridge.topk_idx[1, k] = k
        out2 = bridge.decode_attention(
            q2, sink, cos2, sin2, layer_idx=20, active_slots=[child, fresh], do_epilogue=True
        )
        np.testing.assert_array_equal(out2[0], out2[1])
    finally:
        bridge.free_slot(child)
        bridge.free_slot(fresh)
        bridge.free_slot(parent)


# ---------------------------------------------------------------------------
# 7. Live M5 Ultra 40-Layer Silicon Performance Gates (B=1 1M <= 1.4 ms, B=256 mixed <= 21 ms)
# ---------------------------------------------------------------------------

def test_40l_silicon_performance_gates(bridge: V41StatePoolBridge) -> None:
    _populate_deterministic_pool(bridge, n_pages_init=256)

    # Populate layer-major page_table for all 256 slots across all 16384 logical pages
    lpages = np.arange(MAX_PAGES_PER_SEQ, dtype=np.int32)[None, None, :]
    slots = np.arange(MAX_BATCH, dtype=np.int32)[None, :, None]
    srcs = np.arange(NUM_KV_SRC_LAYERS, dtype=np.int32)[:, None, None]
    bridge.page_table[:, :, :] = ((slots * 61 + lpages * 13 + srcs * 7) & 255).astype(np.int32)

    q_full, sink, cos_full, sin_full = _make_q_sink_rope(MAX_BATCH, [MIXED_STARTS_8[b % 8] for b in range(MAX_BATCH)])

    def _setup_positions(B: int, pos_list: Sequence[int]) -> None:
        bridge.topk_idx[:B, :] = -1
        for b in range(B):
            p = int(pos_list[b])
            bridge.slot_pos[b] = p
            max_comp = p + 1
            for k in range(IDX_TOPK):
                if p >= 1048576 and k == 511:
                    bridge.topk_idx[b, k] = p
                elif k < max_comp:
                    bridge.topk_idx[b, k] = (k * 1973 + b * 31) % max_comp
                else:
                    bridge.topk_idx[b, k] = -1

    print()

    # M5 Ultra GPU DVFS burn-in (real decode runs continuously at full GPU P-state after dense/MoE layers)
    _setup_positions(256, [MIXED_STARTS_8[b % 8] for b in range(256)])
    _ = bridge.benchmark_40l(
        q_full, sink, cos_full, sin_full, do_epilogue=True, warmup_iters=2, bench_iters=6
    )

    # Gate 1: B=1, 1M context (640 keys, 40L, WITH fused epilogue) <= 1.4 ms
    _setup_positions(1, [1048576])
    r_b1_1m = bridge.benchmark_40l(
        q_full[:1], sink, cos_full[:1], sin_full[:1], do_epilogue=True, warmup_iters=4, bench_iters=20
    )
    print(
        f"  [BENCH-40L] B=1   1M    (AUTO L0={r_b1_1m.regime_l0.name}, L2={r_b1_1m.regime_l2.name}): "
        f"med={r_b1_1m.gpu_40l_med_ms:.3f} ms, min={r_b1_1m.gpu_40l_min_ms:.3f} ms "
        f"({r_b1_1m.gpu_per_layer_us:.1f} us/L) [GATE <= 1.400 ms]"
    )

    # Informational: B=1 pos=127 (128 keys)
    _setup_positions(1, [127])
    r_b1_127 = bridge.benchmark_40l(
        q_full[:1], sink, cos_full[:1], sin_full[:1], do_epilogue=True, warmup_iters=4, bench_iters=20
    )
    print(
        f"  [BENCH-40L] B=1   p=127 (AUTO L0={r_b1_127.regime_l0.name}, L2={r_b1_127.regime_l2.name}): "
        f"med={r_b1_127.gpu_40l_med_ms:.3f} ms, min={r_b1_127.gpu_40l_min_ms:.3f} ms "
        f"({r_b1_127.gpu_per_layer_us:.1f} us/L)"
    )

    # Intermediate regimes: B=8, B=32, B=64, B=128 mixed
    for B_mid in (8, 32, 64, 128):
        pos_m = [MIXED_STARTS_8[b % 8] for b in range(B_mid)]
        _setup_positions(B_mid, pos_m)
        rm = bridge.benchmark_40l(
            q_full[:B_mid], sink, cos_full[:B_mid], sin_full[:B_mid],
            do_epilogue=True, warmup_iters=3, bench_iters=12
        )
        print(
            f"  [BENCH-40L] B={B_mid:<3d} mixed (AUTO L0={rm.regime_l0.name}, L2={rm.regime_l2.name}): "
            f"med={rm.gpu_40l_med_ms:.3f} ms, min={rm.gpu_40l_min_ms:.3f} ms "
            f"({rm.gpu_per_layer_us:.1f} us/L)"
        )

    # Gate 2: B=256 mixed {0, 1, 17, 127, 128, 8192, 1048576, 1048589} (40L, WITH fused epilogue) <= 21.0 ms
    pos_256_mixed = [MIXED_STARTS_8[b % 8] for b in range(256)]
    _setup_positions(256, pos_256_mixed)
    r_b256_mix = bridge.benchmark_40l(
        q_full, sink, cos_full, sin_full, do_epilogue=True, warmup_iters=3, bench_iters=12
    )
    print(
        f"  [BENCH-40L] B=256 mixed (AUTO L0={r_b256_mix.regime_l0.name}, L2={r_b256_mix.regime_l2.name}): "
        f"med={r_b256_mix.gpu_40l_med_ms:.3f} ms, min={r_b256_mix.gpu_40l_min_ms:.3f} ms "
        f"({r_b256_mix.gpu_per_layer_us:.1f} us/L) [GATE <= 21.000 ms]"
    )

    # Informational: B=256 ALL-1M worst case
    _setup_positions(256, [1048576] * 256)
    r_b256_1m = bridge.benchmark_40l(
        q_full, sink, cos_full, sin_full, do_epilogue=True, warmup_iters=3, bench_iters=10
    )
    print(
        f"  [BENCH-40L] B=256 ALL1M (AUTO L0={r_b256_1m.regime_l0.name}, L2={r_b256_1m.regime_l2.name}): "
        f"med={r_b256_1m.gpu_40l_med_ms:.3f} ms, min={r_b256_1m.gpu_40l_min_ms:.3f} ms "
        f"({r_b256_1m.gpu_per_layer_us:.1f} us/L)"
    )

    assert r_b1_1m.gpu_40l_med_ms <= 1.4, f"B=1 1M 40L {r_b1_1m.gpu_40l_med_ms:.3f} ms > 1.4 ms gate!"
    assert r_b256_mix.gpu_40l_med_ms <= 21.0, f"B=256 mixed 40L {r_b256_mix.gpu_40l_med_ms:.3f} ms > 21.0 ms gate!"


# ---------------------------------------------------------------------------
# 8. Production oMLX DeepseekV41Cache Import/Export & MLX Entry Point Parity
# ---------------------------------------------------------------------------

def test_bridge_deepseek_v41_cache_import_export_and_mlx_entry(bridge: V41StatePoolBridge) -> None:
    import mlx.core as mx

    slot = bridge.allocate_slot()
    try:
        seq_len = 131  # Odd length: exercises circular win_ring wrap + ratio=2 partial_kv/gate + trailing partial page
        rng = np.random.default_rng(2026)
        fake_caches = []
        src_layers = {2: 2, 8: 2, 14: 2, 20: 1}
        for l_idx in range(NUM_LAYERS):
            slots_7 = [None] * 7
            slots_7[0] = np.array([seq_len], dtype=np.int32)
            slots_7[1] = rng.integers(0, 127, size=(1, WIN_SIZE, WIN_ROW_BYTES), dtype=np.uint8)
            if l_idx in src_layers:
                ratio = src_layers[l_idx]
                n_comp = seq_len // ratio
                slots_7[2] = rng.integers(0, 127, size=(1, n_comp, COMP_ROW_BYTES), dtype=np.uint8)
                slots_7[3] = rng.integers(0, 127, size=(1, n_comp, 68), dtype=np.uint8)
                if ratio == 2:
                    slots_7[4] = rng.normal(0.0, 1.0, size=(1, 1, HEAD_DIM)).astype(np.float32)
                    slots_7[5] = rng.normal(0.0, 1.0, size=(1, 1, HEAD_DIM)).astype(np.float32)
            if l_idx == 0:
                slots_7[6] = np.array([[7001, 7002, 7003]], dtype=np.int64)
            fake_caches.append(slots_7)

        imported_len = bridge.import_from_deepseek_v41_caches(fake_caches, slot)
        assert imported_len == seq_len

        snap = bridge.export_slot_snapshot(slot)
        assert snap["seq_len"] == seq_len
        assert snap["engram_hist"].tolist() == [7001, 7002, 7003]
        for l_idx in range(NUM_LAYERS):
            np.testing.assert_array_equal(snap["windows"][l_idx], fake_caches[l_idx][1][0])
        for s_i, l_idx in enumerate((2, 8, 14, 20)):
            np.testing.assert_array_equal(snap["pooled_by_src"][s_i], fake_caches[l_idx][2][0])
            np.testing.assert_array_equal(snap["idx_by_src"][s_i], fake_caches[l_idx][3][0])
        for r2_i, l_idx in enumerate((2, 8, 14)):
            np.testing.assert_array_equal(snap["partial_kv_fp32"][r2_i], fake_caches[l_idx][4][0])
            np.testing.assert_array_equal(snap["partial_gate_fp32"][r2_i], fake_caches[l_idx][5][0])

        # Verify MLX array entry point matches raw uint16 decode_attention bit-for-bit
        q_u16, sink, cos, sin = _make_q_sink_rope(1, [seq_len - 1])
        bridge.topk_idx[0, :] = -1
        for k in range(seq_len):
            bridge.topk_idx[0, k] = k
        out_np = bridge.decode_attention(q_u16, sink, cos, sin, layer_idx=20, active_slots=[slot], do_epilogue=True)
        out_mlx = bridge.batched_decode_attention_mlx(
            mx.array(q_u16, dtype=mx.uint16).view(mx.bfloat16),
            mx.array(sink, dtype=mx.float32),
            mx.array(cos, dtype=mx.float32),
            mx.array(sin, dtype=mx.float32),
            layer_idx=20,
            active_slots=[slot],
            do_epilogue=True,
        )
        mx.eval(out_mlx)
        got_u16 = np.asarray(out_mlx.view(mx.uint16))
        np.testing.assert_array_equal(got_u16, out_np)
    finally:
        bridge.free_slot(slot)
        mx.set_wired_limit(0)

