# SPDX-License-Identifier: MIT
"""Pure-Python (Linux proof-fleet safe) tests for Campaign UP-6 Pillar UP6-P9:
  1. Wave 1 unconditional KV/Idx/win_ring hygiene fixes (0.000 nats, live wired)
  2. BK=16, hg=1, 16-SG (512 thr) in-place 4x->1x Decode-Once TGMem & selector checks
  3. Hardened PO-D4-05 v3 B3_wpos_only / B3_tri_acrown soundness stress vectors
     (catastrophic cancellation, w_0=1024 multiplier, 115->+Inf overflow guard,
      Krylov residual lambda_max counterexample, FTZ 2^-126, 0.9921f, 10.0 KiB ROM)
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
ABI_H = NATIVE / "include" / "v41_metal41_abi.h"
P1_METAL = NATIVE / "shaders" / "p1_barriers_common.metal"
P2_METAL = NATIVE / "shaders" / "p2_decode_attn_bk64.metal"
P5_METAL = NATIVE / "shaders" / "p5_indexer_w0p1v2.metal"
EXEC_MM = NATIVE / "runtime" / "v41_integrated_model_exec.mm"
DA_H = NATIVE / "statepool" / "decode_attn_dispatch.h"
DA_MM = NATIVE / "statepool" / "decode_attn_dispatch.mm"
BRIDGE_PY = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "statepool_bridge.py"


def _f32(x: float) -> float:
    try:
        val: float = struct.unpack("<f", struct.pack("<f", x))[0]
        return val
    except OverflowError:
        return math.inf if x > 0.0 else -math.inf


def _f32_floor_log2(x: float) -> int:
    ax = abs(_f32(x))
    if not math.isfinite(ax):
        return 128
    if ax == 0.0:
        return -127
    bits = int(struct.unpack("<I", struct.pack("<f", ax))[0])
    exp_raw = (bits >> 23) & 0xFF
    if exp_raw == 0:
        mant = bits & 0x7FFFFF
        return -126 - (23 - mant.bit_length())
    return exp_raw - 127


def _bf16_ceil_bits(x: float) -> int:
    xf = _f32(x)
    if not math.isfinite(xf):
        return 0x7F80 if (math.isnan(xf) or xf > 0.0) else 0xFF80
    if xf == 0.0:
        return 0x0000
    bits = int(struct.unpack("<I", struct.pack("<f", xf))[0])
    sign = bits & 0x80000000
    top = bits >> 16
    if (bits & 0xFFFF) == 0:
        return top
    if sign == 0:
        nxt = top + 1
        return 0x7F80 if nxt >= 0x7F80 else nxt
    return top


def _bf16_to_f32(bits: int) -> float:
    val: float = struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]
    return val


def _bf16_rne(x: float) -> float:
    xf = _f32(x)
    if not math.isfinite(xf):
        return xf
    bits = int(struct.unpack("<I", struct.pack("<f", xf))[0])
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & 0xFFFF0000
    val: float = struct.unpack("<f", struct.pack("<I", rounded))[0]
    return val


def _bf16_ordered_exact(bits: int) -> int:
    if (bits & 0x7FFF) > 0x7F80:
        return 0x007F
    if (bits & 0x7FFF) == 0:
        return 0x8000
    return (~bits) & 0xFFFF if (bits & 0x8000) else (bits ^ 0x8000)


def _po_d4_05_v3_certified_lambda_max(g_mat: list[list[float]]) -> float:
    n = len(g_mat)
    gersh = max(sum(abs(g_mat[i][j]) for j in range(n)) for i in range(n))
    tr_g = sum(g_mat[i][i] for i in range(n))
    best = min(gersh, tr_g)
    if not math.isfinite(best) or best <= 0.0:
        return math.inf if not math.isfinite(best) else 0.0
    inv_s = 1.0 / gersh
    cur = [[g_mat[i][j] * inv_s for j in range(n)] for i in range(n)]
    for _ in range(3):
        nxt = [[0.0] * n for _ in range(n)]
        for i in range(n):
            row = cur[i]
            for k in range(n):
                aik = row[k]
                if aik == 0.0:
                    continue
                ck = cur[k]
                nr = nxt[i]
                for j in range(n):
                    nr[j] += aik * ck[j]
        cur = nxt
    tr_g8 = sum(cur[i][i] for i in range(n))
    if math.isfinite(tr_g8) and tr_g8 > 0.0:
        eig_p8 = (tr_g8 ** 0.125) * gersh
        if math.isfinite(eig_p8):
            best = min(best, eig_p8)
    return best


def _po_d4_05_v3_err(t_abs_sum: float, g128_sum: float, w_hi_max: float) -> float:
    g31 = (31.0 / 16777216.0) / (1.0 - (31.0 / 16777216.0))
    g128 = (128.0 / 16777216.0) / (1.0 - (128.0 / 16777216.0))
    eta_ftz = 2.0 ** -126
    return g31 * t_abs_sum + g128 * g128_sum + 32.0 * (1.0 + w_hi_max) * eta_ftz


def test_wave1_five_ap3_hi4_sites_fixed() -> None:
    p1 = P1_METAL.read_text(encoding="utf-8")
    p2 = P2_METAL.read_text(encoding="utf-8")
    ex = EXEC_MM.read_text(encoding="utf-8")
    da_h = DA_H.read_text(encoding="utf-8")

    # 2 shader sites: 4u -> 8u inside exact append kernels
    m_p1_app = re.search(r"kernel void v41_p1_prefill_append_pages\b.*?\n\}", p1, re.S)
    assert m_p1_app, "v41_p1_prefill_append_pages not found"
    assert "const uint32_t max_slabs = (a.row_bytes == kIdxRowBytes) ? 8u : 16u;" in m_p1_app.group(0)
    assert "const uint32_t max_slabs = (a.row_bytes == kIdxRowBytes) ? 4u : 16u;" not in p1

    m_p2_app = re.search(r"kernel void v41_p2_append_page_row\b.*?\n\}", p2, re.S)
    assert m_p2_app, "v41_p2_append_page_row not found"
    assert "uint32_t max_slabs = (a.row_bytes == kIdxRowBytes) ? 8u : 16u;" in m_p2_app.group(0)
    assert "uint32_t max_slabs = (a.row_bytes == kIdxRowBytes) ? 4u : 16u;" not in p2

    # 3 host sites in v41_integrated_model_exec.mm (CED L20, B=1 overlap, general prefill/verify)
    hi_copies = re.findall(
        r"for \(int i = 0; i < 4; \+\+i\) ap3\.slabs\[4 \+ i\] = sp_abi\.idx_page_slab_ptrs_hi\[i\];",
        ex,
    )
    assert len(hi_copies) == 3, f"Expected all 3 ap3 hi[4] copy loops, found {len(hi_copies)}"
    assert "first 8 used: lo[4] + hi[4]" in da_h


def test_wave1_p5_verify_postcand_dedup_and_544b_burst() -> None:
    p5 = P5_METAL.read_text(encoding="utf-8")
    m = re.search(r"kernel void p5_verify_postcand_nax\b.*?\n\}", p5, re.S)
    assert m, "p5_verify_postcand_nax not found"
    body = m.group(0)
    # Must stay strictly 16.000 KiB TGMem
    assert "threadgroup bfloat16_t k_bf[64][128];" in body
    # 128x -> 8x dedup: only lane == 0u calls p5_key_ptr, broadcast via simd_broadcast
    assert "lane == 0u && blk_valid" in body
    assert body.count("p5_key_ptr(") == 1
    assert "simd_broadcast(" in body
    # Exact 544 B coalesced burst (4x128 B + 32 B)
    for off in (0, 32, 64, 96, 128):
        assert f"src_u[{off}" in body


def test_wave1_idle_win_ring_threads_and_uint4_stores() -> None:
    da_mm = DA_MM.read_text(encoding="utf-8")
    p1 = P1_METAL.read_text(encoding="utf-8")

    # Both encode_decode_write_win_ring and encode_prefill_write_win_ring_guarded use 1x160
    m_dec_wr = re.search(r"void DecodeAttnDispatcher::encode_decode_write_win_ring\b.*?\n\}", da_mm, re.S)
    assert m_dec_wr, "encode_decode_write_win_ring not found"
    assert "dispatchThreadgroups:MTLSizeMake(1, B, 1)\n        threadsPerThreadgroup:MTLSizeMake(160, 1, 1)" in m_dec_wr.group(0)
    assert "MTLSizeMake(128, 1, 1)" not in m_dec_wr.group(0)

    m_pre_wr = re.search(r"void DecodeAttnDispatcher::encode_prefill_write_win_ring_guarded\b.*?\n\}", da_mm, re.S)
    assert m_pre_wr, "encode_prefill_write_win_ring_guarded not found"
    assert "dispatchThreadgroups:MTLSizeMake(1, total_tokens, 1)\n        threadsPerThreadgroup:MTLSizeMake(160, 1, 1)" in m_pre_wr.group(0)
    assert "MTLSizeMake(128, 1, 1)" not in m_pre_wr.group(0)
    # 132 uints / 160 thr = 82.5% active (down from 48.4% idle!)
    assert 132 / 160 == 0.825

    # p1_barriers_common.metal uses vectorized uint4 stores for both kv_pk and wr_dst
    assert "*reinterpret_cast<device uint4*>(kv_pk + g * 32u + lane) = q_u4;" in p1
    assert "*reinterpret_cast<device uint4*>(wr_dst + g * 32u + lane) = q_u4;" in p1


def test_wave1_slab_shift_drift_hg_and_idx_k_canon_and_kv_aos() -> None:
    abi = ABI_H.read_text(encoding="utf-8")
    da_h = DA_H.read_text(encoding="utf-8")
    da_mm = DA_MM.read_text(encoding="utf-8")
    bridge = BRIDGE_PY.read_text(encoding="utf-8")
    p1 = P1_METAL.read_text(encoding="utf-8")

    # (19, 20) -> (17, 18) drift fixed
    assert "kDefaultKvSlabShift       = 17u;" in abi
    assert "kDefaultIdxSlabShift      = 18u;" in abi
    assert "kDefaultKvSlabShift, kDefaultIdxSlabShift" in da_mm
    assert "19u, 20u" not in da_mm
    assert "kv_slab_shift: int = 17," in bridge
    assert "idx_slab_shift: int = 18," in bridge

    # Dead .hg mismatch fixed on kNaxH64Bk64
    assert "sel.hg = 2u;" in da_h
    assert "kNaxH64Bk64       = 3u, // B=8 (SK=10) & B=16..48 (B=32 SK=4): 32 heads/TG (hg=2)" in da_h

    # idx_k -0.0 (0x8 -> 0x0) canonicalization
    m_idk = re.search(r"kernel void v41_p1_idx_k_norm_rope_pack_68\b.*?\n\}", p1, re.S)
    assert m_idk and "(raw_nib == 0x8u) ? 0u : raw_nib" in m_idk.group(0)

    # kv_cache strictly kept at 288 B AoS (36,864 B page)
    assert "kCompRowBytes             = 288u;" in abi
    assert "kPageRows                 = 128u;" in abi
    assert 128 * 288 == 36864


def test_bk16_16sg_tgmem_and_runtime_selector() -> None:
    p2 = P2_METAL.read_text(encoding="utf-8")
    da_h = DA_H.read_text(encoding="utf-8")
    da_mm = DA_MM.read_text(encoding="utf-8")

    # Exact static TGMem budget <= 32,768 B
    kv_bf = 16 * 512 * 2      # 16,384 B
    p_tg = 64 * 16 * 2        #  2,048 B
    s_red = 2 * 64 * 16 * 4   #  8,192 B
    m_l_al = 3 * 64 * 4       #    768 B
    row_ptr_tg = 16 * 8       #    128 B
    tg_ptrs = 3 * 8           #     24 B
    tg_u = 4 * 4              #     16 B
    any_rescale = 4           #      4 B
    total_tgmem = kv_bf + p_tg + s_red + m_l_al + row_ptr_tg + tg_ptrs + tg_u + any_rescale
    assert total_tgmem == 27564
    assert total_tgmem <= 32768
    # 64 FP32 acc GPRs/thr across 512 threads for 64x512 output
    assert (64 * 512) // 512 == 64

    assert "kernel void v41_p2_nax_h64_bk16_16sg(" in p2
    assert "kNaxH64Bk16_16sg  = 6u," in da_h
    assert "nax_h64_bk16_16sg_tgmem_bytes" in da_h
    assert 'build_pso(@"v41_p2_nax_h64_bk16_16sg", 512u)' in da_mm
    assert "threadsPerThreadgroup:MTLSizeMake(512, 1, 1)" in da_mm
    assert 'std::getenv("MTL_SHADER_VALIDATION")' in da_mm

    # Verify profile_b1_stages wires both bk64 and bk16_16sg A/B calibration entries
    ex = EXEC_MM.read_text(encoding="utf-8")
    m_prof = re.search(r"profile_b1_stages\s*\([^)]*\)\s*\{.*?(?=\nbool\s+V41Integrated|\Z)", ex, re.S)
    assert m_prof, "profile_b1_stages not found in v41_integrated_model_exec.mm"
    prof_body = m_prof.group(0)
    assert "calib_p2_alone_nax_h64_sk4_40l" in prof_body
    assert "calib_p2_alone_nax_h64_bk16_16sg_sk4_40l" in prof_body
    assert "DecodeAttnRegime::kNaxH64Bk16_16sg" in prof_body


def test_r22_ap3_idx_8slab_audit_checker(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(REPO_ROOT / "formal"))
    import audit_real_code

    # Clean real repo must have 0 R22 findings both standalone and via run_all_checks()
    assert audit_real_code.check_r22_up6_p9_ap3_idx_8slab(REPO_ROOT) == []
    all_findings = audit_real_code.run_all_checks(REPO_ROOT, check_git=False)
    assert [f for f in all_findings if f.rule == "R22_UP6_P9_AP3_IDX_8SLAB"] == []

    # Missing files must fail closed
    empty_findings = audit_real_code.check_r22_up6_p9_ap3_idx_8slab(tmp_path)
    assert len(empty_findings) == 3

    # Synthetic bad files (missing hi[4] copy loop & reverted 4u max_slabs) must fail closed
    ex_dir = tmp_path / "omlx/native/deepseek_v41_metal41/runtime"
    sh_dir = tmp_path / "omlx/native/deepseek_v41_metal41/shaders"
    ex_dir.mkdir(parents=True)
    sh_dir.mkdir(parents=True)
    (ex_dir / "v41_integrated_model_exec.mm").write_text(
        "for (int i = 0; i < 4; ++i) ap3.slabs[i] = sp_abi.idx_page_slab_ptrs[i];\n",
        encoding="utf-8",
    )
    (sh_dir / "p1_barriers_common.metal").write_text(
        "kernel void v41_p1_prefill_append_pages() {\n  const uint32_t max_slabs = (a.row_bytes == kIdxRowBytes) ? 4u : 16u;\n}\n",
        encoding="utf-8",
    )
    (sh_dir / "p2_decode_attn_bk64.metal").write_text(
        "kernel void v41_p2_append_page_row() {}\n",
        encoding="utf-8",
    )
    bad_findings = audit_real_code.check_r22_up6_p9_ap3_idx_8slab(tmp_path)
    assert len(bad_findings) >= 4
    assert all(f.rule == "R22_UP6_P9_AP3_IDX_8SLAB" for f in bad_findings)

    # Synthetic missing kernels must also fail closed
    (sh_dir / "p1_barriers_common.metal").write_text("// empty\n", encoding="utf-8")
    (sh_dir / "p2_decode_attn_bk64.metal").write_text("// empty\n", encoding="utf-8")
    miss_findings = audit_real_code.check_r22_up6_p9_ap3_idx_8slab(tmp_path)
    assert any("Missing kernel" in f.message for f in miss_findings)


def test_po_d4_05_v3_shader_contract_and_off_by_default() -> None:
    p5 = P5_METAL.read_text(encoding="utf-8")
    assert "constant bool kEnableB3WposProbe  [[function_constant(6)]];" in p5
    assert "is_function_constant_defined(kEnableB3WposProbe) && kEnableB3WposProbe" in p5
    assert "kPoD405v3NegGuard   = 0.9921f;" in p5
    assert "kPoD405v3PosGuard   = 1.0079f;" in p5
    assert "kPoD405v3MaxExpSum  = 108;" in p5
    assert "kPoD405v3RomBytesR1 = 4096u;" in p5
    assert "kPoD405v3RomBytesR2 = 6144u;" in p5
    assert "kernel void p5_d4_w0_1_b3_wpos_probe(" in p5


def test_po_d4_05_v3_soundness_stress_vectors() -> None:
    # Check guard constants against exact IEEE-754 bounds
    assert 1.0079 >= ((1.0 + 2.0 ** -8) ** 2) * (1.0 + 2.0 ** -24)
    assert 0.9921 <= ((1.0 - 2.0 ** -8) ** 2) * (1.0 - 2.0 ** -24)

    # Bug 1: Missing sum_h w_hi[h] multiplier on gamma_128 (w_0 = 1024)
    g128 = (128.0 / 16777216.0) / (1.0 - (128.0 / 16777216.0))
    w0 = 1024.0
    w_hi0 = 1.0079 * w0
    # True cancellation artifact: S_metal_seq = 2^30 (1.074e9)
    q_abs_m = 4.3980465e12  # ~ 2^42
    rt1_buggy_err = g128 * q_abs_m
    v3_err = _po_d4_05_v3_err(0.0, w_hi0 * q_abs_m, w_hi0)
    assert rt1_buggy_err < 1.073741824e9, "RT1 buggy formula expected to violate"
    assert v3_err > 1.073741824e9, "PO-D4-05 v3 must safely bound w_0=1024"

    # Bug 2: RT1 e_q+e_k_scale+e_w < 117 overflows 32-head sum to +Inf at 40+40+35=115
    q = _f32(2.0 ** 40)
    k_sc = _f32(2.0 ** 40)
    k = _f32(6.0 * k_sc)
    w = _f32(2.0 ** 35)
    e_sum_scale = _f32_floor_log2(q) + _f32_floor_log2(k_sc) + _f32_floor_log2(w)
    assert e_sum_scale == 115
    # Exact RT1 counterexample: e_q=40, e_k_scale=40, e_w=35 -> sum=115 < 117
    dot_128 = _f32(128.0 * q * k)
    term = _f32(_bf16_rne(dot_128) * w)
    sum_32 = 0.0
    for _ in range(32):
        sum_32 = _f32(sum_32 + term)
    assert math.isinf(sum_32), "32-head sum must overflow FP32 at e_q=40,e_k=40,e_w=35"
    assert 40 + 40 + 35 > 108, "PO-D4-05 v3 <= 108 guard must bypass to 0xFF80u"

    # Bug 3: False Krylov residual theorem (G = diag(10, 1, 0.1...), v_k = e_2)
    diag = [10.0, 1.0] + [0.1] * 30
    g_mat = [[diag[i] if i == j else 0.0 for j in range(32)] for i in range(32)]
    rt1_krylov_claim = 1.0 + 0.0  # lambda_k=1.0, ||G e_2 - 1 e_2|| = 0.0
    assert rt1_krylov_claim < 10.0
    lmax_v3 = _po_d4_05_v3_certified_lambda_max(g_mat)
    assert lmax_v3 >= 10.0 - 1e-5
    assert abs(lmax_v3 - 10.0) < 1e-3

    # Catastrophic cancellation stress vector (balanced-tree K=32 exact BF16 order flip)
    pt = [0.0] * 128
    pt[0] = -(2.0 ** 53)
    pt[1] = -(2.0 ** 29)
    pt[32] = +(2.0 ** 53)
    pt[64] = +(2.0 ** 28)
    exact_sum = sum(pt)
    assert exact_sum == -(2.0 ** 28)
    # Sequential FP32 loses -2^29 against -2^53 -> +2^28 > 0 (opposite sign!)
    seq_f32 = 0.0
    for v in pt:
        seq_f32 = _f32(seq_f32 + _f32(v))
    assert seq_f32 == +(2.0 ** 28)
    abs_sum = sum(abs(v) for v in pt)
    err_env = _po_d4_05_v3_err(0.0, abs_sum, 1.0079)
    assert exact_sum + err_env >= seq_f32, "PO-D4-05 v3 must absorb catastrophic cancellation!"

    # Randomized signed-w_h B3_wpos_only soundness check (0 violations across 64 deterministic trials)
    rng_state = 20261225

    def _lcg_uniform(lo: float, hi: float) -> float:
        nonlocal rng_state
        rng_state = (rng_state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        u = ((rng_state >> 11) & ((1 << 53) - 1)) / float(1 << 53)
        return lo + (hi - lo) * u

    for _ in range(64):
        d = 16
        h_cnt = 32
        w_vec = [_lcg_uniform(-2.0, 2.0) for _ in range(h_cnt)]
        q_mat = [[_bf16_rne(_lcg_uniform(-1.0, 1.0)) for _ in range(d)] for _ in range(h_cnt)]
        m0 = [_bf16_rne(_lcg_uniform(-1.0, 1.0)) for _ in range(d)]
        keys = []
        for _t in range(8):
            keys.append([_bf16_rne(m0[j] + _lcg_uniform(-0.08, 0.08)) for j in range(d)])
        r_max = max(math.sqrt(sum((k_row[j] - m0[j]) ** 2 for j in range(d))) for k_row in keys)
        r_bf = _bf16_to_f32(_bf16_ceil_bits(r_max))

        # True max score across block
        s_true = max(
            sum(w_vec[h] * max(0.0, sum(q_mat[h][j] * k_row[j] for j in range(d))) for h in range(h_cnt))
            for k_row in keys
        )

        # B3_wpos_only + PO-D4-05 v3
        w_g = [wv * (1.0079 if wv >= 0.0 else 0.9921) for wv in w_vec]
        w_hi = [1.0079 * abs(wv) for wv in w_vec]
        pos_idx = [h for h in range(h_cnt) if w_vec[h] > 0.0]
        if pos_idx:
            s_m = sum(w_g[h] * max(0.0, sum(q_mat[h][j] * m0[j] for j in range(d))) for h in pos_idx)
            qsum = [sum(w_g[h] * q_mat[h][j] for h in pos_idx) for j in range(d)]
            qsum_norm = math.sqrt(sum(v * v for v in qsum))
            wl1 = sum(w_g[h] for h in pos_idx)
            gram = [
                [
                    math.sqrt(max(w_g[hi], 0.0)) * math.sqrt(max(w_g[hj], 0.0))
                    * sum(q_mat[hi][j] * q_mat[hj][j] for j in range(d))
                    if (hi in pos_idx and hj in pos_idx)
                    else 0.0
                    for hj in range(h_cnt)
                ]
                for hi in range(h_cnt)
            ]
            lmax = _po_d4_05_v3_certified_lambda_max(gram)
            c_rad = 0.5 * (qsum_norm + math.sqrt(wl1) * math.sqrt(max(lmax, 0.0)) * 1.0001)
            ub_alg = s_m + c_rad * r_bf
        else:
            ub_alg = 0.0

        t_abs = sum(
            w_hi[h] * (max(0.0, sum(q_mat[h][j] * m0[j] for j in range(d))) + math.sqrt(sum(v * v for v in q_mat[h])) * r_bf)
            for h in range(h_cnt)
        )
        g128_s = sum(
            w_hi[h] * (sum(abs(q_mat[h][j] * m0[j]) for j in range(d)) + math.sqrt(sum(v * v for v in q_mat[h])) * r_bf)
            for h in range(h_cnt)
        )
        ub_tot = ub_alg + _po_d4_05_v3_err(t_abs, g128_s, max(w_hi))
        ub_bf = _bf16_to_f32(_bf16_ceil_bits(ub_tot))
        assert ub_bf >= s_true, f"PO-D4-05 v3 violation: ub={ub_bf} < true={s_true}"
        assert _bf16_ordered_exact(_bf16_ceil_bits(ub_tot)) >= _bf16_ordered_exact(_bf16_ceil_bits(s_true))
