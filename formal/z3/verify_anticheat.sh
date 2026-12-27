#!/usr/bin/env bash
# Z3 QF_BV Verification + 22x Real-File Mutation Anti-Cheat Suite
# EVERY mutation edits an ACTUAL .smt2 proof file inside /tmp/ (ZERO synthetic standalone snippets!)
# and asserts that the exact targeted (check-sat) flips unsat -> sat with a real counterexample model.
set -euo pipefail

if Z3="$(command -v z3 2>/dev/null)"; then
    :
elif [ -x /opt/homebrew/bin/z3 ]; then
    Z3="/opt/homebrew/bin/z3"
elif [ -x /usr/local/bin/z3 ]; then
    Z3="/usr/local/bin/z3"
else
    echo "ERROR: z3 not found in PATH, /opt/homebrew/bin/z3, or /usr/local/bin/z3" >&2
    exit 1
fi
Z3_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== [1/2] Clean Z3 QF_BV Verification (ALL checks MUST be strictly unsat!) ==="
total_checks=0
for f in "$Z3_DIR"/*.smt2; do
    OUT="$("$Z3" -T:30 "$f")"
    count="$(echo "$OUT" | grep -c '^unsat$' || true)"
    echo "  $(basename "$f"): ${count}x unsat"
    if grep -qvE '^unsat$' <<< "$OUT"; then
        echo "FAIL: $f returned non-unsat result:" >&2
        echo "$OUT" >&2
        exit 1
    fi
    if [ "$count" -eq 0 ]; then
        echo "FAIL: $f executed 0 check-sat queries!" >&2
        exit 1
    fi
    total_checks=$((total_checks + count))
done
echo "PASS: All ${total_checks} Z3 QF_BV checks across $(ls -1 "$Z3_DIR"/*.smt2 | wc -l | tr -d ' ') files verified strictly unsat."

echo "=== [2/2] Anti-Cheat Real-File Mutation Suite (43/43 MUST flip targeted check unsat -> sat!) ==="
echo "=== [2/2] Anti-Cheat Real-File Mutation Suite (31/31 MUST flip targeted check unsat -> sat!) ==="
TMP_DIR="/tmp/v41_z3_anticheat_$$"
trap 'rm -rf "$TMP_DIR"' EXIT
mkdir -p "$TMP_DIR"

python3 - "$Z3" "$Z3_DIR" "$TMP_DIR" <<'PY'
import os, re, subprocess, sys

z3, z3_dir, tmp_dir = sys.argv[1], sys.argv[2], sys.argv[3]

# Each tuple: (name, filename, check_idx_0based, old_exact_substr, new_substr)
mutations = [
    (
        "engram_32bit_stride_wrap",
        "01_tensor_strides_64bit.smt2",
        0,
        "(define-fun sm4_off () (_ BitVec 64) (bvmul r (_ bv128 64)))",
        "(define-fun sm4_off () (_ BitVec 64) ((_ zero_extend 32) (bvmul ((_ extract 31 0) r) (_ bv128 32))))",
    ),
    (
        "c4_w13_32bit_tile_off_wrap",
        "01_tensor_strides_64bit.smt2",
        3,
        "(define-fun tile_off () (_ BitVec 64)\n  (bvmul (bvadd (bvmul (bvadd (bvmul e (_ bv72 64)) nt) (_ bv40 64)) kt) (_ bv4224 64)))",
        "(define-fun tile_off () (_ BitVec 64)\n  ((_ zero_extend 32) (bvmul (bvadd (bvmul (bvadd (bvmul ((_ extract 31 0) e) (_ bv72 32)) ((_ extract 31 0) nt)) (_ bv40 32)) ((_ extract 31 0) kt)) (_ bv4224 32))))",
    ),
    (
        "logits_fp32_exceeds_4gib",
        "01_tensor_strides_64bit.smt2",
        6,
        "(assert (bvult m (_ bv8192 64)))",
        "(assert (bvult m (_ bv8306 64)))",
    ),
    (
        "fp8_safe_upper_247_hits_255",
        "02_tgbf16_scale_domain.smt2",
        0,
        "(assert (bvule sc (_ bv246 16)))",
        "(assert (bvule sc (_ bv247 16)))",
    ),
    (
        "u8_plus8_scale_sign_wrap",
        "02_tgbf16_scale_domain.smt2",
        2,
        "(define-fun shifted () (_ BitVec 16) (bvadd sc16 (_ bv8 16)))",
        "(define-fun shifted () (_ BitVec 16) ((_ zero_extend 8) (bvadd sc8 (_ bv8 8))))",
    ),
    (
        "p3_split_exp_drops_odd_bit",
        "02_tgbf16_scale_domain.smt2",
        4,
        "(define-fun sum () (_ BitVec 16) (bvadd ((_ zero_extend 8) sc_u8) (_ bv141 16)))\n(define-fun e1 () (_ BitVec 16) (bvlshr sum (_ bv1 16)))\n(define-fun e2 () (_ BitVec 16) (bvsub sum e1))",
        "(define-fun sum () (_ BitVec 16) (bvadd ((_ zero_extend 8) sc_u8) (_ bv141 16)))\n(define-fun e1 () (_ BitVec 16) (bvlshr sum (_ bv1 16)))\n(define-fun e2 () (_ BitVec 16) e1)",
    ),
    (
        "p3_fast_sc_c4_base_226_inf",
        "02_tgbf16_scale_domain.smt2",
        6,
        "(assert (bvule c4_base (_ bv223 8)))",
        "(assert (bvule c4_base (_ bv226 8)))",
    ),
    (
        "p8_fp8_strip_negzero_sign",
        "03_fp8_fp4_negzero_and_nan.smt2",
        0,
        "    (ite (= mag_bits #x00000000)\n         sign_bit\n         (bvor sign_bit #x01))))",
        "    (ite (= mag_bits #x00000000)\n         #x00\n         (bvor sign_bit #x01))))",
    ),
    (
        "p5_neg_nan_0xFFC0_unmasked",
        "03_fp8_fp4_negzero_and_nan.smt2",
        2,
        "(define-fun is_bf16_nan ((b (_ BitVec 16))) Bool\n  (bvugt (bvand b #x7FFF) #x7F80))",
        "(define-fun is_bf16_nan ((b (_ BitVec 16))) Bool\n  (and (= (bvand b #x8000) #x0000) (bvugt b #x7F80)))",
    ),
    (
        "e8m0_0xFF_maps_to_inf_bug",
        "03_fp8_fp4_negzero_and_nan.smt2",
        7,
        "  (ite (= s #xFF)\n       #x7FC00000",
        "  (ite (= s #xFF)\n       #x7F800000",
    ),
    (
        "p5_relu_fmaxnm_swallows_nan",
        "03_fp8_fp4_negzero_and_nan.smt2",
        8,
        "(define-fun p5_relu_nan_safe ((x (_ BitVec 32))) (_ BitVec 32)\n  (ite (is_f32_neg_nonzero x) #x00000000 x))",
        "(define-fun p5_relu_nan_safe ((x (_ BitVec 32))) (_ BitVec 32)\n  (ite (or (is_f32_nan x) (is_f32_neg_nonzero x)) #x00000000 x))",
    ),
    (
        "macos27_gt4gib_blit_bug",
        "04_blit_and_scratch_bounds.smt2",
        0,
        "(define-fun max_chunk () (_ BitVec 64) (_ bv2147483648 64)) ; 2 GiB",
        "(define-fun max_chunk () (_ BitVec 64) (_ bv5368709120 64)) ; 5 GiB BUG",
    ),
    (
        "p5_reg_keys_32_stack_overflow",
        "04_blit_and_scratch_bounds.smt2",
        3,
        "(assert (bvule n_blks (_ bv2048 64)))",
        "(assert (bvule n_blks (_ bv2049 64)))",
    ),
    (
        "p4_p3_p2_unclamped_act_scale",
        "05_p4_scale_low_and_act_clamp.smt2",
        1,
        "(define-fun e_clamped () (_ BitVec 16)\n  (ite (bvslt e_raw (bvneg (_ bv126 16))) (bvneg (_ bv126 16))\n  (ite (bvsgt e_raw (_ bv127 16)) (_ bv127 16) e_raw)))",
        "(define-fun e_clamped () (_ BitVec 16) e_raw)",
    ),
    (
        "p7_sz12_esc_mask_misses_nib3",
        "05_p4_scale_low_and_act_clamp.smt2",
        2,
        "(define-fun esc_m () (_ BitVec 16) (bvand (bvand t0 (bvlshr t0 (_ bv2 16))) #x1111))",
        "(define-fun esc_m () (_ BitVec 16) (bvand (bvand t0 (bvlshr t0 (_ bv2 16))) #x0111))",
    ),
    (
        "o3b_esc_off_cnt_shift23_overlap",
        "06_o3b_ced_and_sparse_dir.smt2",
        0,
        "(define-fun hi_bits () (_ BitVec 32) (bvshl cnt (_ bv24 32)))",
        "(define-fun hi_bits () (_ BitVec 32) (bvshl cnt (_ bv23 32)))",
    ),
    (
        "o3b_c4_exp_base_topk_shift15_corrupt",
        "06_o3b_ced_and_sparse_dir.smt2",
        1,
        "  (bvor (bvshl topk_32  (_ bv16 32))",
        "  (bvor (bvshl topk_32  (_ bv15 32))",
    ),
    (
        "o3b_kv_slab_mask_16bit_trunc",
        "06_o3b_ced_and_sparse_dir.smt2",
        2,
        "(define-fun kv_local () (_ BitVec 32) (bvand  page_id #x0001FFFF))",
        "(define-fun kv_local () (_ BitVec 32) (bvand  page_id #x0000FFFF))",
    ),
    (
        "o3b_idx_slab_shift16_exceeds_5slabs",
        "06_o3b_ced_and_sparse_dir.smt2",
        3,
        "(define-fun idx_slab  () (_ BitVec 32) (bvlshr page_id (_ bv17 32)))",
        "(define-fun idx_slab  () (_ BitVec 32) (bvlshr page_id (_ bv16 32)))",
    ),
    (
        "o3b_inline_rope_pos_exceeds_fp32_exact",
        "06_o3b_ced_and_sparse_dir.smt2",
        4,
        "(assert (bvule pos   (_ bv4194303 32)))",
        "(assert (bvule pos   (_ bv16777216 32)))",
    ),
    (
        "o3b_ced_wedge_underflow_at_2540",
        "06_o3b_ced_and_sparse_dir.smt2",
        5,
        "(assert (bvuge L (_ bv2541 32)))",
        "(assert (bvuge L (_ bv2540 32)))",
    ),
    (
        "o3b_ced_wedge_64bit_underflow_at_2540",
        "06_o3b_ced_and_sparse_dir.smt2",
        6,
        "(assert (bvuge L (_ bv2541 64)))",
        "(assert (bvuge L (_ bv2540 64)))",
    ),
    (
        "v3_readout_64u_wrong_emit_16u",
        "04_blit_and_scratch_bounds.smt2",
        8,
        "(define-fun ro_emit_bytes () (_ BitVec 64) (bvmul (bvmul (_ bv32 64) (_ bv64 64)) (_ bv4 64)))",
        "(define-fun ro_emit_bytes () (_ BitVec 64) (bvmul (bvmul (_ bv32 64) (_ bv16 64)) (_ bv4 64)))",
    ),
    (
        "v3_moe_10bucket_stale_7bucket",
        "04_blit_and_scratch_bounds.smt2",
        9,
        "(define-fun n_buckets () (_ BitVec 64) (_ bv10 64))",
        "(define-fun n_buckets () (_ BitVec 64) (_ bv7 64))",
    ),
    (
        "v3_freed_ring_non_pot_cap",
        "04_blit_and_scratch_bounds.smt2",
        10,
        "(define-fun ring_cap () (_ BitVec 64) (_ bv8192 64))",
        "(define-fun ring_cap () (_ BitVec 64) (_ bv8190 64))",
    ),
    (
        "tb1_k5_leaks_into_specdec_without_secondary_optin",
        "04_blit_and_scratch_bounds.smt2",
        11,
        "  (and opt_k5 (or (and (not is_prefill) (not is_verify)) (and is_verify opt_k5_sd))))",
        "  (and opt_k5 (or (not is_prefill) is_verify)))",
    ),
    (
        "tb2_postcand_tgmem_plus_128b_tg_valid",
        "04_blit_and_scratch_bounds.smt2",
        12,
        "(define-fun postcand_tg_bytes () (_ BitVec 64) (bvmul (bvmul (_ bv32 64) (_ bv128 64)) (_ bv4 64)))",
        "(define-fun postcand_tg_bytes () (_ BitVec 64) (bvadd (bvmul (bvmul (_ bv32 64) (_ bv128 64)) (_ bv4 64)) (_ bv128 64)))",
    ),
    (
        "tb2_soa128_norm_overlap_missing_row_offset",
        "04_blit_and_scratch_bounds.smt2",
        13,
        "(define-fun n_off () (_ BitVec 64) (bvadd data_region_bytes (bvmul r (_ bv2 64))))",
        "(define-fun n_off () (_ BitVec 64) (bvmul r (_ bv2 64)))",
    ),
    (
        "tb2_pack3_lane10_shift_corrupt",
        "07_tb2_turbo_codec_and_barriers.smt2",
        0,
        "(bvor (bvlshr (z32 c10) (_ bv2 32))",
        "(bvor (bvlshr (z32 c10) (_ bv1 32))",
    ),
    (
        "tb2_pack2_unpack_wrong_mask",
        "07_tb2_turbo_codec_and_barriers.smt2",
        1,
        "((_ extract 1 0) (bvand (_ bv3 32) (bvlshr p_word u_shift)))",
        "((_ extract 1 0) (bvand (_ bv1 32) (bvlshr p_word u_shift)))",
    ),
    (
        "tb2_b2_walsh_row7_sign_flip",
        "07_tb2_turbo_codec_and_barriers.smt2",
        3,
        "(define-fun w7_2 () (_ BitVec 16) #xFFFF)",
        "(define-fun w7_2 () (_ BitVec 16) #x0001)",
    ),
    (
        "tb2_indexer_drop_barrier_b2",
        "07_tb2_turbo_codec_and_barriers.smt2",
        4,
        "(assert (bvult t_hist t_bar2))\n(assert (bvult t_bar2 t_m1))",
        "(assert (bvult t_hist t_bar2))",
    ),
    (
        "tb4_atomic_w2_m4096_single_band_80m_slc_thrash",
        "04_blit_and_scratch_bounds.smt2",
        14,
        "  (ite (bvule M (_ bv1024 64)) (_ bv1 64)",
        "  (ite (bvule M (_ bv4096 64)) (_ bv1 64)",
    ),
    (
        "np8_indirect_slot_stride_overlap",
        "11_np8_indirect_and_codec.smt2",
        0,
        "(define-fun off2 () (_ BitVec 64) (bvmul s2 (_ bv12 64)))",
        "(define-fun off2 () (_ BitVec 64) (bvmul s2 (_ bv8 64)))",
    ),
    (
        "np8_splitk_guard_drops_sk_factor",
        "11_np8_indirect_and_codec.smt2",
        1,
        "(assert (bvule (bvmul (bvmul (bvmul sk m_cap) n_dim) (_ bv4 64)) cap_bytes))",
        "(assert (bvule (bvmul (bvmul m_cap n_dim) (_ bv4 64)) cap_bytes))",
    ),
    (
        "np8_draft_stride_allows_aliasing",
        "11_np8_indirect_and_codec.smt2",
        2,
        "(assert (or (= raw_stride (_ bv0 64))\n            (and (bvuge raw_stride k_steps) (bvule raw_stride k_max))))",
        "(assert (or (= raw_stride (_ bv0 64))\n            (and (bvuge raw_stride (_ bv1 64)) (bvule raw_stride k_max))))",
    ),
    (
        "np8_scale_low_drops_rne_tie_to_even",
        "11_np8_indirect_and_codec.smt2",
        4,
        "(assert (bvugt res (_ bv128 32)))",
        "(assert (bvugt res (_ bv127 32)))",
    ),
    (
        "np5_ce127_uncapped_s1_zeroing",
        "07_np5_ce127_mhc_f2b_splitk.smt2",
        0,
        "(define-fun ce_cap () (_ BitVec 16) (ite (bvsle ce (_ bv126 16)) ce (_ bv126 16)))",
        "(define-fun ce_cap () (_ BitVec 16) ce)",
    ),
    (
        "np5_splitk_overlap_49m",
        "07_np5_ce127_mhc_f2b_splitk.smt2",
        2,
        "(define-fun pre_len  () (_ BitVec 64) (_ bv50331648 64))     ; 48 MiB",
        "(define-fun pre_len  () (_ BitVec 64) (_ bv51380224 64))     ; 49 MiB BUG",
    ),
    (
        "np5_f2b_tile_cap_1025_oob",
        "07_np5_ce127_mhc_f2b_splitk.smt2",
        4,
        "(assert (bvule f2b_tiles (_ bv1024 64)))",
        "(assert (bvule f2b_tiles (_ bv1025 64)))",
    ),
    (
        "np5_mhc_ced_exact_wrong_bd512",
        "07_np5_ce127_mhc_f2b_splitk.smt2",
        6,
        "(ite ced_exact (_ bv256 32)",
        "(ite ced_exact (_ bv512 32)",
    ),
    (
        "np5_p5_hval_qbeg_xor_drift",
        "08_np5_p5_hval_bounds.smt2",
        0,
        "(define-fun x_hash_a () (_ BitVec 32) (bvmul st (_ bv2654435761 32)))",
        "(define-fun x_hash_a () (_ BitVec 32) (bvxor (bvmul st (_ bv2654435761 32)) (bvmul q_beg_a (_ bv40503 32))))",
    ),
    (
        "np5_p5_hval_unclamped_tile_oob",
        "08_np5_p5_hval_bounds.smt2",
        2,
        "(ite (bvult tile64_raw total_tiles64) tile64_raw (bvsub total_tiles64 (_ bv1 64)))",
        "tile64_raw",
        "up1_p01_finish_tg_exceeds_8k",
        "07_up1_p01_sampling_bos0.smt2",
        0,
        "(assert (= finish_tg_bytes (_ bv5480 64)))",
        "(assert (= finish_tg_bytes (_ bv8193 64)))",
    ),
    (
        "up1_p01_track_g_sv_exceeds_2048",
        "07_up1_p01_sampling_bos0.smt2",
        2,
        "(define-fun track_g_sv () (_ BitVec 32) (_ bv80 32))",
        "(define-fun track_g_sv () (_ BitVec 32) (_ bv82 32))",
    ),
    (
        "up1_p01_sentinel_collides_vocab",
        "07_up1_p01_sampling_bos0.smt2",
        3,
        "(define-fun invalid_sentinel () (_ BitVec 32) #xFFFFFFFF)",
        "(define-fun invalid_sentinel () (_ BitVec 32) #x00000000)",
        "up1_p02_p7_tgmem_exceeds_16k",
        "07_up1_p02_tgmem_bank_p7.smt2",
        0,
        "(define-fun ys_bytes  () (_ BitVec 64) (bvmul (bvmul (_ bv64 64) (_ bv64 64)) (_ bv4 64)))",
        "(define-fun ys_bytes  () (_ BitVec 64) (bvmul (bvmul (_ bv64 64) (_ bv64 64)) (_ bv8 64)))",
    ),
    (
        "up1_p02_rse_fx_uint32_overflow",
        "07_up1_p02_tgmem_bank_p7.smt2",
        1,
        "(assert (and (bvule n_terms (_ bv64 64))",
        "(assert (and (bvule n_terms (_ bv129 64))",
    ),
    (
        "up1_p02_ordered_u32_nan_maps_to_ninf",
        "07_up1_p02_tgmem_bank_p7.smt2",
        3,
        "(ite is_nan #xFFFFFFFF",
        "(ite is_nan #x007FFFFF",
        "up1_p03_swizzle_hardcoded_16_oob",
        "07_up1_p03_swizzle_and_lmhead.smt2",
        0,
        "(define-fun grp_w () Int (ite (< g grp_rem) g grp_rem))",
        "(define-fun grp_w () Int g)",
    ),
    (
        "up1_p03_p6_bitswap_missing_odd_l_guard",
        "07_up1_p03_swizzle_and_lmhead.smt2",
        2,
        "(define-fun q_pair_end () (_ BitVec 16) (bvand len (bvnot (_ bv1 16))))",
        "(define-fun q_pair_end () (_ BitVec 16) len)",
    ),
    (
        "up1_p03_pad_lm_head_b_align32_bug",
        "07_up1_p03_swizzle_and_lmhead.smt2",
        3,
        "(bvand (bvadd x (_ bv63 32)) (bvnot (_ bv63 32)))",
        "(bvand (bvadd x (_ bv31 32)) (bvnot (_ bv31 32)))",
        "up1_p04_p6_1x8_sram_over_6400",
        "07_up1_p04_attn_1x8_sk1.smt2",
        0,
        "(define-fun p2_1x8_p_hi () (_ BitVec 64) (bvmul (_ bv8 64) (bvmul (_ bv256 64) (_ bv2 64))))",
        "(define-fun p2_1x8_p_hi () (_ BitVec 64) (bvmul (_ bv8 64) (bvmul (_ bv256 64) (_ bv4 64))))",
    ),
    (
        "up1_p04_nax_sk_exceeds_128",
        "07_up1_p04_attn_1x8_sk1.smt2",
        1,
        "(ite (bvule b (_ bv8 32)) (_ bv10 32)",
        "(ite (bvule b (_ bv8 32)) (_ bv17 32)",
    ),
    (
        "up1_p04_sink_missing_ninf_guard",
        "07_up1_p04_attn_1x8_sk1.smt2",
        2,
        "  (ite (is_ninf sk) false\n  (ite (is_ninf mr) (is_pinf sk) (exp_diff_nan sk mr)))))",
        "  (exp_diff_nan sk mr)))",

        "up5_tile_lattice_overflow_528",
        "07_up5_dinkelbach_tile_bounds.smt2",
        0,
        "                         (_ bv512 64))))))))))))))",
        "                         (_ bv528 64))))))))))))))",
    ),
    (
        "up5_adaserve_slo_breach_220ms",
        "07_up5_dinkelbach_tile_bounds.smt2",
        1,
        "(assert (bvule (bvadd t_verify t_draft) slo_us))",
        "(assert (bvule (bvadd t_verify t_draft) (bvadd slo_us (_ bv20000 64))))",
    ),
    (
        "up5_spsc_replay_non_pot_12288",
        "07_up5_dinkelbach_tile_bounds.smt2",
        2,
        "(define-fun r_cap  () (_ BitVec 64) (_ bv8192 64))",
        "(define-fun r_cap  () (_ BitVec 64) (_ bv12288 64))",
    ),
    (
        "up5_staged_key_tag_sign_bit_neg",
        "07_up5_dinkelbach_tile_bounds.smt2",
        3,
        "(define-fun k_tag () (_ BitVec 32) #x40000000)",
        "(define-fun k_tag () (_ BitVec 32) #x80000000)",
    ),
    (
        "up5_u4_ragged_union_overlap",
        "07_up5_dinkelbach_tile_bounds.smt2",
        4,
        "(define-fun row1 () (_ BitVec 64) (bvadd off1 j1))",
        "(define-fun row1 () (_ BitVec 64) (bvadd off0 j1))",
    ),
    (
        "up5_n48_slot_bytes_40_overflow",
        "07_up5_dinkelbach_tile_bounds.smt2",
        5,
        "(bvadd (_ bv16 64) (bvadd (_ bv168 64) (bvmul (_ bv48 64) (_ bv38 64)))))",
        "(bvadd (_ bv16 64) (bvadd (_ bv168 64) (bvmul (_ bv48 64) (_ bv40 64)))))",
    ),
]

def inject_get_model(src: str, target_idx: int) -> str:
    idx = 0
    out_lines = []
    injected = False
    for line in src.splitlines(keepends=True):
        out_lines.append(line)
        if "(check-sat)" in line:
            if idx == target_idx:
                out_lines.append("(get-model)\n")
                injected = True
            idx += 1
    if not injected:
        raise RuntimeError(f"Failed to inject (get-model) at check-sat index {target_idx} (found {idx})")
    return "".join(out_lines)

# Sanity-verify mutation count >= 8
assert len(mutations) >= 8, len(mutations)

passed = 0
for name, fname, check_idx, old, new in mutations:
    src_path = os.path.join(z3_dir, fname)
    with open(src_path, "r") as f:
        src = f.read()
    hits = src.count(old)
    if hits != 1:
        print(f"ANTI-CHEAT FAIL: '{name}' target pattern matched {hits} times (expected 1) in {fname}", file=sys.stderr)
        sys.exit(1)
    mutated = src.replace(old, new, 1)
    assert mutated != src
    mutated = inject_get_model(mutated, check_idx)
    mut_path = os.path.join(tmp_dir, f"{passed:02d}_{name}.smt2")
    with open(mut_path, "w") as f:
        f.write(mutated)

    proc = subprocess.run([z3, "-T:30", mut_path], capture_output=True, text=True)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    # Parse statuses before (model ...) block
    statuses = []
    model_lines = []
    in_model = False
    paren_depth = 0
    for ln in lines:
        if not in_model and (ln == "sat" or ln == "unsat" or ln == "unknown"):
            statuses.append(ln)
        elif not in_model and ln.startswith("(error"):
            print(f"ANTI-CHEAT FAIL: '{name}' Z3 error: {ln}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
            sys.exit(1)
        elif in_model or ln.startswith("("):
            in_model = True
            model_lines.append(ln)
            paren_depth += ln.count("(") - ln.count(")")
            if paren_depth <= 0:
                in_model = False
                paren_depth = 0
    if check_idx >= len(statuses) or statuses[check_idx] != "sat":
        print(f"ANTI-CHEAT FAIL: '{name}' ({fname} check[{check_idx}]) did NOT flip to sat! statuses={statuses}", file=sys.stderr)
        print(proc.stdout, proc.stderr, file=sys.stderr)
        sys.exit(1)
    # Extract compact counterexample bindings
    model_txt = " ".join(model_lines)
    vals = re.findall(r"\(define-fun\s+(\w+)\s+\(\)\s+\(_\s+BitVec\s+\d+\)\s+(#x[0-9a-fA-F]+|#b[01]+)\)", model_txt)
    ce_str = ", ".join(f"{k}={v}" for k, v in vals[:6]) if vals else model_txt[:140]
    print(f"  [CAUGHT -> sat] {name} ({fname}[{check_idx}]): {ce_str}")
    passed += 1

print(f"=== ALL {passed}/{len(mutations)} REAL-FILE Z3 ANTI-CHEAT MUTATIONS CAUGHT WITH COUNTEREXAMPLES! ===")
PY
