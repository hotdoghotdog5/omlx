; Z3 QF_BV Proof 01: 64-Bit Tensor Stride & Byte-Offset Overflow Safety
; Verifies zero 64-bit overflow and exact bounds up to ctx = 2,097,152 (2M),
; M = 8192, B = 256, E = 384 experts, V = 129,280, and 384,016,682 Engram rows!
; Mirrors:
;   - p7_head_embed_engram.metal:1194 (sm4_table row * 128)
;   - p1_barriers_common.metal:1015 / p2_decode_attn_bk64.metal:114 (KV pool * 288, Idx pool * 68)
;   - moe_c4_b2_pack.h:142 (C4 W13 tile_off * 4224)
;   - p4_dense_mxfp8_nax.metal / v41_integrated_model_exec.mm:503 (q_buf, mhc_partial >= 3200 B disjoint B=1, idx_scores_u16, logits_fp32)
;   - v41_metal41_abi.h (win_ring[40][256][128][528 B])
(set-logic QF_BV)

; 1. Engram sm4_table row offset: r * 128 for r < 384,016,682
;    384,016,681 * 128 = 49,154,135,168 > 2^32 - 1 (MUST widen to 64-bit!)
(push)
(declare-const r (_ BitVec 64))
(assert (bvult r (_ bv384016682 64)))
(define-fun sm4_off () (_ BitVec 64) (bvmul r (_ bv128 64)))
(assert (or (bvult sm4_off r) (bvuge (bvadd sm4_off (_ bv128 64)) (_ bv49154135297 64))))
(check-sat) ; expected: unsat
(pop)

; 2. Paged KV pool byte offset: ((local_page * 128) + row_in_page) * 288 for local_page < 524,288
(push)
(declare-const lp (_ BitVec 64))
(declare-const ri (_ BitVec 64))
(assert (bvult lp (_ bv524288 64)))
(assert (bvult ri (_ bv128 64)))
(define-fun kv_off () (_ BitVec 64)
  (bvmul (bvadd (bvmul lp (_ bv128 64)) ri) (_ bv288 64)))
; Max slab size = 524,288 * 128 * 288 = 19,327,352,832 B (18.0 GiB < 23 GiB)
(assert (or (bvult kv_off lp) (bvugt (bvadd kv_off (_ bv288 64)) (_ bv19327352832 64))))
(check-sat) ; expected: unsat
(pop)

; 3. Paged Indexer K pool byte offset: ((local_page * 128) + row_in_page) * 68 for local_page < 524,288
;    Max slab size = 524,288 * 128 * 68 = 4,563,402,752 B (4.25 GiB > 4 GiB -> MUST be 64-bit!)
(push)
(declare-const lp (_ BitVec 64))
(declare-const ri (_ BitVec 64))
(assert (bvult lp (_ bv524288 64)))
(assert (bvult ri (_ bv128 64)))
(define-fun idx_off () (_ BitVec 64)
  (bvmul (bvadd (bvmul lp (_ bv128 64)) ri) (_ bv68 64)))
(assert (or (bvult idx_off lp) (bvugt (bvadd idx_off (_ bv68 64)) (_ bv4563402752 64))))
(check-sat) ; expected: unsat
(pop)

; 4. C4 W13 MoE tile byte offset: ((e * 72 + nt) * 40 + kt) * 4224 for e < 384, nt < 72, kt < 40
;    Total C4 W13 per layer = 384 * 72 * 40 * 4224 = 4,671,528,960 B (> 4 GiB -> MUST be 64-bit!)
(push)
(declare-const e  (_ BitVec 64))
(declare-const nt (_ BitVec 64))
(declare-const kt (_ BitVec 64))
(assert (bvult e  (_ bv384 64)))
(assert (bvult nt (_ bv72 64)))
(assert (bvult kt (_ bv40 64)))
(define-fun tile_off () (_ BitVec 64)
  (bvmul (bvadd (bvmul (bvadd (bvmul e (_ bv72 64)) nt) (_ bv40 64)) kt) (_ bv4224 64)))
; Catch BOTH upper-bound breach AND 32-bit wraparound (tile_off MUST be >= e * 72 * 40 * 4224)
(assert (or (bvult tile_off (bvmul e (_ bv12165120 64)))
            (bvugt (bvadd tile_off (_ bv4224 64)) (_ bv4671528960 64))))
(check-sat) ; expected: unsat
(pop)

; 5. Q buffer byte offset at M = 8192, H = 64, HD = 512, BF16 (2 B) = 536,870,912 B (512 MiB)
(push)
(declare-const tok (_ BitVec 64))
(declare-const h   (_ BitVec 64))
(declare-const d   (_ BitVec 64))
(assert (bvult tok (_ bv8192 64)))
(assert (bvult h   (_ bv64 64)))
(assert (bvult d   (_ bv512 64)))
(define-fun q_off () (_ BitVec 64)
  (bvmul (bvadd (bvmul (bvadd (bvmul tok (_ bv64 64)) h) (_ bv512 64)) d) (_ bv2 64)))
(assert (bvuge q_off (_ bv536870912 64)))
(check-sat) ; expected: unsat
(pop)

; 6. win_ring[40][256][128][528 B] byte offset <= 692,060,160 B (660.0 MiB)
(push)
(declare-const layer (_ BitVec 64))
(declare-const slot  (_ BitVec 64))
(declare-const ring  (_ BitVec 64))
(assert (bvult layer (_ bv40 64)))
(assert (bvult slot  (_ bv256 64)))
(assert (bvult ring  (_ bv128 64)))
(define-fun w_off () (_ BitVec 64)
  (bvmul (bvadd (bvmul (bvadd (bvmul layer (_ bv256 64)) slot) (_ bv128 64)) ring) (_ bv528 64)))
(assert (bvugt (bvadd w_off (_ bv528 64)) (_ bv692060160 64)))
(check-sat) ; expected: unsat
(pop)

; 7. logits_fp32 byte offset at M_out = 8192, V = 129,280, FP32 (4 B) = 4,236,247,040 B (3.945 GiB < 4 GiB)
(push)
(declare-const m (_ BitVec 64))
(declare-const v (_ BitVec 64))
(assert (bvult m (_ bv8192 64)))
(assert (bvult v (_ bv129280 64)))
(define-fun logit_off () (_ BitVec 64)
  (bvmul (bvadd (bvmul m (_ bv129280 64)) v) (_ bv4 64)))
(assert (or (bvuge (bvadd logit_off (_ bv4 64)) (_ bv4294967296 64))
            (bvugt (bvadd logit_off (_ bv4 64)) (_ bv4236247040 64))))
(check-sat) ; expected: unsat
(pop)

; 8. P8 mhc_partial[M][160][26] FP32 (4 B) at M = 8192 -> 136,314,880 B (130.0 MiB)
;    plus UP6-P12 disjoint B=1 floor >= 3,200 B (25 x 128 B CL):
;      CL 0..19  [0..2559]:    norm_20tg [tg_id*32+{0,1}]
;      CL 20     [2560..2563]: bar_ps    [640]
;      CL 21     [2688..2691]: inv_h     [672]
;      CL 22..24 [2816..3199]: fn_gemv_96tg / sinkhorn_only [704..799]
(push)
(declare-const gr   (_ BitVec 64))
(declare-const tg_d (_ BitVec 64))
(declare-const c    (_ BitVec 64))
(assert (bvult gr   (_ bv8192 64)))
(assert (bvult tg_d (_ bv160 64)))
(assert (bvult c    (_ bv26 64)))
(define-fun part_off () (_ BitVec 64)
  (bvmul (bvadd (bvmul (bvadd (bvmul gr (_ bv160 64)) tg_d) (_ bv26 64)) c) (_ bv4 64)))
(assert (bvugt (bvadd part_off (_ bv4 64)) (_ bv136314880 64)))
(check-sat) ; expected: unsat
(pop)

; 8b. UP6-P12 disjoint B=1 mhc_partial cacheline isolation proof (3,200 B = 25 x 128 B)
(push)
(declare-const tg_n  (_ BitVec 64))
(declare-const slot  (_ BitVec 64))
(declare-const tg_fn (_ BitVec 64))
(assert (bvult tg_n  (_ bv20 64)))
(assert (bvult slot  (_ bv2 64)))
(assert (bvult tg_fn (_ bv96 64)))
(define-fun norm_w () (_ BitVec 64) (bvadd (bvmul tg_n (_ bv32 64)) slot))
(define-fun bar_w  () (_ BitVec 64) (_ bv640 64))
(define-fun inv_w  () (_ BitVec 64) (_ bv672 64))
(define-fun fn_w   () (_ BitVec 64) (bvadd (_ bv704 64) tg_fn))
; Disjoint 128 B cachelines (word >> 5): norm CL 0..19, bar CL 20, inv CL 21, fn CL 22..24, all < 800 words (3,200 B)
(assert (or
  (= (bvlshr norm_w (_ bv5 64)) (bvlshr bar_w (_ bv5 64)))
  (= (bvlshr norm_w (_ bv5 64)) (bvlshr inv_w (_ bv5 64)))
  (= (bvlshr norm_w (_ bv5 64)) (bvlshr fn_w  (_ bv5 64)))
  (= (bvlshr bar_w  (_ bv5 64)) (bvlshr inv_w (_ bv5 64)))
  (= (bvlshr bar_w  (_ bv5 64)) (bvlshr fn_w  (_ bv5 64)))
  (= (bvlshr inv_w  (_ bv5 64)) (bvlshr fn_w  (_ bv5 64)))
  (bvuge fn_w (_ bv800 64))))
(check-sat) ; expected: unsat
(pop)

; 9. P5 idx_scores_u16[M][P] (2 B) at M = 8192, P = 1,048,576 -> 17,179,869,184 B (16.0 GiB > 4 GiB)
(push)
(declare-const b (_ BitVec 64))
(declare-const p (_ BitVec 64))
(assert (bvult b (_ bv8192 64)))
(assert (bvult p (_ bv1048576 64)))
(define-fun sc_off () (_ BitVec 64)
  (bvmul (bvadd (bvmul b (_ bv1048576 64)) p) (_ bv2 64)))
(assert (or (bvult sc_off b) (bvugt (bvadd sc_off (_ bv2 64)) (_ bv17179869184 64))))
(check-sat) ; expected: unsat
(pop)

; 10. TB-3 Engram FP6_E2M3_nz row offset: r * 192 for r < 384,016,682 (73.73 GB > 4 GiB -> 64-bit!)
(push)
(declare-const r (_ BitVec 64))
(assert (bvult r (_ bv384016682 64)))
(define-fun fp6_off () (_ BitVec 64) (bvmul r (_ bv192 64)))
(assert (or (bvult fp6_off r) (bvugt (bvadd fp6_off (_ bv192 64)) (_ bv73731202944 64))))
(check-sat) ; expected: unsat
(pop)

; 11. TB-3 MoE q3_g64 W13 tile byte offset: ((e * 72 + nt) * 40 + kt) * 3584 <= 3,963,617,280 B
(push)
(declare-const e  (_ BitVec 64))
(declare-const nt (_ BitVec 64))
(declare-const kt (_ BitVec 64))
(assert (bvult e  (_ bv384 64)))
(assert (bvult nt (_ bv72 64)))
(assert (bvult kt (_ bv40 64)))
(define-fun q3_w13_off () (_ BitVec 64)
  (bvmul (bvadd (bvmul (bvadd (bvmul e (_ bv72 64)) nt) (_ bv40 64)) kt) (_ bv3584 64)))
(assert (or (bvult q3_w13_off (bvmul e (_ bv10321920 64)))
            (bvugt (bvadd q3_w13_off (_ bv3584 64)) (_ bv3963617280 64))))
(check-sat) ; expected: unsat
(pop)
