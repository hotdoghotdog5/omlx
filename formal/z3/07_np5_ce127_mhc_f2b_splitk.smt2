; Z3 QF_BV Proof 07: NP-5 FTZ-Immune ce==127 Fix, Split-K Partition, F2b Bounds, kP3Flag, & mHC Regime
; Mirrors:
;   - omlx/native/deepseek_v41_metal41/include/v41_ocp_mx_common.h:127-132 (v41_scale_inv_ftz_safe)
;   - omlx/native/deepseek_v41_metal41/moe/moe_c4_b2_pack.h:32-44 (kP3FlagForceNaxNoMr4 == 8u)
;   - omlx/native/deepseek_v41_metal41/mhc/mhc_gate_multiseq_dispatch.mm:265-296 (select_mhc_regime)
;   - omlx/native/deepseek_v41_metal41/mhc/mhc_gate_multiseq_dispatch.mm:1196-1201 (f2b_tiles <= 1024)
;   - omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm:531-532,586,5763-5769
;   - omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm:1232-1241
; (P5 Drop-q_beg h_val bounds & q_beg-independence are proved in 08_np5_p5_hval_bounds.smt2.)
(set-logic QF_BV)

; 1. FTZ-immune 2-normal-factor inverse scale across ALL clamped ce in [-126, 127] (16-bit signed):
;    s1_biased = 127 - min(ce, 126) in [1, 253] (strictly normal IEEE-754 binary32, never 0/subnormal/Inf)
;    s2_biased = (ce == 127) ? 126 : 127 in {126, 127} (strictly normal IEEE-754 binary32)
;    And exact exponent sum: (s1_biased - 127) + (s2_biased - 127) == -ce
(push)
(declare-const ce (_ BitVec 16))
(assert (bvsge ce (bvneg (_ bv126 16))))
(assert (bvsle ce (_ bv127 16)))
(define-fun ce_cap () (_ BitVec 16) (ite (bvsle ce (_ bv126 16)) ce (_ bv126 16)))
(define-fun s1_biased () (_ BitVec 16) (bvsub (_ bv127 16) ce_cap))
(define-fun s2_biased () (_ BitVec 16) (ite (= ce (_ bv127 16)) (_ bv126 16) (_ bv127 16)))
(define-fun exp_sum () (_ BitVec 16)
  (bvadd (bvsub s1_biased (_ bv127 16)) (bvsub s2_biased (_ bv127 16))))
(assert (or (bvult s1_biased (_ bv1 16))
            (bvugt s1_biased (_ bv254 16))
            (not (or (= s2_biased (_ bv126 16)) (= s2_biased (_ bv127 16))))
            (not (= exp_sum (bvneg ce)))))
(check-sat) ; expected: unsat
(pop)

; 2. UE8M0 byte 0..254 clamp to [-126, 127] never yields biased exp 0 or 255 even at raw e==254 (ce==127)
(push)
(declare-const e_u8 (_ BitVec 8))
(assert (bvule e_u8 (_ bv254 8)))
(define-fun raw_ce () (_ BitVec 16) (bvsub ((_ zero_extend 8) e_u8) (_ bv127 16)))
(define-fun ce () (_ BitVec 16)
  (ite (bvslt raw_ce (bvneg (_ bv126 16))) (bvneg (_ bv126 16))
  (ite (bvsgt raw_ce (_ bv127 16)) (_ bv127 16) raw_ce)))
(define-fun s1_biased () (_ BitVec 16) (bvsub (_ bv127 16) (ite (bvsle ce (_ bv126 16)) ce (_ bv126 16))))
(define-fun s2_biased () (_ BitVec 16) (ite (= ce (_ bv127 16)) (_ bv126 16) (_ bv127 16)))
(assert (or (= s1_biased (_ bv0 16))
            (= s1_biased (_ bv255 16))
            (= s2_biased (_ bv0 16))
            (= s2_biased (_ bv255 16))))
(check-sat) ; expected: unsat
(pop)

; 3. p4_splitk 64 MiB zero-collision sub-slice [0..48 MiB) + [48..64 MiB) & dedicated engram_splitk 18.75 MiB
(push)
(define-fun p4_total () (_ BitVec 64) (_ bv67108864 64))     ; 64 MiB
(define-fun pre_base () (_ BitVec 64) (_ bv0 64))
(define-fun pre_len  () (_ BitVec 64) (_ bv50331648 64))     ; 48 MiB
(define-fun idx_base () (_ BitVec 64) (_ bv50331648 64))     ; 48 MiB
(define-fun idx_len  () (_ BitVec 64) (_ bv16777216 64))     ; 16 MiB
(define-fun eng_len  () (_ BitVec 64) (_ bv19660800 64))     ; 18.75 MiB
(assert (or (not (= (bvadd pre_base pre_len) idx_base))
            (not (= (bvadd idx_base idx_len) p4_total))
            (not (= (bvand idx_base (_ bv4095 64)) (_ bv0 64)))
            (not (= (bvand eng_len (_ bv255 64)) (_ bv0 64)))
            (not (= (bvshl (_ bv1 64) (_ bv4 64)) (_ bv16 64)))
            (not (= (bvand (bvshl (_ bv1 64) (_ bv4 64)) (bvshl (_ bv1 64) (_ bv10 64))) (_ bv0 64)))))
(check-sat) ; expected: unsat
(pop)

; 4. split_p4_splitk phase-mask disjointness: engram(4) vs pre_g(8,10), idx_16m(10,16), post_g(23,24,26..28)
(push)
(define-fun ph_eng  () (_ BitVec 32) (bvshl (_ bv1 32) (_ bv4 32)))
(define-fun ph_pre  () (_ BitVec 32) (bvor (bvshl (_ bv1 32) (_ bv8 32)) (bvshl (_ bv1 32) (_ bv10 32))))
(define-fun ph_idx  () (_ BitVec 32) (bvor (bvshl (_ bv1 32) (_ bv10 32)) (bvshl (_ bv1 32) (_ bv16 32))))
(define-fun ph_post () (_ BitVec 32)
  (bvor (bvshl (_ bv1 32) (_ bv23 32))
  (bvor (bvshl (_ bv1 32) (_ bv24 32))
  (bvor (bvshl (_ bv1 32) (_ bv26 32))
  (bvor (bvshl (_ bv1 32) (_ bv27 32))
        (bvshl (_ bv1 32) (_ bv28 32)))))))
(assert (or (not (= (bvand ph_eng ph_pre) (_ bv0 32)))
            (not (= (bvand ph_eng ph_idx) (_ bv0 32)))
            (not (= (bvand ph_eng ph_post) (_ bv0 32)))
            (not (= (bvand ph_pre ph_post) (_ bv0 32)))
            (not (= (bvand ph_idx ph_post) (_ bv0 32)))))
(check-sat) ; expected: unsat
(pop)

; 5. gate_f2b_done 4096 B buffer covers every tile index when f2b_tiles <= 1024
(push)
(declare-const f2b_tiles (_ BitVec 64))
(declare-const tile_idx  (_ BitVec 64))
(assert (bvule f2b_tiles (_ bv1024 64)))
(assert (bvult tile_idx f2b_tiles))
(assert (bvugt (bvadd (bvmul tile_idx (_ bv4 64)) (_ bv4 64)) (_ bv4096 64)))
(check-sat) ; expected: unsat
(pop)

; 6. kP3FlagForceNaxNoMr4 (8u) bit-disjoint from bits 0..2 (1u, 2u, 4u)
(push)
(define-fun f_sh  () (_ BitVec 32) (_ bv1 32))
(define-fun f_sp  () (_ BitVec 32) (_ bv2 32))
(define-fun f_dm  () (_ BitVec 32) (_ bv4 32))
(define-fun f_nax () (_ BitVec 32) (_ bv8 32))
(assert (or (not (= (bvand f_nax (bvor f_sh (bvor f_sp f_dm))) (_ bv0 32)))
            (not (= (bvor f_sh (bvor f_sp (bvor f_dm f_nax))) (_ bv15 32)))))
(check-sat) ; expected: unsat
(pop)

; 7. select_mhc_regime invariants: ced_exact => BD=256 (N_TILES=20); non-CED prefill M in [65,512] => (512,32), [2049,4096] => (256,64)
(push)
(declare-const m (_ BitVec 32))
(declare-const is_prefill Bool)
(declare-const ced_exact Bool)
(assert (bvuge m (_ bv1 32)))
(assert (bvule m (_ bv16384 32)))
(define-fun bd () (_ BitVec 32)
  (ite ced_exact (_ bv256 32)
  (ite (and is_prefill (bvugt m (_ bv64 32)))
       (ite (bvule m (_ bv512 32)) (_ bv512 32)
       (ite (bvule m (_ bv2048 32)) (_ bv512 32)
       (ite (bvule m (_ bv4096 32)) (_ bv256 32) (_ bv256 32))))
       (ite (bvule m (_ bv64 32)) (_ bv32 32) (_ bv128 32)))))
(define-fun rm () (_ BitVec 32)
  (ite ced_exact (ite (or (bvule m (_ bv512 32)) (bvugt m (_ bv4096 32))) (_ bv32 32) (_ bv64 32))
  (ite (and is_prefill (bvugt m (_ bv64 32)))
       (ite (bvule m (_ bv512 32)) (_ bv32 32)
       (ite (bvule m (_ bv2048 32)) (_ bv64 32)
       (ite (bvule m (_ bv4096 32)) (_ bv64 32) (_ bv32 32))))
       (ite (bvule m (_ bv16 32)) (_ bv1 32) (_ bv32 32)))))
(assert (or (and ced_exact (not (= bd (_ bv256 32))))
            (and ced_exact (not (= (bvudiv (_ bv5120 32) bd) (_ bv20 32))))
            (and (not ced_exact) is_prefill (bvuge m (_ bv65 32)) (bvule m (_ bv512 32))
                 (not (and (= bd (_ bv512 32)) (= rm (_ bv32 32)))))
            (and (not ced_exact) is_prefill (bvuge m (_ bv2049 32)) (bvule m (_ bv4096 32))
                 (not (and (= bd (_ bv256 32)) (= rm (_ bv64 32)))))))
(check-sat) ; expected: unsat
(pop)
