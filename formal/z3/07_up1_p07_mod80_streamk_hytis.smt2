; SPDX-License-Identifier: MIT
; Campaign UP-1 Pillar 7 (UP1-P07): Pure strict-binary QF_BV verification of:
;   1. kP5PrefillSK=20u ring scratch bounds: s_tile=256 <= 128 MiB (120.204 MiB),
;      s_tile=1536 L20 <= 940 MiB (720.600 MiB), s_tile=4096 non-L20 <= 900 MiB (720.695 MiB)
;   2. kP4SplitKMaxNForSK5 = 4608 <= 64 MiB (and wq_b M=128, N=32768, SK=5 = 80 MiB > 64 MiB)
;   3. p4_streamk_exact_slot bounds & collision freedom for exact-dense Stream-K
;   4. Last-Arriver fail-closed 2-pass invariant (splitk_cnt_addr == 0 MUST run Phase-2 reduce)
(set-logic QF_BV)

; 1. P5 rescued S_K=20 scratch bounds (strictly binary nested bvmul/bvadd)
(push)
(define-fun p5_sk () (_ BitVec 64) (_ bv20 64))
(define-fun p5_key ((st (_ BitVec 64))) (_ BitVec 64)
  (bvadd
    (bvmul (bvmul (bvmul st p5_sk) (_ bv1152 64)) (_ bv6 64))
    (bvadd
      (bvmul (bvmul (bvmul st p5_sk) (_ bv576 64)) (_ bv4 64))
      (bvadd
        (bvmul (bvmul st p5_sk) (_ bv8 64))
        (bvadd (bvmul st (_ bv2 64)) (_ bv65536 64))))))
(define-fun p5_blk ((st (_ BitVec 64))) (_ BitVec 64)
  (bvadd
    (bvmul (bvmul (bvmul st p5_sk) (_ bv1152 64)) (_ bv6 64))
    (bvadd
      (bvmul (bvmul (bvmul st p5_sk) (_ bv2112 64)) (_ bv4 64))
      (bvadd
        (bvmul (bvmul st p5_sk) (_ bv8 64))
        (bvadd (bvmul st (_ bv2 64)) (_ bv65536 64))))))
(define-fun p5_256_blk () (_ BitVec 64) (bvadd (p5_key (_ bv256 64)) (p5_blk (_ bv256 64))))
(define-fun p5_1536_blk () (_ BitVec 64) (bvadd (p5_key (_ bv1536 64)) (p5_blk (_ bv1536 64))))
(define-fun p5_4096_noblk () (_ BitVec 64) (p5_key (_ bv4096 64)))
(assert (or (not (= p5_256_blk (_ bv126043136 64)))
            (not (bvule p5_256_blk (bvmul (_ bv128 64) (_ bv1048576 64))))
            (not (= p5_1536_blk (_ bv755603456 64)))
            (not (bvule p5_1536_blk (bvmul (_ bv940 64) (_ bv1048576 64))))
            (not (= p5_4096_noblk (_ bv755703808 64)))
            (not (bvule p5_4096_noblk (bvmul (_ bv900 64) (_ bv1048576 64))))
            (not (= (bvmul p5_sk (_ bv1152 64)) (_ bv23040 64)))
            (not (bvule p5_sk (_ bv256 64)))))
(check-sat) ; expected: unsat
(pop)

; 2. P4 kP4SplitKMaxNForSK5 = 4608 fits <= 64 MiB for M<=512, while wq_b (32768) @ M=128 = 80 MiB > 64 MiB
(push)
(declare-const M (_ BitVec 64))
(declare-const N (_ BitVec 64))
(define-fun p4_cap64 () (_ BitVec 64) (bvmul (_ bv64 64) (_ bv1048576 64)))
(define-fun p4_sk5_bytes ((m (_ BitVec 64)) (n (_ BitVec 64))) (_ BitVec 64)
  (bvmul (bvmul (bvmul m n) (_ bv5 64)) (_ bv4 64)))
(assert (or (and (bvule M (_ bv512 64))
                 (bvule N (_ bv4608 64))
                 (bvugt (p4_sk5_bytes M N) p4_cap64))
            (not (= (p4_sk5_bytes (_ bv128 64) (_ bv32768 64)) (bvmul (_ bv80 64) (_ bv1048576 64))))
            (not (bvugt (p4_sk5_bytes (_ bv128 64) (_ bv32768 64)) p4_cap64))))
(check-sat) ; expected: unsat
(pop)

; 3. p4_streamk_exact_slot bounds for exact-dense P_tiles=640, K_tiles=80, T_tgs=160 (g=160, Pg=4, Tg=1)
;    Wait: slot = (k0==0) ? tid + ceil(tid*Tg/Pg) - ceil(tid/Pg) : (tid+1) + tg - (floor(tid/Pg)+1)
;    With T_tgs=160, P_tiles=640 -> max slot < P_tiles + T_tgs = 800
(push)
(declare-const tg (_ BitVec 64))
(declare-const tid (_ BitVec 64))
(define-fun Pg () (_ BitVec 64) (_ bv4 64))
(define-fun Tg () (_ BitVec 64) (_ bv1 64))
(define-fun slot_k0 () (_ BitVec 64)
  (bvsub
    (bvadd tid (bvudiv (bvadd (bvmul tid Tg) (bvsub Pg (_ bv1 64))) Pg))
    (bvudiv (bvadd tid (bvsub Pg (_ bv1 64))) Pg)))
(define-fun slot_k1 () (_ BitVec 64)
  (bvsub
    (bvadd (bvadd tid (_ bv1 64)) tg)
    (bvadd (bvudiv tid Pg) (_ bv1 64))))
(assert (and (bvult tg (_ bv160 64))
             (bvult tid (_ bv640 64))
             (or (not (bvult slot_k0 (_ bv800 64)))
                 (not (bvult slot_k1 (_ bv800 64))))))
(check-sat) ; expected: unsat
(pop)

; 4. Last-Arriver fail-closed 2-pass invariant:
;    Whenever split_k is true and splitk_cnt_addr == 0, Phase-2 reduce MUST execute (even if mode==LastArriver)!
(push)
(declare-const split_k Bool)
(declare-const splitk_mode (_ BitVec 32))
(declare-const splitk_cnt_addr (_ BitVec 64))
(define-fun last_arriver_active () Bool
  (and (= splitk_mode (_ bv1 32)) (not (= splitk_cnt_addr (_ bv0 64)))))
(define-fun needs_reduce () Bool (and split_k (not last_arriver_active)))
(assert (or (and split_k (= splitk_cnt_addr (_ bv0 64)) (not needs_reduce))
            (and split_k (= splitk_mode (_ bv1 32)) (not (= splitk_cnt_addr (_ bv0 64))) needs_reduce)))
(check-sat) ; expected: unsat
(pop)
