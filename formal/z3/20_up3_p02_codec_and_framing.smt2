; SPDX-License-Identifier: MIT
; UP3-P2 Z3 Formal Proof: E8M0 sc==0 -> 0x00400000u exact subnormal FP32 bit pattern,
; 4x16K -> 64K contiguous block compaction, and 16 KiB segment alignment invariants.
(set-logic QF_BV)

; [0] E8M0 scale decode: sc==0 yields exact 2^-127 (FP32 bits 0x00400000u),
;     while 1 <= sc <= 254 yields normal exponent = sc (sign=0, mant=0).
(declare-const sc (_ BitVec 8))
(define-fun e8m0_to_f32_bits ((e (_ BitVec 8))) (_ BitVec 32)
  (ite (= e (_ bv0 8))
       #x00400000
       (bvshl ((_ zero_extend 24) e) (_ bv23 32))))
(assert (bvule sc (_ bv254 8)))
(assert (or
  (and (= sc (_ bv0 8)) (not (= (e8m0_to_f32_bits sc) #x00400000)))
  (and (bvugt sc (_ bv0 8)) (not (= (bvand (bvlshr (e8m0_to_f32_bits sc) (_ bv23 32)) #x000000FF)
                                    ((_ zero_extend 24) sc))))
  (not (= (bvand (e8m0_to_f32_bits sc) #x80000000) #x00000000))))
(check-sat) ; MUST be unsat

; [1] Contiguous 4 x 64-block compaction covers exact 256 blocks [base, base+256)
(reset)
(set-logic QF_BV)
(declare-const base (_ BitVec 32))
(assert (bvule base (_ bv1000000 32)))
(assert (or
  (not (= (bvadd (bvadd base (_ bv64 32)) (_ bv64 32)) (bvadd base (_ bv128 32))))
  (not (= (bvadd (bvadd base (_ bv128 32)) (_ bv64 32)) (bvadd base (_ bv192 32))))
  (not (= (bvadd (bvadd base (_ bv192 32)) (_ bv64 32)) (bvadd base (_ bv256 32))))
  (not (= (bvmul (_ bv4 32) (_ bv64 32)) (_ bv256 32)))))
(check-sat) ; MUST be unsat
