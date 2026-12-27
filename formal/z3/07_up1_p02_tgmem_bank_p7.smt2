; SPDX-License-Identifier: MIT
; Z3 QF_BV Verification for Campaign UP1-P02: 16 KiB P7TgMem16K, rse_fx Overflow Freedom,
; p5_kbf_swz4 Bijection, and p7_f32_to_ordered_u32 NaN / +INFINITY Monotonicity.
(set-logic QF_BV)

; 1. P7TgMem16K == 16,384 B exact and P7ReduceEpi16K (1,536 B) fits strictly inside
(define-fun ys_bytes  () (_ BitVec 64) (bvmul (bvmul (_ bv64 64) (_ bv64 64)) (_ bv4 64)))
(define-fun ws_bytes  () (_ BitVec 64) (bvmul (_ bv2 64) (bvmul (bvmul (_ bv64 64) (_ bv64 64)) (_ bv2 64))))
(define-fun epi_bytes () (_ BitVec 64) (bvmul (_ bv3 64) (bvmul (_ bv128 64) (_ bv4 64))))
(push)
(assert (not (and (= ys_bytes (_ bv16384 64))
                  (= ws_bytes (_ bv16384 64))
                  (= epi_bytes (_ bv1536 64))
                  (bvule epi_bytes (_ bv16384 64)))))
(check-sat) ; expected: unsat
(pop)

; 2. rse_fx fixed-point uint32 overflow freedom: max BN (64) * 2^25 == 2^31 < 2^32
(declare-const n_terms (_ BitVec 64))
(declare-const q_term  (_ BitVec 64))
(assert (and (bvule n_terms (_ bv64 64))
             (bvule q_term  (_ bv33554432 64)))) ; 2^25
(define-fun max_rse_fx () (_ BitVec 64) (bvmul n_terms q_term))
(push)
(assert (bvugt max_rse_fx (_ bv4294967295 64))) ; UINT32_MAX
(check-sat) ; expected: unsat
(pop)

; 3. p5_kbf_swz4(row) = ((row & 3) << 2) ^ ((row >> 2) & 3) is an exact bijection on [0..15]
(define-fun p5_kbf_swz4 ((r (_ BitVec 8))) (_ BitVec 8)
  (bvxor (bvshl (bvand r (_ bv3 8)) (_ bv2 8))
         (bvand (bvlshr r (_ bv2 8)) (_ bv3 8))))
(declare-const r0 (_ BitVec 8))
(declare-const r1 (_ BitVec 8))
(assert (and (bvule r0 (_ bv15 8)) (bvule r1 (_ bv15 8)) (distinct r0 r1)))
(push)
(assert (or (bvugt (p5_kbf_swz4 r0) (_ bv15 8))
            (= (p5_kbf_swz4 r0) (p5_kbf_swz4 r1))))
(check-sat) ; expected: unsat
(pop)

; 4. p7_f32_to_ordered_u32 exact ordering:
;    -INF (0x007FFFFF) < finite neg < -0.0 == +0.0 (0x80000000) < finite pos < +INF (0xFF800000) < NaN (0xFFFFFFFF)
(define-fun f32_to_ord ((u (_ BitVec 32))) (_ BitVec 32)
  (let ((is_nan (and (= (bvand u #x7F800000) #x7F800000)
                     (distinct (bvand u #x007FFFFF) #x00000000)))
        (is_neg_zero (= u #x80000000)))
    (ite is_nan #xFFFFFFFF
      (ite is_neg_zero #x80000000
        (ite (distinct (bvand u #x80000000) #x00000000)
             (bvnot u)
             (bvxor u #x80000000))))))

(define-fun ord_ninf () (_ BitVec 32) (f32_to_ord #xFF800000))
(define-fun ord_nzero () (_ BitVec 32) (f32_to_ord #x80000000))
(define-fun ord_pzero () (_ BitVec 32) (f32_to_ord #x00000000))
(define-fun ord_pinf () (_ BitVec 32) (f32_to_ord #x7F800000))
(define-fun ord_qnan () (_ BitVec 32) (f32_to_ord #x7FC00000))
(define-fun ord_nnan () (_ BitVec 32) (f32_to_ord #xFFC00000))
(push)
(assert (not (and (= ord_ninf #x007FFFFF)
                  (= ord_nzero ord_pzero)
                  (= ord_pzero #x80000000)
                  (= ord_pinf #xFF800000)
                  (= ord_qnan #xFFFFFFFF)
                  (= ord_nnan #xFFFFFFFF)
                  (bvult ord_ninf ord_pzero)
                  (bvult ord_pzero ord_pinf)
                  (bvult ord_pinf ord_qnan))))
(check-sat) ; expected: unsat
(pop)

; 5. For any finite non-negative a < b (as IEEE-754 bits), f32_to_ord(a) < f32_to_ord(b) < ord(+INF) < ord(NaN)
(declare-const fa (_ BitVec 32))
(declare-const fb (_ BitVec 32))
(assert (and (= (bvand fa #x80000000) #x00000000)
             (= (bvand fb #x80000000) #x00000000)
             (bvult fa #x7F800000)
             (bvult fb #x7F800000)
             (bvult fa fb)))
(push)
(assert (not (and (bvult (f32_to_ord fa) (f32_to_ord fb))
                  (bvult (f32_to_ord fb) ord_pinf))))
(check-sat) ; expected: unsat
(pop)
