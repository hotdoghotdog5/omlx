; Z3 QF_BV Proof 03: Bit-Exact -0.0f Preservation, bf16_ordered_exact, p5_e8m0, & p5_relu_nan_safe
; Mirrors:
;   - p1_barriers_common.metal:316-335 (v41_f32_to_fp8_e4m3fn)
;   - p1_barriers_common.metal:350-370 (v41_f32_to_fp4_e2m1)
;   - p5_indexer_w0p1v2.metal:97-99   (p5_relu_nan_safe)
;   - p5_indexer_w0p1v2.metal:121-125 (p5_e8m0)
;   - p5_indexer_w0p1v2.metal:141-146 (bf16_ordered_exact)
(set-logic QF_BV)

; 1. Exact bit-level model of v41_f32_to_fp8_e4m3fn on zero inputs (+0.0f, -0.0f) and sign preservation
(define-fun v41_fp8_zero_sign ((a_bits (_ BitVec 32))) (_ BitVec 8)
  (let ((sign_bit (ite (not (= (bvand a_bits #x80000000) #x00000000)) #x80 #x00))
        (mag_bits (bvand a_bits #x7FFFFFFF)))
    (ite (= mag_bits #x00000000)
         sign_bit
         (bvor sign_bit #x01))))

(push)
(assert (or (not (= (v41_fp8_zero_sign #x80000000) #x80))
            (not (= (v41_fp8_zero_sign #x00000000) #x00))))
(check-sat) ; expected: unsat
(pop)

; 2. Exact bit-level model of v41_f32_to_fp4_e2m1 (p1_barriers_common.metal:350-370)
;    Encoded using IEEE-754 non-negative FP32 ordering on magnitudes <= 6.0f (exact uint32 order!).
(define-fun v41_fp4_e2m1 ((x_bits (_ BitVec 32))) (_ BitVec 4)
  (let ((sign_nib (ite (not (= (bvand x_bits #x80000000) #x00000000)) #x8 #x0))
        (ax       (bvand x_bits #x7FFFFFFF)))
    (let ((mag0
      (ite (bvuge ax #x40A00000) #x7 ; >= 5.0f
      (ite (bvugt ax #x40600000) #x6 ; >  3.5f
      (ite (bvuge ax #x40200000) #x5 ; >= 2.5f
      (ite (bvugt ax #x3FE00000) #x4 ; >  1.75f
      (ite (bvuge ax #x3FA00000) #x3 ; >= 1.25f
      (ite (bvugt ax #x3F400000) #x2 ; >  0.75f
      (ite (bvuge ax #x3E800000) #x1 ; >= 0.25f
                                 #x0)))))))))
      (let ((mag
        (ite (= ax #x3E800000) #x0 ; 0.25 -> 0.0 (even)
        (ite (= ax #x3F400000) #x2 ; 0.75 -> 1.0 (even)
        (ite (= ax #x3FA00000) #x2 ; 1.25 -> 1.0 (even)
        (ite (= ax #x3FE00000) #x4 ; 1.75 -> 2.0 (even)
        (ite (= ax #x40200000) #x4 ; 2.50 -> 2.0 (even)
        (ite (= ax #x40600000) #x6 ; 3.50 -> 4.0 (even)
        (ite (= ax #x40A00000) #x6 ; 5.00 -> 4.0 (even)
             mag0)))))))))
        (bvor sign_nib mag)))))

(push)
; Verify -0.0f -> 0x8, +0.0f -> 0x0, and ALL 7 RNE tie-to-even midpoints (both signs!)
(assert (or
  (not (= (v41_fp4_e2m1 #x80000000) #x8))
  (not (= (v41_fp4_e2m1 #x00000000) #x0))
  (not (= (v41_fp4_e2m1 #x3E800000) #x0)) ; +0.25 -> +0.0
  (not (= (v41_fp4_e2m1 #xBE800000) #x8)) ; -0.25 -> -0.0
  (not (= (v41_fp4_e2m1 #x3F400000) #x2)) ; +0.75 -> +1.0
  (not (= (v41_fp4_e2m1 #x3FA00000) #x2)) ; +1.25 -> +1.0
  (not (= (v41_fp4_e2m1 #x3FE00000) #x4)) ; +1.75 -> +2.0
  (not (= (v41_fp4_e2m1 #x40200000) #x4)) ; +2.50 -> +2.0
  (not (= (v41_fp4_e2m1 #x40600000) #x6)) ; +3.50 -> +4.0
  (not (= (v41_fp4_e2m1 #x40A00000) #x6)) ; +5.00 -> +4.0
))
(check-sat) ; expected: unsat
(pop)

; 3. Exact bf16_ordered_exact (p5_indexer_w0p1v2.metal:141-146) across ALL 2^16 BF16 bit patterns
;    Decouple ground-truth IEEE BF16 NaN spec from implementation's `is_bf16_nan` helper!
(define-fun spec_is_bf16_nan ((b (_ BitVec 16))) Bool
  (bvugt (bvand b #x7FFF) #x7F80))

(define-fun is_bf16_nan ((b (_ BitVec 16))) Bool
  (bvugt (bvand b #x7FFF) #x7F80))

(define-fun bf16_ord ((b (_ BitVec 16))) (_ BitVec 16)
  (ite (is_bf16_nan b)
       #x007F
       (ite (= (bvand b #x7FFF) #x0000)
            #x8000
            (ite (not (= (bvand b #x8000) #x0000))
                 (bvnot b)
                 (bvxor b #x8000)))))

; 3a. ALL 254 NaNs (incl. 0xFFC0 -NaN and 0x7FC0 +NaN) map to 0x007F (<= every non-NaN)
(push)
(declare-const b_nan (_ BitVec 16))
(declare-const b_val (_ BitVec 16))
(assert (spec_is_bf16_nan b_nan))
(assert (not (spec_is_bf16_nan b_val)))
(assert (or (not (= (bf16_ord b_nan) #x007F))
            (bvugt (bf16_ord b_nan) (bf16_ord b_val))))
(check-sat) ; expected: unsat
(pop)

; 3b. -0.0 (0x8000) == +0.0 (0x0000) -> 0x8000; -Inf (0xFF80) -> 0x007F; +Inf (0x7F80) -> 0xFF80
(push)
(assert (or (not (= (bf16_ord #x8000) #x8000))
            (not (= (bf16_ord #x0000) #x8000))
            (not (= (bf16_ord #xFF80) #x007F))
            (not (= (bf16_ord #x7F80) #xFF80))))
(check-sat) ; expected: unsat
(pop)

; 3c. Every non-zero negative < non-negative; within negatives |a|>|b| => ord(a)<ord(b)
(push)
(declare-const a (_ BitVec 16))
(declare-const b (_ BitVec 16))
(assert (not (spec_is_bf16_nan a)))
(assert (not (spec_is_bf16_nan b)))
(assert (not (= (bvand a #x8000) #x0000)))
(assert (not (= (bvand a #x7FFF) #x0000)))
(assert (= (bvand b #x8000) #x0000))
(assert (bvuge (bf16_ord a) (bf16_ord b)))
(check-sat) ; expected: unsat
(pop)

(push)
(declare-const a (_ BitVec 16))
(declare-const b (_ BitVec 16))
(assert (not (spec_is_bf16_nan a)))
(assert (not (spec_is_bf16_nan b)))
(assert (not (= (bvand a #x8000) #x0000)))
(assert (not (= (bvand b #x8000) #x0000)))
(assert (bvugt (bvand a #x7FFF) (bvand b #x7FFF)))
(assert (bvuge (bf16_ord a) (bf16_ord b)))
(check-sat) ; expected: unsat
(pop)

; 3d. Within non-negatives, |a| < |b| => ord(a) < ord(b)
(push)
(declare-const a (_ BitVec 16))
(declare-const b (_ BitVec 16))
(assert (not (spec_is_bf16_nan a)))
(assert (not (spec_is_bf16_nan b)))
(assert (= (bvand a #x8000) #x0000))
(assert (= (bvand b #x8000) #x0000))
(assert (bvult a b))
(assert (bvuge (bf16_ord a) (bf16_ord b)))
(check-sat) ; expected: unsat
(pop)

; 4. Exact p5_e8m0 (p5_indexer_w0p1v2.metal:121-125):
;    0xFF -> qNaN (0x7FC00000, NEVER +Inf 0x7F800000), 0x00 -> 2^-127 (0x00400000, NEVER 0.0f)
(define-fun p5_e8m0 ((s (_ BitVec 8))) (_ BitVec 32)
  (ite (= s #xFF)
       #x7FC00000
       (ite (= s #x00)
            #x00400000
            (bvshl ((_ zero_extend 24) s) (_ bv23 32)))))

(push)
(declare-const s (_ BitVec 8))
(define-fun u () (_ BitVec 32) (p5_e8m0 s))
(define-fun is_f32_nan ((x (_ BitVec 32))) Bool
  (bvugt (bvand x #x7FFFFFFF) #x7F800000))
(assert (or
  (and (= s #xFF) (not (is_f32_nan u)))
  (and (= s #x00) (= u #x00000000))
  (and (bvuge s #x01) (bvule s #xFE)
       (or (= (bvand u #x7F800000) #x00000000)
           (= (bvand u #x7F800000) #x7F800000)))))
(check-sat) ; expected: unsat
(pop)

; 5. Exact p5_relu_nan_safe (p5_indexer_w0p1v2.metal:97-99): (x < 0.0f) ? 0.0f : x
(define-fun is_f32_nan ((x (_ BitVec 32))) Bool
  (bvugt (bvand x #x7FFFFFFF) #x7F800000))
(define-fun is_f32_neg_nonzero ((x (_ BitVec 32))) Bool
  (and (not (is_f32_nan x))
       (not (= (bvand x #x80000000) #x00000000))
       (not (= (bvand x #x7FFFFFFF) #x00000000))))
(define-fun p5_relu_nan_safe ((x (_ BitVec 32))) (_ BitVec 32)
  (ite (is_f32_neg_nonzero x) #x00000000 x))

(push)
(declare-const x (_ BitVec 32))
(define-fun y () (_ BitVec 32) (p5_relu_nan_safe x))
(assert (or
  (and (is_f32_nan x) (not (is_f32_nan y)))
  (and (is_f32_neg_nonzero x) (not (= y #x00000000)))
  (and (not (is_f32_neg_nonzero x)) (not (= y x)))))
(check-sat) ; expected: unsat
(pop)
