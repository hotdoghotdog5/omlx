; Z3 QF_BV Proof 02: tgbf16 Scale Safe Domain, P3 Split-Exponent, & Zero +8u Sign-Wrap
; Mirrors:
;   - p4_dense_mxfp8_nax.metal:144-166 (p4_decode_fp8_32_to_tg sc in [10..246], sc + 8u)
;   - p3_moe_c4_b2_nax.metal:28-55,89-121 (FAST_SC, scale_fp4_dot_safe<false>, scale_fp8_dot_safe)
;   - moe_dispatch.mm:82 (c4_exp_base in [1..223] guard for FAST_SC)
(set-logic QF_BV)

; 1. FP8 UE8M0 safe domain sc in [10..246] with quantified e_fp8 in [-9..+8]:
;    sc + e_fp8 is strictly inside normal IEEE BF16/FP32 exponent range [1..254]!
(push)
(declare-const sc (_ BitVec 16))
(declare-const e_fp8 (_ BitVec 16))
(assert (bvuge sc (_ bv10 16)))
(assert (bvule sc (_ bv246 16)))
; Two's-complement signed interval [-9 .. +8]
(assert (bvsge e_fp8 (bvneg (_ bv9 16))))
(assert (bvsle e_fp8 (_ bv8 16)))
(define-fun combined_exp () (_ BitVec 16) (bvadd sc e_fp8))
(assert (or (bvsle combined_exp (_ bv0 16)) (bvsge combined_exp (_ bv255 16))))
(check-sat) ; expected: unsat
(pop)

; 2. FP4 UE8M0 safe domain sc in [2..252] with quantified e_fp4 in [-1..+2]:
;    sc + e_fp4 is strictly inside normal IEEE BF16/FP32 exponent range [1..254]!
(push)
(declare-const sc (_ BitVec 16))
(declare-const e_fp4 (_ BitVec 16))
(assert (bvuge sc (_ bv2 16)))
(assert (bvule sc (_ bv252 16)))
(assert (bvsge e_fp4 (bvneg (_ bv1 16))))
(assert (bvsle e_fp4 (_ bv2 16)))
(define-fun combined_exp () (_ BitVec 16) (bvadd sc e_fp4))
(assert (or (bvsle combined_exp (_ bv0 16)) (bvsge combined_exp (_ bv255 16))))
(check-sat) ; expected: unsat
(pop)

; 3. Zero uint8 +8u sign-wrap bug:
;    Widened uint16(sc8) + 8 NEVER wraps for sc8 in [0..254], and p4_decode_fp8_32_to_tg
;    (sc in [10..246]) gives biased FP32 scale exponent sc+8 in [18..254] (strictly normal).
(push)
(declare-const sc8 (_ BitVec 8))
(assert (bvult sc8 (_ bv255 8)))
(define-fun sc16 () (_ BitVec 16) ((_ zero_extend 8) sc8))
(define-fun shifted () (_ BitVec 16) (bvadd sc16 (_ bv8 16)))
(assert (or (bvule shifted sc16)
            (and (bvuge sc8 (_ bv10 8)) (bvule sc8 (_ bv246 8))
                 (or (bvult shifted (_ bv1 16)) (bvugt shifted (_ bv254 16))))))
(check-sat) ; expected: unsat
(pop)

; 4. C4 [113..128] is strictly inside FP4 safe domain [2..252] and round-trips through 4-bit code
(push)
(declare-const sc (_ BitVec 8))
(assert (bvuge sc (_ bv113 8)))
(assert (bvule sc (_ bv128 8)))
(define-fun code4 () (_ BitVec 4) ((_ extract 3 0) (bvsub sc (_ bv113 8))))
(define-fun dec () (_ BitVec 8) (bvadd ((_ zero_extend 4) code4) (_ bv113 8)))
(assert (or (not (= dec sc)) (bvult dec (_ bv2 8)) (bvugt dec (_ bv252 8))))
(check-sat) ; expected: unsat
(pop)

; 5. P3 scale_fp4_dot_safe<false> (p3_moe_c4_b2_nax.metal:93-95):
;    For ALL sc_u8 in [0..254], sum = sc_u8 + 141, e1 = sum >> 1, e2 = sum - e1
;    satisfies e1 + e2 == sum AND both e1, e2 are strictly normal FP32 exponents [1..254]!
(push)
(declare-const sc_u8 (_ BitVec 8))
(assert (bvule sc_u8 (_ bv254 8)))
(define-fun sum () (_ BitVec 16) (bvadd ((_ zero_extend 8) sc_u8) (_ bv141 16)))
(define-fun e1 () (_ BitVec 16) (bvlshr sum (_ bv1 16)))
(define-fun e2 () (_ BitVec 16) (bvsub sum e1))
(assert (or (not (= (bvadd e1 e2) sum))
            (bvult e1 (_ bv1 16)) (bvugt e1 (_ bv254 16))
            (bvult e2 (_ bv1 16)) (bvugt e2 (_ bv254 16))))
(check-sat) ; expected: unsat
(pop)

; 6. P3 scale_fp8_dot_safe (p3_moe_c4_b2_nax.metal:117-119):
;    For ALL sc_u8 in [0..254], sum = sc_u8 + 135, e1 = sum >> 1, e2 = sum - e1
;    satisfies e1 + e2 == sum AND both e1, e2 are strictly normal FP32 exponents [1..254]!
(push)
(declare-const sc_u8 (_ BitVec 8))
(assert (bvule sc_u8 (_ bv254 8)))
(define-fun sum () (_ BitVec 16) (bvadd ((_ zero_extend 8) sc_u8) (_ bv135 16)))
(define-fun e1 () (_ BitVec 16) (bvlshr sum (_ bv1 16)))
(define-fun e2 () (_ BitVec 16) (bvsub sum e1))
(assert (or (not (= (bvadd e1 e2) sum))
            (bvult e1 (_ bv1 16)) (bvugt e1 (_ bv254 16))
            (bvult e2 (_ bv1 16)) (bvugt e2 (_ bv254 16))))
(check-sat) ; expected: unsat
(pop)

; 7. P3 FAST_SC=true guard (moe_dispatch.mm:82):
;    With c4_exp_base in [1..223] and 4-bit nibble in [0..15],
;    (c4_exp_base + nib) + 14 is strictly inside [1..254] (0 Inf/NaN, 0 FTZ!).
;    (Exact cliff is c4_exp_base = 226 -> 226 + 15 + 14 = 255 = +Inf!)
(push)
(declare-const c4_base (_ BitVec 8))
(declare-const nib (_ BitVec 4))
(assert (bvuge c4_base (_ bv1 8)))
(assert (bvule c4_base (_ bv223 8)))
(define-fun sc_u8 () (_ BitVec 16) (bvadd ((_ zero_extend 8) c4_base) ((_ zero_extend 12) nib)))
(define-fun fast_exp () (_ BitVec 16) (bvadd sc_u8 (_ bv14 16)))
(assert (or (bvult fast_exp (_ bv1 16)) (bvugt fast_exp (_ bv254 16))))
(check-sat) ; expected: unsat
(pop)

; 8. TB-3 FP6_E2M3_nz_03125 2-bit row scale exponent (125 + sc_idx) in [125..128] is strictly normal
;    and combined with E2M3 normal exponents [-1..+2] stays strictly in [124..130] (0 Inf/NaN, 0 FTZ!).
(push)
(declare-const sc_idx (_ BitVec 16))
(declare-const e_fp6  (_ BitVec 16))
(assert (bvule sc_idx (_ bv3 16)))
(assert (bvsge e_fp6 (bvneg (_ bv1 16))))
(assert (bvsle e_fp6 (_ bv2 16)))
(define-fun sc_exp () (_ BitVec 16) (bvadd (_ bv125 16) sc_idx))
(define-fun comb_exp () (_ BitVec 16) (bvadd sc_exp e_fp6))
(assert (or (bvult comb_exp (_ bv124 16)) (bvugt comb_exp (_ bv130 16))))
(check-sat) ; expected: unsat
(pop)
