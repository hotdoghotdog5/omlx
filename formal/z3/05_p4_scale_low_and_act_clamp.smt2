; Z3 QF_BV Proof 05: P4 Low-Scale Subnormal Bit-Math, Clamped act_scale_exp, & P7 Escape Mask
; Mirrors:
;   - p4_dense_mxfp8_nax.metal:71-90   (p4_scale_low_to_bf16_exact for sc in [0..9])
;   - p1_barriers_common.metal:470,794,1229 / p6_csa2_w0p2v3.metal:148 (clamped act_scale_exp)
;   - p7_head_embed_engram.metal:436-441 (p7_sz12_nax_inline_tg_impl esc_m nibble-15 detector)
(set-logic QF_BV)

; 1. p4_scale_low_to_bf16_exact (p4_dense_mxfp8_nax.metal:71-90):
;    For sc in [0..9] and any non-zero normal f_hi exponent produced by E4M3FN * 2^(sc - 95)
;    (value in [2^-136 .. 448 * 2^-118] -> f_hi exponent in [-112 .. -86] -> biased hi_exp in [15..41]),
;    verify:
;      (a) sc + 32 stays strictly normal [32..41]
;      (b) exp = hi_exp - 24 stays <= 127
;      (c) when exp <= 0, shift = 1 - exp in [1..8] implies q + inc <= 128 (clean round to min normal 0x0080, never exp>=2!)
(push)
(declare-const sc (_ BitVec 16))
(declare-const hi_exp (_ BitVec 16))
(declare-const hi_mant7 (_ BitVec 16))
(assert (bvule sc (_ bv9 16)))
; Biased FP32 exponent of f_hi = ev * 2^(sc - 127 + 24) in [15..41] (since min non-zero E4M3 is 2^-9 -> 2^-112 -> biased 15)
(assert (bvuge hi_exp (_ bv15 16)))
(assert (bvule hi_exp (_ bv41 16)))
(assert (bvule hi_mant7 (_ bv127 16)))
(define-fun mul_exp () (_ BitVec 16) (bvadd sc (_ bv32 16)))
(define-fun exp_v () (_ BitVec 16) (bvsub hi_exp (_ bv24 16)))
(define-fun shift () (_ BitVec 16) (bvsub (_ bv1 16) exp_v))
(define-fun sig8 () (_ BitVec 16) (bvor (_ bv128 16) hi_mant7))
(define-fun q () (_ BitVec 16) (bvlshr sig8 shift))
(define-fun mask () (_ BitVec 16) (bvsub (bvshl (_ bv1 16) shift) (_ bv1 16)))
(define-fun rem () (_ BitVec 16) (bvand sig8 mask))
(define-fun half_bit () (_ BitVec 16) (bvshl (_ bv1 16) (bvsub shift (_ bv1 16))))
(define-fun inc () (_ BitVec 16)
  (ite (or (bvugt rem half_bit) (and (= rem half_bit) (= (bvand q (_ bv1 16)) (_ bv1 16))))
       (_ bv1 16) (_ bv0 16)))
(define-fun bf_sub () (_ BitVec 16) (bvadd q inc))
(assert (or
  (bvult mul_exp (_ bv1 16)) (bvugt mul_exp (_ bv254 16))
  (and (bvsge exp_v (_ bv1 16)) (bvsgt exp_v (_ bv127 16)))
  (and (bvsle exp_v (_ bv0 16)) (bvuge shift (_ bv1 16)) (bvule shift (_ bv8 16))
       (bvugt bf_sub (_ bv128 16)))))
(check-sat) ; expected: unsat
(pop)

; 2. Clamped act_scale_exp invariant (p1:470,794,1229, p6:148):
;    For ANY IEEE-754 FP32 bit pattern `pb` (incl. 0.0f, +Inf 0x7F800000, NaN 0x7FC00000!),
;    clamping e_raw to [-126..127] guarantees s_exp = e + 127 in [1..254] (never 0 or 255 -> no -Inf/NaN!)
;    and inv_exp = 127 - e in [0..254] (never 255 -> no -Inf!).
;    (NOTE: p4_act_scale_exp:40-43, p3 act_scale_fn:125-128, and p2 act_scale_e4m3:212-215 OMIT this clamp!)
(push)
(declare-const pb (_ BitVec 32))
(define-fun raw_exp8 () (_ BitVec 16) ((_ zero_extend 8) ((_ extract 30 23) pb)))
(define-fun has_mant () (_ BitVec 16)
  (ite (not (= (bvand pb #x007FFFFF) #x00000000)) (_ bv1 16) (_ bv0 16)))
(define-fun e_raw () (_ BitVec 16) (bvadd (bvsub raw_exp8 (_ bv127 16)) has_mant))
(define-fun e_clamped () (_ BitVec 16)
  (ite (bvslt e_raw (bvneg (_ bv126 16))) (bvneg (_ bv126 16))
  (ite (bvsgt e_raw (_ bv127 16)) (_ bv127 16) e_raw)))
(define-fun s_exp   () (_ BitVec 16) (bvadd e_clamped (_ bv127 16)))
(define-fun inv_exp () (_ BitVec 16) (bvsub (_ bv127 16) e_clamped))
(assert (or (bvult s_exp (_ bv1 16)) (bvugt s_exp (_ bv254 16))
            (bvugt inv_exp (_ bv254 16))))
(check-sat) ; expected: unsat
(pop)

; 3. P7 SplitZip-12b inline escape mask (p7_head_embed_engram.metal:436-441):
;    Prove (e4 & (e4 >> 1) & ((e4 & (e4 >> 1)) >> 2) & 0x1111) != 0
;    IFF at least one of the four packed 4-bit exponent nibbles equals 0xF (15)!
(push)
(declare-const e4 (_ BitVec 16))
(define-fun t0 () (_ BitVec 16) (bvand e4 (bvlshr e4 (_ bv1 16))))
(define-fun esc_m () (_ BitVec 16) (bvand (bvand t0 (bvlshr t0 (_ bv2 16))) #x1111))
(define-fun any_f () Bool
  (or (= ((_ extract 3 0) e4) #xF)
      (= ((_ extract 7 4) e4) #xF)
      (= ((_ extract 11 8) e4) #xF)
      (= ((_ extract 15 12) e4) #xF)))
(assert (not (= (not (= esc_m #x0000)) any_f)))
(check-sat) ; expected: unsat
(pop)
