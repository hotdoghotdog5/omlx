; Z3 QF_BV Proof 14: UP-5 Track II (UP5-P7..P10) Training Safety & Numerical Bounds
; Proves:
;   1. UE8M0 upper clamp fix (quantization.py:53,60): sc_u8 in [1..254], never 0 or 255 (NaN)
;   2. Constrained QUASAR Alg. 6 inside B2_14S2 {b2_base..b2_base+3}: 0 escapes & finite exponent
;   3. SunBV non-accumulating clamp [-80, +40]: 2 * c_clip <= 80 < 88 (no FP32 exp overflow)
;   4. Colab A1-Hybrid VRAM <= 95.59 GiB & Aff8 + E_lowrank stacking breaks 32.0 GiB avail floor
;   5. DFly-SFT-UP5 no-think oversample [2.94x..3.60x] keeps <think> strictly in [55.0%, 60.0%]
(set-logic QF_BV)

; 1. UE8M0 upper clamp invariant for any 32-bit IEEE-754 amax bit pattern.
(push)
(declare-const pb (_ BitVec 32))
(define-fun raw_exp8 () (_ BitVec 16) ((_ zero_extend 8) ((_ extract 30 23) pb)))
(define-fun has_mant () (_ BitVec 16)
  (ite (not (= (bvand pb #x007FFFFF) #x00000000)) (_ bv1 16) (_ bv0 16)))
(define-fun e_raw () (_ BitVec 16) (bvadd (bvsub raw_exp8 (_ bv127 16)) has_mant))
(define-fun e_clamped () (_ BitVec 16)
  (ite (bvslt e_raw (bvneg (_ bv126 16))) (bvneg (_ bv126 16))
  (ite (bvsgt e_raw (_ bv127 16)) (_ bv127 16) e_raw)))
(define-fun sc_u8 () (_ BitVec 16) (bvadd e_clamped (_ bv127 16)))
(assert (or (bvult sc_u8 (_ bv1 16)) (bvugt sc_u8 (_ bv254 16))))
(check-sat)
(pop)

; 2. Constrained QUASAR Alg. 6 strictly inside B2_14S2 {b2_base .. b2_base + 3}.
(push)
(declare-const e0 (_ BitVec 16))
(declare-const delta (_ BitVec 16))
(declare-const b2_base (_ BitVec 16))
(assert (bvule e0 (_ bv255 16)))
(assert (bvule delta (_ bv2 16)))
(assert (bvuge b2_base (_ bv1 16)))
(assert (bvule b2_base (_ bv251 16)))
(define-fun b2_max () (_ BitVec 16) (bvadd b2_base (_ bv3 16)))
(define-fun cand_raw () (_ BitVec 16) (bvsub e0 delta))
(define-fun cand_clamped () (_ BitVec 16)
  (ite (bvslt cand_raw b2_base) b2_base
  (ite (bvsgt cand_raw b2_max) b2_max cand_raw)))
(assert (or (bvslt cand_clamped b2_base)
            (bvsgt cand_clamped b2_max)
            (bvslt cand_clamped (_ bv1 16))
            (bvsgt cand_clamped (_ bv254 16))))
(check-sat)
(pop)

; 3. SunBV non-accumulating clamp [-80, +40] prevents exp(2 * c_clip) FP32 overflow (< 88).
(push)
(declare-const raw_cum (_ BitVec 32))
(define-fun c_clip () (_ BitVec 32)
  (ite (bvslt raw_cum (bvneg (_ bv80 32))) (bvneg (_ bv80 32))
  (ite (bvsgt raw_cum (_ bv40 32)) (_ bv40 32) raw_cum)))
(define-fun twice_c () (_ BitVec 32) (bvmul c_clip (_ bv2 32)))
(assert (or (bvslt c_clip (bvneg (_ bv80 32)))
            (bvsgt c_clip (_ bv40 32))
            (bvsge twice_c (_ bv88 32))))
(check-sat)
(pop)

; 4. Colab A1-Hybrid VRAM (MiB) <= 95.59 GiB (97,884 MiB) & Aff8+E_lowrank breaks 32.0 GiB (32,768 MiB).
(push)
(define-fun colab_cap () (_ BitVec 32) (_ bv97884 32))
(define-fun b16_128_115 () (_ BitVec 32) (_ bv92948 32))
(define-fun b24_128_115 () (_ BitVec 32) (_ bv93973 32))
(define-fun b32_64_115  () (_ BitVec 32) (_ bv92760 32))
; Wave 2 post-Huff8 base headroom = 32.063 GiB = 32,832 MiB (rounded down conservatively)
; Aff8 (all 37) = 47.25 MiB (rounded up 48 MiB) -> 32,784 MiB >= 32,768 MiB PASS
; Aff8 + E_lowrank (33.55 MiB -> 34 MiB) = 82 MiB -> 32,750 MiB < 32,768 MiB FAIL
(define-fun avail_floor () (_ BitVec 32) (_ bv32768 32))
(define-fun avail_base () (_ BitVec 32) (_ bv32832 32))
(define-fun avail_aff8_only () (_ BitVec 32) (bvsub avail_base (_ bv48 32)))
(define-fun avail_aff8_plus_elow () (_ BitVec 32) (bvsub avail_aff8_only (_ bv34 32)))
(assert (or (bvugt b16_128_115 colab_cap)
            (bvugt b24_128_115 colab_cap)
            (bvugt b32_64_115 colab_cap)
            (bvult avail_aff8_only avail_floor)
            (bvuge avail_aff8_plus_elow avail_floor)))
(check-sat)
(pop)

; 5. DFly-SFT-UP5 no-think oversample k in [2.94, 3.60] holds <think> in [55.0%, 60.0%].
;    Raw <think> = 8,151 / 10,000, non-<think> = 1,849 / 10,000.
;    Check 550 * (815100 + 1849 * k100) <= 815100000 <= 600 * (815100 + 1849 * k100).
(push)
(declare-const k100 (_ BitVec 64))
(assert (bvuge k100 (_ bv294 64)))
(assert (bvule k100 (_ bv360 64)))
(define-fun num_think () (_ BitVec 64) (_ bv815100000 64))
(define-fun denom () (_ BitVec 64) (bvadd (_ bv815100 64) (bvmul (_ bv1849 64) k100)))
(assert (or (bvugt (bvmul (_ bv550 64) denom) num_think)
            (bvult (bvmul (_ bv600 64) denom) num_think)))
(check-sat)
(pop)
