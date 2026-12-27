; Z3 QF_BV Verification for Pillar NP-8 (Indirect Dispatch, Split-K Capacity,
; draft_stride_k Non-Aliasing, and Exact E4M3FN Low-Scale -> BF16 Conversion)
; Every query below asserts the NEGATION of a mandatory safety/exactness
; invariant and MUST return strictly `unsat`.
(set-logic QF_BV)

; ---------------------------------------------------------------------------
; Theorem 1: 8-slot indirect dispatch offset non-overlap & 96 B bounds
; Mirrors dspark_pack.h (kDsparkIndirectNumSlots=8, kDsparkIndirectSlotBytes=12)
; and p1_barriers_common.metal (ind[0..23] == 8 x uint32_t[3]).
; ---------------------------------------------------------------------------
(push)
(declare-const s1 (_ BitVec 64))
(declare-const s2 (_ BitVec 64))
(assert (bvult s1 (_ bv8 64)))
(assert (bvult s2 (_ bv8 64)))
(define-fun off1 () (_ BitVec 64) (bvmul s1 (_ bv12 64)))
(define-fun off2 () (_ BitVec 64) (bvmul s2 (_ bv12 64)))
(define-fun word_off1 () (_ BitVec 64) (bvmul s1 (_ bv3 64)))
(define-fun bad_bounds () Bool
  (or (bvugt (bvadd off1 (_ bv12 64)) (_ bv96 64))
      (not (= (bvmul word_off1 (_ bv4 64)) off1))
      (bvuge (bvadd word_off1 (_ bv3 64)) (_ bv25 64))))
(define-fun bad_overlap () Bool
  (and (not (= s1 s2))
       (not (or (bvule (bvadd off1 (_ bv12 64)) off2)
                (bvule (bvadd off2 (_ bv12 64)) off1)))))
(assert (or bad_bounds bad_overlap))
(check-sat) ; MUST be unsat
(pop)

; ---------------------------------------------------------------------------
; Theorem 2: P9DsparkMxfp8IndArgs split-K stride no-overflow & capacity bound
; Mirrors v41_integrated_model_exec.mm main_splitk_fits / wkv_splitk_fits
; and p9_run_dspark_mxfp8_ind_nax / p9_dspark_mxfp8_splitk_reduce_ind.
; ---------------------------------------------------------------------------
(push)
(declare-const sk (_ BitVec 64))
(declare-const m_cap (_ BitVec 64))
(declare-const eff_m (_ BitVec 64))
(declare-const n_dim (_ BitVec 64))
(declare-const cap_bytes (_ BitVec 64))
(declare-const s (_ BitVec 64))
(assert (or (= sk (_ bv1 64)) (= sk (_ bv2 64)) (= sk (_ bv4 64))))
(assert (bvugt m_cap (_ bv0 64)))
(assert (bvule m_cap (_ bv256 64)))
(assert (bvugt eff_m (_ bv0 64)))
(assert (bvule eff_m m_cap))
(assert (or (= n_dim (_ bv512 64)) (= n_dim (_ bv5120 64))))
(assert (bvule cap_bytes (_ bv4294967296 64)))
; Host guard: sk * m_cap * n_dim * 4 <= cap_bytes
(assert (bvule (bvmul (bvmul (bvmul sk m_cap) n_dim) (_ bv4 64)) cap_bytes))
(assert (bvult s sk))
(define-fun total_bytes () (_ BitVec 64)
  (bvmul (bvmul (bvmul sk eff_m) n_dim) (_ bv4 64)))
(define-fun slice_end () (_ BitVec 64)
  (bvmul (bvmul (bvadd s (_ bv1 64)) eff_m) (bvmul n_dim (_ bv4 64))))
(assert (or (bvugt total_bytes cap_bytes)
            (bvugt slice_end cap_bytes)
            (bvugt slice_end total_bytes)))
(check-sat) ; MUST be unsat
(pop)

; ---------------------------------------------------------------------------
; Theorem 3: draft_stride_k / drf_stride non-aliasing for draft_logits & lse
; Mirrors p9_dspark_verify_reject_sample in p9_dspark_q4_mtp.metal.
; ---------------------------------------------------------------------------
(push)
(declare-const b1 (_ BitVec 64))
(declare-const b2 (_ BitVec 64))
(declare-const j1 (_ BitVec 64))
(declare-const j2 (_ BitVec 64))
(declare-const raw_stride (_ BitVec 64))
(declare-const k_max (_ BitVec 64))
(declare-const k_steps (_ BitVec 64))
(declare-const vocab (_ BitVec 64))
(assert (bvult b1 (_ bv64 64)))
(assert (bvult b2 (_ bv64 64)))
(assert (bvugt k_max (_ bv0 64)))
(assert (bvule k_max (_ bv8 64)))
(assert (bvugt k_steps (_ bv0 64)))
(assert (bvule k_steps k_max))
(assert (bvult j1 k_steps))
(assert (bvult j2 k_steps))
(assert (bvugt vocab (_ bv0 64)))
(assert (bvule vocab (_ bv262144 64)))
(assert (or (= raw_stride (_ bv0 64))
            (and (bvuge raw_stride k_steps) (bvule raw_stride k_max))))
(define-fun drf_stride () (_ BitVec 64)
  (ite (bvugt raw_stride (_ bv0 64)) raw_stride k_max))
(define-fun lse_idx1 () (_ BitVec 32) (bvadd (bvmul ((_ extract 31 0) b1) ((_ extract 31 0) drf_stride)) ((_ extract 31 0) j1)))
(define-fun lse_idx2 () (_ BitVec 32) (bvadd (bvmul ((_ extract 31 0) b2) ((_ extract 31 0) drf_stride)) ((_ extract 31 0) j2)))
(define-fun max_lse_elems () (_ BitVec 32) (bvmul (_ bv64 32) ((_ extract 31 0) drf_stride)))
; Tightened row-index disjointness + exact 64-bit no-overflow bound:
; since lse_idx1, lse_idx2 < 512 and vocab <= 262144, (lse_idx + 1) * vocab <= 512 * 262144 << 2^32 << 2^64,
; and lse_idx1 != lse_idx2 implies [lse_idx1*V, (lse_idx1+1)*V) and [lse_idx2*V, (lse_idx2+1)*V) are disjoint.
(define-fun no_ovf () Bool
  (bvule (bvmul ((_ zero_extend 32) max_lse_elems) vocab) (_ bv134217728 64)))
(define-fun idx_disjoint () Bool
  (or (= lse_idx1 lse_idx2)
      (bvule (bvadd lse_idx1 (_ bv1 32)) lse_idx2)
      (bvule (bvadd lse_idx2 (_ bv1 32)) lse_idx1)))
(assert (or
  (bvuge lse_idx1 max_lse_elems)
  (bvuge lse_idx2 max_lse_elems)
  (not no_ovf)
  (and (not (and (= b1 b2) (= j1 j2)))
       (or (= lse_idx1 lse_idx2) (not idx_disjoint)))))
(check-sat) ; MUST be unsat
(pop)

; ---------------------------------------------------------------------------
; Theorem 4: p9_scale_low_to_bf16_u16_exact domain & FTZ-free exponent bounds
; For all sc in [0..9] and all finite nonzero E4M3FN codes (e in [0..15],
; m in [0..7], excluding NaN e=15,m=7 and zero e=0,m=0):
;   1. f_hi = val * 2^24 has biased FP32 exponent strictly in [15, 41]
;      (never subnormal/FTZ, never overflows).
;   2. exp = biased_exp_hi - 24 equals the exact unbiased BF16 biased exponent.
;   3. When exp <= 0 and shift = 1 - exp < 9, shift is strictly in [1, 8]
;      (zero shift >= 32 UB, half_bit = 1 << (shift - 1) valid in [0, 7]).
; ---------------------------------------------------------------------------
(push)
(declare-const sc (_ BitVec 32))
(declare-const e (_ BitVec 32))
(declare-const m (_ BitVec 32))
(assert (bvult sc (_ bv10 32)))
(assert (bvule e (_ bv15 32)))
(assert (bvule m (_ bv7 32)))
(assert (not (and (= e (_ bv15 32)) (= m (_ bv7 32))))) ; exclude E4M3FN NaN
(assert (not (and (= e (_ bv0 32)) (= m (_ bv0 32)))))   ; exclude zero
; Exact E4M3FN unbiased exponent: e>0 => e-7; e==0 => -9 + floor(log2(m))
(define-fun fp8_unb_e () (_ BitVec 32)
  (ite (bvugt e (_ bv0 32))
       (bvsub e (_ bv7 32))
       (ite (bvuge m (_ bv4 32))
            (_ bv4294967289 32) ; -7
            (ite (bvuge m (_ bv2 32))
                 (_ bv4294967288 32) ; -8
                 (_ bv4294967287 32))))) ; -9
; True unbiased exponent after UE8M0 scale 2^(sc - 127)
(define-fun val_unb_e () (_ BitVec 32)
  (bvadd fp8_unb_e (bvsub sc (_ bv127 32))))
; Biased FP32 exponent of f_hi = val * 2^24
(define-fun biased_exp_hi () (_ BitVec 32)
  (bvadd (bvadd val_unb_e (_ bv24 32)) (_ bv127 32)))
; Shader computes signed exp = int(biased_exp_hi) - 24
(define-fun bf16_exp () (_ BitVec 32) (bvsub biased_exp_hi (_ bv24 32)))
(define-fun shift () (_ BitVec 32) (bvsub (_ bv1 32) bf16_exp))
(define-fun bad_hi_exp () Bool
  (or (bvslt biased_exp_hi (_ bv15 32)) (bvsgt biased_exp_hi (_ bv41 32))))
(define-fun bad_bf16_exp () Bool
  (not (= bf16_exp (bvadd val_unb_e (_ bv127 32)))))
(define-fun bad_shift () Bool
  (and (bvsle bf16_exp (_ bv0 32))
       (bvslt shift (_ bv9 32))
       (or (bvslt shift (_ bv1 32)) (bvsgt shift (_ bv8 32)))))
(assert (or bad_hi_exp bad_bf16_exp bad_shift))
(check-sat) ; MUST be unsat
(pop)

; ---------------------------------------------------------------------------
; Theorem 5: p9_scale_low_to_bf16_u16_exact subnormal carry & RNE exactness
; For shift in [1..8] and sig8 in [0x80..0xFF], (q + inc) fits in 8 bits
; (<= 0x80), so (sign16 | (q + inc)) never corrupts the sign bit and a carry
; out of 0x7F produces exact 0x0080 (minimum normal BF16 = 2^-126).
; ---------------------------------------------------------------------------
(push)
(declare-const shift (_ BitVec 32))
(declare-const sig8 (_ BitVec 32))
(assert (bvuge shift (_ bv1 32)))
(assert (bvule shift (_ bv8 32)))
(assert (bvuge sig8 (_ bv128 32)))
(assert (bvule sig8 (_ bv255 32)))
(define-fun q () (_ BitVec 32) (bvlshr sig8 shift))
(define-fun mask () (_ BitVec 32) (bvsub (bvshl (_ bv1 32) shift) (_ bv1 32)))
(define-fun rem () (_ BitVec 32) (bvand sig8 mask))
(define-fun half_bit () (_ BitVec 32) (bvshl (_ bv1 32) (bvsub shift (_ bv1 32))))
(define-fun inc () (_ BitVec 32)
  (ite (or (bvugt rem half_bit)
           (and (= rem half_bit) (not (= (bvand q (_ bv1 32)) (_ bv0 32)))))
       (_ bv1 32)
       (_ bv0 32)))
(define-fun res () (_ BitVec 32) (bvadd q inc))
(assert (bvugt res (_ bv128 32)))
(check-sat) ; MUST be unsat
(pop)
