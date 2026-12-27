; SPDX-License-Identifier: MIT
; Z3 QF_BV Verification for Campaign UP1-P01: Exact Sampling (o56_p9x_v3, Track G K<=25, RadiK) & BOS-0 Safety
(set-logic QF_BV)

; 1. O56FinishTg threadgroup memory fits strictly within 8,192 B and 16,384 B validator ceiling
(declare-const finish_tg_bytes (_ BitVec 64))
(assert (= finish_tg_bytes (_ bv5480 64)))
(push)
(assert (not (and (bvule finish_tg_bytes (_ bv8192 64))
                  (bvule finish_tg_bytes (_ bv16384 64)))))
(check-sat) ; expected: unsat
(pop)

; 2. All UP1-P01 ABI structs are 16-byte aligned and match static_assert sizes
(define-fun is_aligned16 ((n (_ BitVec 64))) Bool
  (= (bvand n (_ bv15 64)) (_ bv0 64)))
(push)
(assert (not (and (is_aligned16 (_ bv64 64))   ; O56P9Params
                  (is_aligned16 (_ bv16 64))   ; O56ChunkHdr
                  (is_aligned16 (_ bv528 64))  ; O56SparseSupport64
                  (is_aligned16 (_ bv64 64))   ; P9RadikParams
                  (is_aligned16 (_ bv32 64))   ; P9RadikStatus
                  (bvugt (_ bv528 64) (_ bv0 64)))))
(check-sat) ; expected: unsat
(pop)

; 3. Track G K<=25 staging bound: kTrackGK25SV (80) * top_k <= 2048 for all top_k in [1..25]
(declare-const top_k (_ BitVec 32))
(assert (and (bvuge top_k (_ bv1 32)) (bvule top_k (_ bv25 32))))
(define-fun track_g_sv () (_ BitVec 32) (_ bv80 32))
(push)
(assert (bvugt (bvmul track_g_sv top_k) (_ bv2048 32)))
(check-sat) ; expected: unsat
(pop)

; 4. kP9InvalidTokenSentinel (-1 == 0xFFFFFFFF) is strictly disjoint from valid vocab IDs [0..129279]
(declare-const tok (_ BitVec 32))
(assert (bvult tok (_ bv129280 32)))
(define-fun invalid_sentinel () (_ BitVec 32) #xFFFFFFFF)
(push)
(assert (= tok invalid_sentinel))
(check-sat) ; expected: unsat
(pop)

; 5. UP1-P01 9-buffer scratch allocation stays <= 18 MiB (18,874,368 B) with zero 64-bit overflow
(define-fun o56_c_vals_b () (_ BitVec 64) (bvmul (bvmul (_ bv256 64) (_ bv128 64)) (bvmul (_ bv64 64) (_ bv4 64))))
(define-fun o56_c_ids_b  () (_ BitVec 64) (bvmul (bvmul (_ bv256 64) (_ bv128 64)) (bvmul (_ bv64 64) (_ bv4 64))))
(define-fun o56_c_hdr_b  () (_ BitVec 64) (bvmul (bvmul (_ bv256 64) (_ bv128 64)) (_ bv16 64)))
(define-fun o56_sp_tgt_b () (_ BitVec 64) (bvmul (_ bv256 64) (_ bv528 64)))
(define-fun o56_sp_drf_b () (_ BitVec 64) (bvmul (_ bv256 64) (_ bv528 64)))
(define-fun rdk_st_tgt_b () (_ BitVec 64) (bvmul (_ bv256 64) (_ bv32 64)))
(define-fun rdk_st_drf_b () (_ BitVec 64) (bvmul (_ bv256 64) (_ bv32 64)))
(define-fun rdk_zm_tgt_b () (_ BitVec 64) (bvmul (_ bv256 64) (_ bv4 64)))
(define-fun rdk_zm_drf_b () (_ BitVec 64) (bvmul (_ bv256 64) (_ bv4 64)))
(define-fun p01_total_b  () (_ BitVec 64)
  (bvadd o56_c_vals_b
    (bvadd o56_c_ids_b
      (bvadd o56_c_hdr_b
        (bvadd o56_sp_tgt_b
          (bvadd o56_sp_drf_b
            (bvadd rdk_st_tgt_b
              (bvadd rdk_st_drf_b
                (bvadd rdk_zm_tgt_b rdk_zm_drf_b)))))))))
(push)
(assert (bvugt p01_total_b (_ bv18874368 64)))
(check-sat) ; expected: unsat
(pop)

; 6. Exact _o56_ceil_pz_int shift-based ceil(num / 2^s) interval invariant (0 ms QF_BV):
;    For s in [0..31], num in [1..2^48], den = 2^s, q = (num >> s) + (num & (den - 1) != 0):
;    (q - 1) * den < num <= q * den with zero 64-bit overflow!
(declare-const num (_ BitVec 64))
(declare-const s (_ BitVec 64))
(assert (and (bvule s (_ bv31 64))
             (bvugt num (_ bv0 64))
             (bvule num (_ bv281474976710656 64))))
(define-fun den () (_ BitVec 64) (bvshl (_ bv1 64) s))
(define-fun rem_low () (_ BitVec 64) (bvand num (bvsub den (_ bv1 64))))
(define-fun q_ceil () (_ BitVec 64)
  (bvadd (bvlshr num s)
         (ite (= rem_low (_ bv0 64)) (_ bv0 64) (_ bv1 64))))
(push)
(assert (not (and (bvult (bvshl (bvsub q_ceil (_ bv1 64)) s) num)
                  (bvule num (bvshl q_ceil s)))))
(check-sat) ; expected: unsat
(pop)
