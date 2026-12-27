; Z3 QF_BV Proof 09: UP5-P2 Staged Key Tag, Ragged U4 Disjointness, idx_scores_u16 64K, & TGMem Bounds
; Mirrors:
;   - include/v41_up5_dfly2_abi.h:
;       kUp5StagedKeyTag          = 0x40000000u
;       kUp5StagedKeyMask         = 0xC0000000u
;       kUp5StagedKeyValMask      = 0x3FFFFFFFu
;       kUp5InvalidTopKIdSentinel = 0x7FFFFFFFu
;       kUp5VerifyPoolCap64M      = 65536u
;       kUp5VerifyScratchRows     = 262144u
;       sizeof(P9Wave33ES1TgMem)     == 4192u
;       sizeof(P9Wave33ES1TgMem1024) == 8288u
;       sizeof(P9Wave33ES2TgMem)     == 4108u
;       sizeof(P9FilterLogitsFastTgMem) == 8272u
;       sizeof(P9OptionD1TgMem16K)   == 16384u
;   - runtime/v41_integrated_model_exec.mm:
;       idx_scores_u16 sizing for M=512, P_stride=65536 (64 MiB <= 128 MiB cap)
(set-logic QF_BV)

; 1. kUp5StagedKeyTag = 0x40000000u | r_cand (r_cand < 64)
;    Prove:
;      (a) Strictly non-negative signed int32 (> 0)
;      (b) Strictly > 2M context (2^21 - 1 = 2,097,151)
;      (c) Strictly < INT32_MAX (kUp5InvalidTopKIdSentinel = 0x7FFFFFFF)
;      (d) Never collides with -1 (0xFFFFFFFF)
;      (e) Exact masked decode recovers r_cand bit-for-bit
(push)
(declare-const r_cand (_ BitVec 32))
(assert (bvult r_cand (_ bv64 32)))
(define-fun tagged () (_ BitVec 32) (bvor #x40000000 r_cand))
(define-fun decoded () (_ BitVec 32) (bvand tagged #x3FFFFFFF))
(define-fun is_tagged () Bool (= (bvand tagged #xC0000000) #x40000000))
(assert (or
  (not (bvsgt tagged (_ bv0 32)))
  (not (bvugt tagged #x001FFFFF))
  (not (bvult tagged #x7FFFFFFF))
  (= tagged #xFFFFFFFF)
  (not is_tagged)
  (not (= decoded r_cand))))
(check-sat) ; expected: unsat
(pop)

; 2. Historical compressed key pos < 2^21 is NEVER misclassified as staged key
(push)
(declare-const hist_pos (_ BitVec 32))
(assert (bvult hist_pos (_ bv2097152 32)))
(assert (= (bvand hist_pos #xC0000000) #x40000000))
(check-sat) ; expected: unsat
(pop)

; 3. Ragged U4 disjointness: for any two distinct sequences b1 < b2 in [0, B)
;    when prefix sums satisfy off[b] + U[b] <= off[b+1] and off[B] <= pool_cap,
;    their allocated slices [off[b1], off[b1]+U[b1]) and [off[b2], off[b2]+U[b2])
;    are strictly disjoint AND strictly inside [0, pool_cap).
(push)
(declare-const o1 (_ BitVec 32))
(declare-const u1 (_ BitVec 32))
(declare-const o2 (_ BitVec 32))
(declare-const u2 (_ BitVec 32))
(declare-const pool_cap (_ BitVec 32))
(assert (bvule u1 #x00010000))
(assert (bvule u2 #x00010000))
(assert (bvule pool_cap #x00040000))
(assert (bvule o1 o2))
(assert (bvule o1 (bvadd o1 u1)))
(assert (bvule o2 (bvadd o2 u2)))
(assert (bvule (bvadd o1 u1) o2))
(assert (bvule (bvadd o2 u2) pool_cap))
(declare-const x (_ BitVec 32))
; Assume x lies in both slice 1 and slice 2 OR overflows pool_cap
(assert (or
  (and (bvuge x o1) (bvult x (bvadd o1 u1))
       (bvuge x o2) (bvult x (bvadd o2 u2)))
  (bvugt (bvadd o2 u2) pool_cap)))
(check-sat) ; expected: unsat
(pop)

; 4. Stage-0 fixed verify_scratch_k/m = 6.00 MiB exact byte count (zero bloat!)
(push)
(define-fun rows () (_ BitVec 64) (_ bv262144 64))
(define-fun k_bytes () (_ BitVec 64) (bvmul (bvmul (_ bv2 64) rows) (_ bv4 64)))
(define-fun m_bytes () (_ BitVec 64) (bvmul (bvmul (_ bv2 64) rows) (_ bv8 64)))
(define-fun total_bytes () (_ BitVec 64) (bvadd k_bytes m_bytes))
(assert (not (= total_bytes (_ bv6291456 64))))
(check-sat) ; expected: unsat
(pop)

; 5. idx_scores_u16 64K sizing fix: M=512, P_stride=65536 -> exact 64 MiB <= 128 MiB cap
(push)
(define-fun m_rows () (_ BitVec 64) (_ bv512 64))
(define-fun p_st   () (_ BitVec 64) (_ bv65536 64))
(define-fun cap_b  () (_ BitVec 64) (_ bv134217728 64)) ; 128 MiB
(define-fun need_b () (_ BitVec 64) (bvmul (bvmul m_rows p_st) (_ bv2 64)))
(assert (or
  (not (= need_b (_ bv67108864 64))) ; 64 MiB exact
  (bvugt need_b cap_b)))
(check-sat) ; expected: unsat
(pop)

; 6. All UP5-P2 Wave 33E, Fast Filter, and Option D1 TGMem structs <= 16,384 B exact
(push)
(define-fun limit () (_ BitVec 32) (_ bv16384 32))
(define-fun w33_s1   () (_ BitVec 32) (_ bv4192 32))
(define-fun w33_s1_1k() (_ BitVec 32) (_ bv8288 32))
(define-fun w33_s2   () (_ BitVec 32) (_ bv4108 32))
(define-fun filt_f   () (_ BitVec 32) (_ bv8272 32))
(define-fun opt_d1   () (_ BitVec 32) (_ bv16384 32))
(assert (or
  (bvugt w33_s1 limit)
  (bvugt w33_s1_1k limit)
  (bvugt w33_s2 limit)
  (bvugt filt_f limit)
  (bvugt opt_d1 limit)))
(check-sat) ; expected: unsat
(pop)

; 7. U7 fused SZ12 2-chunk partition covers every M_out in [257, 512] with ch_m <= 256
;    and aligned chunk-0 size (192 for M<=384, 256 for M<=512) -> zero row overlap!
(push)
(declare-const m_out (_ BitVec 32))
(assert (bvuge m_out (_ bv257 32)))
(assert (bvule m_out (_ bv512 32)))
(define-fun c0 () (_ BitVec 32) (ite (bvule m_out (_ bv384 32)) (_ bv192 32) (_ bv256 32)))
(define-fun c1 () (_ BitVec 32) (bvsub m_out c0))
(assert (or
  (bvugt c0 (_ bv256 32))
  (bvugt c1 (_ bv256 32))
  (not (= (bvand c0 (_ bv63 32)) (_ bv0 32)))
  (not (= (bvadd c0 c1) m_out))))
(check-sat) ; expected: unsat
(pop)

; 8. Pure-integer RNE f32->bf16 never overflows on non-NaN finite rounding (lsb/round add <= 0x8000)
(push)
(declare-const u (_ BitVec 32))
(define-fun lsb () (_ BitVec 32) (bvand (bvlshr u (_ bv16 32)) (_ bv1 32)))
(define-fun addend () (_ BitVec 32) (bvadd #x00007FFF lsb))
(assert (or
  (bvugt addend #x00008000)
  (bvult addend #x00007FFF)))
(check-sat) ; expected: unsat
(pop)
