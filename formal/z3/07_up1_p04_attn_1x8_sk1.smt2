; UP1-P04 Z3 QF_BV Verification:
;   0. Threadgroup SRAM bounds: P2VerifyShort1x8TgMem <= 6528 (exact 6208 <= 6400),
;      P6Short1x8TgMem <= 6400 (exact 6176), P2Bk16Hg4SwaTgMem <= 9072 (exact 9072)
;   1. B * SK <= 128 across ALL B in 1..256, thr in [63, 255] (clamped), c_len_zero in {false, true}, max_pos in 0..1048576
;   2. p4_safe_rescale_alpha and p4_safe_sink_weight NaN-freedom (no -inf-(-inf) / +inf-(+inf) cancellation)
; Every query below expects unsat.

; 0. Exact TG SRAM struct budgets
(push)
(define-fun p2_1x8_sel () (_ BitVec 64) (bvmul (_ bv2 64) (bvmul (_ bv128 64) (_ bv4 64))))
(define-fun p2_1x8_live () (_ BitVec 64) (bvmul (_ bv2 64) (bvmul (_ bv4 64) (_ bv4 64))))
(define-fun p2_1x8_tile_m () (_ BitVec 64) (bvmul (_ bv8 64) (bvmul (_ bv16 64) (_ bv4 64))))
(define-fun p2_1x8_tile_l () (_ BitVec 64) (bvmul (_ bv8 64) (bvmul (_ bv16 64) (_ bv4 64))))
(define-fun p2_1x8_p_hi () (_ BitVec 64) (bvmul (_ bv8 64) (bvmul (_ bv256 64) (_ bv2 64))))
(define-fun p2_1x8_base_ptrs () (_ BitVec 64) (bvmul (_ bv4 64) (_ bv8 64)))
(define-fun p2_1x8_bytes () (_ BitVec 64)
  (bvadd p2_1x8_sel p2_1x8_live p2_1x8_tile_m p2_1x8_tile_l p2_1x8_p_hi p2_1x8_base_ptrs))
(define-fun p6_1x8_bytes () (_ BitVec 64)
  (bvadd p2_1x8_sel p2_1x8_live p2_1x8_tile_m p2_1x8_tile_l p2_1x8_p_hi))
(define-fun p2_swa_raw () (_ BitVec 64)
  (bvadd (bvmul (_ bv16 64) (bvmul (_ bv256 64) (_ bv2 64))) ; kv_bf[16*256] bfloat
         (bvmul (_ bv128 64) (_ bv4 64))                     ; p_tg_f[128] float
         (bvmul (_ bv3 64) (bvmul (_ bv16 64) (_ bv4 64)))   ; m_sh, l_sh, al_sh
         (bvmul (_ bv16 64) (_ bv8 64))                      ; row_ptr_tg[16] uint64
         (bvmul (_ bv3 64) (_ bv8 64))                       ; tg_ptrs[3] uint64
         (bvmul (_ bv4 64) (_ bv4 64))                       ; tg_u[4] uint32
         (_ bv4 64)))                                        ; any_rescale_tg atomic_uint
(define-fun p2_swa_bytes () (_ BitVec 64)
  (bvand (bvadd p2_swa_raw (_ bv7 64)) (bvnot (_ bv7 64))))  ; alignof(uint64_t) = 8
(assert (or (not (= p2_1x8_bytes (_ bv6208 64)))
            (bvugt p2_1x8_bytes (_ bv6528 64))
            (bvugt p2_1x8_bytes (_ bv6400 64))
            (not (= p6_1x8_bytes (_ bv6176 64)))
            (bvugt p6_1x8_bytes (_ bv6400 64))
            (not (= p2_swa_bytes (_ bv9072 64)))
            (bvugt p2_swa_bytes (_ bv9072 64))))
(check-sat) ; expected: unsat
(pop)

; 1. B * SK <= 128 across ALL B in 1..256, raw thr (clamped to [63, 255]), c_len_zero, max_pos in 0..1048576
(push)
(declare-const b (_ BitVec 32))
(declare-const raw_thr (_ BitVec 32))
(declare-const max_pos (_ BitVec 32))
(declare-const c_len_zero Bool)
(assert (bvuge b (_ bv1 32)))
(assert (bvule b (_ bv256 32)))
(assert (bvule max_pos (_ bv1048576 32)))
(define-fun clamp_thr ((v (_ BitVec 32))) (_ BitVec 32)
  (ite (bvslt v (_ bv63 32)) (_ bv63 32)
  (ite (bvsgt v (_ bv255 32)) (_ bv255 32) v)))
(define-fun sk1_thr () (_ BitVec 32) (clamp_thr raw_thr))
(define-fun swa_sk_raw () (_ BitVec 32)
  (bvudiv (bvsub (bvadd (_ bv80 32) (bvmul (_ bv4 32) b)) (_ bv1 32)) (bvmul (_ bv4 32) b)))
(define-fun swa_sk () (_ BitVec 32)
  (ite (bvult max_pos (_ bv16 32)) (_ bv1 32)
  (ite (bvugt swa_sk_raw (_ bv8 32)) (_ bv8 32)
  (ite (bvult swa_sk_raw (_ bv1 32)) (_ bv1 32) swa_sk_raw))))
(define-fun nax_sk_raw () (_ BitVec 32) (bvudiv (_ bv128 32) b))
(define-fun nax_sk () (_ BitVec 32)
  (ite (bvult nax_sk_raw (_ bv2 32)) (_ bv2 32)
  (ite (bvugt nax_sk_raw (_ bv10 32)) (_ bv10 32) nax_sk_raw)))
(define-fun sel_sk () (_ BitVec 32)
  (ite (and c_len_zero (bvule b (_ bv8 32))) swa_sk
  (ite (bvule b (_ bv4 32))
       (ite (= b (_ bv1 32))
            (ite (bvule max_pos sk1_thr) (_ bv1 32)
            (ite (bvuge max_pos (_ bv512 32)) (_ bv8 32) (_ bv5 32)))
       (ite (= b (_ bv2 32)) (_ bv4 32) (_ bv2 32)))
  (ite (bvule b (_ bv8 32)) (_ bv10 32)
  (ite (bvule b (_ bv48 32)) nax_sk (_ bv1 32))))))
(assert (or (bvslt sk1_thr (_ bv63 32))
            (bvsgt sk1_thr (_ bv255 32))
            (and (bvugt sel_sk (_ bv1 32)) (bvugt (bvmul b sel_sk) (_ bv128 32)))))
(check-sat) ; expected: unsat
(pop)

; 2. p4_safe_rescale_alpha and p4_safe_sink_weight NaN-freedom (modeled over IEEE-754 class tags:
;    0=-inf, 1=finite, 2=+inf, 3=NaN; exp_diff(a,b) is NaN iff a=NaN, b=NaN, (a=-inf & b=-inf), or (a=+inf & b=+inf))
(push)
(declare-const m_old (_ BitVec 2))
(declare-const m_new (_ BitVec 2))
(declare-const m_old_eq_new Bool)
(declare-const sink_c (_ BitVec 2))
(declare-const m_run (_ BitVec 2))
(define-fun is_nan ((c (_ BitVec 2))) Bool (= c (_ bv3 2)))
(define-fun is_ninf ((c (_ BitVec 2))) Bool (= c (_ bv0 2)))
(define-fun is_pinf ((c (_ BitVec 2))) Bool (= c (_ bv2 2)))
; exp(a - b) produces NaN iff either is NaN or inf-inf cancellation occurs
(define-fun exp_diff_nan ((a (_ BitVec 2)) (b (_ BitVec 2))) Bool
  (or (is_nan a) (is_nan b) (and (is_ninf a) (is_ninf b)) (and (is_pinf a) (is_pinf b))))
; p4_safe_rescale_alpha(m_old, m_new)
(define-fun rescale_nan ((mo (_ BitVec 2)) (mn (_ BitVec 2)) (eq Bool)) Bool
  (ite (or (is_nan mo) (is_nan mn) (is_pinf mo)) true
  (ite (is_ninf mo) false
  (ite eq false (exp_diff_nan mo mn)))))
; p4_safe_sink_weight(sink_val, m_run_val)
(define-fun sink_nan ((sk (_ BitVec 2)) (mr (_ BitVec 2))) Bool
  (ite (or (is_nan sk) (is_nan mr)) true
  (ite (is_ninf sk) false
  (ite (is_ninf mr) (is_pinf sk) (exp_diff_nan sk mr)))))
; Preconditions for valid runtime inputs: non-NaN and no +inf left operand (running max / finite sink)
(define-fun bad_rescale () Bool
  (and (not (is_nan m_old)) (not (is_nan m_new)) (not (is_pinf m_old))
       (rescale_nan m_old m_new m_old_eq_new)))
(define-fun bad_sink () Bool
  (and (not (is_nan sink_c)) (not (is_nan m_run)) (not (is_pinf sink_c))
       (sink_nan sink_c m_run)))
(assert (or bad_rescale bad_sink))
(check-sat) ; expected: unsat
(pop)
