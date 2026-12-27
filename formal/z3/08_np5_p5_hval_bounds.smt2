; Z3 QF_BV Proof 08: NP-5 P5 Drop-q_beg h_val Bounds, Stratum Containment, Non-Divisible Clamp & q_beg-Independence
; Mirrors: omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal:328-332,2741-2742
; Decomposed into 5 completely decoupled non-incremental checks via (reset) so neither Z3 4.15.4
; nor Z3 5.x ever mixes 32-bit bvurem with 64-bit bvmul(st64, stride64) or bit-blasts a symbolic divider:
;   [0a] q_beg-independence of pre-modulo hash x_hash_a == x_hash_b (QF_BV, ZERO bvurem, ZERO 64-bit bvmul).
;   [0b] Universal remainder bound: 0 <= (mod h_any stride) < stride over u32 h_any in [0, 2^32) and 1 < stride <= 4096 (QF_NIA).
;   [1]  Raw no-wrap lower bound and clamped [base64, total_tiles64) bounds for any rem_lt < stride (ZERO bvurem).
;   [2]  Stratum upper bound: base_any + zext(rem_lt) < base_any + zext(stride) for any rem_lt < stride.
;   [3]  Exact 64-bit distributivity over P5 stratum domain (st <= 16384, 1 < stride <= 4096):
;        (st64 + 1) * stride64 == base64 + stride64 (with [0b]+[2] => tile64_raw < (st64 + 1) * stride64).
(set-logic QF_BV)
(declare-const st (_ BitVec 32))
(declare-const q_beg_a (_ BitVec 32))
(declare-const q_beg_b (_ BitVec 32))
(assert (not (= q_beg_a q_beg_b)))
(define-fun x_hash_a () (_ BitVec 32) (bvmul st (_ bv2654435761 32)))
(define-fun x_hash_b () (_ BitVec 32) (bvmul st (_ bv2654435761 32)))
(assert (not (= x_hash_a x_hash_b)))
(check-sat) ; expected: unsat

(reset)
(set-logic QF_NIA)
(declare-const h_any Int)
(declare-const stride Int)
(assert (and (<= 0 h_any) (< h_any 4294967296)))
(assert (and (< 1 stride) (<= stride 4096)))
(assert (or (< (mod h_any stride) 0) (>= (mod h_any stride) stride)))
(check-sat) ; expected: unsat

(reset)
(set-logic QF_BV)
(declare-const st (_ BitVec 32))
(declare-const stride (_ BitVec 32))
(declare-const total_tiles (_ BitVec 32))
(declare-const rem_lt (_ BitVec 32))
(assert (bvugt stride (_ bv1 32)))
(assert (bvule stride (_ bv4096 32)))
(assert (bvugt total_tiles (_ bv0 32)))
(assert (bvule total_tiles (_ bv16384 32)))
(assert (bvult rem_lt stride)) ; established by check [0b]: h_val < stride
(define-fun st64 () (_ BitVec 64) ((_ zero_extend 32) st))
(define-fun stride64 () (_ BitVec 64) ((_ zero_extend 32) stride))
(define-fun total_tiles64 () (_ BitVec 64) ((_ zero_extend 32) total_tiles))
(define-fun base64 () (_ BitVec 64) (bvmul st64 stride64))
(define-fun tile64_raw () (_ BitVec 64) (bvadd base64 ((_ zero_extend 32) rem_lt)))
(define-fun tile64_clamped () (_ BitVec 64)
  (ite (bvult tile64_raw total_tiles64) tile64_raw (bvsub total_tiles64 (_ bv1 64))))
(assert (bvult base64 total_tiles64))
(assert (or (bvult tile64_raw base64)
            (bvult tile64_clamped base64)
            (bvuge tile64_clamped total_tiles64)))
(check-sat) ; expected: unsat

(reset)
(set-logic QF_BV)
(declare-const base_any (_ BitVec 64))
(declare-const stride (_ BitVec 32))
(declare-const total_tiles (_ BitVec 32))
(declare-const rem_lt (_ BitVec 32))
(assert (bvugt stride (_ bv1 32)))
(assert (bvule stride (_ bv4096 32)))
(assert (bvugt total_tiles (_ bv0 32)))
(assert (bvule total_tiles (_ bv16384 32)))
(assert (bvult base_any ((_ zero_extend 32) total_tiles)))
(assert (bvult rem_lt stride))
(assert (bvuge (bvadd base_any ((_ zero_extend 32) rem_lt)) (bvadd base_any ((_ zero_extend 32) stride))))
(check-sat) ; expected: unsat

(reset)
(set-logic QF_BV)
(declare-const st (_ BitVec 32))
(declare-const stride (_ BitVec 32))
(assert (bvule st (_ bv16384 32)))
(assert (bvugt stride (_ bv1 32)))
(assert (bvule stride (_ bv4096 32)))
(define-fun st64 () (_ BitVec 64) ((_ zero_extend 32) st))
(define-fun stride64 () (_ BitVec 64) ((_ zero_extend 32) stride))
(assert (not (= (bvmul (bvadd st64 (_ bv1 64)) stride64)
                (bvadd (bvmul st64 stride64) stride64))))
(check-sat) ; expected: unsat
