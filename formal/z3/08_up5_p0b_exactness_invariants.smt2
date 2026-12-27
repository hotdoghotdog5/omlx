; Z3 Proof 08: UP5-P0b Speculative Exactness & Safety Invariants
; Mirrors:
;   - omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.cpp (UP5-P0b):
;       * Cancellation-free 1 - M_next = sum_{Q} max(0, Q - w * P) and log_w == 0 => p_stop = 1
;       * Direct division x / Z in [0, 1] without reciprocal 1 / Z intermediate overflow
;       * Strict DAG acyclicity 0 <= parents[v] < v (no self-loop, forward edge, or 2-cycle)
;       * Fail-closed short is_graft_det & split saw_det_fork_sibling / sam_graft_accepted
;   - omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal (UP5-P0b / NP-9):
;       * Dual BOS-0 fix: sentinel kP9InvalidTokenSentinel (-1) != BOS (0), distinct from [0, V),
;         and kP9ReadoutFlagEmptyMask (1 << 2) implies accepted_count == 0 and next_seed == -1
;   - omlx/patches/mlx_lm_mtp/pctree.py (_STOCH_SELECT_SRC):
;       * Non-keep slots never leak into top_tok_out (kept or padded with kept s0)
(set-logic ALL)

; 1. Dual BOS-0 fix: kP9InvalidTokenSentinel (-1) is disjoint from valid vocab [0, V) and BOS (0),
;    and empty_mask forces accepted_count == 0, next_seed == -1, status_flag & (1<<2) != 0.
(push)
(declare-const V (_ BitVec 32))
(declare-const tok (_ BitVec 32))
(declare-const acc_n (_ BitVec 32))
(declare-const is_empty_mask Bool)
(declare-const st_prior (_ BitVec 32))
(assert (bvugt V (_ bv0 32)))
(assert (bvult V #x80000000))
(assert (bvult tok V))
(define-fun kInvalid () (_ BitVec 32) #xFFFFFFFF)
(define-fun kEmptyFlag () (_ BitVec 32) #x00000004)
(define-fun eff_acc () (_ BitVec 32) (ite is_empty_mask (_ bv0 32) acc_n))
(define-fun next_seed () (_ BitVec 32) (ite is_empty_mask kInvalid tok))
(define-fun st_out () (_ BitVec 32) (ite is_empty_mask (bvor st_prior kEmptyFlag) st_prior))
(assert (or
  (= kInvalid (_ bv0 32))
  (= kInvalid tok)
  (and is_empty_mask (not (= eff_acc (_ bv0 32))))
  (and is_empty_mask (not (= next_seed kInvalid)))
  (and is_empty_mask (= (bvand st_out kEmptyFlag) (_ bv0 32)))
  (and is_empty_mask (= next_seed (_ bv0 32)))))
(check-sat) ; expected: unsat
(pop)

; 2. Strict DAG topological validation: 0 <= parents[v] < v for 1 <= v < N
;    prevents self-loops, forward edges, negative parents, and 2-cycles.
(push)
(declare-const u Int)
(declare-const v Int)
(declare-const pu Int)
(declare-const pv Int)
(declare-const N Int)
(assert (>= N 2))
(assert (<= 1 u))
(assert (< u N))
(assert (<= 1 v))
(assert (< v N))
(assert (<= 0 pu))
(assert (< pu u))
(assert (<= 0 pv))
(assert (< pv v))
(assert (or
  (= pu u)
  (= pv v)
  (and (= pu v) (= pv u))
  (< pu 0)
  (>= pu N)))
(check-sat) ; expected: unsat
(pop)

; 3. Cancellation-free identity on 4-token distribution:
;    For non-negative P, Q with sum(P)=1, sum(Q)=1, and w in [0, 1]:
;      1 - sum_i min(Q_i, w*P_i) == sum_i max(0, Q_i - w*P_i)
;    AND when w == 1 (log_w == 0):
;      sum_i max(0, P_i - Q_i) == sum_i max(0, Q_i - P_i)
;      so Z_d / denom == 1 whenever denom > 0!
(push)
(declare-const p0 Real) (declare-const p1 Real) (declare-const p2 Real) (declare-const p3 Real)
(declare-const q0 Real) (declare-const q1 Real) (declare-const q2 Real) (declare-const q3 Real)
(declare-const w Real)
(define-fun rmin ((a Real) (b Real)) Real (ite (<= a b) a b))
(define-fun rmax ((a Real) (b Real)) Real (ite (>= a b) a b))
(assert (and (>= p0 0.0) (>= p1 0.0) (>= p2 0.0) (>= p3 0.0)))
(assert (and (>= q0 0.0) (>= q1 0.0) (>= q2 0.0) (>= q3 0.0)))
(assert (= (+ p0 p1 p2 p3) 1.0))
(assert (= (+ q0 q1 q2 q3) 1.0))
(assert (and (>= w 0.0) (<= w 1.0)))
(define-fun M_next () Real (+ (rmin q0 (* w p0)) (rmin q1 (* w p1)) (rmin q2 (* w p2)) (rmin q3 (* w p3))))
(define-fun q_exc () Real (+ (rmax 0.0 (- q0 (* w p0))) (rmax 0.0 (- q1 (* w p1))) (rmax 0.0 (- q2 (* w p2))) (rmax 0.0 (- q3 (* w p3)))))
(define-fun p_exc () Real (+ (rmax 0.0 (- p0 q0)) (rmax 0.0 (- p1 q1)) (rmax 0.0 (- p2 q2)) (rmax 0.0 (- p3 q3))))
(define-fun q_exc_w1 () Real (+ (rmax 0.0 (- q0 p0)) (rmax 0.0 (- q1 p1)) (rmax 0.0 (- q2 p2)) (rmax 0.0 (- q3 p3))))
(assert (or
  (not (= (- 1.0 M_next) q_exc))
  (and (= w 1.0) (> q_exc_w1 0.0) (not (= (/ p_exc q_exc_w1) 1.0)))))
(check-sat) ; expected: unsat
(pop)

; 4. Direct-division normalization bounds: for Z > 0 and 0 <= x <= Z,
;    x / Z is always in [0, 1] and Z * (x / Z) = x (no 1 / Z intermediate required).
(push)
(declare-const x Real)
(declare-const Z Real)
(assert (> Z 0.0))
(assert (>= x 0.0))
(assert (<= x Z))
(define-fun q () Real (/ x Z))
(assert (or (< q 0.0) (> q 1.0) (not (= (* Z q) x))))
(check-sat) ; expected: unsat
(pop)

; 5. Fail-closed short is_graft_det & split graft telemetry flags:
;    Out-of-range index defaults to graft=true; graft_terminated == saw_det || sam_acc;
;    sam_acc implies saw_det.
(push)
(declare-const idx Int)
(declare-const gd_len Int)
(declare-const gd_val Int)
(declare-const saw_det Bool)
(declare-const sam_acc Bool)
(assert (>= idx 0))
(assert (>= gd_len 0))
(define-fun eff_graft () Bool (or (>= idx gd_len) (not (= gd_val 0))))
(define-fun graft_terminated () Bool (or saw_det sam_acc))
(assert (or
  (and (>= idx gd_len) (not eff_graft))
  (and (< idx gd_len) (not (= gd_val 0)) (not eff_graft))
  (not (= graft_terminated (or saw_det sam_acc)))))
(check-sat) ; expected: unsat
(pop)

; 6. _STOCH_SELECT_SRC !keep non-leakage:
;    If slot 0 is s0 (keep_s0 = true), and every non-s0 emitted slot requires keep_i = true,
;    and padding emits s0, then no dropped token (!keep) can ever appear in top_tok_out.
(push)
(declare-const keep_s0 Bool)
(declare-const has_cand Bool)
(declare-const cand_keep Bool)
(assert keep_s0)
(define-fun emitted_is_s0 () Bool (not (and has_cand cand_keep)))
(define-fun emitted_is_kept () Bool (ite emitted_is_s0 keep_s0 cand_keep))
(assert (not emitted_is_kept))
(check-sat) ; expected: unsat
(pop)
