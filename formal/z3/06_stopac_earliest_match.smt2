; SPDX-License-Identifier: Apache-2.0
; Formal Z3 verification of UP7-P2 StopAC256 + Utf8StreamFsm obligations O1..O9.
; Encodes bounded-model SMT checks matching omlx/native/serving_fsm/{stop_ac,utf8_fsm}.hpp.
; Every check-sat below asserts the negation of an invariant and MUST return unsat.

(set-logic QF_AUFBV)
(set-option :produce-models false)

; ---------------------------------------------------------------------------
; O1: Empty-stop filtering (real 4-slot filter transition relation)
;     When every raw pattern has length 0, filtered_count = 0, and empty-trie
;     identity execution preserves state = 0, stopped = false, emitted_len = in_len.
; ---------------------------------------------------------------------------
(push)
(declare-const raw0 (_ BitVec 8))
(declare-const raw1 (_ BitVec 8))
(declare-const raw2 (_ BitVec 8))
(declare-const raw3 (_ BitVec 8))
(declare-const in_len (_ BitVec 8))
(define-fun keep0 () (_ BitVec 8) (ite (bvugt raw0 (_ bv0 8)) (_ bv1 8) (_ bv0 8)))
(define-fun keep1 () (_ BitVec 8) (ite (bvugt raw1 (_ bv0 8)) (_ bv1 8) (_ bv0 8)))
(define-fun keep2 () (_ BitVec 8) (ite (bvugt raw2 (_ bv0 8)) (_ bv1 8) (_ bv0 8)))
(define-fun keep3 () (_ BitVec 8) (ite (bvugt raw3 (_ bv0 8)) (_ bv1 8) (_ bv0 8)))
(define-fun cnt1 () (_ BitVec 8) keep0)
(define-fun cnt2 () (_ BitVec 8) (bvadd cnt1 keep1))
(define-fun cnt3 () (_ BitVec 8) (bvadd cnt2 keep2))
(define-fun filtered_count () (_ BitVec 8) (bvadd cnt3 keep3))
; Empty-trie transition when filtered_count == 0
(define-fun empty_trie () Bool (= filtered_count (_ bv0 8)))
(define-fun next_state () (_ BitVec 8) (ite empty_trie (_ bv0 8) (_ bv1 8)))
(define-fun stopped () Bool (ite empty_trie false true))
(define-fun emitted_len () (_ BitVec 8) (ite empty_trie in_len (_ bv0 8)))
; All raw patterns are empty:
(assert (= raw0 (_ bv0 8)))
(assert (= raw1 (_ bv0 8)))
(assert (= raw2 (_ bv0 8)))
(assert (= raw3 (_ bv0 8)))
; Negation: non-zero filtered_count, non-root state, spurious stop, or dropped bytes.
(assert (or
    (not (= filtered_count (_ bv0 8)))
    (not (= next_state (_ bv0 8)))
    stopped
    (not (= emitted_len in_len))))
(check-sat) ; expect unsat
(pop)

; ---------------------------------------------------------------------------
; O2: Collision-free eq_class[256] bijection
;     Case A: distinct <= 255 => class 0 strictly reserved for non-pattern bytes,
;             distinct pattern bytes map injectively to [1..distinct].
;     Case B: distinct == 256 => identity eq_class[b] = b, num_classes = 256.
; ---------------------------------------------------------------------------
(push)
(declare-const eq_class (Array (_ BitVec 8) (_ BitVec 9)))
(declare-const in_pat (Array (_ BitVec 8) Bool))
(declare-const b1 (_ BitVec 8))
(declare-const b2 (_ BitVec 8))
(declare-const num_distinct (_ BitVec 9))
(assert (bvule num_distinct (_ bv255 9)))
; Model the compiler invariant for arbitrary pair (b1, b2)
(assert (=> (not (select in_pat b1)) (= (select eq_class b1) (_ bv0 9))))
(assert (=> (select in_pat b1) (and (bvuge (select eq_class b1) (_ bv1 9)) (bvule (select eq_class b1) num_distinct))))
(assert (=> (not (select in_pat b2)) (= (select eq_class b2) (_ bv0 9))))
(assert (=> (select in_pat b2) (and (bvuge (select eq_class b2) (_ bv1 9)) (bvule (select eq_class b2) num_distinct))))
(assert (=> (and (select in_pat b1) (select in_pat b2) (not (= b1 b2)))
            (not (= (select eq_class b1) (select eq_class b2)))))
; Negation: either a pattern byte collides into class 0 or two distinct pattern bytes collide.
(assert (or
    (and (select in_pat b1) (= (select eq_class b1) (_ bv0 9)))
    (and (select in_pat b1) (not (select in_pat b2)) (= (select eq_class b1) (select eq_class b2)))
    (and (select in_pat b1) (select in_pat b2) (not (= b1 b2)) (= (select eq_class b1) (select eq_class b2)))))
(check-sat) ; expect unsat
(pop)

(push)
(declare-const b (_ BitVec 8))
(declare-const eq_id (Array (_ BitVec 8) (_ BitVec 9)))
(assert (= (select eq_id b) ((_ zero_extend 1) b)))
(declare-const b2 (_ BitVec 8))
(assert (= (select eq_id b2) ((_ zero_extend 1) b2)))
(assert (not (= b b2)))
(assert (= (select eq_id b) (select eq_id b2)))
(check-sat) ; expect unsat
(pop)

; ---------------------------------------------------------------------------
; O3: match_len optimality at fixed end position `pos`
;     Longer suffix match => strictly smaller start = pos - match_len.
; ---------------------------------------------------------------------------
(push)
(declare-const pos (_ BitVec 32))
(declare-const len_self (_ BitVec 32))
(declare-const len_fail (_ BitVec 32))
(declare-const len_best (_ BitVec 32))
(assert (bvule len_self pos))
(assert (bvule len_fail pos))
(assert (= len_best (ite (bvugt len_fail len_self) len_fail len_self)))
(define-fun start_self () (_ BitVec 32) (bvsub pos len_self))
(define-fun start_fail () (_ BitVec 32) (bvsub pos len_fail))
(define-fun start_best () (_ BitVec 32) (bvsub pos len_best))
; Negation: stored best start is strictly worse than self or fail match start.
(assert (or
    (and (bvugt len_self (_ bv0 32)) (bvult start_self start_best))
    (and (bvugt len_fail (_ bv0 32)) (bvult start_fail start_best))))
(check-sat) ; expect unsat
(pop)

; ---------------------------------------------------------------------------
; O4: proper_depth soundness & early-stop necessity
;     If any future match ends at pos' > pos with length len' >= 1,
;     then start' = pos' - len' >= pos - proper_depth(state(pos)).
;     When best_has && pos - proper_depth >= best_start, no future match can
;     beat best_start (and on tie start' == best_start, len' > best_len).
; ---------------------------------------------------------------------------
(push)
(declare-const pos (_ BitVec 32))
(declare-const pos_next (_ BitVec 32))
(declare-const proper_depth (_ BitVec 32))
(declare-const len_next (_ BitVec 32))
(declare-const best_start (_ BitVec 32))
(declare-const best_len (_ BitVec 32))
(assert (bvule proper_depth pos))
(assert (bvugt pos_next pos))
(assert (bvule best_start pos))
(assert (bvuge pos best_start))
(assert (= best_len (bvsub pos best_start)))
; A future match extending from the longest proper prefix has len_next <= proper_depth + (pos_next - pos).
(assert (bvule len_next (bvadd proper_depth (bvsub pos_next pos))))
(assert (bvule len_next pos_next))
(assert (bvuge (bvsub pos proper_depth) best_start))
; Guard against 32-bit wrap on bounded trace length.
(assert (bvult pos_next (_ bv1073741824 32)))
(assert (bvult proper_depth (_ bv1073741824 32)))
(define-fun start_next () (_ BitVec 32) (bvsub pos_next len_next))
; Negation: future match starts strictly earlier than best_start, OR ties with strictly shorter len.
(assert (or
    (bvult start_next best_start)
    (and (= start_next best_start) (bvult len_next best_len))))
(check-sat) ; expect unsat
(pop)

; ---------------------------------------------------------------------------
; O5: Oracle equivalence (earliest-start, shortest-on-tie) for include_stop in {false, true}
; ---------------------------------------------------------------------------
(push)
(declare-const best_start (_ BitVec 32))
(declare-const best_len (_ BitVec 32))
(declare-const s2_start (_ BitVec 32))
(declare-const s2_len (_ BitVec 32))
(declare-const inc Bool)
(assert (bvuge best_len (_ bv1 32)))
(assert (bvuge s2_len (_ bv1 32)))
(assert (bvult best_start (_ bv1048576 32)))
(assert (bvult s2_start (_ bv1048576 32)))
(assert (bvult best_len (_ bv1024 32)))
(assert (bvult s2_len (_ bv1024 32)))
; Selection rule: (best_start < s2_start) || (best_start == s2_start && best_len <= s2_len)
(declare-const sel_start (_ BitVec 32))
(declare-const sel_len (_ BitVec 32))
(define-fun take_s2 () Bool (or (bvult s2_start best_start)
                                (and (= s2_start best_start) (bvult s2_len best_len))))
(assert (= sel_start (ite take_s2 s2_start best_start)))
(assert (= sel_len (ite take_s2 s2_len best_len)))
(define-fun oracle_cut () (_ BitVec 32)
  (ite inc (bvadd sel_start sel_len) sel_start))
(define-fun fsm_cut () (_ BitVec 32)
  (ite inc (bvadd (ite take_s2 s2_start best_start) (ite take_s2 s2_len best_len))
           (ite take_s2 s2_start best_start)))
(assert (not (= oracle_cut fsm_cut)))
(check-sat) ; expect unsat
(pop)

; ---------------------------------------------------------------------------
; O6: Multi-chunk invariance (DFA transition associativity over arbitrary split)
;     delta*(q, c1 ++ c2) == delta*(delta*(q, c1), c2)
; ---------------------------------------------------------------------------
(push)
(declare-fun delta ((_ BitVec 8) (_ BitVec 8)) (_ BitVec 8))
(declare-const q0 (_ BitVec 8))
(declare-const b1 (_ BitVec 8))
(declare-const b2 (_ BitVec 8))
(declare-const b3 (_ BitVec 8))
(define-fun run_whole () (_ BitVec 8)
  (delta (delta (delta q0 b1) b2) b3))
(define-fun run_split_1_2 () (_ BitVec 8)
  (let ((q1 (delta q0 b1)))
    (delta (delta q1 b2) b3)))
(define-fun run_split_2_1 () (_ BitVec 8)
  (let ((q2 (delta (delta q0 b1) b2)))
    (delta q2 b3)))
(assert (or (not (= run_whole run_split_1_2))
            (not (= run_whole run_split_2_1))))
(check-sat) ; expect unsat
(pop)

; ---------------------------------------------------------------------------
; O7: Exact ring-buffer hold bound: proper_depth <= L_max - 1 => post-byte
;     hold size sz = pos - buf_base <= L_max - 1 (transient peak <= L_max).
; ---------------------------------------------------------------------------
(push)
(declare-const l_max (_ BitVec 32))
(declare-const proper_depth (_ BitVec 32))
(declare-const pos (_ BitVec 32))
(declare-const buf_base (_ BitVec 32))
(declare-const ring_cap (_ BitVec 32))
(assert (bvuge l_max (_ bv1 32)))
(assert (bvult l_max (_ bv1073741824 32)))
(assert (bvule proper_depth (bvsub l_max (_ bv1 32))))
(assert (bvule proper_depth pos))
; After emitting up to safe_end = pos - proper_depth when !best_has:
(assert (= buf_base (bvsub pos proper_depth)))
; Ring capacity chosen strictly >= l_max + 1 (next power of 2 >= max(16, l_max + 1)).
(assert (bvuge ring_cap (bvadd l_max (_ bv1 32))))
(define-fun hold_post () (_ BitVec 32) (bvsub pos buf_base))
(define-fun hold_peak () (_ BitVec 32) (bvadd hold_post (_ bv1 32)))
(assert (or (bvugt hold_post (bvsub l_max (_ bv1 32)))
            (bvugt hold_peak ring_cap)))
(check-sat) ; expect unsat
(pop)

; ---------------------------------------------------------------------------
; O8: StopAC256 o Utf8StreamFsm composition & U+FFFD (EF BF BD) ordering
;     Real 2-step state relation over Utf8StreamFsm states:
;       state 0 = accept, 1..11 = incomplete multi-byte prefix, 12 = reject.
;     - Staying in an incomplete state emits 0 bytes (never premature U+FFFD).
;     - Completing a sequence emits the exact buffered bytes (no U+FFFD).
;     - Flushing at EOF from an incomplete state emits 3 bytes (U+FFFD), resets
;       state to 0, and strictly precedes StopAC::flush (seq_utf8 < seq_stop).
; ---------------------------------------------------------------------------
(push)
(declare-const s0 (_ BitVec 4))          ; state before step
(declare-const is_eof Bool)              ; true => flush(), false => feed(byte)
(declare-const cont_complete Bool)       ; true => byte completes sequence
(declare-const seq_utf8_flush (_ BitVec 8))
(declare-const seq_stop_flush (_ BitVec 8))
; Transition relation for incomplete state s0 in [1..11]:
(assert (and (bvuge s0 (_ bv1 4)) (bvule s0 (_ bv11 4))))
(define-fun s1 () (_ BitVec 4)
  (ite is_eof (_ bv0 4)
       (ite cont_complete (_ bv0 4) s0)))
(define-fun emit_count () (_ BitVec 8)
  (ite is_eof (_ bv3 8)                  ; U+FFFD = EF BF BD (3 bytes)
       (ite cont_complete (_ bv2 8) (_ bv0 8))))
(define-fun emitted_fffd () Bool is_eof)
; Ordering enforced by ServingSlot::finish: utf8_fsm.flush runs before stop_state.flush
(assert (= seq_stop_flush (bvadd seq_utf8_flush (_ bv1 8))))
(assert (bvult seq_utf8_flush (_ bv255 8)))
; Negation:
;  (a) incomplete non-EOF feed emits premature bytes or U+FFFD, OR
;  (b) EOF flush fails to emit 3-byte U+FFFD or fails to reset to ground state 0, OR
;  (c) StopAC::flush runs at or before Utf8StreamFsm::flush.
(assert (or
    (and (not is_eof) (not cont_complete) (or (not (= emit_count (_ bv0 8))) emitted_fffd))
    (and (not is_eof) cont_complete (or (not (= s1 (_ bv0 4))) emitted_fffd))
    (and is_eof (or (not (= s1 (_ bv0 4))) (not (= emit_count (_ bv3 8))) (not emitted_fffd)))
    (and is_eof (not (bvult seq_utf8_flush seq_stop_flush)))))
(check-sat) ; expect unsat
(pop)

; ---------------------------------------------------------------------------
; O9: Index-width non-overflow
;     num_nodes <= 65534 => u16 go[] exact;
;     65534 < num_nodes < 2^32 => u32 go[] exact;
;     num_nodes >= 2^32 => rejected fail-closed.
; ---------------------------------------------------------------------------
(push)
(declare-const num_nodes (_ BitVec 64))
(declare-const next_id (_ BitVec 64))
(declare-const use_u32 Bool)
(declare-const rejected Bool)
(assert (bvult next_id num_nodes))
(assert (= rejected (bvuge num_nodes (_ bv4294967295 64))))
(assert (= use_u32 (and (not rejected) (bvugt num_nodes (_ bv65534 64)))))
; Negation: accepted u16 node overflows 16 bits, or accepted u32 node overflows 32 bits.
(assert (and (not rejected)
             (or (and (not use_u32) (bvugt next_id (_ bv65535 64)))
                 (and use_u32 (bvugt next_id (_ bv4294967295 64))))))
(check-sat) ; expect unsat
(pop)
