; SPDX-License-Identifier: MIT
; PR-ABI-UP3 Z3 Formal Proof: 4-State Page FSM, 16 KiB Sidecar/Shard Framing,
; and idx_slab_shift=17 / Arm B 5-slot allocator bounds.
(set-logic QF_BV)

; ----------------------------------------------------------------------------
; [0] 4-state page FSM invariants (LIVE=0, DIRTY_FREE=1, ZEROING=2, CLEAN_FREE=3)
;     Prove: (a) states are pairwise disjoint,
;            (b) alloc_nozero only pops DIRTY_FREE (never ZEROING/CLEAN_FREE/LIVE),
;            (c) alloc_zeroed only claims DIRTY_FREE -> ZEROING (invisible to nozero),
;            (d) no transition jumps DIRTY_FREE -> CLEAN_FREE without ZEROING.
; ----------------------------------------------------------------------------
(declare-const s (_ BitVec 8))
(declare-const s_next (_ BitVec 8))
(declare-const op (_ BitVec 8)) ; 0=release, 1=claim_zero, 2=finish_zero_free, 3=finish_zero_live, 4=alloc_nozero, 5=alloc_clean
(define-fun valid_state ((x (_ BitVec 8))) Bool (bvule x (_ bv3 8)))
(define-fun is_nozero_eligible ((x (_ BitVec 8))) Bool (= x (_ bv1 8)))
(define-fun valid_transition ((a (_ BitVec 8)) (k (_ BitVec 8)) (b (_ BitVec 8))) Bool
  (or (and (= k (_ bv0 8)) (= a (_ bv0 8)) (= b (_ bv1 8)))
      (and (= k (_ bv1 8)) (= a (_ bv1 8)) (= b (_ bv2 8)))
      (and (= k (_ bv2 8)) (= a (_ bv2 8)) (= b (_ bv3 8)))
      (and (= k (_ bv3 8)) (= a (_ bv2 8)) (= b (_ bv0 8)))
      (and (= k (_ bv4 8)) (= a (_ bv1 8)) (= b (_ bv0 8)))
      (and (= k (_ bv5 8)) (= a (_ bv3 8)) (= b (_ bv0 8)))))

; Refute: any valid transition preserves valid_state, never admits ZEROING into nozero,
; and never moves DIRTY_FREE -> CLEAN_FREE directly.
(assert (valid_state s))
(assert (valid_transition s op s_next))
(assert (or
  (not (valid_state s_next))
  (and (= op (_ bv4 8)) (not (is_nozero_eligible s)))
  (and (= op (_ bv1 8)) (is_nozero_eligible s_next))
  (and (= s (_ bv1 8)) (= s_next (_ bv3 8)))))
(check-sat) ; MUST be unsat

; ----------------------------------------------------------------------------
; [1] 16 KiB Sidecar & Shard framing + idx_slab_shift=17 + Arm B 5-slot bounds
; ----------------------------------------------------------------------------
(reset)
(set-logic QF_BV)
(define-fun align16k () (_ BitVec 64) (_ bv16384 64))
(define-fun hdr_bytes () (_ BitVec 64) (_ bv512 64))
(define-fun odd_partial_pair () (_ BitVec 64) (_ bv12288 64))
(define-fun dspark_ring () (_ BitVec 64) (_ bv393216 64))
(define-fun win_ring () (_ BitVec 64) (_ bv2703360 64))
(define-fun dspark_off () (_ BitVec 64) align16k)
(define-fun win_off () (_ BitVec 64) (bvadd dspark_off dspark_ring))
(define-fun seg0_off () (_ BitVec 64) (bvadd win_off win_ring))
(define-fun idx_slabs () (_ BitVec 64) (_ bv8 64))
(define-fun idx_cap () (_ BitVec 64) (bvshl idx_slabs (_ bv17 64)))
(define-fun ref_cap () (_ BitVec 64) (_ bv655360 64))
(define-fun arm_b_slots () (_ BitVec 64) (_ bv5 64))
(define-fun max_intra_slots () (_ BitVec 64) (_ bv8 64))

(assert (or
  (bvugt (bvadd hdr_bytes odd_partial_pair) align16k)
  (not (= (bvand dspark_ring (_ bv16383 64)) (_ bv0 64)))
  (not (= (bvand win_ring (_ bv16383 64)) (_ bv0 64)))
  (not (= win_off (_ bv409600 64)))
  (not (= seg0_off (_ bv3112960 64)))
  (not (= (bvand seg0_off (_ bv16383 64)) (_ bv0 64)))
  (bvult idx_cap ref_cap)
  (bvugt arm_b_slots max_intra_slots)))
(check-sat) ; MUST be unsat
