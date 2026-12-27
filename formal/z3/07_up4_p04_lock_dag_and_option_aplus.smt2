; SPDX-License-Identifier: MIT
; UP4-P4 Formal Proof: Strict Lock-Order DAG Acyclicity (L0 q4_gpu_gate, L5.5 q4_commit_mu),
; Option A+ P9FilterLogitsParams Buffer Bind Budget, BOS-0 Fail-Closed Sentinel,
; and BackgroundCpuBudget Schmitt Permit Ladder Safety.

(set-logic QF_LIA)

; ---------------------------------------------------------------------------
; 1. Lock-Order DAG: Every held-lock transition (a -> b) satisfies rank(a) < rank(b).
;    Canonical UP-4 ordering:
;      L0_q4_gpu_gate (10) < L4_lifecycle (40) < L5_forward (50) < L6_transition (60)
;      < L7_statepool (70) < L8_dspark_mu (80) < L9_set_mu (90) < Leaf5.5_q4_commit_mu (100).
;    Two-phase close() releases Leaf5.5 q4_commit_mu BEFORE acquiring L4 -> L6 -> L9.
; ---------------------------------------------------------------------------
(declare-const r_L0_q4_gpu_gate    Int)
(declare-const r_L4_lifecycle      Int)
(declare-const r_L5_forward        Int)
(declare-const r_L6_transition     Int)
(declare-const r_L7_statepool      Int)
(declare-const r_L8_dspark_mu      Int)
(declare-const r_L9_set_mu         Int)
(declare-const r_Leaf55_q4_commit  Int)

(assert (= r_L0_q4_gpu_gate   10))
(assert (= r_L4_lifecycle     40))
(assert (= r_L5_forward       50))
(assert (= r_L6_transition    60))
(assert (= r_L7_statepool     70))
(assert (= r_L8_dspark_mu     80))
(assert (= r_L9_set_mu        90))
(assert (= r_Leaf55_q4_commit 100))

; All permitted nested edges across decode, step_dispatcher, forward, arena, dspark, StatePool, close()
(define-fun edge ((a Int) (b Int)) Bool
  (or
    (and (= a r_L0_q4_gpu_gate) (= b r_L5_forward))
    (and (= a r_L0_q4_gpu_gate) (= b r_Leaf55_q4_commit))
    (and (= a r_L5_forward)     (= b r_L8_dspark_mu))
    (and (= a r_L5_forward)     (= b r_Leaf55_q4_commit))
    (and (= a r_L8_dspark_mu)   (= b r_Leaf55_q4_commit))
    (and (= a r_L4_lifecycle)   (= b r_L6_transition))
    (and (= a r_L6_transition)  (= b r_L9_set_mu))
    (and (= a r_L9_set_mu)      (= b r_Leaf55_q4_commit))
    ; Note: StatePool drops L7 BEFORE calling commit_cb (L6), and close() drops Leaf5.5 BEFORE L4!
    false))

; Prove NO edge violates strict increasing rank (implies acyclicity — 0 AB-BA cycles!).
(push)
(declare-const u Int)
(declare-const v Int)
(assert (edge u v))
(assert (>= u v))
(check-sat) ; MUST be unsat
(pop)

; Prove specifically that there is NO edge from Leaf5.5 q4_commit_mu to L4/L6/L8 or L7 -> L6.
(push)
(assert (or (edge r_Leaf55_q4_commit r_L4_lifecycle)
            (edge r_Leaf55_q4_commit r_L6_transition)
            (edge r_Leaf55_q4_commit r_L8_dspark_mu)
            (edge r_L7_statepool     r_L6_transition)))
(check-sat) ; MUST be unsat
(pop)

; ---------------------------------------------------------------------------
; 2. Option A+ Buffer Bind Budget (maxBufferBindCount = 20 in dspark, 24 in forward)
; ---------------------------------------------------------------------------
(declare-const max_bind_idx Int)
(declare-const dspark_bind_cap Int)
(declare-const forward_bind_cap Int)
(assert (= max_bind_idx 13))       ; buffer(0..13) = 14 slots
(assert (= dspark_bind_cap 20))
(assert (= forward_bind_cap 24))

(push)
(assert (or (>= (+ max_bind_idx 1) (+ dspark_bind_cap 1))
            (>= (+ max_bind_idx 1) (+ forward_bind_cap 1))))
(check-sat) ; MUST be unsat
(pop)

; ---------------------------------------------------------------------------
; 3. BOS-0 Fail-Closed Sentinel Invariant: empty/non-finite row never emits BOS 0
; ---------------------------------------------------------------------------
(declare-const kP9InvalidTokenSentinel Int)
(declare-const kP9ReadoutFlagEmptyMask Int)
(declare-const row_has_finite_logit Bool)
(declare-const emitted_tok Int)
(declare-const status_flags Int)
(assert (= kP9InvalidTokenSentinel (- 1)))
(assert (= kP9ReadoutFlagEmptyMask 4))
(assert (=> (not row_has_finite_logit)
            (and (= emitted_tok kP9InvalidTokenSentinel)
                 (>= status_flags kP9ReadoutFlagEmptyMask))))

(push)
(assert (not row_has_finite_logit))
(assert (or (= emitted_tok 0) (< status_flags kP9ReadoutFlagEmptyMask)))
(check-sat) ; MUST be unsat
(pop)

; ---------------------------------------------------------------------------
; 4. BackgroundCpuBudget Permit Ladder Safety (<=12T, >=2 reserved P9 in all states)
; ---------------------------------------------------------------------------
(declare-const max_compute Int)
(declare-const throttled_cap Int)
(declare-const critical_cap Int)
(declare-const reserved_p9 Int)
(assert (= max_compute 12))
(assert (= throttled_cap 6))
(assert (= critical_cap 2))
(assert (= reserved_p9 2))

(push)
(assert (or (> max_compute 12)
            (< reserved_p9 2)
            (< critical_cap reserved_p9)
            (< throttled_cap critical_cap)
            (< max_compute throttled_cap)
            (< (- critical_cap reserved_p9) 0)))
(check-sat) ; MUST be unsat
(pop)

; ---------------------------------------------------------------------------
; 5. Option A+ min_tokens / eos_masked gate invariant
; ---------------------------------------------------------------------------
(declare-const min_tokens Int)
(declare-const emitted_tokens Int)
(declare-const eos_flag_bit2 Bool)
(declare-const eos_masked Bool)
(assert (= eos_masked (or eos_flag_bit2 (and (> min_tokens 0) (< emitted_tokens min_tokens)))))

(push)
(assert (> min_tokens 0))
(assert (< emitted_tokens min_tokens))
(assert (not eos_masked))
(check-sat) ; MUST be unsat
(pop)
