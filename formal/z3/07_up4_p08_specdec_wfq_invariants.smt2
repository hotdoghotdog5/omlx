; SPDX-License-Identifier: MIT
; UP4-P8 Formal Z3 Verification:
;   1. phys_row_owner[32] injectivity & monotonic-generation zero-ABA safety
;   2. k_steps <= kDraftMaxNeural (5) & in-place descending stride expansion zero-overlap
;   3. SmoothTokenFlow_EMA [0.50, 0.68] hysteresis & unbiased alpha_hat in [0, 1]
;   4. Hierarchical Work-Conserving SFQ/DRR Tier-1 conservation, weight bounds & continuity
;   5. Q_s-bypass + latch-deadlock-free hysteresis (resume_ceil < head_need) + 28x1M capacity
;
; Every theorem is proved by asserting its NEGATION and requiring `unsat`.

(set-logic ALL)

; ============================================================================
; 1. phys_row_owner[32] injectivity & zero-ABA (modeled with uninterpreted map)
; ============================================================================
(declare-const kMaxSlots Int)
(declare-const kNumPhysRows Int)
(declare-const kDraftMaxNeural Int)
(assert (= kMaxSlots 256))
(assert (= kNumPhysRows 32))
(assert (= kDraftMaxNeural 5))

(declare-fun slot_valid (Int) Bool)
(declare-fun slot_row (Int) Int)
(declare-fun slot_gen (Int) Int)
(declare-fun owner_slot (Int) Int)
(declare-fun owner_gen (Int) Int)
(declare-fun free_bit (Int) Bool)

; Table invariants enforced by DsparkPhysRowTable
(assert (forall ((s Int))
  (=> (and (<= 0 s) (< s kMaxSlots) (slot_valid s))
      (and (<= 0 (slot_row s)) (< (slot_row s) kNumPhysRows)
           (not (free_bit (slot_row s)))
           (= (owner_slot (slot_row s)) s)
           (= (owner_gen (slot_row s)) (slot_gen s))))))

; Theorem 1a: Injectivity — two distinct valid slots NEVER share a physical row
(push)
(declare-const s1 Int)
(declare-const s2 Int)
(assert (<= 0 s1)) (assert (< s1 kMaxSlots))
(assert (<= 0 s2)) (assert (< s2 kMaxSlots))
(assert (not (= s1 s2)))
(assert (slot_valid s1))
(assert (slot_valid s2))
(assert (= (slot_row s1) (slot_row s2)))
(check-sat) ; expect unsat
(pop)

; Theorem 1b: Zero-ABA — if generation bumps on reuse (gen_new > gen_old), old token never matches
(push)
(declare-const s Int)
(declare-const gen_old Int)
(declare-const gen_new Int)
(assert (<= 0 s)) (assert (< s kMaxSlots))
(assert (> gen_new gen_old))
(assert (= (slot_gen s) gen_new))
(assert (= (owner_gen (slot_row s)) (slot_gen s)))
(assert (slot_valid s))
; Attempt to match stale gen_old against live owner_gen
(assert (= (owner_gen (slot_row s)) gen_old))
(check-sat) ; expect unsat
(pop)

; ============================================================================
; 2. k_steps <= 5 & in-place descending expansion zero-overlap proof
; ============================================================================
; Theorem 2a: dest(r, s) = r*5 + s >= r*k + s = src(r, s) and < 160 for all valid r, s, k
(push)
(declare-const r Int)
(declare-const s Int)
(declare-const k Int)
(assert (<= 0 r)) (assert (< r kNumPhysRows))
(assert (<= 1 k)) (assert (<= k kDraftMaxNeural))
(assert (<= 0 s)) (assert (< s k))
(assert (or (< (+ (* r kDraftMaxNeural) s) (+ (* r k) s))
            (>= (+ (* r kDraftMaxNeural) s) (* kNumPhysRows kDraftMaxNeural))))
(check-sat) ; expect unsat
(pop)

; Theorem 2b: Writing dest(r1, s1) never clobbers still-unmoved src(r2, s2) for any r2 < r1
(push)
(declare-const r1 Int)
(declare-const r2 Int)
(declare-const s1 Int)
(declare-const s2 Int)
(declare-const k Int)
(assert (<= 1 k)) (assert (<= k kDraftMaxNeural))
(assert (<= 0 r2)) (assert (< r2 r1)) (assert (< r1 kNumPhysRows))
(assert (<= 0 s1)) (assert (< s1 k))
(assert (<= 0 s2)) (assert (< s2 k))
(assert (<= (+ (* r1 kDraftMaxNeural) s1) (+ (* r2 k) s2)))
(check-sat) ; expect unsat
(pop)

; Theorem 2c: Relocation window feasibility — if |paused| <= 32 - B, enough free rows exist in [B, 32)
(push)
(declare-const B Int)
(declare-const paused_total Int)
(declare-const paused_in_low Int)
(assert (<= 1 B)) (assert (<= B 32))
(assert (<= 0 paused_in_low)) (assert (<= paused_in_low paused_total))
(assert (<= paused_in_low B))
(assert (<= paused_total (- 32 B)))
; free_in_high = (32 - B) - (paused_total - paused_in_low)
(assert (< (- (- 32 B) (- paused_total paused_in_low)) paused_in_low))
(check-sat) ; expect unsat
(pop)

; ============================================================================
; 3. SmoothTokenFlow_EMA bounds & [0.50, 0.68] hysteresis non-overlap
; ============================================================================
(push)
(declare-const step Real)
(declare-const s_prev Real)
(declare-const n_prev Real)
(declare-const hits Real)
(declare-const trials Real)
(declare-const s_next Real)
(declare-const n_next Real)
(assert (= step 0.05))
(assert (<= 0.0 s_prev)) (assert (<= s_prev n_prev)) (assert (> n_prev 0.0))
(assert (<= 0.0 hits)) (assert (<= hits trials)) (assert (>= trials 1.0))
(assert (= s_next (+ (* (- 1.0 step) s_prev) (* step hits))))
(assert (= n_next (+ (* (- 1.0 step) n_prev) (* step trials))))
; Verify unbiased ratio stays strictly inside [0, 1] and n_next > 0
(assert (or (<= n_next 0.0)
            (< (/ s_next n_next) 0.0)
            (> (/ s_next n_next) 1.0)))
(check-sat) ; expect unsat
(pop)

; Hysteresis separation: no alpha can simultaneously trigger enter-drip (>= 0.68) and exit-drip (< 0.50)
(push)
(declare-const alpha Real)
(declare-const hyst_lo Real)
(declare-const hyst_hi Real)
(assert (= hyst_lo 0.50))
(assert (= hyst_hi 0.68))
(assert (and (>= alpha hyst_hi) (< alpha hyst_lo)))
(check-sat) ; expect unsat
(pop)

; ============================================================================
; 4. Hier-SFQ-DRR Tier-1 work-conservation & continuous weight bounds
; ============================================================================
; Theorem 4a: Non-empty Tier-1 shares always sum to exactly 1.0
(push)
(declare-const n_qs Int)
(declare-const n_qml Int)
(declare-const s_qs Real)
(declare-const s_qml Real)
(assert (or (> n_qs 0) (> n_qml 0)))
(assert (>= n_qs 0)) (assert (>= n_qml 0))
(assert (= s_qs (ite (= n_qml 0) 1.0
                  (ite (= n_qs 0) 0.0
                    (ite (= n_qml 1) 0.75 0.50)))))
(assert (= s_qml (ite (= n_qml 0) 0.0
                   (ite (= n_qs 0) 1.0
                     (ite (= n_qml 1) 0.25 0.50)))))
(assert (not (= (+ s_qs s_qml) 1.0)))
(check-sat) ; expect unsat
(pop)

; Theorem 4b: Continuous monotone weight function over (rem, wait_ms) linked to w1/w2
; Matches HierarchicalSFQDRRScheduler.continuous_weight:
;   rem_ratio(rem) = max(1.0, rem / 8192.0)
;   age_term(wait_ms) = min(4.0, max(0.0, wait_ms) / 30000.0)
;   w_raw(rem, wait_ms) = rem_ratio(rem)^(-0.85) * exp(age_term(wait_ms))
;   w(rem, wait_ms) = clamp(w_raw(rem, wait_ms), 0.5, 2.0)
; Because 0.85 = 17/20 in (0, 1), for any wait >= 0 and 1 <= r1 <= r2:
;   (raw_rem(r1) / raw_rem(r2))^20 = (r2 / r1)^17 <= (r2 / r1)^20
;   => 1 <= raw_rem(r1) / raw_rem(r2) <= r2 / r1 (1-Lipschitz in log space, zero cliffs!).
(push)
(declare-const kQsLimit Real)
(assert (= kQsLimit 8192.0))

(define-fun rem_ratio ((rem Int)) Real
  (ite (> (to_real rem) kQsLimit) (/ (to_real rem) kQsLimit) 1.0))

(define-fun clamp_w ((raw Real)) Real
  (ite (< raw 0.5) 0.5 (ite (> raw 2.0) 2.0 raw)))

(declare-fun raw_rem_w (Real) Real)
(declare-fun age_factor (Real) Real)

; Axioms exact to r^(-17/20) for r >= 1 and exp(min(4, max(0, wait)/30000))
(assert (= (raw_rem_w 1.0) 1.0))
(assert (forall ((r Real))
  (=> (>= r 1.0)
      (and (> (raw_rem_w r) 0.0)
           (<= (raw_rem_w r) 1.0)
           (= (* (^ (raw_rem_w r) 20) (^ r 17)) 1.0)))))
(assert (forall ((r1 Real) (r2 Real))
  (=> (and (<= 1.0 r1) (<= r1 r2))
      (and (>= (raw_rem_w r1) (raw_rem_w r2))
           (<= (/ (raw_rem_w r1) (raw_rem_w r2)) (/ r2 r1))))))
(assert (forall ((wt Real))
  (and (>= (age_factor wt) 1.0)
       (<= (age_factor wt) 55.0)))) ; exp(4) < 54.60 < 55.0

(define-fun cont_weight ((rem Int) (wait_ms Real)) Real
  (clamp_w (* (raw_rem_w (rem_ratio rem)) (age_factor wait_ms))))

; 4b-i: Arbitrary rem1, rem2 >= 0 & wait1, wait2 >= 0 => clamped share ratio in [0.25, 4.0]
(push)
(declare-const rem1 Int)
(declare-const rem2 Int)
(declare-const wait1 Real)
(declare-const wait2 Real)
(declare-const w1 Real)
(declare-const w2 Real)
(assert (>= rem1 0)) (assert (>= rem2 0))
(assert (>= wait1 0.0)) (assert (>= wait2 0.0))
(assert (= w1 (cont_weight rem1 wait1)))
(assert (= w2 (cont_weight rem2 wait2)))
(assert (or (> (/ w1 w2) 4.0) (< (/ w1 w2) 0.25)))
(check-sat) ; expect unsat
(pop)

; 4b-ii: Monotonicity in rem — larger uncached_rem never gets a higher weight at equal wait_ms
(push)
(declare-const rem1 Int)
(declare-const rem2 Int)
(declare-const wait_ms Real)
(declare-const w1 Real)
(declare-const w2 Real)
(assert (<= 0 rem1)) (assert (<= rem1 rem2))
(assert (>= wait_ms 0.0))
(assert (= w1 (cont_weight rem1 wait_ms)))
(assert (= w2 (cont_weight rem2 wait_ms)))
(assert (< w1 w2))
(check-sat) ; expect unsat
(pop)

; 4b-iii: Exact boundary-ratio continuity at 8192 -> 8193 (<= 1.28x, strictly no 126.8x cliff!)
(push)
(declare-const w_8192 Real)
(declare-const w_8193 Real)
(assert (= w_8192 (cont_weight 8192 0.0)))
(assert (= w_8193 (cont_weight 8193 0.0)))
(assert (or (< (/ w_8192 w_8193) 1.0)
            (> (/ w_8192 w_8193) 1.28)))
(check-sat) ; expect unsat
(pop)

; 4b-iv: Exact boundary-ratio continuity at 65536 -> 65537 (<= 1.36x, strictly no 5.60x cliff!)
(push)
(declare-const w_65536 Real)
(declare-const w_65537 Real)
(assert (= w_65536 (cont_weight 65536 0.0)))
(assert (= w_65537 (cont_weight 65537 0.0)))
(assert (or (< (/ w_65536 w_65537) 1.0)
            (> (/ w_65536 w_65537) 1.36)))
(check-sat) ; expect unsat
(pop)
(pop)

; ============================================================================
; 5. Q_s-bypass + latch-deadlock-free hysteresis + 28x1M capacity preservation
; ============================================================================
; Theorem 5a: For 655,360 pages and 1M head_need=20,640, resume_ceil < head_need strictly!
(push)
(declare-const cap Int)
(declare-const head_need Int)
(declare-const pause_floor Int)
(declare-const raw_resume Int)
(declare-const resume_ceil Int)
(assert (= cap 655360))
(assert (= head_need 20640)) ; 20,480 prompt + 40 lease (plus margin)
(assert (= pause_floor (div (* cap 2) 100)))
(assert (= raw_resume (ite (< (div (* cap 15) 100) (+ (div (* cap 4) 100) (* 2 head_need)))
                           (div (* cap 15) 100)
                           (+ (div (* cap 4) 100) (* 2 head_need)))))
(assert (= resume_ceil (ite (> head_need (+ pause_floor 1))
                            (ite (< raw_resume (- head_need 1)) raw_resume (- head_need 1))
                            (ite (> pause_floor raw_resume) pause_floor raw_resume))))
(assert (or (>= resume_ceil head_need) (< resume_ceil pause_floor)))
(check-sat) ; expect unsat
(pop)

; Theorem 5b: 28 x 1M (20,480 prompt pages each) fits strictly inside 90% watermark (589,824)
;             WITH room left over for the 2,400-page non-borrowable Q_s reserve!
(push)
(declare-const cap Int)
(declare-const wm Int)
(declare-const qs_res Int)
(declare-const used_28x1m Int)
(assert (= cap 655360))
(assert (= wm (div (* cap 90) 100)))
(assert (= qs_res 2400))
(assert (= used_28x1m (* 28 20480)))
(assert (> (+ used_28x1m qs_res) wm))
(check-sat) ; expect unsat
(pop)
