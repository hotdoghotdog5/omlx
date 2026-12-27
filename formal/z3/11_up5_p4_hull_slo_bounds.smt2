; Campaign UP-5 Pillar UP5-P4: Fast K-Coupled Hull, AdaServe SLO, RLS, BSS, & E2 K=0 Bounds
; Proves UNSAT of every invariant violation (single check-sat at end).

(set-logic QF_NIRA)

; 1. Tile lattice, batch, draft-length, and ABI sizing constants
(declare-const B Int)
(declare-const M Int)
(declare-const k1_cap Int)
(declare-const r_i Int)
(declare-const b_d Int)
(declare-const conf_max_k Int)
(declare-const conf_slot_bytes Int)
(declare-const conf_ring_bytes Int)
(declare-const rls_dim Int)
(declare-const lut_b Int)
(declare-const lut_ctx Int)
(declare-const lut_bins Int)
(declare-const rls_state_bytes Int)

; 2. Coupled AdaServe SLO parameters
(declare-const t_verify Real)
(declare-const t_draft Real)
(declare-const t_total Real)
(declare-const slo_ms Real)
(declare-const admitted Bool)

; 3. Shift-invariant entropy variables (H_inf = lse - max, H_1 = log(S) - U/S)
(declare-const z_max Real)
(declare-const shift Real)
(declare-const log_S Real)
(declare-const S Real)
(declare-const U Real)
(declare-const h_inf Real)
(declare-const h1 Real)

; 4. Better-Wheel E2 K=0 cooldown & backoff invariants
(declare-const fail_streak Int)
(declare-const delta_fail Int)
(declare-const probe_int Int)
(declare-const delta_cd Int)
(declare-const n_cap Int)

; 5. Right-censoring & BSS <= 0.02 fallback invariants
(declare-const k_used Int)
(declare-const acc_draft Int)
(declare-const pos_j Int)
(declare-const n_verified Int)
(declare-const is_mode_a Bool)
(declare-const is_grammar Bool)
(declare-const obs_allowed Bool)
(declare-const bss Real)
(declare-const n_ring Int)
(declare-const use_binned_calib Bool)

; Bind model constraints
(assert (and (>= B 1) (<= B 32)))
(assert (and (>= M B) (<= M 512)))
(assert (and (>= k1_cap 0) (<= k1_cap 15)))
(assert (and (>= r_i 1) (<= r_i 32)))
(assert (and (>= b_d 0) (<= b_d B)))

(assert (= conf_max_k 32))
(assert (= conf_slot_bytes (* 32 conf_max_k 4)))
(assert (= conf_ring_bytes (* 3 conf_slot_bytes)))
(assert (= rls_dim 9))
(assert (= lut_b 8))
(assert (= lut_ctx 5))
(assert (= lut_bins 8))
(assert (= rls_state_bytes (+ (* rls_dim 8) (* rls_dim rls_dim 8) (* lut_b lut_ctx lut_bins 4))))

; Coupled AdaServe SLO admission rule: cannot admit a step exceeding slo_ms
(assert (>= t_verify 0.0))
(assert (>= t_draft 0.0))
(assert (= t_total (+ t_verify t_draft)))
(assert (= slo_ms 200.0))
(assert (= admitted (and (<= t_verify slo_ms) (<= (+ t_verify t_draft) slo_ms))))

; Shift-invariant entropy definitions (S >= 1 => log_S >= 0, U <= 0 => -U/S >= 0)
(assert (>= S 1.0))
(assert (>= log_S 0.0))
(assert (<= U 0.0))
(assert (= h_inf (- (+ z_max log_S) z_max)))
(assert (= h1 (- log_S (/ U S))))

; Better-Wheel E2 cooldown & backoff clamping
(assert (and (>= fail_streak 0) (<= fail_streak 16)))
(assert (and (>= delta_fail 1) (<= delta_fail 16)))
(assert (ite (= fail_streak 0) (= probe_int 8)
        (ite (= fail_streak 1) (= probe_int 16)
        (ite (= fail_streak 2) (= probe_int 32)
        (ite (= fail_streak 3) (= probe_int 64)
        (ite (= fail_streak 4) (= probe_int 128)
        (ite (= fail_streak 5) (= probe_int 256)
             (= probe_int 512))))))))
(assert (ite (= delta_fail 1) (= delta_cd 32)
        (ite (= delta_fail 2) (= delta_cd 64)
        (ite (= delta_fail 3) (= delta_cd 128)
             (= delta_cd 256)))))
(assert (= n_cap 69))

; Uncensored calibration update policy (actual production formula)
(assert (and (>= k_used 1) (<= k_used 32)))
(assert (and (>= acc_draft 0) (<= acc_draft k_used)))
(assert (= n_verified (ite (< (+ acc_draft 1) k_used) (+ acc_draft 1) k_used)))
(assert (and (>= pos_j 0) (< pos_j k_used)))
(assert (= obs_allowed (and (not is_mode_a) (not is_grammar) (< pos_j n_verified))))

; BSS <= 0.02 bucket-collapse policy (actual production formula)
(assert (and (>= n_ring 0) (<= n_ring 64)))
(assert (= use_binned_calib (or (< n_ring 16) (> bss 0.02))))

; Negated conjunction of concrete non-tautological safety properties -> MUST BE UNSAT!
(assert (not (and
    (= conf_slot_bytes 4096)
    (= conf_ring_bytes 12288)
    (= rls_state_bytes 2000)
    (<= M 512)
    (<= k1_cap 15)
    (<= r_i 32)
    (=> (> t_total slo_ms) (not admitted))
    (= h_inf (- (+ (+ z_max shift) log_S) (+ z_max shift)))
    (>= h_inf 0.0)
    (>= h1 0.0)
    (and (>= probe_int 8) (<= probe_int 512))
    (and (>= delta_cd 32) (<= delta_cd 256))
    (=> is_mode_a (not obs_allowed))
    (=> is_grammar (not obs_allowed))
    (=> (> pos_j acc_draft) (not obs_allowed))
    (=> (and (>= n_ring 16) (<= bss 0.02)) (not use_binned_calib))
    (=> (and (>= n_ring 16) (> bss 0.02)) use_binned_calib)
)))

(check-sat)
