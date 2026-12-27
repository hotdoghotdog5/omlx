; Formal Z3 QF_BV Verification for Campaign UP-4 Pillar UP4-P2:
;   1. FeedbackRing<1024> index masking bounds (seq & 1023 < 1024)
;   2. FeedbackRing<1024> seqlock odd/even parity & torn-read rejection
;   3. FeedbackRing<1024> stale out-of-order overwrite guard
;   4. Q4FaultState monotonic sticky quarantine lattice (0 -> 1 -> 2)
;   5. SymmetricSignedDRR [-Q_b, +Q_b] anti-windup clamp & uncontended freeze
;   6. SymmetricSignedDRR hybrid credit split conservation (d_eff + p_eff == t_gpu)
;   7. queue_excess_wait non-negativity & upper bound
;   8. wave_sla_cap_ms <= 2000 ms bound under contended decode
;
; ALL (check-sat) queries verify negation of the safety invariant -> MUST return unsat.

(set-logic QF_BV)

; ---------------------------------------------------------------------------
; Check 1: FeedbackRing<1024> index mask strictly in [0, 1023]
; ---------------------------------------------------------------------------
(push)
(declare-const seq (_ BitVec 64))
(define-fun idx () (_ BitVec 64) (bvand seq (_ bv1023 64)))
(assert (bvuge idx (_ bv1024 64)))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; Check 2: FeedbackRing<1024> seqlock parity (odd=writing, even=published,
;          reader never accepts odd version or mismatched v1 != v2)
; ---------------------------------------------------------------------------
(push)
(declare-const seq (_ BitVec 64))
(declare-const v1 (_ BitVec 64))
(declare-const v2 (_ BitVec 64))
(assert (bvugt seq (_ bv0 64)))
(assert (bvult seq #x8000000000000000))
(define-fun ver_writing () (_ BitVec 64) (bvor (bvshl seq (_ bv1 64)) (_ bv1 64)))
(define-fun ver_done () (_ BitVec 64) (bvshl seq (_ bv1 64)))
(define-fun reader_accepts ((a (_ BitVec 64)) (b (_ BitVec 64))) Bool
  (and (not (= a (_ bv0 64)))
       (= (bvand a (_ bv1 64)) (_ bv0 64))
       (= a b)))
(assert
  (or
    (= (bvand ver_writing (_ bv1 64)) (_ bv0 64))
    (not (= (bvand ver_done (_ bv1 64)) (_ bv0 64)))
    (not (= (bvlshr ver_done (_ bv1 64)) seq))
    (reader_accepts ver_writing ver_writing)
    (reader_accepts ver_writing ver_done)
    (reader_accepts ver_done ver_writing)))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; Check 3: FeedbackRing<1024> stale out-of-order atomic guard + write
;          (models actual guarded write transition on (seq_ver, payload))
; ---------------------------------------------------------------------------
(push)
(declare-const cur_ver (_ BitVec 64))
(declare-const cur_payload (_ BitVec 64))
(declare-const incoming_seq (_ BitVec 64))
(declare-const incoming_payload (_ BitVec 64))
(assert (bvult incoming_seq #x8000000000000000))
(define-fun cur_seq () (_ BitVec 64) (bvlshr cur_ver (_ bv1 64)))
; Matches metal41_runtime.h: if ((sl.seq_ver >> 1) >= seq) return;
(define-fun stale_reject () Bool (bvuge cur_seq incoming_seq))
(define-fun next_ver () (_ BitVec 64)
  (ite stale_reject cur_ver (bvshl incoming_seq (_ bv1 64))))
(define-fun next_payload () (_ BitVec 64)
  (ite stale_reject cur_payload incoming_payload))
(define-fun next_seq () (_ BitVec 64) (bvlshr next_ver (_ bv1 64)))
(assert
  (or
    ; Stale or duplicate sequence must NEVER mutate version or payload
    (and stale_reject (or (not (= next_ver cur_ver)) (not (= next_payload cur_payload))))
    ; Accepted write must strictly advance sequence and store incoming payload
    (and (not stale_reject) (or (bvule next_seq cur_seq) (not (= next_payload incoming_payload))))
    ; Sequence monotonicity invariant
    (bvult next_seq cur_seq)))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; Check 4: Q4FaultState monotonic sticky quarantine lattice (0 -> 1 -> 2)
; ---------------------------------------------------------------------------
(push)
(declare-const st (_ BitVec 8))
(declare-const event_kind (_ BitVec 8)) ; 0=none, 1=timeout_pending, 2=timeout_fatal
(assert (bvule st (_ bv2 8)))
(assert (bvule event_kind (_ bv2 8)))
(define-fun next_st () (_ BitVec 8)
  (ite (= event_kind (_ bv2 8))
       (_ bv2 8)
       (ite (and (= event_kind (_ bv1 8)) (bvult st (_ bv1 8)))
            (_ bv1 8)
            st)))
(assert (bvult next_st st))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; Check 5: SymmetricSignedDRR [-Q_b, +Q_b] anti-windup clamp, uncontended freeze,
;          AND on_hybrid_step() single-clamp net delta conservation
;          (fixed-point microseconds: Q_b = 220000 us = 220.0 ms)
; ---------------------------------------------------------------------------
(push)
(declare-const credit_in (_ BitVec 64))
(declare-const delta_dec (_ BitVec 64))
(declare-const delta_pf (_ BitVec 64))
(declare-const bound (_ BitVec 64))
(declare-const contended Bool)
(declare-const vetoed Bool)
(define-fun qb () (_ BitVec 64) (_ bv220000 64))
(define-fun neg_qb () (_ BitVec 64) (bvneg qb))
(define-fun neg_bound () (_ BitVec 64) (bvneg bound))
(assert (bvsge bound (_ bv0 64)))
(assert (bvsle bound qb))
(assert (bvsge credit_in neg_bound))
(assert (bvsle credit_in bound))
(assert (bvsge delta_dec (_ bv0 64)))
(assert (bvsle delta_dec (_ bv100000000 64)))
(assert (bvsge delta_pf (_ bv0 64)))
(assert (bvsle delta_pf (_ bv100000000 64)))
; Single-clamp net hybrid step: credit_raw = credit_in + (delta_dec - delta_pf)
(define-fun net_delta () (_ BitVec 64) (bvsub delta_dec delta_pf))
(define-fun credit_raw () (_ BitVec 64)
  (ite vetoed credit_in (bvadd credit_in net_delta)))
(define-fun single_clamped () (_ BitVec 64)
  (ite (not contended)
       (_ bv0 64)
       (ite (bvsgt credit_raw bound)
            bound
            (ite (bvslt credit_raw neg_bound)
                 neg_bound
                 credit_raw))))
(define-fun in_bounds () Bool
  (and (bvsge credit_raw neg_bound) (bvsle credit_raw bound)))
(assert
  (or
    (bvsgt single_clamped qb)
    (bvslt single_clamped neg_qb)
    (bvsgt single_clamped bound)
    (bvslt single_clamped neg_bound)
    (and (not contended) (not (= single_clamped (_ bv0 64))))
    ; Conservation: whenever net post-step credit fits in [-bound, +bound],
    ; single-clamp preserves exact credit_in + delta_dec - delta_pf with ZERO loss!
    (and contended in_bounds (not (= single_clamped credit_raw)))
    ; Veto leaves credit unchanged (unless uncontended freeze resets to 0)
    (and contended vetoed (not (= single_clamped credit_in)))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; Check 6: SymmetricSignedDRR hybrid credit split conservation
;          d_eff = min(t_gpu, t_dec_hat), p_eff = t_gpu - d_eff
; ---------------------------------------------------------------------------
(push)
(declare-const t_gpu (_ BitVec 64))
(declare-const t_dec_hat (_ BitVec 64))
(assert (bvsge t_gpu (_ bv0 64)))
(assert (bvsle t_gpu (_ bv100000000 64)))
(assert (bvsge t_dec_hat (_ bv0 64)))
(assert (bvsle t_dec_hat (_ bv100000000 64)))
(define-fun d_eff () (_ BitVec 64)
  (ite (bvslt t_gpu t_dec_hat) t_gpu t_dec_hat))
(define-fun p_eff () (_ BitVec 64)
  (bvsub t_gpu d_eff))
(assert
  (or
    (bvslt d_eff (_ bv0 64))
    (bvslt p_eff (_ bv0 64))
    (bvsgt d_eff t_gpu)
    (bvsgt d_eff t_dec_hat)
    (not (= (bvadd d_eff p_eff) t_gpu))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; Check 7: queue_excess_wait = max(0, t_q_wait - t_hat_ahead) bounds
; ---------------------------------------------------------------------------
(push)
(declare-const t_q_wait (_ BitVec 64))
(declare-const t_hat_ahead (_ BitVec 64))
(assert (bvsge t_q_wait (_ bv0 64)))
(assert (bvsle t_q_wait (_ bv100000000 64)))
(assert (bvsge t_hat_ahead (_ bv0 64)))
(assert (bvsle t_hat_ahead (_ bv100000000 64)))
(define-fun q_exc () (_ BitVec 64)
  (ite (bvsgt t_q_wait t_hat_ahead) (bvsub t_q_wait t_hat_ahead) (_ bv0 64)))
(assert (or (bvslt q_exc (_ bv0 64)) (bvsgt q_exc t_q_wait)))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; Check 8: wave_sla_cap_ms hard upper bound <= 2000 ms under contention
; ---------------------------------------------------------------------------
(push)
(declare-const raw_cap_ms (_ BitVec 64))
(define-fun eff_cap_ms () (_ BitVec 64)
  (ite (bvugt raw_cap_ms (_ bv2000 64))
       (_ bv2000 64)
       (ite (bvult raw_cap_ms (_ bv50 64))
            (_ bv50 64)
            raw_cap_ms)))
(assert (or (bvugt eff_cap_ms (_ bv2000 64)) (bvult eff_cap_ms (_ bv50 64))))
(check-sat)
(pop)
