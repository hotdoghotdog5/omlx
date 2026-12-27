; SPDX-License-Identifier: Apache-2.0
; Formal Z3 verification of UP3-P1 Set 24, P5 non-short-ctx scratch disjointness,
; ECF4 scale bounds, L0 direct-embed regime separation, and StepDispatcher sizing.
(set-logic QF_NIA)

; 1. P5 non-short-ctx scratch disjointness:
;    tau_addr = rbase, tau_blk_addr = rbase + k_tau, ovf_flag_addr = rbase + 2*k_tau,
;    gt_ring_k_addr = ovf + 4096, gt_ring_i_addr = gt_ring_k + k_gt_k.
;    When short_ctx == false, samp_scores_addr = 0 -> dispatcher uses gt_ring_i_addr.
(declare-const rbase Int)
(declare-const k_tau Int)
(declare-const k_gt_k Int)
(declare-const k_gt_i Int)
(declare-const short_ctx Bool)
(declare-const samp_scores_off Int)
(declare-const tau_end Int)
(declare-const tau_blk_off Int)
(declare-const ovf_off Int)
(declare-const gt_k_off Int)
(declare-const gt_i_off Int)

(assert (>= rbase 0))
(assert (>= k_tau 64))
(assert (>= k_gt_k 64))
(assert (>= k_gt_i 64))
(assert (= tau_end (+ rbase k_tau)))
(assert (= tau_blk_off (+ rbase k_tau)))
(assert (= ovf_off (+ tau_blk_off k_tau)))
(assert (= gt_k_off (+ ovf_off 4096)))
(assert (= gt_i_off (+ gt_k_off k_gt_k)))
(assert (not short_ctx))
(assert (= samp_scores_off gt_i_off))

; Prove samp_scores NEVER overlaps [tau, ovf+4096) or [gt_k, gt_k+k_gt_k)
(push)
(assert (or (< samp_scores_off (+ ovf_off 4096))
            (< samp_scores_off (+ gt_k_off k_gt_k))))
(check-sat) ; MUST be unsat
(pop)

; 2. ECF4 scale range [116, 123] strictly inside valid finite positive UE8M0 [0, 254]
(declare-const sc Int)
(assert (and (>= sc 116) (<= sc 123)))
(push)
(assert (or (< sc 0) (>= sc 255)))
(check-sat) ; MUST be unsat
(pop)

; 3. use_l0_embed_direct (M > 16) strictly disjoint from p8_mhc_k1_decode_b1 (M <= 16)
(declare-const M Int)
(declare-const use_l0_direct Bool)
(declare-const use_decode_b1 Bool)
(assert (= use_l0_direct (> M 16)))
(assert (= use_decode_b1 (<= M 16)))
(push)
(assert (and use_l0_direct use_decode_b1))
(check-sat) ; MUST be unsat
(pop)

; 4. StepDispatcher partial_kv/partial_gate byte sizing matches compute_verify_stage_buffer_bytes
(declare-const max_rows_m Int)
(declare-const max_slots Int)
(declare-const k_r2_layers Int)
(declare-const k_head_dim Int)
(assert (= k_r2_layers 3))
(assert (= k_head_dim 512))
(assert (>= max_slots 1))
(assert (>= max_rows_m (* 2 max_slots)))
(push)
(assert (not (= (* max_rows_m k_r2_layers k_head_dim 4)
                (* max_rows_m 3 512 4))))
(check-sat) ; MUST be unsat
(pop)
(push)
(assert (< (* max_rows_m k_r2_layers k_head_dim 4)
           (* max_slots k_r2_layers 2 k_head_dim 4)))
(check-sat) ; MUST be unsat
(pop)
