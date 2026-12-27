; SPDX-License-Identifier: MIT
; UP4-P3 (RT2-D2) Formal Z3 QF_BV Verification Proof
; Verifies:
;   1. Canonical [M_dec | M_pf] row disjointness & zero-copy row_off == 0 on a_20 == 0 shrink.
;   2. 2-Wave Fused-Head exact row partitioning for M_out in [257, 512] (0 overlap, full coverage).
;   3. Zero-TGMem Two-Class Mode A bit-packing round-trip & partition completeness (c_tot <= 49,152 < 2^16).
;   4. 12T SME2p1 split-E gate strictly confined to M_tot in [1728, 2240] (NEVER <= 1216).
;   5. Conservation-safe DRR credit split: d_eff + p_eff == T_gpu, d_eff <= T_dec_hat, no phantom credit.

(set-logic QF_BV)

; ----------------------------------------------------------------------------
; 1. Canonical [M_dec | M_pf] Disjointness & a_20 == 0 Shrink Safety
; ----------------------------------------------------------------------------
(declare-const m_dec (_ BitVec 32))
(declare-const m_pf (_ BitVec 32))
(declare-const m_tot (_ BitVec 32))
(declare-const r_dec (_ BitVec 32))
(declare-const r_pf (_ BitVec 32))
(declare-const dec_row_off (_ BitVec 32))
(declare-const pf_row_off (_ BitVec 32))
(declare-const a_20 (_ BitVec 32))

(push)
(assert (bvugt m_dec (_ bv0 32)))
(assert (bvugt m_pf (_ bv0 32)))
(assert (bvule m_dec (_ bv512 32)))
(assert (bvule m_pf (_ bv2048 32)))
(assert (= m_tot (bvadd m_dec m_pf)))
(assert (= dec_row_off (_ bv0 32)))
(assert (= pf_row_off m_dec))
(assert (bvult r_dec m_dec))
(assert (bvult r_pf m_pf))
; Negation of safety: either rows collide OR a_20 == 0 fails to keep decode rows inside [0, m_dec)
(assert (or
    (= (bvadd dec_row_off r_dec) (bvadd pf_row_off r_pf))
    (and (= a_20 (_ bv0 32)) (bvuge (bvadd dec_row_off r_dec) m_dec))
))
(check-sat) ; must be unsat
(pop)

; ----------------------------------------------------------------------------
; 2. BW-1 2-Wave Fused-Head Partitioning (M_out in [257, 512])
; ----------------------------------------------------------------------------
(declare-const m_out (_ BitVec 32))
(declare-const w0_start (_ BitVec 32))
(declare-const w0_len (_ BitVec 32))
(declare-const w1_start (_ BitVec 32))
(declare-const w1_len (_ BitVec 32))

(push)
(assert (bvuge m_out (_ bv257 32)))
(assert (bvule m_out (_ bv512 32)))
(assert (= w0_start (_ bv0 32)))
(assert (= w0_len (_ bv256 32)))
(assert (= w1_start (_ bv256 32)))
(assert (= w1_len (bvsub m_out (_ bv256 32))))
; Negation: wave bounds exceed 256 per wave, exceed 512 total, overlap, or fail to sum to m_out
(assert (or
    (bvugt w0_len (_ bv256 32))
    (bvugt w1_len (_ bv256 32))
    (= w1_len (_ bv0 32))
    (not (= w1_start (bvadd w0_start w0_len)))
    (not (= (bvadd w0_len w1_len) m_out))
    (bvugt (bvadd w1_start w1_len) (_ bv512 32))
))
(check-sat) ; must be unsat
(pop)

; ----------------------------------------------------------------------------
; 3. Zero-TGMem Two-Class Mode A Packing Round-Trip & Partition Completeness
; ----------------------------------------------------------------------------
(declare-const m_dec_split (_ BitVec 32))
(declare-const flags (_ BitVec 32))
(declare-const c_tot (_ BitVec 32))
(declare-const c_pf (_ BitVec 32))
(declare-const packed_cnt (_ BitVec 32))
(declare-const force_nax_no_mr4 Bool)
(declare-const route_mr4 Bool)
(declare-const route_nax Bool)

; 3a. flags[4..16] round-trip & zero overlap with bit3 (ForceNax) or bit17 (TwoClass)
(push)
(assert (bvule m_dec_split (_ bv8191 32)))
(assert (= flags (bvor (_ bv131072 32) (bvshl (bvand m_dec_split (_ bv8191 32)) (_ bv4 32)))))
(assert (or
    (not (= (bvand (bvlshr flags (_ bv4 32)) (_ bv8191 32)) m_dec_split))
    (= (bvand flags (_ bv131072 32)) (_ bv0 32))
    (not (= (bvand flags (_ bv8 32)) (_ bv0 32)))
))
(check-sat) ; must be unsat
(pop)

; 3b. Hi-16 / Lo-16 expert count packing never overflows up to max M_slots = 49,152
(push)
(assert (bvule c_tot (_ bv49152 32)))
(assert (bvule c_pf c_tot))
(assert (= packed_cnt (bvor (bvshl c_pf (_ bv16 32)) c_tot)))
(assert (or
    (not (= (bvand packed_cnt (_ bv65535 32)) c_tot))
    (not (= (bvlshr packed_cnt (_ bv16 32)) c_pf))
))
(check-sat) ; must be unsat
(pop)

; 3c. Every expert is partitioned into EXACTLY ONE of {MR4, NAX} and pf-touched never hits MR4
(push)
(assert (bvule c_tot (_ bv49152 32)))
(assert (bvule c_pf c_tot))
(assert (= route_mr4 (and (bvule c_tot (_ bv4 32)) (not force_nax_no_mr4) (= c_pf (_ bv0 32)))))
(assert (= route_nax (not route_mr4)))
(assert (or
    (and route_mr4 route_nax)
    (and (not route_mr4) (not route_nax))
    (and (bvugt c_pf (_ bv0 32)) route_mr4)
    (and force_nax_no_mr4 route_mr4)
))
(check-sat) ; must be unsat
(pop)

; ----------------------------------------------------------------------------
; 4. 12T SME2p1 split-E Gate (ONLY M_tot in [1728, 2240], NEVER <= 1216)
; ----------------------------------------------------------------------------
(declare-const m_tot_se (_ BitVec 32))
(declare-const allow_split_e Bool)

(push)
(assert (= allow_split_e (and (bvuge m_tot_se (_ bv1728 32)) (bvule m_tot_se (_ bv2240 32)))))
(assert (or
    (and (bvule m_tot_se (_ bv1216 32)) allow_split_e)
    (and (bvugt m_tot_se (_ bv2240 32)) allow_split_e)
    (and (bvuge m_tot_se (_ bv1728 32)) (bvule m_tot_se (_ bv2240 32)) (not allow_split_e))
))
(check-sat) ; must be unsat
(pop)

; ----------------------------------------------------------------------------
; 5. DRR Credit Conservation: d_eff = min(T_gpu, T_dec_hat), p_eff = T_gpu - d_eff
; ----------------------------------------------------------------------------
(declare-const t_gpu (_ BitVec 64))
(declare-const t_dec (_ BitVec 64))
(declare-const d_eff (_ BitVec 64))
(declare-const p_eff (_ BitVec 64))

(push)
(assert (= d_eff (ite (bvule t_gpu t_dec) t_gpu t_dec)))
(assert (= p_eff (bvsub t_gpu d_eff)))
(assert (or
    (not (= (bvadd d_eff p_eff) t_gpu))
    (bvugt d_eff t_dec)
    (bvugt d_eff t_gpu)
    (and (bvult t_gpu t_dec) (not (= p_eff (_ bv0 64))))
))
(check-sat) ; must be unsat
(pop)
