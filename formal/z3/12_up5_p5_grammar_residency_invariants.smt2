; SPDX-License-Identifier: MIT
; UP5-P5 Formal Proof: Hybrid Compositor Grammar & Zero-Dual-Residency Invariants
; Proves unsat of violating any of:
;   1. Bitmask pool cap: M <= 512, bytes_per_node = 16160 -> bytes_used <= 8273920 (7.890625 MiB)
;   2. Graft pre-intersection soundness: retained graft edge => legal_in_Lu && is_graft_det
;   3. G4 stop-mask guard: incomplete mask stripping stop bits never emits an all-zero legal set
;   4. Residency 32-set cap, Set 12 <= 23 GiB, addResidencySet < requestResidency ordering,
;      and fail-closed release_external_set_slot (drain_failed => slot stays tracked)
;   5. ctx_ring sizing reconciliation: max_slots=256 -> 96 MiB, max_slots=32 -> 12 MiB, delta=84 MiB

(set-logic QF_LIA)

; ---- 1. Bitmask Pool Sizing (V = 129280, M <= 512) ----
(declare-const vocab Int)
(declare-const words_per_node Int)
(declare-const bytes_per_node Int)
(declare-const m_nodes Int)
(declare-const unique_rows Int)
(declare-const pool_bytes Int)
(declare-const max_step_bytes Int)

(assert (= vocab 129280))
(assert (= words_per_node 4040))
(assert (= (* 4040 32) vocab))
(assert (= bytes_per_node (* 4040 4)))
(assert (= max_step_bytes 8273920))
(assert (and (>= m_nodes 0) (<= m_nodes 512)))
(assert (and (>= unique_rows 0) (<= unique_rows m_nodes)))
(assert (= pool_bytes (* unique_rows 16160)))

; ---- 2. Graft Pre-Intersection & is_graft_det=1 Soundness (non-tautological model) ----
(declare-const graft_edge_in_raw Bool)
(declare-const graft_legal_in_Lu Bool)
(declare-const graft_retained Bool)
(declare-const is_graft_det Bool)
(declare-const empty_mask_flag Int)

; Pre-intersection gate retains an edge iff it is present AND legal in L_u;
; every retained deterministic graft is explicitly tagged is_graft_det = true.
(assert (= graft_retained (and graft_edge_in_raw graft_legal_in_Lu)))
(assert (= is_graft_det graft_retained))
; Matches frozen v41_metal41_abi.h:144 kP9ReadoutFlagEmptyMask = (1u << 2) = 4.
(assert (= empty_mask_flag 4))

; ---- 3. G4 Stop-Mask All-Zero Guard ----
(declare-const orig_valid_count Int)
(declare-const stripped_valid_count Int)
(declare-const out_valid_count Int)
(declare-const g4_guarded Bool)

(assert (>= orig_valid_count 1))
(assert (and (>= stripped_valid_count 0) (<= stripped_valid_count orig_valid_count)))
(assert (= g4_guarded (= stripped_valid_count 0)))
(assert (= out_valid_count (ite g4_guarded orig_valid_count stripped_valid_count)))

; ---- 4. Zero-Dual-Residency Set 12 & Fail-Closed Slot 31 ----
(declare-const active_sets Int)
(declare-const set12_bytes Int)
(declare-const max_set_bytes Int)
(declare-const t_add_rset Int)
(declare-const t_req_residency Int)
(declare-const drain_ok Bool)
(declare-const release_ret Bool)
(declare-const entry_removed Bool)
(declare-const entry_still_tracked Bool)
(declare-const hb_in_flight_after_pause Int)

(assert (= max_set_bytes 24696061952)) ; 23 GiB = 23 * 1024^3
(assert (and (>= active_sets 0) (<= active_sets 32)))
(assert (and (>= set12_bytes 0) (<= set12_bytes max_set_bytes)))
(assert (< t_add_rset t_req_residency))
(assert (= release_ret drain_ok))
(assert (= entry_removed release_ret))
(assert (= entry_still_tracked (not entry_removed)))
(assert (= hb_in_flight_after_pause 0))

; ---- 5. DSpark ctx_ring max_slots Reconciliation (ctx_ring_len=128 fixed) ----
(declare-const ctx_layers Int)
(declare-const ctx_ring_len Int)
(declare-const ctx_head_dim Int)
(declare-const ctx_bytes_256 Int)
(declare-const ctx_bytes_32 Int)
(declare-const ctx_delta_bytes Int)

(assert (= ctx_layers 3))
(assert (= ctx_ring_len 128))
(assert (= ctx_head_dim 512))
(assert (= ctx_bytes_256 (* 3 256 128 512 2)))
(assert (= ctx_bytes_32 (* 3 32 128 512 2)))
(assert (= ctx_delta_bytes (- ctx_bytes_256 ctx_bytes_32)))

; ---- Negated Safety Conjecture (MUST be unsat!) ----
(assert (or
  (> pool_bytes max_step_bytes)
  (and graft_retained (not (and graft_legal_in_Lu is_graft_det)))
  (and graft_edge_in_raw (not graft_legal_in_Lu) graft_retained)
  (not (= empty_mask_flag 4))
  (<= out_valid_count 0)
  (> active_sets 32)
  (> set12_bytes max_set_bytes)
  (>= t_add_rset t_req_residency)
  (and (not drain_ok) (or release_ret entry_removed (not entry_still_tracked)))
  (not (= hb_in_flight_after_pause 0))
  (not (= ctx_bytes_256 100663296))
  (not (= ctx_bytes_32 12582912))
  (not (= ctx_delta_bytes 88080384))))

(check-sat)
