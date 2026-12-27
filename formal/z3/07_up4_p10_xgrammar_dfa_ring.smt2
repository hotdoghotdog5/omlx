; Z3 QF_BV Proof 07: UP4-P10 XGrammar [3]-Ring Verify Bitmask, Tier-1 GPU-Native DFA Sizing,
; Vocab Coverage, & T=0 Empty-Mask -1 Sentinel (NEVER BOS 0!).
; Mirrors:
;   - omlx/native/deepseek_v41_metal41/dspark/dspark_pack.h
;   - omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal
;   - omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal
;   - omlx/patches/deepseek_v41/tier1_gpu_dfa.py
(set-logic QF_BV)

; 1. [3]-ring disjointness across all uint64 cb_ring_idx k (excluding k == UINT64_MAX wrap edge)
;    CPU writes slot (k+1) % 3 while GPU reads slot k % 3; also (k+2) % 3 != k % 3 and != (k+1) % 3.
(push)
(declare-const k (_ BitVec 64))
(assert (bvult k #xFFFFFFFFFFFFFFFD))
(define-fun s0 () (_ BitVec 64) (bvurem k (_ bv3 64)))
(define-fun s1 () (_ BitVec 64) (bvurem (bvadd k (_ bv1 64)) (_ bv3 64)))
(define-fun s2 () (_ BitVec 64) (bvurem (bvadd k (_ bv2 64)) (_ bv3 64)))
(assert (or
  (= s0 s1)
  (= s0 s2)
  (= s1 s2)
  (bvuge s0 (_ bv3 64))
  (bvuge s1 (_ bv3 64))
  (bvuge s2 (_ bv3 64))))
(check-sat) ; expected: unsat
(pop)

; 2. Exact [3]-ring verify grammar bitmask geometry, 256 B slot alignment, & non-overlapping slots
;    cap_rows=512, words_per_row=4040, slot_bytes=8,273,920 (7.890625 MiB), ring_bytes=24,821,760 (23.671875 MiB).
(push)
(declare-const slot_a (_ BitVec 64))
(declare-const slot_b (_ BitVec 64))
(declare-const row    (_ BitVec 64))
(declare-const word   (_ BitVec 64))
(define-fun slot_bytes () (_ BitVec 64) (bvmul (bvmul (_ bv512 64) (_ bv4040 64)) (_ bv4 64)))
(define-fun ring_bytes () (_ BitVec 64) (bvmul (_ bv3 64) slot_bytes))
(assert (bvult slot_a (_ bv3 64)))
(assert (bvult slot_b (_ bv3 64)))
(assert (not (= slot_a slot_b)))
(assert (bvult row (_ bv512 64)))
(assert (bvult word (_ bv4040 64)))
(define-fun base_a () (_ BitVec 64) (bvmul slot_a slot_bytes))
(define-fun end_a  () (_ BitVec 64) (bvadd base_a slot_bytes))
(define-fun base_b () (_ BitVec 64) (bvmul slot_b slot_bytes))
(define-fun end_b  () (_ BitVec 64) (bvadd base_b slot_bytes))
(define-fun elem_off () (_ BitVec 64)
  (bvadd base_a (bvmul (bvadd (bvmul row (_ bv4040 64)) word) (_ bv4 64))))
(assert (or
  (not (= slot_bytes (_ bv8273920 64)))
  (not (= ring_bytes (_ bv24821760 64)))
  (not (= (bvurem base_a (_ bv256 64)) (_ bv0 64)))
  (not (= (bvurem slot_bytes (_ bv256 64)) (_ bv0 64)))
  (bvugt end_a ring_bytes)
  (and (bvult base_a end_b) (bvult base_b end_a))
  (bvult elem_off base_a)
  (bvugt (bvadd elem_off (_ bv4 64)) end_a)))
(check-sat) ; expected: unsat
(pop)

; 3. Exact Tier-1 GPU-native DFA state-bitmask table sizing & 64-bit bounds safety
;    max_states=256, words_per_row=4040, word_bytes=4 => 256 * 4040 * 4 == 4,136,960 B (3.9453125 MiB).
(push)
(declare-const state (_ BitVec 64))
(declare-const word  (_ BitVec 64))
(define-fun dfa_bytes () (_ BitVec 64) (bvmul (bvmul (_ bv256 64) (_ bv4040 64)) (_ bv4 64)))
(assert (bvult state (_ bv256 64)))
(assert (bvult word  (_ bv4040 64)))
(define-fun off () (_ BitVec 64)
  (bvmul (bvadd (bvmul state (_ bv4040 64)) word) (_ bv4 64)))
(assert (or
  (not (= dfa_bytes (_ bv4136960 64)))
  (bvult off state)
  (bvugt (bvadd off (_ bv4 64)) dfa_bytes)))
(check-sat) ; expected: unsat
(pop)

; 4. Grammar bitmask vocab coverage & exact bijective (word, bit) addressing for all tok < 129,280
(push)
(declare-const tok (_ BitVec 32))
(assert (bvult tok (_ bv129280 32)))
(define-fun widx () (_ BitVec 32) (bvlshr tok (_ bv5 32)))
(define-fun bidx () (_ BitVec 32) (bvand tok (_ bv31 32)))
(define-fun recon () (_ BitVec 32) (bvor (bvshl widx (_ bv5 32)) bidx))
(assert (or
  (bvult (bvmul (_ bv4040 32) (_ bv32 32)) (_ bv129280 32))
  (bvuge widx (_ bv4040 32))
  (bvuge bidx (_ bv32 32))
  (not (= recon tok))))
(check-sat) ; expected: unsat
(pop)

; 5. T=0 empty-mask fail-closed sentinel: when valid=false (all masked or !isfinite),
;    emitted token MUST be kP9InvalidTokenSentinel (-1 = 0xFFFFFFFF), NEVER BOS 0!
(push)
(declare-const best_tok (_ BitVec 32))
(declare-const is_valid Bool)
(define-fun sentinel_neg1 () (_ BitVec 32) #xFFFFFFFF)
(define-fun out_tok () (_ BitVec 32) (ite is_valid best_tok sentinel_neg1))
(assert (not is_valid))
(assert (or
  (not (= out_tok sentinel_neg1))
  (= out_tok #x00000000)))
(check-sat) ; expected: unsat
(pop)

; 6. Scalar stop_token_ids bit-clearing clears exact target bit, is idempotent,
;    and preserves all other 31 bits in the uint32 word.
(push)
(declare-const word (_ BitVec 32))
(declare-const bit  (_ BitVec 32))
(declare-const other (_ BitVec 32))
(assert (bvult bit (_ bv32 32)))
(assert (bvult other (_ bv32 32)))
(assert (not (= bit other)))
(define-fun clr_mask () (_ BitVec 32) (bvnot (bvshl (_ bv1 32) bit)))
(define-fun once  () (_ BitVec 32) (bvand word clr_mask))
(define-fun twice () (_ BitVec 32) (bvand once clr_mask))
(assert (or
  (not (= (bvand once (bvshl (_ bv1 32) bit)) (_ bv0 32)))
  (not (= once twice))
  (not (= (bvand once (bvshl (_ bv1 32) other))
          (bvand word (bvshl (_ bv1 32) other))))))
(check-sat) ; expected: unsat
(pop)
