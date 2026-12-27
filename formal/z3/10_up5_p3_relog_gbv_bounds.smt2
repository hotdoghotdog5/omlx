; Z3 QF_BV Proof 10: Campaign UP-5 Pillar UP5-P3 — RelLog AO-GBV, Arena Layout, 1P BFS-HC, SpinPool & DAG Bounds
; Combined negated obligations: single solver query MUST return `unsat`.
(set-logic QF_BV)

; 1. Augmented coin label packing: aug_id = (tok & 0x00FFFFFF) | ((coin & 1) << 24)
(declare-const tok  (_ BitVec 32))
(declare-const coin (_ BitVec 32))
(assert (bvult tok (_ bv129280 32)))
(assert (bvule coin (_ bv1 32)))
(define-fun tok_masked () (_ BitVec 32) (bvand tok #x00FFFFFF))
(define-fun coin_shift () (_ BitVec 32) (bvshl (bvand coin (_ bv1 32)) (_ bv24 32)))
(define-fun aug_id     () (_ BitVec 32) (bvor tok_masked coin_shift))
(define-fun dec_tok    () (_ BitVec 32) (bvand aug_id #x00FFFFFF))
(define-fun dec_coin   () (_ BitVec 32) (bvand (bvlshr aug_id (_ bv24 32)) (_ bv1 32)))

; 2. Arena & CompactQRow exact 128 B alignment and sizes
(define-fun sz_qrow   () (_ BitVec 32) (_ bv512 32))
(define-fun off_qrows () (_ BitVec 32) (bvadd (_ bv6668 32) (_ bv116 32)))
(define-fun sz_hsd    () (_ BitVec 32) (bvadd off_qrows (bvmul (_ bv512 32) sz_qrow)))
(define-fun sz_ws     () (_ BitVec 32) (bvadd (_ bv2944 32) (bvadd (_ bv5376 32) (_ bv16384 32))))
(define-fun sz_arena  () (_ BitVec 32) (_ bv417024 32))

; 3. RelLog AO-GBV K & K_cand bounds
(declare-const gbv_k    (_ BitVec 32))
(declare-const cand_k   (_ BitVec 32))
(assert (bvuge gbv_k  (_ bv2 32)))
(assert (bvule gbv_k  (_ bv4 32)))
(assert (bvuge cand_k (_ bv32 32)))
(assert (bvule cand_k (_ bv32 32)))
(define-fun aug_k () (_ BitVec 32) (bvmul (_ bv2 32) cand_k))

; 4. Wave-1 / Wave-2 1P BFS-HC block_keys OOB & footprint guard (acorr_max_block_slots = 16)
(declare-const draft_idx_w1 (_ BitVec 32))
(declare-const draft_idx_w2 (_ BitVec 32))
(assert (bvult draft_idx_w1 (_ bv5 32)))
(assert (bvult draft_idx_w2 (_ bv15 32)))
(define-fun slot_w1 () (_ BitVec 32) (bvadd draft_idx_w1 (_ bv1 32)))
(define-fun slot_w2 () (_ BitVec 32) (bvadd draft_idx_w2 (_ bv1 32)))
(define-fun bk_bytes_w1 () (_ BitVec 32) (bvmul (_ bv6 32) (_ bv1024 32)))

; 5. SASAMSpinPool done_epoch[16] & active_workers index bounds
(declare-const active_workers (_ BitVec 32))
(declare-const w_idx          (_ BitVec 32))
(assert (bvuge active_workers (_ bv1 32)))
(assert (bvule active_workers (_ bv16 32)))
(assert (bvuge w_idx (_ bv1 32)))
(assert (bvult w_idx active_workers))

; 6. 64-node anc_mask disjoint bit positions
(declare-const node_a (_ BitVec 64))
(declare-const node_b (_ BitVec 64))
(assert (bvult node_a (_ bv64 64)))
(assert (bvult node_b (_ bv64 64)))
(assert (not (= node_a node_b)))
(define-fun bit_a () (_ BitVec 64) (bvshl (_ bv1 64) node_a))
(define-fun bit_b () (_ BitVec 64) (bvshl (_ bv1 64) node_b))

; 7. Global row index non-overflow inside M_cap = 512
(declare-const row_start (_ BitVec 32))
(declare-const r_b       (_ BitVec 32))
(declare-const local_idx (_ BitVec 32))
(assert (bvule row_start (_ bv512 32)))
(assert (bvule r_b       (_ bv64 32)))
(assert (bvule (bvadd row_start r_b) (_ bv512 32)))
(assert (bvuge (bvadd row_start r_b) row_start))
(assert (bvult local_idx r_b))
(define-fun g_row () (_ BitVec 32) (bvadd row_start local_idx))

; Negated conjunction of ALL safety invariants (unsat => ALL hold universally!)
(assert (or
  ; Obligation 1: lossless aug_id packing
  (not (= (bvand tok_masked coin_shift) (_ bv0 32)))
  (not (= aug_id (bvadd tok_masked coin_shift)))
  (not (= dec_tok tok))
  (not (= dec_coin coin))
  ; Obligation 2: exact 128 B sizes & offsets
  (not (= (bvand sz_qrow   #x0000007F) (_ bv0 32)))
  (not (= off_qrows (_ bv6784 32)))
  (not (= (bvand off_qrows #x0000007F) (_ bv0 32)))
  (not (= sz_hsd (_ bv268928 32)))
  (not (= sz_ws (_ bv24704 32)))
  (not (= (bvand sz_ws     #x0000007F) (_ bv0 32)))
  (not (= (bvand sz_arena  #x0000007F) (_ bv0 32)))
  ; Obligation 3: AO-GBV K_aug <= 64
  (bvugt aug_k (_ bv64 32))
  ; Obligation 4: 1P BFS-HC slot bounds & 6 KiB branch snapshot
  (bvule slot_w1 draft_idx_w1)
  (bvuge slot_w1 (_ bv6 32))
  (bvuge slot_w1 (_ bv16 32))
  (bvule slot_w2 draft_idx_w2)
  (bvuge slot_w2 (_ bv16 32))
  (not (= bk_bytes_w1 (_ bv6144 32)))
  ; Obligation 5: SpinPool active_workers bound
  (bvuge w_idx (_ bv16 32))
  ; Obligation 6: anc_mask disjoint non-zero bits
  (= bit_a (_ bv0 64))
  (= bit_b (_ bv0 64))
  (not (= (bvand bit_a bit_b) (_ bv0 64)))
  ; Obligation 7: global_row < 512 without wrap
  (bvult g_row row_start)
  (bvuge g_row (_ bv512 32))))

(check-sat)
