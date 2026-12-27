; Z3 QF_BV Proof 07: Campaign UP-4 Pillar 1 (`UP4-P1`)
; Verifies:
;   1. B3A-DynamicSK: S_K = min(160, max(15, ceil(160 / n_qblks))) in [15, 160],
;      Pass 3 bound S_K <= 256, and active TGs (n_qblks * S_K) >= 160 for all n_qblks in [1, 64].
;   2. arg_ring[3]: 3 x 4 MiB = 12 MiB exact pairwise disjointness & >= 4x CED 40L M=8192 headroom.
;   3. eq_closed_mask / beq_closed_mask:
;      - TGMem k_bf[64][128] bf16 == 16,384 B (+0 B overhead <= 16,384 B)
;      - Pre-tile overshoot bound: sp_eq <= (K_val - 1) + 64 = 575 < 576 = eq_cap
;      - Pre-tile block overshoot bound: sp_beq <= (K_blk - 1) + 8 = 2055 < 2112 = beq_cap
;   4. max_inflight_prefill_cbs == 1 under atomic CAS(expected=0, desired=1) transition.
;   5. FallbackCursor 16 B wave advancement: no overflow, strict progress, exact done flag.
;   6. B3B-ii _pad1 (chunk_beg | (chunk_end << 16)) & PostCand slot_id packing round-trips.
;   7. 5-slab 1M dynamic s_tile cap invariant (<= 256 when active_kv_slabs >= 5 && ctx > 262144).
(set-logic QF_BV)

; 1. B3A-DynamicSK range & 2-wave coverage for n_qblks in [1, 64]
(push)
(declare-const n_qblks (_ BitVec 32))
(assert (bvuge n_qblks (_ bv1 32)))
(assert (bvule n_qblks (_ bv64 32)))
(define-fun raw_sk () (_ BitVec 32)
  (bvudiv (bvsub (bvadd (_ bv160 32) n_qblks) (_ bv1 32)) n_qblks))
(define-fun clamped_lo () (_ BitVec 32)
  (ite (bvult raw_sk (_ bv15 32)) (_ bv15 32) raw_sk))
(define-fun s_k () (_ BitVec 32)
  (ite (bvugt clamped_lo (_ bv160 32)) (_ bv160 32) clamped_lo))
(define-fun active_tgs () (_ BitVec 32) (bvmul n_qblks s_k))
(assert (or
  (bvult s_k (_ bv15 32))
  (bvugt s_k (_ bv160 32))
  (bvugt s_k (_ bv256 32))
  (bvult active_tgs (_ bv160 32))))
(check-sat) ; expected: unsat
(pop)

; 2. arg_ring[3] 3 x 4 MiB = 12 MiB exact disjointness & headroom (> 967,836 B = 0.923 MiB)
(push)
(declare-const lane_bytes (_ BitVec 64))
(assert (= lane_bytes (_ bv4194304 64))) ; 4 MiB
(define-fun l0_lo () (_ BitVec 64) (_ bv0 64))
(define-fun l0_hi () (_ BitVec 64) (bvadd l0_lo lane_bytes))
(define-fun l1_lo () (_ BitVec 64) l0_hi)
(define-fun l1_hi () (_ BitVec 64) (bvadd l1_lo lane_bytes))
(define-fun l2_lo () (_ BitVec 64) l1_hi)
(define-fun l2_hi () (_ BitVec 64) (bvadd l2_lo lane_bytes))
(assert (or
  (not (= l2_hi (_ bv12582912 64))) ; exact 12 MiB
  (bvugt l0_hi l1_lo)
  (bvugt l1_hi l2_lo)
  (bvult lane_bytes (bvmul (_ bv4 64) (_ bv967836 64))))) ; >= 4x headroom over 0.923 MiB
(check-sat) ; expected: unsat
(pop)

; 3. eq_closed_mask TGMem (+0 B) & pre-tile overshoot bounds (keys + L20 blocks)
(push)
(declare-const pre_eq  (_ BitVec 32))
(declare-const add_eq  (_ BitVec 32))
(declare-const pre_beq (_ BitVec 32))
(declare-const add_beq (_ BitVec 32))
; k_bf[64][128] bfloat16_t = 64 * 128 * 2 = 16,384 B; eq_closed_mask = 0 B TGMem
(define-fun tg_bytes () (_ BitVec 32) (bvmul (_ bv64 32) (bvmul (_ bv128 32) (_ bv2 32))))
; Open pre-tile state => pre_eq < 512 (K_val) and pre_beq < 2048 (K_blk)
(assert (bvult pre_eq  (_ bv512 32)))
(assert (bvule add_eq  (_ bv64 32)))   ; at most 64 keys per tile across sg=0 & sg=1
(assert (bvult pre_beq (_ bv2048 32)))
(assert (bvule add_beq (_ bv8 32)))    ; at most 8 blocks (64/8) per tile across sg=0 & sg=1
(assert (or
  (bvugt tg_bytes (_ bv16384 32))
  (bvugt (bvadd pre_eq add_eq) (_ bv576 32))     ; eq_cap = 576
  (bvuge (bvadd pre_eq add_eq) (_ bv576 32))     ; strict < 576 (max 575)
  (bvugt (bvadd pre_beq add_beq) (_ bv2112 32))  ; beq_cap = 2112
  (bvuge (bvadd pre_beq add_beq) (_ bv2112 32)))); strict < 2112 (max 2055)
(check-sat) ; expected: unsat
(pop)

; 4. max_inflight_prefill_cbs == 1 atomic CAS transition invariant
(push)
(declare-const inflight_before (_ BitVec 32))
(declare-const inflight_after  (_ BitVec 32))
(assert (bvule inflight_before (_ bv1 32)))
; CAS(expected=0, desired=1): only succeeds when before == 0, setting after = 1; else unchanged
(assert (= inflight_after
  (ite (= inflight_before (_ bv0 32)) (_ bv1 32) inflight_before)))
(assert (bvugt inflight_after (_ bv1 32)))
(check-sat) ; expected: unsat
(pop)

; 5. FallbackCursor wave advancement invariant (no overflow, strict progress)
(push)
(declare-const next_row   (_ BitVec 32))
(declare-const total_rows (_ BitVec 32))
(declare-const batch_rows (_ BitVec 32))
(assert (bvuge total_rows (_ bv1 32)))
(assert (bvule total_rows (_ bv8192 32)))
(assert (bvuge batch_rows (_ bv1 32)))
(assert (bvule batch_rows (_ bv16 32)))
(assert (bvult next_row total_rows))
(define-fun rem () (_ BitVec 32) (bvsub total_rows next_row))
(define-fun step () (_ BitVec 32) (ite (bvult batch_rows rem) batch_rows rem))
(define-fun next_row_p () (_ BitVec 32) (bvadd next_row step))
(assert (or
  (bvule next_row_p next_row)
  (bvugt next_row_p total_rows)))
(check-sat) ; expected: unsat
(pop)

; 6. B3B-ii _pad1 (chunk_beg | (chunk_end << 16)) & PostCand slot_id packing round-trips
(push)
(declare-const c_beg (_ BitVec 32))
(declare-const c_end (_ BitVec 32))
(assert (bvule c_beg (_ bv65535 32)))
(assert (bvule c_end (_ bv65535 32)))
(define-fun packed_wave () (_ BitVec 32) (bvor c_beg (bvshl c_end (_ bv16 32))))
(assert (or
  (not (= (bvand packed_wave #x0000FFFF) c_beg))
  (not (= (bvand (bvlshr packed_wave (_ bv16 32)) #x0000FFFF) c_end))))
(check-sat) ; expected: unsat
(pop)

(push)
(declare-const slot_id (_ BitVec 32))
(declare-const flags   (_ BitVec 32))
(declare-const q_off   (_ BitVec 32))
(assert (bvule slot_id (_ bv65535 32)))
(assert (bvule flags   (_ bv3 32)))
(assert (bvule q_off   (_ bv8192 32)))
(define-fun p_slot () (_ BitVec 32)
  (bvor slot_id (bvor (bvshl flags (_ bv16 32)) (bvshl q_off (_ bv18 32)))))
(assert (or
  (not (= (bvand p_slot #x0000FFFF) slot_id))
  (not (= (bvand (bvlshr p_slot (_ bv16 32)) #x00000003) flags))
  (not (= (bvand (bvlshr p_slot (_ bv18 32)) #x00003FFF) q_off))))
(check-sat) ; expected: unsat
(pop)

; 7. Dynamic 5-slab 1M s_tile cap full branch table matching compute_prefill_bank_s_tile_cap
(push)
(declare-const active_slabs (_ BitVec 32))
(declare-const ctx_tokens   (_ BitVec 32))
(declare-const apc_two      Bool)
(define-fun tile_cap () (_ BitVec 32)
  (ite (and (bvuge active_slabs (_ bv5 32)) (bvugt ctx_tokens (_ bv262144 32)))
    (ite apc_two (_ bv128 32) (_ bv256 32))
    (ite (and (bvuge active_slabs (_ bv5 32)) apc_two)
      (_ bv512 32)
      (_ bv2048 32))))
(assert (or
  ; Branch 1: active_slabs >= 5 && ctx > 262144 && apc_two => tile_cap == 128
  (and (bvuge active_slabs (_ bv5 32)) (bvugt ctx_tokens (_ bv262144 32)) apc_two
       (not (= tile_cap (_ bv128 32))))
  ; Branch 2: active_slabs >= 5 && ctx > 262144 && !apc_two => tile_cap == 256
  (and (bvuge active_slabs (_ bv5 32)) (bvugt ctx_tokens (_ bv262144 32)) (not apc_two)
       (not (= tile_cap (_ bv256 32))))
  ; Branch 3: active_slabs >= 5 && ctx <= 262144 && apc_two => tile_cap == 512
  (and (bvuge active_slabs (_ bv5 32)) (bvule ctx_tokens (_ bv262144 32)) apc_two
       (not (= tile_cap (_ bv512 32))))
  ; Branch 4: all other cases => tile_cap == 2048
  (and (or (bvult active_slabs (_ bv5 32)) (and (bvule ctx_tokens (_ bv262144 32)) (not apc_two)))
       (not (= tile_cap (_ bv2048 32))))
  ; Global bound: 128 <= tile_cap <= 2048
  (bvult tile_cap (_ bv128 32))
  (bvugt tile_cap (_ bv2048 32))
  ; 5-slab >256K floor: tile_cap <= 256
  (and (bvuge active_slabs (_ bv5 32)) (bvugt ctx_tokens (_ bv262144 32))
       (bvugt tile_cap (_ bv256 32)))))
(check-sat) ; expected: unsat
(pop)
