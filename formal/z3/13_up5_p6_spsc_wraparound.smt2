; SPDX-License-Identifier: MIT
; Campaign UP-5 Pillar UP5-P6: Z3 BV64 Formal Proof of Lock-Free SPSC Ring
; Wraparound Safety, Disjoint Producer/Consumer Slot Indexing, Atomic Drop,
; SoA Replay Chunk Framing, and Fail-Closed Eligibility Mask (0x027F).
; Single check-sat command -> expected: unsat.

(set-logic QF_BV)

; Power-of-two ring constants matching spec/up5_spsc_telemetry.h
(define-fun cap_m () (_ BitVec 64) (_ bv32768 64))
(define-fun mask_m () (_ BitVec 64) (_ bv32767 64))
(define-fun cap_r () (_ BitVec 64) (_ bv8192 64))
(define-fun mask_r () (_ BitVec 64) (_ bv8191 64))
(define-fun elig_req () (_ BitVec 32) #x0000027F)

; Symbolic state covering arbitrary 64-bit wraparound (incl. head near 2^64 - 1)
(declare-const head (_ BitVec 64))
(declare-const tail (_ BitVec 64))
(declare-const cap (_ BitVec 64))
(declare-const mask (_ BitVec 64))
(declare-const count (_ BitVec 64))
(declare-const i (_ BitVec 64))
(declare-const j (_ BitVec 64))
(declare-const k (_ BitVec 64))
(declare-const n_slots (_ BitVec 64))
(declare-const elig_mask (_ BitVec 32))
(declare-const missing_bit (_ BitVec 32))

(define-fun occ () (_ BitVec 64) (bvsub head tail))
(define-fun free_slots () (_ BitVec 64) (bvsub cap occ))
(define-fun slot_of ((x (_ BitVec 64))) (_ BitVec 64) (bvand x mask))

; Choose either Mode 1/2 metrics ring (cap=2^15) or replay ring (cap=2^13)
(assert (or (and (= cap cap_m) (= mask mask_m))
            (and (= cap cap_r) (= mask mask_r))))

; Preconditions: valid ring occupancy, valid push batch count, valid n_slots
(assert (bvule occ cap))
(assert (bvuge count (_ bv1 64)))
(assert (bvule count cap))
(assert (bvuge n_slots (_ bv1 64)))
(assert (bvule n_slots (_ bv64 64)))

; Negate conjunction of ALL safety properties (unsat => no counterexample exists):
(assert (or
  ; 1. Power-of-two byte sizes: 4 MiB metrics ring, 8 MiB replay ring
  (not (= (bvmul cap_m (_ bv128 64)) (_ bv4194304 64)))
  (not (= (bvmul cap_r (_ bv1024 64)) (_ bv8388608 64)))
  (not (= (bvand cap (bvsub cap (_ bv1 64))) (_ bv0 64)))
  (not (= mask (bvsub cap (_ bv1 64))))

  ; 2. free_slots exactness & no overflow across 64-bit wraparound
  (bvugt free_slots cap)
  (not (= (bvadd occ free_slots) cap))

  ; 3. Successful push (free_slots >= count): bounds, injectivity, disjointness, post-occupancy
  (and (bvuge free_slots count)
       (or
         (and (bvult i count) (bvuge (slot_of (bvadd head i)) cap))
         (and (bvult i j) (bvult j count)
              (= (slot_of (bvadd head i)) (slot_of (bvadd head j))))
         (and (bvult i count) (bvult k occ)
              (= (slot_of (bvadd head i)) (slot_of (bvadd tail k))))
         (bvugt (bvsub (bvadd head count) tail) cap)
         (not (= (bvsub (bvadd head count) tail) (bvadd occ count)))))

  ; 4. Failed push (free_slots < count): total size would exceed cap (atomic drop required)
  (and (bvult free_slots count)
       (bvule (bvadd occ count) cap))

  ; 5. Replay framing: payload = 168 + 38 * n_slots fits 1..3 chunks of 1008 B body
  (bvugt (bvadd (_ bv168 64) (bvmul (_ bv38 64) n_slots)) (_ bv3024 64))
  (bvugt (bvadd (_ bv168 64) (bvmul (_ bv38 64) (_ bv16 64))) (_ bv1008 64))
  (bvugt (bvadd (_ bv168 64) (bvmul (_ bv38 64) (_ bv32 64))) (_ bv2016 64))
  (bvugt (bvadd (_ bv168 64) (bvmul (_ bv38 64) (_ bv48 64))) (_ bv2016 64))
  (bvugt (bvadd (_ bv168 64) (bvmul (_ bv38 64) (_ bv64 64))) (_ bv3024 64))

  ; 6. Fail-closed eligibility mask: clearing ANY required bit in 0x027F rejects record
  (and (not (= (bvand missing_bit elig_req) #x00000000))
       (= (bvand (bvand elig_mask (bvnot missing_bit)) elig_req) elig_req))))

(check-sat)
