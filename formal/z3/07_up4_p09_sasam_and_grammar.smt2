; Z3 QF_BV Proof 07: UP4-P9 Host Ingress, <=4T SASAMSpinPool, 36-Slot Freelist, LRU-32 Trie,
;                   Scalar XGrammar Stop-Bit Clearing & Power-of-2 SPSC Ring Invariants
; Mirrors:
;   - omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.h/.cpp:
;       kDefaultSasamMaxThreads = 4, kSAArtifactSlabSlots = 36, kDefaultMaxTenants = 32,
;       uint64_t seen_mask, eff_threads - 1 barrier
;   - omlx/api/grammar.py:
;       build_stop_clear_pairs / scalar_clear_stops (vocab_size = 129280 -> width 4040)
;   - omlx/utils/spsc_egress.py:
;       SPSCEgressRing power-of-2 bitmask wrap-around
(set-logic QF_BV)

; 1. SASAMSpinPool eff_threads strictly in [1, 4], <= max_threads, and non-underflowing barrier count
(push)
(declare-const B (_ BitVec 32))
(declare-const raw_max_threads (_ BitVec 32))
(define-fun max_threads () (_ BitVec 32)
  (ite (bvslt raw_max_threads (_ bv1 32))
       (_ bv1 32)
       (ite (bvsgt raw_max_threads (_ bv16 32))
            (_ bv16 32)
            raw_max_threads)))
(define-fun desired_threads () (_ BitVec 32)
  (ite (bvsge B (_ bv2 32)) (_ bv4 32) (_ bv1 32)))
(define-fun eff_1 () (_ BitVec 32)
  (ite (bvslt desired_threads max_threads) desired_threads max_threads))
(define-fun eff_threads () (_ BitVec 32)
  (ite (bvslt eff_1 (_ bv4 32)) eff_1 (_ bv4 32)))
(define-fun barrier_cnt () (_ BitVec 32) (bvsub eff_threads (_ bv1 32)))
(assert (or
  (bvslt eff_threads (_ bv1 32))
  (bvsgt eff_threads (_ bv4 32))
  (bvsgt eff_threads max_threads)
  (bvslt barrier_cnt (_ bv0 32))
  (bvsgt barrier_cnt (_ bv3 32))))
(check-sat) ; expected: unsat
(pop)

; 2. uint64_t seen_mask exact duplicate detection for all slot_id in [0, 63]
(push)
(declare-const s1 (_ BitVec 64))
(declare-const s2 (_ BitVec 64))
(declare-const prior_mask (_ BitVec 64))
(assert (bvult s1 (_ bv64 64)))
(assert (bvult s2 (_ bv64 64)))
(define-fun b1 () (_ BitVec 64) (bvshl (_ bv1 64) s1))
(define-fun b2 () (_ BitVec 64) (bvshl (_ bv1 64) s2))
(assert (or
  (and (not (= s1 s2)) (not (= (bvand b1 b2) (_ bv0 64))))
  (and (= s1 s2) (= (bvand (bvor prior_mask b1) b2) (_ bv0 64)))
  (= b1 (_ bv0 64))))
(check-sat) ; expected: unsat
(pop)

; 3. Fixed 36-slot SAArtifact slab freelist conservation (active <= 32, inflight <= 4)
(push)
(declare-const active (_ BitVec 32))
(declare-const inflight (_ BitVec 32))
(assert (bvule active (_ bv32 32)))
(assert (bvule inflight (_ bv4 32)))
(define-fun cap () (_ BitVec 32) (_ bv36 32))
(define-fun used () (_ BitVec 32) (bvadd active inflight))
(define-fun free_slots () (_ BitVec 32) (bvsub cap used))
(assert (or
  (bvugt used cap)
  (bvugt free_slots cap)
  (not (= (bvadd used free_slots) cap))))
(check-sat) ; expected: unsat
(pop)

; 4. LRU-32 TenantPrefixTrie invariant across unbounded new-tenant insertions
(push)
(declare-const count (_ BitVec 32))
(assert (bvule count (_ bv32 32)))
(define-fun post_evict () (_ BitVec 32)
  (ite (bvuge count (_ bv32 32)) (_ bv31 32) count))
(define-fun post_insert () (_ BitVec 32) (bvadd post_evict (_ bv1 32)))
(assert (or
  (bvugt post_insert (_ bv32 32))
  (= post_insert (_ bv0 32))))
(check-sat) ; expected: unsat
(pop)

; 5. scalar_clear_stops exact bitmask clearing & word index bound (vocab_size = 129280 -> 4040 words)
(push)
(declare-const word (_ BitVec 32))
(declare-const tid (_ BitVec 32))
(assert (bvult tid (_ bv129280 32)))
(define-fun word_idx () (_ BitVec 32) (bvlshr tid (_ bv5 32)))
(define-fun bit_pos () (_ BitVec 32) (bvand tid (_ bv31 32)))
(define-fun target_bit () (_ BitVec 32) (bvshl (_ bv1 32) bit_pos))
(define-fun clear_mask () (_ BitVec 32) (bvnot target_bit))
(define-fun cleared () (_ BitVec 32) (bvand word clear_mask))
(assert (or
  (bvuge word_idx (_ bv4040 32))
  (not (= (bvand cleared target_bit) (_ bv0 32)))
  (not (= (bvand cleared clear_mask) (bvand word clear_mask)))))
(check-sat) ; expected: unsat
(pop)

; 6. SPSCEgressRing power-of-2 bitmask disambiguates empty vs full across 32-bit wrap-around
(push)
(declare-const head (_ BitVec 32))
(declare-const diff (_ BitVec 32))
(define-fun cap () (_ BitVec 32) (_ bv4096 32))
(define-fun mask () (_ BitVec 32) (bvsub cap (_ bv1 32)))
(assert (bvule diff cap))
(define-fun tail () (_ BitVec 32) (bvadd head diff))
(define-fun same_slot () Bool (= (bvand tail mask) (bvand head mask)))
(define-fun is_empty () Bool (= (bvsub tail head) (_ bv0 32)))
(define-fun is_full () Bool (= (bvsub tail head) cap))
(assert (not (= same_slot (or is_empty is_full))))
(check-sat) ; expected: unsat
(pop)
