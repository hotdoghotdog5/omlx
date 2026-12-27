; Z3 QF_BV Proof 07: UP4-P5 Set 24a/24b Zero-Alias, idx_scores_u16 >= 128 MiB Bounds,
;                   256 B Alignment, & Exact IEEE FP16 dspark_base_logits (41,369,600 B)
; Mirrors:
;   - include/v41_metal41_abi.h: kP5VerifyScoresMaxBytes (128 MiB), kDsparkBaseLogitsBytes (41,369,600 B)
;   - runtime/step_dispatcher.mm: compute_set24_graph_colored_plan() & verify_zero_overlap()
;   - runtime/v41_integrated_model_exec.mm: ensure_forward_scratch_impl() & decode P5 bounds guard
;   - shaders/p9_dspark_q4_mtp.metal: p9_f16_to_ordered_u16 / p9_ordered_u16_to_f16
(set-logic QF_BV)

; 1. Exact IEEE FP16 dspark_base_logits byte size (32 * 5 * 129,280 * 2 == 41,369,600 B)
;    and [2]-ring == 82,739,200 B (exact 0 B delta vs legacy 1x FP32!),
;    plus 64-bit non-overflow for every valid (b, k, v) index.
(push)
(declare-const b (_ BitVec 64))
(declare-const k (_ BitVec 64))
(declare-const v (_ BitVec 64))
(define-fun kB () (_ BitVec 64) (_ bv32 64))
(define-fun kK () (_ BitVec 64) (_ bv5 64))
(define-fun kV () (_ BitVec 64) (_ bv129280 64))
(define-fun kBytes1x () (_ BitVec 64) (bvmul (bvmul (bvmul kB kK) kV) (_ bv2 64)))
(define-fun kBytes2x () (_ BitVec 64) (bvmul kBytes1x (_ bv2 64)))
(assert (bvult b kB))
(assert (bvult k kK))
(assert (bvult v kV))
(define-fun elem_off () (_ BitVec 64) (bvadd (bvmul (bvadd (bvmul b kK) k) kV) v))
(define-fun byte_off () (_ BitVec 64) (bvmul elem_off (_ bv2 64)))
(assert (or
  (not (= kBytes1x (_ bv41369600 64)))
  (not (= kBytes2x (_ bv82739200 64)))
  (bvuge (bvadd byte_off (_ bv2 64)) (bvadd kBytes1x (_ bv1 64)))
  (bvult byte_off elem_off)))
(check-sat) ; expected: unsat
(pop)

; 2. idx_scores_u16 >= 128 MiB decode-P5 bounds for ALL B in [1..32] (and up to B=64) at 1M ctx
;    (P_stride = align_up(P, 32) <= 1,048,576 at 1M context, ratio=1).
(push)
(declare-const B (_ BitVec 64))
(declare-const P (_ BitVec 64))
(define-fun kScoresCap () (_ BitVec 64) (_ bv134217728 64)) ; 128 MiB = 128 * 1024 * 1024
(assert (bvuge B (_ bv1 64)))
(assert (bvule B (_ bv64 64)))
(assert (bvuge P (_ bv1 64)))
(assert (bvule P (_ bv1048576 64)))
(define-fun P_stride () (_ BitVec 64) (bvand (bvadd P (_ bv31 64)) #xFFFFFFFFFFFFFFE0))
(define-fun sz_scores () (_ BitVec 64) (bvmul (bvmul B P_stride) (_ bv2 64)))
; Check B=32..64 @ 1M never exceeds 128 MiB and never wraps uint64
(assert (or
  (bvugt P_stride (_ bv1048576 64))
  (bvugt sz_scores kScoresCap)
  (bvult sz_scores B)))
(check-sat) ; expected: unsat
(pop)

; 3. Zero aliasing across ALL 4 banned-alias regions in flat Set 24a (256 B aligned):
;      - dspark_base_logits  (41,369,600 B, aligned 41,369,600 B)
;      - idx_scores_u16      (134,217,728 B = 128 MiB)
;      - idx_prefill_ring    (112,260,096 B)
;      - verify_pool_bf      (268,435,456 B = 256 MiB)
;    Every sub-allocation is 256 B aligned and ALL 6 pairs are strictly disjoint!
(push)
(define-fun align256 ((x (_ BitVec 64))) (_ BitVec 64)
  (bvand (bvadd x (_ bv255 64)) #xFFFFFFFFFFFFFF00))
(define-fun sz_bl () (_ BitVec 64) (align256 (_ bv41369600 64)))
(define-fun sz_sc () (_ BitVec 64) (align256 (_ bv134217728 64)))
(define-fun sz_pr () (_ BitVec 64) (align256 (_ bv112260096 64)))
(define-fun sz_vp () (_ BitVec 64) (align256 (_ bv268435456 64)))

(define-fun off_bl () (_ BitVec 64) (_ bv0 64))
(define-fun off_sc () (_ BitVec 64) (bvadd off_bl sz_bl))
(define-fun off_pr () (_ BitVec 64) (bvadd off_sc sz_sc))
(define-fun off_vp () (_ BitVec 64) (bvadd off_pr sz_pr))
(define-fun total  () (_ BitVec 64) (bvadd off_vp sz_vp))

(define-fun disjoint ((a0 (_ BitVec 64)) (a1 (_ BitVec 64)) (b0 (_ BitVec 64)) (b1 (_ BitVec 64))) Bool
  (or (bvule a1 b0) (bvule b1 a0)))

(assert (or
  ; 256 B alignment of EVERY offset & aligned size
  (not (= (bvand off_bl #x00000000000000FF) (_ bv0 64)))
  (not (= (bvand off_sc #x00000000000000FF) (_ bv0 64)))
  (not (= (bvand off_pr #x00000000000000FF) (_ bv0 64)))
  (not (= (bvand off_vp #x00000000000000FF) (_ bv0 64)))
  (not (= (bvand total  #x00000000000000FF) (_ bv0 64)))
  ; Strict pairwise disjointness of all 6 pairs
  (not (disjoint off_bl (bvadd off_bl sz_bl) off_sc (bvadd off_sc sz_sc)))
  (not (disjoint off_bl (bvadd off_bl sz_bl) off_pr (bvadd off_pr sz_pr)))
  (not (disjoint off_bl (bvadd off_bl sz_bl) off_vp (bvadd off_vp sz_vp)))
  (not (disjoint off_sc (bvadd off_sc sz_sc) off_pr (bvadd off_pr sz_pr)))
  (not (disjoint off_sc (bvadd off_sc sz_sc) off_vp (bvadd off_vp sz_vp)))
  (not (disjoint off_pr (bvadd off_pr sz_pr) off_vp (bvadd off_vp sz_vp)))
  ; Exact non-wrapping total sum (556,282,880 B < 2^31)
  (not (= total (_ bv556282880 64)))))
(check-sat) ; expected: unsat
(pop)

; 4. Non-alias enforcement proof: under verify_zero_overlap(), aliasing dspark_base_logits
;    at [0, 41369600) with idx_scores_u16 at [0, 134217728) is strictly rejected (unsat)!
(push)
(declare-const sc_off (_ BitVec 64))
(define-fun end_bl () (_ BitVec 64) (_ bv41369600 64))
(define-fun end_sc () (_ BitVec 64) (bvadd sc_off (_ bv134217728 64)))
; Assume verify_zero_overlap() holds (disjointness of [0, end_bl) and [sc_off, end_sc))
(assert (or (bvule end_bl sc_off) (bvule end_sc (_ bv0 64))))
; Prove that aliasing (sc_off == 0) is impossible!
(assert (= sc_off (_ bv0 64)))
(check-sat) ; expected: unsat
(pop)

; 5. ordered_u16 bijection & pairwise strict monotonicity over ALL finite IEEE FP16 bit patterns
;    (with -0.0h normalized to +0.0h, -INF 0xFC00 -> 0x0000 below -65504.0h 0xFBFF -> 0x0400)
(push)
(declare-const h (_ BitVec 16))
; Finite non-negative (0x0000..0x7BFF) or finite negative non-zero (0x8001..0xFBFF)
(define-fun is_fin_pos () Bool (bvule h #x7BFF))
(define-fun is_fin_neg () Bool (and (bvuge h #x8001) (bvule h #xFBFF)))
(assert (or is_fin_pos is_fin_neg))
(define-fun enc ((x (_ BitVec 16))) (_ BitVec 16)
  (ite (not (= (bvand x #x8000) #x0000)) (bvnot x) (bvxor x #x8000)))
(define-fun dec ((k (_ BitVec 16))) (_ BitVec 16)
  (ite (not (= (bvand k #x8000) #x0000)) (bvxor k #x8000) (bvnot k)))
(define-fun k () (_ BitVec 16) (enc h))
(assert (or
  (not (= (dec k) h))
  (bvult k #x0400)   ; strictly above -INF/NaN sentinel 0x0000
  (bvugt k #xFBFF))) ; bounded by +65504.0h
(check-sat) ; expected: unsat
(pop)

; 5b. Explicit pairwise strict monotonicity over ALL distinct finite IEEE FP16 pairs (h1, h2),
;     including subnormals and -0.0h (0x8000) normalized to +0.0h (0x0000):
;       f16_lt(h1, h2) => bvult(enc(norm(h1)), enc(norm(h2)))
(push)
(declare-const h1 (_ BitVec 16))
(declare-const h2 (_ BitVec 16))
(define-fun is_fin ((x (_ BitVec 16))) Bool
  (or (bvule x #x7BFF) (and (bvuge x #x8000) (bvule x #xFBFF))))
(define-fun norm_zero ((x (_ BitVec 16))) (_ BitVec 16)
  (ite (= x #x8000) #x0000 x))
(define-fun enc ((x (_ BitVec 16))) (_ BitVec 16)
  (let ((n (norm_zero x)))
    (ite (not (= (bvand n #x8000) #x0000)) (bvnot n) (bvxor n #x8000))))
(define-fun f16_lt ((a (_ BitVec 16)) (b (_ BitVec 16))) Bool
  (let ((na (norm_zero a))
        (nb (norm_zero b)))
    (let ((sa (not (= (bvand na #x8000) #x0000)))
          (sb (not (= (bvand nb #x8000) #x0000))))
      (ite (and sa (not sb)) true
      (ite (and (not sa) sb) false
      (ite (not sa) (bvult na nb) (bvugt na nb)))))))
(assert (is_fin h1))
(assert (is_fin h2))
(assert (f16_lt h1 h2))
(assert (not (bvult (enc h1) (enc h2))))
(check-sat) ; expected: unsat
(pop)

; 6. Set 24b (> 2 GiB) uint64 offset arithmetic safety (no 32-bit truncation up to 4 GiB)
(push)
(declare-const slab_off (_ BitVec 64))
(declare-const sz (_ BitVec 64))
(assert (bvule slab_off (_ bv4294967296 64))) ; 4 GiB
(assert (bvule sz (_ bv2684354560 64)))       ; 2.5 GiB
(assert (= (bvand slab_off #x00000000000000FF) (_ bv0 64)))
(define-fun align_sz () (_ BitVec 64) (bvand (bvadd sz (_ bv255 64)) #xFFFFFFFFFFFFFF00))
(define-fun end_off () (_ BitVec 64) (bvadd slab_off align_sz))
(assert (or
  (bvult end_off slab_off)
  (not (= (bvand end_off #x00000000000000FF) (_ bv0 64)))))
(check-sat) ; expected: unsat
(pop)
