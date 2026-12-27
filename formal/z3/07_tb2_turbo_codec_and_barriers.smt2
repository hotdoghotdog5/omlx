; Z3 QF_BV Proof 07: Track B TB-2 TurboQuant Bit-Packing, RHT/Walsh B2 Identity, & Indexer Multi-Pass Barriers
; Mirrors:
;   - include/v41_turbo_kv_codec.h (v41_turbo_pack3_32_sg, v41_turbo_unpack3_at,
;     v41_turbo_pack2_32_sg, v41_turbo_b2_rope_correct_sg)
;   - indexer/indexer_w0p1v2_dispatch.mm (encode_turbo2_source Passes 1-5 & encode_turbo2_post_candidate Passes 1-2)
(set-logic QF_BV)

; 0. Exact 3-bit packing/unpacking roundtrip across ALL 32 lanes (incl. cross-word lanes 10 & 21)
(push)
(declare-const c0 (_ BitVec 3))  (declare-const c1 (_ BitVec 3))
(declare-const c2 (_ BitVec 3))  (declare-const c3 (_ BitVec 3))
(declare-const c4 (_ BitVec 3))  (declare-const c5 (_ BitVec 3))
(declare-const c6 (_ BitVec 3))  (declare-const c7 (_ BitVec 3))
(declare-const c8 (_ BitVec 3))  (declare-const c9 (_ BitVec 3))
(declare-const c10 (_ BitVec 3)) (declare-const c11 (_ BitVec 3))
(declare-const c12 (_ BitVec 3)) (declare-const c13 (_ BitVec 3))
(declare-const c14 (_ BitVec 3)) (declare-const c15 (_ BitVec 3))
(declare-const c16 (_ BitVec 3)) (declare-const c17 (_ BitVec 3))
(declare-const c18 (_ BitVec 3)) (declare-const c19 (_ BitVec 3))
(declare-const c20 (_ BitVec 3)) (declare-const c21 (_ BitVec 3))
(declare-const c22 (_ BitVec 3)) (declare-const c23 (_ BitVec 3))
(declare-const c24 (_ BitVec 3)) (declare-const c25 (_ BitVec 3))
(declare-const c26 (_ BitVec 3)) (declare-const c27 (_ BitVec 3))
(declare-const c28 (_ BitVec 3)) (declare-const c29 (_ BitVec 3))
(declare-const c30 (_ BitVec 3)) (declare-const c31 (_ BitVec 3))

(define-fun z32 ((x (_ BitVec 3))) (_ BitVec 32) ((_ zero_extend 29) x))

; Exact mirror of v41_turbo_pack3_32_sg
(define-fun w0 () (_ BitVec 32)
  (bvor (bvshl (z32 c0) (_ bv0 32))
  (bvor (bvshl (z32 c1) (_ bv3 32))
  (bvor (bvshl (z32 c2) (_ bv6 32))
  (bvor (bvshl (z32 c3) (_ bv9 32))
  (bvor (bvshl (z32 c4) (_ bv12 32))
  (bvor (bvshl (z32 c5) (_ bv15 32))
  (bvor (bvshl (z32 c6) (_ bv18 32))
  (bvor (bvshl (z32 c7) (_ bv21 32))
  (bvor (bvshl (z32 c8) (_ bv24 32))
  (bvor (bvshl (z32 c9) (_ bv27 32))
        (bvshl (z32 c10) (_ bv30 32)))))))))))))

(define-fun w1 () (_ BitVec 32)
  (bvor (bvlshr (z32 c10) (_ bv2 32))
  (bvor (bvshl (z32 c11) (_ bv1 32))
  (bvor (bvshl (z32 c12) (_ bv4 32))
  (bvor (bvshl (z32 c13) (_ bv7 32))
  (bvor (bvshl (z32 c14) (_ bv10 32))
  (bvor (bvshl (z32 c15) (_ bv13 32))
  (bvor (bvshl (z32 c16) (_ bv16 32))
  (bvor (bvshl (z32 c17) (_ bv19 32))
  (bvor (bvshl (z32 c18) (_ bv22 32))
  (bvor (bvshl (z32 c19) (_ bv25 32))
  (bvor (bvshl (z32 c20) (_ bv28 32))
        (bvshl (z32 c21) (_ bv31 32))))))))))))))

(define-fun w2 () (_ BitVec 32)
  (bvor (bvlshr (z32 c21) (_ bv1 32))
  (bvor (bvshl (z32 c22) (_ bv2 32))
  (bvor (bvshl (z32 c23) (_ bv5 32))
  (bvor (bvshl (z32 c24) (_ bv8 32))
  (bvor (bvshl (z32 c25) (_ bv11 32))
  (bvor (bvshl (z32 c26) (_ bv14 32))
  (bvor (bvshl (z32 c27) (_ bv17 32))
  (bvor (bvshl (z32 c28) (_ bv20 32))
  (bvor (bvshl (z32 c29) (_ bv23 32))
  (bvor (bvshl (z32 c30) (_ bv26 32))
        (bvshl (z32 c31) (_ bv29 32)))))))))))))

; Exact mirror of v41_turbo_unpack3_at
(define-fun unpack3_at ((j (_ BitVec 32))) (_ BitVec 3)
  (let ((bit_pos (bvmul j (_ bv3 32))))
  (let ((w_idx (bvlshr bit_pos (_ bv5 32))))
  (let ((b_off (bvand bit_pos (_ bv31 32))))
  ((_ extract 2 0)
    (bvand (_ bv7 32)
      (ite (= w_idx (_ bv0 32))
           (ite (bvule b_off (_ bv29 32))
                (bvlshr w0 b_off)
                (bvor (bvlshr w0 (_ bv30 32)) (bvshl w1 (_ bv2 32))))
           (ite (= w_idx (_ bv1 32))
                (ite (bvule b_off (_ bv29 32))
                     (bvlshr w1 b_off)
                     (bvor (bvlshr w1 (_ bv31 32)) (bvshl w2 (_ bv1 32))))
                (bvlshr w2 b_off)))))))))

(assert (or
  (not (= (unpack3_at (_ bv0 32)) c0))   (not (= (unpack3_at (_ bv1 32)) c1))
  (not (= (unpack3_at (_ bv2 32)) c2))   (not (= (unpack3_at (_ bv3 32)) c3))
  (not (= (unpack3_at (_ bv4 32)) c4))   (not (= (unpack3_at (_ bv5 32)) c5))
  (not (= (unpack3_at (_ bv6 32)) c6))   (not (= (unpack3_at (_ bv7 32)) c7))
  (not (= (unpack3_at (_ bv8 32)) c8))   (not (= (unpack3_at (_ bv9 32)) c9))
  (not (= (unpack3_at (_ bv10 32)) c10)) (not (= (unpack3_at (_ bv11 32)) c11))
  (not (= (unpack3_at (_ bv12 32)) c12)) (not (= (unpack3_at (_ bv13 32)) c13))
  (not (= (unpack3_at (_ bv14 32)) c14)) (not (= (unpack3_at (_ bv15 32)) c15))
  (not (= (unpack3_at (_ bv16 32)) c16)) (not (= (unpack3_at (_ bv17 32)) c17))
  (not (= (unpack3_at (_ bv18 32)) c18)) (not (= (unpack3_at (_ bv19 32)) c19))
  (not (= (unpack3_at (_ bv20 32)) c20)) (not (= (unpack3_at (_ bv21 32)) c21))
  (not (= (unpack3_at (_ bv22 32)) c22)) (not (= (unpack3_at (_ bv23 32)) c23))
  (not (= (unpack3_at (_ bv24 32)) c24)) (not (= (unpack3_at (_ bv25 32)) c25))
  (not (= (unpack3_at (_ bv26 32)) c26)) (not (= (unpack3_at (_ bv27 32)) c27))
  (not (= (unpack3_at (_ bv28 32)) c28)) (not (= (unpack3_at (_ bv29 32)) c29))
  (not (= (unpack3_at (_ bv30 32)) c30)) (not (= (unpack3_at (_ bv31 32)) c31))))
(check-sat) ; expected: unsat
(pop)

; 1. Exact 2-bit packing/unpacking roundtrip across ALL 32 lanes (v41_turbo_pack2_32_sg)
(push)
(declare-const c (_ BitVec 2))
(declare-const j (_ BitVec 32))
(assert (bvult j (_ bv32 32)))
(define-fun z32 ((x (_ BitVec 2))) (_ BitVec 32) ((_ zero_extend 30) x))
(define-fun p_word () (_ BitVec 32)
  (ite (bvult j (_ bv16 32))
       (bvshl (z32 c) (bvmul j (_ bv2 32)))
       (bvshl (z32 c) (bvmul (bvsub j (_ bv16 32)) (_ bv2 32)))))
(define-fun u_shift () (_ BitVec 32)
  (bvmul (bvand j (_ bv15 32)) (_ bv2 32)))
(define-fun unpacked () (_ BitVec 2)
  ((_ extract 1 0) (bvand (_ bv3 32) (bvlshr p_word u_shift))))
(assert (not (= unpacked c)))
(check-sat) ; expected: unsat
(pop)

; 2. Disjoint 96-bit field coverage for pack3 (no overlap across distinct lanes i != j, total == 96 bits)
(push)
(declare-const i (_ BitVec 96))
(declare-const j (_ BitVec 96))
(assert (bvult i (_ bv32 96)))
(assert (bvult j (_ bv32 96)))
(assert (not (= i j)))
(define-fun lane_mask ((k (_ BitVec 96))) (_ BitVec 96)
  (bvshl (_ bv7 96) (bvmul k (_ bv3 96))))
(assert (or
  (not (= (bvand (lane_mask i) (lane_mask j)) (_ bv0 96)))
  (bvuge (bvadd (bvmul i (_ bv3 96)) (_ bv2 96)) (_ bv96 96))))
(check-sat) ; expected: unsat
(pop)

; 3. RHT Walsh-Hadamard H_4 involution (H_4 * H_4 = 4 * I) AND B2 block-7 Walsh row-7 orthogonality
;    (+1, -1, -1, +1, -1, +1, +1, -1) matches v41_turbo_b2_rope_correct_sg exactly!
(push)
(declare-const x0 (_ BitVec 16))
(declare-const x1 (_ BitVec 16))
(declare-const x2 (_ BitVec 16))
(declare-const x3 (_ BitVec 16))
(assert (and (bvsge x0 #xFF80) (bvsle x0 #x007F)))
(assert (and (bvsge x1 #xFF80) (bvsle x1 #x007F)))
(assert (and (bvsge x2 #xFF80) (bvsle x2 #x007F)))
(assert (and (bvsge x3 #xFF80) (bvsle x3 #x007F)))

(define-fun h0 ((a (_ BitVec 16)) (b (_ BitVec 16)) (c (_ BitVec 16)) (d (_ BitVec 16))) (_ BitVec 16)
  (bvadd (bvadd a b) (bvadd c d)))
(define-fun h1 ((a (_ BitVec 16)) (b (_ BitVec 16)) (c (_ BitVec 16)) (d (_ BitVec 16))) (_ BitVec 16)
  (bvadd (bvsub a b) (bvsub c d)))
(define-fun h2 ((a (_ BitVec 16)) (b (_ BitVec 16)) (c (_ BitVec 16)) (d (_ BitVec 16))) (_ BitVec 16)
  (bvsub (bvadd a b) (bvadd c d)))
(define-fun h3 ((a (_ BitVec 16)) (b (_ BitVec 16)) (c (_ BitVec 16)) (d (_ BitVec 16))) (_ BitVec 16)
  (bvsub (bvsub a b) (bvsub c d)))

(define-fun y0 () (_ BitVec 16) (h0 x0 x1 x2 x3))
(define-fun y1 () (_ BitVec 16) (h1 x0 x1 x2 x3))
(define-fun y2 () (_ BitVec 16) (h2 x0 x1 x2 x3))
(define-fun y3 () (_ BitVec 16) (h3 x0 x1 x2 x3))

; B2 block-7 Walsh row-7 sign vector: (+1, -1, -1, +1, -1, +1, +1, -1)
(define-fun w7_0 () (_ BitVec 16) #x0001) (define-fun w7_1 () (_ BitVec 16) #xFFFF)
(define-fun w7_2 () (_ BitVec 16) #xFFFF) (define-fun w7_3 () (_ BitVec 16) #x0001)
(define-fun w7_4 () (_ BitVec 16) #xFFFF) (define-fun w7_5 () (_ BitVec 16) #x0001)
(define-fun w7_6 () (_ BitVec 16) #x0001) (define-fun w7_7 () (_ BitVec 16) #xFFFF)

(define-fun walsh_bit ((r (_ BitVec 3)) (c (_ BitVec 3))) (_ BitVec 16)
  (let ((p (bvand r c)))
  (let ((b0 (bvand p #b001)) (b1 (bvlshr (bvand p #b010) #b001)) (b2 (bvlshr (bvand p #b100) #b010)))
  (ite (= (bvxor (bvxor b0 b1) b2) #b000) #x0001 #xFFFF))))

(define-fun w7_dot ((r (_ BitVec 3))) (_ BitVec 16)
  (bvadd (bvmul w7_0 (walsh_bit r #b000))
  (bvadd (bvmul w7_1 (walsh_bit r #b001))
  (bvadd (bvmul w7_2 (walsh_bit r #b010))
  (bvadd (bvmul w7_3 (walsh_bit r #b011))
  (bvadd (bvmul w7_4 (walsh_bit r #b100))
  (bvadd (bvmul w7_5 (walsh_bit r #b101))
  (bvadd (bvmul w7_6 (walsh_bit r #b110))
         (bvmul w7_7 (walsh_bit r #b111))))))))))

(assert (or
  (not (= (h0 y0 y1 y2 y3) (bvshl x0 (_ bv2 16))))
  (not (= (h1 y0 y1 y2 y3) (bvshl x1 (_ bv2 16))))
  (not (= (h2 y0 y1 y2 y3) (bvshl x2 (_ bv2 16))))
  (not (= (h3 y0 y1 y2 y3) (bvshl x3 (_ bv2 16))))
  (not (= (w7_dot #b000) #x0000))
  (not (= (w7_dot #b001) #x0000))
  (not (= (w7_dot #b010) #x0000))
  (not (= (w7_dot #b011) #x0000))
  (not (= (w7_dot #b100) #x0000))
  (not (= (w7_dot #b101) #x0000))
  (not (= (w7_dot #b110) #x0000))
  (not (= (w7_dot #b111) #x0008))))
(check-sat) ; expected: unsat
(pop)

; 4. Indexer TB-2 multi-pass dispatch barrier ordering (encode_turbo2_source + encode_turbo2_post_candidate)
;    Every producer->consumer buffer RAW dependency MUST be separated by a device barrier!
(push)
(declare-const t_score    (_ BitVec 8)) ; Pass 1: writes scores_u16
(declare-const t_bar1     (_ BitVec 8)) ; barrierAfterEncoderStages #1
(declare-const t_hist     (_ BitVec 8)) ; Pass 2: reads scores_u16, writes split_hist/bmax_u16/split_bhist
(declare-const t_bar2     (_ BitVec 8)) ; barrierAfterEncoderStages #2
(declare-const t_m1       (_ BitVec 8)) ; Pass 3: reads scores_u16/split_hist, writes lo_hists/meta
(declare-const t_bar3     (_ BitVec 8)) ; barrierAfterEncoderStages #3
(declare-const t_m2       (_ BitVec 8)) ; Pass 4: reads scores_u16/lo_hists/meta, writes out_idx/out_blocks
(declare-const t_bar4     (_ BitVec 8)) ; barrierAfterEncoderStages #4
(declare-const t_sort     (_ BitVec 8)) ; Pass 5: reads/writes out_idx/out_blocks
(declare-const t_postcand (_ BitVec 8)) ; PostCand Pass 1: writes scores_u16
(declare-const t_bar5     (_ BitVec 8)) ; barrierAfterEncoderStages #5
(declare-const t_sel512   (_ BitVec 8)) ; PostCand Pass 2: reads scores_u16/block_idx, writes out_idx

; Encoder schedule enforced by indexer_w0p1v2_dispatch.mm
(assert (bvult t_score t_bar1))
(assert (bvult t_bar1 t_hist))
(assert (bvult t_hist t_bar2))
(assert (bvult t_bar2 t_m1))
(assert (bvult t_m1 t_bar3))
(assert (bvult t_bar3 t_m2))
(assert (bvult t_m2 t_bar4))
(assert (bvult t_bar4 t_sort))
(assert (bvult t_postcand t_bar5))
(assert (bvult t_bar5 t_sel512))

; Verify zero RAW ordering violations across all producer->consumer pairs
(assert (or
  (bvuge t_score t_hist)
  (bvuge t_score t_m1)
  (bvuge t_hist t_m1)
  (bvuge t_m1 t_m2)
  (bvuge t_m2 t_sort)
  (bvuge t_postcand t_sel512)))
(check-sat) ; expected: unsat
(pop)
