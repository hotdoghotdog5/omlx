; Z3 QF_BV Proof 06: Option 3B Bit-Packing, Lazy POT Slab Decomposition, Inline RoPE, & Lossless CED Non-Underflow
; Mirrors:
;   - v41_metal41_abi_opt3b_v3.h: B2SparseRowEntry::esc_off_cnt = (cnt << 24) | i0
;   - v41_metal41_abi_opt3b_v3.h: P3MoeDispatchArgs::c4_exp_base = w13 | (w2 << 8) | (topk << 16) | (flags_ext << 24)
;   - v41_metal41_abi_opt3b_v3.h: BatchedV41StatePool kv_slab_shift=17 (131,072 pg) & idx_slab_shift=17 (131,072 pg)
;   - v41_metal41_abi_opt3b_v3.h: V41InlineRopeParams uint32 position index up to 4,194,303 (4M - 1)
;   - Lossless CED exact_wedge: active_start(L, l) = L - (128 + (39 - l) * 127) unsigned non-underflow
(set-logic QF_BV)

; 1. 14S2 B2SparseRowEntry esc_off_cnt = (cnt << 24) | i0 lossless 32-bit packing/unpacking
;    For ALL cnt <= 255 and i0 < 2^24 (16,777,216):
;    zero bit overlap, zero 32-bit overflow, exact roundtrip!
(push)
(declare-const cnt (_ BitVec 32))
(declare-const i0  (_ BitVec 32))
(assert (bvule cnt (_ bv255 32)))
(assert (bvult i0  (_ bv16777216 32)))
(define-fun hi_bits () (_ BitVec 32) (bvshl cnt (_ bv24 32)))
(define-fun packed  () (_ BitVec 32) (bvor hi_bits i0))
(define-fun dec_cnt () (_ BitVec 32) (bvlshr packed (_ bv24 32)))
(define-fun dec_i0  () (_ BitVec 32) (bvand packed #x00FFFFFF))
(assert (or
  (not (= (bvand hi_bits i0) (_ bv0 32)))
  (not (= packed (bvadd hi_bits i0)))
  (not (= dec_cnt cnt))
  (not (= dec_i0 i0))))
(check-sat) ; expected: unsat
(pop)

; 2. P3MoeDispatchArgs c4_exp_base = w13 | (w2 << 8) | (topk << 16) | (flags_ext << 24)
;    Lossless roundtrip across all 8-bit fields + fallback semantics (w2==0 => w13, topk==0 => 6)
(push)
(declare-const w13       (_ BitVec 8))
(declare-const w2        (_ BitVec 8))
(declare-const topk      (_ BitVec 8))
(declare-const flags_ext (_ BitVec 8))
(define-fun w13_32   () (_ BitVec 32) ((_ zero_extend 24) w13))
(define-fun w2_32    () (_ BitVec 32) ((_ zero_extend 24) w2))
(define-fun topk_32  () (_ BitVec 32) ((_ zero_extend 24) topk))
(define-fun flags_32 () (_ BitVec 32) ((_ zero_extend 24) flags_ext))
(define-fun packed () (_ BitVec 32)
  (bvor w13_32
  (bvor (bvshl w2_32    (_ bv8 32))
  (bvor (bvshl topk_32  (_ bv16 32))
        (bvshl flags_32 (_ bv24 32))))))
(define-fun dec_w13   () (_ BitVec 32) (bvand packed #x000000FF))
(define-fun dec_w2    () (_ BitVec 32) (bvand (bvlshr packed (_ bv8 32)) #x000000FF))
(define-fun dec_topk  () (_ BitVec 32) (bvand (bvlshr packed (_ bv16 32)) #x000000FF))
(define-fun dec_flags () (_ BitVec 32) (bvlshr packed (_ bv24 32)))
(define-fun eff_w2    () (_ BitVec 32) (ite (not (= dec_w2 (_ bv0 32))) dec_w2 dec_w13))
(define-fun eff_topk  () (_ BitVec 32) (ite (not (= dec_topk (_ bv0 32))) dec_topk (_ bv6 32)))
(assert (or
  (not (= dec_w13   w13_32))
  (not (= dec_w2    w2_32))
  (not (= dec_topk  topk_32))
  (not (= dec_flags flags_32))
  (and (= w2 #x00) (not (= eff_w2 w13_32)))
  (and (not (= w2 #x00)) (not (= eff_w2 w2_32)))
  (and (= topk #x00) (not (= eff_topk (_ bv6 32))))
  (and (not (= topk #x00)) (not (= eff_topk topk_32)))))
(check-sat) ; expected: unsat
(pop)

; 3. Design B KV slab decomposition: kv_slab_shift = 17 (mask = 0x1FFFF), page_id < 655,360 (5 slabs)
;    Verify slab < 5, local < 131,072, exact 32-bit reconstruction without overflow, and 64-bit byte offset <= 4.50 GiB
(push)
(declare-const page_id (_ BitVec 32))
(declare-const row     (_ BitVec 64))
(assert (bvult page_id (_ bv655360 32)))
(assert (bvult row     (_ bv128 64)))
(define-fun kv_slab  () (_ BitVec 32) (bvlshr page_id (_ bv17 32)))
(define-fun kv_local () (_ BitVec 32) (bvand  page_id #x0001FFFF))
(define-fun recon_or () (_ BitVec 32) (bvor (bvshl kv_slab (_ bv17 32)) kv_local))
(define-fun recon_ar () (_ BitVec 32) (bvadd (bvmul kv_slab (_ bv131072 32)) kv_local))
(define-fun loc64    () (_ BitVec 64) ((_ zero_extend 32) kv_local))
(define-fun kv_off   () (_ BitVec 64)
  (bvmul (bvadd (bvmul loc64 (_ bv128 64)) row) (_ bv288 64)))
(assert (or
  (bvuge kv_slab  (_ bv5 32))
  (bvuge kv_local (_ bv131072 32))
  (not (= recon_or page_id))
  (not (= recon_ar page_id))
  (bvult kv_off loc64)
  (bvugt (bvadd kv_off (_ bv288 64)) (_ bv4831838208 64))))
(check-sat) ; expected: unsat
(pop)

; 4. Design B Idx slab decomposition: idx_slab_shift = 17 (mask = 0x1FFFF), page_id < 655,360 (<= 5 slabs)
;    Verify slab < 5 (fits idx_page_slab_ptrs[4] + hi[4]), local < 131,072, exact 32-bit reconstruction, byte offset <= 1.0625 GiB
(push)
(declare-const page_id (_ BitVec 32))
(declare-const row     (_ BitVec 64))
(assert (bvult page_id (_ bv655360 32)))
(assert (bvult row     (_ bv128 64)))
(define-fun idx_slab  () (_ BitVec 32) (bvlshr page_id (_ bv17 32)))
(define-fun idx_local () (_ BitVec 32) (bvand  page_id #x0001FFFF))
(define-fun recon_or  () (_ BitVec 32) (bvor (bvshl idx_slab (_ bv17 32)) idx_local))
(define-fun recon_ar  () (_ BitVec 32) (bvadd (bvmul idx_slab (_ bv131072 32)) idx_local))
(define-fun loc64     () (_ BitVec 64) ((_ zero_extend 32) idx_local))
(define-fun idx_off   () (_ BitVec 64)
  (bvmul (bvadd (bvmul loc64 (_ bv128 64)) row) (_ bv68 64)))
(assert (or
  (bvuge idx_slab  (_ bv5 32))
  (bvuge idx_local (_ bv131072 32))
  (not (= recon_or page_id))
  (not (= recon_ar page_id))
  (bvult idx_off loc64)
  (bvugt (bvadd idx_off (_ bv68 64)) (_ bv1140850688 64))))
(check-sat) ; expected: unsat
(pop)

; 5. V41InlineRopeParams uint32 position index up to 4,194,303 (4M - 1) without overflow
;    Computes inline sincos(float(pos + depth) * inv_freq[pair]) (0 B dynamic RoPE table!):
;    proves eff_pos = pos + depth never wraps uint32, stays < 2^24 (16,777,216) for 100% exact
;    IEEE-754 FP32 integer representation, and pair * 4 + 4 <= 128 B inside inv_freq[32]!
(push)
(declare-const pos   (_ BitVec 32))
(declare-const depth (_ BitVec 32))
(declare-const pair  (_ BitVec 32))
(assert (bvule pos   (_ bv4194303 32)))
(assert (bvult depth (_ bv64 32)))
(assert (bvult pair  (_ bv32 32)))
(define-fun eff_pos       () (_ BitVec 32) (bvadd pos depth))
(define-fun inv_freq_boff () (_ BitVec 32) (bvmul pair (_ bv4 32)))
(assert (or
  (bvult eff_pos pos)
  (bvuge eff_pos (_ bv16777216 32))
  (bvugt (bvadd inv_freq_boff (_ bv4 32)) (_ bv128 32))))
(check-sat) ; expected: unsat
(pop)

; 6. Lossless CED exact_wedge unsigned 32-bit non-underflow:
;    For ALL L >= 2,541 and l in [20..39]:
;      cone(l) = 128 + (39 - l) * 127 in [128..2541],
;      active_start(L, l) = L - cone(l) NEVER underflows,
;      L - active_start(L, l) >= 128, and
;      for l < 39, active_start(L, l) + 127 == active_start(L, l + 1)!
(push)
(declare-const L (_ BitVec 32))
(declare-const l (_ BitVec 32))
(assert (bvuge L (_ bv2541 32)))
(assert (bvuge l (_ bv20 32)))
(assert (bvule l (_ bv39 32)))
(define-fun cone () (_ BitVec 32)
  (bvadd (_ bv128 32) (bvmul (bvsub (_ bv39 32) l) (_ bv127 32))))
(define-fun active_start () (_ BitVec 32) (bvsub L cone))
(define-fun cone_next () (_ BitVec 32)
  (bvadd (_ bv128 32) (bvmul (bvsub (_ bv39 32) (bvadd l (_ bv1 32))) (_ bv127 32))))
(define-fun active_start_next () (_ BitVec 32) (bvsub L cone_next))
(assert (or
  (bvult cone (_ bv128 32))
  (bvugt cone (_ bv2541 32))
  (bvugt cone L)
  (bvugt active_start L)
  (not (= (bvadd active_start cone) L))
  (bvult (bvsub L active_start) (_ bv128 32))
  (and (bvult l (_ bv39 32))
       (or (bvult (bvadd active_start (_ bv127 32)) active_start)
           (not (= (bvadd active_start (_ bv127 32)) active_start_next))))))
(check-sat) ; expected: unsat
(pop)

; 7. Lossless CED exact_wedge unsigned 64-bit non-underflow & layer-step exactness (host uint64_t counters)
(push)
(declare-const L (_ BitVec 64))
(declare-const l (_ BitVec 64))
(assert (bvuge L (_ bv2541 64)))
(assert (bvuge l (_ bv20 64)))
(assert (bvule l (_ bv39 64)))
(define-fun cone () (_ BitVec 64)
  (bvadd (_ bv128 64) (bvmul (bvsub (_ bv39 64) l) (_ bv127 64))))
(define-fun active_start () (_ BitVec 64) (bvsub L cone))
(define-fun cone_next () (_ BitVec 64)
  (bvadd (_ bv128 64) (bvmul (bvsub (_ bv39 64) (bvadd l (_ bv1 64))) (_ bv127 64))))
(define-fun active_start_next () (_ BitVec 64) (bvsub L cone_next))
(assert (or
  (bvult cone (_ bv128 64))
  (bvugt cone (_ bv2541 64))
  (bvugt cone L)
  (bvugt active_start L)
  (not (= (bvadd active_start cone) L))
  (bvult (bvsub L active_start) (_ bv128 64))
  (and (bvult l (_ bv39 64))
       (or (bvult (bvadd active_start (_ bv127 64)) active_start)
           (not (= (bvadd active_start (_ bv127 64)) active_start_next))))))
(check-sat) ; expected: unsat
(pop)

; 8. NP-7 C1 (Way 1A width <= 4096) & C3 (dual engram_hist commit skip on skip_kv_update)
(push)
(declare-const skip_kv Bool)
(declare-const m_width (_ BitVec 32))
(declare-const gpu_commit Bool)
(declare-const host_commit Bool)
(declare-const step_ok Bool)
(assert (= step_ok (or (not skip_kv) (bvule m_width (_ bv4096 32)))))
(assert (= gpu_commit (and (not skip_kv) step_ok)))
(assert (= host_commit (and (not skip_kv) step_ok)))
(assert skip_kv)
(assert (or
  (and step_ok (bvugt m_width (_ bv4096 32)))
  gpu_commit
  host_commit))
(check-sat) ; expected: unsat
(pop)

; 9. NP-7 C5 (FlowPrefill fail-closed on fork/preempt/export when layered_dirty || cursor != 0)
(push)
(declare-const layered_dirty Bool)
(declare-const layer_cursor (_ BitVec 8))
(declare-const allow_slot_op Bool)
(assert (= allow_slot_op (and (not layered_dirty) (= layer_cursor (_ bv0 8)))))
(assert (and allow_slot_op (or layered_dirty (not (= layer_cursor (_ bv0 8))))))
(check-sat) ; expected: unsat
(pop)

; 10. NP-7 RT1-D2-19 (p4 loadfirst strictly whitelisted to {wq_b=1, sh_w2=5} at M >= 4096)
(push)
(declare-const op_id (_ BitVec 8))
(declare-const m_rows (_ BitVec 32))
(declare-const use_lf Bool)
(assert (bvule op_id (_ bv6 8)))
(assert (= use_lf (and (bvuge m_rows (_ bv4096 32))
                       (or (= op_id (_ bv1 8)) (= op_id (_ bv5 8))))))
(assert (and use_lf
             (or (bvult m_rows (_ bv4096 32))
                 (= op_id (_ bv0 8))
                 (= op_id (_ bv2 8))
                 (= op_id (_ bv3 8))
                 (= op_id (_ bv4 8))
                 (= op_id (_ bv6 8)))))
(check-sat) ; expected: unsat
(pop)

; 11. NP-7 RT1-D2-17 / v25: Exact M=8192 Phase-18 drop (512 MiB - 20 MiB = 492 MiB) & split-E E_cpu in [6..8]
(push)
(declare-const m_val (_ BitVec 32))
(declare-const e_cpu (_ BitVec 32))
(assert (bvuge m_val (_ bv4096 32)))
(assert (= e_cpu (ite (bvuge m_val (_ bv8192 32)) (_ bv8 32) (_ bv6 32))))
(assert (or
  (bvult e_cpu (_ bv6 32))
  (bvugt e_cpu (_ bv8 32))
  (not (= (bvsub (_ bv536870912 64) (_ bv20971520 64)) (_ bv515899392 64)))))(check-sat) ; expected: unsat
(pop)

; 8. UP3-P3 Clamped Lossless CED exact_wedge for ALL L >= 2 (32-bit) + L39 M_q = 1 + emit_row = 0:
;    - active_start = ite(L > cone, L - cone, 0) never underflows
;    - active_start < L and L - active_start >= min(L, 128)
;    - m_kv(39) = min(L, 128), m_q(39) = 1, emit_row = 0 < m_q(39) <= m_kv(39)
;    - for l < 39, active_start(L, l) + 127 >= active_start(L, l) and >= active_start_next
(push)
(declare-const L (_ BitVec 32))
(declare-const l (_ BitVec 32))
(assert (bvuge L (_ bv2 32)))
(assert (bvuge l (_ bv20 32)))
(assert (bvule l (_ bv39 32)))
(define-fun cone () (_ BitVec 32)
  (bvadd (_ bv128 32) (bvmul (bvsub (_ bv39 32) l) (_ bv127 32))))
(define-fun active_start () (_ BitVec 32)
  (ite (bvugt L cone) (bvsub L cone) (_ bv0 32)))
(define-fun cone_next () (_ BitVec 32)
  (bvadd (_ bv128 32) (bvmul (bvsub (_ bv39 32) (bvadd l (_ bv1 32))) (_ bv127 32))))
(define-fun active_start_next () (_ BitVec 32)
  (ite (bvugt L cone_next) (bvsub L cone_next) (_ bv0 32)))
(define-fun min_L_128 () (_ BitVec 32)
  (ite (bvult L (_ bv128 32)) L (_ bv128 32)))
(define-fun m_kv_39 () (_ BitVec 32)
  (bvsub L (ite (bvugt L (_ bv128 32)) (bvsub L (_ bv128 32)) (_ bv0 32))))
(define-fun m_q_39 () (_ BitVec 32) (_ bv1 32))
(define-fun emit_row () (_ BitVec 32) (_ bv0 32))
(assert (or
  (bvuge active_start L)
  (bvult (bvsub L active_start) min_L_128)
  (not (= m_kv_39 min_L_128))
  (bvuge emit_row m_q_39)
  (bvugt m_q_39 m_kv_39)
  (and (bvult l (_ bv39 32))
       (or (bvult (bvadd active_start (_ bv127 32)) active_start)
           (bvult (bvadd active_start (_ bv127 32)) active_start_next)))))
(check-sat) ; expected: unsat
(pop)

; 8b. Same clamped L >= 2 invariant in 64-bit unsigned host arithmetic
(push)
(declare-const L (_ BitVec 64))
(declare-const l (_ BitVec 64))
(assert (bvuge L (_ bv2 64)))
(assert (bvuge l (_ bv20 64)))
(assert (bvule l (_ bv39 64)))
(define-fun cone () (_ BitVec 64)
  (bvadd (_ bv128 64) (bvmul (bvsub (_ bv39 64) l) (_ bv127 64))))
(define-fun active_start () (_ BitVec 64)
  (ite (bvugt L cone) (bvsub L cone) (_ bv0 64)))
(define-fun cone_next () (_ BitVec 64)
  (bvadd (_ bv128 64) (bvmul (bvsub (_ bv39 64) (bvadd l (_ bv1 64))) (_ bv127 64))))
(define-fun active_start_next () (_ BitVec 64)
  (ite (bvugt L cone_next) (bvsub L cone_next) (_ bv0 64)))
(define-fun min_L_128 () (_ BitVec 64)
  (ite (bvult L (_ bv128 64)) L (_ bv128 64)))
(define-fun m_kv_39 () (_ BitVec 64)
  (bvsub L (ite (bvugt L (_ bv128 64)) (bvsub L (_ bv128 64)) (_ bv0 64))))
(assert (or
  (bvuge active_start L)
  (bvult (bvsub L active_start) min_L_128)
  (not (= m_kv_39 min_L_128))
  (and (bvult l (_ bv39 64))
       (or (bvult (bvadd active_start (_ bv127 64)) active_start)
           (bvult (bvadd active_start (_ bv127 64)) active_start_next)))))
(check-sat) ; expected: unsat
(pop)

; 9. UP3-P3 P3 kP3FlagForceNaxNoMr4 (= 8u) disjointness + L39.W2 c4_exp_base_w2 (= 120u) pack/unpack roundtrip
(push)
(define-fun kP3FlagAddSharedOut () (_ BitVec 32) (_ bv1 32))
(define-fun kP3FlagB2SparseDir  () (_ BitVec 32) (_ bv2 32))
(define-fun kP3FlagDirectM16    () (_ BitVec 32) (_ bv4 32))
(define-fun kP3FlagForceNaxNoMr4 () (_ BitVec 32) (_ bv8 32))
(declare-const b13 (_ BitVec 32))
(declare-const tk  (_ BitVec 32))
(declare-const ext (_ BitVec 32))
(assert (bvule b13 (_ bv255 32)))
(assert (bvule tk  (_ bv255 32)))
(assert (bvule ext (_ bv255 32)))
(define-fun b2_l39 () (_ BitVec 32) (_ bv120 32))
(define-fun packed () (_ BitVec 32)
  (bvor b13 (bvor (bvshl b2_l39 (_ bv8 32)) (bvor (bvshl tk (_ bv16 32)) (bvshl ext (_ bv24 32))))))
(define-fun unpacked_w13 () (_ BitVec 32) (bvand packed (_ bv255 32)))
(define-fun unpacked_w2  () (_ BitVec 32) (bvand (bvlshr packed (_ bv8 32)) (_ bv255 32)))
(define-fun unpacked_tk  () (_ BitVec 32) (bvand (bvlshr packed (_ bv16 32)) (_ bv255 32)))
(assert (or
  (not (= (bvand kP3FlagForceNaxNoMr4 (bvor kP3FlagAddSharedOut (bvor kP3FlagB2SparseDir kP3FlagDirectM16))) (_ bv0 32)))
  (not (= unpacked_w13 b13))
  (not (= unpacked_w2 b2_l39))
  (not (= unpacked_tk tk))))
(check-sat) ; expected: unsat
(pop)
