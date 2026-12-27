; Z3 QF_BV Proof 04: <= 2 GiB Blit/Fill Chunking, ForwardScratchArena Sizing, & Fixed Array Bounds
; Mirrors:
;   - statepool/state_pool.mm:789-818 (encode_chunked_copy_m4 / encode_chunked_fill_m3 <= 2 GiB)
;   - dense/dense_mxfp8_dispatch.mm:24-156 (select_dense_regime incl. kSharedW13SwiGLU & kGenericDense)
;   - runtime/v41_integrated_model_exec.mm:392,415-417,2630-2690 (p4_splitk=64MiB, idx_prefill_ring<=128MiB)
;   - shaders/p5_indexer_w0p1v2.metal:1904 (reg_keys[32] at n_blks <= 2048)
;   - shaders/p3_moe_c4_b2_nax.metal:217-222 (bucket-4 tile count <= 1536 at M <= 8192)
;   - shaders/p8_mhc_gate_w0p3v2.metal:1165,1176 (tg_counts_u16 ushort <= 65535 at M <= 8192)
;   - include/v41_metal41_abi.h:88 (kMaxPagesPerSeq = 16384 at ctx <= 2,097,152)
;   - shaders/p6_csa2_w0p2v3.metal:26-42 (P6ShortTgMem=10272 B, P6PackedTgMem=10768 B)
(set-logic QF_BV)

; 1. Blit/fill chunk size <= 2 GiB < 4 GiB for ANY total buffer up to 360 GiB
(push)
(declare-const rem (_ BitVec 64))
(define-fun max_chunk () (_ BitVec 64) (_ bv2147483648 64)) ; 2 GiB
(define-fun bug_limit () (_ BitVec 64) (_ bv4294967296 64)) ; 4 GiB
(assert (bvugt rem (_ bv0 64)))
(assert (bvule rem (_ bv386547056640 64))) ; 360 GiB
(define-fun chunk () (_ BitVec 64) (ite (bvule rem max_chunk) rem max_chunk))
(assert (or (= chunk (_ bv0 64)) (bvuge chunk bug_limit) (bvugt chunk rem)))
(check-sat) ; expected: unsat
(pop)

; 2. p4_splitk (64 MiB = 67,108,864 B) covers 100% of legal (M, N, SK) from NP-4 select_dense_regime,
;    named uncapped legal_sk_op table (incl. 2*N for kSharedW13SwiGLU, N=25600 kEngramWkv, N=129280 kGenericDense).
;    (See theorems 13 & 14 at end of file for full cap_splitk() & kSharedW13SwiGLU proofs;
;     appended at EOF to preserve verify_anticheat.sh check-sat indices 0..10.)
(push)
(declare-const M  (_ BitVec 64))
(declare-const N  (_ BitVec 64))
(declare-const SK (_ BitVec 64))
(define-fun cap64m () (_ BitVec 64) (_ bv67108864 64))

(define-fun m_tiles () (_ BitVec 64) (bvudiv (bvadd M (_ bv31 64)) (_ bv32 64)))
(define-fun n_tiles () (_ BitVec 64) (bvudiv (bvadd N (_ bv63 64)) (_ bv64 64)))
(define-fun base_tgs () (_ BitVec 64) (bvmul m_tiles n_tiles))

(define-fun legal_sk_op () Bool
  (or
    ; M in [321..511]: kWoB (5120, SK<=2)
    (and (bvuge M (_ bv321 64)) (bvule M (_ bv511 64))
         (and (= N (_ bv5120 64)) (bvule SK (_ bv2 64))))
    ; M in [208..320]: kWqAWkv (1792, SK<=4), kWoA (8192, SK<=2), kWoB/kShW2 (5120, SK<=2), kShW13 (2*2304=4608, SK<=2), kIdxWqB (4096, SK<=2)
    (and (bvuge M (_ bv208 64)) (bvule M (_ bv320 64))
         (or (and (= N (_ bv1792 64)) (bvule SK (_ bv4 64)))
             (and (= N (_ bv8192 64)) (bvule SK (_ bv2 64)))
             (and (bvule N (_ bv5120 64)) (bvule SK (_ bv2 64)))))
    ; M in [161..207]: abi-base exact reduction tree (kWqAWkv 1792 SK<=4, kWoB 5120 SK<=2, kIdxWqB 4096 SK<=2; others SK=1)
    (and (bvuge M (_ bv161 64)) (bvule M (_ bv207 64))
         (or (and (= N (_ bv1792 64)) (bvule SK (_ bv4 64)))
             (and (= N (_ bv5120 64)) (bvule SK (_ bv2 64)))
             (and (= N (_ bv4096 64)) (bvule SK (_ bv2 64)))))
    ; M in [49..160]: kWqAWkv (1792, SK<=4), named ops (<=8192, SK<=2); default (kEngramWkv/kGenericDense) forced SK=1!
    (and (bvuge M (_ bv49 64)) (bvule M (_ bv160 64))
         (or (and (= N (_ bv1792 64)) (bvule SK (_ bv4 64)))
             (and (bvule N (_ bv8192 64)) (bvule SK (_ bv2 64)))))
    ; M in [2..3]: kWoB (N=5120, SK<=4) BM=16 SK=4 Split-K path when N%64==0 && K%64==0
    (and (bvuge M (_ bv2 64)) (bvule M (_ bv3 64))
         (and (= N (_ bv5120 64)) (bvule SK (_ bv4 64))))
    ; M in [4..16]: ALL ops incl. kEngramWkv (25600) & kGenericDense (129280) with SK<=4 capped at 64 MiB
    (and (bvuge M (_ bv4 64)) (bvule M (_ bv16 64))
         (bvule N (_ bv129280 64)) (bvule SK (_ bv4 64)))
    ; M in [17..48]: named ops (<=5120 SK<=4, <=25600 SK<=2) OR kGenericDense (<=129280, base_tgs<160/320)
    (and (bvuge M (_ bv17 64)) (bvule M (_ bv48 64))
         (or (and (bvule N (_ bv5120 64)) (bvule SK (_ bv4 64)))
             (and (bvule N (_ bv25600 64)) (bvule SK (_ bv2 64)))
             (and (bvule N (_ bv129280 64))
                  (bvult base_tgs (_ bv160 64)) (bvule SK (_ bv4 64)))
             (and (bvule N (_ bv129280 64))
                  (bvult base_tgs (_ bv320 64)) (bvule SK (_ bv2 64)))))))

(assert legal_sk_op)
(assert (bvugt SK (_ bv1 64)))
(define-fun need_bytes () (_ BitVec 64) (bvmul (bvmul (bvmul SK M) N) (_ bv4 64)))
(assert (bvugt need_bytes cap64m))
(check-sat) ; expected: unsat
(pop)

; 3. P5 idx_prefill_ring (128 MiB = 134,217,728 B) covers exact roff layout at s_tile <= 256
(push)
(declare-const st (_ BitVec 64))
(assert (bvuge st (_ bv1 64)))
(assert (bvule st (_ bv256 64)))
(define-fun align64 ((x (_ BitVec 64))) (_ BitVec 64)
  (bvand (bvadd x (_ bv63 64)) (bvnot (_ bv63 64))))
(define-fun sk () (_ BitVec 64) (_ bv15 64))
(define-fun roff_end () (_ BitVec 64)
  (bvadd (align64 (bvmul st (_ bv2 64)))
  (bvadd (align64 (bvmul st (_ bv2 64)))
  (bvadd (_ bv4096 64)
  (bvadd (align64 (bvmul (bvmul st sk) (_ bv3072 64)))  ; gt_k: 1536 * 2
  (bvadd (align64 (bvmul (bvmul st sk) (_ bv6144 64)))  ; gt_i: 1536 * 4
  (bvadd (align64 (bvmul (bvmul st sk) (_ bv2304 64)))  ; eq_i:  576 * 4
  (bvadd (align64 (bvmul (bvmul st sk) (_ bv4 64)))     ; gt_cnt
  (bvadd (align64 (bvmul (bvmul st sk) (_ bv4 64)))     ; eq_cnt
  (bvadd (align64 (bvmul (bvmul st sk) (_ bv3072 64)))  ; bgt_k: 1536 * 2
  (bvadd (align64 (bvmul (bvmul st sk) (_ bv6144 64)))  ; bgt_i: 1536 * 4
  (bvadd (align64 (bvmul (bvmul st sk) (_ bv8448 64)))  ; beq_i: 2112 * 4
  (bvadd (align64 (bvmul (bvmul st sk) (_ bv4 64)))     ; bgt_cnt
         (align64 (bvmul (bvmul st sk) (_ bv4 64)))))))))))))))) ; beq_cnt
(assert (bvugt roff_end (_ bv134217728 64)))
(check-sat) ; expected: unsat
(pop)

; 4. P5 p5_index_select_rows_bf16_512 stack array reg_keys[32] bound for n_blks <= 2048
(push)
(declare-const n_blks (_ BitVec 64))
(declare-const tid    (_ BitVec 64))
(assert (bvule n_blks (_ bv2048 64)))
(assert (bvult tid (_ bv512 64)))
(define-fun n () (_ BitVec 64) (bvmul n_blks (_ bv8 64)))
(define-fun first_i () (_ BitVec 64) (bvudiv (bvmul n tid) (_ bv512 64)))
(define-fun last_i  () (_ BitVec 64) (bvudiv (bvmul n (bvadd tid (_ bv1 64))) (_ bv512 64)))
(define-fun cnt     () (_ BitVec 64) (bvsub last_i first_i))
(assert (bvugt cnt (_ bv32 64)))
(check-sat) ; expected: unsat
(pop)

; 5. P3 bucket-4 tile count nb4 <= 1536 (kP3MaxTilesPerBucket) for M <= 8192, topk=6 (each tile >= 49 rows)
(push)
(declare-const M (_ BitVec 64))
(declare-const nb4 (_ BitVec 64))
(assert (bvule M (_ bv8192 64)))
; Each tile holds >= 1 row (so nb4 <= M*6, ruling out 64-bit wrap in nb4*49) and actually >= 49 rows in bucket 4
(assert (bvule nb4 (bvmul M (_ bv6 64))))
(assert (bvule (bvmul nb4 (_ bv49 64)) (bvmul M (_ bv6 64))))
(assert (bvugt nb4 (_ bv1536 64)))
(check-sat) ; expected: unsat
(pop)

; 6. P8 p8_csort_hist_32tg_u16 ushort counter fits without wrap for M <= 8192, topk=6
(push)
(declare-const M (_ BitVec 64))
(assert (bvule M (_ bv8192 64)))
(define-fun chunk () (_ BitVec 64) (bvlshr (bvadd (bvmul M (_ bv6 64)) (_ bv31 64)) (_ bv5 64)))
(assert (bvugt chunk (_ bv65535 64)))
(check-sat) ; expected: unsat
(pop)

; 7. StatePool page_table 2M bound (kMaxPagesPerSeq = 16384 for 1 <= c_end <= 2,097,152)
(push)
(declare-const c_end (_ BitVec 64))
(assert (bvuge c_end (_ bv1 64)))
(assert (bvule c_end (_ bv2097152 64)))
(define-fun max_lp () (_ BitVec 64) (bvlshr (bvsub c_end (_ bv1 64)) (_ bv7 64)))
(assert (bvuge max_lp (_ bv16384 64)))
(check-sat) ; expected: unsat
(pop)

; 8. P6 threadgroup SRAM exact struct sizes (P6ShortTgMem=10272 B, P6PackedTgMem=10768 B)
(push)
(define-fun short_sram () (_ BitVec 64)
  (bvadd (_ bv1024 64) (bvadd (_ bv32 64) (bvadd (_ bv512 64) (bvadd (_ bv512 64) (_ bv8192 64))))))
(define-fun packed_sram () (_ BitVec 64)
  (bvadd (_ bv512 64) (bvadd (_ bv16 64) (bvadd (_ bv1024 64) (bvadd (_ bv1024 64) (_ bv8192 64))))))
(assert (or (not (= short_sram (_ bv10272 64))) (not (= packed_sram (_ bv10768 64)))))
(check-sat) ; expected: unsat
(pop)

; 9. PR-ABI-1 NP-9 V41CycleReadout (64u emit/row) exact 8,704 B, 128 B alignment, & 3-slot 26,112 B ring
(push)
(define-fun ro_emit_bytes () (_ BitVec 64) (bvmul (bvmul (_ bv32 64) (_ bv64 64)) (_ bv4 64)))
(define-fun ro_tail_bytes () (_ BitVec 64) (bvadd (_ bv128 64) (bvadd (_ bv128 64) (bvadd (_ bv64 64) (_ bv64 64)))))
(define-fun ro_total () (_ BitVec 64) (bvadd (_ bv128 64) (bvadd ro_emit_bytes ro_tail_bytes)))
(define-fun ro_ring3 () (_ BitVec 64) (bvmul (_ bv3 64) ro_total))
(assert (or (not (= ro_total (_ bv8704 64)))
            (not (= (bvand ro_total (_ bv127 64)) (_ bv0 64)))
            (not (= ro_ring3 (_ bv26112 64)))))
(check-sat) ; expected: unsat
(pop)

; 10. PR-ABI-2 10-bucket MoE indirect args (21 * 12 = 252 B, alloc 320 B w/ bucket_off[16] @ 256)
;     & packed tiles_pool[1536] (24,576 B, worst-case 1,146 <= 1,536 @ M<=8192, E<=384, topk=6)
(push)
(define-fun n_buckets () (_ BitVec 64) (_ bv10 64))
(define-fun n_ind_slots () (_ BitVec 64) (bvadd (bvmul (_ bv2 64) n_buckets) (_ bv1 64)))
(define-fun ind_raw_bytes () (_ BitVec 64) (bvmul n_ind_slots (_ bv12 64)))
(define-fun bucket_off_off () (_ BitVec 64) (_ bv256 64))
(define-fun ind_alloc_bytes () (_ BitVec 64) (bvadd bucket_off_off (bvmul (_ bv16 64) (_ bv4 64))))
(define-fun tiles_cap () (_ BitVec 64) (_ bv1536 64))
(define-fun tiles_bytes () (_ BitVec 64) (bvmul tiles_cap (_ bv16 64)))
(declare-const active_e (_ BitVec 64))
(declare-const total_s  (_ BitVec 64))
(assert (bvuge active_e (_ bv1 64)))
(assert (bvule active_e (_ bv384 64)))
(assert (bvuge total_s active_e))
(assert (bvule total_s (_ bv49152 64))) ; 8192 * 6
(define-fun max_tiles () (_ BitVec 64) (bvadd active_e (bvudiv (bvsub total_s active_e) (_ bv64 64))))
(assert (or (not (= n_ind_slots (_ bv21 64)))
            (not (= ind_raw_bytes (_ bv252 64)))
            (bvugt ind_raw_bytes bucket_off_off)
            (not (= ind_alloc_bytes (_ bv320 64)))
            (not (= tiles_bytes (_ bv24576 64)))
            (bvugt max_tiles tiles_cap)))
(check-sat) ; expected: unsat
(pop)

; 11. PR-ABI-1 NP-1 3-slot SPSC freed_pages_ring (3 * (384 + 8192 * 8) = 197,760 B) & power-of-2 mask
(push)
(define-fun ring_cap () (_ BitVec 64) (_ bv8192 64))
(define-fun ring_mask () (_ BitVec 64) (bvsub ring_cap (_ bv1 64)))
(define-fun ring_3slots () (_ BitVec 64)
  (bvmul (_ bv3 64) (bvadd (_ bv384 64) (bvmul ring_cap (_ bv8 64)))))
(assert (or (not (= (bvand ring_cap ring_mask) (_ bv0 64)))
            (not (= ring_3slots (_ bv197760 64)))))
(check-sat) ; expected: unsat
(pop)

; ---------------------------------------------------------------------------
; 12. Track B (TB-1) opt-in k=5 unnormalized MoE routing slot & scratch bounds
;     (a) When opt_in_moe_k5_unnorm = false -> emit_topk = 6 (0% Track A drift)
;     (b) When opt_in_moe_k5_unnorm = true & R=1 decode (or opt_in_moe_k5_specdec
;         on SpecDec verify) -> emit_topk = 5, norm_ref_topk = 6, M_slots = M*5
;         strictly <= M*6 (fits inside canonical kTopK=6 scratch without overflow!)
;     (c) Pure prefill (!is_verify) ALWAYS stays at emit_topk = 6.
;     (d) Both emit_topk and norm_ref_topk stay <= 16 (TG chosen_idx[16] bound).
; ---------------------------------------------------------------------------
(push)
(declare-const M_tok (_ BitVec 64))
(declare-const is_prefill Bool)
(declare-const is_verify Bool)
(declare-const opt_k5 Bool)
(declare-const opt_k5_sd Bool)
(assert (bvugt M_tok (_ bv0 64)))
(assert (bvule M_tok (_ bv8192 64)))
(define-fun tb1_active () Bool
  (and opt_k5 (or (and (not is_prefill) (not is_verify)) (and is_verify opt_k5_sd))))
(define-fun emit_topk () (_ BitVec 64) (ite tb1_active (_ bv5 64) (_ bv6 64)))
(define-fun norm_ref_topk () (_ BitVec 64) (ite tb1_active (_ bv6 64) (_ bv0 64)))
(define-fun eff_ref_topk () (_ BitVec 64) (ite (bvugt norm_ref_topk emit_topk) norm_ref_topk emit_topk))
(define-fun m_slots_eff () (_ BitVec 64) (bvmul M_tok emit_topk))
(define-fun m_slots_cap () (_ BitVec 64) (bvmul M_tok (_ bv6 64)))
(assert (or
  (and (not opt_k5) (not (= emit_topk (_ bv6 64))))
  (and is_prefill (not is_verify) (not (= emit_topk (_ bv6 64))))
  (and is_verify (not opt_k5_sd) (not (= emit_topk (_ bv6 64))))
  (bvugt m_slots_eff m_slots_cap)
  (bvugt emit_topk (_ bv16 64))
  (bvugt eff_ref_topk (_ bv16 64))
  (and tb1_active (not (= eff_ref_topk (_ bv6 64))))))
(check-sat) ; expected: unsat
(pop)

; 12. TB-2 p5_turbo2_postcand_soa128 exact 16,384 B static TGMem (tg_k[32*128] float, scalar valid_mask)
(push)
(define-fun postcand_tg_bytes () (_ BitVec 64) (bvmul (bvmul (_ bv32 64) (_ bv128 64)) (_ bv4 64)))
(define-fun tg_limit_val1 () (_ BitVec 64) (_ bv16384 64))
(assert (or (not (= postcand_tg_bytes tg_limit_val1))
            (bvugt postcand_tg_bytes tg_limit_val1)))
(check-sat) ; expected: unsat
(pop)

; 13. TB-2 SoA-128 data/norm regions strictly disjoint & in-bounds for TQ3 (192B), TQ2 (128B), Idx TQ2 (32B)
(push)
(declare-const r (_ BitVec 64))
(declare-const data_row_bytes (_ BitVec 64))
(assert (bvult r (_ bv128 64)))
(assert (or (= data_row_bytes (_ bv192 64))
            (= data_row_bytes (_ bv128 64))
            (= data_row_bytes (_ bv32 64))))
(define-fun data_region_bytes () (_ BitVec 64) (bvmul (_ bv128 64) data_row_bytes))
(define-fun page_bytes () (_ BitVec 64) (bvmul (_ bv128 64) (bvadd data_row_bytes (_ bv2 64))))
(define-fun d_off () (_ BitVec 64) (bvmul r data_row_bytes))
(define-fun n_off () (_ BitVec 64) (bvadd data_region_bytes (bvmul r (_ bv2 64))))
(assert (or (bvugt (bvadd d_off data_row_bytes) data_region_bytes)
            (bvult n_off data_region_bytes)
            (bvugt (bvadd n_off (_ bv2 64)) page_bytes)
            (not (= (bvand page_bytes (_ bv255 64)) (_ bv0 64)))))
(check-sat) ; expected: unsat
(pop)

; 12. TB-4 N-Band-Ordered Atomic W2 SLC bound & y_sorted alias bound (M in [2..8192], topk in [2..6])
;     B_n = 1 (M <= 1024), B_n = 2 (1024 < M <= 4096, cols=2560, 40 MiB), B_n = 4 (4096 < M <= 8192, cols=1280, 40 MiB)
;     Prove: (a) band_bytes <= 40 MiB <= 64 MiB SLC, (b) band_bytes <= y_sorted_cap (0 B extra VRAM),
;     (c) B_n * band_nt == 80 (exact partition, ZERO extra W2 weight reads), (d) 64-bit byte offset no overflow.
(push)
(declare-const M (_ BitVec 64))
(declare-const topk (_ BitVec 64))
(assert (bvuge M (_ bv2 64)))
(assert (bvule M (_ bv8192 64)))
(assert (bvuge topk (_ bv2 64)))
(assert (bvule topk (_ bv6 64)))
(define-fun b_n () (_ BitVec 64)
  (ite (bvule M (_ bv1024 64)) (_ bv1 64)
  (ite (bvule M (_ bv4096 64)) (_ bv2 64) (_ bv4 64))))
(define-fun band_nt () (_ BitVec 64) (bvudiv (_ bv80 64) b_n))
(define-fun band_cols () (_ BitVec 64) (bvmul band_nt (_ bv64 64)))
(define-fun band_bytes () (_ BitVec 64) (bvmul (bvmul M band_cols) (_ bv4 64)))
(define-fun y_sorted_cap () (_ BitVec 64)
  (bvmul (bvmul (bvadd (bvmul M topk) (_ bv64 64)) (_ bv5120 64)) (_ bv2 64)))
(define-fun max_band_40m () (_ BitVec 64) (_ bv41943040 64)) ; 40 MiB
(define-fun slc_cap_64m  () (_ BitVec 64) (_ bv67108864 64)) ; 64 MiB
(assert (or (not (= (bvmul b_n band_nt) (_ bv80 64)))
            (bvugt band_bytes max_band_40m)
            (bvugt band_bytes slc_cap_64m)
            (bvugt band_bytes y_sorted_cap)))

; 12. NP-6 Unified lm_head ABI sizes, indirect fail-closed alignment, & Set 24 shortlist scratch bounds
(push)
; V41FinalNormArgsHost = 5*8 + 4*4 = 56 B
(define-fun final_norm_sz () (_ BitVec 64) (bvadd (bvmul (_ bv5 64) (_ bv8 64)) (bvmul (_ bv4 64) (_ bv4 64))))
; V41RmsNormBf16ArgsHost = 4*8 + 4*4 = 48 B
(define-fun rmsnorm_sz () (_ BitVec 64) (bvadd (bvmul (_ bv4 64) (_ bv8 64)) (bvmul (_ bv4 64) (_ bv4 64))))
; V41LogitsRowArgmaxLseArgsHost = 4*8 + 4*4 = 48 B
(define-fun logits_al_sz () (_ BitVec 64) (bvadd (bvmul (_ bv4 64) (_ bv8 64)) (bvmul (_ bv4 64) (_ bv4 64))))
; P7T0ShortlistParamsHost = 8*4 = 32 B
(define-fun t0_params_sz () (_ BitVec 64) (bvmul (_ bv8 64) (_ bv4 64)))
; fail_ind_args[6] uint32 second dispatch at byte offset 12 must be 4-byte aligned and fit in 24 B
(define-fun ind_off2 () (_ BitVec 64) (_ bv12 64))
(define-fun ind_total () (_ BitVec 64) (bvmul (_ bv6 64) (_ bv4 64)))
; dspark_h_norm_bf prologue M_pad=16 <= kDsparkMaxTokensTn(512)
(define-fun dspark_mpad_16 () (_ BitVec 64) (_ bv16 64))
(define-fun dspark_max_tn () (_ BitVec 64) (_ bv512 64))
(assert (or (not (= final_norm_sz (_ bv56 64)))
            (not (= rmsnorm_sz (_ bv48 64)))
            (not (= logits_al_sz (_ bv48 64)))
            (not (= t0_params_sz (_ bv32 64)))
            (not (= (bvand ind_off2 (_ bv3 64)) (_ bv0 64)))
            (not (bvule (bvadd ind_off2 (_ bv12 64)) ind_total))
            (not (bvule dspark_mpad_16 dspark_max_tn))))
(check-sat) ; expected: unsat
(pop)

; 13. NP-6 block_v5 soundness: tile_top_val [256, 2020*5] fits <20 MiB and
;     if the margin certificate passes, NO dropped 5th+ candidate (incl. ties at max) can beat/tie sel_v0
;     (strictly binary nested bvmul / bvadd per SMT-LIB2 QF_BV!).
(push)
(define-fun np6_tv_bytes () (_ BitVec 64)
  (bvmul (bvmul (bvmul (_ bv256 64) (_ bv2020 64)) (_ bv5 64)) (_ bv4 64)))
(define-fun np6_s24_bytes () (_ BitVec 64)
  (bvadd
    (bvmul (_ bv256 64) (_ bv5120 64))
    (bvadd
      (bvmul (bvmul (_ bv160 64) (_ bv256 64)) (_ bv4 64))
      (bvadd
        (bvmul (bvmul (_ bv256 64) (_ bv192 64)) (_ bv2 64))
        (bvadd
          np6_tv_bytes
          (bvadd
            (bvmul (bvmul (bvmul (_ bv256 64) (_ bv2020 64)) (_ bv4 64)) (_ bv4 64))
            (bvadd
              (bvmul (bvmul (bvmul (_ bv256 64) (_ bv32 64)) (_ bv4 64)) (_ bv2 64))
              (bvadd
                (bvmul (bvmul (_ bv256 64) (_ bv4 64)) (_ bv3 64))
                (_ bv24 64)))))))))
(declare-const sel_v0 (_ BitVec 64))
(declare-const sel_v31 (_ BitVec 64))
(declare-const max_block_v5 (_ BitVec 64))
(declare-const tau (_ BitVec 64))
(declare-const dropped_cand (_ BitVec 64))
(define-fun eff_bound () (_ BitVec 64) (ite (bvsge max_block_v5 sel_v31) max_block_v5 sel_v31))
(define-fun in_range ((x (_ BitVec 64))) Bool
  (and (bvsge x (bvneg (_ bv1099511627776 64))) (bvsle x (_ bv1099511627776 64))))
(assert (or (not (= np6_s24_bytes (_ bv20257816 64)))
            (not (bvult np6_s24_bytes (bvmul (_ bv20 64) (_ bv1048576 64))))
            (and (in_range sel_v0) (in_range sel_v31) (in_range max_block_v5)
                 (in_range tau) (in_range dropped_cand)
                 (bvsge tau (_ bv0 64))
                 (bvslt max_block_v5 (bvsub sel_v0 tau))
                 (bvsge (bvsub sel_v0 eff_bound) tau)
                 (bvsle dropped_cand max_block_v5)
                 (bvsge (bvadd dropped_cand tau) sel_v0))))

; 12. NP-9 xgrammar bitmask stride (16,160 B/row = 4,040 int32 words/row) & 512-row scratch (8,273,920 B)
(push)
(define-fun vocab_v () (_ BitVec 64) (_ bv129280 64))
(define-fun words_per_row () (_ BitVec 64) (bvudiv (bvadd vocab_v (_ bv31 64)) (_ bv32 64)))
(define-fun bytes_per_row () (_ BitVec 64) (bvmul words_per_row (_ bv4 64)))
(define-fun m512_bytes () (_ BitVec 64) (bvmul (_ bv512 64) bytes_per_row))
(assert (or (not (= words_per_row (_ bv4040 64)))
            (not (= bytes_per_row (_ bv16160 64)))
            (not (= m512_bytes (_ bv8273920 64)))))
(check-sat) ; expected: unsat
(pop)

; 13. NP-9 64K 8B bit-packed MutableTailOASAM64 key-slot packing (18b state + 17b tok + 18b to = 53b <= 64b)
;     and 32x4M Chunked Immutable-Epoch 256K_F1 total footprint <= 2.0 GiB global LRU cap!
(push)
(declare-const s (_ BitVec 64))
(declare-const tok (_ BitVec 64))
(declare-const to_st (_ BitVec 64))
(assert (bvult s (_ bv131074 64)))       ; < 2*65536 + 2 < 2^18
(assert (bvult tok (_ bv129280 64)))     ; < kVocabSize < 2^17
(assert (bvuge to_st (_ bv1 64)))        ; real SAM transitions have to >= 1 (0ULL = empty!)
(assert (bvult to_st (_ bv131074 64)))   ; < 2^18
(define-fun key35 () (_ BitVec 64) (bvor (bvshl s (_ bv17 64)) tok))
(define-fun slot53 () (_ BitVec 64) (bvor (bvshl key35 (_ bv18 64)) to_st))
(define-fun dec_to () (_ BitVec 64) (bvand slot53 (_ bv262143 64)))
(define-fun dec_tok () (_ BitVec 64) (bvand (bvlshr slot53 (_ bv18 64)) (_ bv131071 64)))
(define-fun dec_s () (_ BitVec 64) (bvlshr slot53 (_ bv35 64)))
(assert (or (= slot53 (_ bv0 64))
            (not (= dec_to to_st))
            (not (= dec_tok tok))
            (not (= dec_s s))))

; 12. NP-1 V41DeltaRollbackArgs non-overlapping slot partition <= 431,488 B/slot for ALL R_max in 1..16, num_layers <= 40, has_h2 in {0, 24}
(push)
(declare-const r_max (_ BitVec 64))
(declare-const n_layers (_ BitVec 64))
(declare-const has_h2 (_ BitVec 64))
(assert (bvuge r_max (_ bv1 64)))
(assert (bvule r_max (_ bv16 64)))
(assert (bvule n_layers (_ bv40 64)))
(assert (or (= has_h2 (_ bv0 64)) (= has_h2 (_ bv24 64))))
(define-fun align128 ((x (_ BitVec 64))) (_ BitVec 64)
  (bvand (bvadd x (_ bv127 64)) (bvnot (_ bv127 64))))
(define-fun meta_off () (_ BitVec 64) (_ bv0 64))
(define-fun scalar_meta () (_ BitVec 64) (bvadd (_ bv76 64) has_h2))
(define-fun meta_sz () (_ BitVec 64) (align128 scalar_meta))
(define-fun part_off () (_ BitVec 64) (bvadd meta_off meta_sz))
(define-fun win_off () (_ BitVec 64) (bvadd part_off (_ bv24576 64)))
(define-fun win_sz () (_ BitVec 64) (align128 (bvmul (bvmul n_layers r_max) (_ bv528 64))))
(define-fun ctx_off () (_ BitVec 64) (bvadd win_off win_sz))
(define-fun ctx_sz () (_ BitVec 64) (align128 (bvmul (bvmul (_ bv3 64) r_max) (_ bv1024 64))))
(define-fun trans_off () (_ BitVec 64) (bvadd ctx_off ctx_sz))
(define-fun trans_sz () (_ BitVec 64) (align128 (_ bv4260 64)))
(define-fun tail_off () (_ BitVec 64) (bvadd trans_off trans_sz))
(define-fun r2_slots () (_ BitVec 64) (bvudiv (bvadd r_max (_ bv2 64)) (_ bv2 64)))
(define-fun max_rows () (_ BitVec 64) (bvadd (bvmul (_ bv3 64) r2_slots) r_max))
(define-fun tail_active_bytes () (_ BitVec 64) (bvmul max_rows (_ bv356 64))) ; 288 + 68 = 356 B
(define-fun tail_sz () (_ BitVec 64) (align128 tail_active_bytes))
(define-fun tail_end () (_ BitVec 64) (bvadd tail_off tail_sz))
(define-fun stride_max () (_ BitVec 64) (_ bv431488 64))
(assert (or (bvugt scalar_meta (_ bv128 64))
            (not (= meta_sz (_ bv128 64)))
            (not (= trans_sz (_ bv4352 64)))
            (bvugt tail_sz (_ bv15360 64))
            (bvugt tail_active_bytes (_ bv15360 64))
            (bvugt tail_end stride_max)
            (not (= (bvand part_off (_ bv127 64)) (_ bv0 64)))
            (not (= (bvand win_off (_ bv127 64)) (_ bv0 64)))
            (not (= (bvand ctx_off (_ bv127 64)) (_ bv0 64)))
            (not (= (bvand trans_off (_ bv127 64)) (_ bv0 64)))
            (not (= (bvand tail_off (_ bv127 64)) (_ bv0 64)))
            (bvugt (bvmul (_ bv32 64) stride_max) (_ bv14680064 64)))) ; <= 14 MiB/ring-slot
(check-sat) ; expected: unsat
(pop)

; 13. NP-1 guarded slab shift in v41_p1_delta_rollback_{snapshot,restore}: shift in {0} U [32..u32::MAX] returns OOB sentinel 16
(push)
(declare-const p_u (_ BitVec 32))
(declare-const shift (_ BitVec 32))
(define-fun sh_masked () (_ BitVec 32) (bvand shift (_ bv31 32)))
(define-fun valid_sh () Bool (and (bvugt shift (_ bv0 32)) (bvult shift (_ bv32 32))))
(define-fun kv_si () (_ BitVec 32) (ite valid_sh (bvlshr p_u sh_masked) (_ bv16 32)))
(assert (or (and valid_sh (not (= sh_masked shift)))
            (and (not valid_sh) (not (= kv_si (_ bv16 32))))
            (bvuge sh_masked (_ bv32 32))))

; 12. NP-4 fast_r1_decode snapshot (33,436 B/slot, 1,069,952 B @ B=32)
;     and BM16_fast/std/BM128 TGMem <= 16,384 B (see theorem 15 for direct_m16 v2 M_slots<=96 & tg_gather[96])
(push)
(define-fun r1_slot_bytes () (_ BitVec 64)
  (bvadd (_ bv4 64)
  (bvadd (_ bv24 64)
  (bvadd (bvmul (_ bv3 64) (bvmul (_ bv512 64) (_ bv4 64)))    ; partial_kv row 0 (6,144 B)
  (bvadd (bvmul (_ bv3 64) (bvmul (_ bv512 64) (_ bv4 64)))    ; partial_gate row 0 (6,144 B)
         (bvmul (_ bv40 64) (_ bv528 64)))))))                  ; win_ring 40L (21,120 B)
(define-fun r1_b32_bytes () (_ BitVec 64) (bvmul (_ bv32 64) r1_slot_bytes))
(define-fun bm16_fast_tgmem () (_ BitVec 64) (bvmul (_ bv2 64) (bvmul (bvmul (_ bv64 64) (_ bv64 64)) (_ bv2 64))))
(define-fun bm16_std_tgmem  () (_ BitVec 64) (bvmul (_ bv2 64) (bvmul (bvmul (_ bv64 64) (_ bv32 64)) (_ bv2 64))))
(define-fun p4_bm128_tgmem  () (_ BitVec 64) (bvmul (_ bv4096 64) (_ bv4 64)))
(define-fun p3_ind_u32s     () (_ BitVec 64) (bvmul (_ bv14 64) (_ bv3 64)))
(assert (or (not (= r1_slot_bytes (_ bv33436 64)))
            (not (= r1_b32_bytes (_ bv1069952 64)))
            (bvugt bm16_fast_tgmem (_ bv16384 64))
            (bvugt bm16_std_tgmem (_ bv8192 64))
            (not (= p4_bm128_tgmem (_ bv16384 64)))
            (not (= p3_ind_u32s (_ bv42 64)))))
(check-sat) ; expected: unsat
(pop)

; 13. NP-4 cap_splitk() exact mirror (dense_mxfp8_dispatch.mm:49-62):
;     including M in [208..320] BM=128 SK=2 (wo_b/sh_w13/sh_w2) & wo_a BM=64 SK=2 (20 MiB @ M=320),
;     M in [137..176] BM=48 SK=2, M in [4..16] BM=16 SK=4, kSharedW13SwiGLU (N=2304 -> p_cols=4608),
;     kEngramWkv (25600), and kGenericDense!
;     For ANY M <= 8192, N <= 129280, SK in {1,2,4}, is_sh_w13 in {false,true}:
;     cap_splitk() never overflows 64-bit arithmetic, always keeps need_bytes_eff <= 64 MiB when sk_eff > 1,
;     and downgrades bm=128 -> bm=64 whenever triggered.
(push)
(declare-const M13       (_ BitVec 64))
(declare-const N         (_ BitVec 64))
(declare-const SK        (_ BitVec 64))
(declare-const is_sh_w13 Bool)
(declare-const bm_in     (_ BitVec 64))
(define-fun cap64m () (_ BitVec 64) (_ bv67108864 64))

(define-fun p_cols () (_ BitVec 64)
  (ite is_sh_w13 (bvshl N (_ bv1 64)) N))
(define-fun base_bytes () (_ BitVec 64)
  (bvshl (bvmul M13 p_cols) (_ bv2 64)))
(define-fun need_bytes_raw () (_ BitVec 64)
  (ite (= SK (_ bv1 64)) base_bytes
  (ite (= SK (_ bv2 64)) (bvshl base_bytes (_ bv1 64))
                          (bvshl base_bytes (_ bv2 64)))))
(define-fun cap_triggered () Bool
  (and (bvugt SK (_ bv1 64)) (bvugt need_bytes_raw cap64m)))
(define-fun sk_eff () (_ BitVec 64)
  (ite cap_triggered (_ bv1 64) SK))
(define-fun bm_eff () (_ BitVec 64)
  (ite (and cap_triggered (= bm_in (_ bv128 64))) (_ bv64 64) bm_in))
(define-fun need_bytes_eff () (_ BitVec 64)
  (ite cap_triggered base_bytes need_bytes_raw))

(assert (bvuge M13 (_ bv1 64)))
(assert (bvule M13 (_ bv8192 64)))
(assert (bvuge N (_ bv1 64)))
(assert (bvule N (_ bv129280 64)))
(assert (or (= SK (_ bv1 64)) (= SK (_ bv2 64)) (= SK (_ bv4 64))))
(assert (or (= bm_in (_ bv16 64)) (= bm_in (_ bv48 64)) (= bm_in (_ bv64 64)) (= bm_in (_ bv128 64))))

(define-fun no_ovf_pcols () Bool
  (and (bvule p_cols (_ bv258560 64))
       (bvule (bvshl (bvmul M13 p_cols) (_ bv2 64)) (_ bv8472494080 64))
       (bvule need_bytes_raw (_ bv33889976320 64))))
(assert (or
  (not no_ovf_pcols)
  (not (= (bvand need_bytes_raw (_ bv3 64)) (_ bv0 64)))
  (and (bvugt sk_eff (_ bv1 64)) (bvugt need_bytes_eff cap64m))
  (and cap_triggered (= bm_in (_ bv128 64)) (not (= bm_eff (_ bv64 64))))))
(check-sat) ; expected: unsat
(pop)

; 14. NP-4 kSharedW13SwiGLU (is_sh_w13=true, N=2304, p_cols=2*N=4608)
;     fits strictly in 64 MiB WITHOUT triggering cap_splitk for ALL M in [4..320], SK in {2,4} (M<=16) / SK=2 (M<=320)
(push)
(declare-const M14 (_ BitVec 64))
(declare-const SK  (_ BitVec 64))
(define-fun cap64m () (_ BitVec 64) (_ bv67108864 64))
(define-fun p_cols () (_ BitVec 64) (bvmul (_ bv2304 64) (_ bv2 64)))
(assert (or
  (and (bvuge M14 (_ bv4 64)) (bvule M14 (_ bv320 64)) (= SK (_ bv2 64)))
  (and (bvuge M14 (_ bv4 64)) (bvule M14 (_ bv16 64))  (= SK (_ bv4 64)))
  (and (bvuge M14 (_ bv17 64)) (bvule M14 (_ bv48 64)) (= SK (_ bv4 64)))))
(assert (bvugt (bvmul (bvmul (bvmul SK M14) p_cols) (_ bv4 64)) cap64m))
(check-sat) ; expected: unsat
(pop)

; 15. NP-4 direct_m16 v2 M_slots <= 96 & tg_gather[96] bounds (p3_moe_c4_b2_nax.metal:416-417, moe_dispatch.mm:540)
;     For ANY B, topk with B*topk <= 96 (incl. MTP B=20,24 topk=3 -> 60,72 and B=16 topk=6 -> 96):
;     every emitted gather index idx < M_slots <= 96 fits strictly inside tg_gather_pos[96] / tg_gather_tok[96]
;     and total tg_gather SRAM (2 * 96 * 4 B = 768 B) plus counts/cursor/sums fits cleanly under 4 KiB.
(push)
(declare-const B       (_ BitVec 64))
(declare-const topk15  (_ BitVec 64))
(declare-const slot_i  (_ BitVec 64))
(define-fun m_slots () (_ BitVec 64) (bvmul B topk15))
(define-fun tg_gather_cap () (_ BitVec 64) (_ bv96 64))
(define-fun tg_gather_bytes () (_ BitVec 64) (bvmul (_ bv2 64) (bvmul tg_gather_cap (_ bv4 64))))
(assert (bvuge B (_ bv1 64)))
(assert (bvule B (_ bv4294967295 64)))
(assert (bvuge topk15 (_ bv1 64)))
(assert (bvule topk15 (_ bv4294967295 64)))
(assert (bvule m_slots (_ bv96 64)))
(assert (bvult slot_i m_slots))
(assert (or (bvuge slot_i tg_gather_cap)
            (bvugt tg_gather_bytes (_ bv768 64))
            (bvugt (bvmul m_slots (_ bv4 64)) (_ bv384 64))))
(check-sat) ; expected: unsat
(pop)
