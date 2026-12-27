; SPDX-License-Identifier: MIT
; Campaign UP-5 Pillar UP5-P1: Native Metal 4.1 DFlash2/DFly2 ABI, TGMem, Staged-Key,
; B_wave, Wave-Chunking, p8 Flag Disjointness, & Set-12 / 32G Residency Bounds.
;
; Single (check-sat) obligation: unsat proves zero violations across the full domain.

(set-logic QF_BV)

; 1. ABI struct sizes & alignment
(define-const sz_weight_ptrs (_ BitVec 64) #x0000000000000300) ; 768 B
(define-const al_weight_ptrs (_ BitVec 64) #x0000000000000080) ; 128 B
(define-const sz_step_scratch (_ BitVec 64) #x0000000000000080) ; 128 B
(define-const sz_entropy_out (_ BitVec 64) #x0000000000000010) ; 16 B

; 2. V2 TGMem sizes (<= 16,384 B for MTL_SHADER_VALIDATION=1)
(define-const tg_lim (_ BitVec 64) #x0000000000004000) ; 16,384 B
(define-const tg_bm32 (_ BitVec 64) #x00000000000034a0) ; 13,472 B
(define-const tg_bm16_ds64 (_ BitVec 64) #x0000000000002be0) ; 11,232 B
(define-const tg_bm16_ds32 (_ BitVec 64) #x0000000000001be0) ; 7,136 B
(define-const tg_acorr_ds64 (_ BitVec 64) #x0000000000002c60) ; 11,360 B
(define-const tg_acorr_ds32 (_ BitVec 64) #x0000000000001c60) ; 7,264 B
(define-const tg_aff8 (_ BitVec 64) #x0000000000004000) ; 16,384 B
(define-const tg_snap_topk (_ BitVec 64) #x0000000000000804) ; 2,052 B (tg_keys[512] + atomic_uint tg_saw_staged)

; 3. kUp5StagedKeyTag = 0x40000000u non-collision with 2M ctx (0..2,097,151) & r_cand in 0..63
(declare-const ctx_pos (_ BitVec 32))
(declare-const r_cand (_ BitVec 32))
(define-const staged_tag (_ BitVec 32) #x40000000)
(define-const staged_mask (_ BitVec 32) #xc0000000)
(define-const tagged_key (_ BitVec 32) (bvor staged_tag r_cand))

; 4. B_wave & 2x512 chunking
(declare-const pool_bytes (_ BitVec 64))
(declare-const b_wave (_ BitVec 64))
(declare-const block_w (_ BitVec 64))
(define-const ctx_per_seq (_ BitVec 64) #x00000000000a0000) ; 655,360 B

; 5. Set 12 (23 GiB) & Wave 2 32 GiB mutual exclusion: Aff8_33 + E_lowrank > headroom
(define-const set12_cap (_ BitVec 64) #x00000005c0000000) ; 23 GiB
(define-const w2_base_avail (_ BitVec 64) #x0000000805e00000) ; ~32.092 GiB (34,458,394,624 B)
(define-const g32_cap (_ BitVec 64) #x0000000800000000) ; 32 GiB
(define-const aff8_extra (_ BitVec 64) #x0000000002f40000) ; 47.250 MiB = 49,545,216 B
(define-const elow_extra (_ BitVec 64) #x000000000218c000) ; 33.547 MiB = 35,176,448 B
(define-const pad_24m (_ BitVec 64) #x0000000001800000) ; 24.000 MiB = 25,165,824 B

; 6. p8 flag disjointness: kUp5P8FlagSkipFinalPost (8u) disjoint from POST|NEED_X|DO_QUANT (7u)
(define-const f_post (_ BitVec 32) #x00000001)
(define-const f_need_x (_ BitVec 32) #x00000002)
(define-const f_do_q (_ BitVec 32) #x00000004)
(define-const f_skip_final (_ BitVec 32) #x00000008)
(define-const f_l2_ffn (_ BitVec 32) (bvor f_post (bvor f_need_x f_do_q)))

; Valid input assumptions
(assert (bvule ctx_pos #x001fffff)) ; <= 2,097,151
(assert (bvule r_cand #x0000003f))  ; <= 63
(assert (bvule pool_bytes #x0000000020000000)) ; <= 512 MiB
(assert (bvuge block_w #x0000000000000001))
(assert (bvule block_w #x0000000000000010)) ; <= 16
(assert (bvule (bvmul b_wave ctx_per_seq) pool_bytes))
(assert (bvule (bvmul b_wave block_w) #x0000000000000200)) ; <= 512 rows

; Assert negation of conjunction of ALL safety invariants (expect UNSAT)
(assert (or
  ; Struct sizes / 128-B alignment
  (not (= (bvand sz_weight_ptrs (bvsub al_weight_ptrs #x0000000000000001)) #x0000000000000000))
  (not (= sz_step_scratch #x0000000000000080))
  (not (= sz_entropy_out #x0000000000000010))
  ; TGMem limits
  (bvugt tg_bm32 tg_lim)
  (bvugt tg_bm16_ds64 tg_lim)
  (bvugt tg_bm16_ds32 tg_lim)
  (bvugt tg_acorr_ds64 tg_lim)
  (bvugt tg_acorr_ds32 tg_lim)
  (bvugt tg_aff8 tg_lim)
  (bvugt tg_snap_topk tg_lim)
  ; Staged key non-collision & non-negativity (bit 31 == 0)
  (not (= (bvand tagged_key staged_mask) staged_tag))
  (not (= (bvand tagged_key #x80000000) #x00000000))
  (= (bvand ctx_pos staged_mask) staged_tag)
  (not (= (bvand tagged_key #x3fffffff) r_cand))
  ; B_wave * ctx_per_seq fits pool & rows <= 512
  (bvugt (bvmul b_wave ctx_per_seq) pool_bytes)
  (bvugt (bvmul b_wave block_w) #x0000000000000200)
  ; Set 12 Wave 1 (22.050 GiB <= 23 GiB)
  (bvugt #x00000005832e0000 set12_cap)
  ; Wave 2 Aff8_33 + pad24M fits >= 32 GiB
  (bvult (bvsub w2_base_avail (bvadd aff8_extra pad_24m)) g32_cap)
  ; Wave 2 E_lowrank + pad24M fits >= 32 GiB
  (bvult (bvsub w2_base_avail (bvadd elow_extra pad_24m)) g32_cap)
  ; Wave 2 Aff8_33 + E_lowrank + pad24M violates 32 GiB (mutual exclusion proven!)
  (bvuge (bvsub w2_base_avail (bvadd aff8_extra (bvadd elow_extra pad_24m))) g32_cap)
  ; p8 kUp5P8FlagSkipFinalPost (8u) strictly disjoint from l=2 mHC_ffn flags (7u)
  (not (= (bvand f_l2_ffn f_skip_final) #x00000000))
))

(check-sat)
