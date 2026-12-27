/-!
  V41Formal.P5QmaskStreaming
  1-to-1 formal invariants mirroring Pillar NP-2 (`PILLARS_LOCKED_..._next-pillars_v3.md`):
    1. Pigeonhole-exact `eq_cap = 576` & `beq_cap = 2112` bounds (and counterexample showing
       legacy `beq_cap = 512` is insufficient even for a single 8-block tile at `S_K >= 40`).
    2. `rt2_bijective_chunk_id` exact group bijection & strict ascending chunk order per split
       (zero periodic modulo-`S_K` resonance, preserving Pigeonhole exactness).
    3. `qmask`-clustered union upper bound (`s_cnt <= 16 /\ n_blks <= 2048 -> max_u_blks <= 32768`,
       matching `encode_verify_postcand_qmask_clustered` so `U > max_u_blks` is impossible).
    4. SLC-optimal prefill ring budget (`s_tile_cap = 1024` non-L20 / `512` L20 both `<= 214 MiB`)
       and streaming fallback bounds (`qc * fb_sk <= 1024 /\ qc * fb_mt <= 1024`).
    5. 8-slab indexer page coverage (`idx_slab_shift = 17` -> `8 * 2^17 >= 655,360` vs legacy `4` short!),
       `V41VerifyMergeStagedIdxArgs` exact 144 B host/shader ABI match, and disjoint `param_buf`
       placement of `ovf_ring_addr` (336) & `ovf_ind_addr` (384..468) inside each 512 B wave slot.
-/

namespace V41Formal.P5QmaskStreaming

-- Canonical NP-2 constants (synced 1-to-1 with indexer_w0p1v2_dispatch.h & p5_indexer_w0p1v2.metal)
def kP5PrefillSK           : Nat := 15
def kP5PrefillGtCap        : Nat := 1536
def kP5PrefillEqCap        : Nat := 576
def kP5PrefillBgtCap       : Nat := 1536
def kP5PrefillBeqCap       : Nat := 2112
def kP5PrefillTileNoBlocks : Nat := 1024
def kP5PrefillTileBlocks   : Nat := 512
def kP5RingBudgetBytes     : Nat := 214 * 1024 * 1024
def kP5VerifyScoresCapB    : Nat := 128 * 1024 * 1024
def kP5IdxTopK             : Nat := 512
def kP5CandTopKBlocks      : Nat := 2048
def kP5QmaskMaxGrpSize     : Nat := 16
def kP5QmaskMaxUBlks       : Nat := 32768
def kP5IdxSlabMax          : Nat := 8
def kP5IdxSlabShift17      : Nat := 17
def kP5MaxRefPages         : Nat := 655360

-- ============================================================================
-- 1. Pigeonhole Exactness for `eq_cap = 576` and `beq_cap = 2112`
-- ============================================================================

/-- If a single split has `< 512` equal-key ties recorded so far (`cur <= 511`)
    and one 64-key tile emits `tot <= 64` ties, then `cur + tot <= 576` ALWAYS. -/
theorem eq_pigeonhole_exact (cur tot : Nat) (hcur : cur < kP5IdxTopK) (htot : tot ≤ 64) :
    cur + tot ≤ kP5PrefillEqCap := by
  unfold kP5IdxTopK kP5PrefillEqCap at *
  omega

/-- If a single split has `< 2048` equal-block ties recorded so far (`cur <= 2047`)
    and one 8-block tile emits `tot <= 8` ties, then `cur + tot <= 2112` ALWAYS. -/
theorem beq_pigeonhole_exact (cur tot : Nat) (hcur : cur < kP5CandTopKBlocks) (htot : tot ≤ 8) :
    cur + tot ≤ kP5PrefillBeqCap := by
  unfold kP5CandTopKBlocks kP5PrefillBeqCap at *
  omega

/-- Legacy `beq_cap = 512` fails to hold even `< 2048` ties (and overflows on a single
    8-block tile once `cur = 512`), proving the NP-2 `beq_cap = 2112` fix is necessary. -/
theorem beq_cap_512_insufficient :
    ∃ cur tot : Nat, cur < kP5CandTopKBlocks ∧ tot ≤ 8 ∧ cur + tot > 512 := by
  refine ⟨512, 8, ?_, ?_, ?_⟩ <;> decide

-- ============================================================================
-- 2. Bijective Ascending Chunk->Split Hash (`rt2_bijective_chunk_id`)
-- ============================================================================

def bijectiveChunkId (grp splitId sK hashVal : Nat) : Nat :=
  grp * sK + (splitId + sK - (hashVal % sK)) % sK

theorem bijective_chunk_id_in_group (grp splitId sK hashVal : Nat) (hsk : 0 < sK) :
    grp * sK ≤ bijectiveChunkId grp splitId sK hashVal ∧
    bijectiveChunkId grp splitId sK hashVal < (grp + 1) * sK := by
  unfold bijectiveChunkId
  have hmod : (splitId + sK - hashVal % sK) % sK < sK := Nat.mod_lt _ hsk
  constructor
  · omega
  · have : (grp + 1) * sK = grp * sK + sK := by
      rw [Nat.add_mul, Nat.one_mul]
    omega

/-- Within any fixed `grp`, `bijectiveChunkId` is strictly injective over `splitId < sK`
    (hence a bijection onto `[grp * sK, (grp + 1) * sK)`). -/
theorem bijective_chunk_id_bijection (grp s1 s2 sK hashVal : Nat)
    (h1 : s1 < sK) (h2 : s2 < sK)
    (heq : bijectiveChunkId grp s1 sK hashVal = bijectiveChunkId grp s2 sK hashVal) :
    s1 = s2 := by
  unfold bijectiveChunkId at heq
  have hsk : 0 < sK := Nat.lt_of_le_of_lt (Nat.zero_le s1) h1
  have hm : hashVal % sK < sK := Nat.mod_lt _ hsk
  have hrem : (s1 + sK - hashVal % sK) % sK = (s2 + sK - hashVal % sK) % sK := by omega
  let off := sK - hashVal % sK
  have h1' : s1 + sK - hashVal % sK = s1 + off := by omega
  have h2' : s2 + sK - hashVal % sK = s2 + off := by omega
  rw [h1', h2'] at hrem
  have hcase1 : (s1 + off) % sK = if s1 + off < sK then s1 + off else s1 + off - sK := by
    by_cases hlt : s1 + off < sK
    · rw [ite_eq_left hlt]; exact Nat.mod_eq_of_lt hlt
    · rw [ite_eq_right hlt, Nat.mod_eq_sub_mod (by omega)]
      exact Nat.mod_eq_of_lt (by omega)
  have hcase2 : (s2 + off) % sK = if s2 + off < sK then s2 + off else s2 + off - sK := by
    by_cases hlt : s2 + off < sK
    · rw [ite_eq_left hlt]; exact Nat.mod_eq_of_lt hlt
    · rw [ite_eq_right hlt, Nat.mod_eq_sub_mod (by omega)]
      exact Nat.mod_eq_of_lt (by omega)
  rw [hcase1, hcase2] at hrem
  by_cases ha : s1 + off < sK <;> by_cases hb : s2 + off < sK <;> simp [ha, hb] at hrem <;> omega

/-- Across groups, every split visits chunks in strictly ascending chronological order. -/
theorem bijective_chunk_id_strict_mono (g1 g2 splitId sK h1 h2 : Nat)
    (hsk : 0 < sK) (hg : g1 < g2) :
    bijectiveChunkId g1 splitId sK h1 < bijectiveChunkId g2 splitId sK h2 := by
  have hb1 := (bijective_chunk_id_in_group g1 splitId sK h1 hsk).2
  have hb2 := (bijective_chunk_id_in_group g2 splitId sK h2 hsk).1
  have hmul : (g1 + 1) * sK ≤ g2 * sK := Nat.mul_le_mul_right sK hg
  omega

-- ============================================================================
-- 3. `qmask`-Clustered Union Capacity Bound
-- ============================================================================

def qmaskMaxUnion (sCnt nBlks : Nat) : Nat :=
  min kP5QmaskMaxUBlks (max nBlks (sCnt * nBlks))

/-- For any group of `1 <= sCnt <= 16` queries and `nBlks <= 2048` blocks/query,
    the worst-case disjoint union never exceeds `max_u_blks = min(32768, max(nBlks, sCnt * nBlks))`. -/
theorem qmask_max_union_bound (sCnt nBlks : Nat)
    (hs_pos : 1 ≤ sCnt) (hs : sCnt ≤ kP5QmaskMaxGrpSize) (hn : nBlks ≤ kP5CandTopKBlocks) :
    sCnt * nBlks ≤ kP5QmaskMaxUBlks ∧
    sCnt * nBlks ≤ qmaskMaxUnion sCnt nBlks := by
  unfold kP5QmaskMaxGrpSize kP5CandTopKBlocks kP5QmaskMaxUBlks qmaskMaxUnion at *
  have hprod : sCnt * nBlks ≤ 16 * 2048 := Nat.mul_le_mul hs hn
  have hle : nBlks ≤ sCnt * nBlks := by
    calc nBlks = 1 * nBlks := (Nat.one_mul nBlks).symm
      _ ≤ sCnt * nBlks := Nat.mul_le_mul_right nBlks hs_pos
  constructor
  · exact hprod
  · dsimp only [qmaskMaxUnion, kP5QmaskMaxUBlks]
    omega

-- ============================================================================
-- 4. SLC-Optimal 214 MiB Prefill Ring & Streaming Fallback Bounds
-- ============================================================================

def p5PrefillScratchBytes (sTile : Nat) (doBlocks : Bool) : Nat :=
  let keyRings :=
    sTile * kP5PrefillSK * kP5PrefillGtCap * (2 + 4) +
    sTile * kP5PrefillSK * kP5PrefillEqCap * 4 +
    sTile * kP5PrefillSK * 2 * 4 +
    sTile * 2 + 65536
  if doBlocks then
    let blkRings :=
      sTile * kP5PrefillSK * kP5PrefillBgtCap * (2 + 4) +
      sTile * kP5PrefillSK * kP5PrefillBeqCap * 4 +
      sTile * kP5PrefillSK * 2 * 4 +
      sTile * 2 + 65536
    keyRings + blkRings
  else keyRings

theorem prefill_ring_within_214mib :
    p5PrefillScratchBytes kP5PrefillTileNoBlocks false ≤ kP5RingBudgetBytes ∧
    p5PrefillScratchBytes kP5PrefillTileBlocks true ≤ kP5RingBudgetBytes ∧
    p5PrefillScratchBytes kP5PrefillTileNoBlocks false = 177137664 ∧
    p5PrefillScratchBytes kP5PrefillTileBlocks true = 224389120 := by
  decide

/-- Streaming verify fallback parameters `fb_sk = min(32, 1024 / qc)` and
    `fb_mt = if qc >= 128 then 1 else 128 / qc` keep `idx_split_hist` and
    `idx_lo_hists` within `1.0 MiB` (`<= 1024`, i.e., `1024 * 256 * 4 B`). -/
def streamFbSk (qc : Nat) : Nat := max 1 (min 32 (1024 / qc))
def streamFbMt (qc : Nat) : Nat := if qc ≥ 128 then 1 else max 1 (128 / qc)

theorem stream_verify_fallback_bounded (qc : Nat) (h1 : 1 ≤ qc) (h2 : qc ≤ 1024) :
    qc * streamFbSk qc ≤ 1024 ∧ qc * streamFbMt qc ≤ 1024 := by
  unfold streamFbSk streamFbMt
  constructor
  · have hq : min 32 (1024 / qc) ≤ 1024 / qc := Nat.min_le_right _ _
    by_cases hpos : 1 ≤ min 32 (1024 / qc)
    · have hm : max 1 (min 32 (1024 / qc)) = min 32 (1024 / qc) := Nat.max_eq_right hpos
      rw [hm]
      calc qc * min 32 (1024 / qc) ≤ qc * (1024 / qc) := Nat.mul_le_mul_left qc hq
        _ ≤ 1024 := Nat.mul_div_le 1024 qc
    · have hm : max 1 (min 32 (1024 / qc)) = 1 := by omega
      rw [hm, Nat.mul_one]
      exact h2
  · by_cases hbig : qc ≥ 128
    · rw [ite_eq_left hbig, Nat.mul_one]
      exact h2
    · rw [ite_eq_right hbig]
      have hdiv_pos : 1 ≤ 128 / qc := (Nat.le_div_iff_mul_le (by omega)).2 (by omega)
      have hm : max 1 (128 / qc) = 128 / qc := Nat.max_eq_right hdiv_pos
      rw [hm]
      calc qc * (128 / qc) ≤ 128 := Nat.mul_div_le 128 qc
        _ ≤ 1024 := by omega

/-- `max_q_fb = cap_bytes / (p_stride * 2)` keeps chunked `idx_scores_u16` strictly `<= 128 MiB`. -/
theorem p5_scores_cap_128mib_wave_safe (pStride : Nat) (hp : 1 ≤ pStride) :
    (kP5VerifyScoresCapB / (pStride * 2)) * (pStride * 2) ≤ kP5VerifyScoresCapB := by
  have hpos : 0 < pStride * 2 := by omega
  calc (kP5VerifyScoresCapB / (pStride * 2)) * (pStride * 2)
      = (pStride * 2) * (kP5VerifyScoresCapB / (pStride * 2)) := Nat.mul_comm _ _
    _ ≤ kP5VerifyScoresCapB := Nat.mul_div_le kP5VerifyScoresCapB (pStride * 2)

-- ============================================================================
-- 5. 8-Slab Coverage, 144 B Merge ABI, & Disjoint Indirect-Arg Wave Slot
-- ============================================================================

/-- Expanding `max_slabs` from `4 -> 8` covers all `655,360` reference pages even at
    `idx_slab_shift = 17` (`131,072` pages/slab), whereas legacy `4` slabs only reached `524,288`. -/
theorem p1_slab_max_8_covers_shift17 :
    kP5IdxSlabMax * (2 ^ kP5IdxSlabShift17) ≥ kP5MaxRefPages ∧
    4 * (2 ^ kP5IdxSlabShift17) < kP5MaxRefPages := by
  decide

/-- Exact `V41VerifyMergeStagedIdxArgs` size: 14 uint64 pointers + 8 uint32 fields = 144 B.
    Layout matches `p1_barriers_common.metal:1953-1976` (`static_assert(sizeof == 144u)`)
    and `v41_integrated_forward_impl.h:318` (`V41VerifyMergeStagedIdxArgsHost`):
      `[0..112)` 14x uint64_t pointers (idx_q_ptr..tree_depth_ptr),
      `[112..144)` 8x uint32_t scalars (M, B, R_uniform, ratio, P_stride, kv_src_idx, is_cand_src, _pad0). -/
theorem merge_staged_idx_args_144b :
    14 * 8 + 8 * 4 = 144 := by
  decide

/-- Exact non-overlapping byte layout inside each 512 B per-wave `param_buf` slot:
    `[0..324)` params+hist_u32, `[336..340)` `ovf_ring_addr`, `[384..468)` `ovf_ind_addr[7]`. -/
theorem ovf_ind_disjoint_from_param_payload :
    320 + 4 ≤ 336 ∧
    336 % 16 = 0 ∧
    336 + 4 ≤ 384 ∧
    384 % 128 = 0 ∧
    384 + 7 * 12 ≤ 512 := by
  decide

end V41Formal.P5QmaskStreaming
