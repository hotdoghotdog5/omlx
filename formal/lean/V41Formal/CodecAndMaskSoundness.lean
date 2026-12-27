/-!
  V41Formal.CodecAndMaskSoundness
  1-to-1 formal invariants mirroring:
    - C4 [113..128] 4-bit inline 128B (4,224 B/tile) & B2 {119..122} 2-bit (8,320 B/tile) MoE
    - ECF4 7-slab superblock-64 partition & <= 11.50 GiB paired <= 23.00 GiB (#4211)
    - SplitZip-12b unified lm_head tile_esc_off[161,601]
    - MoE top-6 routing bounds (0 <= id < 384)
    - Chunked-prefill causal mask & SWA-128 window exactness
    - P5 post-candidate reg_keys[32] capacity bound (n_blks <= 2048)
-/

namespace V41Formal.CodecMask

def kDim              : Nat := 5120
def kMoeInter         : Nat := 2304
def kNumExperts       : Nat := 384
def kTopK             : Nat := 6
def kVocabSize        : Nat := 129280
def kC4ExpBase        : Nat := 113
def kB2ScaleBase      : Nat := 119
def kC4TileBytes      : Nat := 4224
def kB2TileBytes      : Nat := 8320
def kC4W13Nt          : Nat := 72
def kC4W13Kt          : Nat := 40
def kC4W2Nt           : Nat := 80
def kC4W2Kt           : Nat := 18
def kHeadTileEscCount : Nat := 161601
def kCandTopKBlocks   : Nat := 2048
def kIdxTopK          : Nat := 512
def kWinSize          : Nat := 128
def kEngramSlabs      : Nat := 7
def kEngramSbRows     : Nat := 64
def kEngramL1Rows     : Nat := 384006168
def kEngramL14Rows    : Nat := 384016682
def kMaxSetBytes      : Nat := 23 * (2 ^ 30)          -- 23 GiB (#4211)
def kMaxHalfSetBytes  : Nat := kMaxSetBytes / 2       -- 11.500 GiB

-- 1. C4 [113..128] 4-bit scale bijection, B2 {119..122} 2-bit + escape, & tile geometry
def c4Encode (sc : Nat) : Nat := sc - kC4ExpBase
def c4Decode (code : Nat) : Nat := code + kC4ExpBase

theorem c4_roundtrip {sc : Nat} (hlo : kC4ExpBase ≤ sc) (hhi : sc ≤ kC4ExpBase + 15) :
    c4Encode sc < 16 ∧ c4Decode (c4Encode sc) = sc := by
  unfold c4Encode c4Decode kC4ExpBase at *
  omega

-- B2 2-bit inline {119..122} + Post-K-Loop Delta CSR override exact roundtrip
def b2InRange (sc : Nat) : Bool :=
  decide (kB2ScaleBase ≤ sc && sc ≤ kB2ScaleBase + 3)

def b2EncodeCode (sc : Nat) : Nat :=
  if b2InRange sc then sc - kB2ScaleBase else 0

def b2DecodeWithEscape (code : Nat) (esc : Option Nat) : Nat :=
  match esc with
  | some exactSc => exactSc
  | none         => code + kB2ScaleBase

theorem b2_roundtrip_exact (sc : Nat) :
    b2EncodeCode sc < 4 ∧
    b2DecodeWithEscape (b2EncodeCode sc) (if b2InRange sc then none else some sc) = sc := by
  unfold b2EncodeCode b2DecodeWithEscape b2InRange kB2ScaleBase at *
  by_cases h : 119 ≤ sc ∧ sc ≤ 122
  · simp [h]
    omega
  · simp [h]

theorem c4_grid_exact :
    kC4W13Nt * 32 = kMoeInter ∧
    kC4W13Kt * 128 = kDim ∧
    kC4W2Nt * 64 = kDim ∧
    kC4W2Kt * 128 = kMoeInter ∧
    kC4TileBytes = 128 + 4096 ∧
    kB2TileBytes = 128 + 8192 := by decide

-- Full 384-expert C4 W13 pool is 4,671,406,080 B (> 2^32!), proving 64-bit addressing is mandatory!
theorem c4W13FullBytes_exceeds_uint32 :
    kNumExperts * kC4W13Nt * kC4W13Kt * kC4TileBytes > 2 ^ 32 := by decide

-- C4 W13 tile byte offset strictly in bounds & injective over [384][72][40][4224 B]
def c4W13TileByteOffset (e nt kt : Nat) : Nat :=
  ((e * kC4W13Nt + nt) * kC4W13Kt + kt) * kC4TileBytes

theorem c4W13TileByteOffset_in_bounds
    {e nt kt : Nat}
    (he : e < kNumExperts) (hnt : nt < kC4W13Nt) (hkt : kt < kC4W13Kt) :
    c4W13TileByteOffset e nt kt + kC4TileBytes ≤
      kNumExperts * kC4W13Nt * kC4W13Kt * kC4TileBytes := by
  unfold c4W13TileByteOffset kNumExperts kC4W13Nt kC4W13Kt kC4TileBytes at *
  omega

theorem c4W13TileByteOffset_injective
    {e1 e2 nt1 nt2 kt1 kt2 : Nat}
    (_he1 : e1 < kNumExperts) (_he2 : e2 < kNumExperts)
    (hnt1 : nt1 < kC4W13Nt) (hnt2 : nt2 < kC4W13Nt)
    (hkt1 : kt1 < kC4W13Kt) (hkt2 : kt2 < kC4W13Kt)
    (heq : c4W13TileByteOffset e1 nt1 kt1 = c4W13TileByteOffset e2 nt2 kt2) :
    e1 = e2 ∧ nt1 = nt2 ∧ kt1 = kt2 := by
  unfold c4W13TileByteOffset kNumExperts kC4W13Nt kC4W13Kt kC4TileBytes at *
  omega

-- C4 W2 tile byte offset strictly in bounds & injective over [384][80][18][4224 B]
def c4W2TileByteOffset (e nt kt : Nat) : Nat :=
  ((e * kC4W2Nt + nt) * kC4W2Kt + kt) * kC4TileBytes

theorem c4W2TileByteOffset_in_bounds
    {e nt kt : Nat}
    (he : e < kNumExperts) (hnt : nt < kC4W2Nt) (hkt : kt < kC4W2Kt) :
    c4W2TileByteOffset e nt kt + kC4TileBytes ≤
      kNumExperts * kC4W2Nt * kC4W2Kt * kC4TileBytes := by
  unfold c4W2TileByteOffset kNumExperts kC4W2Nt kC4W2Kt kC4TileBytes at *
  omega

theorem c4W2TileByteOffset_injective
    {e1 e2 nt1 nt2 kt1 kt2 : Nat}
    (_he1 : e1 < kNumExperts) (_he2 : e2 < kNumExperts)
    (hnt1 : nt1 < kC4W2Nt) (hnt2 : nt2 < kC4W2Nt)
    (hkt1 : kt1 < kC4W2Kt) (hkt2 : kt2 < kC4W2Kt)
    (heq : c4W2TileByteOffset e1 nt1 kt1 = c4W2TileByteOffset e2 nt2 kt2) :
    e1 = e2 ∧ nt1 = nt2 ∧ kt1 = kt2 := by
  unfold c4W2TileByteOffset kNumExperts kC4W2Nt kC4W2Kt kC4TileBytes at *
  omega

-- 2. SplitZip-12b unified lm_head tile_esc_off[161,601] grid bijection
def headTileId (nt kt : Nat) : Nat :=
  nt * (kDim / 128) + kt

theorem headTileGrid_exact :
    (kVocabSize / 32) * (kDim / 128) + 1 = kHeadTileEscCount := by decide

theorem headTileId_in_bounds {nt kt : Nat}
    (hnt : nt < kVocabSize / 32) (hkt : kt < kDim / 128) :
    headTileId nt kt + 1 < kHeadTileEscCount := by
  unfold headTileId kVocabSize kDim kHeadTileEscCount at *
  omega

theorem headTileId_injective {nt1 nt2 kt1 kt2 : Nat}
    (_hnt1 : nt1 < kVocabSize / 32) (_hnt2 : nt2 < kVocabSize / 32)
    (hkt1 : kt1 < kDim / 128) (hkt2 : kt2 < kDim / 128)
    (heq : headTileId nt1 kt1 = headTileId nt2 kt2) :
    nt1 = nt2 ∧ kt1 = kt2 := by
  unfold headTileId kVocabSize kDim at *
  omega

-- 3. ECF4 7-slab superblock-64 row-bound partition & paired <= 23 GiB (#4211)
def engramSlabBound (nRows s : Nat) : Nat :=
  if s = 0 then 0
  else if s ≥ kEngramSlabs then nRows
  else
    let totalSb := (nRows + kEngramSbRows - 1) / kEngramSbRows
    let sb := (totalSb * s) / kEngramSlabs
    min (sb * kEngramSbRows) nRows

theorem engramSlabBound_zero (nRows : Nat) :
    engramSlabBound nRows 0 = 0 := by
  simp [engramSlabBound]

theorem engramSlabBound_last (nRows : Nat) :
    engramSlabBound nRows kEngramSlabs = nRows := by
  simp [engramSlabBound, kEngramSlabs]

theorem engramSlabBound_mono (nRows : Nat) (s : Nat) (hs : s < kEngramSlabs) :
    engramSlabBound nRows s ≤ engramSlabBound nRows (s + 1) := by
  unfold engramSlabBound kEngramSlabs kEngramSbRows at *
  by_cases h0 : s = 0
  · simp [h0]
  · have hge : ¬(s ≥ 7) := by omega
    have h0' : s + 1 ≠ 0 := by omega
    simp only [h0, hge, h0', ↓reduceIte]
    by_cases hge' : s + 1 ≥ 7
    · simp only [hge', ↓reduceIte]
      exact Nat.min_le_right _ _
    · simp only [hge', ↓reduceIte]
      have hmul : (nRows + 64 - 1) / 64 * s ≤ (nRows + 64 - 1) / 64 * (s + 1) :=
        Nat.mul_le_mul_left _ (Nat.le_succ s)
      have hdiv : (nRows + 64 - 1) / 64 * s / 7 ≤ (nRows + 64 - 1) / 64 * (s + 1) / 7 :=
        Nat.div_le_div_right hmul
      have hsc : (nRows + 64 - 1) / 64 * s / 7 * 64 ≤ (nRows + 64 - 1) / 64 * (s + 1) / 7 * 64 :=
        Nat.mul_le_mul_right 64 hdiv
      omega

theorem engramSlabBound_aligned64 (nRows s : Nat)
    (hs1 : 0 < s) (hs2 : s < kEngramSlabs)
    (hfit : (((nRows + kEngramSbRows - 1) / kEngramSbRows) * s / kEngramSlabs) * kEngramSbRows ≤ nRows) :
    engramSlabBound nRows s % kEngramSbRows = 0 := by
  unfold engramSlabBound
  have h0 : s ≠ 0 := Nat.ne_of_gt hs1
  have hge : ¬(s ≥ kEngramSlabs) := Nat.not_le_of_lt hs2
  simp [h0, hge, Nat.min_eq_left hfit]

-- Paired L1[s] + L14[s] residency set <= 23 GiB (#4211) when each table slab <= 11.500 GiB
theorem paired_engram_set_under_23gib
    {l1Bytes l14Bytes : Nat}
    (h1 : l1Bytes ≤ kMaxHalfSetBytes)
    (h2 : l14Bytes ≤ kMaxHalfSetBytes) :
    l1Bytes + l14Bytes ≤ kMaxSetBytes := by
  unfold kMaxHalfSetBytes kMaxSetBytes at *
  omega

-- Real 1214 L1/L14 92 B/row pre-alloc proof: ALL 7 slabs of L1 AND ALL 7 slabs of L14 fit <= 11.500 GiB!
def ecf4SlabAllocBytes (slabRows : Nat) : Nat :=
  slabRows * 128 + (slabRows * 92 + 64) + ((slabRows + 63) / 64 + 1) * 8 + slabRows * 2 + slabRows

theorem real_l14_slab_fits_half_set :
    ecf4SlabAllocBytes 54859520 ≤ kMaxHalfSetBytes := by decide

theorem all_real_l1_and_l14_slabs_fit_half_set :
    (∀ s, s < kEngramSlabs →
      ecf4SlabAllocBytes (engramSlabBound kEngramL1Rows (s + 1) - engramSlabBound kEngramL1Rows s) ≤ kMaxHalfSetBytes) ∧
    (∀ s, s < kEngramSlabs →
      ecf4SlabAllocBytes (engramSlabBound kEngramL14Rows (s + 1) - engramSlabBound kEngramL14Rows s) ≤ kMaxHalfSetBytes) := by
  decide

-- 4. MoE top-k routing bounds & slot injectivity (non-trivial!)
def moeRouteSlot (tok k : Nat) : Nat := tok * kTopK + k

theorem moe_routing_index_in_bounds
    {tok k : Nat}
    (htok : tok < 8192) (hk : k < kTopK) :
    moeRouteSlot tok k < 8192 * kTopK := by
  unfold moeRouteSlot kTopK at *
  omega

theorem moe_routing_index_injective
    {t1 t2 k1 k2 : Nat}
    (hk1 : k1 < kTopK) (hk2 : k2 < kTopK)
    (heq : moeRouteSlot t1 k1 = moeRouteSlot t2 k2) :
    t1 = t2 ∧ k1 = k2 := by
  unfold moeRouteSlot kTopK at *
  omega

-- 5. Chunked-prefill causal mask, SWA-128 window, & P5 ratio=0-safe causal visibility
def causalMask (kvOffset q k : Nat) : Bool :=
  decide (k ≤ q + kvOffset)

theorem causalMask_iff (kvOffset q k : Nat) :
    causalMask kvOffset q k = true ↔ k ≤ q + kvOffset := by
  simp [causalMask]

theorem causalMask_diagonal_visible (kvOffset q : Nat) :
    causalMask kvOffset q (q + kvOffset) = true := by
  simp [causalMask]

theorem causalMask_future_masked (kvOffset q k : Nat) (hfuture : k > q + kvOffset) :
    causalMask kvOffset q k = false := by
  unfold causalMask
  simp [Nat.not_le_of_gt hfuture]

theorem causalMask_monotone_in_q (kvOffset q1 q2 k : Nat)
    (hq : q1 ≤ q2) (hvis : causalMask kvOffset q1 k = true) :
    causalMask kvOffset q2 k = true := by
  unfold causalMask at *
  simp only [decide_eq_true_eq] at *
  omega

def swaCausalMask (kvOffset winLen q k : Nat) : Bool :=
  causalMask kvOffset q k && decide (q + kvOffset < k + winLen)

theorem swaCausalMask_implies_causal_and_window (kvOffset winLen q k : Nat)
    (h : swaCausalMask kvOffset winLen q k = true) :
    k ≤ q + kvOffset ∧ (q + kvOffset) - k < winLen := by
  unfold swaCausalMask causalMask at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  omega

def p5CausalVisible (qPos ratio poolCap : Nat) : Nat :=
  if ratio > 0 then min poolCap ((qPos + 1) / ratio) else 0

theorem p5CausalVisible_ratio0_zero (qPos poolCap : Nat) :
    p5CausalVisible qPos 0 poolCap = 0 := by
  simp [p5CausalVisible]

theorem p5CausalVisible_bounded (qPos ratio poolCap : Nat) :
    p5CausalVisible qPos ratio poolCap ≤ poolCap := by
  unfold p5CausalVisible
  split
  · exact Nat.min_le_left _ _
  · exact Nat.zero_le _

-- 6. P5 post-candidate select512 reg_keys[32] thread-local capacity bound
--    Mirrors p5_indexer_w0p1v2.metal:1895-1900 (NO runtime guard if n_blks > 2048!)
def p5Select512Cnt (nBlks tid : Nat) : Nat :=
  let n := nBlks * 8
  (n * (tid + 1)) / 512 - (n * tid) / 512

theorem p5Select512Cnt_fits_reg32 {nBlks tid : Nat} (hn : nBlks ≤ kCandTopKBlocks) :
    p5Select512Cnt nBlks tid ≤ 32 := by
  unfold p5Select512Cnt kCandTopKBlocks at *
  dsimp only
  have h1 : nBlks * 8 * (tid + 1) = nBlks * 8 * tid + nBlks * 8 := by
    rw [Nat.mul_add, Nat.mul_one]
  have h2 : nBlks * 8 ≤ 512 * 32 := by omega
  have h3 : nBlks * 8 * tid + nBlks * 8 ≤ nBlks * 8 * tid + 512 * 32 :=
    Nat.add_le_add_left h2 _
  have h4 : (nBlks * 8 * tid + nBlks * 8) / 512 ≤ (nBlks * 8 * tid + 512 * 32) / 512 :=
    Nat.div_le_div_right h3
  have h5 : (nBlks * 8 * tid + 512 * 32) / 512 = nBlks * 8 * tid / 512 + 32 := by
    rw [Nat.add_mul_div_left _ _ (by decide : 0 < 512)]
  rw [h1]
  omega

-- Refutes safety when n_blks = 2049 (thread-local stack overflow on reg_keys[32]!)
theorem p5Select512_overflows_above_2048 :
    p5Select512Cnt 2049 511 > 32 := by decide

-- 7. Track B (TB-3) Strictly Opt-In Engram Codecs & MoE q3_g64 Exact Byte / Pack Invariants
--    Mirrors codecs/tb3_engram_codecs.h, moe/tb3_moe_q3_g64.h, & RT1-D2-24 exact overturn.
def kTb3Q3G64TileBytes       : Nat := 3584
def kTb3Q3G64W13LayerBytes   : Nat := kNumExperts * kC4W13Nt * kC4W13Kt * kTb3Q3G64TileBytes
def kTb3Q3G64W2LayerBytes    : Nat := kNumExperts * kC4W2Nt * kC4W2Kt * kTb3Q3G64TileBytes
def kTb3Q3G64Total40LBytes   : Nat := 40 * (kTb3Q3G64W13LayerBytes + kTb3Q3G64W2LayerBytes)
def kTb3EngramTotalRows      : Nat := kEngramL1Rows + kEngramL14Rows
def kTb3Fp6RowBytes          : Nat := 192
def kTb3Fp6NzResidencySets   : Nat := 6
def kTb3Q5G256RowBytes       : Nat := 164
def kTb3Q4G64RowBytes        : Nat := 144

def tb3Fp6NzFullBytes : Nat :=
  kTb3EngramTotalRows * kTb3Fp6RowBytes + (kEngramL1Rows + 3) / 4 + (kEngramL14Rows + 3) / 4

def tb3Q3G64W13TileByteOffset (e nt kt : Nat) : Nat :=
  ((e * kC4W13Nt + nt) * kC4W13Kt + kt) * kTb3Q3G64TileBytes

def tb3Q3G64W2TileByteOffset (e nt kt : Nat) : Nat :=
  ((e * kC4W2Nt + nt) * kC4W2Kt + kt) * kTb3Q3G64TileBytes

-- Exact 40L MoE q3_g64 byte total = 237,817,036,800 B = 221.484375 GiB (RT1-D2-24 exact overturn!).
theorem tb3_q3_g64_exact_40l_bytes :
    kTb3Q3G64TileBytes = 512 + 3072 ∧
    kTb3Q3G64W13LayerBytes = 3963617280 ∧
    kTb3Q3G64W2LayerBytes = 1981808640 ∧
    kTb3Q3G64Total40LBytes = 237817036800 ∧
    kTb3Q3G64Total40LBytes * 64 = 14175 * (2 ^ 30) := by decide

-- Exact RT1-D2-24 savings: 2c default (276,040,886,272 B) - q3_g64 > 35.59 GiB (and < 35.61 GiB).
theorem tb3_q3_g64_saves_35_60_gib_vs_2c :
    276040886272 - kTb3Q3G64Total40LBytes = 38223849472 ∧
    38223849472 * 100 > 3559 * (2 ^ 30) ∧
    38223849472 * 100 < 3561 * (2 ^ 30) := by decide

-- FP6_E2M3_nz_03125 fits cleanly inside 6 residency sets (per-slab <= kMaxSetBytes, mlx#4211) & saves > 20 GiB vs ECF4!
theorem tb3_fp6_e2m3_nz_fits_6_sets :
    (tb3Fp6NzFullBytes + kTb3Fp6NzResidencySets - 1) / kTb3Fp6NzResidencySets ≤ kMaxSetBytes ∧
    tb3Fp6NzFullBytes ≤ kTb3Fp6NzResidencySets * kMaxSetBytes ∧
    tb3Fp6NzFullBytes < 138 * (2 ^ 30) ∧
    tb3Fp6NzFullBytes > 137 * (2 ^ 30) := by decide

-- q3_g64 W13 tile byte offset strictly in bounds & injective over [384][72][40][3584 B]
theorem tb3_q3_g64_w13_offset_in_bounds
    {e nt kt : Nat}
    (he : e < kNumExperts) (hnt : nt < kC4W13Nt) (hkt : kt < kC4W13Kt) :
    tb3Q3G64W13TileByteOffset e nt kt + kTb3Q3G64TileBytes ≤ kTb3Q3G64W13LayerBytes := by
  unfold tb3Q3G64W13TileByteOffset kTb3Q3G64W13LayerBytes kNumExperts kC4W13Nt kC4W13Kt kTb3Q3G64TileBytes at *
  omega

theorem tb3_q3_g64_w13_offset_injective
    {e₁ nt₁ kt₁ e₂ nt₂ kt₂ : Nat}
    (hnt₁ : nt₁ < kC4W13Nt) (hkt₁ : kt₁ < kC4W13Kt)
    (hnt₂ : nt₂ < kC4W13Nt) (hkt₂ : kt₂ < kC4W13Kt)
    (heq : tb3Q3G64W13TileByteOffset e₁ nt₁ kt₁ = tb3Q3G64W13TileByteOffset e₂ nt₂ kt₂) :
    e₁ = e₂ ∧ nt₁ = nt₂ ∧ kt₁ = kt₂ := by
  unfold tb3Q3G64W13TileByteOffset kC4W13Nt kC4W13Kt kTb3Q3G64TileBytes at *
  omega

theorem tb3_q3_g64_w2_offset_in_bounds
    {e nt kt : Nat}
    (he : e < kNumExperts) (hnt : nt < kC4W2Nt) (hkt : kt < kC4W2Kt) :
    tb3Q3G64W2TileByteOffset e nt kt + kTb3Q3G64TileBytes ≤ kTb3Q3G64W2LayerBytes := by
  unfold tb3Q3G64W2TileByteOffset kTb3Q3G64W2LayerBytes kNumExperts kC4W2Nt kC4W2Kt kTb3Q3G64TileBytes at *
  omega

-- 7. NP-11 (RT1-D1-26): NEON u64 ECF4 pair-LUT & FP8 nibble/exp split bit-exactness vs scalar!
def ecf4SymLen (sym : Nat) : Nat :=
  if sym = 13 || sym = 14 then 2
  else if sym = 12 || sym = 11 || sym = 15 then 3
  else if sym = 10 then 4
  else if sym = 9 || sym = 8 then 6
  else 8

def ecf4PairLen (e0 e1 : Nat) : Nat :=
  ecf4SymLen e0 + ecf4SymLen e1

/-- Every pair `(e0, e1) in [0..15] x [0..15]` has `4 <= pair_len <= 16`, proving that a 64-bit
    bit accumulator (`nb < 32` before shift) NEVER overflows (`nb + pair_len <= 47 < 64`)! -/
theorem ecf4_pair_len_fits_u64_bitbuf :
    ∀ e0 < 16, ∀ e1 < 16, 4 ≤ ecf4PairLen e0 e1 ∧ ecf4PairLen e0 e1 ≤ 16 ∧ 31 + ecf4PairLen e0 e1 < 64 := by
  decide

/-- Scalar vs NEON nibble-extract `(w >> 4 & 8) | (w & 7)` + exponent `(w >> 3) & 15`
    bijectively reconstructs every byte `w in 0..255` with 0 bit diffs! -/
def ecf4SplitNibble (w : Nat) : Nat := ((w / 128) % 2) * 8 + (w % 8)
def ecf4SplitExp    (w : Nat) : Nat := (w / 8) % 16
def ecf4Reconstruct (nib exp : Nat) : Nat := ((nib / 8) * 128) + (exp * 8) + (nib % 8)

theorem ecf4_neon_split_reconstruct_bijective :
    ∀ w < 256, ecf4SplitNibble w < 16 ∧ ecf4SplitExp w < 16 ∧
      ecf4Reconstruct (ecf4SplitNibble w) (ecf4SplitExp w) = w := by
  intro w hw
  unfold ecf4Reconstruct ecf4SplitNibble ecf4SplitExp
  omega

-- 7. NP-6 Unified lm_head: draft-head enum separation, streaming GEMV blocks,
--    int4b[-8..7] g_pad/footprint & Set 12 Option D <= 23 GiB (#4211), and Track A T=0 guard
def kDraftHeadQ4G32FullVocab    : Nat := 0
def kDraftHeadSplitZip12Exact   : Nat := 1
def kDraftHeadQ8FullVocab       : Nat := 2
def kDraftHeadMxfp4G32FullVocab : Nat := 3

theorem np6_draft_head_enum_disjoint :
    kDraftHeadQ4G32FullVocab    ≠ kDraftHeadSplitZip12Exact   ∧
    kDraftHeadQ4G32FullVocab    ≠ kDraftHeadQ8FullVocab       ∧
    kDraftHeadQ4G32FullVocab    ≠ kDraftHeadMxfp4G32FullVocab ∧
    kDraftHeadSplitZip12Exact   ≠ kDraftHeadQ8FullVocab       ∧
    kDraftHeadSplitZip12Exact   ≠ kDraftHeadMxfp4G32FullVocab ∧
    kDraftHeadQ8FullVocab       ≠ kDraftHeadMxfp4G32FullVocab ∧
    kDraftHeadMxfp4G32FullVocab = 3 := by decide

def np6StreamingGemvBlocks (batchM vocabN : Nat) : Nat :=
  let tgRows := if batchM ≤ 8 then 16 else 8
  (vocabN + tgRows - 1) / tgRows

theorem np6_streaming_gemv_blocks_1214 :
    (∀ m, 1 ≤ m → m ≤ 8 → np6StreamingGemvBlocks m kVocabSize = 8080) ∧
    (∀ m, 9 ≤ m → m ≤ 12 → np6StreamingGemvBlocks m kVocabSize = 16160) := by
  constructor
  · intro m _ hm8
    simp [np6StreamingGemvBlocks, hm8, kVocabSize]
  · intro m hm9 hm12
    have hnot : ¬(m ≤ 8) := by omega
    simp [np6StreamingGemvBlocks, hnot, kVocabSize]

def np6Int4bGPad (kCols groupSize : Nat) : Nat :=
  let ng := kCols / groupSize
  ((ng + 63) / 64) * 64

def np6Int4bFootprintBytes (nRows kCols groupSize : Nat) : Nat :=
  let ng := kCols / groupSize
  let gp := np6Int4bGPad kCols groupSize
  nRows * (kCols / 2) + ng * nRows * 2 + ng * nRows * 2 + nRows * gp * 2

theorem np6_int4b_gpad_exact :
    np6Int4bGPad kDim 32 = 192 ∧
    np6Int4bGPad kDim 64 = 128 ∧
    np6Int4bGPad kDim 128 = 64 := by decide

theorem np6_int4b_g128_and_dual_head_fit_set12 :
    np6Int4bFootprintBytes kVocabSize kDim 128 = 368189440 ∧
    np6Int4bFootprintBytes kVocabSize kDim 64  = 405422080 ∧
    np6Int4bFootprintBytes kVocabSize kDim 32  = 463339520 ∧
    -- Base Set 12 (22.25 GiB worst-case w/ SZ7 + Q4 g32 draft) + int4b_g128 (368,189,440 B) <= 23 GiB (#4211)
    23890755584 + np6Int4bFootprintBytes kVocabSize kDim 128 ≤ kMaxSetBytes := by decide

def np6AllowT0Shortlist
    (set12Opt groupSize batchM : Nat)
    (tempIsZero topPIsFullOrUnset minPIsZero topKLe32 noLogprobs noGrammar : Bool) : Bool :=
  decide (set12Opt ≠ 0 ∧ 1 ≤ batchM ∧ batchM ≤ 256) &&
  tempIsZero && topPIsFullOrUnset && minPIsZero && topKLe32 && noLogprobs && noGrammar &&
  decide (groupSize = 32 ∧ batchM ≤ 64 ∨ groupSize = 64 ∨ groupSize = 128)

theorem np6_t0_guard_never_allows_stochastic_or_g32_gt64
    (set12Opt groupSize batchM : Nat)
    (tempIsZero topPIsFullOrUnset minPIsZero topKLe32 noLogprobs noGrammar : Bool) :
    (set12Opt = 0 →
      np6AllowT0Shortlist set12Opt groupSize batchM tempIsZero topPIsFullOrUnset minPIsZero topKLe32 noLogprobs noGrammar = false) ∧
    (batchM = 0 →
      np6AllowT0Shortlist set12Opt groupSize batchM tempIsZero topPIsFullOrUnset minPIsZero topKLe32 noLogprobs noGrammar = false) ∧
    (batchM > 256 →
      np6AllowT0Shortlist set12Opt groupSize batchM tempIsZero topPIsFullOrUnset minPIsZero topKLe32 noLogprobs noGrammar = false) ∧
    (groupSize ≠ 32 → groupSize ≠ 64 → groupSize ≠ 128 →
      np6AllowT0Shortlist set12Opt groupSize batchM tempIsZero topPIsFullOrUnset minPIsZero topKLe32 noLogprobs noGrammar = false) ∧
    (tempIsZero = false →
      np6AllowT0Shortlist set12Opt groupSize batchM tempIsZero topPIsFullOrUnset minPIsZero topKLe32 noLogprobs noGrammar = false) ∧
    (topPIsFullOrUnset = false →
      np6AllowT0Shortlist set12Opt groupSize batchM tempIsZero topPIsFullOrUnset minPIsZero topKLe32 noLogprobs noGrammar = false) ∧
    (minPIsZero = false →
      np6AllowT0Shortlist set12Opt groupSize batchM tempIsZero topPIsFullOrUnset minPIsZero topKLe32 noLogprobs noGrammar = false) ∧
    (topKLe32 = false →
      np6AllowT0Shortlist set12Opt groupSize batchM tempIsZero topPIsFullOrUnset minPIsZero topKLe32 noLogprobs noGrammar = false) ∧
    (noLogprobs = false →
      np6AllowT0Shortlist set12Opt groupSize batchM tempIsZero topPIsFullOrUnset minPIsZero topKLe32 noLogprobs noGrammar = false) ∧
    (noGrammar = false →
      np6AllowT0Shortlist set12Opt groupSize batchM tempIsZero topPIsFullOrUnset minPIsZero topKLe32 noLogprobs noGrammar = false) ∧
    (groupSize = 32 → batchM > 64 →
      np6AllowT0Shortlist set12Opt groupSize batchM tempIsZero topPIsFullOrUnset minPIsZero topKLe32 noLogprobs noGrammar = false) := by
  unfold np6AllowT0Shortlist
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro h; simp [h]
  · intro h; simp [h]
  · intro h
    have hgt : ¬(batchM ≤ 256) := by omega
    simp [hgt]
  · intro h32 h64 h128; simp [h32, h64, h128]
  · intro h; simp [h]
  · intro h; simp [h]
  · intro h; simp [h]
  · intro h; simp [h]
  · intro h; simp [h]
  · intro h; simp [h]
  · intro hgs hgt
    have hfalse : ¬(batchM ≤ 64) := by omega
    simp [hgs, hfalse]

-- Soundness of the NP-6 per-block max-dropped logit (`block_v5`) margin certificate
-- WITH explicit Stage-1 int4b quantization-error bridge `eps >= 0`:
-- Stage-1 int4b logits are approximate (NOT bit-exact with exact SplitZip-12b).
-- `tau` (default 2.0) is empirically calibrated under Track A Gate 2 Option A KLD to
-- bound `2 * eps`. Whenever `|q_hat(i) - q_exact(i)| <= eps` for Stage-1 vs exact SZ12
-- logits and `tau >= 2 * eps`, a passing `block_v5` margin certificate proves:
--   1. `qExact0 >= qExactKeptOut` for every kept candidate outside the top-32, AND
--   2. `qExact0 >  qExactDropped` strictly for every dropped 5th+ candidate in any block
--      (including 64/128 tied-at-max entries in a single block!).
def np6BlockV5CertPasses
    (selV0 selV31 maxBlockV5 tau : Int)
    (hasV5 eqOverflow v5Bad : Bool) : Bool :=
  !eqOverflow && !v5Bad && decide (tau ≥ 0) &&
  (!hasV5 || decide (maxBlockV5 < selV0 - tau)) &&
  decide (selV0 - (if hasV5 then max selV31 maxBlockV5 else selV31) ≥ tau)

theorem np6_block_v5_margin_sound
    (selV0 selV31 maxBlockV5 tau eps droppedCand keptOutCand : Int)
    (qExact0 qExactKeptOut qExactDropped : Int)
    (hasV5 eqOverflow v5Bad : Bool)
    (hcert : np6BlockV5CertPasses selV0 selV31 maxBlockV5 tau hasV5 eqOverflow v5Bad = true)
    (heps : eps ≥ 0)
    (htau_eps : tau ≥ 2 * eps)
    (hkept : keptOutCand ≤ selV31)
    (hdrop : hasV5 = true → droppedCand ≤ maxBlockV5)
    (hq0 : qExact0 ≥ selV0 - eps)
    (hqk : qExactKeptOut ≤ keptOutCand + eps)
    (hqd : hasV5 = true → qExactDropped ≤ droppedCand + eps) :
    eqOverflow = false ∧ v5Bad = false ∧ tau ≥ 0 ∧ eps ≥ 0 ∧
    selV0 - keptOutCand ≥ tau ∧
    qExact0 ≥ qExactKeptOut ∧
    (hasV5 = true → droppedCand + tau < selV0 ∧ qExact0 > qExactDropped) := by
  unfold np6BlockV5CertPasses at hcert
  cases eqOverflow <;> cases v5Bad <;> cases hasV5 <;> simp at hcert
  · refine ⟨rfl, rfl, hcert.1, heps, ?_, ?_, by simp⟩
    · omega
    · omega
  · rcases hcert with ⟨⟨htau, hlt⟩, hmarg⟩
    refine ⟨rfl, rfl, htau, heps, ?_, ?_, ?_⟩
    · omega
    · omega
    · intro _
      have hd := hdrop rfl
      have hdq := hqd rfl
      omega

-- Non-vacuity witnesses
example : c4Encode 119 = 6 ∧ c4Decode 6 = 119 := by decide
example : b2DecodeWithEscape (b2EncodeCode 130) (some 130) = 130 := by decide
-- Old top-4-only cert would have passed (10 - 7 = 3 >= 2), but dropped 5th cand (9) fails closed!
example : np6BlockV5CertPasses 10 7 9 2 true false false = false := by decide
-- Tied-at-max 5th candidate fails closed even when tau = 0!
example : np6BlockV5CertPasses 10 7 10 0 true false false = false := by decide
-- Well-separated block_v5 (7 < 10 - 2 = 8) passes soundly.
example : np6BlockV5CertPasses 10 7 7 2 true false false = true := by decide
example : causalMask 2048 15 2063 = true ∧ causalMask 2048 15 2064 = false := by decide
example : swaCausalMask 200 128 0 73 = true ∧ swaCausalMask 200 128 0 72 = false := by decide
example : tb3Q3G64W13TileByteOffset 383 71 39 + kTb3Q3G64TileBytes = kTb3Q3G64W13LayerBytes := by decide

end V41Formal.CodecMask