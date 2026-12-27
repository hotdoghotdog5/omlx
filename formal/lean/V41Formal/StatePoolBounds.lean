/-!
  V41Formal.StatePoolBounds
  1-to-1 formal invariants mirroring:
    - omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h
    - omlx/native/deepseek_v41_metal41/statepool/state_pool.mm
    - omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal
    - omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal
    - omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal
-/

namespace V41Formal.StatePool

-- Canonical ABI constants from v41_metal41_abi.h
def kNumLayers       : Nat := 40
def kMaxBatch        : Nat := 256
def kNumKvSrcLayers  : Nat := 4
def kMaxPagesPerSeq  : Nat := 16384
def kPageRows        : Nat := 128
def kWinSize         : Nat := 128
def kWinRowBytes     : Nat := 528
def kCompRowBytes    : Nat := 288
def kIdxRowBytes     : Nat := 68
def kMaxPrefillChunk : Nat := 8192
def kKvMaxSlabs      : Nat := 16
def kIdxMaxSlabs     : Nat := 8
def kMaxTokens       : Nat := kMaxPagesPerSeq * kPageRows -- 2,097,152 (2M+ context)

-- 1. Layer-major page_table[4][256][16384] flat offset & size conservation
def pageTableIndex (src slot lp : Nat) : Nat :=
  (src * kMaxBatch + slot) * kMaxPagesPerSeq + lp

theorem pageTableBytes_exact :
    kNumKvSrcLayers * kMaxBatch * kMaxPagesPerSeq * 4 = 67108864 := by decide

theorem winRingBytes_exact :
    kNumLayers * kMaxBatch * kWinSize * kWinRowBytes = 692060160 := by decide

theorem pageTableIndex_in_bounds
    {src slot lp : Nat}
    (hsrc : src < kNumKvSrcLayers)
    (hslot : slot < kMaxBatch)
    (hlp : lp < kMaxPagesPerSeq) :
    pageTableIndex src slot lp < kNumKvSrcLayers * kMaxBatch * kMaxPagesPerSeq := by
  unfold pageTableIndex kNumKvSrcLayers kMaxBatch kMaxPagesPerSeq at *
  omega

theorem pageTableIndex_injective
    {s1 s2 sl1 sl2 p1 p2 : Nat}
    (_hs1 : s1 < kNumKvSrcLayers) (_hs2 : s2 < kNumKvSrcLayers)
    (hsl1 : sl1 < kMaxBatch) (hsl2 : sl2 < kMaxBatch)
    (hp1 : p1 < kMaxPagesPerSeq) (hp2 : p2 < kMaxPagesPerSeq)
    (heq : pageTableIndex s1 sl1 p1 = pageTableIndex s2 sl2 p2) :
    s1 = s2 ∧ sl1 = sl2 ∧ p1 = p2 := by
  unfold pageTableIndex kNumKvSrcLayers kMaxBatch kMaxPagesPerSeq at *
  omega

-- 2. Single-slab vs multi-slab physical page addressing (mirrors p5_indexer_w0p1v2.metal:159
--    and state_pool.mm:335 where single-slab StatePool sets slab_shift = 0!)
def slabId (phys shift : Nat) : Nat :=
  if shift > 0 then phys / (2 ^ shift) else 0

def localPage (phys shift : Nat) : Nat :=
  if shift > 0 then phys % (2 ^ shift) else phys

theorem singleSlab_always_zero (phys : Nat) :
    slabId phys 0 = 0 ∧ localPage phys 0 = phys := by
  simp [slabId, localPage]

theorem multiSlab_in_bounds
    {phys shift maxSlabs : Nat}
    (hmax : maxSlabs > 0)
    (hphys : if shift > 0 then phys < maxSlabs * (2 ^ shift) else True) :
    slabId phys shift < maxSlabs := by
  unfold slabId
  split
  · rename_i hpos
    simp [hpos] at hphys
    exact Nat.div_lt_of_lt_mul (by simpa [Nat.mul_comm] using hphys)
  · exact hmax

theorem localPage_in_bounds
    {phys shift maxPages : Nat}
    (hphys : if shift > 0 then True else phys < maxPages) :
    localPage phys shift < (if shift > 0 then 2 ^ shift else maxPages) := by
  unfold localPage
  split
  · rename_i hpos
    exact Nat.mod_lt phys (Nat.two_pow_pos shift)
  · rename_i hnot
    simpa [hnot] using hphys

theorem multiSlab_reconstruct (phys shift : Nat) (hpos : shift > 0) :
    slabId phys shift * (2 ^ shift) + localPage phys shift = phys := by
  simp [slabId, localPage, hpos, Nat.mul_comm]
  exact Nat.div_add_mod phys (2 ^ shift)

-- Note: in C++20/MSL, (1u << shift) is UB unless shift < 32.
def slabShiftValid (shift : Nat) : Bool :=
  decide (shift < 32)

theorem slabShift_32_invalid : slabShiftValid 32 = false := by decide

-- 3. Paged-KV Block Allocator Conservation & Copy-on-Write (COW) Prefix Safety
structure PagePoolState (cap : Nat) where
  refcount : Nat → Nat
  -- Invariant: pages >= cap always have refcount = 0
  oob_zero : ∀ p, p ≥ cap → refcount p = 0

def isAllocated {cap : Nat} (st : PagePoolState cap) (p : Nat) : Prop :=
  st.refcount p > 0

def canFree {cap : Nat} (st : PagePoolState cap) (p : Nat) : Bool :=
  decide (st.refcount p == 0)

def needsCowClone {cap : Nat} (st : PagePoolState cap) (p : Nat) : Bool :=
  decide (st.refcount p > 1)

def allocPage {cap : Nat} (st : PagePoolState cap) (p : Nat)
    (hlt : p < cap) (_hfree : st.refcount p = 0) : PagePoolState cap where
  refcount q := if q = p then 1 else st.refcount q
  oob_zero q hq := by
    have hne : q ≠ p := by omega
    simp [hne, st.oob_zero q hq]

-- Strict release: requires refcount p > 0 (prevents double-free / silent Nat 0-1 underflow!)
def decRefPage {cap : Nat} (st : PagePoolState cap) (p : Nat)
    (_hpos : st.refcount p > 0) : PagePoolState cap where
  refcount q := if q = p then st.refcount p - 1 else st.refcount q
  oob_zero q hq := by
    by_cases hqp : q = p
    · subst hqp
      simp [st.oob_zero q hq]
    · simp [hqp, st.oob_zero q hq]

theorem allocPage_never_double_allocs {cap : Nat} (st : PagePoolState cap) (p : Nat)
    (hlt : p < cap) (hfree : st.refcount p = 0) :
    (allocPage st p hlt hfree).refcount p = 1 ∧
    ∀ q, q ≠ p → (allocPage st p hlt hfree).refcount q = st.refcount q := by
  constructor
  · simp [allocPage]
  · intro q hne; simp [allocPage, hne]

theorem decRefPage_strict_decrement {cap : Nat} (st : PagePoolState cap) (p : Nat)
    (hpos : st.refcount p > 0) :
    (decRefPage st p hpos).refcount p + 1 = st.refcount p ∧
    ∀ q, q ≠ p → (decRefPage st p hpos).refcount q = st.refcount q := by
  constructor
  · simp only [decRefPage, ↓reduceIte]
    omega
  · intro q hne
    simp [decRefPage, hne]

theorem free_forbidden_when_referenced {cap : Nat} (st : PagePoolState cap) (p : Nat)
    (href : st.refcount p > 0) :
    canFree st p = false := by
  unfold canFree
  simp [Nat.ne_of_gt href]

theorem cow_mandatory_for_shared_page {cap : Nat} (st : PagePoolState cap) (p : Nat)
    (hshared : st.refcount p > 1) :
    needsCowClone st p = true := by
  unfold needsCowClone
  simp [hshared]

-- Trailing partial-page condition from v3 Pillar 2 & state_pool.mm:573:
-- COW clone required whenever (seq_len / ratio) % 128 != 0 and refcount > 1
def trailingPartialPage (seqLen ratio : Nat) : Bool :=
  ratio > 0 && ((seqLen / ratio) % kPageRows != 0)

theorem trailingPartial_triggers_cow {cap : Nat} (st : PagePoolState cap)
    (p seqLen ratio : Nat)
    (hpart : trailingPartialPage seqLen ratio = true)
    (hshared : st.refcount p > 1) :
    (trailingPartialPage seqLen ratio && needsCowClone st p) = true := by
  simp [hpart, cow_mandatory_for_shared_page st p hshared]

theorem cow_preserves_other_readers {cap : Nat} (st : PagePoolState cap)
    (sharedP newP : Nat) (hshared : st.refcount sharedP > 1)
    (hlt : newP < cap) (hfree : st.refcount newP = 0) :
    let st1 := allocPage st newP hlt hfree
    have hpos1 : st1.refcount sharedP > 0 := by
      have hne : sharedP ≠ newP := by intro heq; subst heq; omega
      simp [st1, allocPage, hne]
      omega
    let st2 := decRefPage st1 sharedP hpos1
    st2.refcount sharedP + 1 = st.refcount sharedP ∧
    st2.refcount sharedP ≥ 1 ∧
    st2.refcount newP = 1 ∧
    newP ≠ sharedP ∧
    ∀ q, q ≠ sharedP → q ≠ newP → st2.refcount q = st.refcount q := by
  have hne : newP ≠ sharedP := by
    intro heq
    subst heq
    omega
  have hne' : sharedP ≠ newP := Ne.symm hne
  dsimp only
  simp only [allocPage, decRefPage, hne, hne', ↓reduceIte]
  refine ⟨by omega, by omega, trivial, hne, ?_⟩
  intro q hqs hqn
  simp [hqs, hqn]

-- 4. Circular win_ring[40][256][128][528 B] wrap & prefill race guard (local_t + 128 >= seq_len)
def winRingSlot (pos winLen j : Nat) : Nat :=
  (pos + 1 - winLen + j) % kWinSize

theorem winRingSlot_in_bounds (pos winLen j : Nat) :
    winRingSlot pos winLen j < kWinSize := by
  unfold winRingSlot kWinSize
  exact Nat.mod_lt _ (by decide)

theorem winRingSlot_injective
    {pos winLen j1 j2 : Nat}
    (_hpos : winLen ≤ pos + 1)
    (hwin : winLen ≤ kWinSize)
    (h1 : j1 < winLen) (h2 : j2 < winLen)
    (heq : winRingSlot pos winLen j1 = winRingSlot pos winLen j2) :
    j1 = j2 := by
  unfold winRingSlot kWinSize at *
  omega

def prefillWinWriteGuard (localT seqLen : Nat) : Bool :=
  decide (localT + kWinSize ≥ seqLen)

theorem prefillWinWriteGuard_exact_tail (localT seqLen : Nat)
    (hlt : localT < seqLen) :
    prefillWinWriteGuard localT seqLen = true ↔
      seqLen - localT ≤ kWinSize := by
  unfold prefillWinWriteGuard kWinSize
  simp only [decide_eq_true_eq]
  omega

-- Two distinct tokens passing prefillWinWriteGuard in the same chunk NEVER collide on (abs_pos % 128)!
theorem prefillWinWriteGuard_no_ring_collision
    (startPos t1 t2 seqLen : Nat)
    (h1 : t1 < seqLen) (h2 : t2 < seqLen)
    (g1 : prefillWinWriteGuard t1 seqLen = true)
    (g2 : prefillWinWriteGuard t2 seqLen = true)
    (hmod : (startPos + t1) % kWinSize = (startPos + t2) % kWinSize) :
    t1 = t2 := by
  unfold prefillWinWriteGuard kWinSize at *
  simp only [decide_eq_true_eq] at g1 g2
  omega

-- 5. Multi-sequence ratio=2 compressor bit-17 chunk-relative output bounds
--    Mirrors p8_mhc_gate_w0p3v2.metal:1426-1460 & v41_integrated_model_exec.mm:2407-2425
def compUseChunkRel (ratioFlags : Nat) : Bool :=
  decide ((ratioFlags / (2 ^ 17)) % 2 == 1)

def compEmittedCount (startPos len : Nat) : Nat :=
  (len + startPos % 2) / 2

def compDstRow (ratioFlags seqOffset startPos localOut : Nat) : Nat :=
  if compUseChunkRel ratioFlags then seqOffset + localOut
  else startPos / 2 + localOut

def compChunkRelDstRow (seqOffset localOut : Nat) : Nat :=
  seqOffset + localOut

theorem compEmittedCount_matches_exec_range (startPos len : Nat) :
    (startPos + len) / 2 - startPos / 2 = compEmittedCount startPos len := by
  unfold compEmittedCount
  omega

theorem compEmittedCount_le_len (startPos len : Nat) :
    compEmittedCount startPos len ≤ len := by
  unfold compEmittedCount
  omega

theorem compChunkRel_in_bounds
    {seqOffset seqLen totalTokens localOut : Nat}
    (hseq : seqOffset + seqLen ≤ totalTokens)
    (hout : localOut < (seqLen + 1) / 2)
    (hlen : seqLen > 0) :
    compChunkRelDstRow seqOffset localOut < totalTokens := by
  unfold compChunkRelDstRow
  omega

-- Bit-17 chunk-relative output stays strictly in bounds of totalTokens (<= 8192)
-- for ALL startPos up to 2M+ (kMaxTokens = 2,097,152) and both even/odd startPos!
theorem compChunkRel_bit17_in_bounds_2M
    {ratioFlags seqOffset startPos seqLen totalTokens localOut : Nat}
    (hbit17 : compUseChunkRel ratioFlags = true)
    (_h2m : startPos ≤ kMaxTokens)
    (hseq : seqOffset + seqLen ≤ totalTokens)
    (hout : localOut < compEmittedCount startPos seqLen) :
    compDstRow ratioFlags seqOffset startPos localOut < totalTokens := by
  unfold compDstRow compEmittedCount at *
  simp only [hbit17, ↓reduceIte]
  omega

-- Counterexample proving bit-17 MUST be set: without bit-17 (ratioFlags = 2),
-- startPos = 2,097,150 writes to row 1,048,575 >= kMaxPrefillChunk (8,192)!
theorem compAbsRow_overflows_chunk_at_2M :
    compUseChunkRel 2 = false ∧
    compDstRow 2 0 2097150 0 ≥ kMaxPrefillChunk := by
  decide

-- Concrete non-vacuity witness for bit-17 at startPos = 2,097,151 (odd, 2M - 1!)
example : compDstRow (2 + 2 ^ 16 + 2 ^ 17) 4095 2097151 0 < 4096 :=
  compChunkRel_bit17_in_bounds_2M (startPos := 2097151) (seqLen := 1)
    (by decide) (by decide) (by decide) (by decide)

-- Concrete non-vacuity witnesses for StatePool invariants
example : pageTableIndex 3 255 16383 < kNumKvSrcLayers * kMaxBatch * kMaxPagesPerSeq :=
  pageTableIndex_in_bounds (by decide) (by decide) (by decide)

example : slabId 4 0 = 0 ∧ localPage 4 0 = 4 := singleSlab_always_zero 4

example : localPage 524293 19 < 2 ^ 19 :=
  localPage_in_bounds (maxPages := 1048576) trivial

example : winRingSlot 300 128 0 ≠ winRingSlot 300 128 127 := by decide

example : compChunkRelDstRow 3968 63 < 4096 :=
  compChunkRel_in_bounds (seqLen := 128) (by decide) (by decide) (by decide)

-- ============================================================================
-- 6. TRACK B TB-2 OPT-IN SoA-128 LAYOUT, 8-SLAB IDX & CAPACITY BOUNDS
--    Matches include/v41_turbo_kv_codec.h unconditionally (strictly OFF default)
-- ============================================================================
def kKvTurbo3DataRowBytes : Nat := 192
def kKvTurbo2DataRowBytes : Nat := 128
def kIdxTurbo2DataRowBytes : Nat := 32
def kKvTurbo3RowBytes : Nat := kKvTurbo3DataRowBytes + 2
def kKvTurbo2RowBytes : Nat := kKvTurbo2DataRowBytes + 2
def kIdxTurbo2RowBytes : Nat := kIdxTurbo2DataRowBytes + 2
def kKvTurbo3SoaPageBytes : Nat := kPageRows * kKvTurbo3RowBytes
def kKvTurbo2SoaPageBytes : Nat := kPageRows * kKvTurbo2RowBytes
def kIdxTurbo2SoaPageBytes : Nat := kPageRows * kIdxTurbo2RowBytes
def kMaxKvSlabsTurbo : Nat := 11
def kIdxMaxSlabsTotalTurbo : Nat := 8 -- idx_page_slab_ptrs[4] + idx_page_slab_ptrs_hi[4]
def kDefaultKvSlabShift : Nat := 17
def kDefaultIdxSlabShift : Nat := 18
def kTb2MaxSetBytes : Nat := 23 * 2 ^ 30
def kMaxRefPagesUpfrontTurbo : Nat := kMaxKvSlabsTurbo * 2 ^ kDefaultKvSlabShift

def soa128DataOffset (pg row dataRowBytes : Nat) : Nat :=
  pg * (kPageRows * (dataRowBytes + 2)) + row * dataRowBytes

def soa128NormOffset (pg row dataRowBytes : Nat) : Nat :=
  pg * (kPageRows * (dataRowBytes + 2)) + kPageRows * dataRowBytes + row * 2

def alignUp64 (n : Nat) : Nat := ((n + 63) / 64) * 64

theorem tb2_soa128_page_bytes_and_align :
    kKvTurbo3SoaPageBytes = 24832 ∧ kKvTurbo3SoaPageBytes % 256 = 0 ∧
    kKvTurbo2SoaPageBytes = 16640 ∧ kKvTurbo2SoaPageBytes % 256 = 0 ∧
    kIdxTurbo2SoaPageBytes = 4352 ∧ kIdxTurbo2SoaPageBytes % 256 = 0 ∧
    kKvTurbo3DataRowBytes % 16 = 0 ∧
    kKvTurbo2DataRowBytes % 16 = 0 ∧
    kIdxTurbo2DataRowBytes % 16 = 0 := by
  decide

theorem tb2_capacity_and_slabs_exact :
    kMaxRefPagesUpfrontTurbo = 1441792 ∧
    kMaxRefPagesUpfrontTurbo ≥ 1370000 ∧
    kMaxKvSlabsTurbo ≤ kKvMaxSlabs ∧
    6 ≤ kIdxMaxSlabsTotalTurbo ∧
    6 * 2 ^ kDefaultIdxSlabShift ≥ kMaxRefPagesUpfrontTurbo ∧
    2 ^ kDefaultKvSlabShift * kKvTurbo3SoaPageBytes ≤ kTb2MaxSetBytes ∧
    2 ^ kDefaultKvSlabShift * kKvTurbo2SoaPageBytes ≤ kTb2MaxSetBytes := by
  decide

theorem tb2_idx_8slab_in_bounds
    {phys : Nat}
    (hphys : phys < kIdxMaxSlabsTotalTurbo * 2 ^ kDefaultIdxSlabShift) :
    slabId phys kDefaultIdxSlabShift < kIdxMaxSlabsTotalTurbo ∧
    localPage phys kDefaultIdxSlabShift < 2 ^ kDefaultIdxSlabShift := by
  constructor
  · exact multiSlab_in_bounds (by decide) hphys
  · exact localPage_in_bounds (maxPages := kIdxMaxSlabsTotalTurbo * 2 ^ kDefaultIdxSlabShift) trivial

theorem tb2_soa128_data_norm_disjoint
    {pg rData rNorm dataRowBytes : Nat}
    (hData : rData < kPageRows)
    (hNorm : rNorm < kPageRows)
    (_hd : dataRowBytes > 0) :
    soa128DataOffset pg rData dataRowBytes + dataRowBytes ≤ soa128NormOffset pg rNorm dataRowBytes ∧
    soa128NormOffset pg rNorm dataRowBytes + 2 ≤ (pg + 1) * (kPageRows * (dataRowBytes + 2)) := by
  unfold soa128DataOffset soa128NormOffset kPageRows at *
  have h1 : rData * dataRowBytes + dataRowBytes ≤ 128 * dataRowBytes := by
    have hstep : (rData + 1) * dataRowBytes ≤ 128 * dataRowBytes :=
      Nat.mul_le_mul_right dataRowBytes (by omega)
    simpa [Nat.add_mul, Nat.one_mul] using hstep
  have h2 : 128 * dataRowBytes + (rNorm * 2 + 2) ≤ 128 * (dataRowBytes + 2) := by
    have : rNorm * 2 + 2 ≤ 256 := by omega
    omega
  constructor
  · omega
  · have hmul : (pg + 1) * (128 * (dataRowBytes + 2)) =
        pg * (128 * (dataRowBytes + 2)) + 128 * (dataRowBytes + 2) := by
      simp [Nat.add_mul, Nat.one_mul]
    rw [hmul]
    omega

theorem tb2_scratch_pack_fits_native (C : Nat) (hC : C ≥ 1) :
    alignUp64 (C * kKvTurbo3DataRowBytes) + C * 2 ≤ C * kCompRowBytes ∧
    alignUp64 (C * kKvTurbo2DataRowBytes) + C * 2 ≤ C * kCompRowBytes ∧
    alignUp64 (C * kIdxTurbo2DataRowBytes) + C * 2 ≤ C * kIdxRowBytes := by
  unfold alignUp64 kKvTurbo3DataRowBytes kKvTurbo2DataRowBytes kIdxTurbo2DataRowBytes kCompRowBytes kIdxRowBytes
  refine ⟨by omega, by omega, by omega⟩

-- 6. Pillar NP-1: Per-CB-slot SPSC freed_pages_ring[3] x 8192 wrap margin & reserve_ahead disjointness
def kNp1SpscRingSlots : Nat := 3
def kNp1SpscRingCap   : Nat := 8192
def kNp1MaxFreedPerSlotCycle : Nat := 4

theorem np1_spsc_ring_wrap_margin :
    kNp1SpscRingSlots * kNp1SpscRingCap = 24576 ∧
    kMaxBatch * kNp1MaxFreedPerSlotCycle = 1024 ∧
    8 * (kMaxBatch * kNp1MaxFreedPerSlotCycle) ≤ kNp1SpscRingCap ∧
    24 * (kMaxBatch * kNp1MaxFreedPerSlotCycle) ≤ kNp1SpscRingSlots * kNp1SpscRingCap := by
  decide

theorem np1_reserve_ahead_disjoint
    {baseRel cRel reserveAhead rNext p : Nat}
    (hres : reserveAhead ≥ rNext)
    (hp_write : baseRel ≤ p ∧ p < baseRel + cRel + rNext) :
    (baseRel ≤ p ∧ p < baseRel + cRel + reserveAhead) ∧
    ¬(p ≥ baseRel + cRel + reserveAhead) := by
  omega

theorem np1_spsc_ring_slot_disjoint
    {s1 s2 : Nat} (_h1 : s1 < kNp1SpscRingSlots) (_h2 : s2 < kNp1SpscRingSlots) (hne : s1 ≠ s2) :
    s1 * kNp1SpscRingCap + kNp1SpscRingCap ≤ s2 * kNp1SpscRingCap ∨
    s2 * kNp1SpscRingCap + kNp1SpscRingCap ≤ s1 * kNp1SpscRingCap := by
  unfold kNp1SpscRingSlots kNp1SpscRingCap at *
  omega
-- 6. UP7-P5 v3 Unified QuarantineRing canFree, 64-Slot Partition, P_pin_max,
--    HybridGpuStopTable (24,672 B) & Split freed_pages_ring[3] (197,760 B)
-- ============================================================================
def kRuntimeMaxSlots : Nat := 64
def kActiveMaxB      : Nat := 32
def kFrozenMax       : Nat := 16
def kPrestageMax     : Nat := 8
def kDrainReserve    : Nat := 8

theorem slot_partition_64_exact :
    kActiveMaxB + kFrozenMax + kPrestageMax + kDrainReserve = kRuntimeMaxSlots := by decide

theorem stopTable_bytes_exact :
    16160 + 8192 + 64 + 256 = 24672 := by decide

theorem freedPagesRing3_bytes_exact :
    3 * (384 + 8192 * 8) = 197760 := by decide

structure QuarantinePageState (cap : Nat) where
  refcount       : Nat → Nat
  asyncCommitPin : Nat → Nat
  ioPreadPin     : Nat → Nat
  retireCbSeq    : Nat → Nat
  oob_zero       : ∀ p, p ≥ cap → refcount p = 0

/-- UP7-P5 unified reclamation predicate matching `QuarantineRing::can_reclaim_page`. -/
def canFreeQuarantined {cap : Nat} (st : QuarantinePageState cap)
    (p allocEvSeq : Nat) : Bool :=
  decide (st.refcount p = 0 ∧
          st.asyncCommitPin p = 0 ∧
          st.ioPreadPin p = 0 ∧
          st.retireCbSeq p ≤ allocEvSeq)

theorem quarantined_free_forbidden_when_live_ref {cap : Nat} (st : QuarantinePageState cap)
    (p allocEvSeq : Nat) (h : st.refcount p > 0) :
    canFreeQuarantined st p allocEvSeq = false := by
  unfold canFreeQuarantined
  simp [Nat.ne_of_gt h]

theorem quarantined_free_forbidden_when_async_commit_pinned {cap : Nat} (st : QuarantinePageState cap)
    (p allocEvSeq : Nat) (h : st.asyncCommitPin p > 0) :
    canFreeQuarantined st p allocEvSeq = false := by
  unfold canFreeQuarantined
  simp [Nat.ne_of_gt h]

theorem quarantined_free_forbidden_when_io_pread_pinned {cap : Nat} (st : QuarantinePageState cap)
    (p allocEvSeq : Nat) (h : st.ioPreadPin p > 0) :
    canFreeQuarantined st p allocEvSeq = false := by
  unfold canFreeQuarantined
  simp [Nat.ne_of_gt h]

theorem quarantined_free_forbidden_before_cb_fence {cap : Nat} (st : QuarantinePageState cap)
    (p allocEvSeq : Nat) (h : allocEvSeq < st.retireCbSeq p) :
    canFreeQuarantined st p allocEvSeq = false := by
  unfold canFreeQuarantined
  simp [Nat.not_le_of_gt h]

theorem quarantined_free_allowed_iff_all_clear {cap : Nat} (st : QuarantinePageState cap)
    (p allocEvSeq : Nat) :
    canFreeQuarantined st p allocEvSeq = true ↔
      st.refcount p = 0 ∧
      st.asyncCommitPin p = 0 ∧
      st.ioPreadPin p = 0 ∧
      st.retireCbSeq p ≤ allocEvSeq := by
  unfold canFreeQuarantined
  exact decide_eq_true_iff

def recordRetireFence (oldSeq newSeq : Nat) : Nat :=
  Nat.max oldSeq newSeq

theorem retireFence_monotone (oldSeq newSeq : Nat) :
    oldSeq ≤ recordRetireFence oldSeq newSeq ∧ newSeq ≤ recordRetireFence oldSeq newSeq := by
  unfold recordRetireFence
  exact ⟨Nat.le_max_left _ _, Nat.le_max_right _ _⟩

def pPinMaxPages (availCleanGiB : Nat) : Nat :=
  if availCleanGiB ≥ 32 then 65536
  else if availCleanGiB ≥ 20 then 20480
  else 0

theorem pPinMax_monotone {a b : Nat} (hab : a ≤ b) :
    pPinMaxPages a ≤ pPinMaxPages b := by
  unfold pPinMaxPages
  by_cases ha32 : a ≥ 32
  · have hb32 : b ≥ 32 := by omega
    simp [ha32, hb32]
  · by_cases ha20 : a ≥ 20
    · have hb20 : b ≥ 20 := by omega
      by_cases hb32 : b ≥ 32 <;> simp [ha32, ha20, hb20, hb32]
    · by_cases hb32 : b ≥ 32
      · simp [ha32, ha20, hb32]
      · by_cases hb20 : b ≥ 20 <;> simp [ha32, ha20, hb20, hb32]

end V41Formal.StatePool