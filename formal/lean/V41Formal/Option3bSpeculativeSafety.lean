/-!
  V41Formal.Option3bSpeculativeSafety
  1-to-1 formal invariants mirroring Option 3B v3 (`PILLARS_LOCKED_..._option3b-speculative-drafter_v3.md`):
    1. Design B Grouped Lazy POT KV Slabs (`kv_slab_shift = 17`, `idx_slab_shift = 17`),
       `Set 20 = KV 0..2`, `Set 21 = KV 3..4`, `Set 22 = Idx`, `<= 25 <= 32` hard Metal cap,
       ZERO `Set 25..30` collision, `Set 12 <= 16.18 GiB <= 23.0 GiB`, and `486.40 GiB` wired headroom
    2. `14S2` 2-Level Sparse Expert-to-Row Directory (`36L B2 + 4L C4`):
       binary-search invariant, soundness & completeness on sorted `row_id`,
       bit-packed `esc_off_cnt = (cnt << 24) | i0` lossless roundtrip, and magic idempotence
    3. Transactional `VerifyStageBuffer` & `ratio=2` COW Fork (`c_start < c_end`):
       strict `[c_start, c_end)` copy (ZERO mass-clone of `[0, c_start)`),
       ZERO compressed pages cloned on `c_start == c_end` odd-token partials, `c_b == 0` guard
    4. TreeSpark & C7 Guard Soundness:
       `0xFFFF` root sentinel disjoint from `r < 64` & `m_verify_cap = 512`,
       `M * 512 <= 262,144 <-> M <= 512` (`verify_total_pool_rows` OOB guard for `verify_pool_bf`/
       `verify_union_idx`/`verify_union_qmask`),
       `total_q * P_stride * 2 <= 128 MiB` (`kP5VerifyScoresMaxBytes` for `idx_scores_u16`),
       `(win_prior - k_idx) + depth_r < 128` causal & circular `win_ring` offset bounds
    5. 6-Level Lock Hierarchy Deadlock-Freedom:
       strict total rank order (`lifecycle < forward < transition < set[0..31] asc < external < runtime`)
       and graph-theoretic acyclicity of every rank-respecting wait-for path!
-/

namespace V41Formal.Option3b

-- Shared ABI constants (synchronized 1-to-1 with v41_metal41_abi.h)
def kNumLayers            : Nat := 40
def kPageRows             : Nat := 128
def kWinSize              : Nat := 128
def kCompRowBytes         : Nat := 288
def kIdxRowBytes          : Nat := 68
def kIdxTopK              : Nat := 512
def kMaxResidencySets     : Nat := 32
def kDefaultResidencySets : Nat := 25
def kMaxSetBytes          : Nat := 23 * (2 ^ 30)

-- Option 3B v3 constants
def kO3bKvSlabShift       : Nat := 17       -- 2^17 = 131,072 pages/slab (4.50 GiB KV + 1.0625 GiB Idx = 5.5625 GiB)
def kO3bIdxSlabShift      : Nat := 17       -- 2^17 = 131,072 pages/slab (1.0625 GiB/slab, 1:1 with KV slabs)
def kO3bMaxKvSlabs        : Nat := 5        -- 5 * 131,072 = 655,360 pages (B=32 x 1M burst)
def kO3bMaxIdxSlabs       : Nat := 5        -- 5 * 131,072 = 655,360 >= 655,360 (fits idx_page_slab_ptrs[4] + hi[4])
def kO3bMaxRefPages       : Nat := 655360
def kO3bSet12MiB            : Nat := 16565    -- 16.18 GiB upper bound (16.11..16.18 GiB: Dense + SZ12 + DSpark MTP + Q4 g32)
def kO3bMaxSetMiB           : Nat := 23 * 1024
def kO3bWiredLimitMiB       : Nat := 498073   -- Live macOS sysctl iogpu.wired_limit_mb (486.40 GiB)
def kO3bFallbackWiredMiB    : Nat := 480 * 1024
def kO3bTotalPhysMiB        : Nat := 512 * 1024
def kO3bBaseNonKvWiredMiB   : Nat := 457296   -- Worst-case M=8192 wave-262K non-KV wired peak (446.58 GiB -> 474.39 GiB @ 5 slabs)

def kO3bHybridB2Layers      : Nat := 36       -- L0..L35 B2 Sparse Dir
def kO3bHybridC4Layers      : Nat := 4        -- L36..L39 C4
def kP3B2SparseDirMagic     : Nat := 0x32533431  -- "14S2" (synced 1-to-1 with v41_metal41_abi.h)
def kP3B2LegacyCsrMagic     : Nat := 0x32423431  -- "14B2" (synced 1-to-1 with v41_metal41_abi.h)

def kO3bMaxTreeNodes        : Nat := 64       -- uint64_t anc_mask & tmask_sh[64]
def kO3bVerifyMetaCapM      : Nat := 512      -- UnifiedStepMeta verify row capacity
def kVerifyStageCapM        : Nat := 512      -- NP-3: synced 1-to-1 with v41_metal41_abi.h (R7!)
def kO3bTreeRootSentinel    : Nat := 65535    -- 0xFFFF root parent sentinel
def kO3bVerifyPoolRowsCap   : Nat := 262144   -- 512 * 512 verify_total_pool_rows (NP-3 M_cap=512)
def kP5VerifyScoresMaxBytes : Nat := 128 * 1024 * 1024 -- 128 MiB idx_scores_u16 byte cap (v41_metal41_abi.h)
def kP5VerifyScoresMaxElems : Nat := kP5VerifyScoresMaxBytes / 2 -- 67,108,864 uint16_t elements

-- Next-Pillars v3 PR-ABI-1 shared constants (synced 1-to-1 with v41_metal41_abi.h / moe_c4_b2_pack.h)
def kP9DsparkMaxReadoutB    : Nat := 32
def kP9DsparkMaxEmitPerRow  : Nat := 64
def kDraftMaxNeural         : Nat := 5
def kFreedPagesRingSlots    : Nat := 3
def kFreedPagesRingCap      : Nat := 8192
def kP3NumBuckets           : Nat := 10
def kP3W2IndBase            : Nat := 10
def kP3W2PersistIndSlot     : Nat := 20
def kP3NumIndirectSlots     : Nat := 21
def kP3BucketOffByteOff     : Nat := 256
def kP3BucketOffCount       : Nat := 16
def kP3IndAllocBytes        : Nat := 320
def kP3PackedTilesPoolCap   : Nat := 1536
def kP3FlagForceNaxNoMr4    : Nat := 8
def kP3FlagAtomicW2Combine  : Nat := 1073741824 -- (1 << 30), synced with moe_c4_b2_pack.h
def kP3FlagDisableMr1Mr2    : Nat := 32
def kP3FlagEnablePersistMixedC8 : Nat := 64
def kP3FlagEnablePersist    : Nat := 128
def kL39W2B2Base            : Nat := 120
def kV3ResidencyActiveSets  : Nat := 24
def kV3ResidencySpareSets   : Nat := 8
def kLazyKvSet0Slabs        : Nat := 3
def kLazyKvSet1Slabs        : Nat := 2
def kIdxStateMergedSetId    : Nat := 22
def kRuntimeScratchSetId    : Nat := 24
def kDsparkConfLogitsRingSlots : Nat := 3
def kDsparkConfLogitsSlotBytes : Nat := 1024

-- ============================================================================
-- 1. Design B Grouped Lazy POT KV Slabs & <= 32 Hard Residency Cap
-- ============================================================================

def kvPagesPerSlab  : Nat := 2 ^ kO3bKvSlabShift
def idxPagesPerSlab : Nat := 2 ^ kO3bIdxSlabShift
def kvSlabBytes     : Nat := kvPagesPerSlab * kPageRows * kCompRowBytes
def idxPerKvSlabB   : Nat := kvPagesPerSlab * kPageRows * kIdxRowBytes
def pairedSlabBytes : Nat := kvSlabBytes + idxPerKvSlabB
def idxSlabBytes    : Nat := idxPagesPerSlab * kPageRows * kIdxRowBytes

/-- Exact slab capacities and byte footprints for `kv_slab_shift = 17` and `idx_slab_shift = 17`:
    - `131,072` pages/KV slab, `4.50 GiB` KV + `1.0625 GiB` Idx = `5.5625 GiB` (`5,696 MiB`) paired!
    - `131,072` pages/Idx slab (`1.0625 GiB`), so `5` Idx slabs (`<= 8` `lo[4]+hi[4]`) cover all `5` KV slabs (`655,360` pages)! -/
theorem designB_slab_geometry_exact :
    kvPagesPerSlab = 131072 ∧
    idxPagesPerSlab = 131072 ∧
    kvSlabBytes = 4608 * (2 ^ 20) ∧
    idxPerKvSlabB = 1088 * (2 ^ 20) ∧
    pairedSlabBytes = 5696 * (2 ^ 20) ∧
    idxSlabBytes = 1088 * (2 ^ 20) ∧
    kO3bMaxKvSlabs * kvPagesPerSlab = kO3bMaxRefPages ∧
    kO3bMaxIdxSlabs * idxPagesPerSlab ≥ kO3bMaxRefPages ∧
    kO3bMaxIdxSlabs ≤ 8 := by
  decide

/-- Design B residency set assignment for KV slab `s in [0..4]`:
    - `Set 20` groups KV slabs `0, 1, 2` (3 x 4.50 GiB = 13.50 GiB <= 23.0 GiB)
    - `Set 21` groups KV slabs `3, 4`    (2 x 4.50 GiB = 9.00 GiB  <= 23.0 GiB)
    - `Set 22` holds all `<= 5` Idx slabs (`<= 5.3125 GiB <= 23.0 GiB`) -/
def designBKvSetId (slabIdx : Nat) : Nat :=
  if slabIdx < 3 then 20 else 21

/-- Total active residency sets under Design B for `numKvSlabs` in `[1..5]`:
    `12` MoE + `1` Set12 + `7` ECF4 + (`1` if `<=3` else `2`) KV + `1` Idx + `1` State + `1` Scratch. -/
def designBActiveSets (numKvSlabs : Nat) : Nat :=
  12 + 1 + 7 + (if numKvSlabs ≤ 3 then 1 else 2) + 1 + 1 + 1

/-- Highest residency set ID ever touched by Design B (`Set 24` = Scratch, strictly `< 25`). -/
def designBMaxSetId : Nat := 24

/-- Every Design B configuration (`1..5` lazy KV slabs) stays strictly `<= 25 <= 32`,
    has ZERO collision with `Set 25..30`, keeps refcount pages `<= 655,360`,
    and keeps `Set 12`, `Set 20`, `Set 21`, `Set 22` <= `23.0 GiB`! -/
theorem designB_residency_cap_and_no_set25_collision
    {numKvSlabs slabIdx : Nat}
    (hlo : 1 ≤ numKvSlabs) (hhi : numKvSlabs ≤ kO3bMaxKvSlabs)
    (hs : slabIdx < numKvSlabs) :
    designBActiveSets numKvSlabs ≤ kDefaultResidencySets ∧
    designBActiveSets numKvSlabs ≤ kMaxResidencySets ∧
    designBKvSetId slabIdx < 25 ∧
    designBMaxSetId < 25 ∧
    slabIdx < kO3bMaxKvSlabs ∧
    kvPagesPerSlab ≤ numKvSlabs * kvPagesPerSlab ∧
    numKvSlabs * kvPagesPerSlab ≤ kO3bMaxRefPages ∧
    kO3bSet12MiB ≤ kO3bMaxSetMiB ∧
    3 * kvSlabBytes ≤ kMaxSetBytes ∧
    2 * kvSlabBytes ≤ kMaxSetBytes ∧
    kO3bMaxIdxSlabs * idxSlabBytes ≤ kMaxSetBytes := by
  have h1 : designBActiveSets numKvSlabs ≤ kDefaultResidencySets := by
    unfold designBActiveSets kDefaultResidencySets
    split <;> omega
  have h2 : designBActiveSets numKvSlabs ≤ kMaxResidencySets := by
    unfold kDefaultResidencySets kMaxResidencySets at *
    omega
  have h3 : designBKvSetId slabIdx < 25 := by
    unfold designBKvSetId
    split <;> omega
  have h4 : slabIdx < kO3bMaxKvSlabs := by omega
  have h5 : kvPagesPerSlab ≤ numKvSlabs * kvPagesPerSlab := by
    have hkv : kvPagesPerSlab = 131072 := by decide
    rw [hkv]
    omega
  have h6 : numKvSlabs * kvPagesPerSlab ≤ kO3bMaxRefPages := by
    have hkv : kvPagesPerSlab = 131072 := by decide
    rw [hkv]
    unfold kO3bMaxKvSlabs kO3bMaxRefPages at *
    omega
  exact ⟨h1, h2, h3, by decide, h4, h5, h6, by decide, by decide, by decide, by decide⟩

/-- Wired RAM headroom against live `486.40 GiB` (`498,073 MiB`) and fallback `480.0 GiB` (`491,520 MiB`)
    at worst-case `M=8192 wave-262K` peak (`446.58 GiB` base non-KV -> `474.39 GiB` @ 5 slabs):
    - `B=32 x 400K` (`2` slabs = `11.125 GiB`, `24/32` sets): `>= 28.70 GiB` vs `486.40 GiB`, `>= 22.30 GiB` vs `480.0 GiB`
    - `B=32 x 1M`   (`5` slabs = `27.8125 GiB`, `25/32` sets): `>= 12.01 GiB` vs `486.40 GiB`, `>= 5.61 GiB` vs `480.0 GiB`! -/
def designBWiredMiB (numKvSlabs : Nat) : Nat :=
  kO3bBaseNonKvWiredMiB + numKvSlabs * 5696

theorem designB_wired_headroom_400k_and_1m :
    designBActiveSets 2 = 24 ∧
    designBActiveSets 5 = 25 ∧
    designBWiredMiB 2 + 28 * 1024 ≤ kO3bWiredLimitMiB ∧
    designBWiredMiB 2 + 22 * 1024 ≤ kO3bFallbackWiredMiB ∧
    designBWiredMiB 5 + 12 * 1024 ≤ kO3bWiredLimitMiB ∧
    designBWiredMiB 5 + 5744 ≤ kO3bFallbackWiredMiB := by
  decide

-- ============================================================================
-- 2. `14S2` 2-Level Sparse Expert-to-Row Directory (`36L B2 + 4L C4`)
-- ============================================================================

theorem hybrid_36b2_4c4_covers_all_40_layers :
    kO3bHybridB2Layers + kO3bHybridC4Layers = kNumLayers := by
  decide

/-- Overflow-safe binary-search midpoint `lo + (hi - lo) / 2`. -/
def bsearchMid (lo hi : Nat) : Nat :=
  lo + (hi - lo) / 2

/-- Binary-search range invariant over expert `e`'s slice `[expOffE, expOffNext)`:
    whenever `expOffE <= lo < hi <= expOffNext`, `mid` lies strictly inside BOTH `[lo, hi)`
    and `[expOffE, expOffNext)`, and both sub-intervals strictly shrink `hi - lo`. -/
theorem sparseDir_bsearch_mid_invariant
    {expOffE expOffNext lo hi : Nat}
    (hlo : expOffE ≤ lo) (hlt : lo < hi) (hhi : hi ≤ expOffNext) :
    expOffE ≤ bsearchMid lo hi ∧
    bsearchMid lo hi < expOffNext ∧
    lo ≤ bsearchMid lo hi ∧
    bsearchMid lo hi < hi ∧
    (hi - (bsearchMid lo hi + 1)) < (hi - lo) ∧
    (bsearchMid lo hi - lo) < (hi - lo) := by
  unfold bsearchMid
  omega

/-- Terminating binary search over `rowId : Nat -> Nat` on `[lo, hi)` using fuel `hi - lo`. -/
def sparseDirSearchFuel (rowId : Nat → Nat) (target : Nat) : Nat → Nat → Nat → Option Nat
  | 0, _, _      => none
  | fuel + 1, lo, hi =>
      if lo < hi then
        let m := bsearchMid lo hi
        let v := rowId m
        if v == target then some m
        else if v < target then sparseDirSearchFuel rowId target fuel (m + 1) hi
        else sparseDirSearchFuel rowId target fuel lo m
      else none

def sparseDirSearch (rowId : Nat → Nat) (lo hi target : Nat) : Option Nat :=
  sparseDirSearchFuel rowId target (hi - lo) lo hi

/-- Soundness: whenever `sparseDirSearchFuel` returns `some idx`, `idx` lies in `[lo, hi)`
    and `rowId idx = target`. -/
theorem sparseDirSearchFuel_sound
    (rowId : Nat → Nat) (target : Nat) :
    ∀ fuel lo hi idx,
      sparseDirSearchFuel rowId target fuel lo hi = some idx →
      lo ≤ idx ∧ idx < hi ∧ rowId idx = target := by
  intro fuel
  induction fuel with
  | zero =>
    intro lo hi idx h
    simp [sparseDirSearchFuel] at h
  | succ f ih =>
    intro lo hi idx h
    unfold sparseDirSearchFuel at h
    split at h
    · rename_i hlt
      dsimp only at h
      by_cases heq : rowId (bsearchMid lo hi) = target
      · simp [heq] at h
        subst h
        unfold bsearchMid
        exact ⟨by omega, by omega, heq⟩
      · have hbeq : (rowId (bsearchMid lo hi) == target) = false := beq_false_of_ne heq
        simp [hbeq] at h
        split at h
        · have hsub := ih (bsearchMid lo hi + 1) hi idx h
          unfold bsearchMid at *
          exact ⟨by omega, hsub.2.1, hsub.2.2⟩
        · have hsub := ih lo (bsearchMid lo hi) idx h
          unfold bsearchMid at *
          exact ⟨hsub.1, by omega, hsub.2.2⟩
    · simp at h

/-- Completeness on strictly sorted `rowId` entries: if `rowId` is strictly increasing on
    `[lo, hi)` and `target = rowId idx` for `idx in [lo, hi)`, binary search ALWAYS finds `some idx`! -/
theorem sparseDirSearchFuel_complete
    (rowId : Nat → Nat) (target : Nat) :
    ∀ fuel lo hi idx,
      hi - lo ≤ fuel →
      (∀ i j, lo ≤ i → i < j → j < hi → rowId i < rowId j) →
      lo ≤ idx → idx < hi → rowId idx = target →
      sparseDirSearchFuel rowId target fuel lo hi = some idx := by
  intro fuel
  induction fuel with
  | zero =>
    intro lo hi idx hfuel _ hlo hhi _
    omega
  | succ f ih =>
    intro lo hi idx hfuel hmono hlo hhi hval
    have hlt : lo < hi := by omega
    unfold sparseDirSearchFuel
    simp only [hlt, ↓reduceIte]
    have hm_lo : lo ≤ bsearchMid lo hi := by unfold bsearchMid; omega
    have hm_hi : bsearchMid lo hi < hi := by unfold bsearchMid; omega
    by_cases hmeq : bsearchMid lo hi = idx
    · rw [hmeq]
      simp [hval]
    · have hvne : rowId (bsearchMid lo hi) ≠ target := by
        intro hsame
        rw [← hval] at hsame
        by_cases hltm : bsearchMid lo hi < idx
        · have := hmono (bsearchMid lo hi) idx hm_lo hltm hhi; omega
        · have := hmono idx (bsearchMid lo hi) hlo (by omega) hm_hi; omega
      have hbeq : (rowId (bsearchMid lo hi) == target) = false := beq_false_of_ne hvne
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
      by_cases hvlt : rowId (bsearchMid lo hi) < target
      · simp only [hvlt, ↓reduceIte]
        have hmidx : bsearchMid lo hi < idx := by
          by_cases hge : idx ≤ bsearchMid lo hi
          · have hlt2 : idx < bsearchMid lo hi := by omega
            have := hmono idx (bsearchMid lo hi) hlo hlt2 hm_hi
            omega
          · omega
        apply ih (bsearchMid lo hi + 1) hi idx (by unfold bsearchMid at *; omega)
        · intro i j hi1 hij hj2
          exact hmono i j (by omega) hij hj2
        · omega
        · exact hhi
        · exact hval
      · simp only [hvlt, ↓reduceIte]
        have hidxm : idx < bsearchMid lo hi := by
          by_cases hge : bsearchMid lo hi ≤ idx
          · have hlt2 : bsearchMid lo hi < idx := by omega
            have := hmono (bsearchMid lo hi) idx hm_lo hlt2 hhi
            omega
          · omega
        apply ih lo (bsearchMid lo hi) idx (by unfold bsearchMid at *; omega)
        · intro i j hi1 hij hj2
          exact hmono i j hi1 hij (by omega)
        · exact hlo
        · exact hidxm
        · exact hval

theorem sparseDirSearch_exact
    (rowId : Nat → Nat) (expOffE expOffNext target idx : Nat)
    (hmono : ∀ i j, expOffE ≤ i → i < j → j < expOffNext → rowId i < rowId j)
    (hlo : expOffE ≤ idx) (hhi : idx < expOffNext) (hval : rowId idx = target) :
    sparseDirSearch rowId expOffE expOffNext target = some idx :=
  sparseDirSearchFuel_complete rowId target (expOffNext - expOffE) expOffE expOffNext idx
    (Nat.le_refl _) hmono hlo hhi hval

/-- Bit-packed `esc_off_cnt = (cnt << 24) | i0` (`cnt <= 255`, `i0 < 2^24`). -/
def packEscOffCnt (cnt i0 : Nat) : Nat :=
  cnt * (2 ^ 24) + i0

def unpackEscCnt (packed : Nat) : Nat :=
  packed / (2 ^ 24)

def unpackEscOff (packed : Nat) : Nat :=
  packed % (2 ^ 24)

theorem escOffCnt_roundtrip_lossless
    {cnt i0 : Nat} (hcnt : cnt ≤ 255) (hi0 : i0 < 2 ^ 24) :
    unpackEscCnt (packEscOffCnt cnt i0) = cnt ∧
    unpackEscOff (packEscOffCnt cnt i0) = i0 ∧
    packEscOffCnt cnt i0 < 2 ^ 32 := by
  unfold packEscOffCnt unpackEscCnt unpackEscOff
  omega

/-- Idempotent conversion / magic guard for `kP3B2SparseDirMagic` (`0x32533431`). -/
structure SparseDirHeaderState where
  magic      : Nat
  numEscapes : Nat

def ensureSparseDir (hdr : SparseDirHeaderState) : SparseDirHeaderState :=
  if hdr.magic == kP3B2SparseDirMagic then hdr
  else { hdr with magic := kP3B2SparseDirMagic }

theorem sparseDir_magic_distinct_and_idempotent (hdr : SparseDirHeaderState) :
    kP3B2SparseDirMagic ≠ kP3B2LegacyCsrMagic ∧
    (ensureSparseDir hdr).magic = kP3B2SparseDirMagic ∧
    ensureSparseDir (ensureSparseDir hdr) = ensureSparseDir hdr := by
  refine ⟨by decide, ?_, ?_⟩
  · unfold ensureSparseDir
    by_cases h : hdr.magic = kP3B2SparseDirMagic
    · simp [h]
    · simp [beq_false_of_ne h]
  · unfold ensureSparseDir
    by_cases h : hdr.magic = kP3B2SparseDirMagic
    · simp [h]
    · simp [beq_false_of_ne h]

-- ============================================================================
-- 3. Transactional `VerifyStageBuffer` & `ratio=2` COW Fork (`c_start < c_end`)
-- ============================================================================

def compStart (startPos : Nat) : Nat := startPos / 2
def compEnd (startPos len : Nat) : Nat := (startPos + len) / 2

/-- Row predicate for rows copied/allocated during a `ratio=2` COW fork/append
    with the fixed `if (c_start < c_end)` guard. -/
def cowCopiesRow (cStart cEnd r : Nat) : Prop :=
  cStart < cEnd ∧ cStart ≤ r ∧ r < cEnd

/-- Exact count of compressed pages touched/cloned during a `ratio=2` COW fork/append:
    `0` when `c_start == c_end` (odd-token partial only!), and strictly
    `(c_end - 1) / 128 - c_start / 128 + 1` when `c_start < c_end`. -/
def cowPagesCloned (cStart cEnd : Nat) : Nat :=
  if cStart < cEnd then (cEnd - 1) / kPageRows - cStart / kPageRows + 1
  else 0

/-- When `c_start < c_end`, strictly the newly completed compressed rows `[c_start, c_end)`
    are copied/allocated — ZERO rows in `[0, c_start)` are mass-cloned! -/
theorem cow_fork_zero_mass_clone_prefix
    {cStart cEnd : Nat} (hlt : cStart < cEnd) :
    (∀ r, r < cStart → ¬ cowCopiesRow cStart cEnd r) ∧
    (∀ r, cStart ≤ r → r < cEnd → cowCopiesRow cStart cEnd r) ∧
    cowPagesCloned cStart cEnd ≥ 1 ∧
    cowPagesCloned cStart cEnd ≤ (cEnd - cStart) / kPageRows + 2 := by
  unfold cowCopiesRow cowPagesCloned kPageRows
  simp only [hlt, ↓reduceIte]
  refine ⟨?_, ?_, by omega, by omega⟩
  · intro r hr hcopy; omega
  · intro r h1 h2; exact ⟨trivial, h1, h2⟩

/-- When `c_start == c_end` (in particular, appending 1 token at an even `startPos`,
    leaving only an odd-token partial row), ZERO compressed pages are cloned! -/
theorem cow_fork_zero_pages_on_odd_partial
    {startPos : Nat} (heven : startPos % 2 = 0) :
    compStart startPos = compEnd startPos 1 ∧
    cowPagesCloned (compStart startPos) (compEnd startPos 1) = 0 ∧
    ∀ r, ¬ cowCopiesRow (compStart startPos) (compEnd startPos 1) r := by
  unfold compStart compEnd cowPagesCloned cowCopiesRow
  have heq : startPos / 2 = (startPos + 1) / 2 := by omega
  refine ⟨heq, ?_, ?_⟩
  · simp [heq]
  · intro r h; omega

/-- Transactional `VerifyStageBuffer` commit guard (`c_b == 0` no-op preserves committed state). -/
def commitVerifySlotPos (committedPos acceptedCount : Nat) : Nat :=
  if acceptedCount == 0 then committedPos else committedPos + acceptedCount

theorem verifyStage_commit_guard_sound (committedPos acceptedCount : Nat) :
    commitVerifySlotPos committedPos 0 = committedPos ∧
    (acceptedCount > 0 → commitVerifySlotPos committedPos acceptedCount = committedPos + acceptedCount) := by
  unfold commitVerifySlotPos
  constructor
  · simp
  · intro hpos
    have hne : (acceptedCount == 0) = false := beq_false_of_ne (Nat.ne_of_gt hpos)
    simp [hne]

-- ============================================================================
-- 4. TreeSpark & C7 Guard Soundness
-- ============================================================================

/-- `0xFFFF` root sentinel is strictly disjoint from all valid tree node indices `r < 64`
    and all verify row indices `m < m_verify_cap = 512`. -/
theorem tree_root_sentinel_disjoint {r m : Nat}
    (hr : r < kO3bMaxTreeNodes) (hm : m < kO3bVerifyMetaCapM) :
    r ≠ kO3bTreeRootSentinel ∧ m ≠ kO3bTreeRootSentinel := by
  unfold kO3bMaxTreeNodes kO3bVerifyMetaCapM kO3bTreeRootSentinel at *
  omega

/-- Exact `verify_total_pool_rows` buffer capacity guard (`v41_integrated_forward_impl.h:516`,
    NP-3 `kVerifyStageCapM = 512`): `M * 512 <= 262,144 <-> M <= 512`. -/
theorem verify_pool_rows_cap_iff (M : Nat) :
    M * kIdxTopK ≤ kO3bVerifyPoolRowsCap ↔ M ≤ 512 := by
  unfold kIdxTopK kO3bVerifyPoolRowsCap
  omega

/-- Whenever `M <= 512`, every `(m, k)` access `m * 512 + k` is strictly in bounds of
    `verify_total_pool_rows` (`262,144`), whereas `M = 513` overflows! -/
theorem verify_pool_rows_in_bounds_and_sharp
    {M m k : Nat} (hM : M ≤ 512) (hm : m < M) (hk : k < kIdxTopK) :
    m * kIdxTopK + k < kO3bVerifyPoolRowsCap ∧
    513 * kIdxTopK > kO3bVerifyPoolRowsCap := by
  unfold kIdxTopK kO3bVerifyPoolRowsCap at *
  omega

/-- Real `idx_scores_u16` byte cap (`indexer_w0p1v2_dispatch.h:157`,
    `v41_integrated_model_exec.mm:481`): `total_q * P_stride * 2 <= kP5VerifyScoresMaxBytes (128 MiB)`. -/
def p5VerifyScoresBytes (totalQ pStride : Nat) : Nat :=
  totalQ * pStride * 2

def p5VerifyScoresSafe (totalQ pStride : Nat) : Prop :=
  p5VerifyScoresBytes totalQ pStride ≤ kP5VerifyScoresMaxBytes

/-- Whenever `total_q * P_stride * 2 <= 128 MiB`, every `(q, p)` write to `idx_scores_u16`
    stays strictly within `kP5VerifyScoresMaxBytes` (`134,217,728 B`) and `67,108,864` `uint16_t` elements! -/
theorem p5_idx_scores_u16_cap_bounds
    {totalQ pStride q p : Nat}
    (hsafe : p5VerifyScoresSafe totalQ pStride)
    (hq : q < totalQ) (hp : p < pStride) :
    (q * pStride + p) * 2 + 2 ≤ kP5VerifyScoresMaxBytes ∧
    q * pStride + p < kP5VerifyScoresMaxElems := by
  have hrow : (q + 1) * pStride ≤ totalQ * pStride :=
    Nat.mul_le_mul_right pStride (Nat.succ_le_of_lt hq)
  have hlin : q * pStride + p + 1 ≤ totalQ * pStride := by
    have : (q + 1) * pStride = q * pStride + pStride := Nat.succ_mul q pStride
    omega
  unfold p5VerifyScoresSafe p5VerifyScoresBytes kP5VerifyScoresMaxElems kP5VerifyScoresMaxBytes at *
  omega

/-- Exact sharpness of `kP5VerifyScoresMaxBytes = 128 MiB` at `M = 256, P_stride = 262,144`
    (wave-262K 1M compact top-k): `256 * 262,144 * 2 = 128 MiB` passes, while `+1` row or `+1` col fails! -/
theorem p5_idx_scores_u16_sharp_at_256x262144 :
    p5VerifyScoresSafe 256 262144 ∧
    ¬ p5VerifyScoresSafe 257 262144 ∧
    ¬ p5VerifyScoresSafe 256 262145 := by
  unfold p5VerifyScoresSafe p5VerifyScoresBytes kP5VerifyScoresMaxBytes
  omega

/-- TreeSpark SWA-128 window distance & circular `win_ring` offset soundness:
    when `winPrior <= basePos + 1`, `kIdx < winPrior <= 128`, and `(winPrior - kIdx) + depthR < 128`,
    the causal distance lies strictly in `[1..127]`, the absolute prior key position is `<= basePos`,
    and the circular ring slot is in `[0..127]` and injective across distinct prior keys! -/
def treeWinDist (winPrior kIdx depthR : Nat) : Nat :=
  (winPrior - kIdx) + depthR

def treeWinRingSlot (basePos winPrior kIdx : Nat) : Nat :=
  (basePos + 1 - winPrior + kIdx) % kWinSize

theorem treespark_win_ring_guard_sound
    {basePos winPrior kIdx kIdx2 depthR : Nat}
    (hbase : winPrior ≤ basePos + 1)
    (hwp : winPrior ≤ kWinSize)
    (hk1 : kIdx < winPrior) (hk2 : kIdx2 < winPrior)
    (hguard : treeWinDist winPrior kIdx depthR < kWinSize) :
    1 ≤ treeWinDist winPrior kIdx depthR ∧
    treeWinDist winPrior kIdx depthR < kWinSize ∧
    basePos + 1 - winPrior + kIdx ≤ basePos ∧
    treeWinRingSlot basePos winPrior kIdx < kWinSize ∧
    (treeWinRingSlot basePos winPrior kIdx = treeWinRingSlot basePos winPrior kIdx2 → kIdx = kIdx2) := by
  unfold treeWinDist treeWinRingSlot kWinSize at *
  refine ⟨by omega, hguard, by omega, Nat.mod_lt _ (by decide), ?_⟩
  intro heq
  omega

-- ============================================================================
-- 5. 6-Level Lock Hierarchy Deadlock-Freedom
-- ============================================================================

/-- All 6 lock levels of the Metal 4.1 runtime & heartbeat subsystem:
    `lifecycle_mu -> forward_mu -> transition_mu -> set_mu[0..31] asc -> external_sets_mu -> runtime_mu`. -/
inductive MutexId where
  | lifecycleMu
  | forwardMu
  | transitionMu
  | setMu (i : Nat)
  | externalSetsMu
  | runtimeMu
  deriving DecidableEq, Repr

/-- Strict numeric rank embedding the 6-level lock hierarchy (`set_mu[0..31]` occupy ranks `3..34`). -/
def mutexRank : MutexId → Nat
  | .lifecycleMu    => 0
  | .forwardMu      => 1
  | .transitionMu   => 2
  | .setMu i        => 3 + i
  | .externalSetsMu => 35
  | .runtimeMu      => 36

/-- The 6-level lock hierarchy is strictly totally ordered for all valid residency set IDs
    `i < j < 32`, with `set_mu` strictly ascending in `i < j` and strictly below `externalSetsMu`. -/
theorem lock_hierarchy_strict_order
    {i j : Nat} (hi : i < kMaxResidencySets) (hj : j < kMaxResidencySets) (hij : i < j) :
    mutexRank .lifecycleMu < mutexRank .forwardMu ∧
    mutexRank .forwardMu < mutexRank .transitionMu ∧
    mutexRank .transitionMu < mutexRank (.setMu i) ∧
    mutexRank (.setMu i) < mutexRank (.setMu j) ∧
    mutexRank (.setMu i) < mutexRank .externalSetsMu ∧
    mutexRank (.setMu j) < mutexRank .externalSetsMu ∧
    mutexRank .externalSetsMu < mutexRank .runtimeMu := by
  simp only [mutexRank, kMaxResidencySets] at *
  omega

/-- A rank-respecting wait-for edge: a thread holding `m1` may only block waiting for `m2`
    when `mutexRank m1 < mutexRank m2`. -/
def RankWaitEdge (m1 m2 : MutexId) : Prop :=
  mutexRank m1 < mutexRank m2

/-- Non-empty transitive wait-for path in a directed wait-for graph. -/
inductive WaitPath {α : Type} (rel : α → α → Prop) : α → α → Prop
  | single {a b : α} : rel a b → WaitPath rel a b
  | step   {a b c : α} : rel a b → WaitPath rel b c → WaitPath rel a c

/-- Every non-empty rank-respecting wait-for path strictly increases `mutexRank`. -/
theorem waitPath_strictly_increases_rank {a b : MutexId}
    (hp : WaitPath RankWaitEdge a b) :
    mutexRank a < mutexRank b := by
  induction hp with
  | single h => exact h
  | step h _ ih => exact Nat.lt_trans h ih

/-- **Deadlock-Freedom Theorem:** No wait-for cycle `m ->+ m` can EVER form among threads
    that acquire locks in strictly increasing `mutexRank` order! -/
theorem lock_hierarchy_deadlock_free (m : MutexId) :
    ¬ WaitPath RankWaitEdge m m := by
  intro hcycle
  have hlt := waitPath_strictly_increases_rank hcycle
  exact Nat.lt_irrefl (mutexRank m) hlt

/-- A thread's lock-acquisition sequence `[m_0, m_1, ..., m_k]` respects the hierarchy
    iff every adjacent acquisition strictly increases `mutexRank`. -/
def ValidAcquireSeq : List MutexId → Prop
  | []             => True
  | [_]            => True
  | m1 :: m2 :: ms => RankWaitEdge m1 m2 ∧ ValidAcquireSeq (m2 :: ms)

/-- In any valid acquisition sequence `m :: ms`, every subsequent lock `x` in `ms`
    has strictly higher rank than `m`, so `m` can NEVER be re-acquired or close a cycle! -/
theorem validAcquireSeq_strictly_above_head :
    ∀ (ms : List MutexId) (m x : MutexId),
      ValidAcquireSeq (m :: ms) → x ∈ ms → mutexRank m < mutexRank x := by
  intro ms
  induction ms with
  | nil =>
    intro _ _ _ hmem
    cases hmem
  | cons m2 rest ih =>
    intro m x ⟨hedge, hrest⟩ hmem
    cases hmem with
    | head => exact hedge
    | tail _ htail => exact Nat.lt_trans hedge (ih m2 x hrest htail)

theorem validAcquireSeq_acyclic (m : MutexId) (ms : List MutexId)
    (hseq : ValidAcquireSeq (m :: ms)) :
    m ∉ ms := by
  intro hmem
  have hlt := validAcquireSeq_strictly_above_head ms m m hseq hmem
  exact Nat.lt_irrefl (mutexRank m) hlt

/-- Negative control: inverted lock orders (e.g., `externalSetsMu -> setMu 0` or
    `setMu 5 -> setMu 2`) are explicitly forbidden by `RankWaitEdge`! -/
theorem inverted_lock_orders_forbidden :
    ¬ RankWaitEdge .externalSetsMu (.setMu 0) ∧
    ¬ RankWaitEdge .runtimeMu .externalSetsMu ∧
    ¬ RankWaitEdge (.setMu 5) (.setMu 2) := by
  simp only [RankWaitEdge, mutexRank]
  omega

-- ============================================================================
-- 6. Next-Pillars v3 PR-ABI-1 Shared Contract Invariants
-- ============================================================================

/-- NP-10 `24/32` residency map (`Set 20 = 3x4.5G`, `Set 21 = 2x4.5G`, `Set 22' = Idx+State32`,
    `Set 24 = Scratch`) leaves exactly `8` spare sets below `32` (`7` spare even with `6` Hybrid
    sets + `Slot 31` attached after Un-map-Before-Grow) and keeps every set `<= 23 GiB`. -/
theorem v3_residency_24_of_32_safe :
    12 + 1 + 7 + 2 + 1 + 1 = kV3ResidencyActiveSets ∧
    kV3ResidencyActiveSets + kV3ResidencySpareSets = kMaxResidencySets ∧
    kLazyKvSet0Slabs + kLazyKvSet1Slabs = kO3bMaxKvSlabs ∧
    kLazyKvSet0Slabs * kvSlabBytes ≤ kMaxSetBytes ∧
    kLazyKvSet1Slabs * kvSlabBytes ≤ kMaxSetBytes ∧
    kIdxStateMergedSetId < kRuntimeScratchSetId ∧
    kRuntimeScratchSetId < 25 := by
  decide

/-- NP-9 `V41CycleReadout` (`64u` emit/row) exact byte layout (`8,704 B`, `128 B` aligned,
    `26,112 B` 3-slot ring) + decoupled `kDraftMaxNeural = 5u` savings (`182,026,240 B` vs `16u`). -/
def v3CycleReadoutBytes : Nat :=
  128 + kP9DsparkMaxReadoutB * kP9DsparkMaxEmitPerRow * 4 +
  kP9DsparkMaxReadoutB * 4 + kP9DsparkMaxReadoutB * 4 +
  kP9DsparkMaxReadoutB * 2 + kP9DsparkMaxReadoutB * 2

theorem v3_cycle_readout_64u_layout_exact :
    v3CycleReadoutBytes = 8704 ∧
    v3CycleReadoutBytes % 128 = 0 ∧
    3 * v3CycleReadoutBytes = 26112 ∧
    kP9DsparkMaxReadoutB * kDraftMaxNeural * 129280 * 2 = 41369600 ∧
    2 * (kP9DsparkMaxReadoutB * kDraftMaxNeural * 129280 * 2) = 82739200 ∧
    (kP9DsparkMaxReadoutB * 16 - kP9DsparkMaxReadoutB * kDraftMaxNeural) * 129280 * 4 = 182026240 := by
  decide

/-- NP-1 per-CB-slot SPSC `freed_pages_ring[3] x 8192`: `197,760 B` total, exact `>= 8` cycle
    headroom at `B = 256` across all `4` KV source layers (`256 * 4 = 1,024` entries/cycle). -/
theorem v3_freed_pages_spsc_3x8192_margin :
    kFreedPagesRingSlots * (384 + kFreedPagesRingCap * 8) = 197760 ∧
    kFreedPagesRingCap = 8 * (256 * 4) ∧
    kDsparkConfLogitsRingSlots * kDsparkConfLogitsSlotBytes = 3072 := by
  decide

/-- PR-ABI-2 10-bucket MoE indirect ABI (+ 1 W2_persist triple = 21 slots, 320 B alloc w/
    bucket_off[16] @ 256, packed tiles_pool[1536] = 24 KiB, worst-case 1,146 <= 1,536 @ M<=8192)
    & NP-10 nibble-split `moe_scale_mode = w13 | (w2 << 4)` exact roundtrip. -/
def packMoeScaleMode (w13 w2 : Nat) : Nat := (w13 % 16) + (w2 % 16) * 16
def unpackMoeScaleW13 (packed : Nat) : Nat := packed % 16
def unpackMoeScaleW2 (packed : Nat) : Nat :=
  let hi := (packed / 16) % 16
  if hi == 0 then packed % 16 else hi

theorem v3_moe_10bucket_and_nibble_scale_mode_roundtrip
    {w13 w2 : Nat} (h13 : w13 < 16) (h2 : w2 < 16) :
    kP3NumBuckets = 10 ∧
    kP3W2IndBase = kP3NumBuckets ∧
    kP3W2PersistIndSlot = 2 * kP3NumBuckets ∧
    kP3NumIndirectSlots = 2 * kP3NumBuckets + 1 ∧
    kP3NumIndirectSlots * 12 = 252 ∧
    kP3NumIndirectSlots * 12 ≤ kP3BucketOffByteOff ∧
    kP3BucketOffByteOff + kP3BucketOffCount * 4 = kP3IndAllocBytes ∧
    kP3IndAllocBytes = 320 ∧
    kP3PackedTilesPoolCap * 16 = 24576 ∧
    384 + (49152 - 384) / 64 = 1146 ∧
    1146 ≤ kP3PackedTilesPoolCap ∧
    unpackMoeScaleW13 (packMoeScaleMode w13 w2) = w13 ∧
    (w2 > 0 → unpackMoeScaleW2 (packMoeScaleMode w13 w2) = w2) ∧
    (w2 = 0 → unpackMoeScaleW2 (packMoeScaleMode w13 0) = w13) := by
  unfold packMoeScaleMode unpackMoeScaleW13 unpackMoeScaleW2
    kP3NumBuckets kP3W2IndBase kP3W2PersistIndSlot kP3NumIndirectSlots
    kP3BucketOffByteOff kP3BucketOffCount kP3IndAllocBytes kP3PackedTilesPoolCap
  refine ⟨rfl, rfl, rfl, rfl, rfl, by decide, rfl, rfl, rfl, by decide, by decide, by omega, ?_, ?_⟩
  · intro hpos
    have hhi : (w13 % 16 + w2 % 16 * 16) / 16 % 16 = w2 := by omega
    have hne : (w2 == 0) = false := beq_false_of_ne (Nat.ne_of_gt hpos)
    simp [hhi, hne]
  · intro hz
    subst hz
    simp
    omega

/-- NP-9: 32 x 4M Chunked Immutable-Epoch `256K_F1` Reversed-SA + `64K` 8B Mutable OA SAM
    total memory budget (`1,624,771,584 B = 1.5132 GiB` upper bound counting 256-tok halo on all
    16 epochs; `1,624,738,816 B` with halo=0 on epoch 0) fits strictly inside the `<= 2.0 GiB`
    adaptive global LRU cap @ `>= 4` KV slabs (`2,147,483,648 B`), and `16,160 B/row` grammar
    bitmask covers all `129,280` tokens (`4,040 * 32 = 129,280`). -/
def kNp9Sam64kMutableBytes : Nat := 8912928
def kNp9Epoch256kF1Bytes   : Nat := (262144 + 256) * 8 + (129280 + 1) * 4
def kNp9GlobalLruCapHigh   : Nat := 2 * 1024 * 1024 * 1024
def kNp9GrammarMaskWords   : Nat := (129280 + 31) / 32

theorem np9_chunked_sam_32x4m_and_grammar_bitmask_bounds :
    32 * (kNp9Sam64kMutableBytes + 16 * kNp9Epoch256kF1Bytes) ≤ kNp9GlobalLruCapHigh ∧
    kNp9GrammarMaskWords = 4040 ∧
    kNp9GrammarMaskWords * 4 = 16160 ∧
    kNp9GrammarMaskWords * 32 = 129280 := by
  decide

-- ============================================================================
-- 7. NP-3 Formal Invariants (H5 -(r_cand+2), bf16_sd2 SK Bounds, ZKC-C, MODE1)
-- ============================================================================

/-- NP-3 RT1-D3-11: `-(r_cand + 2)` sentinel is strictly disjoint from `-1` (empty/invalid),
    lies in `[-65, -2]` for all `r_cand < 64`, and is injective; also proves the legacy
    `-(r_cand + 1)` bug collides with `-1` at `r_cand = 0`. -/
def np3H5Sentinel (rCand : Nat) : Int := - (((rCand + 2 : Nat) : Int))
def np3LegacyH5Sentinel (rCand : Nat) : Int := - (((rCand + 1 : Nat) : Int))

theorem np3_h5_sentinel_disjoint_and_injective
    {r1 r2 : Nat} (hr1 : r1 < 64) (_hr2 : r2 < 64) :
    np3H5Sentinel r1 ≠ -1 ∧
    -65 ≤ np3H5Sentinel r1 ∧ np3H5Sentinel r1 ≤ -2 ∧
    (np3H5Sentinel r1 = np3H5Sentinel r2 → r1 = r2) ∧
    np3LegacyH5Sentinel 0 = -1 := by
  unfold np3H5Sentinel np3LegacyH5Sentinel
  refine ⟨by omega, by omega, by omega, by omega, by omega⟩

/-- NP-3 RT1-D3-13..16: `bf16_sd2_unpack_sk` Split-K router guarantees `SK >= 2` and
    `M * SK <= 128` (zero extra partial RAM beyond `bPartO/M/L`) across all `M in [2..40]`
    for both SWA-128 (`n_tiles = 2`) and pooled CSA2 (`n_tiles = 10`). -/
def np3SelectVerifySk (m nTiles : Nat) : Nat :=
  if m < 2 || m > 40 then 1 else min nTiles (128 / m)

theorem np3_verify_sk_bounds
    {m nTiles : Nat} (hm_lo : 2 ≤ m) (hm_hi : m ≤ 40)
    (ht : nTiles = 2 ∨ nTiles = 10) :
    2 ≤ np3SelectVerifySk m nTiles ∧ m * np3SelectVerifySk m nTiles ≤ 128 := by
  unfold np3SelectVerifySk
  have hcond : (m < 2 || m > 40) = false := by
    have h1 : decide (m < 2) = false := by simp; omega
    have h2 : decide (m > 40) = false := by simp; omega
    simp [h1, h2]
  rw [hcond]
  simp only [Bool.false_eq_true, ↓reduceIte]
  have hdiv_ge : 2 ≤ 128 / m :=
    (Nat.le_div_iff_mul_le (by omega)).mpr (by omega)
  have hmul_le : m * min nTiles (128 / m) ≤ 128 :=
    Nat.le_trans (Nat.mul_le_mul_left m (Nat.min_le_right _ _)) (Nat.mul_div_le 128 m)
  rcases ht with rfl | rfl
  · exact ⟨Nat.le_min.mpr ⟨by omega, hdiv_ge⟩, hmul_le⟩
  · exact ⟨Nat.le_min.mpr ⟨by omega, hdiv_ge⟩, hmul_le⟩

/-- NP-3 RT1-D3-09/10 & RT1-D3-18: Formal model of `rt2_compute_union_base`
    (`p2_decode_attn_bk64.metal:2594-2645`): per-seq clamping, exclusive prefix sum
    `union_base[i] = ∑_{j<i} c_j`, total `acc = ∑_{j<lim} c_j`, and `all_fit` gating. -/
def np3ZkcClamp (maxU c : Nat) : Nat :=
  if maxU > 0 then min c maxU else c

def np3ZkcClampedCounts (maxU : Nat) (raw : List Nat) : List Nat :=
  raw.map (np3ZkcClamp maxU)

def np3ZkcPrefixSum (cs : List Nat) (i : Nat) : Nat :=
  (cs.take i).sum

def np3ZkcTotal (cs : List Nat) : Nat :=
  cs.sum

def np3ZkcFastAllFit (maxU : Nat) (raw : List Nat) (poolCap : Nat) (zkcEnabled : Bool) (nMb : Nat) : Bool :=
  let total := np3ZkcTotal (np3ZkcClampedCounts maxU raw)
  if zkcEnabled || nMb = 0 then
    decide (0 < poolCap ∧ total ≤ poolCap)
  else
    false

/-- Exact prefix-sum recurrence matching `union_base[i+1] = union_base[i] + c_i`. -/
theorem np3_zkc_prefix_step : ∀ (cs : List Nat) (i : Nat) (hi : i < cs.length),
    np3ZkcPrefixSum cs (i + 1) = np3ZkcPrefixSum cs i + cs[i]
  | [], _, hi => by cases hi
  | x :: xs, 0, _ => by simp [np3ZkcPrefixSum]
  | x :: xs, i + 1, hi => by
    have hi' : i < xs.length := Nat.lt_of_succ_lt_succ hi
    have ih := np3_zkc_prefix_step xs i hi'
    unfold np3ZkcPrefixSum at ih ⊢
    simp [List.take_succ_cons, ih, Nat.add_assoc]

private theorem np3_zkc_prefix_mono_of_le (cs : List Nat) :
    ∀ {i j : Nat}, i ≤ j → np3ZkcPrefixSum cs i ≤ np3ZkcPrefixSum cs j := by
  intro i j hij
  induction hij with
  | refl => exact Nat.le_refl _
  | @step m _ ih =>
    by_cases hm : m < cs.length
    · rw [show m.succ = m + 1 from rfl, np3_zkc_prefix_step cs m hm]
      exact Nat.le_trans ih (Nat.le_add_right _ _)
    · unfold np3ZkcPrefixSum at ih ⊢
      have h1 : cs.take m.succ = cs := List.take_of_length_le (by omega)
      have h2 : cs.take m = cs := List.take_of_length_le (by omega)
      rw [h1]
      rw [h2] at ih
      exact ih

/-- Non-vacuous ZKC-C slice safety & disjointness over the real `rt2_compute_union_base`
    prefix-sum arithmetic: when `all_fit = true`, every sequence's packed slice
    `[union_base[i], union_base[i] + c_i)` fits inside `verify_pool_bf` (`poolCap`),
    satisfies the per-sequence `maxU` clamp when `maxU > 0`, and any two distinct
    sequences `i < j` are strictly disjoint (`union_base[i] + c_i ≤ union_base[j]`). -/
theorem np3_zkc_all_fit_slice_bounds_and_disjoint
    (maxU : Nat) (raw : List Nat) (poolCap : Nat) (zkcEnabled : Bool) (nMb : Nat)
    (hfit : np3ZkcFastAllFit maxU raw poolCap zkcEnabled nMb = true) :
    let cs := np3ZkcClampedCounts maxU raw
    0 < poolCap ∧
    np3ZkcTotal cs ≤ poolCap ∧
    (∀ i, (hi : i < cs.length) →
      np3ZkcPrefixSum cs i + cs[i] ≤ poolCap ∧
      (maxU > 0 → cs[i] ≤ maxU)) ∧
    (∀ i j, (hi : i < cs.length) → (hj : j < cs.length) → i < j →
      np3ZkcPrefixSum cs i + cs[i] ≤ np3ZkcPrefixSum cs j) := by
  let cs := np3ZkcClampedCounts maxU raw
  have hcond : 0 < poolCap ∧ np3ZkcTotal cs ≤ poolCap := by
    unfold np3ZkcFastAllFit at hfit
    by_cases hgate : (zkcEnabled || decide (nMb = 0)) = true
    · simp only [hgate] at hfit
      exact of_decide_eq_true hfit
    · simp only [hgate] at hfit
      cases hfit
  have hdisj : ∀ i j, (hi : i < cs.length) → (hj : j < cs.length) → i < j →
      np3ZkcPrefixSum cs i + cs[i] ≤ np3ZkcPrefixSum cs j := by
    intro i j hi _ hij
    rw [← np3_zkc_prefix_step cs i hi]
    exact np3_zkc_prefix_mono_of_le cs (Nat.succ_le_of_lt hij)
  refine ⟨hcond.1, hcond.2, ?_, hdisj⟩
  intro i hi
  constructor
  · have hle_len : np3ZkcPrefixSum cs (i + 1) ≤ np3ZkcPrefixSum cs cs.length :=
      np3_zkc_prefix_mono_of_le cs (Nat.succ_le_of_lt hi)
    have hsum_eq : np3ZkcPrefixSum cs cs.length = np3ZkcTotal cs := by
      unfold np3ZkcPrefixSum np3ZkcTotal
      simp [List.take_length]
    rw [← np3_zkc_prefix_step cs i hi]
    exact Nat.le_trans hle_len (by rw [hsum_eq]; exact hcond.2)
  · intro hmax
    have hget : cs[i] = np3ZkcClamp maxU (raw[i]'(by simpa [cs, np3ZkcClampedCounts] using hi)) := by
      simp [cs, np3ZkcClampedCounts]
    rw [hget]
    unfold np3ZkcClamp
    simp only [hmax, ↓reduceIte]
    exact Nat.min_le_right _ _

/-- Fail-closed fallback: disabling `zkc_c_enabled` with microbatches configured, OR
    supplying `poolCap = 0`, forces `all_fit = false` (no silent single-pass persistence). -/
theorem np3_zkc_disabled_or_zerocap_forces_fallback
    (maxU : Nat) (raw : List Nat) (poolCap : Nat) (zkcEnabled : Bool) (nMb : Nat) :
    (zkcEnabled = false ∧ 0 < nMb → np3ZkcFastAllFit maxU raw poolCap zkcEnabled nMb = false) ∧
    (poolCap = 0 → np3ZkcFastAllFit maxU raw poolCap zkcEnabled nMb = false) := by
  constructor
  · rintro ⟨hdis, hmb⟩
    unfold np3ZkcFastAllFit
    have hne : nMb ≠ 0 := by omega
    simp [hdis, hne]
  · intro hzero
    unfold np3ZkcFastAllFit
    subst hzero
    by_cases hgate : (zkcEnabled || decide (nMb = 0)) = true
    · simp [hgate]
    · simp [hgate]

def np3CompactTopkInvariant (isPacked64H useCompact : Bool) : Bool :=
  !(isPacked64H && useCompact)

theorem np3_mode1_compact_topk_exclusive (isPacked64H useCompact : Bool) :
    np3CompactTopkInvariant isPacked64H useCompact = true ↔
      ¬ (isPacked64H = true ∧ useCompact = true) := by
  cases isPacked64H <;> cases useCompact <;> simp [np3CompactTopkInvariant]

end V41Formal.Option3b
