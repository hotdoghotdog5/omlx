/-!
  V41Formal.ResidencyAndMemoryBudget
  1-to-1 formal invariants mirroring:
    - omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm (<= 32 sets SIGABRT guard + Un-map-Before-Grow)
    - omlx/native/deepseek_v41_metal41/runtime/mmap_arena_loader.mm (<= 2 GiB blit/fill chunking for >4 GiB bug)
    - omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm (check_vm_safety_guard)
    - 512 GiB M5 Ultra physical RAM & UBC file-cache conservation (panics 124048 & 144346!)
-/

namespace V41Formal.Residency

def kMaxResidencySets      : Nat := 32    -- Hard MTL4CommandQueue SIGABRT limit at #33
def kV3ResidencyActiveSets : Nat := 24    -- NP-10 24/32 map (Set 20=3x4.5G, Set 21=2x4.5G, Set 22'=Idx+State32, Set 24=Scratch)
def kV3ResidencySpareSets  : Nat := 8     -- 8 spare sets below hard 32 limit
def kBaseBackboneSets  : Nat := 13    -- 12 MoE C4 + 1 Dense/Head/Embed
def kStateScratchSets  : Nat := 2     -- Set 23 StatePool + Set 24 Scratch
def kEngramFullSets    : Nat := 7     -- Sets 13..19
def kEngramPinnedSets  : Nat := 1     -- Set 13 pinned in Hybrid SSD
def kKvBaseSets        : Nat := 3     -- Sets 20..22
def kKvHybridSets      : Nat := 9     -- 3 base + 6 grown (Sets 25..30)
def kMaxBlitChunkBytes : Nat := 2 * (2 ^ 30)  -- 2 GiB (< 4 GiB macOS 27.2.1 silent-skip bug)
def kDriverBugLimit    : Nat := 4 * (2 ^ 30)  -- 4 GiB silent skip threshold

-- Physical RAM budget in MiB (512 GiB = 524,288 MiB, 480 GiB fallback = 491,520 MiB,
-- live M5 Ultra iogpu.wired_limit_mb = 498,073 MiB = 486.40 GiB)
def kTotalPhysicalMiB          : Nat := 512 * 1024
def kHardWorkingSetMiB         : Nat := 480 * 1024
def kLiveWorkingSetMiB         : Nat := 498073
def kMinOsHeadroomMiB          : Nat := 24 * 1024     -- 24 GiB mandatory headroom so watchdogd/vm_pageout NEVER stalls!
def kMaxSafeCompressorDeltaMiB : Nat := 2 * 1024      -- Turn 79 Option A: comp_delta <= 2 GiB
def kMaxSafeCompressorAbsMiB   : Nat := 16 * 1024     -- Turn 79 Option A: comp_abs <= 16 GiB

-- 1. ResidencyArena state machine & Un-map-Before-Grow <= 32 invariant
structure ArenaSets where
  baseSets     : Nat
  engramSets   : Nat
  kvSets       : Nat
  auxSets      : Nat
  externalSets : Nat := 0

def ArenaSets.total (a : ArenaSets) : Nat :=
  a.baseSets + a.engramSets + a.kvSets + a.auxSets + a.externalSets

def diskStreamDefault : ArenaSets :=
  { baseSets := kBaseBackboneSets, engramSets := 0, kvSets := kKvBaseSets, auxSets := kStateScratchSets }

def fullRamMode : ArenaSets :=
  { baseSets := kBaseBackboneSets, engramSets := kEngramFullSets, kvSets := kKvBaseSets, auxSets := kStateScratchSets }

-- Step 1 of Un-map-Before-Grow (Full RAM -> Hybrid): detach 6 Engram sets FIRST (7 -> 1)
def unmapEngramPhase (a : ArenaSets) : ArenaSets :=
  { a with engramSets := kEngramPinnedSets }

-- Step 2 of Un-map-Before-Grow (Full RAM -> Hybrid): grow 6 KV sets AFTER detach (3 -> 9)
def growKvPhase (a : ArenaSets) : ArenaSets :=
  { a with kvSets := kKvHybridSets }

-- Reverse transition (Hybrid -> Full RAM, residency_arena.mm:693): detach 6 extra KV sets FIRST (9 -> 3)
def unmapExtraKvPhase (a : ArenaSets) : ArenaSets :=
  { a with kvSets := kKvBaseSets }

-- Reverse step 2: re-attach 6 Engram sets AFTER KV detach (1 -> 7)
def attachEngramPhase (a : ArenaSets) : ArenaSets :=
  { a with engramSets := kEngramFullSets }

theorem diskStream_under_cap : diskStreamDefault.total ≤ kMaxResidencySets := by decide
theorem fullRam_under_cap    : fullRamMode.total ≤ kMaxResidencySets := by decide

-- NP-10 24/32 merged residency map (Set 22' = Idx+State32, 8 spare sets below 32)
def v3Merged24Mode : ArenaSets :=
  { baseSets := kBaseBackboneSets, engramSets := kEngramFullSets, kvSets := 2, auxSets := 2 }

theorem v3Residency24_under_cap :
    v3Merged24Mode.total = kV3ResidencyActiveSets ∧
    v3Merged24Mode.total + kV3ResidencySpareSets = kMaxResidencySets ∧
    v3Merged24Mode.total ≤ kMaxResidencySets := by decide

-- Un-map-Before-Grow keeps active sets <= 32 at EVERY intermediate and final step!
theorem unmapBeforeGrow_always_safe :
    fullRamMode.total ≤ kMaxResidencySets ∧
    (unmapEngramPhase fullRamMode).total ≤ kMaxResidencySets ∧
    (growKvPhase (unmapEngramPhase fullRamMode)).total ≤ kMaxResidencySets := by decide

-- Stronger parametric theorem: even with up to 7 external sets attached (total = 32/32!),
-- Un-map-Before-Grow stays <= 32 at every intermediate and final step in BOTH directions!
theorem unmapBeforeGrow_both_directions_safe {ext : Nat} (hext : ext ≤ 7) :
    let start := { fullRamMode with externalSets := ext }
    let midH  := unmapEngramPhase start
    let finH  := growKvPhase midH
    let midR  := unmapExtraKvPhase finH
    let finR  := attachEngramPhase midR
    start.total ≤ kMaxResidencySets ∧
    midH.total ≤ kMaxResidencySets ∧
    finH.total ≤ kMaxResidencySets ∧
    midR.total ≤ kMaxResidencySets ∧
    finR.total ≤ kMaxResidencySets := by
  dsimp only
  simp only [ArenaSets.total, fullRamMode, unmapEngramPhase, growKvPhase,
    unmapExtraKvPhase, attachEngramPhase,
    kBaseBackboneSets, kEngramFullSets, kEngramPinnedSets,
    kKvBaseSets, kKvHybridSets, kStateScratchSets, kMaxResidencySets]
  omega

-- Refutes Grow-Before-Unmap: with just 2 external sets (27/32 active), growing 6 KV sets first hits 33 > 32 (SIGABRT)!
theorem growBeforeUnmap_exceeds_32_with_ext :
    (growKvPhase { fullRamMode with externalSets := 2 }).total > kMaxResidencySets := by decide

-- Interleaved slab-by-slab promotion from diskStreamDefault (s = 0..7) stays <= 25 <= 32 at every slab!
def promoteSlabStep (s : Nat) : ArenaSets :=
  { diskStreamDefault with engramSets := s }

theorem interleavedPromotion_under_cap {s : Nat} (hs : s ≤ kEngramFullSets) :
    (promoteSlabStep s).total ≤ kMaxResidencySets := by
  simp only [promoteSlabStep, diskStreamDefault, ArenaSets.total,
    kBaseBackboneSets, kKvBaseSets, kStateScratchSets, kEngramFullSets, kMaxResidencySets] at *
  omega

-- 2. <= 2 GiB Blit/Fill chunking invariant (prevents macOS 27.2.1 > 4 GiB silent skip)
def blitChunkSize (remaining : Nat) : Nat :=
  min remaining kMaxBlitChunkBytes

theorem blitChunk_strictly_below_4gib (remaining : Nat) :
    blitChunkSize remaining < kDriverBugLimit := by
  unfold blitChunkSize kMaxBlitChunkBytes kDriverBugLimit
  have h : min remaining (2 * 2 ^ 30) ≤ 2 * 2 ^ 30 := Nat.min_le_right _ _
  omega

theorem blitChunk_makes_progress {remaining : Nat} (hpos : remaining > 0) :
    blitChunkSize remaining > 0 ∧ remaining - blitChunkSize remaining < remaining := by
  unfold blitChunkSize kMaxBlitChunkBytes
  have h1 : 0 < min remaining (2 * 2 ^ 30) := by
    apply Nat.lt_min.mpr
    exact ⟨hpos, by decide⟩
  omega

-- 3. Physical RAM + UBC File-Cache Conservation (models the exact 114.67 GiB F_RDAHEAD panic!)
structure SystemMemBudgetMiB where
  backboneMiB     : Nat  -- ~274 GiB = 280,576 MiB
  engramRamMiB    : Nat  -- 0 in disk_stream; ~160 GiB = 163,840 MiB in full ECF4 RAM
  kvScratchMiB    : Nat  -- StatePool + Scratch + active KV
  transientMiB    : Nat  -- Streaming chunk + malloc arena overhead
  ubcFileCacheMiB : Nat  -- Kernel fileBacked UBC cache (MUST stay small via F_NOCACHE + F_RDAHEAD=0!)

def SystemMemBudgetMiB.totalUsed (m : SystemMemBudgetMiB) : Nat :=
  m.backboneMiB + m.engramRamMiB + m.kvScratchMiB + m.transientMiB + m.ubcFileCacheMiB

def SystemMemBudgetMiB.watchdogSafe (m : SystemMemBudgetMiB) : Prop :=
  m.totalUsed + kMinOsHeadroomMiB ≤ kTotalPhysicalMiB

-- Disk-stream default (v4): 274 GiB backbone + 0 Engram + 16 GiB KV/scratch + 4 GiB transient + 16 GiB UBC = 310 GiB << 488 GiB!
def budgetDiskStreamSafe : SystemMemBudgetMiB :=
  { backboneMiB := 274 * 1024, engramRamMiB := 0, kvScratchMiB := 16 * 1024,
    transientMiB := 4 * 1024, ubcFileCacheMiB := 16 * 1024 }

theorem diskStream_watchdog_safe : budgetDiskStreamSafe.watchdogSafe := by
  simp only [SystemMemBudgetMiB.watchdogSafe, SystemMemBudgetMiB.totalUsed, budgetDiskStreamSafe,
    kMinOsHeadroomMiB, kTotalPhysicalMiB]
  omega

-- Full RAM ECF4 ONLY fits safely when F_NOCACHE + F_RDAHEAD=0 keeps UBC <= 16 GiB AND transient <= 4 GiB!
def budgetFullRamWithRdaheadOff : SystemMemBudgetMiB :=
  { backboneMiB := 274 * 1024, engramRamMiB := 160 * 1024, kvScratchMiB := 24 * 1024,
    transientMiB := 4 * 1024, ubcFileCacheMiB := 16 * 1024 }

theorem fullRam_with_rdahead_off_watchdog_safe : budgetFullRamWithRdaheadOff.watchdogSafe := by
  simp only [SystemMemBudgetMiB.watchdogSafe, SystemMemBudgetMiB.totalUsed, budgetFullRamWithRdaheadOff,
    kMinOsHeadroomMiB, kTotalPhysicalMiB]
  omega

-- PROVEN BUG: panic-full-2026-12-20-124048 (ubcFileCache = 115 GiB because F_RDAHEAD was NOT disabled!)
def budgetPanicObserved : SystemMemBudgetMiB :=
  { backboneMiB := 274 * 1024, engramRamMiB := 160 * 1024, kvScratchMiB := 4 * 1024,
    transientMiB := 2 * 1024, ubcFileCacheMiB := 115 * 1024 }

theorem observed_115gib_ubc_violates_watchdog_safety : ¬ budgetPanicObserved.watchdogSafe := by
  simp only [SystemMemBudgetMiB.watchdogSafe, SystemMemBudgetMiB.totalUsed, budgetPanicObserved,
    kMinOsHeadroomMiB, kTotalPhysicalMiB]
  omega

-- Hard budget theorem: whenever backbone >= 274 GiB and engram >= 160 GiB,
-- UBC file-cache + transient + kvScratch MUST stay <= 54 GiB to guarantee 24 GiB OS/watchdogd headroom!
theorem fullRam_requires_bounded_ubc
    (m : SystemMemBudgetMiB)
    (hbb : m.backboneMiB ≥ 274 * 1024)
    (heng : m.engramRamMiB ≥ 160 * 1024)
    (hsafe : m.watchdogSafe) :
    m.kvScratchMiB + m.transientMiB + m.ubcFileCacheMiB ≤ 54 * 1024 := by
  unfold SystemMemBudgetMiB.watchdogSafe SystemMemBudgetMiB.totalUsed
    kMinOsHeadroomMiB kTotalPhysicalMiB at *
  omega

/-- Conservative physical-RAM preflight safety specification (`fileBacked/2` haircut):
    stricter than the live C++ runtime guard `cppCheckVmSafetyGuard` (see
    `promotePreflightSafe_implies_cppCheckVmSafetyGuard` below). Enforces:
    1. `initCaptured = true` (fail-closed if baseline compressor not captured),
    2. `swapoutsDelta = 0`,
    3. `compMiB ≤ kMaxSafeCompressorAbsMiB` (`16 GiB`),
    4. `compMiB - compInitMiB ≤ kMaxSafeCompressorDeltaMiB` (`2 GiB`),
    5. `curMtlMiB + nextAllocMiB + fileBackedMiB / 2 ≤ workingSetMiB` (conservative `+ fileBacked/2` charge),
    6. `nextAllocMiB + kMinOsHeadroomMiB ≤ freeMiB + fileBackedMiB / 2` (conservative `0.5x` reclaimable credit, unconditional even for `nextAllocMiB ≤ 256 MiB`).
    Note: Lean `Nat` subtraction `compMiB - compInitMiB` saturates at `0` when
    `compMiB ≤ compInitMiB`, matching C++ `(comp_bytes > init_compressor_bytes_) ? (comp_bytes - init_compressor_bytes_) : 0ULL`. -/
def promotePreflightSafe
    (workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB compInitMiB compMiB : Nat)
    (initCaptured : Bool) (swapoutsDelta : Nat) : Prop :=
  initCaptured = true ∧
  swapoutsDelta = 0 ∧
  compMiB ≤ kMaxSafeCompressorAbsMiB ∧
  compMiB - compInitMiB ≤ kMaxSafeCompressorDeltaMiB ∧
  curMtlMiB + nextAllocMiB + fileBackedMiB / 2 ≤ workingSetMiB ∧
  nextAllocMiB + kMinOsHeadroomMiB ≤ freeMiB + fileBackedMiB / 2

/-- Exact 1-to-1 predicate mirroring ALL 7 clauses of live C++ `check_vm_safety_guard` in
    `omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm:908-977`:
    1. `statsOk = true` (`host_statistics64(HOST_VM_INFO64) == KERN_SUCCESS`, fail-closed),
    2. `initCaptured = true` (`init_compressor_captured_`, fail-closed),
    3. `swapoutsDelta = 0`,
    4. `compMiB ≤ kMaxSafeCompressorAbsMiB` (`16 GiB`),
    5. `compMiB - compInitMiB ≤ kMaxSafeCompressorDeltaMiB` (`2 GiB`),
    6. `curMtlMiB + nextAllocMiB ≤ workingSetMiB` (live `query_recommended_max_working_set_bytes`, no `+ fileBacked/2`),
    7. `nextAllocMiB > 256 → nextAllocMiB + kMinOsHeadroomMiB ≤ freeMiB + fileBackedMiB + purgeableMiB`
       (1.0x `reclaimable_clean = file_bytes + purgeable_bytes`, skipped for `nextAllocMiB ≤ 256 MiB`). -/
def cppCheckVmSafetyGuard
    (workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB purgeableMiB compInitMiB compMiB : Nat)
    (statsOk initCaptured : Bool) (swapoutsDelta : Nat) : Prop :=
  statsOk = true ∧
  initCaptured = true ∧
  swapoutsDelta = 0 ∧
  compMiB ≤ kMaxSafeCompressorAbsMiB ∧
  compMiB - compInitMiB ≤ kMaxSafeCompressorDeltaMiB ∧
  curMtlMiB + nextAllocMiB ≤ workingSetMiB ∧
  (nextAllocMiB > 256 → nextAllocMiB + kMinOsHeadroomMiB ≤ freeMiB + fileBackedMiB + purgeableMiB)

/-- Fail-closed Mach VM query theorem: if `host_statistics64` fails (`statsOk = false`),
    live C++ `cppCheckVmSafetyGuard` ALWAYS rejects promotion! -/
theorem cppCheckVmSafetyGuard_fail_closed_stats
    (workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB purgeableMiB compInitMiB compMiB : Nat)
    (initCaptured : Bool) (swapoutsDelta : Nat) :
    ¬ cppCheckVmSafetyGuard workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB purgeableMiB
        compInitMiB compMiB false initCaptured swapoutsDelta := by
  unfold cppCheckVmSafetyGuard
  intro h
  exact Bool.false_ne_true h.1

/-- Live C++ guard headroom & safety theorem: for any `workingSetMiB ≤ 512 GiB`, any state passing
    `cppCheckVmSafetyGuard` guarantees `(512 GiB - workingSetMiB)` physical headroom below 512 GiB
    on `curMtlMiB + nextAllocMiB`, valid Mach VM stats (`statsOk = true`), initialized baseline
    (`initCaptured = true`), zero swapouts (`swapoutsDelta = 0`), `compMiB ≤ 16 GiB`,
    `compMiB - compInitMiB ≤ 2 GiB`, AND for multi-slab allocations (`nextAllocMiB > 256 MiB`),
    `>= 24 GiB` `free + fileBacked + purgeable` headroom post-allocation! -/
theorem cppCheckVmSafetyGuard_implies_workingSet_headroom
    (workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB purgeableMiB compInitMiB compMiB : Nat)
    (statsOk initCaptured : Bool) (swapoutsDelta : Nat)
    (hws : workingSetMiB ≤ kTotalPhysicalMiB)
    (h : cppCheckVmSafetyGuard workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB purgeableMiB
           compInitMiB compMiB statsOk initCaptured swapoutsDelta) :
    curMtlMiB + nextAllocMiB + (kTotalPhysicalMiB - workingSetMiB) ≤ kTotalPhysicalMiB ∧
    statsOk = true ∧
    initCaptured = true ∧
    swapoutsDelta = 0 ∧
    compMiB ≤ kMaxSafeCompressorAbsMiB ∧
    compMiB - compInitMiB ≤ kMaxSafeCompressorDeltaMiB ∧
    (nextAllocMiB > 256 → (freeMiB + fileBackedMiB + purgeableMiB) - nextAllocMiB ≥ kMinOsHeadroomMiB) := by
  unfold cppCheckVmSafetyGuard at h
  rcases h with ⟨hstats, hinit, hswap, habs, hdelta, hws_le, hfree⟩
  refine ⟨by omega, hstats, hinit, hswap, habs, hdelta, ?_⟩
  intro hbig
  have hf := hfree hbig
  omega

/-- Refinement theorem: the stricter conservative `fileBacked/2` spec (`promotePreflightSafe`)
    strictly implies the exact 1-to-1 live C++ runtime guard (`cppCheckVmSafetyGuard`)
    whenever `host_statistics64` succeeds (`statsOk = true`) for any `purgeableMiB : Nat`! -/
theorem promotePreflightSafe_implies_cppCheckVmSafetyGuard
    (workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB purgeableMiB compInitMiB compMiB : Nat)
    (initCaptured : Bool) (swapoutsDelta : Nat)
    (h : promotePreflightSafe workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB
           compInitMiB compMiB initCaptured swapoutsDelta) :
    cppCheckVmSafetyGuard workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB purgeableMiB
      compInitMiB compMiB true initCaptured swapoutsDelta := by
  unfold promotePreflightSafe at h
  unfold cppCheckVmSafetyGuard
  rcases h with ⟨hinit, hswap, habs, hdelta, hws_le, hfree⟩
  exact ⟨rfl, hinit, hswap, habs, hdelta, by omega, fun _ => by omega⟩

/-- The exact observed state in `panic-full-2026-12-20-144346.0002.panic`
    (274 GiB 40L backbone + 160 GiB L1/L14 RAM Engram + 179 GiB un-evicted fileBacked UBC
    with 122 GiB initial free RAM) is REJECTED by the conservative `fileBacked/2` physical-RAM
    spec `promotePreflightSafe` BEFORE allocating a single slab for ANY working-set cap
    `workingSetMiB ≤ 512 GiB` (including both `480 GiB` fallback and `498,073 MiB` live limit;
    distinct from `cppCheckVmSafetyGuard`, which models the exact 1-to-1 C++ runtime guard). -/
theorem panic144346_blocked_by_promoteGuard
    {workingSetMiB compInitMiB compMiB swapoutsDelta : Nat} {initCaptured : Bool}
    (hws : workingSetMiB ≤ kTotalPhysicalMiB) :
    ¬ promotePreflightSafe workingSetMiB (274 * 1024) (160 * 1024) (122 * 1024) (179 * 1024)
        compInitMiB compMiB initCaptured swapoutsDelta := by
  unfold promotePreflightSafe kTotalPhysicalMiB at *
  omega

/-- General headroom & safety theorem: for any `workingSetMiB ≤ 512 GiB`, any state passing
    `promotePreflightSafe` guarantees `(512 GiB - workingSetMiB)` physical headroom below 512 GiB,
    initialized baseline (`initCaptured = true`), zero swapouts (`swapoutsDelta = 0`),
    `compMiB ≤ 16 GiB`, `compMiB - compInitMiB ≤ 2 GiB`, AND `>= 24 GiB` free+reclaimable RAM post-allocation! -/
theorem promoteGuard_implies_headroom
    (workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB compInitMiB compMiB : Nat)
    (initCaptured : Bool) (swapoutsDelta : Nat)
    (hws : workingSetMiB ≤ kTotalPhysicalMiB)
    (h : promotePreflightSafe workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB
           compInitMiB compMiB initCaptured swapoutsDelta) :
    curMtlMiB + nextAllocMiB + fileBackedMiB / 2 + (kTotalPhysicalMiB - workingSetMiB) ≤ kTotalPhysicalMiB ∧
    initCaptured = true ∧
    swapoutsDelta = 0 ∧
    compMiB ≤ kMaxSafeCompressorAbsMiB ∧
    compMiB - compInitMiB ≤ kMaxSafeCompressorDeltaMiB ∧
    (freeMiB + fileBackedMiB / 2) - nextAllocMiB ≥ kMinOsHeadroomMiB := by
  unfold promotePreflightSafe at h
  rcases h with ⟨hinit, hswap, habs, hdelta, hws_le, hfree⟩
  exact ⟨by omega, hinit, hswap, habs, hdelta, by omega⟩

/-- Concrete specialization for `480 GiB` fallback working set (`kHardWorkingSetMiB`):
    guarantees `>= 32 GiB` (`32 * 1024 MiB`) physical headroom below 512 GiB! -/
theorem promoteGuard_implies_32gib_headroom
    (curMtlMiB nextAllocMiB freeMiB fileBackedMiB compInitMiB compMiB : Nat)
    (initCaptured : Bool) (swapoutsDelta : Nat)
    (h : promotePreflightSafe kHardWorkingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB
           compInitMiB compMiB initCaptured swapoutsDelta) :
    curMtlMiB + nextAllocMiB + fileBackedMiB / 2 + 32 * 1024 ≤ kTotalPhysicalMiB ∧
    initCaptured = true ∧
    swapoutsDelta = 0 ∧
    compMiB ≤ kMaxSafeCompressorAbsMiB ∧
    compMiB - compInitMiB ≤ kMaxSafeCompressorDeltaMiB ∧
    (freeMiB + fileBackedMiB / 2) - nextAllocMiB ≥ kMinOsHeadroomMiB := by
  have hg := promoteGuard_implies_headroom kHardWorkingSetMiB curMtlMiB nextAllocMiB freeMiB
    fileBackedMiB compInitMiB compMiB initCaptured swapoutsDelta (by decide) h
  rcases hg with ⟨hphys, hinit, hswap, habs, hdelta, hfree⟩
  unfold kHardWorkingSetMiB kTotalPhysicalMiB at hphys
  exact ⟨by unfold kTotalPhysicalMiB; omega, hinit, hswap, habs, hdelta, hfree⟩

/-- Concrete specialization for live M5 Ultra `iogpu.wired_limit_mb = 498073` (`kLiveWorkingSetMiB`):
    guarantees `>= 26,215 MiB` physical headroom below 512 GiB (`524,288 - 498,073 = 26,215 MiB`)! -/
theorem promoteGuard_implies_live_headroom
    (curMtlMiB nextAllocMiB freeMiB fileBackedMiB compInitMiB compMiB : Nat)
    (initCaptured : Bool) (swapoutsDelta : Nat)
    (h : promotePreflightSafe kLiveWorkingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB
           compInitMiB compMiB initCaptured swapoutsDelta) :
    curMtlMiB + nextAllocMiB + fileBackedMiB / 2 + 26215 ≤ kTotalPhysicalMiB ∧
    initCaptured = true ∧
    swapoutsDelta = 0 ∧
    compMiB ≤ kMaxSafeCompressorAbsMiB ∧
    compMiB - compInitMiB ≤ kMaxSafeCompressorDeltaMiB ∧
    (freeMiB + fileBackedMiB / 2) - nextAllocMiB ≥ kMinOsHeadroomMiB := by
  have hg := promoteGuard_implies_headroom kLiveWorkingSetMiB curMtlMiB nextAllocMiB freeMiB
    fileBackedMiB compInitMiB compMiB initCaptured swapoutsDelta (by decide) h
  rcases hg with ⟨hphys, hinit, hswap, habs, hdelta, hfree⟩
  unfold kLiveWorkingSetMiB kTotalPhysicalMiB at hphys
  exact ⟨by unfold kTotalPhysicalMiB; omega, hinit, hswap, habs, hdelta, hfree⟩

/-- Fail-closed baseline theorem: if initial `vm_compressor` baseline was not captured
    (`initCaptured = false`), `promotePreflightSafe` ALWAYS rejects promotion! -/
theorem promoteGuard_fail_closed_when_uninitialized
    (workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB compInitMiB compMiB swapoutsDelta : Nat) :
    ¬ promotePreflightSafe workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB
        compInitMiB compMiB false swapoutsDelta := by
  unfold promotePreflightSafe
  intro h
  exact Bool.false_ne_true h.1

/-- Compressor delta spike theorem: any growth `compMiB - compInitMiB > 2 GiB` is BLOCKED
    even when `compMiB ≤ 16 GiB`, `initCaptured = true`, and `swapoutsDelta = 0`! -/
theorem promoteGuard_blocks_compressor_delta_spike
    (workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB compInitMiB compMiB : Nat)
    (initCaptured : Bool) (swapoutsDelta : Nat)
    (hdelta : compMiB - compInitMiB > kMaxSafeCompressorDeltaMiB) :
    ¬ promotePreflightSafe workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB
        compInitMiB compMiB initCaptured swapoutsDelta := by
  unfold promotePreflightSafe at *
  omega

/-- Compressor absolute ceiling theorem: any `compMiB > 16 GiB` is BLOCKED
    even when `compMiB - compInitMiB = 0` (zero delta growth)! -/
theorem promoteGuard_blocks_compressor_abs_spike
    (workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB compInitMiB compMiB : Nat)
    (initCaptured : Bool) (swapoutsDelta : Nat)
    (habs : compMiB > kMaxSafeCompressorAbsMiB) :
    ¬ promotePreflightSafe workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB
        compInitMiB compMiB initCaptured swapoutsDelta := by
  unfold promotePreflightSafe at *
  omega

/-- Swapout guard theorem: any `swapoutsDelta > 0` is unconditionally BLOCKED! -/
theorem promoteGuard_blocks_swapouts
    (workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB compInitMiB compMiB : Nat)
    (initCaptured : Bool) (swapoutsDelta : Nat)
    (hswap : swapoutsDelta > 0) :
    ¬ promotePreflightSafe workingSetMiB curMtlMiB nextAllocMiB freeMiB fileBackedMiB
        compInitMiB compMiB initCaptured swapoutsDelta := by
  unfold promotePreflightSafe at *
  omega

/-- Models the REAL bug at `v41_integrated_model_exec.mm:749` where the per-slab check passed
    a fake `512 MiB` instead of the real `11,674 MiB` (~11.4 GiB) slab size!
    With `free = 25 GiB, fileBacked = 0, comp = 0`, the fake 512 MiB check passed (`25 >= 24`),
    while allocating the real 11.4 GiB slab drops free RAM to `13.6 GiB < 24 GiB`! -/
theorem promote_perslab_512mib_bypass_bug :
    25 * 1024 ≥ kMinOsHeadroomMiB ∧
    ¬ promotePreflightSafe kLiveWorkingSetMiB (440 * 1024) 11674 (25 * 1024) 0 0 0 true 0 := by
  unfold promotePreflightSafe kLiveWorkingSetMiB kMaxSafeCompressorDeltaMiB
    kMaxSafeCompressorAbsMiB kMinOsHeadroomMiB
  omega

-- Non-vacuity witnesses showing promotePreflightSafe IS satisfiable under Turn 79/81 bounds
-- (including pre-existing macOS compressor baseline 10 GiB -> 11 GiB, delta +1 GiB <= 2 GiB, abs <= 16 GiB)!
example : promotePreflightSafe kHardWorkingSetMiB (274 * 1024) (160 * 1024) (220 * 1024) (16 * 1024)
    (10 * 1024) (11 * 1024) true 0 := by
  unfold promotePreflightSafe kHardWorkingSetMiB kMaxSafeCompressorDeltaMiB
    kMaxSafeCompressorAbsMiB kMinOsHeadroomMiB
  exact ⟨rfl, rfl, by omega, by omega, by omega, by omega⟩

example : promotePreflightSafe kLiveWorkingSetMiB (274 * 1024) (160 * 1024) (220 * 1024) (16 * 1024)
    (10 * 1024) (11 * 1024) true 0 := by
  unfold promotePreflightSafe kLiveWorkingSetMiB kMaxSafeCompressorDeltaMiB
    kMaxSafeCompressorAbsMiB kMinOsHeadroomMiB
  exact ⟨rfl, rfl, by omega, by omega, by omega, by omega⟩

-- Concrete Turn 79/81 counterexample witnesses:
-- 1) Delta spike (+2 GiB + 1 MiB) blocked even when abs (10 GiB + 1 MiB) <= 16 GiB!
example : ¬ promotePreflightSafe kLiveWorkingSetMiB (274 * 1024) (160 * 1024) (220 * 1024) (16 * 1024)
    (8 * 1024) (10 * 1024 + 1) true 0 :=
  promoteGuard_blocks_compressor_delta_spike kLiveWorkingSetMiB (274 * 1024) (160 * 1024)
    (220 * 1024) (16 * 1024) (8 * 1024) (10 * 1024 + 1) true 0 (by decide)

-- 2) Absolute cap (> 16 GiB) blocked even when delta == 0!
example : ¬ promotePreflightSafe kLiveWorkingSetMiB (274 * 1024) (160 * 1024) (220 * 1024) (16 * 1024)
    (16 * 1024 + 1) (16 * 1024 + 1) true 0 :=
  promoteGuard_blocks_compressor_abs_spike kLiveWorkingSetMiB (274 * 1024) (160 * 1024)
    (220 * 1024) (16 * 1024) (16 * 1024 + 1) (16 * 1024 + 1) true 0 (by decide)

-- ============================================================================
-- Track B (TB-1) Opt-In k=5 Unnormalized MoE Routing Safety & Track A Isolation
-- ============================================================================
/-- Canonical mirror of `v41::p8::resolve_moe_topk_routing` (`mhc_gate_multiseq_dispatch.mm`):
    returns `(emit_topk, norm_ref_topk)` for a step. -/
def resolveTb1MoeTopk (baseTopk : Nat) (isPrefill isVerify optK5 optK5Specdec : Bool) : Nat × Nat :=
  if optK5 && decide (baseTopk == 6) && ((!isPrefill && !isVerify) || (isVerify && optK5Specdec)) then
    (5, 6)
  else
    (baseTopk, 0)

/-- Track A 0.000000% drift theorem: when `optK5 = false` (default), routing is
    identically `(baseTopk, 0)` across ALL decode/verify/prefill regimes. -/
theorem tb1_default_off_zero_track_a_drift
    (baseTopk : Nat) (isPrefill isVerify optK5Specdec : Bool) :
    resolveTb1MoeTopk baseTopk isPrefill isVerify false optK5Specdec = (baseTopk, 0) := by
  simp [resolveTb1MoeTopk]

/-- TB-1 scope & scratch-bound theorem (v3 RT1-D2-22):
    (1) R=1 decode (`isPrefill=false, isVerify=false`) with `optK5 = true` emits `(5, 6)`;
    (2) Verify (`isVerify=true`) stays at `(6, 0)` for BOTH `isPrefill=true` AND
        `isPrefill=false` unless secondary opt-in `optK5Specdec = true`;
    (3) Pure prefill (`isPrefill=true, isVerify=false`) ALWAYS stays at `(6, 0)`;
    (4) For any `M`, emitted route slots `M * emit_topk <= M * baseTopk` (zero scratch OOB). -/
theorem tb1_scope_and_scratch_bounds
    (M : Nat) (isPrefill isVerify optK5 optK5Specdec : Bool) :
    resolveTb1MoeTopk 6 false false true false = (5, 6) ∧
    resolveTb1MoeTopk 6 false true true false = (6, 0) ∧
    resolveTb1MoeTopk 6 true true true false = (6, 0) ∧
    resolveTb1MoeTopk 6 true true true true = (5, 6) ∧
    resolveTb1MoeTopk 6 true false true true = (6, 0) ∧
    M * (resolveTb1MoeTopk 6 isPrefill isVerify optK5 optK5Specdec).1 ≤ M * 6 := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, ?_⟩
  cases isPrefill <;> cases isVerify <;> cases optK5 <;> cases optK5Specdec <;>
    simp [resolveTb1MoeTopk] <;> omega
-- 4. TB-2 Dynamic Set 20 / Set 21 Byte-Packing (mlx#4211 <= 23 GiB per set, up to 11 slabs <= 16)
def kMaxSetBytesTb2       : Nat := 23 * (2 ^ 30)
def kMaxKvSlabsTurbo      : Nat := 11
def kKvSlabTrackABytes    : Nat := 4831838208   -- 4.50000 GiB
def kKvSlabTq3Bytes       : Nat := 131072 * 24832 -- 3.03125 GiB (3,254,779,904 B)
def kKvSlabTq2Bytes       : Nat := 131072 * 16640 -- 2.03125 GiB (2,181,038,080 B)

def tb2KvGroup0Count (totalSlabs slabBytes : Nat) : Nat :=
  if totalSlabs == 0 then 0
  else if totalSlabs ≤ 5 ∧ slabBytes ≥ 4 * (2 ^ 30) then min totalSlabs 3
  else if slabBytes == 0 ∨ slabBytes > kMaxSetBytesTb2 then 1
  else min (max 1 (kMaxSetBytesTb2 / slabBytes)) totalSlabs

theorem tb2_set20_set21_byte_packing_safe :
    kMaxKvSlabsTurbo ≤ 16 ∧
    tb2KvGroup0Count 5 kKvSlabTrackABytes = 3 ∧
    3 * kKvSlabTrackABytes ≤ kMaxSetBytesTb2 ∧
    (5 - 3) * kKvSlabTrackABytes ≤ kMaxSetBytesTb2 ∧
    tb2KvGroup0Count 11 kKvSlabTq3Bytes = 7 ∧
    7 * kKvSlabTq3Bytes ≤ kMaxSetBytesTb2 ∧
    (11 - 7) * kKvSlabTq3Bytes ≤ kMaxSetBytesTb2 ∧
    tb2KvGroup0Count 11 kKvSlabTq2Bytes = 11 ∧
    11 * kKvSlabTq2Bytes ≤ kMaxSetBytesTb2 := by decide

theorem tb2_set20_general_div_bound
    (totalSlabs slabBytes : Nat)
    (hsb_pos : slabBytes ≥ 1)
    (hsb_le : slabBytes ≤ kMaxSetBytesTb2) :
    min (max 1 (kMaxSetBytesTb2 / slabBytes)) totalSlabs * slabBytes ≤ kMaxSetBytesTb2 := by
  have hdiv_pos : 1 ≤ kMaxSetBytesTb2 / slabBytes := Nat.div_pos hsb_le hsb_pos
  have hmax : max 1 (kMaxSetBytesTb2 / slabBytes) = kMaxSetBytesTb2 / slabBytes :=
    Nat.max_eq_right hdiv_pos
  rw [hmax]
  calc min (kMaxSetBytesTb2 / slabBytes) totalSlabs * slabBytes
      ≤ (kMaxSetBytesTb2 / slabBytes) * slabBytes := Nat.mul_le_mul_right _ (Nat.min_le_left _ _)
    _ ≤ kMaxSetBytesTb2 := Nat.div_mul_le_self kMaxSetBytesTb2 slabBytes

theorem tb2_set20_always_le_23gib
    (totalSlabs slabBytes : Nat)
    (hpos : totalSlabs ≥ 1)
    (hsb_pos : slabBytes ≥ 1)
    (hsb_le : slabBytes ≤ kMaxSetBytesTb2)
    (htrackA_cap : slabBytes ≥ 4 * (2 ^ 30) → totalSlabs ≤ 5 → slabBytes ≤ 7 * (2 ^ 30)) :
    tb2KvGroup0Count totalSlabs slabBytes * slabBytes ≤ kMaxSetBytesTb2 := by
  unfold tb2KvGroup0Count
  have hcond0 : ¬((totalSlabs == 0) = true) := by
    simp only [beq_iff_eq]; omega
  rw [ite_eq_right hcond0]
  by_cases h5 : totalSlabs ≤ 5 ∧ slabBytes ≥ 4 * (2 ^ 30)
  · rw [ite_eq_left h5]
    have h7 : slabBytes ≤ 7 * (2 ^ 30) := htrackA_cap h5.2 h5.1
    have hmin : min totalSlabs 3 ≤ 3 := Nat.min_le_right _ _
    have hmul : min totalSlabs 3 * slabBytes ≤ 3 * slabBytes := Nat.mul_le_mul_right _ hmin
    unfold kMaxSetBytesTb2 at *
    omega
  · rw [ite_eq_right h5]
    have hsb_ok : ¬(slabBytes == 0 ∨ slabBytes > kMaxSetBytesTb2) := by
      simp only [beq_iff_eq]; omega
    rw [ite_eq_right hsb_ok]
    exact tb2_set20_general_div_bound totalSlabs slabBytes hsb_pos hsb_le

-- TB-3 strictly opt-in Track B memory relief bounds (OFF by default -> 0 Track A impact!):
--   Locked v3 24/32 residency map: Set 0..11 (12 MoE) + Set 12 (1 Dense+DSpark) +
--   Set 13..19 (7 Engram) + Set 20..21 (2 KV sets) + Set 22' (1 Idx+State32) + Set 24 (1 Scratch).
--   FP6_E2M3_nz drops Engram 7 -> 6 sets (23/32 active), q3_g64 drops MoE 257.08 -> 221.48 GiB.
def tb3ActiveSets (engramSets : Nat) : Nat :=
  12 + 1 + engramSets + 2 + 1 + 1

theorem tb3_opt_in_engram_sets_under_32 (engramSets : Nat) (he : engramSets ≤ 7) :
    tb3ActiveSets engramSets ≤ kMaxResidencySets := by
  unfold tb3ActiveSets kMaxResidencySets at *
  omega

theorem tb3_fp6_nz_23_of_32_sets :
    tb3ActiveSets 6 = 23 ∧ tb3ActiveSets 7 = 24 ∧ tb3ActiveSets 6 < kMaxResidencySets := by decide

-- 5. Track B TB-4 Opt-In Atomic W2 N-Band SLC Budget & T4 Dual-ANE CED Guard
--    (Mirrors moe_c4_b2_pack.h & tb4_opt_in.py; strictly OFF by default!)
-- ============================================================================
def kP3AtomicW2M1BandMax    : Nat := 1024
def kP3AtomicW2M2BandMax    : Nat := 4096
def kP3AtomicW2SlcCapBytes  : Nat := 64 * 1024 * 1024
def kP3AtomicW2MaxBandBytes : Nat := 40 * 1024 * 1024

def tb4AtomicW2Bands (M : Nat) : Nat :=
  if M ≤ kP3AtomicW2M1BandMax then 1
  else if M ≤ kP3AtomicW2M2BandMax then 2
  else 4

def tb4AtomicW2BandBytes (M : Nat) : Nat :=
  M * (80 / tb4AtomicW2Bands M) * 64 * 4

def tb4YSortedCapBytes (M topk : Nat) : Nat :=
  (M * topk + 64) * 5120 * 2

def tb4AneLateDenseActive
    (optIn : Bool) (cedActive : Bool) (a8Prefill : Bool)
    (isPrefill : Bool) (echo : Bool) (promptLen : Nat) : Bool :=
  optIn && !cedActive && !a8Prefill && isPrefill && (echo || decide (promptLen ≤ 4096))

/-- Every TB-4 Atomic W2 invocation (M <= 8192) fits strictly within 40.00 MiB <= 64 MiB SLC
    and partitions 80 N-tiles evenly with ZERO extra W2 weight reads. -/
theorem tb4_atomic_w2_slc_and_partition_safe (M : Nat) (hM : M ≤ 8192) :
    tb4AtomicW2BandBytes M ≤ kP3AtomicW2MaxBandBytes ∧
    tb4AtomicW2BandBytes M ≤ kP3AtomicW2SlcCapBytes ∧
    tb4AtomicW2Bands M * (80 / tb4AtomicW2Bands M) = 80 := by
  unfold tb4AtomicW2BandBytes tb4AtomicW2Bands
    kP3AtomicW2M1BandMax kP3AtomicW2M2BandMax
    kP3AtomicW2MaxBandBytes kP3AtomicW2SlcCapBytes
  by_cases h1 : M ≤ 1024
  · simp [h1]; omega
  · by_cases h2 : M ≤ 4096
    · simp [h1, h2]; omega
    · simp [h1, h2]; omega

/-- Every TB-4 Atomic W2 band aliases strictly inside `y_sorted` (`(M*topk + 64) * 5120 * 2` bytes)
    for all legal `M ∈ [2..8192]` and `topk ∈ [2..6]`, eliminating extra DRAM scratch. -/
theorem tb4_atomic_w2_band_fits_y_sorted_cap (M topk : Nat)
    (hM_hi : M ≤ 8192) (htk_lo : 2 ≤ topk) :
    tb4AtomicW2BandBytes M ≤ tb4YSortedCapBytes M topk := by
  unfold tb4AtomicW2BandBytes tb4AtomicW2Bands tb4YSortedCapBytes
    kP3AtomicW2M1BandMax kP3AtomicW2M2BandMax
  have hmul : 2 * M ≤ M * topk := by
    simpa [Nat.mul_comm] using Nat.mul_le_mul_left M htk_lo
  by_cases h1 : M ≤ 1024
  · simp [h1]; omega
  · by_cases h2 : M ≤ 4096
    · simp [h1, h2]; omega
    · simp [h1, h2]; omega

/-- Track B TB-4 Dual-ANE T4 late-dense fallback is strictly OFF by default, auto-OFF under CED,
    NEVER activates alongside banned a8_prefill, and stays OFF when promptLen > 4096 without echo. -/
theorem tb4_ane_late_dense_auto_off_guards
    (optIn cedActive a8Prefill isPrefill echo : Bool) (promptLen : Nat) :
    tb4AneLateDenseActive false cedActive a8Prefill isPrefill echo promptLen = false ∧
    tb4AneLateDenseActive optIn true a8Prefill isPrefill echo promptLen = false ∧
    tb4AneLateDenseActive optIn cedActive true isPrefill echo promptLen = false ∧
    (promptLen > 4096 →
      tb4AneLateDenseActive optIn cedActive a8Prefill isPrefill false promptLen = false) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · cases cedActive <;> cases a8Prefill <;> cases isPrefill <;> cases echo <;>
      simp [tb4AneLateDenseActive]
  · cases optIn <;> cases a8Prefill <;> cases isPrefill <;> cases echo <;>
      simp [tb4AneLateDenseActive]
  · cases optIn <;> cases cedActive <;> cases isPrefill <;> cases echo <;>
      simp [tb4AneLateDenseActive]
  · intro hgt
    have hnot : ¬ (promptLen ≤ 4096) := by omega
    cases optIn <;> cases cedActive <;> cases a8Prefill <;> cases isPrefill <;>
      simp [tb4AneLateDenseActive, hnot]

-- 4. NP-11 (RT1-D1-22 & RT1-D1-25): EOF-Safe 16 KiB Direct DMA & M5PACKV3 Disk Gate
-- ============================================================================
def kArenaPageAlign        : Nat := 16384
def kM5PackMinHeadroomGiB  : Nat := 64
def kM5PackMinHeadroomB    : Nat := 64 * (2 ^ 30)

def alignDownPage (x : Nat) : Nat := (x / kArenaPageAlign) * kArenaPageAlign
def alignUpPage   (x : Nat) : Nat := ((x + kArenaPageAlign - 1) / kArenaPageAlign) * kArenaPageAlign

def eofDmaAlignedMin (absBegin : Nat) : Nat := alignDownPage absBegin
def eofDmaTailSpan   (absBegin absEnd : Nat) : Nat := absEnd - eofDmaAlignedMin absBegin
def eofDmaMappedLen  (absBegin absEnd : Nat) : Nat := alignUpPage (max (eofDmaTailSpan absBegin absEnd) 64)
def eofDmaBulkEnd    (absBegin absEnd : Nat) : Nat := max (eofDmaAlignedMin absBegin) (alignDownPage absEnd)
def eofDmaBulkLen    (absBegin absEnd : Nat) : Nat := eofDmaBulkEnd absBegin absEnd - eofDmaAlignedMin absBegin
def eofDmaRem        (absBegin absEnd : Nat) : Nat := absEnd - eofDmaBulkEnd absBegin absEnd

def eofDmaReadLenRoundup (absBegin absEnd fileSize : Nat) : Nat :=
  let rem := eofDmaRem absBegin absEnd
  if rem = 0 then 0
  else min (fileSize - eofDmaBulkEnd absBegin absEnd) (alignUpPage rem)

/-- NP-11 (RT1-D1-22): EOF-safe `mapped_len` 16 KiB direct DMA NEVER over-reads EOF
    and NEVER writes past `mapped_len` (0/82 shards, 0/103 backbone, 0/4 Engram, 0/112 MTP)! -/
theorem eofDma_never_overreads_eof_or_mappedLen
    {absBegin absEnd fileSize : Nat}
    (hle : absBegin ≤ absEnd)
    (heof : absEnd ≤ fileSize) :
    eofDmaBulkEnd absBegin absEnd + eofDmaReadLenRoundup absBegin absEnd fileSize ≤ fileSize ∧
    eofDmaBulkLen absBegin absEnd + eofDmaReadLenRoundup absBegin absEnd fileSize ≤
      eofDmaMappedLen absBegin absEnd := by
  simp only [eofDmaReadLenRoundup, eofDmaBulkLen, eofDmaBulkEnd, eofDmaRem,
    eofDmaMappedLen, eofDmaTailSpan, eofDmaAlignedMin, alignUpPage, alignDownPage, kArenaPageAlign]
  have hdiv_mono : absBegin / 16384 ≤ absEnd / 16384 := Nat.div_le_div_right hle
  have hmul_mono : absBegin / 16384 * 16384 ≤ absEnd / 16384 * 16384 :=
    Nat.mul_le_mul_right 16384 hdiv_mono
  have hbe_eq : max (absBegin / 16384 * 16384) (absEnd / 16384 * 16384) = absEnd / 16384 * 16384 :=
    Nat.max_eq_right hmul_mono
  have h_end_eq : absEnd = (absEnd / 16384) * 16384 + absEnd % 16384 := by
    have hdm := Nat.div_add_mod absEnd 16384
    rw [Nat.mul_comm] at hdm
    exact hdm.symm
  have hr1_lt : absEnd % 16384 < 16384 := Nat.mod_lt absEnd (by decide)
  have h_q1_le_end : (absEnd / 16384) * 16384 ≤ absEnd :=
    Nat.le_trans (Nat.le_add_right ((absEnd / 16384) * 16384) (absEnd % 16384))
      (Nat.le_of_eq h_end_eq.symm)
  have h_rem_eq : absEnd - (absEnd / 16384) * 16384 = absEnd % 16384 := by
    calc absEnd - (absEnd / 16384) * 16384
        = ((absEnd / 16384) * 16384 + absEnd % 16384) - (absEnd / 16384) * 16384 :=
            congrArg (· - (absEnd / 16384) * 16384) h_end_eq
      _ = absEnd % 16384 := Nat.add_sub_cancel_left _ _
  have hsub : (absEnd / 16384 - absBegin / 16384) * 16384 =
      absEnd / 16384 * 16384 - absBegin / 16384 * 16384 := Nat.sub_mul _ _ _
  have h_span_eq : absEnd - absBegin / 16384 * 16384 =
      (absEnd / 16384 - absBegin / 16384) * 16384 + absEnd % 16384 := by
    calc absEnd - absBegin / 16384 * 16384
        = (absEnd / 16384 * 16384 + absEnd % 16384) - absBegin / 16384 * 16384 := by
            exact congrArg (· - absBegin / 16384 * 16384) h_end_eq
      _ = (absEnd % 16384 + absEnd / 16384 * 16384) - absBegin / 16384 * 16384 := by
            rw [Nat.add_comm]
      _ = absEnd % 16384 + (absEnd / 16384 * 16384 - absBegin / 16384 * 16384) :=
            Nat.add_sub_assoc hmul_mono _
      _ = (absEnd / 16384 - absBegin / 16384) * 16384 + absEnd % 16384 := by
            rw [← hsub, Nat.add_comm]
  simp only [hbe_eq, h_rem_eq]
  by_cases hr0 : absEnd % 16384 = 0
  · simp only [hr0, ↓reduceIte, Nat.add_zero]
    constructor
    · exact Nat.le_trans h_q1_le_end heof
    · rw [hsub.symm]
      have h_num_ge : (absEnd / 16384 - absBegin / 16384) * 16384 ≤
          max (absEnd - absBegin / 16384 * 16384) 64 + 16384 - 1 := by
        have h1 : (absEnd / 16384 - absBegin / 16384) * 16384 ≤ absEnd - absBegin / 16384 * 16384 := by
          rw [h_span_eq]; exact Nat.le_add_right _ _
        have h2 : absEnd - absBegin / 16384 * 16384 ≤ max (absEnd - absBegin / 16384 * 16384) 64 :=
          Nat.le_max_left _ _
        exact Nat.le_trans (Nat.le_trans h1 h2) (by omega)
      have hdiv_ge : absEnd / 16384 - absBegin / 16384 ≤
          (max (absEnd - absBegin / 16384 * 16384) 64 + 16384 - 1) / 16384 :=
        (Nat.le_div_iff_mul_le (by decide : 0 < 16384)).mpr h_num_ge
      exact Nat.mul_le_mul_right 16384 hdiv_ge
  · simp only [hr0, ↓reduceIte]
    have hr1_pos : 1 ≤ absEnd % 16384 := Nat.succ_le_of_lt (Nat.pos_of_ne_zero hr0)
    have hru_div : (absEnd % 16384 + 16384 - 1) / 16384 = 1 := by
      apply Nat.le_antisymm
      · exact Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul (by decide : 0 < 16384)).mpr (by
          have : absEnd % 16384 + 16384 - 1 < 16384 + 16384 := Nat.lt_of_lt_of_le (Nat.sub_lt (Nat.add_pos_right _ (by decide)) (by decide)) (Nat.add_le_add_right (Nat.le_of_lt hr1_lt) _)
          exact this))
      · exact (Nat.le_div_iff_mul_le (by decide : 0 < 16384)).mpr (by
          rw [Nat.one_mul]
          have : absEnd % 16384 - 1 + 16384 = absEnd % 16384 + 16384 - 1 := by omega
          rw [← this]
          exact Nat.le_add_left _ _)
    have hru : (absEnd % 16384 + 16384 - 1) / 16384 * 16384 = 16384 := by
      rw [hru_div, Nat.one_mul]
    rw [hru]
    constructor
    · have h1 := Nat.min_le_left (fileSize - absEnd / 16384 * 16384) 16384
      have h2 := Nat.add_le_add_left h1 (absEnd / 16384 * 16384)
      have h3 : absEnd / 16384 * 16384 ≤ fileSize := Nat.le_trans h_q1_le_end heof
      rw [Nat.add_sub_of_le h3] at h2
      exact h2
    · rw [hsub.symm]
      have h1 := Nat.min_le_right (fileSize - absEnd / 16384 * 16384) 16384
      have h2 : (absEnd / 16384 - absBegin / 16384) * 16384 +
          min (fileSize - absEnd / 16384 * 16384) 16384 ≤
          (absEnd / 16384 - absBegin / 16384 + 1) * 16384 := by
        rw [Nat.add_mul, Nat.one_mul]
        exact Nat.add_le_add_left h1 _
      have h_num_ge : (absEnd / 16384 - absBegin / 16384 + 1) * 16384 ≤
          max (absEnd - absBegin / 16384 * 16384) 64 + 16384 - 1 := by
        rw [Nat.add_mul, Nat.one_mul]
        have h_le_m : absEnd - absBegin / 16384 * 16384 ≤
            max (absEnd - absBegin / 16384 * 16384) 64 := Nat.le_max_left _ _
        have h_step : (absEnd / 16384 - absBegin / 16384) * 16384 + 16384 ≤
            ((absEnd / 16384 - absBegin / 16384) * 16384 + absEnd % 16384) + 16384 - 1 := by
          have h_add : (absEnd / 16384 - absBegin / 16384) * 16384 + 16384 ≤
              (absEnd / 16384 - absBegin / 16384) * 16384 + (absEnd % 16384 + 16384 - 1) :=
            Nat.add_le_add_left (by omega) _
          have h_assoc : (absEnd / 16384 - absBegin / 16384) * 16384 + (absEnd % 16384 + 16384 - 1) =
              ((absEnd / 16384 - absBegin / 16384) * 16384 + absEnd % 16384) + 16384 - 1 := by
            have hpos : 1 ≤ absEnd % 16384 + 16384 := Nat.le_trans (by decide : 1 ≤ 16384) (Nat.le_add_left _ _)
            rw [← Nat.add_sub_assoc hpos, ← Nat.add_assoc]
          rw [h_assoc] at h_add
          exact h_add
        rw [← h_span_eq] at h_step
        exact Nat.le_trans h_step (by omega)
      have hdiv_ge : absEnd / 16384 - absBegin / 16384 + 1 ≤
          (max (absEnd - absBegin / 16384 * 16384) 64 + 16384 - 1) / 16384 :=
        (Nat.le_div_iff_mul_le (by decide : 0 < 16384)).mpr h_num_ge
      exact Nat.le_trans h2 (Nat.mul_le_mul_right 16384 hdiv_ge)

/-- Refutes passing `tail_span` instead of `mapped_len` as the DMA bound (real RT1-D1-22 witness:
    `model-00003` run with `abs_begin=0, abs_end=6766963, st_size=2758045503` has
    `bulk_len + read_len_roundup = 6782976 > tail_span = 6766963`, while `<= mapped_len = 6782976`)! -/
theorem eofDma_roundup_exceeds_tailSpan_but_fits_mappedLen :
    eofDmaBulkLen 0 6766963 + eofDmaReadLenRoundup 0 6766963 2758045503 > eofDmaTailSpan 0 6766963 ∧
    eofDmaBulkLen 0 6766963 + eofDmaReadLenRoundup 0 6766963 2758045503 ≤ eofDmaMappedLen 0 6766963 := by
  decide

/-- NP-11 (RT1-D1-25): M5PACKV3 disk-free gate requires `avail >= pack + 64 GiB`;
    live `/System/Volumes/Data` (`468,831,780,864 B` free) is strictly blocked for ALL 4 codecs
    (smallest `tANS12_2s = 457,013,088,191 B`)! -/
def m5PackDiskGateOk (availBytes packBytes : Nat) : Bool :=
  decide (packBytes + kM5PackMinHeadroomB ≤ availBytes)

theorem m5PackDiskGate_blocks_live_2tb_internal :
    m5PackDiskGateOk 468831780864 457013088191 = false ∧
    m5PackDiskGateOk 468831780864 462510755852 = false := by
  decide

-- NP-6 Unified lm_head scratch (Set 24 delta, incl. block_v5 plane in tile_top_val) & Set 12 Option D dual-head bound (<= 23 GiB #4211)
def kNp6Set24ShortlistBytes : Nat :=
  256 * 5120 + 160 * 256 * 4 + 256 * 192 * 2 +
  256 * 2020 * (5 + 4) * 4 +
  256 * 32 * 4 * 2 + 256 * 4 * 3 + 6 * 4

theorem np6_set24_shortlist_under_20mib :
    kNp6Set24ShortlistBytes = 20257816 ∧
    kNp6Set24ShortlistBytes < 20 * 1024 * 1024 := by decide

theorem np6_set12_option_d_fits_23gib :
    23890755584 + 368189440 ≤ 23 * 1024 * 1024 * 1024 := by decide

-- 4. Pillar NP-1: Tier 2 disjoint `(iter & 1)` parity, delta rollback stride bound, & 3-slot SPSC ring size
def np1Tier2BufIdx (iter : Nat) : Nat := iter % 2

theorem np1_tier2_disjoint_iter_parity (iter : Nat) :
    np1Tier2BufIdx iter < 2 ∧ np1Tier2BufIdx iter ≠ np1Tier2BufIdx (iter + 1) := by
  unfold np1Tier2BufIdx
  omega

def np1AlignUp128 (x : Nat) : Nat := ((x + 127) / 128) * 128

def np1DeltaRollbackBytesPerSlot (r : Nat) (hasH2 : Bool) : Nat :=
  let scalarMetaB := 76 + (if hasH2 then 24 else 0)
  let metaB := np1AlignUp128 scalarMetaB
  let partialB := 24576
  let winB := np1AlignUp128 (40 * r * 528)
  let ctxB := np1AlignUp128 (3 * r * 1024)
  let transB := np1AlignUp128 4260
  let r2Slots := (r + 2) / 2
  let tailRows := 3 * r2Slots + r
  let tailB := np1AlignUp128 (tailRows * (288 + 68))
  metaB + partialB + winB + ctxB + transB + tailB

def kNp1DeltaRollbackSlotStride : Nat := 431488
def kNp1SpscRing3SlotsBytes : Nat := 3 * (384 + 8192 * 8)

theorem np1_delta_rollback_bytes_le_stride (r : Nat) (hr : r ≤ 16) (hasH2 : Bool) :
    np1DeltaRollbackBytesPerSlot r hasH2 ≤ kNp1DeltaRollbackSlotStride ∧
    32 * kNp1DeltaRollbackSlotStride ≤ 14 * 1024 * 1024 ∧
    3 * 32 * kNp1DeltaRollbackSlotStride ≤ 40 * 1024 * 1024 ∧
    kNp1SpscRing3SlotsBytes = 197760 := by
  refine ⟨?_, by decide, by decide, by decide⟩
  unfold np1DeltaRollbackBytesPerSlot np1AlignUp128 kNp1DeltaRollbackSlotStride
  dsimp only
  have hm : ((76 + (if hasH2 then 24 else 0) + 127) / 128) * 128 = 128 := by
    cases hasH2 <;> decide
  have hw : ((40 * r * 528 + 127) / 128) * 128 ≤ 337920 := by
    calc ((40 * r * 528 + 127) / 128) * 128
        ≤ ((40 * 16 * 528 + 127) / 128) * 128 :=
          Nat.mul_le_mul_right 128 (Nat.div_le_div_right (by omega))
      _ = 337920 := by decide
  have hc : ((3 * r * 1024 + 127) / 128) * 128 ≤ 49152 := by
    calc ((3 * r * 1024 + 127) / 128) * 128
        ≤ ((3 * 16 * 1024 + 127) / 128) * 128 :=
          Nat.mul_le_mul_right 128 (Nat.div_le_div_right (by omega))
      _ = 49152 := by decide
  have htr : ((4260 + 127) / 128) * 128 = 4352 := by decide
  have hr2 : (r + 2) / 2 ≤ 9 := by omega
  have ht : (((3 * ((r + 2) / 2) + r) * (288 + 68) + 127) / 128) * 128 ≤ 15360 := by
    calc (((3 * ((r + 2) / 2) + r) * (288 + 68) + 127) / 128) * 128
        ≤ (((3 * 9 + 16) * (288 + 68) + 127) / 128) * 128 :=
          Nat.mul_le_mul_right 128 (Nat.div_le_div_right (by omega))
      _ ≤ 15360 := by decide
  omega

theorem np1_delta_rollback_h2_fits_meta (r : Nat) :
    76 + 24 ≤ 128 ∧
    np1DeltaRollbackBytesPerSlot r true = np1DeltaRollbackBytesPerSlot r false := by
  refine ⟨by decide, ?_⟩
  unfold np1DeltaRollbackBytesPerSlot np1AlignUp128
  dsimp only
  simp only [↓reduceIte, Bool.false_eq_true]

-- ============================================================================
-- 4. UP4-P6 Invariants: <= 29/32 Paired Residency, parked_engram_rs[6],
--    < 5 SpareKvSlab Cap, & Coherent 2-Step floor(active_s + has_spare_slab)
-- ============================================================================
def kUp4MaxActiveResidencySets : Nat := 29
def kUp4MaxKvSlabs             : Nat := 5
def kUp4MinSpareResidencySets  : Nat := 3  -- {29, 30, 31}

def up4PairedMode (kvSlabs : Nat) : ArenaSets :=
  { baseSets := kBaseBackboneSets   -- 12 MoE (0..11) + Dense (12) = 13
    engramSets := kEngramFullSets   -- 13..19 = 7
    kvSets := kvSlabs               -- paired KV+Idx on {20, 21, 25, 26, 27}
    auxSets := 4 }                  -- State32@22, Set24b@23, Set24a@24, SSD@28

-- Even at full 5 paired slabs + optional external Slot 31 drafter (30/32) and
-- Hybrid SSD transition parking Engram 14..19 into parked_engram_rs[6] (outside
-- slots[0..31]!), active slots stay <= 32 AND all 5 paired slabs survive untouched!
theorem up4Paired_5slab_under_29_and_hybrid_safe (kvSlabs ext : Nat)
    (hkv : kvSlabs ≤ kUp4MaxKvSlabs) (hext : ext ≤ 2) :
    (up4PairedMode kvSlabs).total ≤ kUp4MaxActiveResidencySets ∧
    (up4PairedMode kvSlabs).total + ext ≤ kMaxResidencySets ∧
    -- Un-map Engram 14..19 into parked_engram_rs[6] (-6), add up to 6 overflow KV (+6)
    (up4PairedMode kvSlabs).total - 6 + 6 + ext ≤ kMaxResidencySets := by
  simp only [ArenaSets.total, up4PairedMode, kBaseBackboneSets, kEngramFullSets,
    kUp4MaxActiveResidencySets, kUp4MaxKvSlabs, kMaxResidencySets] at *
  omega

-- Refutes storing 6 parked Engram + 6 Hybrid overflow + 23 active inside slots[0..31]:
-- 23 + 6 + 6 = 35 > 32 SlabSlots!
theorem up4_without_parked_engram_overflows_32 :
    23 + 6 + 6 > kMaxResidencySets := by decide

-- Safe < 5u SpareKvSlab pre-wire guard: active_kv_slabs + has_spare_slab < 5
def canPrewireSpareKvSlab (activeSlabs hasSpare maxBatch : Nat) : Prop :=
  activeSlabs + hasSpare < kUp4MaxKvSlabs ∧ maxBatch ≤ 32

-- Guarantees that promoting the pre-wired spare slab NEVER exceeds 5 KV slabs!
theorem spareKvSlab_promotion_bounded {activeSlabs hasSpare maxBatch : Nat}
    (h : canPrewireSpareKvSlab activeSlabs hasSpare maxBatch) :
    activeSlabs + hasSpare + 1 ≤ kUp4MaxKvSlabs := by
  unfold canPrewireSpareKvSlab kUp4MaxKvSlabs at *
  omega

-- Coherent 2-step floor(active_s + has_spare_slab) in GiB (<=2: 32, 3: 24, >=4: 14)
def dynamicFreeRamFloorGiB (activeSlabs hasSpare : Nat) : Nat :=
  let wired := activeSlabs + hasSpare
  if wired ≤ 2 then 32 else if wired = 3 then 24 else 14

theorem dynamicFreeRamFloorGiB_monotone {a b hasSpare : Nat} (h : a ≤ b) :
    dynamicFreeRamFloorGiB b hasSpare ≤ dynamicFreeRamFloorGiB a hasSpare := by
  unfold dynamicFreeRamFloorGiB
  by_cases hb2 : b + hasSpare ≤ 2
  · have ha2 : a + hasSpare ≤ 2 := by omega
    simp [hb2, ha2]
  · by_cases ha2 : a + hasSpare ≤ 2
    · by_cases hb3 : b + hasSpare = 3 <;> simp [hb2, ha2, hb3]
    · by_cases hb3 : b + hasSpare = 3
      · have ha3 : a + hasSpare = 3 := by omega
        simp [hb3, ha3]
      · by_cases ha3 : a + hasSpare = 3 <;> simp [hb2, ha2, hb3, ha3]

end V41Formal.Residency
