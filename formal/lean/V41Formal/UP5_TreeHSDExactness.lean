/-!
  V41Formal.UP5_TreeHSDExactness
  1-to-1 formal invariants mirroring Campaign UP-5 v3 (`PILLARS_LOCKED_..._up5-dflash2-dfly2-tau8_v3.md`):
    1. Tree HSD 0.000-nat discrete marginal conservation & zero L1 residual defect
       (`min(p, q) + (p - min(p, q)) = p`, `graft_det` residual suppression)
    2. RelLog AO-GBV subtraction-free `suffix_q` monotonicity (retaining `Q = 0, P > 0` support)
    3. Unified 13-point tile lattice `{16,32,48,64,96,128,144,160,192,256,320,384,512}`
       strict ordering & `verify_pool_rows` bounds (`M * 512 <= 262,144`)
    4. `kStagedKeyTag = 0x40000000u | r_cand` non-negative signed sort & exact roundtrip
    5. `Wave 33E` sentinel (`0x7FFFFFFF`) strictly disjoint from vocab `V = 129,280`
    6. `UP5-P6` `-Wpadded`-clean SoA telemetry framing (`128 B`, `38 B/slot`, `N_tree = 48`
       fits `2 x 1,024 B`, `POT` Mode 2 rings `4 MiB + 8 MiB`), `kUp5ConfLogitsMaxK = 32`,
       `replay_eligibility_mask` (`0x027F`), and `Set 12` Wave 1 / Wave 2 `<= 23.0 GiB` cap
-/

namespace V41Formal.UP5TreeHSD

-- Campaign UP-5 v3 constants (isolated `kUp5*` prefix; zero collision with v41_metal41_abi.h)
def kUp5TileCount            : Nat := 13
def kUp5MaxVerifyRows        : Nat := 512
def kUp5IdxTopK              : Nat := 512
def kUp5VerifyPoolRowsCap    : Nat := 262144
def kUp5StagedKeyTag         : Nat := 1073741824   -- 0x40000000
def kUp5StagedKeyMask        : Nat := 1073741823   -- 0x3FFFFFFF
def kUp5Wave33eSentinel      : Nat := 2147483647   -- 0x7FFFFFFF
def kUp5MaxVocab             : Nat := 129280
def kUp5MetricsEventBytes    : Nat := 128
def kUp5ReplayChunkBytes     : Nat := 1024
def kUp5ReplayFrameHdrBytes  : Nat := 16
def kUp5ReplayMetaBytes      : Nat := 168
def kUp5ReplaySlotSoABytes   : Nat := 38
def kUp5ReplayN48Slots       : Nat := 48
def kUp5ReplayN64Slots       : Nat := 64
def kUp5SpscHeaderBytes      : Nat := 384
def kUp5SpscMetricsCap       : Nat := 32768        -- 2^15 x 128 B = 4.0 MiB
def kUp5SpscReplayCap        : Nat := 8192         -- 2^13 x 1024 B = 8.0 MiB
def kUp5ConfLogitsMaxK       : Nat := 32
def kUp5ConfLogitsSlots      : Nat := 3
def kUp5MaxReadoutB          : Nat := 32
def kUp5Set12MaxMiB          : Nat := 23552        -- 23.000 GiB (mlx#4211 cap)
def kUp5Set12Wave1MiB        : Nat := 22579        -- 22.050 GiB <= 23.000 GiB (ceiling MiB)
def kUp5Set12Wave2MiB        : Nat := 21948        -- 21.433 GiB <= 23.000 GiB (ceiling MiB)
def kUp5EligRequiredMask     : Nat := 639          -- 0x027F (bits 0..6 and bit 9)
def kUp5ZeroDefect           : Nat := 0

-- ============================================================================
-- 1. Tree HSD 0.000-Nat Marginal Conservation & `is_graft_det` Exactness
-- ============================================================================

def treeHsdAccept (p q : Nat) : Nat := min p q
def treeHsdResidual (p q : Nat) : Nat := p - min p q
def treeHsdDefect (p q : Nat) : Nat := p - (treeHsdAccept p q + treeHsdResidual p q)
def graftDetResidual (isGraftDet : Bool) (p q : Nat) : Nat :=
  if isGraftDet then 0 else treeHsdResidual p q

theorem treeHsd_residual_defect_eq_zero (p q : Nat) : treeHsdDefect p q = 0 := by
  unfold treeHsdDefect treeHsdAccept treeHsdResidual
  omega

theorem treeHsd_marginal_conserved (p q : Nat) :
    treeHsdAccept p q + treeHsdResidual p q = p ∧
    (p ≤ q → treeHsdResidual p q = 0) := by
  unfold treeHsdAccept treeHsdResidual
  omega

def sumTargetMass : List (Nat × Nat) → Nat
  | []            => 0
  | (p, _) :: rest => p + sumTargetMass rest

def sumAcceptPlusResidual : List (Nat × Nat) → Nat
  | []            => 0
  | (p, q) :: rest => (treeHsdAccept p q + treeHsdResidual p q) + sumAcceptPlusResidual rest

theorem treeHsd_exact_marginal_sum (pairs : List (Nat × Nat)) :
    sumAcceptPlusResidual pairs = sumTargetMass pairs := by
  induction pairs with
  | nil => rfl
  | cons pq rest ih =>
    cases pq with
    | mk p q =>
      simp only [sumAcceptPlusResidual, sumTargetMass]
      have h := (treeHsd_marginal_conserved p q).1
      omega

theorem graftDet_suppresses_residual (p q : Nat) : graftDetResidual true p q = 0 := by
  simp [graftDetResidual]

theorem up5_zero_defect_constant : kUp5ZeroDefect = 0 := by
  decide

-- ============================================================================
-- 2. RelLog AO-GBV Subtraction-Free `suffix_q` Support Preservation
-- ============================================================================

def suffixQ : List Nat → Nat
  | []       => 0
  | q :: qs  => q + suffixQ qs

theorem rellog_suffixQ_pos_preserved (q : Nat) (qs : List Nat) (hq : 0 < q) :
    0 < suffixQ (q :: qs) := by
  simp only [suffixQ]
  omega

theorem rellog_suffixQ_monotone (q : Nat) (qs : List Nat) :
    suffixQ qs ≤ suffixQ (q :: qs) := by
  simp only [suffixQ]
  omega

-- ============================================================================
-- 3. Unified 13-Point Tile Lattice & `verify_pool_rows` Bounds
-- ============================================================================

def up5TileLattice : List Nat :=
  [16, 32, 48, 64, 96, 128, 144, 160, 192, 256, 320, 384, 512]

def strictlySorted : List Nat → Bool
  | []           => true
  | [_]          => true
  | a :: b :: rs => (a < b) && strictlySorted (b :: rs)

def allTilesValid : List Nat → Bool
  | []      => true
  | m :: rs => (16 ≤ m) && (m ≤ kUp5MaxVerifyRows) && (m % 16 == 0) &&
               (m * kUp5IdxTopK ≤ kUp5VerifyPoolRowsCap) && allTilesValid rs

theorem up5_tile_lattice_count_eq_13 : up5TileLattice.length = 13 := by
  decide

theorem up5_tile_lattice_sorted_and_valid :
    strictlySorted up5TileLattice = true ∧
    allTilesValid up5TileLattice = true := by
  decide

theorem up5_tile_pool_rows_bound (m : Nat) (hm : m ≤ kUp5MaxVerifyRows) :
    m * kUp5IdxTopK ≤ kUp5VerifyPoolRowsCap := by
  unfold kUp5MaxVerifyRows kUp5IdxTopK kUp5VerifyPoolRowsCap at *
  omega

-- ============================================================================
-- 4. `kStagedKeyTag = 0x40000000 | r_cand` Non-Negative Sort & Roundtrip
-- ============================================================================

def encodeStagedKey (rCand : Nat) : Nat :=
  kUp5StagedKeyTag + rCand

def decodeStagedKey (key : Nat) : Nat :=
  key % (2 ^ 30)

theorem up5_staged_key_nonneg_i32 (rCand : Nat) (hr : rCand < kUp5MaxVerifyRows) :
    encodeStagedKey rCand < 2147483648 := by
  unfold encodeStagedKey kUp5StagedKeyTag kUp5MaxVerifyRows at *
  omega

theorem up5_staged_key_roundtrip (rCand : Nat) (hr : rCand < kUp5MaxVerifyRows) :
    decodeStagedKey (encodeStagedKey rCand) = rCand ∧
    kUp5StagedKeyTag ≤ encodeStagedKey rCand := by
  unfold decodeStagedKey encodeStagedKey kUp5StagedKeyTag kUp5MaxVerifyRows at *
  omega

theorem up5_staged_key_strict_mono (r1 r2 : Nat) (h12 : r1 < r2) :
    encodeStagedKey r1 < encodeStagedKey r2 := by
  unfold encodeStagedKey
  omega

-- ============================================================================
-- 5. Wave 33E Sentinel Disjointness From Target Vocabulary `V = 129,280`
-- ============================================================================

theorem up5_wave33e_sentinel_above_vocab : kUp5MaxVocab < kUp5Wave33eSentinel := by
  unfold kUp5MaxVocab kUp5Wave33eSentinel
  omega

theorem up5_wave33e_sentinel_fits_i32 : kUp5Wave33eSentinel < 2147483648 := by
  unfold kUp5Wave33eSentinel
  omega

-- ============================================================================
-- 6. UP5-P6 `-Wpadded`-Clean Telemetry Framing, POT SPSC Rings & Set 12 Cap
-- ============================================================================

def up5ReplayN48Payload : Nat :=
  kUp5ReplayFrameHdrBytes + kUp5ReplayMetaBytes + kUp5ReplayN48Slots * kUp5ReplaySlotSoABytes

def up5ReplayN64Payload : Nat :=
  kUp5ReplayFrameHdrBytes + kUp5ReplayMetaBytes + kUp5ReplayN64Slots * kUp5ReplaySlotSoABytes

def up5ReplayN48TwoChunkBody : Nat :=
  2 * kUp5ReplayChunkBytes - kUp5ReplayFrameHdrBytes

theorem up5_replay_n48_fits_2x1k : up5ReplayN48Payload < up5ReplayN48TwoChunkBody := by
  unfold up5ReplayN48Payload up5ReplayN48TwoChunkBody
    kUp5ReplayFrameHdrBytes kUp5ReplayMetaBytes kUp5ReplayN48Slots
    kUp5ReplaySlotSoABytes kUp5ReplayChunkBytes
  omega

theorem up5_replay_n48_spare_bytes :
    up5ReplayN48TwoChunkBody - up5ReplayN48Payload = 24 := by
  decide

theorem up5_replay_n64_fits_3x1k :
    up5ReplayN64Payload ≤ 3 * kUp5ReplayChunkBytes - 2 * kUp5ReplayFrameHdrBytes := by
  decide

theorem up5_spsc_pot_metrics_in_bounds (idx : Nat) :
    idx % kUp5SpscMetricsCap < kUp5SpscMetricsCap := by
  exact Nat.mod_lt idx (by decide)

theorem up5_spsc_pot_replay_in_bounds (idx : Nat) :
    idx % kUp5SpscReplayCap < kUp5SpscReplayCap := by
  exact Nat.mod_lt idx (by decide)

theorem up5_spsc_pot_and_conf_ring_exact :
    kUp5MetricsEventBytes = 128 ∧
    kUp5SpscHeaderBytes = 384 ∧
    kUp5SpscMetricsCap = 2 ^ 15 ∧
    kUp5SpscReplayCap = 2 ^ 13 ∧
    kUp5SpscMetricsCap * kUp5MetricsEventBytes = 4194304 ∧
    kUp5SpscReplayCap * kUp5ReplayChunkBytes = 8388608 ∧
    kUp5ConfLogitsSlots * kUp5MaxReadoutB * kUp5ConfLogitsMaxK * 4 = 12288 ∧
    kUp5MaxReadoutB * kUp5ConfLogitsMaxK * 4 = 4096 := by
  decide

theorem up5_set12_wave1_wave2_under_23gib :
    kUp5Set12Wave1MiB ≤ kUp5Set12MaxMiB ∧
    kUp5Set12Wave2MiB ≤ kUp5Set12MaxMiB ∧
    kUp5EligRequiredMask = 639 := by
  decide

end V41Formal.UP5TreeHSD
