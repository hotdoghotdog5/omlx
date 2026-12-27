/-!
  V41Formal.LosslessCedExactness
  1-to-1 formal proofs of exact minimum lossless CED replay tail (`T_exact = 2,541`)
  and triangular wedge tapering for DeepSeek-V4.1-Flash-1214:
    - Exact SWA-128 backward dependency cone induction (`L_last = 39` -> `L_mid = 20`)
    - `exact_wedge` active row start, contiguous `>= 128` coverage of `win_ring[20..39]`
      and `DSpark[37..39]`, and exact layer-to-layer SWA window completeness
    - Exact token-layer savings: flat `50,820` vs wedge `26,690` (`< 53%`) and MoE `24,277` (`< 48%`)
    - Sharpness (`T = 2,540` MUST drift at `L20 -> L21 -> ... -> L39` `win_ring[39]`, `DSpark[39]`,
      and `final_logits[L - 1]`)
    - Prefix-cache snapshot guard soundness (`snap_pos < L - 1` fallback is necessary & sufficient)
    - Capture-tail widening (`cap_tail >= 128` -> `T_eff = cap_tail + 19 * 127`)
-/

namespace V41Formal.LosslessCed

-- Canonical architecture constants (synchronized with v41_metal41_abi.h & config.json)
def kNumLayers      : Nat := 40
def kCandSrcLayer   : Nat := 20     -- L_mid = 20 (last global KV/indexer writer, ratio=1)
def kLastLayer      : Nat := 39     -- L_last = 39
def kWinSize        : Nat := 128    -- Local causal SWA window W = 128
def kWinStep        : Nat := 127    -- Per-layer backward cone expansion W - 1 = 127
def kNumDecLayers   : Nat := 20     -- Decoder half L20..L39 (20 layers)
def kDsparkFirst    : Nat := 37     -- DSpark capture layers {37, 38, 39}
def kTexact         : Nat := 2541   -- Exact minimum lossless CED replay tail

-- ============================================================================
-- 1. Backward SWA-128 Dependency Cone Induction (L39 -> L20)
-- ============================================================================

/-- Recursive backward SWA dependency cone width across `steps` causal SWA-128 layers
    starting from a required trailing width `tailOut` at the top layer. -/
def coneWidthGen (tailOut : Nat) : Nat → Nat
  | 0     => tailOut
  | k + 1 => coneWidthGen tailOut k + (kWinSize - 1)

/-- Required contiguous tail width entering layer `l` (`l <= 39`) so that `L39`
    receives all 128 trailing positions `[L - 128 .. L - 1]` (exact `win_ring[39]`,
    exact `DSpark[39]`, and exact `final_logits[L - 1]`). -/
def coneWidth (l : Nat) : Nat :=
  coneWidthGen kWinSize (kLastLayer - l)

theorem coneWidthGen_closed_form (tailOut steps : Nat) :
    coneWidthGen tailOut steps = tailOut + steps * (kWinSize - 1) := by
  induction steps with
  | zero =>
    simp [coneWidthGen]
  | succ k ih =>
    simp only [coneWidthGen, ih, kWinSize]
    omega

theorem coneWidth_closed_form (l : Nat) :
    coneWidth l = kWinSize + (kLastLayer - l) * (kWinSize - 1) := by
  unfold coneWidth
  exact coneWidthGen_closed_form kWinSize (kLastLayer - l)

theorem coneWidth_step {l : Nat} (hl : l < kLastLayer) :
    coneWidth l = coneWidth (l + 1) + (kWinSize - 1) := by
  have h1 := coneWidth_closed_form l
  have h2 := coneWidth_closed_form (l + 1)
  rw [h1, h2]
  unfold kLastLayer kWinSize at *
  omega

/-- Exact minimum replay tail entering `L20`: `128 + 19 * 127 = 2,541 = 1 + 20 * 127`. -/
theorem texact_backward_induction :
    coneWidth kCandSrcLayer = kTexact ∧
    kTexact = kWinSize + (kLastLayer - kCandSrcLayer) * (kWinSize - 1) ∧
    kTexact = 1 + kNumDecLayers * (kWinSize - 1) := by
  decide

-- ============================================================================
-- 2. Exact Triangular Wedge Active Start, Coverage, & Layer-Transition Soundness
-- ============================================================================

/-- Global active row start at layer `l` for prompt length `L`:
    `activeStart(L, l) = L - (128 + (39 - l) * 127)`. -/
def activeStart (L l : Nat) : Nat :=
  L - coneWidth l

theorem activeStart_closed_form (L l : Nat) :
    activeStart L l = L - (kWinSize + (kLastLayer - l) * (kWinSize - 1)) := by
  unfold activeStart
  rw [coneWidth_closed_form l]

theorem activeStart_boundaries {L : Nat} (hL : L ≥ kTexact) :
    activeStart L kCandSrcLayer = L - 2541 ∧
    activeStart L kLastLayer = L - 128 ∧
    activeStart L kCandSrcLayer + 2541 = L ∧
    activeStart L kLastLayer + 128 = L := by
  have h20 : coneWidth kCandSrcLayer = 2541 := by decide
  have h39 : coneWidth kLastLayer = 128 := by decide
  simp only [activeStart, h20, h39]
  unfold kTexact at hL
  exact ⟨trivial, trivial, by omega, by omega⟩

/-- Every decoder layer `l in [20..39]` computes `>= 128` contiguous tail rows ending at `L - 1`,
    covering 100% of `win_ring[l]` (all `20 x 128` slots) and `DSpark[37..39]` (`>= 128` rows). -/
theorem active_covers_win_ring_and_dspark
    {L l : Nat} (hL : L ≥ kTexact) (hl1 : kCandSrcLayer ≤ l) (hl2 : l ≤ kLastLayer) :
    coneWidth l ≤ kTexact ∧
    L - activeStart L l = coneWidth l ∧
    L - activeStart L l ≥ kWinSize ∧
    activeStart L l + kWinSize ≤ L := by
  have hcw := coneWidth_closed_form l
  unfold activeStart
  rw [hcw]
  unfold kTexact kCandSrcLayer kLastLayer kWinSize at *
  omega

/-- Exact `DSpark[37..39]` capture cone widths: `382` at L37, `255` at L38, `128` at L39 (all >= 128). -/
theorem dspark_layers_exact_widths :
    coneWidth 37 = 382 ∧ coneWidth 38 = 255 ∧ coneWidth 39 = 128 ∧
    ∀ l, kDsparkFirst ≤ l → l ≤ kLastLayer → coneWidth l ≥ kWinSize := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  intro l _h1 _h2
  rw [coneWidth_closed_form l]
  unfold kWinSize
  omega

/-- Every layer transition `l -> l + 1` advances `activeStart` by exactly `127`. -/
theorem activeStart_step_exact
    {L l : Nat} (hL : L ≥ kTexact) (hl1 : kCandSrcLayer ≤ l) (hl2 : l < kLastLayer) :
    activeStart L l + (kWinSize - 1) = activeStart L (l + 1) := by
  have h1 := coneWidth_closed_form l
  have h2 := coneWidth_closed_form (l + 1)
  unfold activeStart
  rw [h1, h2]
  unfold kTexact kCandSrcLayer kLastLayer kWinSize at *
  omega

/-- SWA-128 window completeness across every transition `l -> l + 1`:
    every query `t >= activeStart(L, l + 1)` at layer `l + 1` has its entire causal SWA window
    `[t - 127 .. t]` strictly inside `[activeStart(L, l) .. L - 1]` from layer `l`. -/
theorem transition_swa_window_complete
    {L l t u : Nat}
    (hL : L ≥ kTexact)
    (hl1 : kCandSrcLayer ≤ l) (hl2 : l < kLastLayer)
    (ht1 : activeStart L (l + 1) ≤ t) (ht2 : t < L)
    (hu1 : t ≤ u + (kWinSize - 1)) (hu2 : u ≤ t) :
    activeStart L l ≤ u ∧ u < L := by
  have hstep := activeStart_step_exact hL hl1 hl2
  omega

-- ============================================================================
-- 3. Exact Token-Layer Compute Savings (Flat 50,820 vs Wedge 26,690 < 53%)
-- ============================================================================

def flatTokenLayers : Nat :=
  kNumDecLayers * kTexact

/-- Sum of attention active rows across the first `n` decoder layers from `L39` downward:
    `sum_{k=0}^{n-1} (128 + 127 * k)`. -/
def wedgeAttnTokenLayers : Nat → Nat
  | 0     => 0
  | k + 1 => wedgeAttnTokenLayers k + (kWinSize + k * (kWinSize - 1))

/-- Post-attention `wo_a/wo_b/MoE` rows drop the dead 127 prefix rows on `L20..L38`
    while keeping `128` rows at `L39`. -/
def wedgeMoeTokenLayers : Nat :=
  wedgeAttnTokenLayers (kNumDecLayers - 1) + kWinSize

theorem token_layer_counts_exact :
    flatTokenLayers = 50820 ∧
    wedgeAttnTokenLayers kNumDecLayers = 26690 ∧
    wedgeMoeTokenLayers = 24277 := by
  decide

theorem wedge_strictly_below_53pct_of_flat :
    wedgeAttnTokenLayers kNumDecLayers * 100 < 53 * flatTokenLayers ∧
    wedgeMoeTokenLayers * 100 < 48 * flatTokenLayers := by
  decide

-- ============================================================================
-- 4. Semantic SWA-128 Exactness Induction & Sharpness Proof (`T = 2,540` Fails!)
-- ============================================================================

/-- Semantic exactness predicate after `k` SWA-128 layer transitions starting from `L20`:
    - `k = 0`: entering `L20` (exact on replayed tail `[L - T, L)`).
    - `k + 1`: leaving layer `20 + k` / entering `20 + k + 1` (position `t < L` is exact iff
      every causal SWA-128 key `u` with `t - 127 <= u <= t` was exact entering layer `20 + k`).
    Thus `k = 19` is exactness entering `L39` (`win_ring[39]` & `DSpark[39]`), and
    `k = 20` is exactness leaving `L39` (`final_logits[L - 1]`). -/
def exactAfterSteps (L T : Nat) : Nat → Nat → Prop
  | 0, t     => L - T ≤ t ∧ t < L
  | k + 1, t => t < L ∧ ∀ u, t ≤ u + (kWinSize - 1) → u ≤ t → exactAfterSteps L T k u

/-- Exact characterization of `exactAfterSteps`: for all `L T k t : Nat` with
    `k * (kWinSize - 1) <= t`, position `t` is exact after `k` SWA-128 layers
    IFF `L - T + k * (kWinSize - 1) <= t < L`. -/
theorem exactAfterSteps_iff
    (L T : Nat) :
    ∀ k t, k * (kWinSize - 1) ≤ t →
      (exactAfterSteps L T k t ↔ L - T + k * (kWinSize - 1) ≤ t ∧ t < L) := by
  intro k
  induction k with
  | zero =>
    intro t _ht
    simp [exactAfterSteps]
  | succ k ih =>
    intro t ht
    constructor
    · rintro ⟨htL, hall⟩
      have hu_ge : k * (kWinSize - 1) ≤ t - (kWinSize - 1) := by
        unfold kWinSize at *
        omega
      have hex := hall (t - (kWinSize - 1)) (by unfold kWinSize at *; omega) (by omega)
      have hprev := (ih (t - (kWinSize - 1)) hu_ge).mp hex
      unfold kWinSize at *
      omega
    · rintro ⟨hlo, htL⟩
      refine ⟨htL, ?_⟩
      intro u hu1 hu2
      have hu_ge : k * (kWinSize - 1) ≤ u := by
        unfold kWinSize at *
        omega
      exact (ih u hu_ge).mpr ⟨by unfold kWinSize at *; omega, by omega⟩

/-- Sufficiency of `T_exact = 2,541`: for any prompt `L >= 2,541`, ALL `128` `win_ring[39]` /
    `DSpark[39]` positions `[L - 128 .. L - 1]` AND `final_logits[L - 1]` are 100% exact! -/
theorem texact_2541_sufficient
    {L : Nat} (hL : L ≥ kTexact) :
    (∀ t, L - kWinSize ≤ t → t < L → exactAfterSteps L kTexact 19 t) ∧
    exactAfterSteps L kTexact 20 (L - 1) := by
  constructor
  · intro t ht1 ht2
    have hge : 19 * (kWinSize - 1) ≤ t := by unfold kTexact kWinSize at *; omega
    exact (exactAfterSteps_iff L kTexact 19 t hge).mpr
      ⟨by unfold kTexact kWinSize at *; omega, ht2⟩
  · have hge : 20 * (kWinSize - 1) ≤ L - 1 := by unfold kTexact kWinSize at *; omega
    exact (exactAfterSteps_iff L kTexact 20 (L - 1) hge).mpr
      ⟨by unfold kTexact kWinSize at *; omega, by unfold kTexact at *; omega⟩

/-- Sharpness (`T = 2,540` MUST fail!): excluding position `L - 2,541` at `L20`
    corrupts `L21` position `L - 2,414`, inductively corrupts `L39` position `L - 128`
    (`win_ring[39][L - 128]` and `DSpark[39][L - 128]`), AND corrupts `final_logits[L - 1]`. -/
theorem sharpness_2540_fails_inductively
    {L : Nat} (hL : L ≥ kTexact) :
    ¬ exactAfterSteps L 2540 0 (L - 2541) ∧
    ¬ exactAfterSteps L 2540 1 (L - 2414) ∧
    ¬ exactAfterSteps L 2540 19 (L - 128) ∧
    ¬ exactAfterSteps L 2540 20 (L - 1) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro h
    unfold exactAfterSteps kTexact at *
    omega
  · intro h
    have hge : 1 * (kWinSize - 1) ≤ L - 2414 := by unfold kTexact kWinSize at *; omega
    have hlo := ((exactAfterSteps_iff L 2540 1 (L - 2414) hge).mp h).1
    unfold kTexact kWinSize at *
    omega
  · intro h
    have hge : 19 * (kWinSize - 1) ≤ L - 128 := by unfold kTexact kWinSize at *; omega
    have hlo := ((exactAfterSteps_iff L 2540 19 (L - 128) hge).mp h).1
    unfold kTexact kWinSize at *
    omega
  · intro h
    have hge : 20 * (kWinSize - 1) ≤ L - 1 := by unfold kTexact kWinSize at *; omega
    have hlo := ((exactAfterSteps_iff L 2540 20 (L - 1) hge).mp h).1
    unfold kTexact kWinSize at *
    omega

/-- Any replay tail strictly shorter than `T_exact = 2,541` corrupts BOTH `win_ring[39][L - 128]`
    and `final_logits[L - 1]`. -/
theorem any_tail_below_texact_corrupts_l39
    {L T : Nat} (hL : L ≥ kTexact) (hT : T < kTexact) :
    ¬ exactAfterSteps L T 19 (L - kWinSize) ∧
    ¬ exactAfterSteps L T 20 (L - 1) := by
  constructor
  · intro h
    have hge : 19 * (kWinSize - 1) ≤ L - kWinSize := by unfold kTexact kWinSize at *; omega
    have hlo := ((exactAfterSteps_iff L T 19 (L - kWinSize) hge).mp h).1
    unfold kTexact kWinSize at *
    omega
  · intro h
    have hge : 20 * (kWinSize - 1) ≤ L - 1 := by unfold kTexact kWinSize at *; omega
    have hlo := ((exactAfterSteps_iff L T 20 (L - 1) hge).mp h).1
    unfold kTexact kWinSize at *
    omega

-- ============================================================================
-- 5. Prefix-Cache Snapshot Guard Soundness (`snap_pos < L - 1` Necessary & Sufficient)
-- ============================================================================

/-- In `exact_wedge`, `L39` only executes positions `u in [activeStart(L, 39) .. L - 1]`.
    `win_ring[39]` is complete at snapshot position `snapPos < L` iff every window slot
    `u in [snapPos - 127 .. snapPos]` lies in `[activeStart(L, 39) .. L - 1]`. -/
def wedgeWinRing39Complete (L snapPos : Nat) : Prop :=
  snapPos < L ∧ ∀ u, snapPos ≤ u + (kWinSize - 1) → u ≤ snapPos →
    activeStart L kLastLayer ≤ u ∧ u < L

/-- In `exact_flat` (where CED activates strictly for `L > kTexact`), `win_ring[39]` is
    complete at `snapPos < L` iff every `u in [snapPos - 127 .. snapPos]` satisfies
    `exactAfterSteps L kTexact 19 u`. -/
def flatWinRing39Complete (L T snapPos : Nat) : Prop :=
  snapPos < L ∧ ∀ u, snapPos ≤ u + (kWinSize - 1) → u ≤ snapPos → exactAfterSteps L T 19 u

/-- For ANY snapshot position `snapPos < L - 1` (with `L >= 2,541`), `snapPos` either
    lies strictly before `activeStart(L, 39)` OR leaves `win_ring[39]` incomplete at
    `snapPos - 127` (so `wedgeWinRing39Complete` ALWAYS fails!). -/
theorem prefix_snapshot_before_end_corrupts_winring39
    {L snapPos : Nat} (hL : L ≥ kTexact) (hsnap : snapPos < L - 1) :
    (snapPos < activeStart L kLastLayer ∨ snapPos - (kWinSize - 1) < activeStart L kLastLayer) ∧
    ¬ wedgeWinRing39Complete L snapPos := by
  have hact39 : activeStart L kLastLayer = L - 128 :=
    (activeStart_boundaries hL).2.1
  constructor
  · by_cases hlt : snapPos < activeStart L kLastLayer
    · exact Or.inl hlt
    · right
      unfold kTexact kWinSize at *
      omega
  · intro ⟨_, hall⟩
    by_cases hlt : snapPos < activeStart L kLastLayer
    · have hself := (hall snapPos (by omega) (by omega)).1
      omega
    · have hprev := (hall (snapPos - (kWinSize - 1))
        (by unfold kTexact kWinSize at *; omega) (by omega)).1
      unfold kTexact kWinSize at *
      omega

/-- Necessary & sufficient condition for prefix-cache snapshot soundness under `exact_wedge`:
    for any `L >= 2,541` and `snapPos < L`, `win_ring[39]` is complete IFF `snapPos = L - 1`.
    Thus the `snap_pos < L - 1` fallback guard is strictly necessary and sufficient! -/
theorem prefix_snapshot_wedge_guard_iff
    {L snapPos : Nat} (hL : L ≥ kTexact) (hbound : snapPos < L) :
    wedgeWinRing39Complete L snapPos ↔ snapPos = L - 1 := by
  have hact39 : activeStart L kLastLayer = L - 128 :=
    (activeStart_boundaries hL).2.1
  constructor
  · intro hcomp
    by_cases heq : snapPos = L - 1
    · exact heq
    · have hlt : snapPos < L - 1 := by omega
      exact False.elim ((prefix_snapshot_before_end_corrupts_winring39 hL hlt).2 hcomp)
  · intro heq
    subst heq
    refine ⟨by unfold kTexact at *; omega, ?_⟩
    intro u hu1 hu2
    rw [hact39]
    unfold kTexact kWinSize at *
    omega

/-- Necessary & sufficient condition for prefix-cache snapshot soundness under `exact_flat`
    whenever CED is active (`L > 2,541`): `win_ring[39]` is complete IFF `snapPos = L - 1`. -/
theorem prefix_snapshot_flat_guard_iff
    {L snapPos : Nat} (hL : L > kTexact) (hbound : snapPos < L) :
    flatWinRing39Complete L kTexact snapPos ↔ snapPos = L - 1 := by
  have hstep_zero : ∀ k t, exactAfterSteps L kTexact k t → t ≤ k * (kWinSize - 1) →
      exactAfterSteps L kTexact 0 0 := by
    intro k
    induction k with
    | zero =>
      intro t ht hle
      have ht0 : t = 0 := by omega
      subst ht0
      exact ht
    | succ m ihm =>
      intro t ⟨_, hprev⟩ hle
      by_cases hsmall : t ≤ kWinSize - 1
      · exact ihm 0 (hprev 0 (by omega) (by omega)) (by omega)
      · exact ihm (t - (kWinSize - 1))
          (hprev (t - (kWinSize - 1)) (by omega) (by omega))
          (by unfold kWinSize at *; omega)
  constructor
  · intro ⟨_, hall⟩
    by_cases heq : snapPos = L - 1
    · exact heq
    · have hlt : snapPos < L - 1 := by omega
      by_cases hbig : 19 * (kWinSize - 1) + (kWinSize - 1) ≤ snapPos
      · have hge_u : 19 * (kWinSize - 1) ≤ snapPos - (kWinSize - 1) := by
          unfold kWinSize at *; omega
        have hex := hall (snapPos - (kWinSize - 1))
          (by unfold kWinSize at *; omega) (by omega)
        have hlo := ((exactAfterSteps_iff L kTexact 19 (snapPos - (kWinSize - 1)) hge_u).mp hex).1
        unfold kTexact kWinSize at *
        omega
      · by_cases hmid : 19 * (kWinSize - 1) ≤ snapPos
        · have hex := hall (snapPos - (kWinSize - 1))
            (by unfold kWinSize at *; omega) (by omega)
          have hle0 : snapPos - (kWinSize - 1) ≤ 19 * (kWinSize - 1) := by
            unfold kWinSize at *; omega
          have h0 := hstep_zero 19 (snapPos - (kWinSize - 1)) hex hle0
          unfold exactAfterSteps kTexact at *
          omega
        · have hex := hall snapPos (by omega) (by omega)
          have h0 := hstep_zero 19 snapPos hex (by omega)
          unfold exactAfterSteps kTexact at *
          omega
  · intro heq
    subst heq
    refine ⟨by unfold kTexact at *; omega, ?_⟩
    intro u hu1 hu2
    have hge : L - kWinSize ≤ u := by unfold kTexact kWinSize at *; omega
    exact (texact_2541_sufficient (by omega)).1 u hge (by unfold kTexact at *; omega)

/-- Short-prompt fallback guard: CED activates strictly when `L > kTexact` (`L >= 2,542`),
    guaranteeing `L - kTexact >= 1` (at least 1 prefix token actually skipped). -/
def cedPrefillActive (L : Nat) : Bool :=
  decide (L > kTexact)

theorem cedPrefillActive_iff (L : Nat) :
    cedPrefillActive L = true ↔ L > kTexact := by
  unfold cedPrefillActive
  simp only [decide_eq_true_eq]

theorem cedPrefillActive_false_when_short {L : Nat} (hL : L ≤ kTexact) :
    cedPrefillActive L = false := by
  unfold cedPrefillActive
  simp [Nat.not_lt.mpr hL]

-- ============================================================================
-- 6. Capture-Tail Widening (`cap_tail >= 128` -> `T_eff = cap_tail + 19 * 127`)
-- ============================================================================

/-- Widened replay tail for preserving a `capTail`-token cone at `L39`. -/
def captureTailWidth (capTail : Nat) : Nat :=
  coneWidthGen capTail (kLastLayer - kCandSrcLayer)

theorem captureTailWidth_closed_form (capTail : Nat) :
    captureTailWidth capTail = capTail + 19 * 127 := by
  unfold captureTailWidth
  rw [coneWidthGen_closed_form]
  unfold kLastLayer kCandSrcLayer kWinSize
  rfl

theorem captureTailWidth_128_eq_texact :
    captureTailWidth kWinSize = kTexact := by
  decide

/-- When `capTail >= 128` and `L >= T_eff = capTail + 19 * 127`:
    1. Every position `t in [L - capTail .. L - 1]` entering `L39` (`DSpark[39]` / `win_ring[39]`) is exact,
    2. Every position `t in [L - capTail + 127 .. L - 1]` leaving `L39` is exact, and
    3. `final_logits[L - 1]` is exact! -/
theorem captureTail_widening_sound
    {L capTail : Nat}
    (hcap : capTail ≥ kWinSize)
    (hL : L ≥ captureTailWidth capTail) :
    (∀ t, L - capTail ≤ t → t < L → exactAfterSteps L (captureTailWidth capTail) 19 t) ∧
    (∀ t, L - capTail + (kWinSize - 1) ≤ t → t < L → exactAfterSteps L (captureTailWidth capTail) 20 t) ∧
    exactAfterSteps L (captureTailWidth capTail) 20 (L - 1) := by
  have hcw : captureTailWidth capTail = capTail + 19 * 127 := captureTailWidth_closed_form capTail
  refine ⟨?_, ?_, ?_⟩
  · intro t ht1 ht2
    have hge : 19 * (kWinSize - 1) ≤ t := by unfold kWinSize at *; omega
    exact (exactAfterSteps_iff L (captureTailWidth capTail) 19 t hge).mpr
      ⟨by unfold kWinSize at *; omega, ht2⟩
  · intro t ht1 ht2
    have hge : 20 * (kWinSize - 1) ≤ t := by unfold kWinSize at *; omega
    exact (exactAfterSteps_iff L (captureTailWidth capTail) 20 t hge).mpr
      ⟨by unfold kWinSize at *; omega, ht2⟩
  · have hge : 20 * (kWinSize - 1) ≤ L - 1 := by unfold kWinSize at *; omega
    exact (exactAfterSteps_iff L (captureTailWidth capTail) 20 (L - 1) hge).mpr
      ⟨by unfold kWinSize at *; omega, by unfold kWinSize at *; omega⟩

-- ============================================================================
-- 8. NP-7 Proofs: CED_PARTIAL (C1..C3), FlowPrefill (C4..C5), loadfirst,
--    12T SME2p1 split-E E_cpu=6..8, and Phase-18 wq_b post-P5 reduction
-- ============================================================================

/-- NP-7 C1: Way 1A (`skip_kv_update = true`) is strictly bounded to width <= 4,096. -/
def np7Way1aAllowed (skipKvUpdate : Bool) (m : Nat) : Bool :=
  !skipKvUpdate || (m ≤ 4096)

theorem np7_c1_width_bound_sound {m : Nat} (h : np7Way1aAllowed true m = true) :
    m ≤ 4096 := by
  simpa [np7Way1aAllowed] using h

/-- NP-7 short-suffix guard: cached prefix leaving fewer than `tEff` suffix tokens
    forces fallback to full 40L or `CED_PARTIAL` replay (`skipKvUpdate = true`). -/
def np7CedAllowed (skipKvUpdate : Bool) (start totalL tEff : Nat) : Bool :=
  (totalL > tEff) && (skipKvUpdate || start == 0 || totalL - start ≥ tEff)

theorem np7_short_suffix_guard_sound
    {start totalL tEff : Nat}
    (hs : start > 0) (hlt : totalL - start < tEff) :
    np7CedAllowed false start totalL tEff = false := by
  unfold np7CedAllowed
  have hne : (start == 0) = false := by
    cases start with
    | zero => omega
    | succ _ => rfl
  have hge : decide (totalL - start ≥ tEff) = false := by
    simp [show ¬(totalL - start ≥ tEff) by omega]
  simp [hne, hge]

/-- NP-7 C3: Both GPU (`:4103-4120`) and host (`:3759`) `engram_hist` commit sites
    are skipped whenever `skipKvUpdate = true` or `transactionalVerify = true` or
    `deferCommit = true` (`FlowPrefill`). -/
def np7EngramHistCommitAllowed
    (skipKvUpdate transactionalVerify deferCommit : Bool) : Bool :=
  !skipKvUpdate && !transactionalVerify && !deferCommit

theorem np7_c3_dual_engram_hist_commit_skipped
    (tv dc : Bool) :
    np7EngramHistCommitAllowed true tv dc = false := by
  rfl

/-- NP-7 FlowPrefill C4 (reconciled w/ step_dispatcher.h & Audit #1/#13):
    Exact dedicated checkpoint byte sizes (aligned to 256 B) for `M = 4096`:
    `h4 (160 MiB) + pre (64 KiB) + post (64 KiB) + comb (256 KiB) + idx_topk (8 MiB)`
    plus optional `engram_l14 (+48 MiB)`, `idx_blocks (+32 MiB)`, `dspark_capture (+7.5/15 MiB)`. -/
def np7FlowPrefillCkptBytes (tier dsparkRows : Nat) : Nat :=
  let m : Nat := 4096
  let core : Nat :=
    m * 4 * 5120 * 2 + m * 4 * 4 + m * 4 * 4 + m * 16 * 4 + m * 512 * 4
  let l14 : Nat := if tier ≥ 1 then m * 24 * 256 * 2 else 0
  let idx : Nat := if tier ≥ 2 then m * 2048 * 4 else 0
  let cap : Nat := if tier ≥ 3 then dsparkRows * 3 * 5120 * 2 else 0
  core + l14 + idx + cap

theorem np7_flowprefill_ckpt_monotonic (dsparkRows : Nat) :
    np7FlowPrefillCkptBytes 0 dsparkRows ≤ np7FlowPrefillCkptBytes 1 dsparkRows ∧
    np7FlowPrefillCkptBytes 1 dsparkRows ≤ np7FlowPrefillCkptBytes 2 dsparkRows ∧
    np7FlowPrefillCkptBytes 2 dsparkRows ≤ np7FlowPrefillCkptBytes 3 dsparkRows := by
  simp [np7FlowPrefillCkptBytes]

/-- NP-7 RT1-D2-19: `p4 loadfirst` whitelist is STRICTLY `{wqB, sharedW2}` at `M >= 4096`. -/
inductive Np7DenseOp where
  | wqAWkv
  | wqB
  | indexerWqB
  | woA
  | sharedW13
  | sharedW2
  | engramWkv
  deriving DecidableEq

def np7P4LoadfirstWhitelisted (op : Np7DenseOp) (m : Nat) : Bool :=
  (m ≥ 4096) && (op == Np7DenseOp.wqB || op == Np7DenseOp.sharedW2)

theorem np7_p4_loadfirst_whitelist_exact (op : Np7DenseOp) (m : Nat) :
    np7P4LoadfirstWhitelisted op m = true ↔
      (m ≥ 4096 ∧ (op = Np7DenseOp.wqB ∨ op = Np7DenseOp.sharedW2)) := by
  cases op <;> simp [np7P4LoadfirstWhitelisted]

/-- NP-7 v25: Live-tuned default `E_cpu` for `12T SME2p1 split-E` lies strictly in `[6, 8]` for `M >= 4096`. -/
def np7DefaultSplitEECpu (m : Nat) : Nat :=
  if m ≥ 8192 then 8 else if m ≥ 4096 then 6 else 0

theorem np7_splite_default_e_cpu_range {m : Nat} (hm : m ≥ 4096) :
    6 ≤ np7DefaultSplitEECpu m ∧ np7DefaultSplitEECpu m ≤ 8 := by
  unfold np7DefaultSplitEECpu
  by_cases h8 : m ≥ 8192
  · simp [h8]
  · simp [h8, hm]

/-- NP-7 RT1-D2-17: Reordering `wq_b -> q_buf` post-`P5` at `M = 8,192` drops Phase 18
    by exact `q_buf - qr_aq = 512 MiB - 20 MiB = 492 MiB`. -/
theorem np7_wqb_post_p5_phase18_drop_exact :
    (8192 * 64 * 512 * 2) - (8192 * 1280 * 2) = 492 * 1024 * 1024 := by
  decide

-- 7. UP3-P3: Clamped `L >= 2` Exact Wedge + Post-Attention `L39 M_q = 1`
-- ============================================================================

/-- Clamped active start for ALL `L >= 2` (`Nat` subtraction saturates at `0`).
    Matches C++ `ts = (L > cone) ? (L - cone) : 0u` and Python `max(0, L - cone)`. -/
def activeStartClamped (L l : Nat) : Nat :=
  L - coneWidth l

/-- Clamped active start theorem for ALL `L >= 2` and `l in [20..39]`:
    strictly below `L`, with at least `min L 128` active KV rows entering layer `l`. -/
theorem clampedActiveStart_L_ge_2 {L l : Nat}
    (hL : L ≥ 2) (hl1 : kCandSrcLayer ≤ l) (hl2 : l ≤ kLastLayer) :
    activeStartClamped L l < L ∧
    L - activeStartClamped L l ≥ min L kWinSize := by
  have hcw := coneWidth_closed_form l
  unfold activeStartClamped
  rw [hcw]
  unfold kCandSrcLayer kLastLayer kWinSize at *
  omega

/-- Post-attention token-layer count under `exact_wedge` with `L39 M_q = 1`
    (`L20..L38` drop 127 dead rows post-attn + `L39` drops 127 dead rows post-`win_ring[39]`):
    `24,149 + 1 = 24,150` (and `24,149` when `skip_logits = true`). -/
def wedgePostAttnTokenLayers_L39_1 : Nat :=
  wedgeAttnTokenLayers (kNumDecLayers - 1) + 1

theorem wedgePostAttnTokenLayers_L39_1_exact :
    wedgePostAttnTokenLayers_L39_1 = 24150 ∧
    wedgePostAttnTokenLayers_L39_1 < wedgeMoeTokenLayers ∧
    wedgePostAttnTokenLayers_L39_1 * 100 < 48 * flatTokenLayers := by
  decide

/-- Post-attention `L39 M_q = 1` preserves full `min L 128` rows for Step `A2` (`DSpark[39]`)
    and `win_ring[39]` while writing the sole emitted final row at local index `0 < m_q = 1`. -/
theorem l39_post_attn_m1_preserves_dspark_and_winring {L : Nat} (hL : L ≥ 2) :
    let m_kv := L - activeStartClamped L kLastLayer
    let m_q := 1
    let emitRow := 0
    m_kv = min L kWinSize ∧
    emitRow < m_q ∧
    m_q ≤ m_kv ∧
    activeStartClamped L kLastLayer + m_kv = L := by
  have hcw39 : coneWidth kLastLayer = kWinSize := by
    unfold coneWidth coneWidthGen kLastLayer kWinSize
    rfl
  dsimp only [activeStartClamped]
  rw [hcw39]
  unfold kWinSize at *
  omega

/-- Clamped `win_ring[39]` completeness predicate for ALL `L >= 2` and `snapPos < L`. -/
def wedgeWinRing39CompleteClamped (L snapPos : Nat) : Prop :=
  snapPos < L ∧ ∀ u, snapPos ≤ u + (kWinSize - 1) → u ≤ snapPos →
    activeStartClamped L kLastLayer ≤ u ∧ u < L

/-- Necessary & sufficient prefix-cache snapshot guard for clamped `exact_wedge`
    across ALL `L >= 2` (extending `prefix_snapshot_wedge_guard_iff` below `L = 2,541`!).
    For `L > 128`, `win_ring[39]` is complete at `snapPos` IFF `snapPos = L - 1`;
    for `L <= 128`, `activeStartClamped L 39 = 0`, so every `snapPos < L` is complete. -/
theorem prefix_snapshot_clamped_iff {L snapPos : Nat}
    (hL : L ≥ 2) (hbound : snapPos < L) :
    wedgeWinRing39CompleteClamped L snapPos ↔ (L ≤ kWinSize ∨ snapPos = L - 1) := by
  have hcw39 : coneWidth kLastLayer = kWinSize := by
    unfold coneWidth coneWidthGen kLastLayer kWinSize
    rfl
  constructor
  · intro ⟨_, hall⟩
    by_cases hshort : L ≤ kWinSize
    · exact Or.inl hshort
    · right
      by_cases heq : snapPos = L - 1
      · exact heq
      · have hlt : snapPos < L - 1 := by omega
        have hself := (hall snapPos (by omega) (by omega)).1
        have hprev := (hall (snapPos - (kWinSize - 1))
          (by unfold kWinSize at *; omega) (by omega)).1
        unfold activeStartClamped at hself hprev
        rw [hcw39] at hself hprev
        unfold kWinSize at *
        omega
  · intro hok
    refine ⟨hbound, ?_⟩
    intro u hu1 hu2
    unfold activeStartClamped
    rw [hcw39]
    cases hok with
    | inl hshort => omega
    | inr heq =>
      subst heq
      unfold kWinSize at *
      omega

end V41Formal.LosslessCed
