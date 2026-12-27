#!/usr/bin/env bash
# Lean 4 Build + Exhaustive #print axioms Audit + 36x Intentional Bug-Reintroduction Anti-Cheat Suite
set -euo pipefail

export PATH="$PATH:$HOME/.elan/bin"
if ! command -v lake >/dev/null 2>&1; then
    echo "ERROR: lake not found in PATH or $HOME/.elan/bin" >&2
    exit 1
fi
LEAN_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$LEAN_DIR"

echo "=== [1/3] Clean lake build ==="
lake build

echo "=== [2/3] Strict #print axioms & completeness audit (ONLY propext/Classical.choice/Quot.sound allowed!) ==="
AXIOM_OUT="$(lake env lean V41Formal/CheckAxioms.lean 2>&1)"
echo "$AXIOM_OUT"

python3 - "$LEAN_DIR" "$AXIOM_OUT" <<'PY'
import pathlib, re, sys

lean_dir = pathlib.Path(sys.argv[1])
out = sys.argv[2]

if any(tok in out for tok in ("sorryAx", "warning:", "error:", "Lean.ofReduceBool", "Lean.trustCompiler")):
    print("FAIL: Forbidden token (sorryAx/warning/error/ofReduceBool/trustCompiler) detected!", file=sys.stderr)
    sys.exit(1)

allowed = {"propext", "Classical.choice", "Quot.sound"}

# Parse multi-line `#print axioms` entries strictly
entries = re.findall(r"'([^']+)'\s+(depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)", out, re.S)
printed = set()
for name, full, ax_str in entries:
    printed.add(name)
    if "depends on axioms:" in full:
        axs = {x.strip() for x in ax_str.split(",") if x.strip()}
        bad = axs - allowed
        if bad:
            print(f"FAIL: Theorem '{name}' uses disallowed axiom(s): {sorted(bad)}", file=sys.stderr)
            sys.exit(1)

# Verify EVERY theorem across V41Formal/*.lean is included in CheckAxioms.lean!
declared = set()
for p in sorted((lean_dir / "V41Formal").glob("*.lean")):
    if p.name == "CheckAxioms.lean":
        continue
    txt = p.read_text(encoding="utf-8")
    ns_m = re.search(r"^namespace\s+([\w.]+)", txt, re.M)
    ns = ns_m.group(1) if ns_m else ""
    for m in re.finditer(r"^theorem\s+([\w']+)", txt, re.M):
        tname = f"{ns}.{m.group(1)}" if ns else m.group(1)
        declared.add(tname)

missing = sorted(declared - printed)
if missing:
    print(f"FAIL: CheckAxioms.lean missed {len(missing)} theorem(s): {missing}", file=sys.stderr)
    sys.exit(1)

extra = sorted(printed - declared)
if extra:
    print(f"FAIL: CheckAxioms.lean printed unknown theorem(s): {extra}", file=sys.stderr)
    sys.exit(1)

print(f"PASS: {len(printed)}/{len(declared)} theorems audited — ZERO sorryAx, ZERO ofReduceBool/trustCompiler, ZERO custom axioms.")
PY

echo "=== [3/3] Anti-Cheat Bug-Reintroduction Suite (39/39 real mutations MUST FAIL Lean!) ==="
echo "=== [3/3] Anti-Cheat Bug-Reintroduction Suite (32/32 real mutations MUST FAIL Lean!) ==="
echo "=== [3/3] Anti-Cheat Bug-Reintroduction Suite (37/37 real mutations MUST FAIL Lean!) ==="
TMP_DIR="/tmp/v41_lean_anticheat_$$"
trap 'rm -rf "$TMP_DIR"' EXIT
mkdir -p "$TMP_DIR"
PASSED=0
TOTAL=0

run_mutation() {
    local name="$1"
    local file="$2"
    local py_mutate="$3"
    local mdir="$TMP_DIR/$name"
    TOTAL=$((TOTAL + 1))
    cp -R "$LEAN_DIR" "$mdir"
    python3 -c "$py_mutate" "$mdir/$file"
    local log="$TMP_DIR/${name}.log"
    if (cd "$mdir" && lake env lean "$file" >"$log" 2>&1); then
        echo "ANTI-CHEAT FAIL: Mutated bug '$name' STILL PASSED Lean (proof was vacuous or bypassed)!" >&2
        exit 1
    elif ! grep -q "error:" "$log"; then
        echo "ANTI-CHEAT FAIL: Mutation '$name' failed without a Lean compiler error! Log:" >&2
        cat "$log" >&2
        exit 1
    else
        PASSED=$((PASSED + 1))
        echo "  [CAUGHT] Mutation '$name' rejected by Lean type-checker."
    fi
}

# 1. P5 slab_shift == 0 guard dropped (reintroduces single-slab OOB bug!)
run_mutation "p5_drop_slab_shift_guard" "V41Formal/StatePoolBounds.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("if shift > 0 then phys / (2 ^ shift) else 0", "phys / (2 ^ shift)"); assert n!=s; open(p,"w").write(n)'

# 2. StatePool allow freeing a page when refcount == 1 (use-after-free / double-free!)
run_mutation "statepool_free_with_refcount1" "V41Formal/StatePoolBounds.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("decide (st.refcount p == 0)", "decide (st.refcount p <= 1)"); assert n!=s; open(p,"w").write(n)'

# 3. StatePool drop COW clone check on shared page (refcount > 2 instead of > 1)
run_mutation "statepool_drop_cow_shared2" "V41Formal/StatePoolBounds.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("decide (st.refcount p > 1)", "decide (st.refcount p > 2)"); assert n!=s; open(p,"w").write(n)'

# 4. StatePool decRefPage saturating underflow (breaks strict decrement!)
run_mutation "statepool_decref_no_decrement" "V41Formal/StatePoolBounds.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("if q = p then st.refcount p - 1 else st.refcount q", "if q = p then st.refcount p - 2 else st.refcount q"); assert n!=s; open(p,"w").write(n)'

# 5. win_ring race guard off-by-one (allows localT + 129 >= seqLen -> ring collision!)
run_mutation "winring_off_by_one_collision" "V41Formal/StatePoolBounds.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("decide (localT + kWinSize ≥ seqLen)", "decide (localT + kWinSize + 1 ≥ seqLen)"); assert n!=s; open(p,"w").write(n)'

# 6. p8_multiseq_compressor_r2 drop bit-17 chunk-relative output (overflows chunk for start_pos up to 2M!)
run_mutation "p8_comp_drop_bit17_chunk_rel" "V41Formal/StatePoolBounds.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("if compUseChunkRel ratioFlags then seqOffset + localOut", "if false then seqOffset + localOut"); assert n!=s; open(p,"w").write(n)'

# 7. Chunked-prefill causal mask off-by-one (< instead of <= -> masks diagonal token!)
run_mutation "causal_mask_off_by_one" "V41Formal/CodecAndMaskSoundness.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("decide (k ≤ q + kvOffset)", "decide (k < q + kvOffset)"); assert n!=s; open(p,"w").write(n)'

# 8. SplitZip-12b tile_esc_off grid size wrong (161600 instead of 161601)
run_mutation "sz12_tile_esc_off_wrong_count" "V41Formal/CodecAndMaskSoundness.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("def kHeadTileEscCount : Nat := 161601", "def kHeadTileEscCount : Nat := 161600"); assert n!=s; open(p,"w").write(n)'

# 9. P5 post-candidate select512 allow n_blks <= 2049 (overflows thread-local reg_keys[32]!)
run_mutation "p5_postcand_reg_keys_overflow" "V41Formal/CodecAndMaskSoundness.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("hn : nBlks ≤ kCandTopKBlocks", "hn : nBlks ≤ kCandTopKBlocks + 1"); assert n!=s; open(p,"w").write(n)'

# 10. ResidencyArena Un-map-Before-Grow skips Engram detach (exceeds <= 32 cap!)
run_mutation "residency_unmap_before_grow_broken" "V41Formal/ResidencyAndMemoryBudget.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("{ a with engramSets := kEngramPinnedSets }", "a"); assert n!=s; open(p,"w").write(n)'

# 11. Claim 115 GiB UBC cache + full RAM ECF4 is watchdog-safe (must fail 512 GiB conservation!)
run_mutation "ubc_115gib_watchdog_unsafe" "V41Formal/ResidencyAndMemoryBudget.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("theorem observed_115gib_ubc_violates_watchdog_safety : ¬ budgetPanicObserved.watchdogSafe", "theorem observed_115gib_ubc_violates_watchdog_safety : budgetPanicObserved.watchdogSafe"); assert n!=s; open(p,"w").write(n)'

# 12. Claim panic-144346 state (274G + 160G + 179G fileBacked) passes promotePreflightSafe!
run_mutation "panic144346_unsafe_promote_allowed" "V41Formal/ResidencyAndMemoryBudget.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("¬ promotePreflightSafe workingSetMiB (274 * 1024) (160 * 1024) (122 * 1024) (179 * 1024)", "promotePreflightSafe workingSetMiB (274 * 1024) (160 * 1024) (122 * 1024) (179 * 1024)"); assert n!=s; open(p,"w").write(n)'

# 13. Claim per-slab 512 MiB fake check is enough for 11.4 GiB slab at free=25 GiB!
run_mutation "promote_perslab_512mib_bypass" "V41Formal/ResidencyAndMemoryBudget.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("¬ promotePreflightSafe kLiveWorkingSetMiB (440 * 1024) 11674 (25 * 1024) 0 0 0 true 0", "promotePreflightSafe kLiveWorkingSetMiB (440 * 1024) 11674 (25 * 1024) 0 0 0 true 0"); assert n!=s; open(p,"w").write(n)'

# 14. Drop fail-closed initCaptured = true guard in promotePreflightSafe!
run_mutation "promote_drop_init_captured_fail_closed" "V41Formal/ResidencyAndMemoryBudget.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("  initCaptured = true ∧\n", ""); assert n!=s; open(p,"w").write(n)'

# 15. Drop compressor delta <= 2 GiB guard in promotePreflightSafe!
run_mutation "promote_drop_comp_delta_cap" "V41Formal/ResidencyAndMemoryBudget.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("  compMiB - compInitMiB ≤ kMaxSafeCompressorDeltaMiB ∧\n", ""); assert n!=s; open(p,"w").write(n)'

# 16. Drop compressor abs <= 16 GiB guard in promotePreflightSafe!
run_mutation "promote_drop_comp_abs_cap" "V41Formal/ResidencyAndMemoryBudget.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("  compMiB ≤ kMaxSafeCompressorAbsMiB ∧\n", ""); assert n!=s; open(p,"w").write(n)'

# 17. Drop swapoutsDelta = 0 guard in promotePreflightSafe!
run_mutation "promote_drop_swapouts_guard" "V41Formal/ResidencyAndMemoryBudget.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("  swapoutsDelta = 0 ∧\n", ""); assert n!=s; open(p,"w").write(n)'

# 18. Drop fail-closed statsOk = true guard in cppCheckVmSafetyGuard!
run_mutation "cpp_guard_drop_stats_ok_fail_closed" "V41Formal/ResidencyAndMemoryBudget.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("  statsOk = true ∧\n", ""); assert n!=s; open(p,"w").write(n)'

# 19. Lossless CED shorten T_exact from 2541 -> 2540 (corrupts L20->L39 SWA cone & final logits!)
run_mutation "ced_tail_2540_instead_of_2541" "V41Formal/LosslessCedExactness.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("def kTexact         : Nat := 2541", "def kTexact         : Nat := 2540"); assert n!=s; open(p,"w").write(n)'

# 20. Lossless CED backward cone step off-by-one (kWinSize - 2 instead of kWinSize - 1)
run_mutation "ced_wedge_drop_step_127" "V41Formal/LosslessCedExactness.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("coneWidthGen tailOut k + (kWinSize - 1)", "coneWidthGen tailOut k + (kWinSize - 2)"); assert n!=s; open(p,"w").write(n)'

# 21. Lossless CED weaken prefix-cache snapshot guard (allow snapPos <= L - 1 instead of snapPos = L - 1!)
run_mutation "ced_prefix_snapshot_allow_early_pos" "V41Formal/LosslessCedExactness.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("wedgeWinRing39Complete L snapPos ↔ snapPos = L - 1", "wedgeWinRing39Complete L snapPos ↔ snapPos ≤ L - 1"); assert n!=s; open(p,"w").write(n)'

# 22. Lossless CED under-widen capture tail (18 * 127 instead of 19 * 127)
run_mutation "ced_capture_tail_under_widened" "V41Formal/LosslessCedExactness.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("captureTailWidth capTail = capTail + 19 * 127", "captureTailWidth capTail = capTail + 18 * 127"); assert n!=s; open(p,"w").write(n)'

# 23. Option 3B Design B residency set count overflows hard <= 32 cap (hits 33 -> Metal SIGABRT!)
run_mutation "o3b_designB_residency_exceeds_32_cap" "V41Formal/Option3bSpeculativeSafety.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("12 + 1 + 7 + (if numKvSlabs ≤ 3 then 1 else 2) + 1 + 1 + 1", "20 + 1 + 7 + (if numKvSlabs ≤ 3 then 1 else 2) + 1 + 1 + 1"); assert n!=s; open(p,"w").write(n)'

# 24. Option 3B 14S2 esc_off_cnt shift 23 instead of 24 (bit-23 overlaps i0!)
run_mutation "o3b_sparse_dir_esc_shift23_overlap" "V41Formal/Option3bSpeculativeSafety.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("cnt * (2 ^ 24) + i0", "cnt * (2 ^ 23) + i0"); assert n!=s; open(p,"w").write(n)'

# 25. Option 3B ratio=2 COW fork drops strict cStart < cEnd guard (mass-clones on odd partial!)
run_mutation "o3b_cow_fork_clones_on_odd_partial" "V41Formal/Option3bSpeculativeSafety.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("if cStart < cEnd then (cEnd - 1) / kPageRows - cStart / kPageRows + 1", "if cStart ≤ cEnd then (cEnd - 1) / kPageRows - cStart / kPageRows + 1"); assert n!=s; open(p,"w").write(n)'

# 26. Option 3B / NP-3 verify_total_pool_rows allows M <= 513 (OOB write past 262,144!)
run_mutation "o3b_verify_pool_rows_allow_513" "V41Formal/Option3bSpeculativeSafety.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("M * kIdxTopK ≤ kO3bVerifyPoolRowsCap ↔ M ≤ 512", "M * kIdxTopK ≤ kO3bVerifyPoolRowsCap ↔ M ≤ 513"); assert n!=s; open(p,"w").write(n)'

# 27. Option 3B TreeSpark root sentinel collides with valid node r = 63 < 64!
run_mutation "o3b_treespark_root_sentinel_collides" "V41Formal/Option3bSpeculativeSafety.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("def kO3bTreeRootSentinel    : Nat := 65535", "def kO3bTreeRootSentinel    : Nat := 63"); assert n!=s; open(p,"w").write(n)'

# 28. Option 3B 6-level lock hierarchy inverts externalSetsMu > runtimeMu (deadlock cycle risk!)
run_mutation "o3b_lock_hierarchy_invert_rank_order" "V41Formal/Option3bSpeculativeSafety.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("| .externalSetsMu => 35", "| .externalSetsMu => 37"); assert n!=s; open(p,"w").write(n)'

# 29. Option 3B P5 idx_scores_u16 byte cap allows 257 x 262,144 (> 128 MiB kP5VerifyScoresMaxBytes!)
run_mutation "o3b_p5_idx_scores_u16_allow_257x262144" "V41Formal/Option3bSpeculativeSafety.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("¬ p5VerifyScoresSafe 257 262144", "p5VerifyScoresSafe 257 262144"); assert n!=s; open(p,"w").write(n)'

# 30. NP-9 V41CycleReadout wrong emit count (8u instead of 64u -> breaks 8,704 B proof!)
run_mutation "v3_readout_emit_8u_instead_of_64u" "V41Formal/Option3bSpeculativeSafety.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("def kP9DsparkMaxEmitPerRow  : Nat := 64", "def kP9DsparkMaxEmitPerRow  : Nat := 8"); assert n!=s; open(p,"w").write(n)'

# 31. NP-10 nibble-split moe_scale_mode wrong shift (8 instead of 16 -> upper nibble collides!)
run_mutation "v3_moe_scale_mode_nibble_shift8_corrupt" "V41Formal/Option3bSpeculativeSafety.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("def packMoeScaleMode (w13 w2 : Nat) : Nat := (w13 % 16) + (w2 % 16) * 16", "def packMoeScaleMode (w13 w2 : Nat) : Nat := (w13 % 16) + (w2 % 16) * 8"); assert n!=s; open(p,"w").write(n)'

# 32. NP-10 24/32 residency map overflow (25 sets instead of 24!)
run_mutation "v3_residency_24_map_overflow_25" "V41Formal/ResidencyAndMemoryBudget.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("kvSets := 2, auxSets := 2", "kvSets := 3, auxSets := 2"); assert n!=s; open(p,"w").write(n)'

# 33. TB-1 k=5 leaks into SpecDec verify without optK5Specdec secondary opt-in!
run_mutation "tb1_k5_leaks_specdec_without_optin" "V41Formal/ResidencyAndMemoryBudget.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("((!isPrefill && !isVerify) || (isVerify && optK5Specdec))", "(!isPrefill || isVerify)"); assert n!=s; open(p,"w").write(n)'

# 34. TB-4 Atomic W2 M=4096 single-band (80 MiB > 64 MiB SLC thrash!)
run_mutation "tb4_atomic_w2_m4096_single_band_slc_overflow" "V41Formal/ResidencyAndMemoryBudget.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("if M ≤ kP3AtomicW2M1BandMax then 1", "if M ≤ kP3AtomicW2M2BandMax then 1"); assert n!=s; open(p,"w").write(n)'

# 35. TB-4 Dual-ANE T4 drop auto-OFF under CED guard!
run_mutation "tb4_ane_late_dense_drop_ced_auto_off" "V41Formal/ResidencyAndMemoryBudget.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("optIn && !cedActive && !a8Prefill", "optIn && !a8Prefill"); assert n!=s; open(p,"w").write(n)'

# 33. NP-2 Pigeonhole beq_cap regression (512 instead of 2112!)
run_mutation "np2_beq_cap_512_regression" "V41Formal/P5QmaskStreaming.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("def kP5PrefillBeqCap       : Nat := 2112", "def kP5PrefillBeqCap       : Nat := 512"); assert n!=s; open(p,"w").write(n)'

# 34. NP-2 8-slab regression back to legacy 4 slabs (breaks shift-17 655,360 page coverage!)
run_mutation "np2_slab_max_4_regression" "V41Formal/P5QmaskStreaming.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("def kP5IdxSlabMax          : Nat := 8", "def kP5IdxSlabMax          : Nat := 4"); assert n!=s; open(p,"w").write(n)'

# 35. NP-2 ovf_ind_addr collides with ovf_ring_addr inside 512 B wave slot!
run_mutation "np2_ovf_ind_collision_338" "V41Formal/P5QmaskStreaming.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("336 + 4 ≤ 384", "336 + 4 ≤ 338"); assert n!=s; open(p,"w").write(n)'

# 36. NP-2 s_tile_cap=1024 on L20 overflows 214 MiB SLC-optimal ring!
run_mutation "np2_l20_stile_1024_exceeds_214mib" "V41Formal/P5QmaskStreaming.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("def kP5PrefillTileBlocks   : Nat := 512", "def kP5PrefillTileBlocks   : Nat := 1024"); assert n!=s; open(p,"w").write(n)'
# 33. UP-5 Tree HSD residual drops subtraction (breaks 0.000-nat marginal conservation!)
run_mutation "up5_tree_hsd_residual_drop_sub" "V41Formal/UP5_TreeHSDExactness.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("def treeHsdResidual (p q : Nat) : Nat := p - min p q", "def treeHsdResidual (p q : Nat) : Nat := p"); assert n!=s; open(p,"w").write(n)'

# 34. UP-5 kStagedKeyTag sets sign bit (0x80000000 -> negative signed sort corruption!)
run_mutation "up5_staged_key_tag_sign_bit" "V41Formal/UP5_TreeHSDExactness.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("def kUp5StagedKeyTag         : Nat := 1073741824", "def kUp5StagedKeyTag         : Nat := 2147483648"); assert n!=s; open(p,"w").write(n)'

# 35. UP-5 N_tree=48 SoA slot stride bloats to AoS 40 B (overflows 2x1024 B body!)
run_mutation "up5_replay_n48_slot_bytes_overflow" "V41Formal/UP5_TreeHSDExactness.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("def kUp5ReplaySlotSoABytes   : Nat := 38", "def kUp5ReplaySlotSoABytes   : Nat := 40"); assert n!=s; open(p,"w").write(n)'

# 36. UP-5 Mode 2 replay SPSC ring uses non-POT 12,288 chunks (breaks bitmask wraparound!)
run_mutation "up5_spsc_replay_non_pot_12288" "V41Formal/UP5_TreeHSDExactness.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("def kUp5SpscReplayCap        : Nat := 8192", "def kUp5SpscReplayCap        : Nat := 12288"); assert n!=s; open(p,"w").write(n)'

# 37. UP-5 Wave 33E sentinel collides with target vocabulary V = 129,280!
run_mutation "up5_wave33e_sentinel_collides_vocab" "V41Formal/UP5_TreeHSDExactness.lean" \
'import sys; p=sys.argv[1]; s=open(p).read(); n=s.replace("def kUp5Wave33eSentinel      : Nat := 2147483647", "def kUp5Wave33eSentinel      : Nat := 65535"); assert n!=s; open(p,"w").write(n)'

echo "=== ALL ${PASSED}/${TOTAL} LEAN 4 ANTI-CHEAT MUTATIONS CAUGHT! ==="