#!/usr/bin/env bash
# TLA+ / TLC Model Checking + 12x Intentional Bug-Reintroduction Anti-Cheat Suite
set -euo pipefail

if TLC="$(command -v tlc 2>/dev/null)"; then
    :
elif [ -x "$HOME/.local/bin/tlc" ]; then
    TLC="$HOME/.local/bin/tlc"
elif [ -x /opt/homebrew/bin/tlc ]; then
    TLC="/opt/homebrew/bin/tlc"
elif [ -x /usr/local/bin/tlc ]; then
    TLC="/usr/local/bin/tlc"
else
    echo "ERROR: tlc not found in PATH, $HOME/.local/bin/tlc, /opt/homebrew/bin/tlc, or /usr/local/bin/tlc" >&2
    exit 1
fi
TLA_DIR="$(cd "$(dirname "$0")" && pwd)"
TMP_DIR="/tmp/v41_tla_anticheat_$$"
trap 'rm -rf "$TMP_DIR"' EXIT
mkdir -p "$TMP_DIR/clean_meta"

echo "=== [1/2] Clean TLC Model Check (Zero Invariant Violations, Zero Deadlocks) ==="
CLEAN_OUT="$("$TLC" -workers auto -metadir "$TMP_DIR/clean_meta" -config "$TLA_DIR/V41EngineSafety.cfg" "$TLA_DIR/V41EngineSafety.tla" 2>&1)"
echo "$CLEAN_OUT" | grep -E "Model checking completed|states generated|distinct states|depth of the complete|Finished in|Error:|Invariant" || echo "$CLEAN_OUT"
if echo "$CLEAN_OUT" | grep -qE "Error:|violated|Deadlock"; then
    echo "FAIL: Clean TLA+ model had an error or violation!" >&2
    exit 1
fi
DISTINCT="$(echo "$CLEAN_OUT" | sed -n 's/.* \([0-9][0-9]*\) distinct states found.*/\1/p' | tail -n 1)"
if [[ -z "$DISTINCT" || "$DISTINCT" -lt 50000 ]]; then
    echo "FAIL: Distinct states (${DISTINCT:-missing}) < 50000 threshold!" >&2
    exit 1
fi
echo "PASS: Clean TLA+ model verified ($DISTINCT distinct states, 0 violations, 0 deadlocks)."

echo "=== [2/2] Anti-Cheat Bug-Reintroduction Suite (12/12 injected bugs MUST trigger TLC counterexample!) ==="

expect_tlc_fail() {
    local name="$1"
    local expected_inv="$2"
    local py_mutate="$3"
    local mdir="$TMP_DIR/$name"
    mkdir -p "$mdir/meta"
    cp "$TLA_DIR/V41EngineSafety.tla" "$mdir/V41EngineSafety.tla"
    cp "$TLA_DIR/V41EngineSafety.cfg" "$mdir/V41EngineSafety.cfg"
    python3 -c "$py_mutate" "$mdir/V41EngineSafety.tla" "$mdir/V41EngineSafety.cfg"
    local out
    set +e
    out="$("$TLC" -workers 2 -metadir "$mdir/meta" -config "$mdir/V41EngineSafety.cfg" "$mdir/V41EngineSafety.tla" 2>&1)"
    local rc=$?
    set -e
    if [[ $rc -eq 0 ]] || ! echo "$out" | grep -q "$expected_inv"; then
        echo "ANTI-CHEAT FAIL: Bug '$name' did NOT violate '$expected_inv' (rc=$rc)!" >&2
        echo "$out" | tail -n 25 >&2
        exit 1
    fi
    echo "  [CAUGHT -> $expected_inv] Mutation '$name' produced real TLC counterexample trace."
}

# Bug 1: Grow 6 Hybrid KV sets BEFORE detaching Engram sets using REAL BaseSets=15 + externalSets=2 -> 15+7+9+2=33 > 32 SIGABRT!
#        (No artificial BaseSets mutation needed!)
expect_tlc_fail "grow_kv_before_unmap_sigabrt" "ResidencySetCapInvariant" \
'import sys
p = sys.argv[1]
s = open(p).read()
old = """GrowKvAfterUnmap ==
    /\\ engramPhase = "detaching_engram"
    /\\ engramSets = 1"""
new = """GrowKvAfterUnmap ==
    /\\ engramPhase = "full_ram"
    /\\ engramSets = 7"""
assert old in s, "target not found"
open(p, "w").write(s.replace(old, new, 1))'

# Bug 2: Drop COW refcount > 1 check on shared prefix page -> cross-agent contamination!
expect_tlc_fail "drop_cow_shared_prefix" "NoCrossAgentContamination" \
'import sys
p = sys.argv[1]
s = open(p).read()
n = s.replace("IF RefCount(curP) > 1 THEN", "IF RefCount(curP) > 99 THEN", 1)
assert n != s
open(p, "w").write(n)'

# Bug 3: Allow ResetAgent to release slot while CB is in flight + EvictPage ignores InFlightPages -> use-after-free!
expect_tlc_fail "evict_inflight_cb_page" "NoUseAfterFreeInFlightCB" \
'import sys
p = sys.argv[1]
s = open(p).read()
n = s.replace("/\\ \\A s \\in DescSlots : cbAgent[s] # a\n    /\\ ~winReadPending[a] /\\ ~winWriteActive[a]", "/\\ TRUE", 1)
n = n.replace("/\\ p \\notin InFlightPages", "/\\ TRUE", 1)
assert n != s
open(p, "w").write(n)'

# Bug 4: Clear descInFlight without clearing cbPages/cbAgent (descriptor ring corruption!)
expect_tlc_fail "descriptor_ring_dangling_cb" "DescriptorSlotSafety" \
'import sys
p = sys.argv[1]
s = open(p).read()
n = s.replace("/\\ cbPages'\''      = [cbPages      EXCEPT ![s] = {}]", "/\\ UNCHANGED cbPages", 1)
assert n != s
open(p, "w").write(n)'

# Bug 5: Start win_ring write while winReadPending is still TRUE (read-write hazard!)
expect_tlc_fail "winring_write_before_read_barrier" "WinRingOrderingSafety" \
'import sys
p = sys.argv[1]
s = open(p).read()
n = s.replace("/\\ winReadPending'\'' = [winReadPending EXCEPT ![a] = FALSE]", "/\\ UNCHANGED winReadPending", 1)
assert n != s
open(p, "w").write(n)'

# Bug 6: Omit F_RDAHEAD=0 during Engram promotion -> 115 GiB UBC cache violates 512 GiB watchdog headroom!
expect_tlc_fail "ubc_115gib_no_rdahead_off" "WatchdogMemoryHeadroomInvariant" \
'import sys
p = sys.argv[1]
s = open(p).read()
n = s.replace("ubcCacheGiB'\'' = 16", "ubcCacheGiB'\'' = 115", 1)
assert n != s
open(p, "w").write(n)'

# Bug 7 (REAL BUG-1 in v41_integrated_model_exec.mm:2149-2181): Omit emit_device_barrier between ti=0 and ti=1!
expect_tlc_fail "engram_hist_ti1_before_ti0_barrier" "EngramHistBarrierSafety" \
'import sys
p = sys.argv[1]
s = open(p).read()
old = """StartEngramT1 ==
    /\\ engramPhase = "full_ram"
    /\\ engT0Phase = "done" """
old = old.rstrip()
new = """StartEngramT1 ==
    /\\ engramPhase = "full_ram"
    /\\ TRUE"""
assert old in s, "target not found"
open(p, "w").write(s.replace(old, new, 1))'

# Bug 8 (REAL BUG-4 in residency_arena.mm:582,730): Detach Engram residency sets without waiting for in-flight CBs!
expect_tlc_fail "detach_engram_while_cb_inflight" "NoResidencyDetachWhileInFlight" \
'import sys
p = sys.argv[1]
s = open(p).read()
old = """UnmapEngramBeforeGrow ==
    /\\ engramPhase = "full_ram"
    /\\ engramSets = 7
    /\\ \\A s \\in DescSlots : ~descInFlight[s]"""
new = """UnmapEngramBeforeGrow ==
    /\\ engramPhase = "full_ram"
    /\\ engramSets = 7
    /\\ TRUE"""
assert old in s, "target not found"
open(p, "w").write(s.replace(old, new, 1))'

# Bug 9 (UP-5 Tree HSD): Reintroduce residual priority coupling on deterministic graft sibling!
expect_tlc_fail "up5_tree_hsd_graft_det_residual_nonzero" "TreeHSDExactnessInvariant" \
'import sys
p = sys.argv[1]
s = open(p).read()
n = s.replace("/\\ up5HsdResidualZero'\'' = (a = 1)", "/\\ up5HsdResidualZero'\'' = FALSE", 1)
assert n != s
open(p, "w").write(n)'

# Bug 10 (UP-5 Set 12): Install DFly2 without detaching DSpark -> dual residency in Set 12!
expect_tlc_fail "up5_set12_dual_residency" "Set12SingleResidencyInvariant" \
'import sys
p = sys.argv[1]
s = open(p).read()
n = s.replace("/\\ set12DsparkRes'\'' = FALSE", "/\\ UNCHANGED set12DsparkRes", 1)
n = n.replace("/\\ ~set12DsparkRes /\\ ~set12Dfly2Res", "/\\ ~set12Dfly2Res", 1)
assert n != s
open(p, "w").write(n)'

# Bug 11 (UP-5 U4): Ragged union_offsets silently exceeds U4PoolCap without setting overflow flag!
expect_tlc_fail "up5_u4_ragged_silent_truncation" "RaggedUnionOffsetsInvariant" \
'import sys
p = sys.argv[1]
s = open(p).read()
n = s.replace("/\\ u4End2'\'' = IF a = 1 THEN 2 ELSE U4PoolCap", "/\\ u4End2'\'' = IF a = 1 THEN 2 ELSE U4PoolCap + 1", 1)
assert n != s
open(p, "w").write(n)'

# Bug 12 (UP-5 SPSC): Producer ignores full-ring check and overflows SpscCap!
expect_tlc_fail "up5_spsc_ring_overflow" "SpscTelemetryRingBoundsInvariant" \
'import sys
p = sys.argv[1]
s = open(p).read()
n = s.replace(
    "/\\ spscHead'\'' = IF (spscHead - spscTail) < SpscCap THEN spscHead + 1 ELSE spscHead",
    "/\\ spscHead'\'' = spscHead + SpscCap + 1",
    1,
)
assert n != s
open(p, "w").write(n)'

echo "=== ALL 12/12 TLA+ / TLC ANTI-CHEAT MUTATIONS CAUGHT WITH COUNTEREXAMPLE TRACES! ==="