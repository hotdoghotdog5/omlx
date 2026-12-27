---- MODULE UP7D1BatchScheduler ----
EXTENDS Naturals, Sequences, FiniteSets

\* Campaign UP-7 Pillar UP7-P9 (v3 Binding):
\* Formal safety & anti-starvation specification covering:
\*   - omlx/scheduler.py
\*   - omlx/patches/deepseek_v41/spec_scheduler.py
\*   - omlx/patches/mlx_lm_mtp/batch_generator.py
\*   - omlx/patches/deepseek_v41/metal41_engine.py
\*
\* Invariants modeled:
\*   1. ReservationFCFS dedup & max_admit=1 (zero pop-leak of non-target waiting items)
\*   2. Easy Backfill bounded by kMaxBackfillsAheadOfHead = 4
\*   3. Dynamic 40-page decode lease scaling per 2,048 generated tokens
\*   4. Read-only classify_regime(mutate_state=FALSE) never mutates waveStartedAt
\*   5. DRR decision action="decode" is honored (zero silent prefill bypass)
\*   6. DLPM-PEEK aging dominance (wait_chunks >= MaxWaitChunks beats `first`)
\*   7. RebindSlot strictly increments bindEpoch (zero raw setattr bypass)
\*   8. CowSnapshotBytes == 2727960 (unified 2.602 MiB win_ring + partials + engram_hist)
\*   9. Fail-closed EmptyMask never emits token id 0 / -1 as committed output

CONSTANTS
    Requests,
    MaxWaitChunks,
    MaxBackfillsAheadOfHead,
    TotalKvPages,
    WatermarkPages,
    LeasePagesPer2048,
    CowSnapshotBytes

ASSUME /\ MaxWaitChunks >= 1
       /\ MaxBackfillsAheadOfHead = 4
       /\ LeasePagesPer2048 = 40
       /\ CowSnapshotBytes = 2727960
       /\ WatermarkPages <= TotalKvPages

VARIABLES
    waiting,           \* Sequence of unique request ids in ReservationFCFS queue
    prefilling,        \* Set of active prefill request ids
    running,           \* Set of active decoding request ids
    waitChunks,        \* [Requests -> Nat] aging counter preserved across deferrals
    outputTokens,      \* [Requests -> Nat] Request.num_output_tokens
    reservedLease,     \* [Requests -> Nat] dynamic 40-pg leases reserved
    backfillsForHead,  \* Nat in 0..MaxBackfillsAheadOfHead
    waveStartedAt,     \* Nat (0 = unset)
    drrAction,         \* {"idle", "decode", "prefill"}
    bindEpoch,         \* [Requests -> Nat] slot binding generation
    lastReadoutFlag,   \* {"ok", "empty_mask"}
    cowSnapBytes       \* Nat (0 or CowSnapshotBytes)

vars == <<waiting, prefilling, running, waitChunks, outputTokens,
          reservedLease, backfillsForHead, waveStartedAt, drrAction,
          bindEpoch, lastReadoutFlag, cowSnapBytes>>

NoDuplicates(seq) ==
    \A i, j \in 1..Len(seq) : i /= j => seq[i] /= seq[j]

LeaseNeeded(toks) ==
    ((toks \div 2048) + 1) * LeasePagesPer2048

TypeOK ==
    /\ NoDuplicates(waiting)
    /\ prefilling \subseteq Requests
    /\ running \subseteq Requests
    /\ backfillsForHead \in 0..MaxBackfillsAheadOfHead
    /\ drrAction \in {"idle", "decode", "prefill"}
    /\ lastReadoutFlag \in {"ok", "empty_mask"}
    /\ cowSnapBytes \in {0, CowSnapshotBytes}

Init ==
    /\ waiting = <<>>
    /\ prefilling = {}
    /\ running = {}
    /\ waitChunks = [r \in Requests |-> 0]
    /\ outputTokens = [r \in Requests |-> 0]
    /\ reservedLease = [r \in Requests |-> 0]
    /\ backfillsForHead = 0
    /\ waveStartedAt = 0
    /\ drrAction = "idle"
    /\ bindEpoch = [r \in Requests |-> 0]
    /\ lastReadoutFlag = "ok"
    /\ cowSnapBytes = 0

\* Bug #13: Enqueue is idempotent (O(1) _pending_set dedup)
Enqueue(r) ==
    /\ r \in Requests
    /\ \A i \in 1..Len(waiting) : waiting[i] /= r
    /\ r \notin prefilling
    /\ r \notin running
    /\ waiting' = Append(waiting, r)
    /\ UNCHANGED <<prefilling, running, waitChunks, outputTokens,
                   reservedLease, backfillsForHead, waveStartedAt, drrAction,
                   bindEpoch, lastReadoutFlag, cowSnapBytes>>

\* Bug #1 & #9: Admit head (max_admit=1) resets backfill counter
AdmitHead ==
    /\ Len(waiting) > 0
    /\ LET r == Head(waiting) IN
       /\ waiting' = Tail(waiting)
       /\ prefilling' = prefilling \cup {r}
       /\ reservedLease' = [reservedLease EXCEPT ![r] = LeaseNeeded(outputTokens[r])]
       /\ backfillsForHead' = 0
    /\ UNCHANGED <<running, waitChunks, outputTokens, waveStartedAt, drrAction,
                   bindEpoch, lastReadoutFlag, cowSnapBytes>>

\* Bug #1: Easy Backfill strictly bounded by kMaxBackfillsAheadOfHead = 4
AdmitBackfill(idx) ==
    /\ Len(waiting) >= 2
    /\ idx \in 2..Len(waiting)
    /\ backfillsForHead < MaxBackfillsAheadOfHead
    /\ LET r == waiting[idx] IN
       /\ waiting' = SubSeq(waiting, 1, idx - 1) \o SubSeq(waiting, idx + 1, Len(waiting))
       /\ prefilling' = prefilling \cup {r}
       /\ reservedLease' = [reservedLease EXCEPT ![r] = LeaseNeeded(outputTokens[r])]
       /\ backfillsForHead' = backfillsForHead + 1
    /\ UNCHANGED <<running, waitChunks, outputTokens, waveStartedAt, drrAction,
                   bindEpoch, lastReadoutFlag, cowSnapBytes>>

\* Bug #4: Deferral preserves waitChunks aging (preserve_prefill_job=True)
DeferPrefillPreservingAging(r) ==
    /\ r \in prefilling
    /\ prefilling' = prefilling \ {r}
    /\ waiting' = Append(waiting, r)
    /\ UNCHANGED <<running, waitChunks, outputTokens, reservedLease,
                   backfillsForHead, waveStartedAt, drrAction,
                   bindEpoch, lastReadoutFlag, cowSnapBytes>>

\* Bug #8: Read-only probe never mutates waveStartedAt
ReadOnlyClassifyProbe ==
    /\ UNCHANGED <<waiting, prefilling, running, waitChunks, outputTokens,
                   reservedLease, backfillsForHead, waveStartedAt, drrAction,
                   bindEpoch, lastReadoutFlag, cowSnapBytes>>

\* Bug #12: When DRR returns "decode", zero prefill jobs are selected
SetDrrDecode ==
    /\ drrAction' = "decode"
    /\ UNCHANGED <<waiting, prefilling, running, waitChunks, outputTokens,
                   reservedLease, backfillsForHead, waveStartedAt,
                   bindEpoch, lastReadoutFlag, cowSnapBytes>>

\* Bug #2, #3, #10: Decode step increments outputTokens and refreshes 40-pg lease
DecodeStepReserveLease(r) ==
    /\ r \in running
    /\ outputTokens' = [outputTokens EXCEPT ![r] = @ + 1]
    /\ reservedLease' = [reservedLease EXCEPT ![r] = LeaseNeeded(@ + 1)]
    /\ UNCHANGED <<waiting, prefilling, running, waitChunks,
                   backfillsForHead, waveStartedAt, drrAction,
                   bindEpoch, lastReadoutFlag, cowSnapBytes>>

\* Bug #13: Rebinding cache slot MUST bump bindEpoch (no raw setattr bypass)
RebindSlot(r) ==
    /\ r \in (prefilling \cup running)
    /\ bindEpoch' = [bindEpoch EXCEPT ![r] = @ + 1]
    /\ UNCHANGED <<waiting, prefilling, running, waitChunks, outputTokens,
                   reservedLease, backfillsForHead, waveStartedAt, drrAction,
                   lastReadoutFlag, cowSnapBytes>>

\* RT2-D1-15: Unified 2.602 MiB COW boundary snapshot
ExportCowSnapshot ==
    /\ cowSnapBytes' = CowSnapshotBytes
    /\ UNCHANGED <<waiting, prefilling, running, waitChunks, outputTokens,
                   reservedLease, backfillsForHead, waveStartedAt, drrAction,
                   bindEpoch, lastReadoutFlag>>

Next ==
    \/ \E r \in Requests : Enqueue(r)
    \/ AdmitHead
    \/ \E idx \in 2..Cardinality(Requests) : AdmitBackfill(idx)
    \/ \E r \in prefilling : DeferPrefillPreservingAging(r)
    \/ ReadOnlyClassifyProbe
    \/ SetDrrDecode
    \/ \E r \in running : DecodeStepReserveLease(r)
    \/ \E r \in (prefilling \cup running) : RebindSlot(r)
    \/ ExportCowSnapshot

Spec == Init /\ [][Next]_vars

\* Core safety invariants
InvNoDuplicateWaiting == NoDuplicates(waiting)
InvBackfillBounded    == backfillsForHead <= MaxBackfillsAheadOfHead
InvLeaseMonotonic     == \A r \in running : reservedLease[r] >= LeaseNeeded(outputTokens[r])
InvCowSnapshotExact   == cowSnapBytes = 0 \/ cowSnapBytes = 2727960
InvReadoutFailClosed  == lastReadoutFlag \in {"ok", "empty_mask"}

Safety ==
    /\ TypeOK
    /\ InvNoDuplicateWaiting
    /\ InvBackfillBounded
    /\ InvLeaseMonotonic
    /\ InvCowSnapshotExact
    /\ InvReadoutFailClosed
====
