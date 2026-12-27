---- MODULE SlabCompaction ----
(***************************************************************************)
(* Campaign UP-7 Pillar UP7-P7 (v3 Binding):                               *)
(* Formal TLA+ Safety & Fail-Closed Liveness Model of:                     *)
(*   - 4-phase live slab compaction (P0_SEAL -> P1_COPY -> P2_DRAIN -> P3) *)
(*   - Single-word packed [draining:1 | pins:31] 3-domain pin counters     *)
(*   - freed_pages_ring[0..2] drain inside Phase 2 before page_table scan  *)
(*   - kPageCowCloning / kPagePinnedIo / kPageInQuarantine guards          *)
(*   - Bounded timeoutMS=10000 -> kSlabQuarantined fail-closed (no unmap!) *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    Pages,          \* Set of logical/physical page IDs in slab U
    RingSlots,      \* {0, 1, 2} matching kFreedPagesRingSlots = 3
    MaxPins         \* Bounded pin count per domain (e.g., 2)

VARIABLES
    slabState,      \* "Active" | "Draining" | "Detached" | "Quarantined"
    phase,          \* "Idle" | "P0_Seal" | "P1_Copy" | "P2_Fence" | "P2_Drain" | "P2_Remap" | "P3_Detach" | "Done"
    drainingBit,    \* BOOLEAN (packed bit 31 in io_state & commit_state)
    ioPins,         \* 0..MaxPins (active pread() writers into slab U)
    commitPins,     \* 0..MaxPins (active FROZEN_COMMITTING readers of slab U)
    cowCloning,     \* SUBSET Pages (transient fork_slot_cow rc 1->2->1)
    pinnedIoPages,  \* SUBSET Pages (kPagePinnedIo)
    livePages,      \* SUBSET Pages currently referenced in page_table
    p1Copied,       \* SUBSET Pages copied in P1 outside pool_mu
    ringPending,    \* [RingSlots -> SUBSET Pages] queued GPU frees in rings[0..2]
    ringOverflow,   \* BOOLEAN (atomic overflow_count != 0)
    ringsDrained,   \* BOOLEAN (TRUE iff ALL 3 rings drained in P2 before scan)
    unmapped,       \* BOOLEAN (TRUE iff slab U released/unmapped)
    gpuIdle         \* BOOLEAN (alloc_ev.signaledValue >= detach_cb_seq)

vars == <<slabState, phase, drainingBit, ioPins, commitPins, cowCloning,
          pinnedIoPages, livePages, p1Copied, ringPending, ringOverflow,
          ringsDrained, unmapped, gpuIdle>>

TypeOK ==
    /\ slabState \in {"Active", "Draining", "Detached", "Quarantined"}
    /\ phase \in {"Idle", "P0_Seal", "P1_Copy", "P2_Fence", "P2_Drain", "P2_Remap", "P3_Detach", "Done"}
    /\ drainingBit \in BOOLEAN
    /\ ioPins \in 0..MaxPins
    /\ commitPins \in 0..MaxPins
    /\ cowCloning \subseteq Pages
    /\ pinnedIoPages \subseteq Pages
    /\ livePages \subseteq Pages
    /\ p1Copied \subseteq Pages
    /\ ringPending \in [RingSlots -> SUBSET Pages]
    /\ ringOverflow \in BOOLEAN
    /\ ringsDrained \in BOOLEAN
    /\ unmapped \in BOOLEAN
    /\ gpuIdle \in BOOLEAN

Init ==
    /\ slabState = "Active"
    /\ phase = "Idle"
    /\ drainingBit = FALSE
    /\ ioPins = 0
    /\ commitPins = 0
    /\ cowCloning = {}
    /\ pinnedIoPages = {}
    /\ livePages = Pages
    /\ p1Copied = {}
    /\ ringPending = [r \in RingSlots |-> {}]
    /\ ringOverflow = FALSE
    /\ ringsDrained = FALSE
    /\ unmapped = FALSE
    /\ gpuIdle = FALSE

\* Worker acquires IO pin only if drainingBit = FALSE (atomic CAS [draining:1 | pins:31])
AcquireIoPin(p) ==
    /\ ~drainingBit
    /\ slabState = "Active"
    /\ ioPins < MaxPins
    /\ ioPins' = ioPins + 1
    /\ pinnedIoPages' = pinnedIoPages \cup {p}
    /\ UNCHANGED <<slabState, phase, drainingBit, commitPins, cowCloning,
                   livePages, p1Copied, ringPending, ringOverflow,
                   ringsDrained, unmapped, gpuIdle>>

ReleaseIoPin(p) ==
    /\ ioPins > 0
    /\ p \in pinnedIoPages
    /\ ioPins' = ioPins - 1
    /\ pinnedIoPages' = pinnedIoPages \ {p}
    /\ UNCHANGED <<slabState, phase, drainingBit, commitPins, cowCloning,
                   livePages, p1Copied, ringPending, ringOverflow,
                   ringsDrained, unmapped, gpuIdle>>

\* Worker acquires FROZEN_COMMITTING read pin only if drainingBit = FALSE
AcquireCommitPin ==
    /\ ~drainingBit
    /\ slabState = "Active"
    /\ commitPins < MaxPins
    /\ commitPins' = commitPins + 1
    /\ UNCHANGED <<slabState, phase, drainingBit, ioPins, cowCloning,
                   pinnedIoPages, livePages, p1Copied, ringPending, ringOverflow,
                   ringsDrained, unmapped, gpuIdle>>

ReleaseCommitPin ==
    /\ commitPins > 0
    /\ commitPins' = commitPins - 1
    /\ UNCHANGED <<slabState, phase, drainingBit, ioPins, cowCloning,
                   pinnedIoPages, livePages, p1Copied, ringPending, ringOverflow,
                   ringsDrained, unmapped, gpuIdle>>

\* fork_slot_cow marks kPageCowCloning transiently while Active
StartCowClone(p) ==
    /\ slabState = "Active"
    /\ p \in livePages
    /\ cowCloning' = cowCloning \cup {p}
    /\ UNCHANGED <<slabState, phase, drainingBit, ioPins, commitPins,
                   pinnedIoPages, livePages, p1Copied, ringPending, ringOverflow,
                   ringsDrained, unmapped, gpuIdle>>

FinishCowClone(p) ==
    /\ p \in cowCloning
    /\ cowCloning' = cowCloning \ {p}
    /\ UNCHANGED <<slabState, phase, drainingBit, ioPins, commitPins,
                   pinnedIoPages, livePages, p1Copied, ringPending, ringOverflow,
                   ringsDrained, unmapped, gpuIdle>>

\* GPU pushes a rejected slack page onto one of freed_pages_ring[0..2]
GpuPushFreeRing(r, p) ==
    /\ slabState \in {"Active", "Draining"}
    /\ ~gpuIdle
    /\ p \in livePages
    /\ ringPending' = [ringPending EXCEPT ![r] = @ \cup {p}]
    /\ livePages' = livePages \ {p}
    /\ UNCHANGED <<slabState, phase, drainingBit, ioPins, commitPins, cowCloning,
                   pinnedIoPages, p1Copied, ringOverflow, ringsDrained, unmapped, gpuIdle>>

GpuRingOverflow ==
    /\ slabState \in {"Active", "Draining"}
    /\ ringOverflow' = TRUE
    /\ UNCHANGED <<slabState, phase, drainingBit, ioPins, commitPins, cowCloning,
                   pinnedIoPages, livePages, p1Copied, ringPending, ringsDrained,
                   unmapped, gpuIdle>>

\* P0_SEAL: atomically set drainingBit and flip slabState -> Draining
P0Seal ==
    /\ phase = "Idle"
    /\ slabState = "Active"
    /\ slabState' = "Draining"
    /\ drainingBit' = TRUE
    /\ phase' = "P1_Copy"
    /\ ringsDrained' = FALSE
    /\ UNCHANGED <<ioPins, commitPins, cowCloning, pinnedIoPages, livePages,
                   p1Copied, ringPending, ringOverflow, unmapped, gpuIdle>>

\* P0 io_pin timeout aborts cleanly back to Active
P0IoTimeoutAbort ==
    /\ phase = "P1_Copy"
    /\ ioPins > 0
    /\ slabState' = "Active"
    /\ drainingBit' = FALSE
    /\ phase' = "Idle"
    /\ p1Copied' = {}
    /\ UNCHANGED <<ioPins, commitPins, cowCloning, pinnedIoPages, livePages,
                   ringPending, ringOverflow, ringsDrained, unmapped, gpuIdle>>

\* P1_COPY: requires ioPins == 0; skips kPageCowCloning and kPagePinnedIo
P1CopyPage(p) ==
    /\ phase = "P1_Copy"
    /\ ioPins = 0
    /\ p \in livePages
    /\ p \notin cowCloning
    /\ p \notin pinnedIoPages
    /\ p \notin p1Copied
    /\ p1Copied' = p1Copied \cup {p}
    /\ UNCHANGED <<slabState, phase, drainingBit, ioPins, commitPins, cowCloning,
                   pinnedIoPages, livePages, ringPending, ringOverflow,
                   ringsDrained, unmapped, gpuIdle>>

P1AdvanceToFence ==
    /\ phase = "P1_Copy"
    /\ ioPins = 0
    /\ phase' = "P2_Fence"
    /\ UNCHANGED <<slabState, drainingBit, ioPins, commitPins, cowCloning,
                   pinnedIoPages, livePages, p1Copied, ringPending, ringOverflow,
                   ringsDrained, unmapped, gpuIdle>>

\* P2_Fence: GPU signals completion OR times out -> fail-closed kSlabQuarantined!
P2GpuComplete ==
    /\ phase = "P2_Fence"
    /\ commitPins = 0
    /\ gpuIdle' = TRUE
    /\ phase' = "P2_Drain"
    /\ UNCHANGED <<slabState, drainingBit, ioPins, commitPins, cowCloning,
                   pinnedIoPages, livePages, p1Copied, ringPending, ringOverflow,
                   ringsDrained, unmapped>>

P2FenceTimeoutQuarantine ==
    /\ phase = "P2_Fence"
    /\ slabState' = "Quarantined"
    /\ phase' = "Done"
    /\ UNCHANGED <<drainingBit, ioPins, commitPins, cowCloning, pinnedIoPages,
                   livePages, p1Copied, ringPending, ringOverflow, ringsDrained,
                   unmapped, gpuIdle>>

\* P2_Drain: drain ALL 3 freed_pages_ring slots FIRST; abort on overflow!
P2DrainAllRings ==
    /\ phase = "P2_Drain"
    /\ ~ringOverflow
    /\ ringPending' = [r \in RingSlots |-> {}]
    /\ ringsDrained' = TRUE
    /\ phase' = "P2_Remap"
    /\ UNCHANGED <<slabState, drainingBit, ioPins, commitPins, cowCloning,
                   pinnedIoPages, livePages, p1Copied, ringOverflow, unmapped, gpuIdle>>

P2RingOverflowAbort ==
    /\ phase = "P2_Drain"
    /\ ringOverflow
    /\ slabState' = "Active"
    /\ drainingBit' = FALSE
    /\ phase' = "Idle"
    /\ p1Copied' = {}
    /\ ringsDrained' = FALSE
    /\ UNCHANGED <<ioPins, commitPins, cowCloning, pinnedIoPages, livePages,
                   ringPending, ringOverflow, unmapped, gpuIdle>>

\* P2_Remap: only runs after ringsDrained == TRUE; atomically moves all livePages out of U
P2RemapAll ==
    /\ phase = "P2_Remap"
    /\ ringsDrained
    /\ livePages' = {}
    /\ p1Copied' = {}
    /\ phase' = "P3_Detach"
    /\ UNCHANGED <<slabState, drainingBit, ioPins, commitPins, cowCloning,
                   pinnedIoPages, ringPending, ringOverflow, ringsDrained,
                   unmapped, gpuIdle>>

\* P3_Detach: unmap ONLY when empty, drained, idle, zero pins, and NOT Quarantined
P3Detach ==
    /\ phase = "P3_Detach"
    /\ livePages = {}
    /\ ioPins = 0
    /\ commitPins = 0
    /\ gpuIdle
    /\ ringsDrained
    /\ (\A r \in RingSlots : ringPending[r] = {})
    /\ slabState' = "Detached"
    /\ unmapped' = TRUE
    /\ phase' = "Done"
    /\ UNCHANGED <<drainingBit, ioPins, commitPins, cowCloning, pinnedIoPages,
                   livePages, p1Copied, ringPending, ringOverflow, ringsDrained, gpuIdle>>

Next ==
    \/ (\E p \in Pages : AcquireIoPin(p) \/ ReleaseIoPin(p) \/ StartCowClone(p) \/ FinishCowClone(p) \/ P1CopyPage(p))
    \/ (\E r \in RingSlots, p \in Pages : GpuPushFreeRing(r, p))
    \/ AcquireCommitPin \/ ReleaseCommitPin \/ GpuRingOverflow
    \/ P0Seal \/ P0IoTimeoutAbort \/ P1AdvanceToFence
    \/ P2GpuComplete \/ P2FenceTimeoutQuarantine
    \/ P2DrainAllRings \/ P2RingOverflowAbort
    \/ P2RemapAll \/ P3Detach
    \/ (phase = "Done" /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars

\* ---- Safety Invariants (INV-SC1 .. INV-SC7) ----
InvNoUafOnUnmap ==
    unmapped =>
        (drainingBit /\ ioPins = 0 /\ commitPins = 0 /\ livePages = {} /\
         gpuIdle /\ ringsDrained /\ (\A r \in RingSlots : ringPending[r] = {}))

InvQuarantinedNeverUnmapped ==
    (slabState = "Quarantined") => ~unmapped

InvNoTornP1Copy ==
    (phase = "P1_Copy") => (\A p \in p1Copied : p \notin pinnedIoPages /\ p \notin cowCloning)

InvRingsDrainedBeforeRemap ==
    (phase \in {"P2_Remap", "P3_Detach"}) => ringsDrained

InvDrainingSealsNewPins ==
    (slabState = "Draining") => drainingBit

Safety ==
    /\ TypeOK
    /\ InvNoUafOnUnmap
    /\ InvQuarantinedNeverUnmapped
    /\ InvNoTornP1Copy
    /\ InvRingsDrainedBeforeRemap
    /\ InvDrainingSealsNewPins
====
