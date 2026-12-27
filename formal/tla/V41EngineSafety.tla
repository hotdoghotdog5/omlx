--------------------------- MODULE V41EngineSafety ---------------------------
EXTENDS Naturals, FiniteSets, Sequences

CONSTANTS
    Agents,          \* Concurrent request slots (e.g. {1, 2})
    Pages,           \* Physical KV page IDs (e.g. {1, 2, 3, 4})
    DescSlots,       \* Triple-buffered StepDescriptor slots {0, 1, 2}
    MaxSets,         \* Hard MTL4CommandQueue limit (32; SIGABRT at #33)
    BaseSets,        \* Real arena baseline: 12 MoE + 1 Dense + 1 StatePool + 1 Scratch = 15
    MaxExtSets,      \* Max concurrently attached external MTLResidencySets (e.g. 2)
    MaxRamGiB,       \* 512 GiB M5 Ultra unified RAM
    OsHeadroomGiB,   \* 24 GiB mandatory watchdogd/vm_pageout headroom
    U4PoolCap,       \* Ragged U4 union_offsets row pool cap (modeled as 4)
    SpscCap          \* Power-of-two SPSC telemetry ring capacity (modeled as 4)

VARIABLES
    \* 1. Triple-buffered StepDescriptor ring & in-flight MTL4 CBs
    descInFlight,    \* [DescSlots -> BOOLEAN]
    cbPages,         \* [DescSlots -> SUBSET Pages] pages referenced by in-flight CB
    cbAgent,         \* [DescSlots -> Agents \cup {0}]
    cbMinEngram,     \* [DescSlots -> 0..7] min Engram residency sets required by in-flight CB
    cbMinKv,         \* [DescSlots -> 0..9] min KV/Idx residency sets required by in-flight CB
    \* 2. StatePool paged-KV & COW prefix-cache state
    agentPage,       \* [Agents -> Pages \cup {0}] active trailing page per agent
    pageOwner,       \* [Pages -> SUBSET Agents] logical owners (|owners|>1 => shared prefix)
    pageData,        \* [Pages -> Nat] content tag: 0=free, 1=shared_prefix, 10+a=agent a private
    \* 3. ResidencyArena <= 32 sets, external set accounting, Un-map-Before-Grow & UBC cache
    engramSets,      \* 0 (disk_stream), 1 (hybrid pinned), 7 (full RAM ECF4)
    kvSets,          \* 3 (base: 2 KV + 1 Idx) .. 9 (hybrid grown: +6 KV)
    externalSets,    \* 0..MaxExtSets external MTLResidencySets via reserve_external_set_slot
    engramPhase,     \* "disk_stream", "promoting", "full_ram", "detaching_engram", "hybrid_ssd"
    ubcCacheGiB,     \* Kernel fileBacked UBC cache (bounded <= 16 GiB when F_NOCACHE+F_RDAHEAD=0)
    \* 4. Prefill win_ring write-after-read barrier state
    winReadPending,  \* [Agents -> BOOLEAN] true while P6 gather still reads prior win_ring
    winWriteActive,  \* [Agents -> BOOLEAN] true when prefill win_ring write executes
    \* 5. Concurrent MTL4ComputeCommandEncoder dual-table Engram history WAR hazard (REAL BUG-1)
    engT0Phase,      \* "idle", "reading", "done" (L1 ti=0 p7_engram_ngram_hash_decode read)
    engT1Phase,      \* "idle", "writing", "done" (L14 ti=1 update_history=1 write)
    \* 6. UP7-P5 v3: QuarantineRing pins/fence, ShadowSlotFsm (7 gaps), freed_pages_ring[3], K_sched=1 stop
    cbSeq,           \* Monotonic CB submission sequence (bounded 0..2 in model checking)
    allocEvSeq,      \* Monotonic GPU signaled alloc_ev sequence (<= cbSeq)
    asyncPin,        \* [Pages -> {0, 1}] async_commit_pin (FROZEN_COMMITTING)
    ioPin,           \* [Pages -> {0, 1}] io_pread_pin (PRE_STAGING)
    retireCbSeq,     \* [Pages -> 0..2] monotonic retire fence per physical page
    slotState,       \* [Agents -> {"active", "prestage", "ready", "frozen", "draining"}]
    frozenCbSeq,     \* [Agents -> 0..2] CB fence captured on detach to FROZEN_COMMITTING
    drainFence,      \* [Agents -> 0..2] CB fence required before DRAINING_TO_FREE completes
    readerRefs,      \* [Agents -> 0..2] integer Case-C reader refcount attached to frozen slot
    slotGen,         \* [Agents -> 0..2] monotonic slot generation (ABA guard, bounded mod 3 in model)
    slotStopped,     \* [Agents -> BOOLEAN] K_sched=1 per-row kSlotFlagStopped latch
    ringSlotBusy     \* [DescSlots -> BOOLEAN] split freed_pages_ring[0..2] ownership

vars == <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
          agentPage, pageOwner, pageData,
          engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
          winReadPending, winWriteActive,
          engT0Phase, engT1Phase,
          cbSeq, allocEvSeq, asyncPin, ioPin, retireCbSeq,
          slotState, frozenCbSeq, drainFence, readerRefs, slotGen, slotStopped,
          ringSlotBusy>>

RefCount(p) == Cardinality(pageOwner[p])

InFlightPages == UNION { cbPages[s] : s \in DescSlots }

\* Real ResidencyArena accounting: 15 base + engramSets (0/1/7) + kvSets (3/9) + externalSets (0..MaxExtSets)
\*   full_ram_25:   15 + 7 + 3 = 25 (+ ext<=2 => 27 <= 32)
\*   hybrid_ssd_25: 15 + 1 + 9 = 25 (+ ext<=2 => 27 <= 32)
\*   BUG (grow KV without detaching Engram): 15 + 7 + 9 + 2 = 33 > 32 (macOS SIGABRT at #33!)
ActiveSets == BaseSets + engramSets + kvSets + externalSets

\* Memory accounting in GiB (backbone=274, engram=23*engramSets [max 161], kv=3*kvSets [max 27])
TotalUsedGiB == 274 + (23 * engramSets) + (3 * kvSets) + ubcCacheGiB

Init ==
    /\ descInFlight   = [s \in DescSlots |-> FALSE]
    /\ cbPages        = [s \in DescSlots |-> {}]
    /\ cbAgent        = [s \in DescSlots |-> 0]
    /\ cbMinEngram    = [s \in DescSlots |-> 0]
    /\ cbMinKv        = [s \in DescSlots |-> 0]
    \* Start with shared prefix page 1 owned by all agents
    /\ agentPage      = [a \in Agents |-> 1]
    /\ pageOwner      = [p \in Pages |-> IF p = 1 THEN Agents ELSE {}]
    /\ pageData       = [p \in Pages |-> IF p = 1 THEN 1 ELSE 0]
    /\ engramSets     = 0
    /\ kvSets         = 3
    /\ externalSets   = 0
    /\ engramPhase    = "disk_stream"
    /\ ubcCacheGiB    = 16
    /\ winReadPending = [a \in Agents |-> FALSE]
    /\ winWriteActive = [a \in Agents |-> FALSE]
    /\ engT0Phase     = "idle"
    /\ engT1Phase     = "idle"
    /\ cbSeq          = 0
    /\ allocEvSeq     = 0
    /\ asyncPin       = [p \in Pages |-> 0]
    /\ ioPin          = [p \in Pages |-> 0]
    /\ retireCbSeq    = [p \in Pages |-> 0]
    /\ slotState      = [a \in Agents |-> "active"]
    /\ frozenCbSeq    = [a \in Agents |-> 0]
    /\ drainFence     = [a \in Agents |-> 0]
    /\ readerRefs     = [a \in Agents |-> 0]
    /\ slotGen        = [a \in Agents |-> 0]
    /\ slotStopped    = [a \in Agents |-> FALSE]
    /\ ringSlotBusy   = [s \in DescSlots |-> FALSE]

p5Unchanged == <<cbSeq, allocEvSeq, asyncPin, ioPin, retireCbSeq,
                 slotState, frozenCbSeq, drainFence, readerRefs, slotGen, slotStopped,
                 ringSlotBusy>>

p5Scope ==
    /\ engramPhase = "full_ram"
    /\ kvSets = 3
    /\ externalSets = 0
    /\ engT0Phase = "idle"
    /\ engT1Phase = "idle"

p5Idle ==
    /\ \A a \in Agents : slotState[a] = "active" /\ ~slotStopped[a] /\ readerRefs[a] = 0
    /\ \A p \in Pages : asyncPin[p] = 0 /\ ioPin[p] = 0 /\ retireCbSeq[p] = 0

\* --- Action 1: Agent appends token to its trailing page with mandatory COW on refcount > 1 ---
CowAppendAndSubmit(a, s, newP) ==
    /\ ~descInFlight[s]
    /\ ~ringSlotBusy[s]
    /\ slotState[a] = "active"
    /\ ~slotStopped[a]
    /\ ~winReadPending[a] /\ ~winWriteActive[a]
    /\ ~set12Swapping
    /\ LET curP == agentPage[a] IN
       IF RefCount(curP) > 1 THEN
           \* Mandatory COW clone onto a free page not in use by any agent or in-flight CB
           /\ pageData[newP] = 0
           /\ newP \notin InFlightPages
           /\ asyncPin[newP] = 0 /\ ioPin[newP] = 0
           /\ agentPage' = [agentPage EXCEPT ![a] = newP]
           /\ pageOwner' = [pageOwner EXCEPT ![curP] = @ \ {a}, ![newP] = {a}]
           /\ pageData'  = [pageData  EXCEPT ![newP] = 10 + a]
           /\ descInFlight' = [descInFlight EXCEPT ![s] = TRUE]
           /\ cbPages'      = [cbPages      EXCEPT ![s] = {newP}]
           /\ cbAgent'      = [cbAgent      EXCEPT ![s] = a]
           /\ cbMinEngram'  = [cbMinEngram  EXCEPT ![s] = engramSets]
           /\ cbMinKv'      = [cbMinKv      EXCEPT ![s] = kvSets]
       ELSE
           \* Already private (refcount == 1): safe to mutate in place
           /\ newP = curP
           /\ pageData'  = [pageData EXCEPT ![curP] = 10 + a]
           /\ descInFlight' = [descInFlight EXCEPT ![s] = TRUE]
           /\ cbPages'      = [cbPages      EXCEPT ![s] = {curP}]
           /\ cbAgent'      = [cbAgent      EXCEPT ![s] = a]
           /\ cbMinEngram'  = [cbMinEngram  EXCEPT ![s] = engramSets]
           /\ cbMinKv'      = [cbMinKv      EXCEPT ![s] = kvSets]
           /\ UNCHANGED <<agentPage, pageOwner>>
    /\ cbSeq' = IF p5Scope THEN (IF cbSeq < 2 THEN cbSeq + 1 ELSE 2) ELSE cbSeq
    /\ ringSlotBusy' = [ringSlotBusy EXCEPT ![s] = TRUE]
    /\ winReadPending' = [winReadPending EXCEPT ![a] = TRUE]
    /\ up5HsdMode' = IF a = 1 THEN "graft_det" ELSE "stoch"
    /\ up5HsdMassOk' = TRUE
    /\ up5HsdResidualZero' = (a = 1)
    /\ u4End1' = IF a = 1 THEN 1 ELSE 2
    /\ u4End2' = IF a = 1 THEN 2 ELSE U4PoolCap
    /\ u4Overflow' = FALSE
    /\ spscHead' = IF (spscHead - spscTail) < SpscCap THEN spscHead + 1 ELSE spscHead
    /\ UNCHANGED <<engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winWriteActive, engT0Phase, engT1Phase,
                   allocEvSeq, asyncPin, ioPin, retireCbSeq,
                   slotState, frozenCbSeq, drainFence, readerRefs, slotGen, slotStopped>>

\* --- Action 2: Prefill gather finishes reading prior win_ring (device barrier), allowing win_ring write ---
WinRingBarrierComplete(a) ==
    /\ winReadPending[a]
    /\ winReadPending' = [winReadPending EXCEPT ![a] = FALSE]
    /\ winWriteActive' = [winWriteActive EXCEPT ![a] = TRUE]
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   engT0Phase, engT1Phase, p5Unchanged>>

\* --- Action 3: Complete in-flight MTL4 CB on descriptor slot s ---
CompleteCB(s) ==
    /\ descInFlight[s]
    /\ LET a == cbAgent[s] IN
       /\ ~winReadPending[a]
       /\ winWriteActive' = [winWriteActive EXCEPT ![a] = FALSE]
    /\ descInFlight' = [descInFlight EXCEPT ![s] = FALSE]
    /\ cbPages'      = [cbPages      EXCEPT ![s] = {}]
    /\ cbAgent'      = [cbAgent      EXCEPT ![s] = 0]
    /\ cbMinEngram'  = [cbMinEngram  EXCEPT ![s] = 0]
    /\ cbMinKv'      = [cbMinKv      EXCEPT ![s] = 0]
    /\ ringSlotBusy' = [ringSlotBusy EXCEPT ![s] = FALSE]
    /\ LET newEv == IF p5Scope /\ allocEvSeq < cbSeq THEN cbSeq ELSE allocEvSeq IN
       /\ allocEvSeq'  = newEv
       /\ retireCbSeq' = [p \in Pages |-> IF retireCbSeq[p] <= newEv THEN 0 ELSE retireCbSeq[p]]
    /\ UNCHANGED <<agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, engT0Phase, engT1Phase,
                   cbSeq, asyncPin, ioPin,
                   slotState, frozenCbSeq, drainFence, readerRefs, slotGen, slotStopped>>

\* --- Action 4: Evict an unreferenced, non-in-flight, unpinned, fenced KV page back to free pool ---
EvictPage(p) ==
    /\ pageData[p] # 0
    /\ RefCount(p) = 0
    /\ asyncPin[p] = 0
    /\ ioPin[p] = 0
    /\ allocEvSeq >= retireCbSeq[p]
    /\ p \notin InFlightPages
    /\ pageData' = [pageData EXCEPT ![p] = 0]
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase, p5Unchanged>>

\* --- Action 5: Release an agent's private page (request finished -> reset to shared prefix) ---
ResetAgent(a) ==
    /\ slotState[a] = "active"
    /\ \A s \in DescSlots : cbAgent[s] # a
    /\ ~winReadPending[a] /\ ~winWriteActive[a]
    /\ agentPage[a] # 1
    /\ LET oldP == agentPage[a] IN
       /\ agentPage' = [agentPage EXCEPT ![a] = 1]
       /\ pageOwner' = [pageOwner EXCEPT ![oldP] = @ \ {a}, ![1] = @ \cup {a}]
       /\ pageData'  = [pageData EXCEPT ![1] = 1]
       /\ retireCbSeq' = [retireCbSeq EXCEPT ![oldP] = IF p5Scope /\ @ < cbSeq THEN cbSeq ELSE @]
       /\ slotStopped' = [slotStopped EXCEPT ![a] = FALSE]
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase,
                   cbSeq, allocEvSeq, asyncPin, ioPin,
                   slotState, frozenCbSeq, drainFence, readerRefs, slotGen, ringSlotBusy>>

\* --- Action 6: External MTLResidencySet slot reservation/release (DEV-06 accounting on q4) ---
ReserveExternalSet ==
    /\ externalSets < MaxExtSets
    /\ ActiveSets < MaxSets
    /\ p5Idle
    /\ cbSeq = 0
    /\ externalSets' = externalSets + 1
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase, p5Unchanged>>

ReleaseExternalSet ==
    /\ externalSets > 0
    /\ externalSets' = externalSets - 1
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase, p5Unchanged>>

\* --- Action 7: Interleaved slab-by-slab Disk-Stream -> RAM ECF4 Promotion (F_NOCACHE + F_RDAHEAD=0) ---
PromoteEngramSlab ==
    /\ engramPhase \in {"disk_stream", "promoting"}
    /\ kvSets = 3
    /\ engramSets < 7
    /\ engramSets' = engramSets + 1
    /\ engramPhase' = IF engramSets + 1 = 7 THEN "full_ram" ELSE "promoting"
    /\ ubcCacheGiB' = 16 \* Bounded <= 16 GiB via F_NOCACHE + F_RDAHEAD=0
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   kvSets, externalSets, winReadPending, winWriteActive,
                   engT0Phase, engT1Phase, p5Unchanged>>

\* --- Action 8: Un-map-Before-Grow Step 1 (Wait for in-flight CBs, then detach Engram sets 7 -> 1) ---
UnmapEngramBeforeGrow ==
    /\ engramPhase = "full_ram"
    /\ engramSets = 7
    /\ \A s \in DescSlots : ~descInFlight[s]
    /\ \A a \in Agents : slotState[a] = "active" /\ ~slotStopped[a] /\ readerRefs[a] = 0
    /\ \A p \in Pages : asyncPin[p] = 0 /\ ioPin[p] = 0 /\ retireCbSeq[p] = 0
    /\ engT0Phase = "idle" /\ engT1Phase = "idle"
    /\ engramSets' = 1
    /\ engramPhase' = "detaching_engram"
    /\ cbSeq' = 0
    /\ allocEvSeq' = 0
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   kvSets, externalSets, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase,
                   asyncPin, ioPin, retireCbSeq,
                   slotState, frozenCbSeq, drainFence, readerRefs, slotGen, slotStopped, ringSlotBusy>>

\* --- Action 9: Un-map-Before-Grow Step 2 (Grow 6 Hybrid KV sets 3 -> 9 AFTER Engram detach) ---
GrowKvAfterUnmap ==
    /\ engramPhase = "detaching_engram"
    /\ engramSets = 1
    /\ kvSets = 3
    /\ kvSets' = 9
    /\ engramPhase' = "hybrid_ssd"
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, externalSets, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase, p5Unchanged>>

\* --- Action 10: Shrink Hybrid KV 9 -> 3 BEFORE returning to disk_stream (wait for in-flight CBs) ---
ShrinkKvToDiskStream ==
    /\ engramPhase = "hybrid_ssd"
    /\ kvSets = 9
    /\ \A s \in DescSlots : ~descInFlight[s]
    /\ kvSets' = 3
    /\ engramSets' = 0
    /\ engramPhase' = "disk_stream"
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   externalSets, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase, p5Unchanged>>

\* --- Action 11: Concurrent MTL4ComputeCommandEncoder dual-table Engram hash ordering (REAL BUG-1) ---
\*   In RAM ECF4 decode mode, L1 (ti=0) reads engram_hist and L14 (ti=1, update_history=1) writes it.
\*   Mandatory device barrier between ti=0 completion and ti=1 launch prevents WAR/reorder corruption.
StartEngramT0 ==
    /\ engramPhase = "full_ram"
    /\ engT0Phase = "idle"
    /\ engT1Phase = "idle"
    /\ p5Idle
    /\ cbSeq = 0
    /\ engT0Phase' = "reading"
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT1Phase, p5Unchanged>>

FinishEngramT0 ==
    /\ engT0Phase = "reading"
    /\ engT0Phase' = "done"
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT1Phase, p5Unchanged>>

StartEngramT1 ==
    /\ engramPhase = "full_ram"
    /\ engT0Phase = "done"
    /\ engT1Phase = "idle"
    /\ engT1Phase' = "writing"
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, p5Unchanged>>

FinishEngramT1 ==
    /\ engT1Phase = "writing"
    /\ engT1Phase' = "done"
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, p5Unchanged>>

ResetEngramEncoder ==
    /\ engT0Phase = "done"
    /\ engT1Phase = "done"
    /\ engT0Phase' = "idle"
    /\ engT1Phase' = "idle"
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, p5Unchanged>>

\* --- UP7-P5 v3 Actions: FROZEN_COMMITTING, Case-C gate, DRAINING_TO_FREE, PRE_STAGING, K_sched=1 stop ---
\* Scoped to steady full_ram (kvSets=3, externalSets=0, Engram idle) so TLC exhaustively checks all
\* shadow-slot/quarantine/fence interleavings without multiplying against orthogonal slab-growth states.
DetachToFrozen(a) ==
    /\ engramPhase = "full_ram" /\ kvSets = 3 /\ externalSets = 0
    /\ engT0Phase = "idle" /\ engT1Phase = "idle"
    /\ slotState[a] = "active"
    /\ \A o \in Agents : o # a => (slotState[o] = "active" /\ ~slotStopped[o])
    /\ ~winReadPending[a] /\ ~winWriteActive[a]
    /\ LET p == agentPage[a] IN
       /\ slotState' = [slotState EXCEPT ![a] = "frozen"]
       /\ frozenCbSeq' = [frozenCbSeq EXCEPT ![a] = cbSeq]
       /\ asyncPin' = [asyncPin EXCEPT ![p] = 1]
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase,
                   cbSeq, allocEvSeq, ioPin, retireCbSeq,
                   drainFence, readerRefs, slotGen, slotStopped, ringSlotBusy>>

AttachCaseCReader(a) ==
    /\ slotState[a] = "frozen"
    /\ readerRefs[a] < 2
    /\ allocEvSeq >= frozenCbSeq[a] \* Case-C gate: zero torn reads!
    /\ readerRefs' = [readerRefs EXCEPT ![a] = @ + 1]
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase,
                   cbSeq, allocEvSeq, asyncPin, ioPin, retireCbSeq,
                   slotState, frozenCbSeq, drainFence, slotGen, slotStopped, ringSlotBusy>>

DetachCaseCReader(a) ==
    /\ readerRefs[a] > 0
    /\ readerRefs' = [readerRefs EXCEPT ![a] = @ - 1]
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase,
                   cbSeq, allocEvSeq, asyncPin, ioPin, retireCbSeq,
                   slotState, frozenCbSeq, drainFence, slotGen, slotStopped, ringSlotBusy>>

ReleaseFrozenToDraining(a) ==
    /\ slotState[a] = "frozen"
    /\ readerRefs[a] = 0
    /\ LET p == agentPage[a]
           f == IF cbSeq >= frozenCbSeq[a] THEN cbSeq ELSE frozenCbSeq[a] IN
       /\ asyncPin' = [asyncPin EXCEPT ![p] = 0]
       /\ retireCbSeq' = [retireCbSeq EXCEPT ![p] = IF @ < f THEN f ELSE @]
       /\ slotState' = [slotState EXCEPT ![a] = "draining"]
       /\ drainFence' = [drainFence EXCEPT ![a] = f]
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase,
                   cbSeq, allocEvSeq, ioPin, frozenCbSeq, readerRefs, slotGen, slotStopped, ringSlotBusy>>

ReclaimDrainedSlot(a) ==
    /\ slotState[a] = "draining"
    /\ allocEvSeq >= drainFence[a] \* Fence required before slot reuse!
    /\ \A s \in DescSlots : cbAgent[s] # a
    /\ slotState' = [slotState EXCEPT ![a] = "active"]
    /\ drainFence' = [drainFence EXCEPT ![a] = 0]
    /\ slotGen' = [slotGen EXCEPT ![a] = IF @ < 2 THEN @ + 1 ELSE 0]
    /\ slotStopped' = [slotStopped EXCEPT ![a] = FALSE]
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase,
                   cbSeq, allocEvSeq, asyncPin, ioPin, retireCbSeq,
                   frozenCbSeq, readerRefs, ringSlotBusy>>

BeginPreStaging(a) ==
    /\ engramPhase = "full_ram" /\ kvSets = 3 /\ externalSets = 0
    /\ engT0Phase = "idle" /\ engT1Phase = "idle"
    /\ slotState[a] = "active"
    /\ \A o \in Agents : o # a => (slotState[o] = "active" /\ ~slotStopped[o])
    /\ ~winReadPending[a] /\ ~winWriteActive[a]
    /\ \A s \in DescSlots : cbAgent[s] # a
    /\ LET p == agentPage[a] IN
       /\ allocEvSeq >= retireCbSeq[p] \* Mandatory CPU host-wait fence before pread!
       /\ ioPin' = [ioPin EXCEPT ![p] = 1]
       /\ slotState' = [slotState EXCEPT ![a] = "prestage"]
       /\ slotGen' = [slotGen EXCEPT ![a] = IF @ < 2 THEN @ + 1 ELSE 0]
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase,
                   cbSeq, allocEvSeq, asyncPin, retireCbSeq,
                   frozenCbSeq, drainFence, readerRefs, slotStopped, ringSlotBusy>>

AbortPreStaging(a) ==
    /\ slotState[a] = "prestage"
    /\ LET p == agentPage[a] IN
       /\ ioPin' = [ioPin EXCEPT ![p] = 0]
       /\ slotState' = [slotState EXCEPT ![a] = "active"]
       /\ slotGen' = [slotGen EXCEPT ![a] = IF @ < 2 THEN @ + 1 ELSE 0]
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase,
                   cbSeq, allocEvSeq, asyncPin, retireCbSeq,
                   frozenCbSeq, drainFence, readerRefs, slotStopped, ringSlotBusy>>

MarkReadyToAdmit(a) ==
    /\ slotState[a] = "prestage"
    /\ LET p == agentPage[a] IN
       /\ ioPin' = [ioPin EXCEPT ![p] = 0]
       /\ slotState' = [slotState EXCEPT ![a] = "ready"]
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase,
                   cbSeq, allocEvSeq, asyncPin, retireCbSeq,
                   frozenCbSeq, drainFence, readerRefs, slotGen, slotStopped, ringSlotBusy>>

PromoteReadyToActive(a) ==
    /\ slotState[a] = "ready"
    /\ slotState' = [slotState EXCEPT ![a] = "active"]
    /\ slotStopped' = [slotStopped EXCEPT ![a] = FALSE]
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase,
                   cbSeq, allocEvSeq, asyncPin, ioPin, retireCbSeq,
                   frozenCbSeq, drainFence, readerRefs, slotGen, ringSlotBusy>>

LatchGpuStop(a) ==
    /\ engramPhase = "full_ram" /\ kvSets = 3 /\ externalSets = 0
    /\ engT0Phase = "idle" /\ engT1Phase = "idle"
    /\ slotState[a] = "active"
    /\ \A o \in Agents : o # a => (slotState[o] = "active" /\ ~slotStopped[o])
    /\ ~slotStopped[a]
    /\ slotStopped' = [slotStopped EXCEPT ![a] = TRUE]
    /\ UNCHANGED <<descInFlight, cbPages, cbAgent, cbMinEngram, cbMinKv,
                   agentPage, pageOwner, pageData,
                   engramSets, kvSets, externalSets, engramPhase, ubcCacheGiB,
                   winReadPending, winWriteActive, engT0Phase, engT1Phase,
                   cbSeq, allocEvSeq, asyncPin, ioPin, retireCbSeq,
                   slotState, frozenCbSeq, drainFence, readerRefs, slotGen, ringSlotBusy>>

Next ==
    \/ \E a \in Agents, s \in DescSlots, p \in Pages : CowAppendAndSubmit(a, s, p)
    \/ \E a \in Agents : WinRingBarrierComplete(a)
    \/ \E s \in DescSlots : CompleteCB(s)
    \/ \E p \in Pages : EvictPage(p)
    \/ \E a \in Agents : ResetAgent(a)
    \/ ReserveExternalSet
    \/ ReleaseExternalSet
    \/ PromoteEngramSlab
    \/ UnmapEngramBeforeGrow
    \/ GrowKvAfterUnmap
    \/ ShrinkKvToDiskStream
    \/ StartEngramT0
    \/ FinishEngramT0
    \/ StartEngramT1
    \/ FinishEngramT1
    \/ ResetEngramEncoder
    \/ \E a \in Agents : DetachToFrozen(a)
    \/ \E a \in Agents : AttachCaseCReader(a)
    \/ \E a \in Agents : DetachCaseCReader(a)
    \/ \E a \in Agents : ReleaseFrozenToDraining(a)
    \/ \E a \in Agents : ReclaimDrainedSlot(a)
    \/ \E a \in Agents : BeginPreStaging(a)
    \/ \E a \in Agents : AbortPreStaging(a)
    \/ \E a \in Agents : MarkReadyToAdmit(a)
    \/ \E a \in Agents : PromoteReadyToActive(a)
    \/ \E a \in Agents : LatchGpuStop(a)

\* ============================================================================
\* SAFETY INVARIANTS (12/12)
\* ============================================================================

\* INV 1: Active MTLResidencySets (arena + external sets) NEVER exceed 32 (SIGABRT at #33)
ResidencySetCapInvariant ==
    ActiveSets <= MaxSets

\* INV 2: No cross-agent KV contamination
NoCrossAgentContamination ==
    /\ \A a \in Agents : pageData[agentPage[a]] \in {1, 10 + a}
    /\ \A p \in Pages, a \in Agents : (pageData[p] = 10 + a) => (pageOwner[p] \subseteq {a})

\* INV 3: No use-after-free while an MTL4 command buffer is in flight
NoUseAfterFreeInFlightCB ==
    \A s \in DescSlots : descInFlight[s] => (\A p \in cbPages[s] : pageData[p] # 0)

\* INV 4: Triple-buffered StepDescriptor slot consistency
DescriptorSlotSafety ==
    \A s \in DescSlots :
        (~descInFlight[s] => (cbPages[s] = {} /\ cbAgent[s] = 0 /\ cbMinEngram[s] = 0 /\ cbMinKv[s] = 0))

\* INV 5: Prefill win_ring write NEVER executes concurrently with pending prior win_ring read
WinRingOrderingSafety ==
    \A a \in Agents : ~(winReadPending[a] /\ winWriteActive[a])

\* INV 6: Total Physical RAM + UBC File Cache stays within 512 GiB - 24 GiB OS/watchdogd headroom
WatchdogMemoryHeadroomInvariant ==
    TotalUsedGiB + OsHeadroomGiB <= MaxRamGiB

\* INV 7 (REAL BUG-1): L14 (ti=1) MUST NOT write engram_hist before L1 (ti=0) finishes reading it
EngramHistBarrierSafety ==
    (engT1Phase \in {"writing", "done"}) => (engT0Phase = "done")

\* INV 8 (REAL BUG-4): Residency sets required by an in-flight CB MUST NOT be detached before CB completes
NoResidencyDetachWhileInFlight ==
    \A s \in DescSlots :
        descInFlight[s] => (engramSets >= cbMinEngram[s] /\ kvSets >= cbMinKv[s])

\* INV 9 (UP7-P5 Gap 1+2): Quarantined or pinned pages MUST NEVER be freed back to pool
QuarantinePinNoUseAfterFree ==
    \A p \in Pages : (asyncPin[p] > 0 \/ ioPin[p] > 0) => pageData[p] # 0

\* INV 10 (UP7-P5 Gap 3): Case-C reader MUST ONLY attach after alloc_ev >= frozen_cb_seq
CaseCReaderFenceSafety ==
    \A a \in Agents : readerRefs[a] > 0 => (slotState[a] = "frozen" /\ allocEvSeq >= frozenCbSeq[a])

\* INV 11 (UP7-P5 Gap 4): Split freed_pages_ring[3] slot ownership matches CB flight state
SplitFreedRingSlotIsolation ==
    \A s \in DescSlots : ringSlotBusy[s] = descInFlight[s]

\* INV 12 (UP7-P5 Gap 5): K_sched=1 stopped or non-active slots never execute new CBs
StoppedSlotNoNewDispatch ==
    \A a \in Agents : (slotState[a] \in {"prestage", "ready", "frozen", "draining"}) =>
        (~winReadPending[a] /\ ~winWriteActive[a])

=============================================================================