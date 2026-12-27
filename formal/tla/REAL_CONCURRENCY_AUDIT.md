# DeepSeek V4.1 Metal 4.1 Real Production Concurrency, Barrier & Memory-Lifecycle Audit

- **Worktree:** `/Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless`
- **Commit base:** `ac2ac8b` (with current uncommitted working tree inspected read-only)
- **Method:** Line-by-line read-only static inspection of Metal 4.1 runtime, command-encoder dispatchers, MSL 4.1 shaders, StatePool, ResidencyArena, and scheduler integration. Zero production files modified; zero GPU execution.
- **Key Metal 4.1 rule:** `MTL4ComputeCommandEncoder` is **concurrent by default**. Any two dispatches without an intervening `[enc4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice]` (`emit_device_barrier`) may overlap arbitrarily or execute out of order across the 80-core GPU.

---

## Summary Table

| ID | Severity | Location | Hazard Class | Status |
|---|---|---|---|---|
| **BUG-1** | **CRITICAL** | [v41_integrated_model_exec.mm:2145-2181](file:///Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless/omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm#L2145-L2181) + [p7_head_embed_engram.metal:780-815](file:///Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless/omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal#L780-L815) | Cross-dispatch WAR race on `engram_hist` (concurrent encoder, missing barrier) | Confirmed |
| **BUG-2** | **HIGH** | [step_dispatcher.mm:355-356,477,616-617](file:///Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless/omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm#L355-L356) + [metal41_runtime.mm:577,628,670,820,928,952,973,1098,1215-1220,1296-1309](file:///Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless/omlx/native/deepseek_v41_metal41/runtime/metal41_runtime.mm#L1215-L1220) | Ignored `waitUntilSignaledValue:timeoutMS:` return value -> UAF / CB corruption / stale reads | Confirmed |
| **BUG-3** | **HIGH** | [step_dispatcher.mm:115-125,349-409,456-475](file:///Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless/omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm#L115-L125) | Single-buffered shared metadata in triple-buffered async `StepDispatcher` + missing mutex | Confirmed |
| **BUG-4** | **HIGH** | [residency_arena.mm:127-128,340-342,391-394,582-585,730-733,985-1000](file:///Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless/omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm#L582-L585) + [state_pool.mm:405-439](file:///Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless/omlx/native/deepseek_v41_metal41/statepool/state_pool.mm#L405-L439) | Missing in-flight `q4` CB wait before `removeResidencySets:` / `endResidency` / page free | Confirmed |
| **BUG-5** | **HIGH** | [v41_integrated_model_exec.mm:1727-1743,1935-2022,2059,3058-3063](file:///Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless/omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm#L1727-L1743) | No rollback of pre-CB `slot_pos`, `engram_hist`, or KV page allocs; no mutex on shared `cmd_buf`/`cmd_alloc`/`arg_table`/`scratch` | Confirmed |
| **BUG-6** | **MEDIUM** | [state_pool.mm:526-539,591-675](file:///Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless/omlx/native/deepseek_v41_metal41/statepool/state_pool.mm#L591-L675) | `fork_slot_cow` lacks transactional rollback on partial failure; implicit ownership contract on `set_page_table_entry` | Confirmed |
| **BUG-7** | **MEDIUM** | [scheduler.py:8489-8514](file:///Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless/omlx/scheduler.py#L8489-L8514) | Unchecked `allocate_slot() == -1` (coerced to `uint16_t(65535)`) & missing exception rollback for newly allocated slots | Confirmed |
| **BUG-8** | **MEDIUM** | [indexer_w0p1v2_dispatch.mm:203,1377,2582](file:///Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless/omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm#L1377) + [p5_indexer_w0p1v2.metal:2277,2306,2432,2533](file:///Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless/omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal#L2277) | Unaligned `P_stride` in standalone P5 C APIs and `run_exact_fullscan_fallback` causes misaligned `ushort4` row loads | Confirmed |
| **NOTE-9** | **LOW** | [state_pool.h:247](file:///Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless/omlx/native/deepseek_v41_metal41/statepool/state_pool.h#L247) / [v41_integrated_model_exec.mm:729-740](file:///Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless/omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm#L729-L740) | Uncounted residency path if `attach_to_queue` called externally; minor `rollback_partial` hygiene | Hygiene |

---

## Detailed Findings

### BUG-1 (CRITICAL): Cross-dispatch WAR race on `engram_hist` in RAM ECF4 decode mode

- **Files:**
  - `omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm:1908-1915, 2145-2181`
  - `omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal:761-815`
- **Root cause:**
  In `forward_step`, when `!is_prefill` (decode) and `use_in_cb_ram_ecf4 == true` with both active Engram tables (`ti = 0` for L1 and `ti = 1` for L14), the loop at `v41_integrated_model_exec.mm:2149` dispatches `p7_engram_ngram_hash_decode` back-to-back with **no `emit_device_barrier(enc4)` between iterations**:
  - `ti = 0`: `hp.update_history = 0u` — reads `engram_hist[slot * 3 + {0, 1, 2}]` (`p7_head_embed_engram.metal:780-782`).
  - `ti = 1`: `hp.update_history = 1u` (`v41_integrated_model_exec.mm:2154`) — reads `h0/h1/h2`, executes `simdgroup_barrier(mem_flags::mem_device)` at line `811` (**intra-TG only** — does not synchronize across dispatches or threadgroups!), and overwrites `engram_hist[slot * 3 + {0, 1, 2}] = {h1, h2, t0}` at lines `813-815`.
- **Concrete interleaving trace:**
  1. Host encodes dispatch `D0` (`ti = 0`, `update_history = 0`) and dispatch `D1` (`ti = 1`, `update_history = 1`) into the default-concurrent `MTL4ComputeCommandEncoder` with no device barrier between them.
  2. GPU schedules `D1`'s TG for slot `s` ahead of (or concurrently with) `D0`'s TG for slot `s`.
  3. `D1` reads `(h0, h1, h2)`, hits its local `simdgroup_barrier(mem_flags::mem_device)`, and writes `(h1, h2, t0)` to `engram_hist[s * 3 + 0..2]`.
  4. `D0` then reads `(h1, h2, t0)` (or a torn mix of old and new 64-bit elements!) instead of `(h0, h1, h2)`.
  5. L1 Engram hashes the shifted/torn history and gathers completely wrong rows from the L1 Engram table.
- **Recommended fix:**
  Emit `emit_device_barrier(enc4)` between `ti = 0` and `ti = 1` inside the loop — or, better and matching prefill (`v41_integrated_model_exec.mm:2188-2204`), pass `update_history = 0` for all tables during Step 1 and update `engram_hist` once in a dedicated commit dispatch after the existing Step 1 `emit_device_barrier(enc4)` at line `2181`.
- **Formal model coverage:** Modeled directly in `formal/tla/V41EngineSafety.tla` (`EngramHistBarrierSafety`, Mutation #7).

---

### BUG-2 (HIGH): Ignored `waitUntilSignaledValue:timeoutMS:` return values causing UAF, CB corruption, and stale reads

- **Files:**
  - `omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm:355-356, 477, 616-617`
  - `omlx/native/deepseek_v41_metal41/runtime/metal41_runtime.mm:577, 628, 670, 820, 928, 952, 973, 1098, 1215-1220, 1296-1309`
- **Root cause:**
  Objective-C `-[id<MTLSharedEvent> waitUntilSignaledValue:timeoutMS:]` returns `NO` on timeout, yet every call site listed above discards the return value:
  - `step_dispatcher.mm:355-356`: When reusing a triple-buffered ring slot from 3 steps ago, a timeout is silently ignored; the CPU immediately overwrites `StepDescriptor`, zeros `diag_cpu`, and calls `[al reset]` (`line 421`) on an allocator/CB potentially still executing on the GPU.
  - `step_dispatcher.mm:477`: On `wait_for_completion = true`, a timeout is ignored; `submit_step` reads stale/zeroed `diag_cpu` and returns `res.ok = true`.
  - `step_dispatcher.mm:616-617`: `StepDispatcher::close()` ignores timeout and immediately releases `cbs`, `allocators`, `arg_tables`, and `unified_buf`.
  - `metal41_runtime.mm:1215-1220` (`gpu_read_u32_from_handle`) and `1296-1309` (`gpu_touch_slab`): Timeout is ignored; code immediately calls `impl_->arena->release_external_set_slot(rsTmp, tmp_bytes)` (detaching and calling `endResidency` on `bArg`/`bOut` while the GPU may still be accessing them) and returns `true` with stale `bOut` contents. Similar ignored waits exist in benchmark/verify helpers at lines `577, 628, 670, 820, 928, 952, 973, 1098`.
- **Concrete interleaving trace:**
  1. GPU stalls past 10 s on CB in slot `s` (e.g., long prefill or thermal/memory pressure).
  2. `waitUntilSignaledValue:timeoutMS:10000` returns `NO` (ignored).
  3. CPU calls `[al reset]` and overwrites `desc` / calls `release_external_set_slot(rsTmp, ...)`.
  4. In-flight GPU kernel faults, hangs, or reads overwritten descriptor fields / unmapped temporary buffers.
- **Recommended fix:**
  Check `const BOOL signaled = [ev waitUntilSignaledValue:...];` at every site. On `!signaled`, do NOT reset the allocator, overwrite the descriptor, release residency, or return `ok = true`; mark the slot/runtime poisoned (or retry/abort loudly with an error message).

---

### BUG-3 (HIGH): Single-buffered shared metadata in triple-buffered async `StepDispatcher` + missing mutex

- **Files:**
  - `omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm:115-125, 349-409, 456-475`
- **Root cause:**
  `StepDispatcher` triple-buffers `StepDescriptor` (`off_step_desc_ring`), `diag_receipts`, `cbs`, `allocators`, and `arg_tables`, allowing pipelined submission (`wait_for_completion = false`). However, `off_static_ops`, `off_layer_ptrs`, `off_global_ptrs`, `off_state_pool`, and `off_multiseq_meta` (`lines 111-124`) are **single-buffered**. In addition, `impl_->next_slot` and `impl_->slot_signal_vals` (`lines 349-356, 469`) have no mutex guarding concurrent callers.
- **Concrete interleaving trace:**
  1. Caller submits async prefill step `t` in slot 0 pointing `h.multiseq_meta_gpu_ptr` at the single `off_multiseq_meta`.
  2. Before step `t` finishes on GPU, caller updates `off_multiseq_meta` for step `t+1` and submits slot 1.
  3. Step `t` reads step `t+1`'s `MultiSeqMeta` (wrong `seq_len`, `slot_id`, `seq_start_pos`), causing cross-sequence corruption or OOB page reads.
  4. Independently, two host threads calling `submit_step` concurrently race on `next_slot` and can double-assign the same slot/command allocator.
- **Recommended fix:**
  Triple-buffer `off_multiseq_meta` (and any dynamic metadata updated per step) inside each `StepDescriptor` slot, and guard `submit_step` / `close` slot selection and `slot_signal_vals` updates with a `std::mutex`.

---

### BUG-4 (HIGH): Missing in-flight `q4` CB wait before residency detach & physical KV page free

- **Files:**
  - `omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm:127-128, 340-342, 391-394, 582-585, 730-733, 985-1000`
  - `omlx/native/deepseek_v41_metal41/statepool/state_pool.mm:405-439`
- **Root cause:**
  - `ResidencyArena::detach_slot_locked` (`line 127-128`), `release_external_set_slot` (`lines 340-342`), `register_slab_buffers` replacement (`lines 391-394`), `transition_to_hybrid_ssd` (`lines 582-585`), `transition_to_full_ram` (`lines 730-733`), and `close()` (`lines 985-1000`) all call `removeResidencySet(s):` + `endResidency` **without verifying that no `MTL4CommandBuffer` referencing those slabs is still in flight on `q4`**.
  - `StatePoolManager::reset_slot` (`line 405`) and `free_slot` (`line 433`) immediately decrement refcounts and return physical KV/Idx page IDs to `kv_free_list` with no in-flight CB fence.
- **Concrete interleaving trace:**
  1. Async CB on `q4` (or a concurrent caller) is executing using RAM ECF4 Engram sets 14..19 (or KV page `p` owned by slot `a`).
  2. `transition_to_hybrid_ssd` detaches sets 14..19 and calls `[rs endResidency]` (or `free_slot(a)` returns page `p` to `kv_free_list`, and slot `b` immediately allocates and writes `p`).
  3. GPU hits unmapped residency memory (GPU fault/hang) or reads slot `b`'s KV bytes (cross-agent contamination / UAF).
- **Recommended fix:**
  Track the highest signaled `MTLSharedEvent` value referencing each residency realm / StatePool slot (or require a queue drain callback before `removeResidencySets:` / `endResidency` and before pushing released pages back onto `kv_free_list`).
- **Formal model coverage:** Modeled directly in `formal/tla/V41EngineSafety.tla` (`NoResidencyDetachWhileInFlight`, Mutation #8; and `NoUseAfterFreeInFlightCB`, Mutation #3).

---

### BUG-5 (HIGH): Missing pre-CB transactional rollback & missing mutex on `IntegratedForwardEngine::forward_step`

- **Files:**
  - `omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm:1727-1743, 1935-2022, 2059, 3058-3063`
- **Root cause:**
  1. In decode (`!is_prefill`), `slot_pos_data()[sl]` is incremented (`lines 1727-1728`) and KV pages are allocated/COW-cloned (`ensure_slot_page`, `line 1739`) **before** `rebuild_rope_tables`, `ensure_forward_scratch`, Disk-Stream `gather_rows_bf16`, command encoding, and CB wait.
  2. In Disk-Stream Engram mode (`!use_in_cb_ram_ecf4`), host `engram_hist` (`ehist`) is overwritten (`line 1962` for decode, `line 1986` for prefill) **before** `gather_rows_bf16` (`line 2021`, which can return early on I/O error) and before CB submission / timeout check (`line 3058-3061`).
  3. Any error or `q4` timeout leaves `slot_pos` permanently skipped (+1) and `engram_hist` permanently shifted, desynchronizing the slot's KV/RoPE/Engram state for all subsequent tokens.
  4. `forward_step` reuses a single `impl_->cmd_alloc`, `impl_->cmd_buf`, `impl_->arg_table`, and `impl_->scratch` (`line 2059`) with no mutex protecting against concurrent callers.
- **Recommended fix:**
  Stage `new_slot_pos` and `new_engram_hist` in local host vectors and commit them to `slot_pos_data()` / `engram_hist_data()` only after `signaled == true` (or snapshot and restore on any failure path). Add a `std::mutex` serializing `forward_step` against `cmd_alloc`/`cmd_buf`/`scratch` (or move to per-slot resources).

---

### BUG-6 (MEDIUM): `StatePoolManager::fork_slot_cow` lacks transactional rollback + implicit ownership on `set_page_table_entry`

- **Files:**
  - `omlx/native/deepseek_v41_metal41/statepool/state_pool.mm:526-539, 591-675`
- **Root cause:**
  1. `fork_slot_cow` calls `reset_slot(dst_slot)` (`line 594`), immediately writes `slot_pos_data()[dst_slot] = pos` (`line 597`), copies `engram_hist`, `win_ring`, and `partial_kv/gate`, and then loops over `src = 0..3` retaining shared pages and writing `page_table` entries (`lines 636-672`). If `num_pages > kMaxPagesPerSeq` (`line 642`), `retain_kv_page` fails (`line 652`), or `ensure_writable_page` fails with OOM (`line 659`), it returns `res.ok = false` leaving `dst_slot` half-populated with leaked retained page references and a stale non-`-1` `slot_pos`.
  2. `set_page_table_entry` (`lines 526-539`) releases the old entry (`if (entry >= 0) release_kv_page(entry)`) without retaining the new `phys_page`. This is safe only if every caller transfers a freshly allocated/retained reference; a caller passing an already-owned page ID silently causes a refcount underflow.
- **Recommended fix:**
  Validate `num_pages <= kMaxPagesPerSeq` and pre-reserve trailing cloned pages before mutating `dst_slot`, and on any error call `reset_slot(dst_slot)` before returning `res.ok = false`. Document (or add a flag for) ownership transfer on `set_page_table_entry`.

---

### BUG-7 (MEDIUM): `omlx/scheduler.py` unchecked `allocate_slot() == -1` & missing exception rollback

- **Files:**
  - `omlx/scheduler.py:8489-8514`
- **Root cause:**
  - At lines `8492-8494`:
    ```python
    if slot is None and eng is not None and hasattr(eng, "allocate_slot"):
        slot = eng.allocate_slot()
        setattr(state.cache[0], "_v41_native_slot_id", slot)
    ```
    When all 256 StatePool slots are busy, `StatePoolManager::allocate_slot()` (`state_pool.mm:401`) returns `-1`. The scheduler checks only `if slot is None`, so it caches `-1` onto `state.cache[0]._v41_native_slot_id` and appends `-1` into `slot_ids` (which wraps to `uint16_t(65535)` across the C++/Python boundary).
  - If `self._forward_v41_multiseq_prefill(...)` (`line 8510`) raises after some plans allocated new slots, there is no local `try/except` rollback releasing the slots allocated in this call (leak depends on whether upstream cache teardown always runs).
- **Recommended fix:**
  Check `if slot is None or int(slot) < 0: raise RuntimeError("No free V4.1 StatePool slots")`, track `newly_allocated_slots` in `_forward_v41_multiseq_prefill_plans`, and free them (clearing `_v41_native_slot_id`) in an `except:` block before re-raising.

---

### BUG-8 (MEDIUM): Unaligned `P_stride` in standalone P5 C APIs and `run_exact_fullscan_fallback` causes misaligned `ushort4` loads

- **Files:**
  - `omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm:203, 1377, 2582`
  - `omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal:2277, 2306, 2432, 2533`
- **Root cause:**
  `run_exact_fullscan_fallback` (`line 203`), `v41_p5_gpu_verify_paged_decode` (`line 1377`), and `v41_p5_gpu_verify_indep_kv_decode` (`line 2582`) compute `P_st = std::max<int32_t>(1, P)` with **no alignment to 32**. When `B >= 2` and `P` is not a multiple of 4 (or `ceil(P/8)` is not a multiple of 4 for `bmax_u16`), row `b >= 1` starts at a 2-byte-aligned address, while the kernels issue 8-byte `const ushort4*` loads:
  - `p5_decode_coalesced_nax_impl`: lines `2277` (`sc_out + p`) and `2306` (`bm_out + blk`).
  - `p5_decode_multitg_m1`: line `2432` (`sc_in + i`; `c0_v` aligns `i` relative to `sc_in`, not buffer base).
  - `p5_decode_multitg_m2`: line `2533` (`sc_in + i`; same relative alignment).
  Note: the integrated forward engine (`v41_integrated_model_exec.mm:2585`) aligns `p_st` to `32u`, so the integrated path is **not** affected by BUG-8.
- **Recommended fix:**
  Align `P_st` to `32u` in `run_exact_fullscan_fallback`, `v41_p5_gpu_verify_paged_decode`, and `v41_p5_gpu_verify_indep_kv_decode` (matching `v41_integrated_model_exec.mm:2585`).

---

### NOTE-9 (LOW / Hygiene)

1. **`StatePoolManager::attach_to_queue`** (`state_pool.h:247`) bypasses `ResidencyArena`'s mutex-protected 32-set counter if called directly on `q4`. `IntegratedForwardEngine::initialize` sets `create_private_residency_sets = false` and registers buffers directly into Arena Sets 20..24, so the unified engine is clean.
2. **`rollback_partial`** in `promote_engram_tables_to_ram_ecf4` (`v41_integrated_model_exec.mm:729-740`) does not reset `engram_controller.active_engram_sets`, which is benign today because lines `799-803` only update that field after all 7 sets register successfully.

---

## Investigation of Live Failure: `[4L_r1_post_fp8woa] chunk=4 PREFILL spread=6.2440e-02 bad=[12, 15]`

Under the Zero-Assumption Epistemic Law, **no confirmed concurrency, barrier, or buffer-aliasing bug was found that explains why `fp8woa` fails at `chunk=4` prefill while `bf16woa` scores `0/320`.**

Specifically checked and verified free of barrier/aliasing hazards:
- `v41_integrated_model_exec.mm:2855-2882`: Both `ob.wo_a_is_bf16 == true` (`pso_wo_a_bf16_nax_aq`) and `false` (`encode_p4(kWoAActQuant, ...)`) are followed by `emit_device_barrier(enc4)` at line `2874` before `kWoB`.
- `dense_mxfp8_dispatch.mm:648`: Emits `barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice` between Split-K pass 1 and `k_p4_splitk_reduce_woa_aq`.
- `p4_dense_mxfp8_nax.metal:1182-1280` (`p4_run_woa_nax`): `Ws0`/`Ws1` double-buffering (`4096` bfloat each inside `tg_buf[4096]` = 16 KiB) has full `threadgroup_barrier(mem_flags::mem_threadgroup)` after initial `load_w` and at the end of every K-tile iteration before `buf ^= 1`. No early-return divergence when `M=4, BM=32` (`m0=0 < 4`).
- `v41_integrated_model_exec.mm:392` (`sc.p4_splitk` = 64 MiB): Max `SK * M * N * 4` across all `M < 512` ops is `<= 21 MiB`; never concurrently aliased across `encode_p4` calls.
- `p6_csa2_w0p2v3.metal:104-160` (`emit_epilogue_qtr`): Uses zero threadgroup memory; `simd_shuffle_xor` covers its 32-element lane group cleanly.

**Non-concurrency follow-up candidates (unverified without live GPU A/B):**
1. At `M=4, N=8192, K=4096`, `select_dense_regime(kWoAActQuant, 4, ...)` selects **`k_p4_woa_bm32_skn_gm`** (`BM=32, SK=2, GUARD_M=true`), which calls untemplated `tA.slice(k, int(m0))` and `cT.store(tP.slice(int(n0), int(m0)))` (`p4_dense_mxfp8_nax.metal:1241,1255`) with `P.M = 4 < BM = 32`. `dense_mxfp8_dispatch.mm:1786-1806` tests `p_wqb_bm32_skn_gm` and `p_woa_bm64_skn_gm`, but **not** `p_woa_bm32_skn_gm`. Run a single-variable GPU A/B comparing `SK=1` vs `SK=2` (and `BM=32` dynamic slice vs CPU FP64 oracle) for `k_p4_woa_bm32_skn_gm` at `M=4`.
2. Verify `k_p4_splitk_reduce_woa_aq` (`p4_dense_mxfp8_nax.metal:1498-1519`) vs `v41_p1_wo_a_bf16_nax_aq` (`p1_barriers_common.metal:1150-1237`) on the exact rows corresponding to `bad=[12, 15]` (rounding / act_quant / `sc` edge cases).

---

## Subsystems Verified Clean (No Hazard Found)

- **`p4_dense_mxfp8_nax.metal`**: `k_p4_gemv_wqb_rope_n4_4sg_bn` (`lines 656-670`: `threadgroup_barrier` then SG0-local `simdgroup_barrier` over `y4`); `p4_run_woa_nax` (`lines 1235-1246`); `p4_run_dense_nax`, `p4_run_wqb_rope_nax`, `p4_run_shared_w13_swiglu_nax` double-buffered `Ws0`/`Ws1` and `cT.store(tY)` barriers.
- **`p5_indexer_w0p1v2.metal`**: `p5_tg_bitonic_sort_asc` (`lines 1152-1172`: full `threadgroup_barrier` at every step including `j == 1`); `p5_prefill_pass3_merge` (WAR barrier before overwriting `sp_g` with `eq_cnt`); `p5_postcand_score_direct_nax` (`lines 1601-1865`: per-SG `sg_mem[sg]` with `simdgroup_barrier` before/after `rk` and `my_bf`, `simd_shuffle_xor(2,4,16)` reducing all 8 `fm` values onto `fm == 0`); `p5_index_select_rows_bf16_512` (`lines 1868-1970`: barriers guarding `found_bin`/`found_above`/`pg`/`pe`); `p5_decode_multitg_m2` (DEV-09 loop-end barrier protecting `sg_cnt[]`).
- **`p6_csa2_w0p2v3.metal`**: `emit_epilogue_qtr` (0 TG memory); `Short`/`Packed` tile-loop barriers.
- **`moe_dispatch.mm:335-356`**: `encode_dispatch_barrier(enc)` before `pso_combine_` orders concurrent `kSharedW2` Pass 2 writes to `sc.shared_out` (and all W2 buckets) prior to combine reads.
- **`decode_attn_dispatch.mm:398-404`**: Device barrier between Split-K pass and `psoSplitkMerge`.
- **`mhc_gate_multiseq_dispatch.mm:890-1080`**: Device barriers between K1->K2, Gate->TopK, and counting-sort stages.
- **`v41_integrated_model_exec.mm` scratch sizing & concurrent pairs**:
  - `idx_prefill_ring` (`lines 415-417`): `p5_prefill_scratch_bytes(256, true) = 107.06 MiB <= 128 MiB`.
  - `idx_scores_u16` (`line 411`): `[cap_m, max(cap_p6p, 16384)] uint16` matches `kCandTopKBlocks * 8 = 16384`.
  - `kWqBRope || encode_decode_write_win_ring` (`lines 2324-2347`): disjoint outputs, barrier after.
  - `pso_prefill_append` (Slot 2) || `wka` (`lines 2475-2494`): disjoint outputs, barrier after.
  - `P6 MultiSeqMeta` (`lines 2742-2851`): disjoint `p6_seq_win`/`p6_seq_pool`/`p6_unpack_*`/`attn_grouped` slices; gather -> barrier (`2825`) -> unpack || `encode_prefill_write_win_ring_guarded` -> barrier if `any_unpack` (`2845`) -> attn -> barrier (`2851`).
  - `P8 Gate || kSharedW13SwiGLU` (`lines 2925-2946`): disjoint outputs, barrier after.
  - `kSharedW2 || P3 encode_batched` (`lines 2972-2995`): `kSharedW2` writes `sc.shared_out`, ordered before `pso_combine_` by P3's internal `encode_dispatch_barrier` (`moe_dispatch.mm:351`).
