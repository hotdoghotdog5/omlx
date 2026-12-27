# Lean 4 Formal Audit & 1-to-1 Production Refinement-Gap Report

**Worktree:** `/Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless`  
**Toolchain:** `leanprover/lean4:v4.37.1`  
**Scope:** Independent adversarial audit of `formal/lean/` + `formal/audit_real_code.py`, plus line-by-line read-only refinement-gap audit of all 10 production source files.

---

## 1. Executive Summary — Lean 4 Suite Hardening

- **Theorems audited:** `68/68` (`24` in `StatePoolBounds.lean`, `29` in `CodecAndMaskSoundness.lean`, `15` in `ResidencyAndMemoryBudget.lean`), enforced programmatically by `verify_anticheat.sh` so zero declared theorems can be omitted from `CheckAxioms.lean`.
- **`#print axioms` result:** **PASS** — strictly `propext`, `Classical.choice`, `Quot.sound` (or zero axioms). ZERO `sorryAx`, ZERO `Lean.ofReduceBool`, ZERO `Lean.trustCompiler`, ZERO custom axioms.
- **Anti-cheat loopholes closed in prior draft:**
  1. `verify_anticheat.sh` previously whitelisted `Lean.ofReduceBool` and `Lean.trustCompiler` and used single-line `grep -oE '\[.*\]'` (which skipped multi-line axiom lists such as `observed_115gib_ubc_violates_watchdog_safety`) plus triggered `grep: empty (sub)expression`. Replaced with a strict multi-line Python parser allowing only `{"propext", "Classical.choice", "Quot.sound"}` and checking exact declared-vs-printed theorem set equality.
  2. `CheckAxioms.lean` previously omitted 12 theorems and had zero non-vacuity `example` witnesses. Added `#print axioms` for all 68 theorems plus 32 concrete non-vacuity `example` witnesses proving every parameterized precondition is satisfiable.
  3. Strengthened vacuous/weak models: `decRefPage` now requires `st.refcount p > 0` (preventing silent `Nat` `0 - 1 = 0` double-free masking); `cow_preserves_other_readers` now proves exact decrement and preservation of unrelated pages; added `winRingSlot_injective`, `localPage_in_bounds`, `slabShift_32_invalid`, exact stateful `p8_multiseq_compressor_r2` bit-17 chunk-relative proof up to `2M` (`kMaxTokens = 2,097,152`) plus bit-17-off counterexample; B2 `{119..122}` + CSR escape roundtrip; C4 `W13` `> 2^32` 64-bit proof and `W13`/`W2` injectivity; `all_real_l1_and_l14_slabs_fit_half_set` across all 14 real slabs (not just `54,859,520`); `moe_routing_index_injective` (dropped trivial `he` conjunct); `swaCausalMask` & `p5CausalVisible`; `p5Select512Cnt_fits_reg32` + `n_blks = 2049` overflow counterexample; bidirectional `unmapBeforeGrow_both_directions_safe` with `externalSets ≤ 7` + `growBeforeUnmap_exceeds_32_with_ext` counterexample; and `promote_perslab_512mib_bypass_bug` modeling the real `v41_integrated_model_exec.mm:752` bug.
- **Anti-cheat mutation result:** **`13/13`** real bug-reintroduction mutations caught with verified Lean compiler `error:` in isolated `/tmp/` copies.
- **Note on `formal/audit_real_code.py`:** Baseline run reported `0 FINDINGS (100% CLEAN)`, confirming regex scanners miss the semantic refinement gaps listed below (in particular `DiskStreamEngramReader::pread_all_nocache`, `p8_float_to_fp8_e4m3fn`, `check_vm_safety_guard`, and unchecked shader indices).

---

## 2. Verified 1-to-1 Matches (Lean ↔ Production Code)

| Lean Theorem / Def | Production Site (`file:line`) | Verification Notes |
|---|---|---|
| `pageTableBytes_exact` (`67,108,864 B`) | `include/v41_metal41_abi.h` (`V41_STATIC_ASSERT` §1) | Exact layer-major `[4][256][16384]` `int32_t` size. |
| `winRingBytes_exact` (`692,060,160 B`) | `include/v41_metal41_abi.h` (`V41_STATIC_ASSERT` §1) | Exact `[40][256][128][528 B]` size. |
| `slabId` / `singleSlab_always_zero` | `statepool/state_pool.mm:339`, `shaders/p2_decode_attn_bk64.metal:111`, `shaders/p5_indexer_w0p1v2.metal:167-168` | All sites guard `slab_shift > 0u` before shifting; single-slab sets `kv_slab_shift = 0u` / `idx_slab_shift = 0u`. |
| `trailingPartial_triggers_cow` & `cow_preserves_other_readers` | `statepool/state_pool.mm:650-660` | Calls `retain_kv_page(phys)` before checking `kv_page_refcount(phys) > 1u` on trailing partial page and cloning via `ensure_writable_page`. |
| `prefillWinWriteGuard_no_ring_collision` | `shaders/p2_decode_attn_bk64.metal:1600`, `shaders/p8_mhc_gate_w0p3v2.metal:1569` | Both enforce `local_t + 128 >= seq_len` (`< seq_len` returns early in P8). |
| `compChunkRel_bit17_in_bounds_2M` & `compEmittedCount_matches_exec_range` | `shaders/p8_mhc_gate_w0p3v2.metal:1426-1451`, `runtime/v41_integrated_model_exec.mm:2403,2415-2416` | Host sets `ratio \| (1u << 16) \| (1u << 17)`; emitted count `(start_pos + len) / 2 - start_pos / 2` equals `(len + start_pos % 2) / 2` for all `start_pos` incl. `2M - 1`. |
| `c4_roundtrip` & `c4_grid_exact` | `moe/moe_c4_b2_pack.cpp:180,264`, `include/v41_metal41_abi.h` | `c4_exp_base` validated in `[2..237]`; pre-validation rejects out-of-range scales before packing. |
| `headTileGrid_exact` (`161,601`) | `include/v41_metal41_abi.h` (`kHeadSz12TileEscOffCount`) | `(129280 / 32) * (5120 / 128) + 1 = 161601`. |
| `engramSlabBound_mono` / `_aligned64` / `all_real_l1_and_l14_slabs_fit_half_set` | `codecs/head_embed_engram_dispatch.mm:357,426,666` | Exact `uint64_t(total_sb) * s / num_slabs * 64`; all 7 slabs of L1 (`384,006,168`) and all 7 slabs of L14 (`384,016,682`) fit `≤ 11.500 GiB` at `92 B/row` pre-alloc. |
| `blitChunk_strictly_below_4gib` | `statepool/state_pool.mm` (`encode_chunked_copy_m4`, `encode_chunked_fill_m3`), `codecs/head_embed_engram_dispatch.mm` (`encode_p7_chunked_copy_mtl4`) | Chunked strictly `≤ kMaxBlitChunkBytes (2 GiB)`. |
| `unmapBeforeGrow_both_directions_safe` | `runtime/residency_arena.mm:548-790` | Phase 1 detaches Engram sets `14..19` before Phase 2 grows KV sets `25..30`; reverse detaches KV `25..30` before re-attaching Engram `14..19`; both have rollback. |
| `P5` `starts_opt` / `slots_opt` flag wiring | `indexer/indexer_w0p1v2_dispatch.mm:753-754,1068`, `shaders/p5_indexer_w0p1v2.metal:1640,2094` | Dispatch sets `0x10000u`/`0x20000u` in `slot_id` (post-cand) and `1u` in `_pad0` (decode), and substitutes non-null `safe_*` addresses for `MTL4ArgumentTable`. |
| `P6` `emit_epilogue_qtr` lane mapping & `W_ALIGNED_64` straddle dispatch | `shaders/p6_csa2_w0p2v3.metal:104-144,650`, `csa2/csa2_w0p2v3_dispatch.mm:658-680` | `simd_shuffle_xor(1u)`/`(8u)` spans exact 32-dim group `[d_qtr..d_qtr+31]`; non-64-aligned `W` routes to `_straddle_` kernels. |
| `P1` `wo_a` BF16 fallback `act_quant` axis | `shaders/p1_barriers_common.metal:1142,1232` | Quantizes `row_base..row_base+31`, which is contiguous along `wo_b`'s input `K` (`[M, 8, 1024]`). |

---

## 3. Real Refinement-Gap Bugs & Hazards Found (READ-ONLY — Production Untouched)

### CRITICAL / HIGH

#### BUG-01 — `DiskStreamEngramReader::gather_rows_bf16` unaligned `F_NOCACHE` pread silently populates macOS UBC
- **Location:** `omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm:1281,1485-1486`
- **Precondition violated:** `ResidencyAndMemoryBudget.lean` `fullRam_requires_bounded_ubc` / `observed_115gib_ubc_violates_watchdog_safety` (macOS XNU `cluster_io` zero-UBC direct-DMA invariant).
- **Trigger & Impact:** `w_buf` and `s_buf` are heap `std::vector<uint8_t>` buffers (not 16 KiB-aligned), `w_bytes = span * 256`, and `weight_offset_ + r_first * 256` / `scale_offset_ + r_first * 8` are not 16 KiB-aligned. On Apple Silicon XNU, `F_NOCACHE` silently falls back to UBC file-backed pages unless `(buf, offset, len)` are all 16 KiB-aligned. Missed by `audit_real_code.py` `R11_ALIGNED_16K_DIRECT_PREAD` (which only inspects `pread_parallel_nocache` and `pread_nocache_16t_chunked`).
- **Fix:** Route `DiskStreamEngramReader::gather_rows_bf16` through 16 KiB `posix_memalign` aligned scratch buffers with page-aligned `(a_off, a_len)`, mirroring `pread_parallel_nocache` (`head_embed_engram_dispatch.mm:321`).

#### BUG-02 — `check_vm_safety_guard` per-slab bypass (`512 MiB` dummy instead of `11.4 GiB` real slab) + fail-open on Mach error
- **Location:** `omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm:643-646,659,691,752`
- **Precondition violated:** `ResidencyAndMemoryBudget.lean` `promotePreflightSafe` & proven counterexample `promote_perslab_512mib_bypass_bug`.
- **Trigger & Impact:**
  1. Line `752` calls `check_vm_safety_guard(slab_est > (256ULL << 20) ? (512ULL << 20) : 0ULL, "per-slab", err_out)` instead of passing real `slab_est` (~`11.4 GiB`). That skips the `next_alloc_bytes > 4 GiB` `projected_pressure <= 480 GiB` check and only checks `free_bytes >= 24 GiB` instead of `free_bytes >= 24 GiB + 11.4 GiB = 35.4 GiB`. If `free = 25 GiB`, allocating the next slab drives free RAM to `13.6 GiB < 24 GiB` (watchdog thrash zone).
  2. Lines `643-645` return `true` (fail-open) if `host_statistics64` fails.
  3. Line `691` skips `disk_engram[ti]` in `estimated_new_ram_bytes` if `disk_engram_specs[ti].valid && !disk_engram[ti].is_open()`, underestimating preflight allocation by ~`80 GiB`.
- **Fix:** Pass actual `slab_est` at line `752`; fail-closed (`return false`) when `host_statistics64 != KERN_SUCCESS`; include `disk_engram_specs[ti].valid` tables unconditionally in `estimated_new_ram_bytes` (or re-run preflight right after `prepare_streaming_from_disk`).

#### BUG-03 — `p5_key_ptr` lacks `page_idx`, `phys_page`, `slab_id`, and `idx_slab_shift` bounds checks
- **Location:** `omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal:152-170`
- **Precondition violated:** `StatePoolBounds.lean` `pageTableIndex_in_bounds` (`lp < 16384`), `multiSlab_in_bounds` (`slabId < 4`), `slabShift_32_invalid`.
- **Trigger & Impact:** In `kPaged` mode, if `pos >= 2,097,152` (or `pos < 0`), `page_idx >= kMaxPagesPerSeq` reads OOB from `page_table`. If `pt[pt_off] == -1` (unallocated page sentinel) or `>= sp->n_idx_pages_cap`, `uint(-1) = 0xFFFFFFFFu` produces an out-of-bounds `slab_id` into `sp->idx_page_slab_ptrs[slab_id]` (wild GPU dereference / fault). By contrast, `p2_decode_attn_bk64.metal:134` guards `lpage < kMaxPagesPerSeq && phys >= 0 && phys < n_kv_pages_cap`.
- **Fix:** Return `nullptr` (and handle in callers) whenever `pos < 0`, `page_idx >= kMaxPagesPerSeq`, `kv_src_idx >= kNumKvSrcLayers`, `slot_id >= kMaxBatch`, `phys_page < 0`, `uint(phys_page) >= sp->n_idx_pages_cap`, `sp->idx_slab_shift >= 32u`, or `slab_id >= 4u`.

#### BUG-04 — `p5_index_select_rows_bf16_512` unchecked `reg_keys[32]` thread-local stack overflow for `n_blks > 2048`
- **Location:** `omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal:1883,1900-1905`
- **Precondition violated:** `CodecAndMaskSoundness.lean` `p5Select512Cnt_fits_reg32` (`n_blks ≤ 2048`) & counterexample `p5Select512_overflows_above_2048`.
- **Trigger & Impact:** No runtime guard ensures `prm.n_blks <= kCandTopKBlocks (2048)`. If `n_blks = 2049`, `n = 16392` and `cnt = 33 > 32` for `tid = 511`, causing a thread-local buffer overflow into stack/registers on `reg_keys[32]`.
- **Fix:** Add `if (prm.n_blks > kCandTopKBlocks) return;` (and validate `a.n_blks <= kCandTopKBlocks` in `encode_post_candidate`).

#### BUG-05 — `p8_csort_scatter` and `p8_csort_scan_scatter_32tg_u16` lack `uint(e) < P.num_experts` guard (+ `NaN` logits cascade)
- **Location:** `omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal:981-982,1136-1137,1268`
- **Precondition violated:** `CodecAndMaskSoundness.lean` `moe_routing_index_in_bounds` (expert ID `< 384`).
- **Trigger & Impact:** Both histogram kernels guard `e < num_experts`, but neither scatter kernel checks `uint(e) < P.num_experts` before indexing `expert_cursors[uint(e)]` / `my_cursors[uint(e)]`. Combined with `p8_gate_fp32_topk:981-982`, if a row's logits are all `NaN`, `best_i` stays `0x7FFFFFFF`, causing an immediate wild read at `tg_scores[0x7FFFFFFF]` and propagating `0x7FFFFFFF` into `csort_scatter` (wild atomic write). Also `p8_csort_prefix_scan_and_tiles:1106` and `p8_csort_scan_scatter_32tg_u16:1247` silently drop tiles when `dst >= P.max_tiles` while leaving `tile_count[0]` unclamped.
- **Fix:** Clamp/guard `gi` in `p8_gate_fp32_topk` (default to `0` if `best_i == 0x7FFFFFFF`); guard `if (uint(e) >= P.num_experts) return;` in both scatter kernels; clamp `tile_count[0]` to `P.max_tiles` or flag overflow.

#### BUG-06 — `v41_p1_prefill_gather_seq_kv` & `v41_p1_prefill_append_pages` missing bounds guards
- **Location:** `omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal:1006-1015,1052,1071-1076`; `runtime/v41_integrated_model_exec.mm:2506`
- **Precondition violated:** `StatePoolBounds.lean` `pageTableIndex_in_bounds` & `multiSlab_in_bounds`.
- **Trigger & Impact:**
  - `v41_p1_prefill_gather_seq_kv` omits checks for `a.slot_id >= kMaxBatch`, `lpage >= kMaxPagesPerSeq`, `a.kv_src_idx >= kNumKvSrcLayers`, `a.slab_shift >= 32u`, `slab_id >= 16u`, and `a.prior_rows > a.start_pos` (unsigned underflow on line `1052`).
  - `v41_p1_prefill_append_pages` checks `slot` and `lpage` (line `1006`) and `phys` (line `1010`), but omits `a.kv_src_idx >= kNumKvSrcLayers`, `a.slab_shift >= 32u`, and `slab_id >= (a.row_bytes == 68u ? 4u : 16u)` (`ap3.slabs[4..15]` are zeroed `0ULL` at `v41_integrated_model_exec.mm:2506`).
- **Fix:** Add explicit guards for all array indices and `slab_shift < 32u`, plus `prior_rows <= start_pos`.

### MEDIUM

#### BUG-07 — `state_pool.mm` unchecked `kv_slab_shift`/`idx_slab_shift >= 32` UB, unrollbackable `fork_slot_cow`, and `set_page_table_entry` refcount footgun
- **Location:** `omlx/native/deepseek_v41_metal41/statepool/state_pool.mm:220,251,538,599,641,650,658`
- **Trigger & Impact:**
  1. Lines `220, 251`: `(1u << cfg.kv_slab_shift)` / `(1u << cfg.idx_slab_shift)` is C++20 UB if `>= 32`.
  2. Lines `599-658`: `fork_slot_cow` calls `reset_slot(dst_slot)` and mutates `slot_pos`, `engram_hist`, `win_ring`, `partial_kv`/`partial_gate`, and retains earlier `src` layers' pages before checking `num_pages > kMaxPagesPerSeq` (line `641`) or running `ensure_writable_page` (line `658`). Any failure leaves `dst_slot` half-populated and leaks retained page references. Also `seq_len > INT32_MAX` wraps `pos` negative at line `599`.
  3. Line `538`: `set_page_table_entry` releases the old entry without retaining the new `phys_page`, so assigning the same `phys_page` to two entries without manual `retain_kv_page` causes a double-free on `reset_slot`.
- **Fix:** Reject `slab_shift >= 32u` in `init_with_device`; validate `seq_len` and page availability before mutating `dst_slot` (or call `reset_slot(dst_slot)` on failure rollback); document or enforce ownership transfer in `set_page_table_entry`.

#### BUG-08 — `p8_float_to_fp8_e4m3fn` strips `-0.0f` sign bit (inconsistent with `p1_barriers_common.metal` & missed by `R6`)
- **Location:** `omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal:59,67-68,1594` (contrast `p1_barriers_common.metal:316-326`)
- **Trigger & Impact:** `if (q == 0.0f) return uint8_t(0u);` and `(sc_v < 0.0f) ? 0x80u : 0u` map `-0.0f` to `0x00` instead of `0x80`, diverging from `v41_f32_to_fp8_e4m3fn` (`p1_barriers_common.metal:317,326`). `audit_real_code.py` `R6_NEGZERO_AND_NEGNAN_EXACT` only scans `p1_barriers_common.metal`, so this went undetected.
- **Note:** `p6_csa2_w0p2v3.metal:96` also uses `sign(x)` (`-0.0f -> +0.0f`) intentionally per its BF16 parity comment; verify against canonical Python reference whether `p8_multiseq_write_winring` (`line 1594`) should preserve `0x80` like `p1_barriers_common.metal:514`.
- **Fix:** Use `as_type<uint>(a) & 0x80000000u` in `p8_float_to_fp8_e4m3fn` if raw bit-exact `-0.0f` parity with `p1_barriers_common.metal` is required, and extend `R6` to scan all `.metal` shaders.

#### BUG-09 — `v41_integrated_model_exec.mm` missing `MultiSeqMeta` / `forward_step` validation & no rollback of pre-CB state mutations
- **Location:** `omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm:1727,1768,1818,1962,1986,1998,2669`
- **Trigger & Impact:**
  1. `has_multiseq_meta = true` skips validation of `slot_id[s] < kMaxBatch`, `seq_start_pos[s] >= 0`, `seq_len[s] > 0` (if `0`, line `1818` underflows to `0xFFFFFFFF`), and `seq_offset[s] + seq_len[s] <= M`.
  2. Lines `1727` (decode `slot_pos[sl] += 1`) and `1962, 1986` (host `engram_hist` mutation) run before page allocation, scratch resize, and CB completion, with no rollback if `ensure_writable_page`, `ensure_forward_scratch`, `DiskStreamEngramReader`, or GPU wait fails.
  3. Lines `2669-2686` (prefill P5 ring layout) do not check `roff + align_up_u64(k_cnt, 64ULL) <= sc.idx_prefill_ring.length` (unlike decode at line `2593`). Currently safe (`~112.1 MiB ≤ 128 MiB` for `s_tile_cap = 256`), but unguarded against future cap increases.
  4. Line `1998`: `engram_table_rows(ti) - 1u` underflows if `0`.
- **Fix:** Validate all `MultiSeqMeta` fields up front; snapshot/restore `slot_pos` & `engram_hist` on error (or commit after CB succeeds); add the same ring capacity check on prefill P5 as decode line `2593`.

#### BUG-10 — `p8_multiseq_swa128_winring` stack buffer `scores[kWinSize]` unguarded & `p8_multiseq_compressor_r2` missing `kv_src_idx`/`start_pos` guards
- **Location:** `omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal:1351,1427,1431,1524`
- **Trigger & Impact:**
  1. Line `1524`: `float scores[kWinSize];` overflows thread-local storage if caller passes `P.window_size > 128`.
  2. Line `1427`: `use_statepool_layout` indexes `kv_src_idx` without checking `< kNumRatio2SrcLayers (3)` (and `slot < kMaxBatch`).
  3. Line `1431`: negative `seq_start_pos[s]` casts to odd `uint`, spuriously reading `partial_kv`.
  4. Line `1351`: `s_acc % s_mod` has no `head_mods[h] != 0` guard.
- **Fix:** Guard `window_size <= kWinSize`, `kv_src_idx < kNumRatio2SrcLayers`, `seq_start_pos[s] >= 0`, `slot < kMaxBatch`, `head_mods[h] > 0`.

#### BUG-11 — `residency_arena.mm` destructive re-registration order & `transition_to_hybrid_ssd` overwrite check
- **Location:** `omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm:392-407,548-660,800`
- **Trigger & Impact:**
  1. `register_slab_buffers` (`392-393`) detaches & destroys the prior slot before `newResidencySetWithDescriptor` (`407`) succeeds; failure permanently loses the old slab.
  2. `transition_to_hybrid_ssd` (`660`) assigns `s.residency_set = rs` on `slots[25..30]` without asserting `!s.attached` (would leak an attached set on `queue4` if called from an inconsistent state).
  3. `evaluate_kv_pressure` (`800`) reads `unmap_before_grow_state` outside the lock, creating a minor TOCTOU window where a concurrent transition can cause `transition_to_*` to return `true` as a no-op.
- **Fix:** Create and commit the new `MTLResidencySet` before detaching the old slot in `register_slab_buffers`; check `!s.attached` before overwriting in `transition_to_hybrid_ssd`; hold lock or return a `TransitionStatus` enum in `evaluate_kv_pressure`.

### LOW / OBSERVATIONAL

- **OBS-01 — `p6_csa2_w0p2v3.metal:50` (`c_e8m0`):** Maps `0x00 -> 0.0f` and `0xFF -> +Inf` (`0x7F800000`), whereas `p5_indexer_w0p1v2.metal` maps `0x00 -> 2^-127` and `0xFF -> NaN` (`0x7FC00000`) per OCP MX E8M0 spec.
- **OBS-02 — `v41_integrated_model_exec.mm:411` (`idx_scores_u16` sizing):** Allocates `cap_m * max(cap_p6p, 16384) * 2` bytes even for prefill (where P5 source uses `idx_prefill_ring`, not `idx_scores_u16`), scaling to `16 GiB` at `M = 8192, P = 1M`.
- **OBS-03 — `v41_integrated_model_exec.mm:2802,2816` (`kP6FlagHasRopePosOverride`):** Sets `p6a.rope_pos_override` without setting `kP6FlagHasRopePosOverride` in `p6p.flags`; exact for contiguous sequences (`sp + qi`), but would silently ignore non-contiguous M-RoPE overrides.
- **OBS-04 — `v41_integrated_model_exec.mm:515,523,987,990` & `moe/moe_c4_b2_pack.cpp:25`:** Host packing calls for SplitZip-12b and B2 MoE use up to `36` threads (vs `16`-thread watchdog cap on ECF4 streaming packer).
- **OBS-05 — `v41_integrated_model_exec.mm:950` (`load_layer_weights` C4 base):** If `max_sc - min_sc <= 15` but `min_sc < 2` or `min_sc > 237`, `pack_w13_c4` fails instead of falling back to B2.
- **OBS-06 — `v41_integrated_model_exec.mm:776`:** Missing `nil` check on `alloc_shared_untracked(dev, 4096u)` placeholder buffer in `promote_engram_tables_to_ram_ecf4`.
- **OBS-07 — `codecs/head_embed_engram_dispatch.mm:819-838` (`populate_table_ptrs`):** Only populates `slabs[0]` into `ModelGlobalWeightPtrs`; safe today because `v41_integrated_model_exec.mm` uses `populate_multislab_desc`, but a footgun for any future caller of `encode_p7_engram_gather_mtl4` on multi-slab tables.
- **OBS-08 — `moe/moe_c4_b2_pack.cpp:64,87,634`:** `uint32_t` narrowing of `total_esc` in `build_b2_csr_blob` (safe for 40L scales, `< 2^26`) and missing `hdr->magic` / `row_off` bounds check in `unpack_w13_b2` for untrusted blobs.
- **OBS-09 — `p5_indexer_w0p1v2.metal:538`:** `p5_prefill_pass1_tau` indexes `ms_meta->seq_id[g_q]` without checking `g_q < kMaxPrefillChunk (8192)`.
