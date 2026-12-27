# Apple M5 Ultra Silicon Verification, Race-Bisect & AGX3 Audit

- **Worktree:** `/Users/omlx/dsp41-dspine/worktrees-v3/v3-integrated-lossless`
- **Production tree status:** Zero files modified under `omlx/`, `v41_metal41_abi.h`, or `*LOCKED*.md`. All new/updated files live strictly inside `formal/silicon/` (plus scratch probes under `/tmp/v41_bisect/`).
- **Hardware safety:** Every live GPU test stayed strictly on synthetic 4-layer (`~1.5 GiB`) or real `max_layers=4` (`32,166,419,560 B` / `29.96 GiB` resident, `~391-426 GiB` free), wrapped in `/Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh v41-silicon-audit -- ...`, with `eng.close()`, `rt.close()`, and `mx.set_wired_limit(0)` cleanup.

---

## 1. Root Cause of the Live Prefill Race (`[4L_r1_post_fp8woa] spread=6.2440e-02 bad=[12, 15]`)

### Verdict (100% Proven, Bit-Exact)
The original hypothesis that the bug was specific to `fp8woa`, `k_p4_woa_*`, or `post_cand` (`p5_postcand_score_direct_nax`) is **false**.

The exact root cause is a **missing `threadgroup_barrier(mem_flags::mem_threadgroup)` WAR (Write-After-Read) race on `tg_red[0]` inside `v41_p1_attn_mid_norm_rope_pack`** at:

- **`omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal:459-481`**

```metal
458:    if (tid == 0u) tg_red[0] = rsqrt(q_tot / float(kQLoraRank) + a.norm_eps);
459:    threadgroup_barrier(mem_flags::mem_threadgroup);
460:    const float q_inv = tg_red[0];          // <--- read by sg=0..7
461:                                            // <--- MISSING threadgroup_barrier(mem_flags::mem_threadgroup)!
462:    // 40 groups of 32 (8 simdgroups x 5 groups each)
463:    for (uint g = sg; g < kQLoraRank / 32u; g += 8u) {
...         qr_out[idx] = bfloat(float(qa[idx]) * q_inv * float(q_nw[idx]));
...         qr_aq[idx]  = ...;
473:    }
474:    // 2. kv_norm (512 = 2 * 256)
...
480:    kv_sq = simd_sum(kv_sq);
481:    if (lane == 0u) tg_red[sg] = kv_sq;     // <--- sg=0 overwrites tg_red[0] with kv_sq!
```

Confirmed in compiled Metal AIR (`p1.air`):

```llvm
811: tail call void @air.wg.barrier(i32 2, i32 5, i32 1)
812: %84 = load float, float addrspace(3)* @tg_red[0], align 4
...  (NO barrier!)
908: store float %154, float addrspace(3)* %167, align 4  ; tg_red[sg] = kv_sq
```

When `sg=0` finishes its 5 `q_norm` groups and executes line 481 before one or more delayed simdgroups (`sg in 1..7`) execute line 460's load of `tg_red[0]`, those delayed simdgroups normalize their 160 columns (`5 groups × 32 lanes`) using **`kv_sq` of `sg=0`** instead of `q_inv`. Downstream `act_quant -> wq_b -> p6_attn` softmax and `final_hc_pre_rmsnorm` bound the explosion down to the `1.5e-2 .. 6.3e-2` output logit/hidden-state spread seen in `task-3525` (`6.2440e-02`, `bad=[12, 15]`), with quantized ~2× `rel_l2` steps matching 1/2/3/4 delayed simdgroups (`ndiff = 160, 320, 480, 640`).

### Single-Variable A/B Isolation Table

| Stage / Probe | Config / Variant | Result | What It Proved |
|---|---|---|---|
| `task-3525.log` | `4L_r1_post_fp8woa` (`B=32, L=128`) | `spread=6.2440e-02 bad=[12, 15]` (`2/320`) | Initial failure (`1L/2L/3L/4L bf16woa` were `0/320`) |
| `ab_prefill_race.py` (`task-41`) | `4L_r1_post_bf16woa` (`24 ch`) | `1/768` (`spread=5.4049e-02 bad=[30]`) | Eliminated `fp8woa`-only |
| `catch_4l_race.py` (`task-103`) | `4L_r1_nopost_fp8_s1` (`160 ch`) | `4/5120` (incl. `ch=47 bad=[27, 29]`) | Eliminated `post_cand` (`p5_postcand_score_direct_nax`) |
| `catch_fast.py` (`task-147`) | `4L_SWA_fp8` (logits, `109/160 ch`) | `6/3488` (`max_diff=2.76e-2..6.29e-2`, ~2× quantized `rel_l2`) | Eliminated P5 Indexer, P7 Engram, P8 Compressor, `p1` comp/idx glue |
| `bisect_swa.py` (`task-161`) | 6× `1L_SWA` configs (`120 ch` each) | `0/18,240` | Much lower rate at 1L (4× fewer `p1_mid` launches & cacheline pressure) |
| `bisect_4l_swa.py` (`task-174`) | `4L_SWA_fp8_skip` / `4L_SWA_bf16_skip` (`M=4096`) | `3/3840` / `4/3840` (`n_tiles64=80/80`) | Eliminated P7 LM Head and `wo_a` FP8 vs BF16 |
| `bisect_4l_swa.py` (`task-174`) | `2L_SWA_fp8_skip`, `4L_SWA_fp8_B16` (`M=2048`) | `0/3840`, `0/1920` | Confirmed strong `M=4096` / depth sensitivity |
| `stress_4l_swa.mm` (initial, no `MTLResidencySet`) | `120 reps` | `avg_ms=11.7`, `nz=0/163840` | Caught false-negative: standalone `stress_*` binaries lacked `addResidencySet:` |
| `stress_4l_swa.mm` (with `MTLResidencySet`) | `extra_bar=0` / `extra_bar=1` (`5`/`3` reps) | `avg_ms=1677/1543`, reproduced divergence | Note: initial `stress_4l_swa` omitted MoE buckets 0..3; fixed in `pinpoint_4l` (`task-322`: `rep=0 s=23`, `1/32` bad, `ec` all multiples of 32) |
| `trace_first_div.mm` (`task-329, 333, 354, 373`) | Full 4L × 27-stage FNV1a-64bit tracer, unpatched `p1.metallib` | **`9/31` reps hit (`29.0%`)**, all first-diverging at `st=9(mid_qrn)` (`st=11(mid_winpk)` clean) | Pinpointed `v41_p1_attn_mid_norm_rope_pack` (`task-373 rep=1` propagated `l=2 tok=18 s=23` to `b_final bad_seqs=1/32`) |
| `repro_p1_mid.mm` | Standalone `p1_mid` only (`M=4096`, CPU-filled `b_qr`) | `0/500` | Needed GPU-dirty `b_qr` cachelines from `p4_dense` to trigger SG skew |
| `repro_p4_p1.mm` (`task-411`) | 2-kernel `p4_dense -> dev_bar -> p1_mid` | `3/200` (`bar_mode=0`), `3/400` (`bar_mode=1`, `MTLStageAll`) | `qr_eq=1` (`bad_qr=0`), `ndiff=160/320/640`, `r≈5404` even with `MTLStageAll` |
| `repro_p4_p1_math.mm` | Exact `sgk[0]` verification | **`sgk[0] = 1333.1211`**, **`12/12` bf16 outputs match `bfloat(qr[c] * sgk[0])` bit-for-bit** | Mathematical smoking gun proving `tg_red[0]` was overwritten by `sg=0` at line 481 |
| `repro_p4_p1` vs `repro_p4_p1_fixed` (`task-440`) | Unpatched vs **single-line barrier fix** (`1000 reps` × `bar_mode=0,1`) | **Unpatched `10/2000` (`3+7`) -> Patched `0/2000` (`0+0`)** | `p = 4.5e-5`; `rep=943 m=2962` showed non-contiguous `sg_cnt=[0,0,160,0,160,0,160,0]` |
| `trace_first_div_fixed` (`task-459`) | Full 4L × 27-stage tracer with `p1_fixed.metallib` | **`0/60` (`0.0%`) vs `9/31` (`29.0%`) unpatched** | `p = (1 - 0.29)^60 = 1.2e-9` |

*(Honest forensic note: in `task-329 rep=1` and `task-333 rep=8`, before `memset` poisoning was added to `trace_first_div.mm`, `l=0 st=1(mhc_a_x)` diverged at the same row as the preceding rep's `l=1 st=9(mid_qrn)` (`row=807`, `row=3896`). That never recurred once buffers/hashes were poisoned (`task-354`: `3/3` hits at `l=3 st=9`) nor under `p1_fixed.metallib` (`task-459`: `0/60`).)*

### Recommended Production Fixes
1. **Primary (required):** In `omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal:460`, add `threadgroup_barrier(mem_flags::mem_threadgroup);` immediately after `const float q_inv = tg_red[0];` — and for defense-in-depth, also use separate `threadgroup float tg_kv_red[8];` (or `tg_q_inv`) so `q_norm` and `kv_norm` never alias `tg_red[0]`.
2. **Latent secondary bug found in audit:** `omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal:897-909` (`p8_gate_fp32_topk`, `kGateScoreSoftmax` branch) has the exact same missing-barrier WAR race on `sg_red[0..3]` between reading `rmax` (line 901) and writing `ssum` (line 909). DeepSeek-V4.1 uses `sqrtsoftplus`, so this is latent today, but should add `threadgroup_barrier(mem_flags::mem_threadgroup);` after line 901.
3. **Note on existing standalone `/tmp/v41_bisect/stress_*.mm` probes:** Earlier `stress_p3/p4/p5_all/p6/p8/poison` binaries did not attach an `MTLResidencySet` to their `MTL4CommandQueue`, so their `0`-hit results were invalid false negatives; `pinpoint_4l.mm` and `trace_first_div.mm` fixed that by committing an `MTLResidencySet` with all allocations.

---

## 2. Live `formal/silicon/verify_silicon_gates.py --anticheat` Verification

### `MTL_SHADER_VALIDATION=1` Blocker (Real 4L)
Running `verify_silicon_gates.py --anticheat` with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (both default and with `MTL_SHADER_VALIDATION_THREADGROUP_MEMORY=0`) aborts (`exit 134`, `Abort trap: 6`) on real 4L at Gate S1a (`task-240`, `task-252`):

```text
-[MTL4DebugComputeCommandEncoder _validateComputeFunctionArguments:]:4119: failed assertion
`Compute Function(v41_p2_bk16_hg4_swa): total used threadgroupMemoryLength(35348) must be <= 32768.'
```

Root cause: `v41_p2_bk16_hg4_swa` (`omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal:422-427`) allocates `17,668 B` of static threadgroup memory (`kv_bf` 16,384 B + `s_tg` 1,024 B + scratch 260 B). Under `MTL_SHADER_VALIDATION=1` on macOS Metal 4.1, the validator reserves `17,680 B` (`align_up(17668, 16)`) of shadow metadata, overflowing the 32,768 B hardware limit (`35,348 > 32,768`).
- **Fix recommendation:** Reduce `kv_bf` / tile size so static TGMem is `<= 16,368 B` (e.g., `BK=8` or register-tiled path), which also directly attacks its `800 B` register spill (worst in the repo).
- Additionally, `DeepSeekV41Metal41Engine` throws `SystemError: nanobind::detail::nb_func_error_except()` in `metal41_engine.py:403` under `MTL_SHADER_VALIDATION=1`; `ext.IntegratedForwardEngine` bypasses that.

### Full Live Run Under `MTL_DEBUG_LAYER=1` (`task-468`, real `max_layers=4`)
Command:
```bash
/Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh v41-silicon-audit -- \
  env MTL_DEBUG_LAYER=1 /Users/omlx/dsp41-dspine/omlx-venv-085/bin/python3 \
  formal/silicon/verify_silicon_gates.py --anticheat
```
Exit code: **`0`** (`0` Metal API Validation errors, `32,166,419,560 B` resident, loaded in `219.18s`):
- **Gate S1a (8-stream zero-contamination oracle, scattered slots):** `PASS`
  - `B=3 (slots [3, 77, 251]) vs 3× B=1`: `max_rel=2.301e-06`, `max_abs=3.886e-05` *(B=2..3 `_bn` vs B=1 `_b1` kernels; not bit-exact)*
  - `B=8 (slots [3, 19, 41, 77, 102, 155, 200, 251]) vs 8× B=8`: **`max_rel=0.000e+00`, `max_abs=0.000e+00`** *(bit-exact)*
- **Gate S1b (`B=256` decode cross-row determinism, 3 reps, median ref):** `PASS`
  - `rep=0, 1, 2`: **`step0_spread=0.000e+00 (nan/inf=0)`, `step1_spread=0.000e+00 (nan/inf=0)`**
- **Gate S1c (Odd-length MultiSeqMeta `[11, 13, 17, 32]` + follow-up decode):** `PASS`
  - Neighbor perturbation `seq[0] (len=11, slot=5)`: `prefill_rel=0.000e+00`, `decode_rel=0.000e+00`
  - Scatter pairs `(5,200)`, `(17,211)`, `(63,222)`, `(129,233)`: all `prefill_rel=0.000e+00`, `decode_rel=0.000e+00`
  - *(Coverage caveat: real 4L checkpoint has `candidate_source_layer=20`, so `is_post_cand` is not hit on real 4L.)*
- **Anti-Cheat S2b (intentional cross-slot swap):** `PASS` (caught loudly: `max_rel_l2=1.126e+00`)
- **Anti-Cheat S2a (intentional OOB Metal write under `MTL_SHADER_VALIDATION=1`):** `PASS` (`Invalid Metal usage: Invalid store in 'device' or 'constant' address space at offset 256, executing compute function: "oob_k"`)

### Loopholes Fixed in `formal/silicon/verify_silicon_gates.py`
1. Wrapped `eng` / `rt` lifetime in `try ... finally: eng.close(); rt.close(); mx.set_wired_limit(0)` so failures never leak wired RAM.
2. Changed Gate S1b (`B=256`) reference from `out0[0:1]` to `np.median(out0, axis=0, keepdims=True)` (prevents masking when row 0 is the bad row).
3. Split and printed exact `B=3 vs B=1` and `B=8 vs B=8` `max_rel`/`max_abs` in Gate S1a and corrected the docstring (previously claimed `0.000e+00` for both while allowing `1e-5`/`1e-6`).
4. Added **Gate S1d (`--prefill-race-chunks N`, plus `--skip-real-4l`)**: synthetic 4L SWA `B=32, L=128, M=4096` (`~1.5 GiB`) prefill cross-row determinism regression guard asserting exact `0.000e+00` spread vs per-chunk median (runs in a clean child process when paired with real 4L to avoid nanobind double-load).
   - **Live smoke test against unpatched production (`task-513`, `--skip-real-4l --prefill-race-chunks 3`, exit `1`):** caught the live bug on chunk 0 (`[S1d] ch=  0 bad=[6] max_spread=3.1250e-02`, `Result: FAIL (bad_rows=1/96, max_spread=3.1250e-02)`). Once `p1_barriers_common.metal:460` is patched and rebuilt, Gate S1d will verify permanent `0.000e+00` determinism.

---

## 3. AGX3 Machine-Code Anti-Cheat (`formal/silicon/verify_silicon_anticheat.py`) & Hot Spill Audit

### Anti-Cheat Receipts (`task-480`, exit `0`, zero GPU buffers allocated)
`formal/silicon/verify_silicon_anticheat.py` compiles scratch `.metal` kernels under `/tmp/v41_agx_anticheat/` through the exact `check_applegpu_nt.py` pipeline (`metal -std=metal4.1 -fmetal-math-mode=safe -Wall -Wextra -Werror` -> `metallib` -> `metal-nm` -> `MTLBinaryArchive` -> `__GPU_METADATA` FlatBuffer decode):

- **`[AC-1 clean_zero_spill]` PASS:** `gpr=5, ureg=4, stack_bytes=0, tgmem_bytes=0, text_bytes=132, gate_rc=0`
- **`[AC-2 tgmem_exact_16k]` PASS:** `gpr=3, ureg=8, stack_bytes=0, tgmem_bytes=16384, text_bytes=144`
- **`[AC-3 forced_spill]` PASS:** `gpr=31, ureg=4, stack_bytes=656, tgmem_bytes=0, text_bytes=1914, note='STACK_SPILL=656B', gate_rc=1`
- **`[AC-4 dyn_array_spill]` PASS:** `gpr=23, ureg=8, stack_bytes=528, tgmem_bytes=0, text_bytes=526, note='STACK_SPILL=528B', gate_rc=1` *(models `p8_multiseq_swa128_winring`'s `float scores[kWinSize];` at `p8_mhc_gate_w0p3v2.metal:1524`)*
- **`[AC-5 p5_indexer_w0p1v2.metal specialization matrix]`:**
  - `db0_pg1_fh1_ms0_va0`: `postcand=240B, p2_blk=432B, p2_noblk=432B, p1_samp=400B, dec_k16=320B, dec_k32=240B`
  - `db1_pg1_fh1_ms0_va0`: `postcand=240B, p2_blk=432B, p2_noblk=432B, p1_samp=400B, dec_k16=320B, dec_k32=256B`
  - `db0_pg1_fh1_ms1_va0`: `postcand=240B, p2_blk=464B, p2_noblk=480B, p1_samp=432B, dec_k16=320B, dec_k32=240B`
  - `db1_pg1_fh1_ms1_va1`: `postcand=240B, p2_blk=448B, p2_noblk=448B, p1_samp=432B, dec_k16=320B, dec_k32=256B`

### Loopholes Found in `formal/silicon/check_applegpu_nt.py`
1. `extract_function_constants_csv` (`check_applegpu_nt.py:262-276`) only lowers a single specialization (`bool:1, uint:1, int:0`), which:
   - Misses worse spills in other specializations (e.g., `p5_prefill_pass2_stream_noblocks` jumps from `448 B` reported to **`480 B`** under `db0_pg1_fh1_ms1_va0`, and `p5_prefill_pass2_stream_blocks` jumps from `448 B` to **`464 B`**).
   - Causes `p8_mhc_k1_decode_b1` and `p8_mhc_k1_sgmm` to lower as **`68 B` dead-code stubs (`GPR=1, uReg=0`)** in `APPLEGPU_NT_REPORT.md:218-219` because `kMhcBd`/`kMhcRm`/`kMhcRmDec` defaulted to `0`.
2. `check_applegpu_nt.py:441` returns `0` even when `22` kernels spill (report-only mode; no `--fail-on-spill` gate).

### Top Hot Spilling Kernels (`22/217` total in `APPLEGPU_NT_REPORT.md`; `0` in P3/P4/P7, `0` > 32 KiB static TGMem)

| Priority | Shader | Kernel | Stack/Spill (B) | GPR | TGMem (B) | Notes / Impact |
|---|---|---|---:|---:|---:|---|
| 1 | `p2_decode_attn_bk64.metal` | `v41_p2_bk16_hg4_swa` | **800** | 126 | 17,668 | Worst spill in repo; stale `(0 spill!)` comment at line 412; blocks `MTL_SHADER_VALIDATION=1` (`35,348 > 32,768 B`) |
| 2 | `p2_decode_attn_bk64.metal` | `v41_p2_nax_h64_bk64` | **656** | 126 | 17,412 | Hot batched decode attention (`B>=4` / multi-head) |
| 3 | `p8_mhc_gate_w0p3v2.metal` | `p8_multiseq_swa128_winring` | **528** | 33 | 0 | Dynamic-index local array `float scores[kWinSize];` at line 1524 |
| 4 | `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_stream_noblocks` | **448 (480 worst)** | 126 | 16,384 | Hot prefill indexer; 480 B under `db0_pg1_fh1_ms1_va0` |
| 5 | `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_stream_blocks` | **448 (464 worst)** | 126 | 16,384 | Hot prefill indexer; 464 B under `db0_pg1_fh1_ms1_va0` |
| 6 | `p5_indexer_w0p1v2.metal` | `p5_prefill_pass1_sample` | **432** | 126 | 16,384 | Prefill indexer threshold sampling |
| 7 | `p2_decode_attn_bk64.metal` | `v41_p2_bk128_vec_sk1` | **368** | 126 | 25,476 | Decode attention BK=128 (near 32 KiB TGMem limit) |
| 8 | `p5_indexer_w0p1v2.metal` | `p5_decode_coalesced_nax_k16` | **320** | 126 | 12,800 | Hot decode indexer (k16) |
| 9 | `p6_csa2_w0p2v3.metal` | `64h_packed_straddle_{bf16,epi_bf16}` | **272 / 240** | 126 | 10,768 | Prefill CSA2 straddle path (plus 4 other `p6_*` variants at 192-208 B) |
| 10 | `p5_indexer_w0p1v2.metal` | `p5_decode_coalesced_nax_k32` | **256** | 126 | 8,704 | Hot decode indexer (k32) |
| 11 | `p5_indexer_w0p1v2.metal` | `p5_postcand_score_direct_nax` | **240** | 126 | 8,704 | Post-candidate indexer scoring |
| 12 | `p2_decode_attn_bk64.metal` | `v41_p2_a1_bk64_8sg_sk1` | **224** | 126 | 12,932 | Decode attention variant (`v41_p2_reg_alu_sk` is `0 B` spill) |
| 13 | `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p2_bq32_{blocks,noblocks}` / `p1_bq32` | **192 / 176 / 128** | 126 | 16,384 | Decode shared-KV indexer |
| 14 | `p1_barriers_common.metal` | `v41_p1_bf16_linear_nax`, `v41_p1_wo_a_bf16_nax_aq` | **48 / 48** | 36 / 40 | 12,288 | Minor spill in BF16 fallback NAX helpers |
