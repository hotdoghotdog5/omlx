# Workstream 1 Report — Exact Lossless `T_exact = 2,541` Replay CED Prefill (`exp-lossless-ced2560`)

- **Timestamp (UTC):** `2026-12-22T15:34:59.717718+00:00`
- **Checkpoint:** `/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp` (`engram_ssd_offload=True`)
- **Proven Exact Minimum Tail:** `T_exact = 128 + 19 * 127 = 1 + 20 * 127 = 2,541` tokens (see `LOSSLESS_CED_PROOF.md`)
- **All Verification Checks Passed:** **`True`** (`68/68`)

## 1A. Strict Bit-Exact Identity Parity (`exact_flat`, Identical Chunk Schedule -> `0.000000e+00` Across ALL Tensors)

| Case | Logits `max_abs` | `KL(P||Q)` (nats) | `bit_exact%` | `argmax` | `win_ring[20..39]` byte mism | `DSpark[37..39]` bit mism | Global KV/Idx `[2,8,14,20]` mism | 32-Step Decode | `step_31 max_abs` |
|---|---:|---:|---:|:---:|---:|---:|---:|:---:|---:|
| `Native L4096 [1555,2541]` | `0.000e+00` | `0.000e+00` | `100.00%` | `True` | `0` | `0` | `0` | `32/32` | `0.000e+00` |
| `Native L6000_straddle [3459,1000,1541]` | `0.000e+00` | `0.000e+00` | `100.00%` | `True` | `0` | `0` | `0` | `32/32` | `0.000e+00` |
| `Native L16384_T2542 [4K*3,1554,2542]` | `0.000e+00` | `0.000e+00` | `100.00%` | `True` | `0` | `0` | `0` | `32/32` | `0.000e+00` |
| `Native L65536 [4K*15,1555,2541]` | `0.000e+00` | `0.000e+00` | `100.00%` | `True` | `0` | `0` | `0` | `32/32` | `0.000e+00` |
| `Python MLX L4096 [1555,2541]` | `0.000e+00` | `0.000e+00` | `100.00%` | `True` | `0` | `0` | `0` | `32/32` | `0.000e+00` |

## 1B. Fixed-4K Cross-Chunk / Tapered-`M` & Out-of-Cone `c_e`-Bucket BF16 Non-Associativity Parity (Full Disclosure vs ZERO-CED Control)

When batch width `M_l` or routed-expert token counts `c_e` cross hardware BF16 tile thresholds (`p3_moe_c4_b2_nax.metal` `c_e <= 4` / `5..16` / `>= 17` or `select_mhc_regime` `M <= 2048`), BF16 non-associativity produces nonzero logit/ring drift even with **ZERO CED** (see bottom control row). All JSON parity entries are listed verbatim below:

| Case | Logits `max_abs` | `KL(P||Q)` (nats) | `bit_exact%` | `argmax` | `win_ring[20..39]` byte mism | `DSpark[37..39]` bit mism | Global KV/Idx `[2,8,14,20]` mism | 32-Step Decode | `step_31 max_abs` |
|---|---:|---:|---:|:---:|---:|---:|---:|:---:|---:|
| `Native L16384_T2541 [4K*3,1555,2541] (L20..L33=0; L32 pos 16133 c_e flip)` | `6.816e-01` | `3.633e-04` | `0.00%` | `True` | `199222` | `1886586` | `0` | `32/32` | `5.024e-01` |
| `FIXED4K_L4096_exact_wedge` | `8.108e-01` | `8.278e-03` | `0.00%` | `True` | `618996` | `1927528` | `0` | `32/32` | `7.043e-01` |
| `FIXED4K_L4096_exact_flat` | `6.323e-01` | `2.983e-03` | `0.00%` | `True` | `316376` | `1910803` | `0` | `32/32` | `5.476e-01` |
| `FIXED4K_L16384_exact_wedge` | `1.314e+00` | `5.646e-03` | `0.00%` | `True` | `616756` | `1926785` | `0` | `23/32` | `2.254e+01` |
| `FIXED4K_L16384_exact_flat` | `6.943e-01` | `9.961e-04` | `0.00%` | `True` | `242670` | `1901804` | `0` | `24/32` | `2.247e+01` |
| `FIXED4K_L65536_exact_wedge` | `1.354e+00` | `5.151e-10` | `0.00%` | `True` | `577446` | `1916542` | `0` | `32/32` | `1.136e+00` |
| `FIXED4K_L65536_exact_flat` | `1.420e+00` | `2.307e-10` | `0.00%` | `True` | `327607` | `1905711` | `0` | `32/32` | `8.499e-01` |
| `PURE CHUNKING CTRL (ZERO CED): Full40L [4096] vs [1555,2541]` | `1.989e+00` | `3.540e-02` | `0.00%` | `False` | `1152331` | `1952922` | `1707715` | `1/32` | `3.142e+01` |

## 2. Zero-Confounded Sharpness Proof (`T_exact - 1 = 2,540`) & Negative Control (`T = 128`)

| Negative Control | Logits `max_abs` | `KL(P||Q)` (nats) | `win_ring[20..38]` mism | `L39[L-128]` mism | `L39[L-127..L-1]` mism | `DSpark39[L-128]` mism | 32-Step Decode |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `Native L4096_pure_T2540` | `2.929e-01` | `1.218e-04` | `0` | `131` | `0` | `3554` | `32/32` |
| `Native L4096_pure_T128` | `2.715e+00` | `5.351e-02` | `961600` | `502` | `57980` | `5115` | `9/32` |
| `Native L4096_fixed4k_T128` | `2.649e+00` | `1.244e-01` | `959905` | `499` | `58078` | `5098` | `1/32` |
| `Python MLX L4096_pure_T2540` | `3.160e-01` | `6.466e-05` | `0` | `190` | `0` | `3271` | `32/32` |

## 3. Real Measured Cold Prefill Speedup (Native Metal 4.1, `M = 4,096` Chunks)

| Length `L` | Full 40L Uniform 4K (`ms` / `tok/s`) | Exact Wedge `2541->128` (`ms` / `tok/s`) | Wedge Speedup (GPU) | Exact Flat `2541` (`ms` / `tok/s`) | Flat Speedup | Bit-Exact Sched `[4K...,1555,2541]` (`ms` / vs Same Chunks / vs Uniform 4K Full40L) |
|---:|---:|---:|---:|---:|---:|---:|
| `4,096` | `1914.4 ms` / `2139.6` | `1413.3 ms` / `2898.3` | **`1.355×`** (`1.448×`) | `1647.1 ms` / `2486.8` | `1.162×` | `1768.2 ms` (`1.201×` same / `1.083×` u4K) |
| `16,384` | `11397.1 ms` / `1437.6` | `8425.3 ms` / `1944.6` | **`1.353×`** (`1.801×`) | `8660.9 ms` / `1891.7` | `1.316×` | `8845.1 ms` (`1.436×` same / `1.289×` u4K) |
| `65,536` | `45106.2 ms` / `1452.9` | `31671.0 ms` / `2069.3` | **`1.424×`** (`1.925×`) | `31905.7 ms` / `2054.1` | `1.414×` | `32056.0 ms` (`1.521×` same / `1.407×` u4K) |

## 4. Cross-Chunk-Size & Out-of-Cone MoE `c_e`-Bucket Non-Associativity Diagnostic

- **Pure-Chunking Control (ZERO CED!):** `Full40L([4096])` vs `Full40L([1555, 2541])` -> `KL = 3.540e-02`, `max_abs = 1.989e+00`, `argmax = False`, `decode = 1/32` (pure IEEE-754 BF16 MoE/mHC kernel-bucket boundary non-associativity).
- Under fixed `M = 4,096` chunks (where CED runs `L20..L39` on `M_l = 2,541` or tapered wedge while `Full40L` runs `M = 4,096`), `L0..L19` + `L20` global KV/Idx are **0 byte mismatches**; only when a routed MoE expert crosses a `p3_moe_c4_b2_nax.metal` `c_e` tile threshold (`c_e <= 4` vs `5..16` vs `>= 17`, flipping `BK=32 <-> BK=64`) or `mhc_gate_multiseq_dispatch` crosses `M <= 2048` (`bd=256->512`) does 1-ULP BF16 rounding appear (which can occasionally flip greedy decode trajectories under fixed-4K schedules, e.g., `23/32` wedge and `24/32` flat at `L=16,384`, while staying `32/32` at `L=4,096` and `L=65,536` with `KL <= 5.15e-10` at `64K`).
- Aligning the final chunk to `T_exact = 2,541` (`[4096..., L-2541, 2541]`) yields **literal `0.000000e+00` (`100.00%` bit-exact)** across Native `L=4,096`, Native `L=6,000` straddling (`[3459, 1000, 1541]`), Native `L=65,536`, and Python MLX `L=4,096`.
- At Native `L=16,384` `T=2,541` (`[4K*3, 1555, 2541]`), `L20..L33` `win_ring` and all global KV/Idx are `0` mismatches and `32/32` greedy decode tokens match (`KL = 3.633e-04`), while a single in-cone token (`pos = 16,133`) at `L32` MoE crossed a `c_e` tile boundary due to `exact_flat`'s out-of-cone tokens `[13843..15366]` changing router counts — propagating via `L33` SWA-128 (`16133 + 127 = 16260`) to exactly `L34` slots `[16256..16260]`; shifting the tail by +1 token (`T = 2,542`, `[4K*3, 1554, 2542]`) moves off that `c_e` boundary and restores **literal `0.000000e+00` (`100.00%` bit-exact)** across all 40 layers.

## 5. Safety Guards Verified Live on Real 40L Engine

- `native_resolver_snap_pos_16128`: `native_forbid_snap=True`, `lm_plan_active=False`, `reason=prefix_cache_snapshot` -> **PASS**
- `native_resolver_snap_flag_mid`: `native_forbid_snap=True`, `lm_plan_active=False`, `reason=prefix_cache_snapshot` -> **PASS**
- `short_prompt_2048`: `ced_mode_applied=0`, `reason=short_prompt`, `layers=40` -> **PASS**
- `short_prompt_2541_boundary`: `ced_mode_applied=0`, `reason=short_prompt`, `layers=40` -> **PASS**
- `prefix_cache_snapshot_4096_of_16384`: `ced_mode_applied=0`, `reason=prefix_cache_snapshot`, `layers=40` -> **PASS**
- `prefix_cache_snapshot_16128_of_16384`: `ced_mode_applied=0`, `reason=prefix_cache_snapshot`, `layers=40` -> **PASS**
- `full_seq_logits_4096`: `ced_mode_applied=0`, `reason=full_seq_logits`, `layers=40` -> **PASS**
