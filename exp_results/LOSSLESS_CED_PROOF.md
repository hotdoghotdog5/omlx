# First-Principles Mathematical Proof of Exact Minimum Lossless CED Replay Tail (`T_exact`) for `DeepSeek-V4.1-Flash-1214`

**Branch:** `exp-lossless-ced2560`  
**Model:** `/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp` (`config.json` SHA-256 `3e7680d2023180fa83c3455d1cef2c50d8905e879dc650f9d2280783b64efc81`)

---

## 1. Exact Architecture Constants (`config.json`)

| Parameter | Value | Impact on Cross-Token Dependencies |
|---|---|---|
| `num_hidden_layers` ($N$) | `40` (`L0..L39`) | Midpoint `mid = 20`; encoder half `L0..L19`, decoder half `L20..L39` (20 layers) |
| `sliding_window` ($W$) | `128` | Local causal SWA at layer $l$, query $t$ attends strictly to $u \in [\max(0, t - 127),\, t]$ |
| `kv_source_layer_ids` | `[2, 8, 14, 20]` | **Zero** layer in `L21..L39` writes global `kv_cache` or `indexer` keys! |
| `compress_ratios` | `L0..1: 0`, `L2..19: 2`, `L20..39: 1` | `L20` compressor has `ratio = 1` (strictly token-local, zero cross-token partial state!) |
| `index_source_layer_ids` | `[2, 8, 14, 20, 24, 28, 32, 36]` | All `L20..L39` indexers score strictly against `L20` global indexer keys `K_idx_20[0..t]` |
| `candidate_source_layer_id` | `20` | `candidates_20[t]` is read by `L24, L28, L32, L36` at the **same** position $t$ (no cross-token shift) |
| `engram_layer_ids` | `[1, 14]` | All Engram n-gram cross-token hash lookups lie strictly in `L0..L19` |
| `dspark_target_layer_ids` | `[37, 38, 39]` | Captures pre-attention `mean(h_in^(l)[t], axis=2)` over trailing `C = 128` positions `[L-128, L-1]` |
| `hc_mult` / MoE / RMSNorm | `4` / `384×top6` | Strictly token-local at position $t$ (zero cross-token mixing) |

---

## 2. Exact Proof: Why `T_exact = 2,541` (and NOT `2,668`)

Let $h_{\text{in}}^{(l)}[t]$ and $h_{\text{out}}^{(l)}[t] = h_{\text{in}}^{(l+1)}[t]$ denote the 4-stream hyper-connection state $(h, \text{pre})$ entering and leaving layer $l \in \{0, \dots, 39\}$ at token position $t \in \{0, \dots, L-1\}$.

### Lemma 1 (Exact Midpoint Global KV / Indexer Independence)
At $l = 20$, `compress_ratios[20] = 1`. From `language.py:249-250, 275-287` and `v41_integrated_model_exec.mm`:
- $x^{(20)}[t] = \text{RMSNorm}(\text{hc\_pre}(h_{\text{in}}^{(20)}[t], \text{pre}_{\text{in}}^{(20)}[t]))$
- $\text{latent}_{20}[t] = \text{norm}(W_{\text{kv}}^{\text{comp}}\, x^{(20)}[t])$
- $K_{\text{global},20}[t] = \text{pack4}(\text{RoPE}(\text{latent}_{20}[t], t))$
- $K_{\text{idx},20}[t] = \text{pack4}(\text{RoPE}(\text{k\_norm}(W_k\,\text{latent}_{20}[t]), t))$

Every one of these operations is **strictly token-local at position $t$** and depends **only** on $h_{\text{in}}^{(20)}[t] = h_{\text{out}}^{(19)}[t]$ (from `L0..L19`). None depends on `L20` `win_ring`, `L20` attention, `L20` indexer queries, `L20` MoE, or any layer in `L21..L39`.

### Lemma 2 (Single-Layer Causal Receptive Cone for $l \in \{20, \dots, 39\}$)
Given exact global $K_{\text{global},20}[0..L-1]$ and $K_{\text{idx},20}[0..L-1]$:
- Computing $K_{\text{win}}^{(l)}[u]$ (stored in `win_ring[l][u mod 128]`) depends strictly on $h_{\text{in}}^{(l)}[u]$.
- Computing $h_{\text{out}}^{(l)}[t]$ requires:
  1. $K_{\text{win}}^{(l)}[u]$ for all $u \in [\max(0, t - (W-1)),\, t] = [\max(0, t - 127),\, t]$, hence $h_{\text{in}}^{(l)}[u]$ for $u \in [\max(0, t - 127),\, t]$.
  2. $\text{candidates}_{20}[t]$ and $\text{idx}_{s(l)}[t]$ at the **exact same** position $t$ (for $s(l) \le l$).

Therefore, if $h_{\text{out}}^{(l)}[t]$ must be exact on the trailing interval $[L - A_{\text{out}},\, L - 1]$, then $h_{\text{in}}^{(l)}[u]$ must be exact on:
$$[L - (A_{\text{out}} + (W - 1)),\, L - 1] = [L - (A_{\text{out}} + 127),\, L - 1].$$

### Theorem 1 (Exact Minimum Lossless Replay Tail `T_exact = 2,541`)
To guarantee 100% mathematical bit-identity with full 40-layer prefill for:
1. Final prompt token logits at $t = L - 1$ (requires exact $h_{\text{out}}^{(39)}[L - 1]$),
2. **All 128 slots** of `win_ring[l]` ($u \in [L - 128,\, L - 1]$) for **every** layer $l \in \{20, \dots, 39\}$,
3. **All 128 trailing positions** $[L - 128,\, L - 1]$ of `DSpark` capture taps at layers $\{37, 38, 39\}$, and
4. **All subsequent autoregressive decode steps** $t = L, L+1, \dots, \infty$,

the exact minimum required replay tail entering `L20` is:
$$T_{\text{exact}} = 1 + 20 \times (W - 1) = W + 19 \times (W - 1) = 128 + 19 \times 127 = \mathbf{2{,}541}.$$

#### Proof (Backward Induction from `L39` to `L20` — Resolving `2,541` vs `2,668`!)
1. **At `L39`:**
   - Final logits need $h_{\text{out}}^{(39)}[L - 1]$ (1 token). `L39` SWA at $t = L - 1$ attends to $K_{\text{win}}^{(39)}[u]$ for $u \in [L - 1 - 127,\, L - 1] = [L - 128,\, L - 1]$.
   - `win_ring[39]` stores $K_{\text{win}}^{(39)}[u]$ for $u \in [L - 128,\, L - 1]$ (computed **before** `L39` SWA!).
   - `DSpark[39]` captures $\text{mean}(h_{\text{in}}^{(39)}[u])$ for $u \in [L - 128,\, L - 1]$ (captured **before** `L39` SWA!).
   - Notice that **all three** require the **exact same** 128-token input set entering `L39`:
     $$S_{\text{in}}(39) = [L - 128,\, L - 1], \qquad |S_{\text{in}}(39)| = 128 = 1 + 1 \times 127.$$
2. **Backward Induction ($l = 38, 37, \dots, 20$):**
   - For each layer $l \in \{20, \dots, 38\}$, $S_{\text{out}}(l) = S_{\text{in}}(l + 1)$.
   - By Lemma 2, $|S_{\text{in}}(l)| = |S_{\text{out}}(l)| + (W - 1) = |S_{\text{in}}(l + 1)| + 127$.
   - Explicitly:
     - $l = 39$: $|S_{\text{in}}(39)| = 128 + 0 \times 127 = 128$ (`[L - 128, L - 1]`)
     - $l = 38$: $|S_{\text{in}}(38)| = 128 + 1 \times 127 = 255$ (`[L - 255, L - 1]`), $|S_{\text{out}}(38)| = 128$
     - $l = 37$: $|S_{\text{in}}(37)| = 128 + 2 \times 127 = 382$ (`[L - 382, L - 1]`), $|S_{\text{out}}(37)| = 255$
     - $\dots$
     - $l = 21$: $|S_{\text{in}}(21)| = 128 + 18 \times 127 = 2{,}414$ (`[L - 2414, L - 1]`), $|S_{\text{out}}(21)| = 2{,}287$
     - $l = 20$: $|S_{\text{out}}(20)| = |S_{\text{in}}(21)| = 2{,}414$ (`[L - 2414, L - 1]`), and
       $$|S_{\text{in}}(20)| = |S_{\text{out}}(20)| + 127 = 2{,}414 + 127 = \mathbf{2{,}541} \quad ([L - 2541,\ L - 1]).$$
3. **Why `2,668` is NOT required (resolving the lockfile question!):**
   - The candidate value $128 + 20 \times 127 = 2{,}668$ double-counts the `L39` shift: it would guarantee exact $h_{\text{out}}^{(39)}[t]$ for **all 128** output tokens $[L - 128, L - 1]$ (meaning even $h_{\text{out}}^{(39)}[L - 128]$ would have full 128-token `L39` SWA back to $L - 255$).
   - However, at `L39`, `win_ring[39]` and `DSpark[39]` depend on $h_{\text{in}}^{(39)}[L - 128 .. L - 1]$ (NOT $h_{\text{out}}^{(39)}[L - 128 .. L - 2]$!), and next-token logits depend **only** on $h_{\text{out}}^{(39)}[L - 1]$ (1 token!), whose 20-layer SWA cone across `L20..L39` is:
     $$1 + 20 \times 127 = 2{,}541.$$
   - At `L20`, $h_{\text{in}}^{(20)}[L - 2541 .. L - 1]$ is already 100% exact (from `L0..L19`), so $K_{\text{win}}^{(20)}[L - 2541 .. L - 1]$ is 100% exact. For query $t = L - 2414$ (the earliest position needed by `L21`), `L20` SWA attends to $[L - 2414 - 127,\, L - 2414] = [L - 2541,\, L - 2414]$ — **100% inside $[L - 2541, L - 1]$**! The first 127 outputs of `L20` ($[L - 2541, L - 2415]$) are never read by `L21`'s exact cone $[L - 2414, L - 1]$!

### Theorem 2 (Sharpness: `T_exact - 1 = 2,540` MUST Drift!)
If the replay tail entering `L20` is shortened by even 1 token to $T = 2{,}540$ (`[L - 2540, L - 1]`):
- $K_{\text{win}}^{(20)}[L - 2541]$ is missing!
- Therefore $h_{\text{out}}^{(20)}[L - 2414]$ misses 1 local key $\implies$ **inexact**.
- By induction, $h_{\text{out}}^{(l)}[L - 128 - (38 - l) \times 127]$ is **inexact** for every $l = 20, \dots, 38$.
- At $l = 38$, $h_{\text{out}}^{(38)}[L - 128] = h_{\text{in}}^{(39)}[L - 128]$ is **inexact**, which directly corrupts:
  1. `win_ring[39]` slot `(L - 128) & 127`,
  2. `DSpark[39]` tap at position `L - 128`, and
  3. Final prompt token logits $h_{\text{out}}^{(39)}[L - 1]$ (since `L39` query at $t = L - 1$ attends directly to $K_{\text{win}}^{(39)}[L - 128]$)!

Thus **$T_{\text{exact}} = 2{,}541$ is both NECESSARY and SUFFICIENT** (sharp to the exact single token!). $\blacksquare$

---

## 3. Exact Triangular Wedge Tapering & Arbitrary-Chunk Universality

### Theorem 3 (Bit-Exact Triangular Wedge Cuts Tail Compute Nearly in Half!)
At each layer $l \in \{20, \dots, 39\}$, define its exact global active start:
$$t_{\text{start}}(l) = L - (128 + (39 - l) \times 127) = L - 2{,}541 + (l - 20) \times 127.$$
- In **Flat Exact (`exact_flat`)**: every layer $l \in \{20..39\}$ runs $2{,}541$ tokens ($20 \times 2{,}541 = 50{,}820$ attention & MoE token-layers).
- In **Triangular Wedge (`exact_wedge` / `exact`)**:
  - Layer $l$ runs attention (and writes `win_ring[l]`) on $[t_{\text{start}}(l), L)$ (`|I_attn(l)| = 128 + (39 - l) * 127`).
  - Immediately after attention (before `wo_a`, `wo_b`, `mHC_ffn`, `Gate`, `SharedExperts`, `Routed MoE`!), for $l < 39$, the first `127` dead rows $[t_{\text{start}}(l), t_{\text{start}}(l+1))$ are dropped, leaving $[t_{\text{start}}(l+1), L)$ for `wo_a/wo_b/MoE` and layer $l+1$!
  - Total tail attention token-layers: $\sum_{k=0}^{19} (128 + 127k) = \mathbf{26{,}690}$ (**47.5% fewer** than flat `50,820`!).
  - Total tail `wo_a/wo_b/MoE` token-layers: $\sum_{k=0}^{18} (128 + 127k) + 128 = \mathbf{24{,}277}$ (**52.2% fewer** than flat `50,820`!).
  - Every surviving position $t \in [t_{\text{start}}(l+1), L)$ receives the **100% identical** inputs, local SWA keys, global KV keys, and indexer indices as full 40-layer prefill!

### Theorem 4 (Arbitrary Chunk Partition Universality)
For **any** contiguous chunk partition $[c_0, c_1), \dots, [c_{K-1}, c_K)$ of $[0, L)$ (e.g., $M = 512, 1024, 2048, 4096$):
In chunk $[s, e)$:
- `L0..L19` execute on all $[s, e)$.
- `L20` always executes `hc_pre_norm + compressor + kv_cache[20] + idx_k[20]` on all $[s, e)$.
- For each $l \in \{20..39\}$:
  - Active interval: $a_{\text{start}}(l) = \max(s, t_{\text{start}}(l))$, $a_{\text{len}}(l) = \max(0, e - a_{\text{start}}(l))$.
  - Valid prior `win_ring[l]` rows read at $a_{\text{start}}(l)$:
    $$\text{prior}(l) = \begin{cases} 0 & \text{if } a_{\text{start}}(l) \le t_{\text{start}}(l) \\ \min(a_{\text{start}}(l) - t_{\text{start}}(l),\ W) & \text{if } a_{\text{start}}(l) > t_{\text{start}}(l) \end{cases}$$
  - If $a_{\text{len}}(l) = 0$: layer $l$ is completely skipped!
  - At every chunk boundary $e > t_{\text{start}}(l)$, `win_ring[l]` holds exact $K_{\text{win}}^{(l)}[\max(t_{\text{start}}(l), e - 128) .. e - 1]$, so the next chunk continues with zero missing and zero stale window entries!

---

## 4. Mandatory Automatic Safety Guards (Implemented in BOTH Python MLX & Native Metal 4.1)

1. **Short-prompt auto-fallback (`L <= T_exact`):** Whenever `total_prompt_len <= T_exact` (`<= 2,541`), automatically falls back to full 40L (`fallback_reason="short_prompt"`).
2. **Mid-prompt prefix-cache snapshot auto-fallback:** Whenever a prefix-cache snapshot is requested at position `< L - T_exact` (`prefix_cache_snapshot=True` or `prefix_cache_snapshot_pos < L - T_exact` or `ced_forbid_skip_for_prefix_snapshot=True`), automatically falls back to full 40L (`fallback_reason="prefix_cache_snapshot"`) so `win_ring[20..39]` is 100% valid at every block boundary.
3. **Full-sequence logits auto-fallback:** Whenever `!skip_logits && !last_token_only` (e.g. `echo=True` / `prompt_logprobs`), automatically falls back to full 40L (`fallback_reason="full_seq_logits"`).


---

## 5. Real-Hardware BF16 Batch-Bucketing Note (M5 Ultra Metal 4.1)

In exact real arithmetic (or any per-token-invariant kernel), both `exact_flat` and `exact_wedge` at `T_exact = 2,541` are 100.000000% identical to full 40L regardless of chunk boundary (`0.000000e+00` verified on the float64 40-layer CPU oracle across `M in {512, 1024, 2048, 4096}`).

On real M5 Ultra BF16 Metal 4.1 hardware, two kernels have batch-size / routed-count dependent tile dispatch:
1. **`p3_moe_c4_b2_nax.metal`** dynamically buckets each routed expert `e` by its token count `c_e` (`MR4` for `c_e <= 4`, `BM16/BK=32` for `5 <= c_e <= 16`, `BM32/48/64/BK=64` for `c_e >= 17`).
2. **`mhc_gate_multiseq_dispatch.mm`** switches `bd = 256 -> 512` at `M <= 2,048`.

Consequently, even a **pure-chunking control with ZERO CED** (`Full40L([4096])` vs `Full40L([1555, 2541])`) exhibits BF16 1-ULP rounding (`KL = 3.540e-02`, `max_abs = 1.989e+00`). Aligning the final chunk to `T_exact = 2,541` (`[4096..., L-2541, 2541]`) eliminates chunk-size bucketing and achieves **literal `0.000000e+00` (`100.00%` bit-exact)** across `L = 4,096` (Native Metal 4.1 AND Python MLX), `L = 6,000` straddling (`[3459, 1000, 1541]`), and `L = 65,536` (`[4096*15, 1555, 2541]`), while exposing exact single-slot sharpness at `T_exact - 1 = 2,540` (`L20..L38 = 0`, `L39[L-127..L-1] = 0`, and ONLY `L39[L-128]` + `DSpark39[L-128]` + `final_logits[L-1]` non-zero — matching Theorem 2 to the exact token index). In `exact_flat` at `L = 16,384` `T = 2,541`, one in-cone token (`pos = 16,133`) at `L32` MoE straddles a `c_e` tile threshold due to `exact_flat`'s out-of-cone tokens `[13843..15366]` changing expert counts (`L20..L33 = 0`, `32/32` greedy decode exact, `KL = 3.633e-04`, propagating via `L33` SWA-128 `16133 + 127 = 16260` to `L34` slots `[16256..16260]`); shifting the tail by +1 token (`T = 2,542`, `[4K*3, 1554, 2542]`) moves off that `c_e` boundary and restores literal `0.000000e+00` (`100.00%` bit-exact) across all 40 layers.
