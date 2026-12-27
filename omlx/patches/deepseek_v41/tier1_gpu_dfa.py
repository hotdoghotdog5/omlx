# SPDX-License-Identifier: MIT
"""UP4-P10: Tier-1 GPU-Native DFA Bitmask Table (<= 256 states = 3.945 MiB)
and [3]-Ringed (M_total, 4040) Verify Grammar Bitmask Host Staging.

Pure-CPU NumPy implementation (zero Metal/MLX runtime dependency, Linux proof-fleet safe).
Matches canonical ABI constants in `omlx/native/deepseek_v41_metal41/dspark/dspark_pack.h`
and `omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h`:
  - kVocabSize = 129,280
  - kP9GrammarWordsPerRow = 4,040 (ceil(129,280 / 32))
  - kVerifyStageCapM = 512
  - kNumDescriptorSlots = 3
  - kP9VerifyGrammarSlotBytes = 512 * 4,040 * 4 = 8,273,920 B (7.890625 MiB, 256 B aligned)
  - kP9VerifyGrammarRingBytes = 3 * 8,273,920 = 24,821,760 B (23.671875 MiB)
  - kP9Tier1DfaMaxStates = 256
  - kP9Tier1DfaBitmaskBytes = 256 * 4,040 * 4 = 4,136,960 B (3.9453125 MiB)
  - kP9InvalidTokenSentinel = -1 (NEVER emit BOS 0 on empty mask / dead state!)
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

K_VOCAB_SIZE: int = 129_280
K_P9_GRAMMAR_WORDS_PER_ROW: int = 4_040
K_VERIFY_STAGE_CAP_M: int = 512
K_NUM_DESCRIPTOR_SLOTS: int = 3
K_P9_VERIFY_GRAMMAR_SLOT_BYTES: int = K_VERIFY_STAGE_CAP_M * K_P9_GRAMMAR_WORDS_PER_ROW * 4
K_P9_VERIFY_GRAMMAR_RING_BYTES: int = K_NUM_DESCRIPTOR_SLOTS * K_P9_VERIFY_GRAMMAR_SLOT_BYTES
K_P9_TIER1_DFA_MAX_STATES: int = 256
K_P9_TIER1_DFA_BITMASK_BYTES: int = K_P9_TIER1_DFA_MAX_STATES * K_P9_GRAMMAR_WORDS_PER_ROW * 4
K_P9_TIER1_DFA_INVALID_STATE: int = 0xFFFFFFFF
K_P9_TIER1_DFA_UNCONSTRAINED_STATE: int = 0xFFFFFFFE
K_P9_TIER1_DFA_NO_EDGE: int = 0xFFFF
K_P9_INVALID_TOKEN_SENTINEL: int = -1
K_GRAMMAR_SLOT_ALIGNMENT_BYTES: int = 256

assert K_P9_GRAMMAR_WORDS_PER_ROW * 32 >= K_VOCAB_SIZE
assert K_P9_VERIFY_GRAMMAR_SLOT_BYTES == 8_273_920
assert K_P9_VERIFY_GRAMMAR_SLOT_BYTES % K_GRAMMAR_SLOT_ALIGNMENT_BYTES == 0
assert K_P9_VERIFY_GRAMMAR_RING_BYTES == 24_821_760
assert K_P9_TIER1_DFA_BITMASK_BYTES == 4_136_960


def select_grammar_specdec_tier(num_states: int) -> str:
    """Select structured-output speculative decoding tier from DFA state count.

    - `1 <= num_states <= 256`: Tier-1 GPU-native DFA bitmask (3.945 MiB SLC-hot),
      keeping full K=5 T>0 speculative decoding alive on GPU without dropping to R=1.
    - `num_states <= 0` or `num_states > 256`: Tier-2 fallback using unmasked GPU draft
      + [3]-ring verify grammar bitmask + CPU invalid-prefix truncation (mu^proj, Nie et al. 2026).
    """
    if 1 <= int(num_states) <= K_P9_TIER1_DFA_MAX_STATES:
        return "tier1_gpu_dfa"
    return "tier2_verify_ring_truncate"


def clear_stop_token_bits(
    bitmask_row: np.ndarray,
    stop_token_ids: Sequence[int] | None,
    *,
    vocab_size: int = K_VOCAB_SIZE,
) -> np.ndarray:
    """Clear `stop_token_ids` bits in-place using scalar uint32 ops (RT2-D5 6.2 us fast path).

    Matches `p7_head_embed_engram.metal` and `p9_dspark_q4_mtp.metal` bit layout:
    token `t` resides in word `t >> 5`, bit `t & 31`.
    """
    if not stop_token_ids:
        return bitmask_row
    if bitmask_row.ndim != 1 or bitmask_row.dtype != np.uint32:
        raise ValueError(
            f"bitmask_row must be 1-D uint32, got shape={bitmask_row.shape}, dtype={bitmask_row.dtype}"
        )
    words_n = int(bitmask_row.shape[0])
    limit = min(int(vocab_size), words_n * 32)
    for raw_tid in stop_token_ids:
        tid = int(raw_tid)
        if 0 <= tid < limit:
            word_idx = tid >> 5
            bit_mask = ~(np.uint32(1) << np.uint32(tid & 31))
            bitmask_row[word_idx] = np.uint32(int(bitmask_row[word_idx]) & int(bit_mask))
    return bitmask_row


@dataclass(frozen=True)
class CompiledTier1GpuDfa:
    """Exact host+GPU layout for a compiled Tier-1 DFA (<= 256 states, 3.945 MiB bitmasks)."""

    num_states: int
    vocab_size: int
    start_state: int
    state_bitmasks: np.ndarray  # (256, 4040) uint32 == 4,136,960 B exact
    state_row_offsets: np.ndarray  # (257,) uint32 CSR offsets
    trans_tok_ids: np.ndarray  # (num_edges,) uint32 sorted ascending per state
    trans_next_states: np.ndarray  # (num_edges,) uint16
    state_default_next: np.ndarray  # (256,) uint16 (0xFFFF = no default)
    state_accepting: np.ndarray  # (256,) uint8 (1 iff accepting)

    @property
    def bitmask_table_bytes(self) -> int:
        return int(self.state_bitmasks.nbytes)

    def is_token_allowed(self, state: int, token_id: int) -> bool:
        if state == K_P9_TIER1_DFA_UNCONSTRAINED_STATE:
            return 0 <= token_id < self.vocab_size
        if state < 0 or state >= self.num_states or token_id < 0 or token_id >= self.vocab_size:
            return False
        word = int(self.state_bitmasks[state, token_id >> 5])
        return ((word >> (token_id & 31)) & 1) != 0

    def fill_bitmask_row(self, state: int, out_row: np.ndarray | None = None) -> np.ndarray:
        dst = out_row if out_row is not None else np.empty(K_P9_GRAMMAR_WORDS_PER_ROW, dtype=np.uint32)
        if state == K_P9_TIER1_DFA_UNCONSTRAINED_STATE:
            dst.fill(np.uint32(0xFFFFFFFF))
            full_words = self.vocab_size >> 5
            rem = self.vocab_size & 31
            if rem and full_words < K_P9_GRAMMAR_WORDS_PER_ROW:
                dst[full_words] = np.uint32((1 << rem) - 1)
                dst[full_words + 1 :] = np.uint32(0)
            elif full_words < K_P9_GRAMMAR_WORDS_PER_ROW:
                dst[full_words:] = np.uint32(0)
        elif 0 <= state < self.num_states:
            np.copyto(dst, self.state_bitmasks[state])
        else:
            dst.fill(np.uint32(0))
        return dst

    def step_state(self, state: int, token_id: int) -> int:
        """Exact CPU mirror of `p9_tier1_dfa_advance_state` (O(log deg) CSR binary search)."""
        if state == K_P9_TIER1_DFA_UNCONSTRAINED_STATE:
            return K_P9_TIER1_DFA_UNCONSTRAINED_STATE
        if state < 0 or state >= self.num_states or token_id < 0 or token_id >= self.vocab_size:
            return K_P9_TIER1_DFA_INVALID_STATE
        if not self.is_token_allowed(state, token_id):
            return K_P9_TIER1_DFA_INVALID_STATE

        lo = int(self.state_row_offsets[state])
        hi = int(self.state_row_offsets[state + 1])
        tok_u = int(token_id)
        found = False
        next_s = K_P9_TIER1_DFA_NO_EDGE
        while lo < hi:
            mid = lo + ((hi - lo) >> 1)
            mt = int(self.trans_tok_ids[mid])
            if mt == tok_u:
                next_s = int(self.trans_next_states[mid])
                found = True
                break
            if mt < tok_u:
                lo = mid + 1
            else:
                hi = mid
        if not found:
            next_s = int(self.state_default_next[state])
        if next_s != K_P9_TIER1_DFA_NO_EDGE and 0 <= next_s < self.num_states:
            return next_s
        return K_P9_TIER1_DFA_INVALID_STATE

    def as_upload_kwargs(self) -> dict[str, object]:
        return {
            "num_states": int(self.num_states),
            "state_bitmasks": self.state_bitmasks.reshape(-1),
            "row_offsets": self.state_row_offsets[: self.num_states + 1],
            "trans_tok_ids": self.trans_tok_ids,
            "trans_next_states": self.trans_next_states,
            "default_next": self.state_default_next[: self.num_states],
            "accepting": self.state_accepting[: self.num_states],
        }


@dataclass(frozen=True)
class Tier1DfaCompileResult:
    """Result of attempting Tier-1 GPU-native DFA compilation."""

    mode: str  # "tier1_gpu_dfa" or "tier2_verify_ring_truncate"
    num_states: int
    dfa: CompiledTier1GpuDfa | None
    fallback_reason: str = ""


def compile_tier1_gpu_dfa(
    transitions: Sequence[Mapping[int, int]],
    *,
    start_state: int = 0,
    accepting_states: Sequence[int] | None = None,
    default_next: Sequence[int | None] | None = None,
    stop_token_ids: Sequence[int] | None = None,
    vocab_size: int = K_VOCAB_SIZE,
) -> Tier1DfaCompileResult:
    """Compile a deterministic token-level DFA into the GPU Tier-1 layout.

    Returns `mode="tier2_verify_ring_truncate", dfa=None` cleanly whenever
    `len(transitions) > 256` (or `== 0`) so callers fall back to unmasked GPU
    draft + [3]-ring verify bitmask + CPU prefix truncation (mu^proj).
    """
    n_states = len(transitions)
    if n_states <= 0:
        return Tier1DfaCompileResult(
            mode="tier2_verify_ring_truncate",
            num_states=0,
            dfa=None,
            fallback_reason="DFA has 0 states",
        )
    if n_states > K_P9_TIER1_DFA_MAX_STATES:
        return Tier1DfaCompileResult(
            mode="tier2_verify_ring_truncate",
            num_states=n_states,
            dfa=None,
            fallback_reason=(
                f"DFA has {n_states} states > Tier-1 GPU limit {K_P9_TIER1_DFA_MAX_STATES}; "
                "using Tier-2 unmasked draft + [3]-ring verify + CPU prefix truncation"
            ),
        )
    if vocab_size <= 0 or vocab_size > K_P9_GRAMMAR_WORDS_PER_ROW * 32:
        raise ValueError(
            f"vocab_size={vocab_size} out of range [1, {K_P9_GRAMMAR_WORDS_PER_ROW * 32}]"
        )
    if not (0 <= start_state < n_states):
        raise ValueError(f"start_state={start_state} out of range [0, {n_states})")

    if default_next is not None and len(default_next) != n_states:
        raise ValueError(f"default_next len {len(default_next)} != num_states {n_states}")

    state_bitmasks = np.zeros(
        (K_P9_TIER1_DFA_MAX_STATES, K_P9_GRAMMAR_WORDS_PER_ROW), dtype=np.uint32
    )
    row_offsets = np.zeros(K_P9_TIER1_DFA_MAX_STATES + 1, dtype=np.uint32)
    def_arr = np.full(K_P9_TIER1_DFA_MAX_STATES, K_P9_TIER1_DFA_NO_EDGE, dtype=np.uint16)
    acc_arr = np.zeros(K_P9_TIER1_DFA_MAX_STATES, dtype=np.uint8)

    if accepting_states is not None:
        for st in accepting_states:
            si = int(st)
            if 0 <= si < n_states:
                acc_arr[si] = np.uint8(1)

    edge_toks: list[int] = []
    edge_nxts: list[int] = []

    full_words = vocab_size >> 5
    tail_bits = vocab_size & 31

    for s in range(n_states):
        row_offsets[s] = np.uint32(len(edge_toks))
        def_s = None if default_next is None else default_next[s]
        if def_s is not None:
            ds = int(def_s)
            if not (0 <= ds < n_states):
                raise ValueError(f"default_next[{s}]={ds} out of range [0, {n_states})")
            def_arr[s] = np.uint16(ds)
            # Default transition allows all in-vocab tokens; clear stop_token_ids afterwards.
            if full_words > 0:
                state_bitmasks[s, :full_words] = np.uint32(0xFFFFFFFF)
            if tail_bits > 0:
                state_bitmasks[s, full_words] = np.uint32((1 << tail_bits) - 1)

        trans_map = transitions[s]
        for tid in sorted(int(k) for k in trans_map):
            if not (0 <= tid < vocab_size):
                raise ValueError(f"transition token_id={tid} out of range [0, {vocab_size})")
            nxt = int(trans_map[tid])
            if not (0 <= nxt < n_states):
                raise ValueError(f"transition next_state={nxt} out of range [0, {n_states})")
            edge_toks.append(tid)
            edge_nxts.append(nxt)
            word_idx = tid >> 5
            state_bitmasks[s, word_idx] = np.uint32(
                int(state_bitmasks[s, word_idx]) | (1 << (tid & 31))
            )

        if stop_token_ids:
            clear_stop_token_bits(state_bitmasks[s], stop_token_ids, vocab_size=vocab_size)

    row_offsets[n_states:] = np.uint32(len(edge_toks))

    compiled = CompiledTier1GpuDfa(
        num_states=n_states,
        vocab_size=vocab_size,
        start_state=int(start_state),
        state_bitmasks=state_bitmasks,
        state_row_offsets=row_offsets,
        trans_tok_ids=np.asarray(edge_toks, dtype=np.uint32),
        trans_next_states=np.asarray(edge_nxts, dtype=np.uint16),
        state_default_next=def_arr,
        state_accepting=acc_arr,
    )
    return Tier1DfaCompileResult(mode="tier1_gpu_dfa", num_states=n_states, dfa=compiled)


class VerifyGrammarBitmaskRing:
    """Host-side model/staging buffer matching `exec.mm` `[3]`-ring verify bitmask (23.67 MiB)."""

    def __init__(
        self,
        *,
        ring_slots: int = K_NUM_DESCRIPTOR_SLOTS,
        cap_rows: int = K_VERIFY_STAGE_CAP_M,
        words_per_row: int = K_P9_GRAMMAR_WORDS_PER_ROW,
    ) -> None:
        if ring_slots != K_NUM_DESCRIPTOR_SLOTS:
            raise ValueError(f"ring_slots must be {K_NUM_DESCRIPTOR_SLOTS}, got {ring_slots}")
        if words_per_row != K_P9_GRAMMAR_WORDS_PER_ROW:
            raise ValueError(
                f"words_per_row must be {K_P9_GRAMMAR_WORDS_PER_ROW}, got {words_per_row}"
            )
        if cap_rows <= 0 or cap_rows > K_VERIFY_STAGE_CAP_M:
            raise ValueError(f"cap_rows must be in [1, {K_VERIFY_STAGE_CAP_M}], got {cap_rows}")
        self.ring_slots = int(ring_slots)
        self.cap_rows = int(cap_rows)
        self.words_per_row = int(words_per_row)
        self.slot_stride_bytes = self.cap_rows * self.words_per_row * 4
        if self.slot_stride_bytes % K_GRAMMAR_SLOT_ALIGNMENT_BYTES != 0:
            raise ValueError(
                f"slot_stride_bytes={self.slot_stride_bytes} must be 256 B aligned"
            )
        self.total_bytes = self.ring_slots * self.slot_stride_bytes
        self._buf = np.full(
            (self.ring_slots, self.cap_rows, self.words_per_row),
            np.uint32(0xFFFFFFFF),
            dtype=np.uint32,
        )

    @staticmethod
    def slot_index(cb_ring_idx: int) -> int:
        return int(cb_ring_idx) % K_NUM_DESCRIPTOR_SLOTS

    def slot_byte_offset(self, cb_ring_idx: int) -> int:
        return self.slot_index(cb_ring_idx) * self.slot_stride_bytes

    def write_slot(
        self,
        cb_ring_idx: int,
        rows_u32: np.ndarray,
        *,
        stop_token_ids: Sequence[int] | None = None,
        vocab_size: int = K_VOCAB_SIZE,
    ) -> int:
        arr = np.asarray(rows_u32, dtype=np.uint32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != self.words_per_row:
            raise ValueError(
                f"rows_u32 must have shape (M, {self.words_per_row}), got {arr.shape}"
            )
        m = int(arr.shape[0])
        if m > self.cap_rows:
            raise ValueError(f"M={m} exceeds cap_rows={self.cap_rows}")
        slot = self.slot_index(cb_ring_idx)
        if m > 0:
            self._buf[slot, :m, :] = arr
            if stop_token_ids:
                for r in range(m):
                    clear_stop_token_bits(self._buf[slot, r], stop_token_ids, vocab_size=vocab_size)
        if m < self.cap_rows:
            self._buf[slot, m:, :] = np.uint32(0)
        return slot

    def read_slot(self, cb_ring_idx: int, num_rows: int | None = None) -> np.ndarray:
        slot = self.slot_index(cb_ring_idx)
        if num_rows is None:
            return self._buf[slot]
        if num_rows < 0 or num_rows > self.cap_rows:
            raise ValueError(f"num_rows={num_rows} out of range [0, {self.cap_rows}]")
        return self._buf[slot, :num_rows]


def masked_argmax_t0(
    logits_row: np.ndarray,
    bitmask_row: np.ndarray,
    *,
    vocab_size: int = K_VOCAB_SIZE,
) -> tuple[int, float]:
    """Exact CPU reference for `T = 0` `lm_head` masked argmax (`p7_head_embed_engram.metal`).

    Masks disallowed tokens to `-inf` BEFORE argmax, breaks ties by lowest token id,
    and returns `(kP9InvalidTokenSentinel = -1, -inf)` if all tokens are masked (never BOS `0`!).
    """
    logits = np.asarray(logits_row, dtype=np.float32)
    mask_u32 = np.asarray(bitmask_row, dtype=np.uint32)
    v = min(int(vocab_size), int(logits.shape[0]))
    if v <= 0:
        return K_P9_INVALID_TOKEN_SENTINEL, float("-inf")
    need_words = (v + 31) >> 5
    if int(mask_u32.shape[0]) < need_words:
        raise ValueError(f"bitmask_row has {mask_u32.shape[0]} words, need >= {need_words}")

    bits = np.unpackbits(mask_u32[:need_words].view(np.uint8), bitorder="little")[:v]
    allowed = bits.astype(bool)
    masked = np.where(allowed & np.isfinite(logits[:v]), logits[:v], np.float32(-np.inf))
    max_val = float(np.max(masked))
    if not np.isfinite(max_val):
        return K_P9_INVALID_TOKEN_SENTINEL, float("-inf")
    best_idx = int(np.argmax(masked))
    return best_idx, max_val


def truncate_invalid_draft_prefix(
    draft_tokens: Sequence[int],
    accept_token_fn: Callable[[int], bool],
) -> tuple[list[int], int]:
    """Tier-2 fallback prefix truncation (mu^proj, Nie et al. 2026).

    Walks unmasked GPU draft tokens left-to-right, retaining the longest valid prefix
    and returning `(valid_prefix, R_b)` where `R_b = len(valid_prefix) + 1` (root + valid drafts).
    """
    valid: list[int] = []
    for raw_tok in draft_tokens:
        tok = int(raw_tok)
        if not accept_token_fn(tok):
            break
        valid.append(tok)
    return valid, len(valid) + 1
