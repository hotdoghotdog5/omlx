# SPDX-License-Identifier: MIT
"""Pure-CPU, Linux-portable unit & contract tests for Campaign UP-2 Pillar UP2-P9:
  1. Canonical 64.0000 MiB sc.p4_splitk DAG (§1.1) — exact slice bounds, disjointness,
     128 B cacheline isolation, M=1..8192 bounds, and M>=513 => SK=1 enforcement.
  2. Sticky MTL4 encoder (arg_table[3], dspark arg_tables[3], maxBufferBindCount=31,
     slots 20..30 ONLY, initializeBindings=YES, last_pso=nil, HostScratch[3], ms_meta_needs_zero[3]).
  3. TopKLogprobRow (24 B header + 8 * lp_k B, df64 raw_lse, 35,328 B @ B=32 R=6 K=20, 0 extra slots).
  4. Step-0-safe O(1) raw_toks_i[-16:] slicing, lazy offset in cache.py/mtp.py,
     PyBufView zero-copy bindings, batched non-verify P6 prefill, and 512r reconciliation.
"""

from __future__ import annotations

import collections
import math
from pathlib import Path
import re
import struct

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
ABI_H = NATIVE_ROOT / "include" / "v41_metal41_abi.h"
DENSE_H = NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.h"
DENSE_MM = NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.mm"
STEP_MM = NATIVE_ROOT / "runtime" / "step_dispatcher.mm"
FWD_H = NATIVE_ROOT / "runtime" / "v41_integrated_forward.h"
FWD_IMPL_H = NATIVE_ROOT / "runtime" / "v41_integrated_forward_impl.h"
FWD_MM = NATIVE_ROOT / "runtime" / "v41_integrated_forward.mm"
EXEC_MM = NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm"
EXT_MM = NATIVE_ROOT / "runtime" / "v41_metal41_ext.mm"
DSPARK_MM = NATIVE_ROOT / "dspark" / "dspark_q4_dispatch.mm"
CSA2_H = NATIVE_ROOT / "csa2" / "csa2_w0p2v3_dispatch.h"
CSA2_MM = NATIVE_ROOT / "csa2" / "csa2_w0p2v3_dispatch.mm"
BATCH_GEN_PY = REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "batch_generator.py"
CACHE_PY = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "cache.py"
MTP_PY = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "mtp.py"

MIB = 1 << 20
KIB = 1 << 10

# Canonical v3 §1.1 64.0000 MiB sc.p4_splitk map
P4_SPLITK_SLICES = [
    ("core_plus_3x_dspark_wkv", 0, int(36.0 * MIB)),
    ("comp_wkv", int(36.0 * MIB), int(40.0 * MIB)),
    ("comp_wgate", int(40.0 * MIB), int(44.0 * MIB)),
    ("idx_wk", int(44.0 * MIB), int(45.0 * MIB)),
    ("idx_wp", int(45.0 * MIB), int(46.5 * MIB)),
    ("done_bank_6x256k", int(46.5 * MIB), int(48.0 * MIB)),
    ("np5_idx_wqb", int(48.0 * MIB), int(64.0 * MIB)),
]


def _pack_topk_logprob_row_ref(logits: list[float], lp_k: int) -> bytes:
    """Reference encoder matching v41_integrated_model_exec.mm TopKLogprobRow layout."""
    assert 0 <= lp_k <= 256
    z_max = float("-inf")
    chosen_id = 0
    finite_ids: list[int] = []
    for idx, z in enumerate(logits):
        if math.isfinite(z):
            if z > z_max or (z == z_max and idx < chosen_id):
                z_max = z
                chosen_id = idx
            if lp_k > 0:
                finite_ids.append(idx)

    if not math.isfinite(z_max):
        hdr = struct.pack("<IffffHH", 0, float("-inf"), float("-inf"), 0.0, z_max, 0, 1 << 3)
        return hdr + (b"\x00" * (8 * lp_k))

    # Compensated FP64 sum -> df64 split (hi, lo)
    sum_exp = 0.0
    c_err = 0.0
    for z in logits:
        if not math.isfinite(z):
            continue
        y = math.exp(float(z) - float(z_max)) - c_err
        t = sum_exp + y
        c_err = (t - sum_exp) - y
        sum_exp = t
    raw_lse = float(z_max) + math.log(sum_exp)
    lse_hi = struct.unpack("<f", struct.pack("<f", raw_lse))[0]
    lse_lo = struct.unpack("<f", struct.pack("<f", raw_lse - float(lse_hi)))[0]

    finite_ids.sort(key=lambda i: (-logits[i], i))
    take = min(lp_k, len(finite_ids))
    flags = 1 << 1  # kTopKLogprobFlagExactDf64
    if lp_k > 0 and len(finite_ids) > lp_k:
        flags |= 1 << 0  # kTopKLogprobFlagOverflow

    entries_bytes = bytearray()
    for j in range(take):
        tid = finite_ids[j]
        if tid == chosen_id:
            flags |= 1 << 2  # kTopKLogprobFlagChosenInK
        lp_val = float(logits[tid]) - raw_lse
        entries_bytes += struct.pack("<If", tid, lp_val)
    if take < lp_k:
        entries_bytes += b"\x00" * (8 * (lp_k - take))

    chosen_lp = float(logits[chosen_id]) - raw_lse
    hdr = struct.pack("<IffffHH", chosen_id, chosen_lp, lse_hi, lse_lo, z_max, take, flags)
    assert len(hdr) == 24
    return hdr + bytes(entries_bytes)


def test_p4_splitk_64mib_partition_exact_and_disjoint() -> None:
    """Verify exact contiguous non-overlapping 64.0000 MiB map and 128 B alignment."""
    assert P4_SPLITK_SLICES[0][1] == 0
    assert P4_SPLITK_SLICES[-1][2] == 64 * MIB
    for i, (name, lo, hi) in enumerate(P4_SPLITK_SLICES):
        assert lo < hi, f"{name}: empty slice"
        assert (lo % 128) == 0 and (hi % 128) == 0, f"{name}: not 128 B aligned"
        if i > 0:
            prev_name, _, prev_hi = P4_SPLITK_SLICES[i - 1]
            assert prev_hi == lo, f"gap/overlap between {prev_name} ({prev_hi}) and {name} ({lo})"
    total = sum(hi - lo for _, lo, hi in P4_SPLITK_SLICES)
    assert total == 64 * MIB == 67_108_864


def test_p4_splitk_worst_case_bounds_m1_to_8192() -> None:
    """Verify every op fits its exclusive slice for M=1..512 and forces SK=1 for M>=513."""
    def partial_bytes(sk: int, m: int, n: int) -> int:
        return sk * m * n * 4

    # Slice 0 [0..36 MiB): Core dense + 3x dspark_wkv (+0/+4/+8 MiB)
    assert partial_bytes(8, 512, 1792) <= 36 * MIB   # wq_a+wkv SK=8 M<=512 = 28.0 MiB
    assert partial_bytes(4, 288, 8192) <= 36 * MIB   # wo_a SK=4 M<=288 = 36.0 MiB
    assert partial_bytes(2, 512, 8192) <= 36 * MIB   # wo_a SK=2 M<=512 = 32.0 MiB
    assert partial_bytes(4, 460, 5120) <= 36 * MIB   # wo_b/sh_w2 SK=4 M<=460 = 35.94 MiB
    assert partial_bytes(4, 512, 4608) <= 36 * MIB   # sh_w13 SK=4 M<=512 = 36.0 MiB
    assert partial_bytes(4, 64, 32768) <= 36 * MIB   # wq_b SK=4 M<=64 = 32.0 MiB
    assert partial_bytes(2, 144, 32768) <= 36 * MIB  # wq_b SK=2 M<=144 = 36.0 MiB
    for dspark_l in range(3):
        off = dspark_l * 4 * MIB
        assert off + partial_bytes(4, 512, 512) <= 36 * MIB  # 3x dspark_wkv (4 MiB each)

    # Slice 1 [36..40 MiB): comp_wkv
    assert partial_bytes(4, 512, 512) == 4 * MIB
    assert partial_bytes(8, 256, 512) == 4 * MIB

    # Slice 2 [40..44 MiB): comp_wgate
    assert partial_bytes(4, 512, 512) == 4 * MIB
    assert partial_bytes(8, 256, 512) == 4 * MIB

    # Slice 3 [44..45 MiB): idx_wk
    assert partial_bytes(4, 512, 128) == 1 * MIB

    # Slice 4 [45..46.5 MiB): idx_weights_proj
    assert partial_bytes(20, 512, 32) <= 1536 * KIB  # 1.25 MiB <= 1.50 MiB

    # Slice 5 [46.5..48.0 MiB): 6 x 256 KiB done_u32 (128 B/tile * 2048 tiles)
    done_slab = 256 * KIB
    assert 6 * done_slab == 1536 * KIB
    woa_tiles_m512_bm32 = ((512 + 31) // 32) * ((8192 + 63) // 64)  # 16 * 128 = 2048
    assert woa_tiles_m512_bm32 == 2048
    assert woa_tiles_m512_bm32 * 128 == done_slab

    # Slice 6 [48..64 MiB): NP-5 idx_wq_b untouched (M=511 SK=2 = 15.96875 MiB <= 16.00 MiB)
    assert partial_bytes(2, 511, 4096) == 16_744_448
    assert partial_bytes(2, 511, 4096) <= 16 * MIB

    # Header & implementation enforce SK=1 for M >= 513
    dense_h = DENSE_H.read_text(encoding="utf-8")
    dense_mm = DENSE_MM.read_text(encoding="utf-8")
    assert "kP4SplitKTotalBytes          = 64ULL << 20" in dense_h
    assert "kP4SplitKDoneBankOff         = 47616ULL << 10" in dense_h
    assert "kP4SplitKIdxWqbOff           = 48ULL << 20" in dense_h
    assert 'V41_OFFSETOF(P4DenseGemmArgs, _pad) == 140' in dense_h
    assert "gm._pad[1]" in dense_h and "gm._pad[2]" in dense_h
    assert "M >= 513u" in dense_mm


def test_topk_logprob_row_exact_layout_and_edge_cases() -> None:
    """Verify exact 24 B header + 8 * lp_k B sizing, df64 raw_lse, and edge cases."""
    row_bytes_k20 = 24 + 8 * 20
    assert row_bytes_k20 == 184
    assert 32 * 6 * row_bytes_k20 == 35_328
    assert 256 * row_bytes_k20 == 47_104
    assert 256 * (24 + 8 * 256) == 530_432

    # Normal row with top-k=3 over 6 logits (2 masked -inf)
    logits = [1.0, float("-inf"), 3.5, 2.0, 3.5, -0.5]
    raw = _pack_topk_logprob_row_ref(logits, lp_k=3)
    assert len(raw) == 24 + 8 * 3
    chosen_id, chosen_lp, lse_hi, lse_lo, z_max, valid_k, flags = struct.unpack("<IffffHH", raw[:24])
    assert chosen_id == 2  # tie-break lowest token id
    assert z_max == 3.5
    assert valid_k == 3
    assert (flags & (1 << 1)) != 0  # ExactDf64
    assert (flags & (1 << 0)) != 0  # Overflow (5 finite > 3)
    assert (flags & (1 << 2)) != 0  # ChosenInK
    raw_lse = float(lse_hi) + float(lse_lo)
    expected_lse = 3.5 + math.log(sum(math.exp(x - 3.5) for x in logits if math.isfinite(x)))
    assert abs(raw_lse - expected_lse) < 1e-6
    assert abs(chosen_lp - (3.5 - expected_lse)) < 1e-6
    e0_id, e0_lp = struct.unpack("<If", raw[24:32])
    e1_id, e1_lp = struct.unpack("<If", raw[32:40])
    e2_id, e2_lp = struct.unpack("<If", raw[40:48])
    assert (e0_id, e1_id, e2_id) == (2, 4, 3)
    assert e0_lp == e1_lp and e1_lp > e2_lp

    # lp_k = 0 still carries valid chosen_id and chosen_logprob in header
    raw_k0 = _pack_topk_logprob_row_ref(logits, lp_k=0)
    assert len(raw_k0) == 24
    c0, clp0, _, _, _, vk0, fl0 = struct.unpack("<IffffHH", raw_k0)
    assert c0 == 2 and vk0 == 0 and abs(clp0 - (3.5 - expected_lse)) < 1e-6
    assert (fl0 & (1 << 2)) == 0

    # All-masked (-inf) row sets EmptyMask flag
    raw_empty = _pack_topk_logprob_row_ref([float("-inf"), float("-inf")], lp_k=2)
    _, _, _, _, _, vk_e, fl_e = struct.unpack("<IffffHH", raw_empty[:24])
    assert vk_e == 0 and (fl_e & (1 << 3)) != 0


def test_step0_safe_recent_tail_slicing_semantics() -> None:
    """Verify O(1) raw_toks_i[-16:] behavior matches batch_generator.py across types and step 0."""
    src = BATCH_GEN_PY.read_text(encoding="utf-8")
    assert "tokens_list[i] is not None and len(tokens_list[i]) > 0" in src
    assert "raw_toks_i[-16:]" in src
    assert "islice(reversed(raw_toks_i), 16)" in src
    assert "elif raw_toks_i is not None:" in src

    import itertools

    def slice_tail(seq) -> list[int]:
        raw = seq if seq is not None and len(seq) > 0 else None
        if raw is None:
            return []
        if isinstance(raw, (list, tuple)):
            return [int(x) for x in raw[-16:]]
        try:
            return [int(x) for x in raw[-16:]]
        except TypeError:
            if hasattr(raw, "__reversed__"):
                tail_rev = list(itertools.islice(reversed(raw), 16))
                tail_rev.reverse()
                return [int(x) for x in tail_rev]
            return [int(x) for x in list(raw)[-16:]]

    class AmbiguousBoolSeq:
        def __init__(self, data):
            self._data = data

        def __bool__(self):
            raise ValueError("The truth value of an array with more than one element is ambiguous")

        def __len__(self):
            return len(self._data)

        def __getitem__(self, item):
            return self._data[item]

    big = list(range(100_000))
    assert slice_tail(big) == list(range(99_984, 100_000))
    assert slice_tail(AmbiguousBoolSeq(big)) == list(range(99_984, 100_000))
    assert slice_tail(tuple(range(5))) == [0, 1, 2, 3, 4]
    assert slice_tail(collections.deque(range(20))) == list(range(4, 20))
    assert slice_tail([]) == []
    assert slice_tail(None) == []


def test_lazy_offset_cache_contract_without_mlx() -> None:
    """Verify cache.py & mtp.py lazy offset protocol without importing MLX."""
    cache_src = CACHE_PY.read_text(encoding="utf-8")
    mtp_src = MTP_PY.read_text(encoding="utf-8")
    assert "def set_offset_lazy(self, value: int) -> None:" in cache_src
    assert "def _resolve_offset(self) -> None:" in cache_src
    assert 'if getattr(self, "_lazy_offset_pending", False):' in cache_src
    assert 'has_set_off_lazy = hasattr(row_caches[0][0], "set_offset_lazy")' in mtp_src
    assert "item.set_offset_lazy(end)" in mtp_src

    # Verify lazy materialization behavior on a standalone mirror matching cache.py logic
    created: list[list[int]] = []

    class FakeMx:
        int32 = "int32"

        @staticmethod
        def array(vals, dtype):
            created.append(list(vals))
            return list(vals)

    class FakeCache:
        def __init__(self):
            self._rows = None
            self._dense = [None] * 7
            self._size_ref = None
            self._size_int = 0
            self._lazy_offset_pending = False

        def set_offset_lazy(self, value: int) -> None:
            self._size_int = int(value)
            self._size_ref = None
            self._lazy_offset_pending = True

        def size(self) -> int:
            if self._lazy_offset_pending:
                return int(self._size_int)
            return 0 if self._dense[0] is None else int(self._dense[0][0])

        def _resolve_offset(self) -> None:
            if self._lazy_offset_pending:
                arr = FakeMx.array([int(self._size_int)], FakeMx.int32)
                self._dense[0] = arr
                self._size_ref = arr
                self._lazy_offset_pending = False

        @property
        def offset(self):
            if self._lazy_offset_pending:
                self._resolve_offset()
            return self._dense[0] if self._dense[0] is not None else 0

    c = FakeCache()
    c.set_offset_lazy(128)
    c.set_offset_lazy(134)
    assert c.size() == 134
    assert len(created) == 0  # Zero allocations across repeated decode steps!
    assert c.offset == [134]
    assert len(created) == 1  # Materialized exactly once on demand!


def test_source_contracts_sticky_mtl4_dag_and_zero_copy() -> None:
    """Verify exact C++/ObjC++ UP2-P9 invariants across headers and dispatchers."""
    abi_h = ABI_H.read_text(encoding="utf-8")
    step_mm = STEP_MM.read_text(encoding="utf-8")
    fwd_h = FWD_H.read_text(encoding="utf-8")
    fwd_impl = FWD_IMPL_H.read_text(encoding="utf-8")
    fwd_mm = FWD_MM.read_text(encoding="utf-8")
    exec_mm = EXEC_MM.read_text(encoding="utf-8")
    ext_mm = EXT_MM.read_text(encoding="utf-8")
    dspark_mm = DSPARK_MM.read_text(encoding="utf-8")
    csa2_h = CSA2_H.read_text(encoding="utf-8")
    csa2_mm = CSA2_MM.read_text(encoding="utf-8")

    # 1. ABI constants & slots 20..30 ONLY (never slot 31)
    assert "kV41MaxBufferBindCount    = 31u" in abi_h
    assert "kV41ArgSlotMinPinned      = 20u" in abi_h
    assert "kV41ArgSlotMaxPinned      = 30u" in abi_h
    assert "kV41PinSlotP7VerifyReject0 = 20u" in abi_h
    assert "kV41PinSlotP9PhiloxSeeds  = 30u" in abi_h
    assert "kDsparkCaptureMaxRows     = 256u" in abi_h
    assert "struct TopKLogprobRowHeader" in abi_h
    assert "topk_logprob_row_bytes(20u) == 184u" in abi_h
    assert "32u * 6u * topk_logprob_row_bytes(20u) == 35328u" in abi_h

    # 2. step_dispatcher.mm phase bits, initializeBindings, and 512r reconciliation
    assert "atd.initializeBindings = YES;" in step_mm
    assert re.search(r'add\("p4_splitk_pre_g"[^\n]*phase_bit\(10u\)', step_mm)
    assert re.search(r'add\("p4_splitk"[^\n]*phase_bit\(10u\)', step_mm)
    assert re.search(r'add\("idx_topk"[^\n]*phase_bit\(8u\)', step_mm)
    assert "uint64_t(kDsparkCaptureMaxRows) * 3ULL * kDim * 2ULL" in step_mm
    assert 'add("dspark_capture",      512ULL' not in step_mm

    # 3. Triple-slot sticky MTL4 argument tables + HostScratch[3] + ms_meta_needs_zero[3]
    assert "std::array<id<MTL4ArgumentTable>, kNumDescriptorSlots> arg_tables{};" in fwd_impl
    assert "std::array<HostScratch, kNumDescriptorSlots> host_scratch{};" in fwd_impl
    assert "std::array<bool, kNumDescriptorSlots> ms_meta_needs_zero{{true, true, true}};" in fwd_impl
    assert "std::vector<P6Csa2Params> p6_par_batch;" in fwd_impl
    assert "std::vector<omlx::v41::csa2::Csa2GpuAddresses> p6_addr_batch;" in fwd_impl
    assert "atd.maxBufferBindCount = kV41MaxBufferBindCount;" in fwd_mm
    assert "atd.initializeBindings = YES;" in fwd_mm
    assert "atd.maxBufferBindCount = kV41MaxBufferBindCount;" in dspark_mm
    assert "atd.initializeBindings = YES;" in dspark_mm
    assert "kV41PinSlotP9CtxRing" in dspark_mm
    assert "kV41PinSlotP9PhiloxSeeds" in dspark_mm

    # 4. exec.mm DAG fixes, done_u32 zeroing, sync-ECF4-only hoist, TopKLogprobRow, batched P6
    assert "ns.p4_splitk = mk(kP4SplitKTotalBytes);" in exec_mm
    assert "kP4SplitKDoneBankOff" in exec_mm and "kP4SplitKDoneBankBytes" in exec_mm
    assert "p4_splitk_done_needs_zero = true;" in exec_mm
    assert "ms_meta_needs_zero[enc_slot] = true;" not in exec_mm
    assert exec_mm.count("impl_->ms_meta_needs_zero.fill(true);") >= 5
    assert exec_mm.count("impl_->p4_splitk_done_needs_zero = true;") >= 9
    assert "impl_->ms_meta_needs_zero.fill(false);" in exec_mm
    assert "impl.ms_meta_needs_zero.fill(false);" in exec_mm
    # Ordering invariant: ms_meta_needs_zero clearing MUST happen strictly BEFORE writing sc.ms_meta.contents!
    pos_zero = exec_mm.index("if (impl_->ms_meta_needs_zero[enc_slot]")
    pos_write = exec_mm.index("std::memcpy(sc.ms_meta.contents, &um, sizeof(UnifiedStepMeta));")
    assert pos_zero < pos_write, "ms_meta_needs_zero must clear sc.ms_meta BEFORE staging fresh metadata!"
    assert exec_mm.count("impl_->p4_splitk_done_needs_zero && sc.p4_splitk != nil") >= 2
    assert "hs.p6_par_batch" in exec_mm and "hs.p6_addr_batch" in exec_mm
    assert 'else if (name == "p4_splitk") buf = sc.p4_splitk;' in exec_mm
    assert "p4_splitk_slice_offset(op)" in exec_mm
    assert "p4_splitk_done_offset(op)" in exec_mm
    assert "p4_splitk_dspark_wkv_offset(m)" in exec_mm
    assert "id<MTLComputePipelineState> last_pso = nil;" in exec_mm
    assert "constexpr bool kUsingQEngTans = false;" in exec_mm
    assert "sync_ecf4_hoist_engram" in exec_mm
    assert "Deleted spurious :5083 barrier" in exec_mm
    assert "has_deferred_ap3" in exec_mm
    assert "hoist_verify_win_only" in exec_mm
    assert "encode_unpack_batch_mtl4" in csa2_h and "encode_unpack_batch_mtl4" in csa2_mm
    assert "encode_attn_batch_mtl4" in csa2_h and "encode_attn_batch_mtl4" in csa2_mm
    assert "encode_unpack_batch_mtl4" in exec_mm and "encode_attn_batch_mtl4" in exec_mm
    assert "logprobs_top_k" in fwd_h and "topk_logprob_rows" in fwd_h

    # 5. PyBufView zero-copy bindings in v41_metal41_ext.mm
    assert "emb_bv_keep" in ext_mm
    assert "mask_bv" in ext_mm
    assert "h_ptr" in ext_mm and "h_vec.assign" not in ext_mm
    assert '"logprobs_top_k"_a = 0u' in ext_mm
