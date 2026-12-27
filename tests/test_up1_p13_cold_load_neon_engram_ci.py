# SPDX-License-Identifier: MIT
"""UP1-P13 pure-Python CI verification suite (ZERO .so / MLX / Metal imports).

Checks:
  1. Single-source-of-truth ABI & packer thread constants (24T default, 28T sweep ceiling, 16T DiskStreamEngramReader).
  2. Dead 1T 15.288 GB analyze_moe_scales hoisted behind want_b2_hybrid guard on L0..L35.
  3. NEON vectorization contracts in moe_c4_b2_pack.cpp & codecs/splitzip12_pack.cpp (64x64).
  4. Legacy 32x128 mmap_arena_loader.mm guard (exp_base <= 241) + E4M3FN NaN check on wo_a before skip_nan_scan.
  5. Both pre-existing kEngramHybridSsd bug fixes (tree_parents 3-hop walk + ext_staged_engram_hist commit)
     and opt-in 2-CB async L14 safety invariants.
  6. Exact bit-level math simulations matching Metal p7_head_embed_engram.metal and C++ packers.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _read(rel: str) -> str:
    return (NATIVE_ROOT / rel).read_text(encoding="utf-8")


def test_abi_constants_and_stale_32x128_fix() -> None:
    abi = _read("include/v41_metal41_abi.h")
    assert re.search(r"kMaxPackThreads\s*=\s*24u\s*;", abi)
    assert re.search(r"kMaxPackThreadsSweepCeiling\s*=\s*28u\s*;", abi)
    assert re.search(r"kDiskStreamEngramMaxThreads\s*=\s*16u\s*;", abi)
    assert re.search(
        r"kHeadSz12TileEscOffCount\s*==\s*\(kVocabSize\s*/\s*64u\)\s*\*\s*\(kDim\s*/\s*64u\)\s*\+\s*1u",
        abi,
    )
    assert "(kVocabSize / 32u) * (kDim / 128u) + 1u" not in abi
    assert (129280 // 64) * (5120 // 64) + 1 == 161601

    py_eng = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py").read_text(encoding="utf-8")
    assert '"kPackThreads": 24,' in py_eng
    assert '"kMaxPackThreads": 24,' in py_eng
    assert '"kMaxPackThreadsSweepCeiling": 28,' in py_eng
    assert '"kDiskStreamEngramMaxThreads": 16,' in py_eng


def test_centralized_pack_threads_resolver_and_disk_stream_cap() -> None:
    hdr = _read("include/v41_pack_threads.h")
    assert "OMLX_V41_PACK_THREADS" in hdr
    assert "kMaxPackThreadsSweepCeiling" in hdr
    assert "kern.memorystatus_vm_pressure_level" in hdr
    assert "kDiskStreamEngramMaxThreads" in hdr

    loader_h = _read("runtime/mmap_arena_loader.h")
    assert re.search(r"kPackThreads\s*=\s*kMaxPackThreads\s*;", loader_h)

    dspark_h = _read("dspark/dspark_pack.h")
    assert "kMaxPackThreads = ::kMaxPackThreads" in dspark_h
    assert "kMaxPackThreads = 16u" not in dspark_h

    dspark_cpp = _read("dspark/dspark_pack.cpp")
    assert "omlx::v41::resolve_v41_pack_threads" in dspark_cpp

    engram_mm = _read("codecs/head_embed_engram_dispatch.mm")
    assert "omlx::v41::resolve_v41_pack_threads(num_threads, slab_rows)" in engram_mm
    # DiskStreamEngramReader MUST stay capped at 16u!
    assert "std::min<size_t>(runs.size(), 16u)" in engram_mm


def test_analyze_moe_scales_hoisted_above_scan() -> None:
    exec_mm = _read("runtime/v41_integrated_model_exec.mm")
    m_hoist = re.search(r"const\s+bool\s+want_b2_hybrid\s*=", exec_mm)
    m_guard = re.search(r"if\s*\(\s*!want_b2_hybrid\s*\)\s*\{", exec_mm)
    m_scan = re.search(r"omlx::v41::moe::analyze_moe_scales\(", exec_mm)
    assert m_hoist is not None and m_guard is not None and m_scan is not None
    assert m_hoist.start() < m_guard.start() < m_scan.start(), (
        "want_b2_hybrid must be hoisted and guard analyze_moe_scales so L0..L35 skips the 15.288 GB scan"
    )


def test_neon_packers_and_woa_nan_check_contracts() -> None:
    moe_cpp = _read("moe/moe_c4_b2_pack.cpp")
    for tok in ("vsubq_u8", "vcgtq_u8", "vmaxvq_u8", "vst1q_u8", "vld1q_u8", "resolve_v41_pack_threads"):
        assert tok in moe_cpp, f"missing {tok} in moe_c4_b2_pack.cpp"

    sz_cpp = _read("codecs/splitzip12_pack.cpp")
    for tok in ("vsubq_u8", "vcgtq_u8", "vmaxvq_u8", "vuzp1q_u8", "vuzp2q_u8", "resolve_v41_pack_threads"):
        assert tok in sz_cpp, f"missing {tok} in codecs/splitzip12_pack.cpp"
    assert "(uint32_t(out.esc_bf[e]) << 16) | loc" in sz_cpp
    assert "(r_loc << 6) | k_loc" in sz_cpp

    loader_mm = _read("runtime/mmap_arena_loader.mm")
    assert "exp_base > 241 would overflow" in loader_mm

    exec_mm = _read("runtime/v41_integrated_model_exec.mm")
    assert "if ((code & 0x7Fu) == 0x7Fu)" in exec_mm
    assert "bool skip_nan_scan = false" in exec_mm
    assert "/*skip_nan_scan=*/true" in exec_mm

    dspark_cpp = _read("dspark/dspark_pack.cpp")
    assert "if ((code & 0x7Fu) == 0x7Fu)" in dspark_cpp


def test_k_engram_hybrid_ssd_bugs_and_async_l14_contracts() -> None:
    exec_mm = _read("runtime/v41_integrated_model_exec.mm")
    fwd_h = _read("runtime/v41_integrated_forward.h")
    impl_h = _read("runtime/v41_integrated_forward_impl.h")
    rt_h = _read("runtime/metal41_runtime.h")
    rt_mm = _read("runtime/metal41_runtime.mm")

    # Bug #1: validated 3-hop tree_parents walk with cycle guard
    assert "if (use_o3b_fast_verify && has_verify_tree)" in exec_mm
    assert "req.tree_parents[pos]" in exec_mm
    assert "visited" in exec_mm

    # Bug #2: ext_staged_engram_hist committed strictly after commit_and_wait_strict_1cb_cycle succeeds
    assert "std::vector<StagedEngramHist>* ext_staged_engram_hist" in exec_mm
    assert "*ext_staged_engram_hist = std::move(staged_engram_hist);" in exec_mm
    commit_pos = exec_mm.find("commit_and_wait_strict_1cb_cycle(ch, 30000ULL, err)")
    apply_pos = exec_mm.find("if (!target_staged_engram_hist.empty())")
    assert 0 < commit_pos < apply_pos

    # Opt-in 2-CB async L14 contracts
    assert "bool     async_engram_l14 = false;" in fwd_h
    assert "cmd_alloc_tail" in impl_h and "cmd_buf_tail" in impl_h
    assert "emit_queue_device_barrier" in impl_h
    assert "wait_commit_and_signal_q4" in rt_h and "wait_commit_and_signal_q4" in rt_mm
    assert "rollback_guard.gpu_submitted = true;" in exec_mm
    assert "async_l14_guard" in exec_mm
    assert "wait_commit_and_signal_q4(async_l14_head_ev_val, tail_cbs, 1)" in exec_mm


class _SplitMix64:
    """Deterministic PRNG for unit-test vector generation (non-cryptographic)."""

    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def choice(self, seq: list[int]) -> int:
        return seq[self.next_u64() % len(seq)]

    def randint_inclusive(self, lo: int, hi: int) -> int:
        return lo + (self.next_u64() % (hi - lo + 1))


def test_splitzip12_64x64_and_b2_neon_bit_exact_reference() -> None:
    """Pure-Python bit-exact simulation matching NEON B2 2-bit packer and 64x64 SplitZip-12b."""
    rng = _SplitMix64(20261225)

    # 1. Verify B2 16-lane NEON vuzp1/vuzp2 pack matches scalar packing across random + escape scales
    for _ in range(100):
        scales = [rng.choice([118, 119, 120, 121, 122, 123, 0, 254, 255]) for _ in range(16)]
        # Scalar reference (r0 sub0 g0..3, r0 sub1 g0..3, r1 sub0 g0..3, r1 sub1 g0..3)
        scalar_u32 = 0
        for ri in range(2):
            for sub in range(2):
                b2 = 0
                for g in range(4):
                    sc = scales[ri * 8 + sub * 4 + g]
                    if 119 <= sc <= 122:
                        b2 |= (sc - 119) << (2 * g)
                scalar_u32 |= (b2 << (sub * 8)) << (ri * 16)

        # NEON pack16_b2_codes_neon simulation
        codes = [((s - 119) & 0xFF) if ((s - 119) & 0xFF) <= 3 else 0 for s in scales]
        ev = [codes[i] for i in range(0, 16, 2)]
        od = [codes[i] for i in range(1, 16, 2)]
        p2 = [ev[i] | (od[i] << 2) for i in range(8)]
        p2_lo = [p2[i] for i in range(0, 8, 2)]
        p2_hi = [p2[i] for i in range(1, 8, 2)]
        p4 = [p2_lo[i] | (p2_hi[i] << 4) for i in range(4)]
        neon_u32 = p4[0] | (p4[1] << 8) | (p4[2] << 16) | (p4[3] << 24)
        assert neon_u32 == scalar_u32

    # 2. Verify 64x64 SplitZip-12b escape encoding matches p7_head_embed_engram.metal:539-541
    for exp_base in (112, 120, 241):
        tile = [rng.randint_inclusive(0, 0xFFFF) for _ in range(64 * 64)]
        tile[0] = 0x0000
        tile[63] = 0x7F80
        tile[64 * 63 + 63] = 0xFFFF
        sm = [0] * (64 * 64)
        exp4 = [0] * (64 * 32)
        esc_vals = []
        for r in range(64):
            for k in range(64):
                bf = tile[r * 64 + k]
                sm[r * 64 + k] = ((bf >> 8) & 0x80) | (bf & 0x7F)
                ex = (bf >> 7) & 0xFF
                delta = (ex - exp_base) & 0xFF
                if delta > 14:
                    code = 15
                    esc_vals.append((bf << 16) | (r << 6) | k)
                else:
                    code = delta
                if (k & 1) == 0:
                    exp4[r * 32 + (k >> 1)] = code
                else:
                    exp4[r * 32 + (k >> 1)] |= code << 4

        decoded = [0] * (64 * 64)
        for r in range(64):
            for k in range(64):
                eb = exp4[r * 32 + (k >> 1)]
                c = (eb & 0xF) if ((k & 1) == 0) else (eb >> 4)
                if c != 15:
                    s = sm[r * 64 + k]
                    decoded[r * 64 + k] = ((s & 0x80) << 8) | ((exp_base + c) << 7) | (s & 0x7F)
        for pv in esc_vals:
            decoded[pv & 0xFFF] = (pv >> 16) & 0xFFFF
        assert hashlib.sha256(bytes(b for x in decoded for b in (x & 0xFF, x >> 8))).digest() == (
            hashlib.sha256(bytes(b for x in tile for b in (x & 0xFF, x >> 8))).digest()
        )


def test_tree_parents_3hop_ngram_hash_reference() -> None:
    """Verify branching tree 3-hop walk differs from linear walk and handles image_mask=-1."""
    # Root 0 -> child 1 -> grandchild 2; AND root 0 -> branch child 3 (parent=0, NOT 2!)
    toks_raw = [10, 20, 30, 40]
    parents = [0xFFFF, 0, 1, 0]
    hist = [1, 2, 3]  # [h0, h1, h2]
    pad = 999

    def walk(node: int, is_img: list[int]) -> tuple[int, int, int, int]:
        out = []
        cur = node
        visited = 0
        hist_back = 0
        for _ in range(4):
            if cur != 0xFFFF and cur < len(toks_raw) and ((visited >> cur) & 1) == 0:
                visited |= 1 << cur
                out.append(-1 if is_img[cur] else toks_raw[cur])
                np_idx = parents[cur]
                cur = np_idx if (np_idx != 0xFFFF and np_idx < len(toks_raw) and ((visited >> np_idx) & 1) == 0) else 0xFFFF
            else:
                h_idx = (2 - hist_back) if hist_back < 3 else 0
                out.append(hist[h_idx])
                hist_back += 1
                cur = 0xFFFF
        blk = False
        lb = []
        for t in out:
            blk = blk or (t == -1)
            lb.append(pad if blk else t)
        return (lb[0], lb[1], lb[2], lb[3])

    assert walk(3, [0, 0, 0, 0]) == (40, 10, 3, 2)  # NOT (40, 30, 20, 10)!
    assert walk(2, [0, 1, 0, 0]) == (30, pad, pad, pad)  # image token blocks older history
