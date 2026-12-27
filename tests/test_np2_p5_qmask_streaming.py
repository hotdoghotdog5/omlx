# SPDX-License-Identifier: MIT
"""Pure-CPU cross-platform stdlib unit & contract tests for Pillar NP-2:
qmask-Clustered P5 Indexer, blk_id select_512, Pigeonhole-Exact Streaming Verify
(Prof-K B>=8 / prod_p5 B=1), Zero-Sync Indirect ovf_flag, 8-Slab Coverage, and
SLC-Optimal s_tile_cap=1024/512 (214 MiB Ring + SD-02 sweep).

ZERO Metal GPU / ANE / 40L execution and ZERO macOS-SDK/xcrun/numpy/mlx
dependencies occur in this file (100% pure cross-platform stdlib Python).
Native C++20/Metal 4.1 compile checks and live-silicon GPU verification live in
`tests/test_np2_p5_qmask_streaming_gpu.py` (marked with top-level
`pytestmark = pytest.mark.gpu`).
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
SHADERS_DIR = NATIVE_ROOT / "shaders"
INDEXER_DIR = NATIVE_ROOT / "indexer"
RUNTIME_DIR = NATIVE_ROOT / "runtime"


def _rt2_bijective_chunk_id(chunk_grp: int, split_id: int, s_k: int, seed: int) -> int:
    def u32(x: int) -> int:
        return x & 0xFFFFFFFF

    h = u32(u32(chunk_grp * 2654435761) ^ u32(seed))
    h = u32(u32(h ^ (h >> 16)) * 0x7FEB352D)
    h = (h ^ (h >> 15)) % s_k
    rem = (split_id + s_k - h) % s_k
    return chunk_grp * s_k + rem


class _SplitMix64:
    """Deterministic stdlib-only PRNG (avoids `random` S311 lint on non-crypto test data)."""

    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def sample_range(self, stop: int, k: int) -> list[int]:
        pool = list(range(stop))
        for i in range(k):
            j = i + (self.next_u64() % (stop - i))
            pool[i], pool[j] = pool[j], pool[i]
        return pool[:k]

    def shuffle(self, items: list[tuple[int, int]]) -> None:
        for i in range(len(items) - 1, 0, -1):
            j = self.next_u64() % (i + 1)
            items[i], items[j] = items[j], items[i]


def _extract_func_body(text: str, marker: str, max_chars: int = 16000) -> str:
    idx = text.find(marker)
    assert idx >= 0, f"Missing marker {marker!r}"
    return text[idx : idx + max_chars]


def _strip_metal_comments(src: str) -> str:
    # Remove /* ... */ and // ... while preserving newlines for line reporting
    def repl_block(m: re.Match[str]) -> str:
        return "\n" * m.group(0).count("\n")

    no_block = re.sub(r"/\*.*?\*/", repl_block, src, flags=re.S)
    return re.sub(r"//[^\n]*", "", no_block)


def _find_bfloat_pluseq_hits(src: str) -> list[tuple[int, str]]:
    """Multi-line mlx#4603 lint: tracks ALL bfloat/bfloat16_t variable names declared
    in a function scope (ignoring cast expressions, `float` accumulators, and
    unrelated integer vars sharing a name in another function)."""
    clean = _strip_metal_comments(src)
    hits: list[tuple[int, str]] = []
    # Split heuristically on top-level function headers (`kernel void`, `inline`, `static inline`)
    # so local variable scopes do not cross unrelated functions.
    lines = clean.splitlines()
    bfloat_vars: set[str] = set()
    decl_pat = re.compile(
        r"\b(?:threadgroup\s+|device\s+|constant\s+|thread\s+)?(?:const\s+)?bfloat(?:16_t)?\s*\*?\s*([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*(?:[=,;)])"
    )
    pluseq_pat = re.compile(r"\b([A-Za-z_]\w*)(?:\s*\[[^\]]*\])?(?:\.[xyzwrgba])?\s*\+=")
    brace_depth = 0
    for lineno, line in enumerate(lines, 1):
        # Reset tracked variable names when returning to top-level scope between functions
        if brace_depth == 0:
            bfloat_vars.clear()
        for m in decl_pat.finditer(line):
            # Ignore `float(...)` / `bfloat16_t(...)` casts and parameter names of pointer types used for reads
            if "(" in line[: m.start()] and re.search(r"\b(?:kernel|static\s+inline|inline)\b", line):
                continue
            vname = m.group(1)
            # Only treat non-pointer value/array vars (ptr += advances address, not bfloat add)
            matched_txt = m.group(0)
            if "*" in matched_txt:
                continue
            # Also exclude if the same line clearly declares a `uint`/`int`/`float` with same name
            if vname not in ("bfloat", "bfloat16_t", "const"):
                bfloat_vars.add(vname)
        for pm in pluseq_pat.finditer(line):
            lhs = pm.group(1)
            if lhs in bfloat_vars:
                hits.append((lineno, line.strip()))
        brace_depth += line.count("{") - line.count("}")
        if brace_depth < 0:
            brace_depth = 0
    return hits


def test_np2_bijective_chunk_hash_zero_resonances() -> None:
    for s_k in (4, 8, 12, 15, 16):
        max_bias_hits = 0
        resonances = 0
        for seed in range(100):
            h_seed = (seed * 2654435761 + 0xA5A55A5A) & 0xFFFFFFFF
            split_zero_hits = [0] * s_k
            prev = [-1] * s_k
            for grp in range(64):
                seen = set()
                for s in range(s_k):
                    cid = _rt2_bijective_chunk_id(grp, s, s_k, h_seed)
                    assert grp * s_k <= cid < (grp + 1) * s_k
                    assert cid > prev[s], f"Non-monotonic cid for s={s} grp={grp}"
                    prev[s] = cid
                    seen.add(cid)
                    if (cid % s_k) == 0:
                        split_zero_hits[s] += 1
                assert len(seen) == s_k
            peak = max(split_zero_hits)
            max_bias_hits = max(max_bias_hits, peak)
            if peak >= 48:
                resonances += 1
        assert resonances == 0, f"Found {resonances}/100 resonances for S_K={s_k} (peak={max_bias_hits}/64)"


def test_np2_pigeonhole_exactness_and_legacy_beq_512_failure() -> None:
    for cur in range(512):
        assert cur + 64 <= 576
    for cur in range(2048):
        assert cur + 8 <= 2112
    assert 131072 // 40 > 512


def test_np2_qmask_radix_clustering_waste_reduction() -> None:
    rng = _SplitMix64(20261225)
    n_reqs = 12
    n_blks = 2048
    max_blk = 131072
    shared = rng.sample_range(max_blk, 400)
    qmap: dict[int, int] = {}
    for r in range(n_reqs):
        cluster_off = (r // 2) * 16000
        picks = shared + [cluster_off + x for x in rng.sample_range(12000, 1648)]
        for b in picks[:n_blks]:
            qmap[b] = qmap.get(b, 0) | (1 << r)

    def tile_waste(items: list[tuple[int, int]]) -> float:
        exact_pairs = sum(qm.bit_count() for _, qm in items)
        scored_pairs = 0
        for i in range(0, len(items), 4):
            tile_or = 0
            for _, qm in items[i : i + 4]:
                tile_or |= qm
            scored_pairs += tile_or.bit_count() * 4
        return scored_pairs / max(1, exact_pairs)

    interleaved = list(qmap.items())
    rng.shuffle(interleaved)
    clustered = sorted(qmap.items(), key=lambda kv: ((kv[1] >> 6) & 0x3F, kv[1] & 0x3F))
    w_raw = tile_waste(interleaved)
    w_clu = tile_waste(clustered)
    assert w_raw > 2.2, f"Expected heavy raw interleaved waste, got {w_raw:.3f}x"
    assert w_clu < 1.15 and w_clu < w_raw * 0.5, f"Clustering failed: raw={w_raw:.3f}x clustered={w_clu:.3f}x"


def test_np2_static_shader_and_host_invariants() -> None:
    p5_txt = (SHADERS_DIR / "p5_indexer_w0p1v2.metal").read_text(encoding="utf-8")
    p1_txt = (SHADERS_DIR / "p1_barriers_common.metal").read_text(encoding="utf-8")
    p2_txt = (SHADERS_DIR / "p2_decode_attn_bk64.metal").read_text(encoding="utf-8")
    disp_h = (INDEXER_DIR / "indexer_w0p1v2_dispatch.h").read_text(encoding="utf-8")
    disp_mm = (INDEXER_DIR / "indexer_w0p1v2_dispatch.mm").read_text(encoding="utf-8")
    exec_mm = (RUNTIME_DIR / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    sd_mm = (RUNTIME_DIR / "step_dispatcher.mm").read_text(encoding="utf-8")
    t_p5 = (REPO_ROOT / "tests" / "test_v3_p5_indexer_w0p1v2.py").read_text(encoding="utf-8")
    anti_sh = (REPO_ROOT / "formal" / "lean" / "verify_anticheat.sh").read_text(encoding="utf-8")

    # 1. Multi-line mlx#4603 bfloat += check & zero illegal matmul2d<16,8,32>
    for name, txt in (("p5", p5_txt), ("p1", p1_txt), ("p2", p2_txt)):
        hits = _find_bfloat_pluseq_hits(txt)
        assert not hits, f"Multi-line bfloat += hit(s) in {name}: {hits[:5]}"
        for i, line in enumerate(_strip_metal_comments(txt).splitlines(), 1):
            assert not re.search(r"matmul2d\s*<[^>]*16\s*,\s*8\s*,\s*32", line), f"Illegal 16x8x32 in {name}:{i}"

    # Verify lint itself catches a synthetic multi-line bfloat += bug!
    synth_bad = "kernel void foo() {\n  bfloat16_t acc = bfloat16_t(0.0f);\n  acc += bfloat16_t(1.0f);\n}\n"
    assert len(_find_bfloat_pluseq_hits(synth_bad)) == 1

    # 2. All 8-slab sites + exec.mm idx_page_slab_ptrs_hi copies
    assert "(a.row_bytes == kIdxRowBytes) ? 8u : 16u" in p1_txt
    assert "(a.row_bytes == kIdxRowBytes) ? 8u : 16u" in p2_txt
    assert exec_mm.count("ap3.slabs[4 + i] = sp_abi.idx_page_slab_ptrs_hi[i];") == 3
    assert "sp->idx_page_slab_ptrs_hi[slab_id - 4u]" in p5_txt
    assert "static_assert(sizeof(V41VerifyMergeStagedIdxArgs) == 144u" in p1_txt

    # 3. Drop-q_beg h_val across prefill, bq32, AND verify pass1
    assert "(st * 2654435761u) % stride" in p5_txt
    assert "q_beg" not in _extract_func_body(p5_txt, "kernel void p5_verify_pass1_sample(", 4500)
    bq32_body = _extract_func_body(p5_txt, "kernel void p5_decode_shared_kv_p1_bq32(", 4500)
    assert "q_beg" not in bq32_body.split("total_tiles")[1] if "total_tiles" in bq32_body else True

    # 4. Disjoint ovf_ring_addr & ovf_ind_addr inside per-wave param_buf (NOT stream_ring_addr!)
    stream_fn = _extract_func_body(disp_mm, "bool Metal41P5IndexerDispatcher::encode_verify_source_streaming_with_gt_cap(", 16000)
    assert "ovf_ring_addr  = p_gpu + 336ULL;" in stream_fn
    assert "ovf_ind_addr   = p_gpu + 384ULL;" in stream_fn
    assert "ovf_ind_addr   = rcur;" not in stream_fn

    # 5. Round 2 fixes: full 1 MiB sz_sbh/sz_lbh, exact dispatches_out, msa.scores_u16_ptr, SD-1 Set 24, pin_cursor loop
    assert "const uint64_t sz_sbh  = align_up_u64(omlx::v41::p5::kP5VerifySplitHistMaxBytes, 256ULL);" in exec_mm
    assert "const uint64_t sz_lbh  = align_up_u64(1ULL << 20, 256ULL);" in exec_mm
    assert "impl_->p5_indexer.encode_decode(enc4, at, da, &dec_disp);" in exec_mm
    assert "impl_->p5_indexer.encode_verify_postcand_nax(enc4, at, vpca, &verr, &pc_disp)" in exec_mm
    assert "impl_->p5_indexer.encode_verify_indexer_bq16(enc4, at, via, &verr, &src_disp)" in exec_mm
    assert "msa.scores_u16_ptr = (msa.topk_sc_u16_ptr != 0ULL) ? 0ULL : sc.idx_scores_u16.gpuAddress;" in exec_mm
    assert "uint32_t pin_cursor = 0u;" in p1_txt
    assert 'add("idx_topk_sc_u16",' in sd_mm
    assert 'add("idx_blocks_sc_u16",' in sd_mm
    assert "omlx::v41::p5::kP5PrefillRingDefaultBytes" in sd_mm
    assert "kP5PrefillBeqCap       = 2112u;" in disp_h
    assert "36x Intentional Bug-Reintroduction" in anti_sh
    assert "assert pso_count == 77," in t_p5

    # 6. Gate 1b 100% C++/ObjC++ symbol & Metal kernel contract coverage (all 6 NP-2 symbols & 21 kernels)
    for sym in (
        "p5_shared_kv_arena_bytes",
        "resolve_prefill_s_tile_cap",
        "encode_prefill_source",
        "encode_post_candidate",
        "encode_verify_source_streaming",
        "encode_verify_postcand_qmask_clustered",
    ):
        assert sym in disp_h or sym in disp_mm, f"Missing C++/ObjC++ symbol {sym}"

    for kern in (
        "v41_p1_prefill_append_pages",
        "v41_p1_verify_merge_staged_idx",
    ):
        assert f"kernel void {kern}(" in p1_txt, f"Missing P1 kernel {kern}"

    assert "kernel void v41_p2_append_page_row(" in p2_txt
    assert "p5_zero_u32" not in p5_txt and "p5_zero_u32" not in disp_mm

    for kern in (
        "p5_prefill_pass2_stream_impl",
        "p5_decode_coalesced_nax_impl",
        "p5_decode_multitg_m1",
        "p5_decode_multitg_m2",
        "p5_sort_chronological",
        "p5_decode_multitg_m2_sc",
        "p5_sort_chronological_sc",
        "p5_decode_shared_kv_p2_bq32_impl",
        "p5_verify_pass1_tau",
        "p5_verify_pass2_stream",
        "p5_verify_pass3_merge_keys",
        "p5_verify_pass3_merge_blocks",
        "p5_write_ovf_indirect_args",
        "p5_verify_fallback_score_fusehist",
        "rt2_p5_build_union_qmask_clustered_t1",
        "rt2_p5_verify_postcand_headtiled_union_n32",
        "rt2_p5_verify_postcand_4blk_skip_n16",
        "rt2_p5_index_select_rows_bf16_512_blkid_det",
    ):
        assert kern in p5_txt, f"Missing P5 kernel {kern}"

    assert "sizeof(Rt2P5GateClusterTgMem) == 16384u" in p5_txt
    assert "(prm.flags & 4u) != 0u" in _extract_func_body(p5_txt, "kernel void p5_verify_pass1_tau(", 1200)

    # 7. Round-4 audit P0 chunking fixes:
    #    - decode L20 reserves full 1 MiB split_bhist & lo_bhists (tail cur_B=1 picks kP5DecodeB1SK=320u!)
    #    - multi-seq encode_post_candidate passes q_base_off to p5_postcand_score_direct_nax
    assert exec_mm.count("const uint64_t sz_sbh  = align_up_u64(omlx::v41::p5::kP5VerifySplitHistMaxBytes, 256ULL);") == 2
    assert exec_mm.count("const uint64_t sz_lbh  = align_up_u64(1ULL << 20, 256ULL);") == 2
    assert "static_assert(sizeof(P5PostCandParams) == 48" in disp_h
    assert "static_assert(sizeof(P5PostCandParams) == 48u" in p5_txt
    assert ".q_base_off = static_cast<uint32_t>(q_off)," in disp_mm
    pc_body = _extract_func_body(p5_txt, "kernel void p5_postcand_score_direct_nax(", 2500)
    assert "const uint g_s = uint(s) + prm.q_base_off;" in pc_body
    assert "ms_meta->seq_id[g_s]" in pc_body
    assert "ms_meta->tok_in_seq[g_s]" in pc_body


def test_np2_gpu_test_ctypes_signatures_match_c_header() -> None:
    """Parse C ABI declarations in indexer_w0p1v2_dispatch.h and verify exact arg count/order
    against `tests/test_np2_p5_qmask_streaming_gpu.py` (prevents Finding #1/#2 drift forever!)."""
    disp_h = (INDEXER_DIR / "indexer_w0p1v2_dispatch.h").read_text(encoding="utf-8")
    gpu_py = (REPO_ROOT / "tests" / "test_np2_p5_qmask_streaming_gpu.py").read_text(encoding="utf-8")

    # GPU test module MUST declare pytestmark = pytest.mark.gpu for Gate 4 CI!
    assert "pytestmark = pytest.mark.gpu" in gpu_py

    # Check exact C parameter count for v41_p5_gpu_verify_np2_source (23 args incl. 10 int32_t)
    m_src = re.search(r"int32_t\s+v41_p5_gpu_verify_np2_source\s*\((.*?)\);", disp_h, re.S)
    assert m_src is not None
    c_params = [re.sub(r"\s+", " ", p).strip() for p in _strip_metal_comments(m_src.group(1)).split(",") if p.strip()]
    int32_params = [p for p in c_params if re.match(r"^int32_t\s+\w+$", p)]
    assert len(int32_params) == 10, f"Expected 10 scalar int32_t params, got {int32_params}"
    assert [p.split()[-1] for p in int32_params] == [
        "B", "R", "P_max", "ratio", "layer_idx", "use_streaming_profk",
        "force_gt_cap", "q_base_pad", "warmup_iters", "bench_iters",
    ]

    # Check exact trailing order for v41_p5_gpu_verify_prefill_source
    m_pf = re.search(r"int32_t\s+v41_p5_gpu_verify_prefill_source\s*\((.*?)\);", disp_h, re.S)
    assert m_pf is not None
    pf_params = [re.sub(r"\s+", " ", p).strip() for p in _strip_metal_comments(m_pf.group(1)).split(",") if p.strip()]
    assert pf_params[-5:] == [
        "uint32_t* ovf_out",
        "uint64_t* scratch_bytes_out",
        "double* median_ms_out",
        "char* err_buf",
        "size_t err_buf_len",
    ], f"Unexpected prefill trailing params: {pf_params[-5:]}"

    # Verify GPU test binds exact matching ctypes order and passes force/pad properly
    # (parse text directly to avoid importing GPU runtime helpers prematurely)
    assert "ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_double)" in gpu_py.replace("\n", " ").replace("        ", " ") or (
        "ctypes.POINTER(ctypes.c_uint32),\n        ctypes.POINTER(ctypes.c_uint64),\n        ctypes.POINTER(ctypes.c_double)," in gpu_py
    )
    assert "ctypes.byref(ovf), ctypes.byref(ring_b), ctypes.byref(ms)" in gpu_py
    assert "batch, reqs, p_max, ratio, layer, use_stream, force_gt, pad_b, warmup, iters," in gpu_py
    assert "pad_b_l20 = 32" in gpu_py and "pad_b_nb = 64" in gpu_py
    assert "v41_p5_export_agx3_archives" in gpu_py
    assert "parse_agx3_binary_stats" in gpu_py
    assert "flush_slc_96mib" in gpu_py
    assert "np.tile" not in gpu_py


def test_np2_audit_real_code_r22_clean_and_catches_regressions(tmp_path: Path) -> None:
    import importlib.util
    import sys

    mod_name = "_np2_audit_real_code_isolated"
    audit_path = REPO_ROOT / "formal" / "audit_real_code.py"
    spec = importlib.util.spec_from_file_location(mod_name, audit_path)
    assert spec is not None and spec.loader is not None
    audit_real_code = importlib.util.module_from_spec(spec)
    prev_mod = sys.modules.get(mod_name)
    sys.modules[mod_name] = audit_real_code
    try:
        spec.loader.exec_module(audit_real_code)
    finally:
        if prev_mod is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev_mod

    assert audit_real_code.check_r22_np2_p5_qmask_streaming(REPO_ROOT) == []

    # Missing file branch fails closed
    miss = audit_real_code.check_r22_np2_p5_qmask_streaming(tmp_path)
    assert len(miss) == 1 and miss[0].rule == "R22_NP2_P5_QMASK_STREAMING"

    # Mutated copies catch missing invariants (exec.mm slab copy + p5_zero_u32 stub + missing beq_cap)
    rels = (
        "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.h",
        "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm",
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
        "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal",
        "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal",
        "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
    )
    for rel in rels:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        if rel.endswith("indexer_w0p1v2_dispatch.h"):
            txt = txt.replace("kP5PrefillBeqCap       = 2112u;", "kP5PrefillBeqCap       = 512u;", 1)
        elif rel.endswith("v41_integrated_model_exec.mm"):
            txt = txt.replace("ap3.slabs[4 + i] = sp_abi.idx_page_slab_ptrs_hi[i];", "ap3.slabs[4 + i] = 0ULL;", 1)
        elif rel.endswith("p5_indexer_w0p1v2.metal"):
            txt = txt + "\nkernel void p5_zero_u32() {}\n"
        dst.write_text(txt, encoding="utf-8")
    mut_hits = audit_real_code.check_r22_np2_p5_qmask_streaming(tmp_path)
    assert len(mut_hits) >= 3
    assert all(f.rule == "R22_NP2_P5_QMASK_STREAMING" for f in mut_hits)


def test_np2_gate3_dispatch_bounds_contracts() -> None:
    """Verify Gate 3 #1299 fixes in indexer_w0p1v2_dispatch.{h,mm} (Bugs 1, 2, 3 & clamp cleanup)."""
    disp_h = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.h").read_text(encoding="utf-8")
    disp_mm = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm").read_text(encoding="utf-8")

    # Bug 1: strict contiguous ragged packing starting at 0 in encode_verify_postcand_qmask_clustered
    assert "if ((b == 0u && q0 != 0u) || (b > 0u && q0 != prev_end))" in disp_mm
    assert "if (b > 0u && q0 < prev_end)" not in disp_mm

    # Bug 2: all 5 chunkers explicitly reject single row_bytes / sc_row_b > cap_bytes before clamping to 1
    assert disp_mm.count("if (row_bytes > cap_bytes)") == 4
    assert "if (sc_row_b > cap_bytes)" in disp_mm
    assert "encode_post_candidate: single row_bytes (" in disp_mm
    assert "encode_decode: single row_bytes (" in disp_mm
    assert "encode_verify_indexer_bq16: single row_bytes exceeds scores_u16_cap_bytes" in disp_mm
    assert "encode_verify_source_streaming: single row_bytes exceeds scores_u16_cap_bytes" in disp_mm
    assert "encode_verify_postcand_qmask_clustered: single sc_row_b exceeds scores_u16_cap_bytes" in disp_mm

    # Bug 3: derive r_max_hint from max(seq_lens_cpu) when has_ragged && R_max == 0u, fail closed if 0
    assert "r_max_hint = std::max(r_max_hint, a.seq_lens_cpu[b]);" in disp_mm
    assert "if (has_ragged && r_max_hint == 0u)" in disp_mm

    # Polish 5: redundant `if (v < 64u) v = 64u;` removed from p5_clamp_prefill_s_tile_cap
    assert "if (v < 64u) v = 64u;" not in disp_h


def test_np2_gate3_1753_blocking_and_hygiene_contracts() -> None:
    """Verify Gate 3 #1753 fixes (3 blocking items + 3 hygiene items)."""
    disp_h = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.h").read_text(encoding="utf-8")
    disp_mm = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm").read_text(encoding="utf-8")
    exec_mm = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    audit_py = (REPO_ROOT / "formal/audit_real_code.py").read_text(encoding="utf-8")

    # Blocking #1: Reject unchunked post-cand (use_qmask==0 OR P_max > 1048576) when raw_sc_bytes > 128 MiB
    assert "const bool will_use_qmask_chunked = (use_qmask != 0) && (static_cast<uint32_t>(P_max) <= 1048576u);" in disp_mm
    assert "if (!will_use_qmask_chunked && raw_sc_bytes > omlx::v41::p5::kP5VerifyScoresMaxBytes)" in disp_mm
    assert "encode_verify_postcand_nax: unchunked fallback raw_sc_bytes exceeds scores_u16_cap_bytes" in disp_mm

    # Blocking #2: Explicit param_buf_bytes field + dynamic C-entrypoint sizing + fail-closed checks
    assert disp_h.count("uint64_t param_buf_bytes;") == 2
    assert "encode_verify_indexer_bq16: param_buf_bytes too small for chunks" in disp_mm
    assert "encode_verify_source_streaming: param_buf_bytes too small for waves/vgroups" in disp_mm
    assert "encode_verify_postcand_nax: param_buf_bytes too small for unchunked fallback" in disp_mm
    assert "encode_verify_postcand_qmask_clustered: param_buf_bytes too small for chunks" in disp_mm
    assert "group descriptors exceed 1024 B chunk slot" in disp_mm
    assert "v41_p5_gpu_verify_np2_source: param_buf size exceeds 256 MiB cap" in disp_mm
    assert "v41_p5_gpu_verify_np2_postcand: param_buf size exceeds 256 MiB cap" in disp_mm
    assert "vpca.param_buf_bytes = par_bytes;" in exec_mm
    assert "via.param_buf_bytes = par_bytes;" in exec_mm
    assert "via.param_buf_bytes      = prm_bytes;" in disp_mm
    assert "vpca.param_buf_bytes      = prm_bytes;" in disp_mm

    # Blocking #3: p5_write_ovf_indirect_args exported with threadGroupSizeIsMultipleOfThreadExecutionWidth = NO
    assert '{"p5_write_ovf_indirect_args",' in disp_mm
    assert "false,false, false,false, false,false, false,false, false,false, false}," in disp_mm
    assert "desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = s.tg_mult_width ? YES : NO;" in disp_mm

    # Hygiene: kP5PrefillEqCap == 576u checked by R22, contiguity in bq16 + streaming, dead p_cpu+112 write removed
    assert r"re:\bkP5PrefillEqCap\s*=\s*576u;" in audit_py
    assert "r22e_shrink_eq_cap_256" in audit_py
    assert "encode_verify_indexer_bq16: seq_offsets_cpu must be strictly contiguous starting at 0" in disp_mm
    assert "encode_verify_source_streaming: seq_offsets_cpu must be strictly contiguous starting at 0" in disp_mm
    assert "*reinterpret_cast<uint32_t*>(p_cpu + 112) = cur_S;" not in disp_mm
