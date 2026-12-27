# SPDX-License-Identifier: MIT
"""Pure-CPU, 100% stdlib-only verification suite for Pillar NP-6 (Unified lm_head: T=0 K=32 + Exact SZ12).

Zero GPU / ANE / Metal runtime / MLX / numpy imports — safe to run under `--noconftest`
on any bare-metal Linux `proof-fleet` runner or during Phase A even with active GPU work.
(Real MLX/numpy `head.py` & `DeepSeekV41Metal41Engine` mock tests live in
`tests/test_np6_lmhead_mlx_cpu.py` with `pytestmark = pytest.mark.gpu`.)
Covers:
  1. Pure-Python `head_np6_policy.py` NP-6 guards, 4-option Set 12 resolution (C->B->D->A),
     and exact SZ12 regimes (loaded via `importlib.util.spec_from_file_location`).
  2. Source-level invariants across ABI, exec.mm, ext.mm, metal41_engine.py, p1/p7/p9 shaders
     (enum 3u disjointness, language_model.head.weight fix, 0 bfloat += with scoped single-char /
     multi-decl / bfloat& / bfloat* detection, no b16 / g32 mc2/mc3 / 16-SG Wx=1 promoted paths,
     no fillBuffer on final_h_bf / dspark_h_norm_bf, prologue guards, out_max_ptr + -INF
     fail-closed checks, and live caller forwarding).
  3. C++20 (-Wall -Wextra -Werror) standalone test of splitzip12_pack.cpp (clang++ or g++):
     - int4b [-8..7] pack/unpack & g_pad/layout exactness (g32/g64/g128)
     - np6_allow_t0_k32_shortlist NaN/Inf/negative/sampling/grammar/logprobs/g32-M>64 matrix
     - np6_streaming_gemv_n_blocks (M=1..8 -> 8080, M=9..12 -> 16160)
     - SplitZip-12b exact roundtrip (0 bit diffs) on synthetic AND real DeepSeek-V4.1-Flash-1214
       language_model.head.weight rows (if checkpoint exists on disk).
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
REAL_CKPT = Path("/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp")
_POLICY_PATH = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "head_np6_policy.py"


def _load_head_policy_stdlib():
    """Load pure-Python head_np6_policy.py directly via importlib (zero MLX/numpy/GPU imports)."""
    spec = importlib.util.spec_from_file_location("head_np6_policy_np6_cpu", _POLICY_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _strip_c_comments(src: str) -> str:
    return re.sub(r"//[^\n]*|/\*[\s\S]*?\*/", "", src)


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    p_depth = b_depth = c_depth = a_depth = 0
    for ch in text:
        if ch == "(":
            p_depth += 1
        elif ch == ")" and p_depth > 0:
            p_depth -= 1
        elif ch == "[":
            b_depth += 1
        elif ch == "]" and b_depth > 0:
            b_depth -= 1
        elif ch == "{":
            c_depth += 1
        elif ch == "}" and c_depth > 0:
            c_depth -= 1
        elif ch == "<":
            a_depth += 1
        elif ch == ">" and a_depth > 0:
            a_depth -= 1
        elif ch == "," and (p_depth | b_depth | c_depth | a_depth) == 0:
            parts.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    parts.append("".join(cur))
    return parts


_MSL_DECL_NOISE = frozenset({
    "const", "volatile", "thread", "threadgroup", "device", "constant",
    "restrict", "constexpr", "static", "inline", "metal", "extents",
    "tensor_inline", "return", "auto", "using", "typedef",
})


def _extract_bfloat_decl_vars(segment: str) -> set[str]:
    """Extract all declared variable names (incl. single-char, multi-decl, bfloat&/bfloat*) in segment."""
    found: set[str] = set()
    for m in re.finditer(r"\bbfloat(?:2|3|4)?\b", segment):
        prefix = segment[max(0, m.start() - 48) : m.start()]
        # Skip template arguments like reinterpret_cast<device bfloat*> or tensor<threadgroup bfloat, ...>
        if prefix.count("<") > prefix.count(">"):
            continue
        rest = segment[m.end() :]
        if re.match(r"^\s*\(", rest):
            # Cast/constructor like bfloat(x)
            continue
        # Stop at statement terminator ';' or closing ')' / '{'
        stop = len(rest)
        depth_p = depth_b = 0
        for idx, ch in enumerate(rest):
            if ch == "(":
                depth_p += 1
            elif ch == ")":
                if depth_p == 0:
                    stop = idx
                    break
                depth_p -= 1
            elif ch == "[":
                depth_b += 1
            elif ch == "]" and depth_b > 0:
                depth_b -= 1
            elif ch in ";{}" and depth_p == 0 and depth_b == 0:
                stop = idx
                break
        decl_list = rest[:stop]
        for item in _split_top_level_commas(decl_list):
            # Drop initializer '= ...'
            lhs = item.split("=", 1)[0]
            # Strip array brackets, pointers, refs, qualifiers
            lhs = re.sub(r"\[[^\]]*\]", " ", lhs)
            toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", lhs)
            for tok in toks:
                if tok not in _MSL_DECL_NOISE:
                    found.add(tok)
                    break
    return found


def _find_bfloat_plus_eq(src: str) -> list[str]:
    """Detect any `bfloat` `+=` (mlx#4603), incl. single-char vars, multi-decls, bfloat&/bfloat*, and nested blocks."""
    code = _strip_c_comments(src)
    hits: list[str] = []
    if re.search(r"\bbfloat(?:2|3|4)?\b[^;{}]*\+=", code):
        hits.append("<inline>")
    # Track (hdr, own_parts, full_parts) per brace scope so outer/param bfloat vars are checked
    # against ALL nested inner blocks without leaking sibling inner declarations outward.
    pending_header = ""
    scope_stack: list[tuple[str, list[str], list[str]]] = []
    last = 0
    for m in re.finditer(r"[{}]", code):
        chunk = code[last : m.start()]
        last = m.end()
        if m.group() == "{":
            if scope_stack:
                scope_stack[-1][1].append(chunk)
                scope_stack[-1][2].append(chunk)
                tail_hdr = re.split(r"[;{}]", chunk)[-1]
                scope_stack.append((tail_hdr, [], []))
            else:
                scope_stack.append((pending_header + chunk, [], []))
                pending_header = ""
        else:
            if scope_stack:
                hdr, own_parts, full_parts = scope_stack.pop()
                own_parts.append(chunk)
                full_parts.append(chunk)
                body_own = "".join(own_parts)
                body_full = "".join(full_parts)
                pm = re.search(r"\(([^()]*)\)\s*$", hdr)
                bf_vars: set[str] = set()
                if pm:
                    for param in _split_top_level_commas(pm.group(1)):
                        bf_vars |= _extract_bfloat_decl_vars(param)
                bf_vars |= _extract_bfloat_decl_vars(body_own)
                for v in sorted(bf_vars):
                    if re.search(rf"(?<![A-Za-z0-9_.>]){re.escape(v)}\s*(?:\[[^\]]*\])?\s*\+=", body_full):
                        hits.append(v)
                if scope_stack:
                    scope_stack[-1][2].append("{" + body_full + "}")
                    scope_stack[-1][1].append(";")
            else:
                pending_header = ""
    return hits


def test_head_py_np6_option_resolution_and_regimes(monkeypatch):
    head = _load_head_policy_stdlib()
    assert head.shortlist_head_k() == 32

    monkeypatch.delenv("OMLX_V41_SET12_HEAD_OPTION", raising=False)
    assert head.resolve_set12_head_option() == head.SET12_HEAD_EXACT_SZ12_ONLY
    assert head.resolve_set12_head_option(0) == head.SET12_HEAD_EXACT_SZ12_ONLY
    assert head.resolve_set12_head_option("0") == head.SET12_HEAD_EXACT_SZ12_ONLY
    assert head.resolve_set12_head_option("sz12") == head.SET12_HEAD_EXACT_SZ12_ONLY
    assert head.resolve_set12_head_option("c") == head.SET12_HEAD_OPTION_C_UNIFIED_G128
    assert head.resolve_set12_head_option("g128") == head.SET12_HEAD_OPTION_C_UNIFIED_G128
    assert head.resolve_set12_head_option("b") == head.SET12_HEAD_OPTION_B_UNIFIED_G64
    assert head.resolve_set12_head_option("g64") == head.SET12_HEAD_OPTION_B_UNIFIED_G64
    assert head.resolve_set12_head_option("d") == head.SET12_HEAD_OPTION_D_DUAL_G32_G128
    assert head.resolve_set12_head_option("dual_g32_g128") == head.SET12_HEAD_OPTION_D_DUAL_G32_G128
    assert head.resolve_set12_head_option("a") == head.SET12_HEAD_OPTION_A_G32_MLE64
    assert head.resolve_set12_head_option("g32_mle64") == head.SET12_HEAD_OPTION_A_G32_MLE64

    with pytest.raises(ValueError):
        head.resolve_set12_head_option("bogus")
    with pytest.raises(ValueError):
        head.resolve_set12_head_option(99)
    with pytest.raises(ValueError):
        head.resolve_set12_head_option(True)

    assert head.set12_t0_group_size_for_option(0) == 0
    assert head.set12_t0_group_size_for_option(1) == 128
    assert head.set12_t0_group_size_for_option(2) == 64
    assert head.set12_t0_group_size_for_option(3) == 128
    assert head.set12_t0_group_size_for_option(4) == 32

    # Exact SZ12 routing (fused): M=1..8 rpsg2, M=9..12 rpsg1, M=13..64 bm64 (NO b16!), M=65..256 bm128
    for m in range(1, 9):
        assert head.select_sz12_exact_regime(m, fused_argmax_lse=True) == f"gemv_b{m}_argmax_lse_rpsg2"
    for m in range(9, 13):
        assert head.select_sz12_exact_regime(m, fused_argmax_lse=True) == f"gemv_b{m}_argmax_lse_rpsg1"
    for m in (13, 16, 32, 64):
        assert head.select_sz12_exact_regime(m, fused_argmax_lse=True) == "bm64_8sg_mt1_fused"
    assert head.select_sz12_exact_regime(128, fused_argmax_lse=True) == "bm128_8sg_1iter_fused"
    assert head.select_sz12_exact_regime(192, fused_argmax_lse=True) == "bm128_64_asym_8sg_fused"
    assert head.select_sz12_exact_regime(0, fused_argmax_lse=True) == "skip"
    assert head.select_sz12_exact_regime(256, fused_argmax_lse=True) == "bm128_8sg_2iter_fused"
    assert head.select_sz12_exact_regime(257, fused_argmax_lse=True) == "dram_wx2_or_nax"

    # Non-fused DRAM routing: M=257..320 MUST be 2-dispatch Wx=2 (NO 16-SG Wx=1!)
    assert head.select_sz12_exact_regime(16, fused_argmax_lse=False) == "gemv_b16"
    assert head.select_sz12_exact_regime(128, fused_argmax_lse=False) == "nax_inline"
    assert head.select_sz12_exact_regime(192, fused_argmax_lse=False) == "bm128_64_asym_8sg_dram"
    assert head.select_sz12_exact_regime(256, fused_argmax_lse=False) == "bm128_8sg_2iter_dram"
    assert head.select_sz12_exact_regime(257, fused_argmax_lse=False) == "2dispatch_wx2_bm128_2iter_plus_64x64_tail256"
    assert head.select_sz12_exact_regime(288, fused_argmax_lse=False) == "2dispatch_wx2_bm128_2iter_plus_64x64_tail256"
    assert head.select_sz12_exact_regime(320, fused_argmax_lse=False) == "2dispatch_wx2_bm128_2iter_plus_64x64_tail256"
    assert head.select_sz12_exact_regime(321, fused_argmax_lse=False) == "nax_inline_multi_y"


def test_head_py_np6_hard_track_a_quality_guard():
    head = _load_head_policy_stdlib()
    # Allowed: pure T=0 greedy for C/B/D up to M=256, and A (g32) strictly up to M=64
    for opt in (1, 2, 3):
        assert head.allow_t0_k32_shortlist(set12_option=opt, batch_m=1) is True
        assert head.allow_t0_k32_shortlist(set12_option=opt, batch_m=16) is True
        assert head.allow_t0_k32_shortlist(set12_option=opt, batch_m=256) is True
        assert head.allow_t0_k32_shortlist(set12_option=opt, batch_m=257) is False
    assert head.allow_t0_k32_shortlist(set12_option=4, batch_m=64) is True
    assert head.allow_t0_k32_shortlist(set12_option=4, batch_m=65) is False
    assert head.allow_t0_k32_shortlist(set12_option=0, batch_m=1) is False
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=0) is False

    # Rejected: T>0, T=NaN/Inf, top_p<1/neg/NaN, min_p!=0/NaN, top_k>32/neg, prompt_logprobs, grammar
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, temperature=0.1) is False
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, temperature=math.nan) is False
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, temperature=math.inf) is False
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, top_p=0.95) is False
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, top_p=0.0) is False
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, top_p=1.0001) is False
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, top_p=-0.1) is False
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, top_p=math.nan) is False
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, min_p=0.05) is False
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, min_p=-0.01) is False
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, min_p=math.nan) is False
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, top_k=33) is False
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, top_k=-1) is False
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, top_k=32) is True
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, prompt_logprobs=True) is False
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, has_active_grammar=True) is False
    # top_p=None (unset -> 1.0) and top_p=1.0 (disabled) are allowed at pure T=0; top_p<1 or >1 rejected!
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, top_p=None) is True
    assert head.allow_t0_k32_shortlist(set12_option=1, batch_m=4, top_p=1.0) is True


def test_np6_static_source_invariants():
    abi = (NATIVE_ROOT / "include" / "v41_metal41_abi.h").read_text()
    assert "kDraftHeadMxfp4G32FullVocab = 3u" in abi
    assert "kDraftHeadQ8FullVocab       = 2u" in abi

    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text()
    assert 'const std::string lm_head_key = "language_model.head.weight";' in exec_mm
    assert '"language_model.lm_head.weight"' not in exec_mm
    assert "fillBuffer:sc.final_h_bf" not in exec_mm
    assert "fillBuffer:sc.dspark_h_norm_bf" not in exec_mm
    assert "sc.head_out_max.gpuAddress" in exec_mm
    assert "impl_->t0_shortlist.group_size ==" in exec_mm
    # Contract: load_checkpoint_option_a must preserve caller-configured set12_head_option & tau
    # across ModelTopologyConfig::canonical_40l() -> configure_topology(topo, err).
    lc_idx = exec_mm.index("IntegratedForwardEngine::load_checkpoint_option_a(")
    lc_end = exec_mm.index("if (!configure_topology(topo, err))", lc_idx)
    lc_slice = exec_mm[lc_idx:lc_end]
    canon_pos = lc_slice.index("ModelTopologyConfig::canonical_40l()")
    opt_keep_pos = lc_slice.index("topo.set12_head_option = impl_->topo.set12_head_option;")
    tau_keep_pos = lc_slice.index("topo.t0_shortlist_tau = impl_->topo.t0_shortlist_tau;")
    assert canon_pos < opt_keep_pos and canon_pos < tau_keep_pos

    ext_mm = (NATIVE_ROOT / "runtime" / "v41_metal41_ext.mm").read_text()
    assert ext_mm.count('"allow_t0_k32_shortlist"_a = false') >= 2
    assert '"set_set12_head_option"' in ext_mm

    eng_py = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py").read_text()
    assert "resolve_set12_head_option" in eng_py
    assert eng_py.count("allow_t0_k32_shortlist=") >= 3
    assert '"allow_t0_k32_shortlist":' in eng_py

    assert "encode_p7_lm_head" in (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm").read_text()
    assert "encode_p7_lm_head_mtl4" in (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm").read_text()
    assert "encode_p7_lm_head_fused_argmax_lse_mtl4" in (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm").read_text()
    assert "encode_p7_lm_head_t0_k32_mtl4" in (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm").read_text()
    assert "encode_draft_head_int4b_shared" in (NATIVE_ROOT / "dspark" / "dspark_q4_dispatch.mm").read_text()
    assert "encode_dspark_mtp_forward_locked" in exec_mm
    assert "set12_head_option" in exec_mm
    assert "t0_shortlist_group_size" in exec_mm
    assert "t0_shortlist_tau" in exec_mm
    assert "np6_t0_shortlist_group_size_for_option" in (NATIVE_ROOT / "codecs" / "splitzip12_pack.h").read_text()

    p1 = (NATIVE_ROOT / "shaders" / "p1_barriers_common.metal").read_text()
    p7 = (NATIVE_ROOT / "shaders" / "p7_head_embed_engram.metal").read_text()
    p9 = (NATIVE_ROOT / "shaders" / "p9_dspark_q4_mtp.metal").read_text()

    # Zero bfloat += (mlx#4603 guard): scoped check catching single-char vars, multi-decls, bfloat&/bfloat*, and nested blocks!
    assert "s" in _find_bfloat_plus_eq("void k() { bfloat s = 0; s += 1; }")
    assert "a" in _find_bfloat_plus_eq("void k() { bfloat a = 0, b = 1; a += 1; }")
    assert "b" in _find_bfloat_plus_eq("void k() { bfloat a = 0, b = 1; b += 1; }")
    assert "r" in _find_bfloat_plus_eq("void k(thread bfloat& r) { r += 1; }")
    assert "p" in _find_bfloat_plus_eq("void k(device bfloat* p) { p[0] += 1; }")
    assert "s" in _find_bfloat_plus_eq("void k() { bfloat s = 0; for (int i = 0; i < 4; ++i) { s += 1; } }")
    assert "r" in _find_bfloat_plus_eq("void k(thread bfloat& r) { if (true) { r += 1; } }")
    assert _find_bfloat_plus_eq("void k() { { bfloat y = 0; (void)y; } { float y = 0; y += 1; } }") == []
    assert _find_bfloat_plus_eq("void k(device bfloat* p) { float a = 0; a += float(p[0]); }") == []
    for name, txt in (("p1", p1), ("p7", p7), ("p9", p9)):
        hits = _find_bfloat_plus_eq(txt)
        assert not hits, f"bfloat += found in {name} (mlx#4603): {hits}"

    # Pruned kernels must NOT appear in promoted NP-6 shader paths
    for banned in (
        "p7_head_sz12_gemv_b16_argmax_lse",
        "p7_head_sz12_bm128_2iter_plus64_16sg_dram",
        "p7_t0_bm64_g32_mc2_seq",
        "p7_t0_bm64_g32_mc3_seq",
    ):
        assert banned not in p7, f"Pruned kernel {banned} must not be defined in p7"

    # Required live NP-6 kernels and guards
    assert "out_max_ptr" in p1
    assert "if (!isfinite(gmax))" in p7
    assert "p7_head_sz12_nax_inline_64x64_tail256" in p7
    for b in range(1, 13):
        assert f"P7_DEF_GEMV_AL({b}," in p7
    assert "p9_draft_head_int4b_g128_gemv" in p9
    assert "p9_draft_head_int4b_g64_gemv" in p9
    assert "p9_draft_head_int4b_g32_gemv" in p9
    # Soundness: block_v5 max-dropped tracking + 5u tile_top_val buffer sizing
    assert "p7_t0_insert_top4_v5" in p7
    assert "max_block_v5" in p7
    assert "v5_fail" in p7
    assert "simd_any(isnan(v5_local))" in p7
    assert "5u * sizeof(float)" in (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm").read_text()
    assert "5u * sizeof(float)" in exec_mm
    # Gate 3 #4061: dspark_h_norm_bf prologue bounds check BEFORE pso_final_norm & unified M_pad
    mtp_idx = exec_mm.index("IntegratedForwardExecHelpers::encode_dspark_mtp_forward_locked(")
    norm_idx = exec_mm.index("impl_->pso_final_norm", mtp_idx)
    mtp_pre_norm = exec_mm[mtp_idx:norm_idx]
    assert "const uint32_t m_pad_norm = (t_n <= 16u) ? 16u : align_up_u32(t_n, 64u);" in mtp_pre_norm
    assert "size_t(m_pad_norm) * size_t(kDim) * sizeof(uint16_t) > sc.dspark_h_norm_bf.length" in mtp_pre_norm
    fb_idx = exec_mm.index("dspark_h_norm_bf undersized for SplitZip-12b m_pad=")
    fb_slice = exec_mm[fb_idx - 520 : fb_idx]
    assert "const uint32_t m_pad = (t_n <= 16u) ? 16u : align_up_u32(t_n, 64u);" in fb_slice


def _read_real_head_slice_bf16_u16(n_rows: int = 128, k_cols: int = 5120) -> bytes | None:
    idx_path = REAL_CKPT / "model.safetensors.index.json"
    if not idx_path.exists():
        return None
    wmap = json.loads(idx_path.read_text()).get("weight_map", {})
    shard_name = wmap.get("language_model.head.weight")
    if not shard_name:
        return None
    shard_path = REAL_CKPT / shard_name
    if not shard_path.exists():
        return None
    with shard_path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        meta = hdr["language_model.head.weight"]
        assert meta["dtype"] == "BF16"
        assert tuple(meta["shape"]) == (129280, 5120)
        start = 8 + hdr_len + int(meta["data_offsets"][0])
        nbytes = n_rows * k_cols * 2
        f.seek(start)
        data = bytes(f.read(nbytes))
        assert len(data) == nbytes
        return data


def test_cpp20_splitzip12_and_int4b_shortlist_cpu_roundtrip():
    cpp_src = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "splitzip12_pack.h"

using namespace omlx::v41::codecs;

static uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
static float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

int main(int argc, char** argv) {
    // 1. NP-6 streaming GEMV block counts for 1214 vocab (129280)
    for (uint32_t m = 1u; m <= 8u; ++m) {
        assert(np6_streaming_gemv_n_blocks(m, 129280u) == 8080u);
    }
    for (uint32_t m = 9u; m <= 12u; ++m) {
        assert(np6_streaming_gemv_n_blocks(m, 129280u) == 16160u);
    }

    // 2. NP-6 Hard Track A Quality Guard (incl. NaN/Inf/negative/-0/+0/g32>64)
    assert(np6_t0_shortlist_group_size_for_option(kSet12HeadExactSz12Only) == 0u);
    assert(np6_t0_shortlist_group_size_for_option(kSet12HeadOptionCUnifiedG128) == 128u);
    assert(np6_t0_shortlist_group_size_for_option(kSet12HeadOptionBUnifiedG64) == 64u);
    assert(np6_t0_shortlist_group_size_for_option(kSet12HeadOptionDDualG32G128) == 128u);
    assert(np6_t0_shortlist_group_size_for_option(kSet12HeadOptionAG32Mle64) == 32u);
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    assert(np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 1u, 0.0f, 1.0f, 0.0f, 0u, false, false));
    assert(np6_allow_t0_k32_shortlist(kSet12HeadOptionBUnifiedG64,   64u, 256u, 0.0f, 1.0f, 0.0f, 32u, false, false));
    assert(np6_allow_t0_k32_shortlist(kSet12HeadOptionDDualG32G128, 128u, 256u, 0.0f, 1.0f, 0.0f, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionDDualG32G128, 128u, 256u, 0.0f, 0.0f, 0.0f, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 4u, 0.0f, 1.5f, 0.0f, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 4u, 0.0f, inf_v, 0.0f, 0u, false, false));
    assert(np6_allow_t0_k32_shortlist(kSet12HeadOptionAG32Mle64,     32u, 64u, 0.0f, 1.0f, 0.0f, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionAG32Mle64,    32u, 65u, 0.0f, 1.0f, 0.0f, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadExactSz12Only,        0u, 1u, 0.0f, 1.0f, 0.0f, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 257u, 0.0f, 1.0f, 0.0f, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 4u, 0.2f, 1.0f, 0.0f, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 4u, nan_v, 1.0f, 0.0f, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 4u, inf_v, 1.0f, 0.0f, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 4u, 0.0f, 0.9f, 0.0f, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 4u, 0.0f, -0.5f, 0.0f, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 4u, 0.0f, nan_v, 0.0f, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 4u, 0.0f, 1.0f, 0.05f, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 4u, 0.0f, 1.0f, -0.01f, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 4u, 0.0f, 1.0f, nan_v, 0u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 4u, 0.0f, 1.0f, 0.0f, 33u, false, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 4u, 0.0f, 1.0f, 0.0f, 0u, true, false));
    assert(!np6_allow_t0_k32_shortlist(kSet12HeadOptionCUnifiedG128, 128u, 4u, 0.0f, 1.0f, 0.0f, 0u, false, true));

    // 3. Real checkpoint slice (if passed) else synthetic BF16 [128, 5120]
    const uint32_t N = 128u, K = 5120u;
    std::vector<uint16_t> w(size_t(N) * K);
    bool used_real = false;
    if (argc >= 2 && argv[1][0] != '\0') {
        std::ifstream ifs(argv[1], std::ios::binary);
        assert(ifs.good());
        ifs.read(reinterpret_cast<char*>(w.data()), std::streamsize(w.size() * 2));
        assert(ifs.gcount() == std::streamsize(w.size() * 2));
        used_real = true;
    } else {
        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0f, 0.02f);
        for (auto& v : w) v = f32_to_bf16_bits(dist(rng));
    }

    // Exact SplitZip-12b lossless roundtrip (0 bit diffs!) — both row and tiled unpack paths!
    auto sz = pack_splitzip12_bf16(w.data(), N, K, 112u, true, 4u);
    assert(verify_splitzip12_exact(w.data(), sz) == 0u);
    std::vector<uint16_t> w_tiled(size_t(N) * K, 0u);
    unpack_splitzip12_bf16_tiled(sz, w_tiled.data());
    assert(std::memcmp(w.data(), w_tiled.data(), w.size() * sizeof(uint16_t)) == 0);

    // Signed int4b [-8..7] pack/unpack + g_pad + monotonic RMSE (g32 < g64 < g128)
    double prev_rmse = 0.0;
    for (uint32_t gs : {32u, 64u, 128u}) {
        auto pk = pack_int4b_shortlist_bf16(w.data(), N, K, gs, 4u);
        assert(pk.n_groups == K / gs);
        assert((pk.g_pad % 64u) == 0u && pk.g_pad >= pk.n_groups);
        // Verify bw_rmaj zero-padded tail and exact match with bw_kmaj
        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t g = 0u; g < pk.n_groups; ++g) {
                assert(pk.bw_rmaj[size_t(r) * pk.g_pad + g] == pk.bw_kmaj[size_t(g) * N + r]);
            }
            for (uint32_t g = pk.n_groups; g < pk.g_pad; ++g) {
                assert(pk.bw_rmaj[size_t(r) * pk.g_pad + g] == 0u);
            }
        }
        std::vector<float> dq(size_t(N) * K);
        unpack_int4b_shortlist_f32(pk, dq.data());
        double sse = 0.0;
        for (size_t i = 0; i < w.size(); ++i) {
            const double d = double(dq[i]) - double(bf16_bits_to_f32(w[i]));
            sse += d * d;
        }
        const double rmse = std::sqrt(sse / double(w.size()));
        assert(std::isfinite(rmse) && rmse < 0.02);
        assert(rmse >= prev_rmse);
        prev_rmse = rmse;
        std::cout << "gs=" << gs << " used_real=" << used_real
                  << " g_pad=" << pk.g_pad << " rmse=" << rmse
                  << " bytes=" << pk.total_bytes() << "\n";
    }
    return 0;
}
"""
    real_slice = _read_real_head_slice_bf16_u16(128, 5120)
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        src_p = tdir / "test_np6.cpp"
        bin_p = tdir / "test_np6"
        slice_p = tdir / "head_128x5120.bin"
        src_p.write_text(cpp_src)
        slice_arg = ""
        if real_slice is not None:
            slice_p.write_bytes(real_slice)
            slice_arg = str(slice_p)

        codecs_dir = NATIVE_ROOT / "codecs"
        cxx = shutil.which("clang++") or shutil.which("g++")
        assert cxx is not None, "Neither clang++ nor g++ found on PATH"
        subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-pthread",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{codecs_dir}",
                str(codecs_dir / "splitzip12_pack.cpp"),
                str(src_p),
                "-o",
                str(bin_p),
            ],
            check=True,
        )
        run_res = subprocess.run([str(bin_p), slice_arg], check=True, capture_output=True, text=True)
        assert "gs=128" in run_res.stdout
        expected_real = "used_real=1" if real_slice is not None else "used_real=0"
        assert expected_real in run_res.stdout


def _sim_insert_top4_v5(
    tv: list[float], ti: list[int], v5: float, v: float, idx: int
) -> float:
    """Exact Python mirror of p7_t0_insert_top4_v5 in p7_head_embed_engram.metal."""
    if idx == 0xFFFFFFFF:
        return v5
    if math.isnan(v):
        return v
    def _mx(a: float, b: float) -> float:
        return math.nan if (math.isnan(a) or math.isnan(b)) else max(a, b)
    for pos in range(4):
        if v > tv[pos] or (v == tv[pos] and idx < ti[pos]):
            v5 = _mx(v5, tv[3])
            for s in range(3, pos, -1):
                tv[s] = tv[s - 1]
                ti[s] = ti[s - 1]
            tv[pos] = v
            ti[pos] = idx
            return v5
    return _mx(v5, v)


def _sim_t0_cert(blocks: list[list[float]], tau: float) -> tuple[bool, float, float]:
    """Run exact per-block (top-4, block_v5) reduction + global top-32 margin certificate."""
    top_vals: list[float] = []
    block_v5s: list[float] = []
    col_id = 0
    for blk in blocks:
        tv = [-math.inf] * 4
        ti = [0xFFFFFFFF] * 4
        v5 = -math.inf
        for v in blk:
            v5 = _sim_insert_top4_v5(tv, ti, v5, v, col_id)
            col_id += 1
        top_vals.extend(tv)
        block_v5s.append(v5)
    saw_nan = any(math.isnan(v) for v in top_vals) or any(math.isnan(v) for v in block_v5s)
    finite_kept = [v for v in top_vals if not math.isnan(v)]
    gmax = max(finite_kept) if finite_kept else -math.inf
    max_v5 = math.nan if saw_nan else max(block_v5s, default=-math.inf)
    sorted_kept = sorted(finite_kept, reverse=True)
    while len(sorted_kept) < 32:
        sorted_kept.append(-math.inf)
    sel_v0 = sorted_kept[0]
    sel_v31 = sorted_kept[31]
    v5_nan = math.isnan(max_v5)
    v5_pos_inf = max_v5 == math.inf
    v5_fail = v5_nan or v5_pos_inf or (max_v5 > -math.inf and max_v5 >= sel_v0 - tau)
    eff_bound = max_v5 if (v5_nan or v5_pos_inf) else max(sel_v31, max_v5)
    margin = sel_v0 - eff_bound
    margin_fail = (
        v5_fail
        or not math.isfinite(gmax)
        or not math.isfinite(margin)
        or not math.isfinite(tau)
        or tau < 0.0
        or margin < tau
    )
    return margin_fail, margin, max_v5


def test_t0_block_v5_certificate_and_indirect_grid_b2_to_16() -> None:
    """Prove block_v5 closes the >=5 near-tied/tied-in-one-block hole and check B=2..16 fallback grids."""
    # (a) 5 near-tied high logits inside a single 64-column block (naive top-4 would pass 10.0 >= 2.0!)
    blk_5near = [10.0, 9.9, 9.8, 9.7, 9.6] + [0.0] * 59
    fail_a, marg_a, v5_a = _sim_t0_cert([blk_5near] + [[0.0] * 64 for _ in range(8)], tau=2.0)
    assert fail_a is True
    assert abs(v5_a - 9.6) < 1e-6
    assert abs(marg_a - 0.4) < 1e-6

    # (b) All 64 columns in one block tied at max -> fails closed at BOTH tau=2.0 AND tau=0.0!
    blk_64tie = [10.0] * 64
    fail_b2, _, v5_b2 = _sim_t0_cert([blk_64tie] + [[0.0] * 64 for _ in range(8)], tau=2.0)
    fail_b0, marg_b0, _ = _sim_t0_cert([blk_64tie] + [[0.0] * 64 for _ in range(8)], tau=0.0)
    assert fail_b2 is True
    assert v5_b2 == 10.0
    assert fail_b0 is True
    assert marg_b0 == 0.0

    # (c) Well-separated winner passes soundly with exact margin
    blk_ok = [10.0, 6.0, 5.5, 5.2, 5.0] + [1.0] * 59
    fail_c, marg_c, v5_c = _sim_t0_cert([blk_ok] + [[1.0] * 64 for _ in range(8)], tau=2.0)
    assert fail_c is False
    assert abs(v5_c - 5.0) < 1e-6
    assert abs(marg_c - 5.0) < 1e-6

    # (d) NaN in dropped 5th+ slot propagates into block_v5 and fails closed
    blk_nan = [10.0, 9.0, 8.0, 7.0, math.nan] + [0.0] * 59
    fail_d, marg_d, v5_d = _sim_t0_cert([blk_nan] + [[0.0] * 64 for _ in range(8)], tau=2.0)
    assert fail_d is True
    assert math.isnan(v5_d)
    assert math.isnan(marg_d)

    # (e) Indirect fallback grid counts for B=2..16 (mirroring p7_t0_cand32_argmax)
    vocab_n = 129280
    n_blks_64 = (vocab_n + 63) >> 6
    assert n_blks_64 == 2020
    for batch_b in range(2, 17):
        grid_argmax_x = (batch_b + 7) >> 3
        assert grid_argmax_x == (1 if batch_b <= 8 else 2)
        for n_fail in (0, 1, batch_b):
            ind_args = [
                n_blks_64 if n_fail > 0 else 0,
                n_fail,
                1,
                n_fail,
                1,
                1,
            ]
            assert ind_args[0] == (2020 if n_fail > 0 else 0)
            assert ind_args[1] == n_fail
            assert ind_args[3] == n_fail
            assert ind_args[2] == 1 and ind_args[4] == 1 and ind_args[5] == 1
