# SPDX-License-Identifier: MIT
"""Pure-CPU regression tests for P0 16K+ RoPE Metal 4.1 residency invariants and NP-10 24-set ABI.

Runs with ZERO GPU / ANE / MLX / compiled `.so` usage (`pytest --noconftest -m "not gpu"`).
Registered in `ci/cpu_unit_tests.json` so Linux `proof-fleet` runners execute and mutation-test
every assertion directly. Compiled `_v41_metal41_ext*.so` ABI loading and live Metal 4.1
silicon verification live in `tests/test_p0_rope_residency_16k.py` (`pytestmark = pytest.mark.gpu`).
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
METAL41_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
ABI_H = METAL41_DIR / "include" / "v41_metal41_abi.h"
RUNTIME_DIR = METAL41_DIR / "runtime"
RESIDENCY_H = RUNTIME_DIR / "residency_arena.h"
RESIDENCY_MM = RUNTIME_DIR / "residency_arena.mm"
MODEL_EXEC_MM = RUNTIME_DIR / "v41_integrated_model_exec.mm"


def _extract_function_body(src: str, signature_prefix: str) -> str:
    idx = src.find(signature_prefix)
    assert idx >= 0, f"Missing definition: {signature_prefix!r}"
    brace_start = src.find("{", idx)
    assert brace_start >= 0, f"Missing opening brace for {signature_prefix!r}"
    depth = 0
    for pos in range(brace_start, len(src)):
        ch = src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : pos + 1]
    raise AssertionError(f"Unclosed function body for {signature_prefix!r}")


def test_p0_rope_residency_arena_invariants_cpu() -> None:
    """Verify ResidencyArena 6-level lock hierarchy and safe Set registration invariants."""
    hdr = RESIDENCY_H.read_text(encoding="utf-8")
    assert "bool register_slab_buffers(" in hdr

    src = RESIDENCY_MM.read_text(encoding="utf-8")
    assert "mutable std::mutex lifecycle_mu;" in src
    assert "mutable std::mutex transition_mu;" in src
    assert "mutable std::array<std::mutex, kMaxResidencySets> set_mu;" in src
    assert "mutable std::mutex external_sets_mu;" in src
    body = _extract_function_body(src, "bool ResidencyArena::register_slab_buffers(")
    assert "std::lock_guard<std::mutex> tlk(impl_->transition_mu);" in body
    assert "register_slab_buffers_under_transition(" in body


def test_p0_rope_inline_yarn_and_scratch_residency_invariants_cpu() -> None:
    """Verify Inline YaRN RoPE (0 B dynamic tables, no rebuild_rope_tables) and Set 24 scratch."""
    src = MODEL_EXEC_MM.read_text(encoding="utf-8")

    assert "rebuild_rope_tables(" not in src, "Legacy dynamic rebuild_rope_tables() must stay removed!"
    rope_body = _extract_function_body(src, "bool IntegratedForwardEngine::Impl::update_inline_rope_params(")
    assert "build_inline_yarn_rope_params(" in rope_body
    assert "sizeof(V41InlineRopeParams)" in rope_body
    assert "global_ptrs.rope_mode = kRopeModeInlineYarn;" in rope_body
    assert "global_ptrs.rope_max_pos = 0xFFFFFFFFu;" in rope_body
    assert "topo.max_rope_pos = 0xFFFFFFFFu;" in rope_body

    scratch_body = _extract_function_body(src, "bool ensure_forward_scratch_impl(")
    reg_pos = scratch_body.find("register_slab_buffers(")
    scratch_id_pos = scratch_body.find("ResidencyArena::kScratchSetId")
    move_pos = scratch_body.find("scratch = std::move(ns);")
    assert reg_pos > 0 and scratch_id_pos > reg_pos
    assert move_pos > reg_pos, "ensure_forward_scratch_impl must swap scratch only after Set 24 registration"


def test_p0_rope_residency_abi_24_set_contract_cpu() -> None:
    """Verify canonical NP-10 24/32 residency plan and 2176-byte ResidencySlabPlan ABI constants."""
    abi_src = ABI_H.read_text(encoding="utf-8")
    m_max = re.search(r"\bkMaxResidencySets\s*=\s*(\d+)u\s*;", abi_src)
    m_def = re.search(r"\bkDefaultResidencySets\s*=\s*(\d+)u\s*;", abi_src)
    m_v3 = re.search(r"\bkV3ResidencyActiveSets\s*=\s*(\d+)u\s*;", abi_src)
    m_set_bytes = re.search(r"\bkMaxSetBytes\s*=\s*\((\d+)ULL\s*<<\s*(\d+)\)\s*;", abi_src)
    m_sizeof = re.search(r"sizeof\(ResidencySlabPlan\)\s*==\s*(\d+)", abi_src)
    assert m_max is not None and int(m_max.group(1)) == 32
    assert m_def is not None and int(m_def.group(1)) == 25
    assert m_v3 is not None and int(m_v3.group(1)) == 24
    assert m_set_bytes is not None and (int(m_set_bytes.group(1)) << int(m_set_bytes.group(2))) == (23 << 30)
    assert m_sizeof is not None and int(m_sizeof.group(1)) == 2176

    res_src = RESIDENCY_MM.read_text(encoding="utf-8")
    assert "p.num_sets = use_kv_set1 ? kV3ResidencyActiveSets : (kV3ResidencyActiveSets - 1u);" in res_src
    assert re.search(r"update_inline_rope_params", MODEL_EXEC_MM.read_text(encoding="utf-8"))
