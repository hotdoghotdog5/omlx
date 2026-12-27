# SPDX-License-Identifier: MIT
"""GPU verification suite for UP2-P5 (FIFO queue only; never run directly on shared GPU)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

NATIVE_ROOT = Path(__file__).resolve().parent.parent / "omlx" / "native" / "deepseek_v41_metal41"


def _load_ext():
    from omlx.native.deepseek_v41_metal41.runtime import _v41_metal41_ext as ext

    return ext


def test_up2_p5_runtime_init_psos_and_selectors_roundtrip() -> None:
    ext = _load_ext()
    rt = ext.Metal41Runtime("")
    assert rt.is_ready(), f"Metal41Runtime init failed: {rt.init_error()}"
    eng = ext.IntegratedForwardEngine(rt, str(NATIVE_ROOT))
    try:
        init_sum = eng.initialize(1024)
        assert init_sum["ok"], f"Engine init failed: {init_sum['error']}"
        # Confirm all 29 P1 glue PSOs (incl. B2, W5 SK, A3 Site 4) and P8 PSOs compiled cleanly.
        assert init_sum["p1_glue_pso_count"] == 29
        assert init_sum["p8_ready"] is True
        assert init_sum["p7_ready"] is True

        assert eng.mhc_b1_mode() == 0
        assert eng.mhc_m2_256_mode() == 0
        assert eng.ced_exact_invariance() is False
        assert eng.enable_fused_b2_attn_mid() is True
        assert eng.enable_a3_boundary_fusion() is True
        assert eng.enable_w5_bf16_splitk() is True

        eng.set_mhc_b1_mode(1)
        assert eng.mhc_b1_mode() == 1
        eng.set_mhc_b1_mode(0)
        assert eng.mhc_b1_mode() == 0

        for mode in (0, 1, 2, 3):
            eng.set_mhc_m2_256_mode(mode)
            assert eng.mhc_m2_256_mode() == mode
        eng.set_mhc_m2_256_mode(0)

        eng.set_ced_exact_invariance(True)
        assert eng.ced_exact_invariance() is True
        eng.set_ced_exact_invariance(False)

        eng.set_enable_fused_b2_attn_mid(False)
        assert eng.enable_fused_b2_attn_mid() is False
        eng.set_enable_fused_b2_attn_mid(True)

        eng.set_enable_a3_boundary_fusion(False)
        assert eng.enable_a3_boundary_fusion() is False
        eng.set_enable_a3_boundary_fusion(True)

        eng.set_enable_w5_bf16_splitk(False)
        assert eng.enable_w5_bf16_splitk() is False
        eng.set_enable_w5_bf16_splitk(True)
    finally:
        eng.close()
