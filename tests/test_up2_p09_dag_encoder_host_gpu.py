# SPDX-License-Identifier: MIT
"""GPU verification tests for Campaign UP-2 Pillar UP2-P9 (run via global FIFO queue)."""

from __future__ import annotations

import math
import struct
from pathlib import Path
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"

K_DIM = 5120
P4_DONE_BANK_OFF = 47616 * 1024   # 46.5 MiB
P4_DONE_BANK_BYTES = 1536 * 1024  # 1.50 MiB (6 x 256 KiB)


def _import_ext():
    if str(BUILD_DIR) not in sys.path:
        sys.path.insert(0, str(BUILD_DIR))
    import _v41_metal41_ext as ext  # type: ignore[import-not-found]
    return ext


def _build_synth_engine(seed: int = 909):
    from tests.test_o3b_wt2a_native_integration import _build_2layer_engine
    return _build_2layer_engine(seed=seed, vocab_size=256, n_experts=8)


def test_up2_p09_abi_constants_live() -> None:
    ext = _import_ext()
    info = ext.abi_info()
    assert int(info["kV41MaxBufferBindCount"]) == 31
    assert int(info["kV41ArgSlotMinPinned"]) == 20
    assert int(info["kV41ArgSlotMaxPinned"]) == 30
    assert int(info["kDsparkCaptureMaxRows"]) == 256
    assert int(info["kTopKLogprobHeaderBytes"]) == 24
    assert int(info["kTopKLogprobEntryBytes"]) == 8
    assert int(info["kTopKLogprobMaxK"]) == 256


def test_up2_p09_done_bank_arg_tables_topk_logprobs_pybufview_and_batched_p6() -> None:
    """Exercise live triple-slot 31-slot arg_tables, p4_splitk done bank zeroing,
    TopKLogprobRow parity (lp_k=20) & lp_k=0 full-logits passthrough, valid/invalid
    PyBufView inputs (ndarray, bytes, memoryview), and multi-seq non-verify P6 prefill on GPU.
    """
    ext = _import_ext()
    rt, eng = _build_synth_engine(seed=909)
    try:
        s0 = eng.allocate_slot()
        s1 = eng.allocate_slot()
        assert s0 >= 0 and s1 >= 0 and s0 != s1

        # 1. Batched non-verify P6 prefill (exercises encode_unpack_batch_mtl4 + encode_attn_batch_mtl4)
        pf = eng.forward_step(
            [1, 2, 3, 4, 5, 6, 7, 8],
            is_prefill=True,
            skip_logits=True,
            seq_lens=[4, 4],
            seq_start_pos=[0, 0],
            seq_slot_ids=[s0, s1],
        )
        assert pf["ok"], pf.get("error", "")

        # 2. Verify p4_splitk [46.5..48.0 MiB) 6x256 KiB done_u32 bank is allocated & zeroed
        done_bytes = eng.read_scratch_bytes("p4_splitk", P4_DONE_BANK_OFF, P4_DONE_BANK_BYTES)
        assert len(done_bytes) == P4_DONE_BANK_BYTES
        assert done_bytes == b"\x00" * P4_DONE_BANK_BYTES

        # 3. Cycle triple-slot sticky arg_tables[3] across 4 consecutive decode steps
        for step_tok in (9, 10, 11, 12):
            r_cyc = eng.forward_step(
                [step_tok],
                is_prefill=False,
                skip_logits=True,
                active_slots=[s0],
            )
            assert r_cyc["ok"], r_cyc.get("error", "")

        # 4. TopKLogprobRow parity (lp_k=20) vs full logits_fp32 FP64 reference, plus lp_k=0 disable path
        r_full = eng.forward_step(
            [13],
            is_prefill=False,
            skip_logits=False,
            active_slots=[s0],
        )
        assert r_full["ok"], r_full.get("error", "")
        logits_full = np.asarray(r_full["output_array"], dtype=np.float32)[0]
        finite_mask = np.isfinite(logits_full)
        z_max_ref = float(np.max(logits_full[finite_mask]))
        lse_ref = z_max_ref + math.log(float(np.sum(np.exp(logits_full[finite_mask].astype(np.float64) - z_max_ref))))
        chosen_ref = int(np.argmax(logits_full))

        r_lp20 = eng.forward_step(
            [13],
            is_prefill=False,
            skip_logits=False,
            active_slots=[s1],
            logprobs_top_k=20,
        )
        assert r_lp20["ok"], r_lp20.get("error", "")
        assert r_lp20["output_array"] is None
        assert int(r_lp20["topk_logprob_k"]) == 20
        blob20 = r_lp20["topk_logprob_rows"]
        assert isinstance(blob20, (bytes, bytearray)) and len(blob20) == 24 + 8 * 20
        c_id, c_lp, lse_hi, lse_lo, z_max, valid_k, flags = struct.unpack("<IffffHH", blob20[:24])
        assert valid_k == 20 and (flags & (1 << 1)) != 0 and (flags & (1 << 2)) != 0
        assert math.isfinite(c_lp) and math.isfinite(lse_hi + lse_lo) and math.isfinite(z_max)
        # Confirm logprobs_top_k=0 disables TopKLogprobRow and returns full logits_fp32
        r_lp0 = eng.forward_step(
            [13],
            is_prefill=False,
            skip_logits=False,
            active_slots=[s1],
            logprobs_top_k=0,
        )
        assert r_lp0["ok"], r_lp0.get("error", "")
        assert r_lp0["output_array"] is not None
        assert "topk_logprob_rows" not in r_lp0
        assert chosen_ref >= 0 and math.isfinite(lse_ref)
        # Check same slot (s0) TopKLogprobRow matches full logits exactly
        s2 = eng.allocate_slot()
        s3 = eng.allocate_slot()
        assert s2 >= 0 and s3 >= 0
        for sl in (s2, s3):
            rp = eng.forward_step([1, 2], is_prefill=True, skip_logits=True, seq_lens=[2], seq_start_pos=[0], seq_slot_ids=[sl])
            assert rp["ok"], rp.get("error", "")
        rf = eng.forward_step([15], is_prefill=False, skip_logits=False, active_slots=[s2])
        rlp = eng.forward_step([15], is_prefill=False, skip_logits=False, active_slots=[s3], logprobs_top_k=20)
        assert rf["ok"] and rlp["ok"]
        lf = np.asarray(rf["output_array"], dtype=np.float32)[0]
        zf = float(np.max(lf))
        lsef = zf + math.log(float(np.sum(np.exp(lf.astype(np.float64) - zf))))
        b20 = rlp["topk_logprob_rows"]
        cid2, clp2, hi2, lo2, z2, vk2, fl2 = struct.unpack("<IffffHH", b20[:24])
        assert cid2 == int(np.argmax(lf))
        assert vk2 == 20 and (fl2 & (1 << 2)) != 0
        assert abs((hi2 + lo2) - lsef) < 1e-5
        assert abs(clp2 - (float(lf[cid2]) - lsef)) < 1e-5
        assert abs(z2 - zf) < 1e-6

        # 5. Valid zero-copy PyBufView inputs: uint16 ndarray, raw bytes, memoryview & uint64 tree_anc_masks
        good_emb = np.zeros((1, K_DIM), dtype=np.uint16)
        r_emb = eng.forward_step([1], is_prefill=False, skip_logits=True, active_slots=[s0], inputs_embeds_bf16=good_emb)
        assert r_emb["ok"], r_emb.get("error", "")
        # Raw bytes & memoryview directly exercise the emb_bv_keep PyBufView zero-copy path!
        good_emb_bytes = good_emb.tobytes()
        r_emb_bytes = eng.forward_step([1], is_prefill=False, skip_logits=True, active_slots=[s0], inputs_embeds_bf16=good_emb_bytes)
        assert r_emb_bytes["ok"], r_emb_bytes.get("error", "")
        r_emb_mv = eng.forward_step([1], is_prefill=False, skip_logits=True, active_slots=[s0], inputs_embeds_bf16=memoryview(good_emb_bytes))
        assert r_emb_mv["ok"], r_emb_mv.get("error", "")

        s4 = eng.allocate_slot()
        assert s4 >= 0
        tree_masks = np.array([0x1, 0x3, 0x5, 0xD], dtype=np.uint64)
        r_tree = eng.forward_step(
            [1, 2, 3, 4],
            is_prefill=True,
            is_verify=True,
            transactional_verify=True,
            skip_logits=True,
            seq_lens=[4],
            seq_start_pos=[0],
            seq_slot_ids=[s4],
            tree_anc_masks=tree_masks,
            tree_depths=[0, 1, 1, 2],
            tree_parents=[0xFFFF, 0, 0, 2],
        )
        assert r_tree["ok"], r_tree.get("error", "")

        # 6. Invalid float16 dtype rejected cleanly on inputs_embeds_bf16 & dspark_append_context
        bad_emb = np.zeros((1, K_DIM), dtype=np.float16)
        with pytest.raises((ValueError, RuntimeError, TypeError)):
            eng.forward_step([1], is_prefill=False, skip_logits=True, inputs_embeds_bf16=bad_emb)
        with pytest.raises((ValueError, RuntimeError, TypeError)):
            eng.dspark_append_context([s0], bad_emb, 1, K_DIM, [1])
        # Valid uint16 buffer reaches engine check cleanly (raises only because MTP weights aren't loaded)
        with pytest.raises(RuntimeError):
            eng.dspark_append_context([s0], good_emb, 1, K_DIM, [1])
    finally:
        eng.close()
        rt.close()
