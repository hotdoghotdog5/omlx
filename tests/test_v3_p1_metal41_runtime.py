# SPDX-License-Identifier: MIT
"""Pillar 1 A/B verification & forensic audit remediation suite (v3 binding contract, 0.000000% deviation).

Verifies on live Apple M5 Ultra Metal 4.1 silicon:
  1. Canonical v41_metal41_abi.h single source of truth across C++20, MSL 4.1, & Python +
     single-pass MTL4Compiler compile (no redundant double compile) + lightweight default_device_name().
  2. MTL4Archive PSO binary cache reload asserting loaded_from_archive is True for 6/6 pipelines.
  3. 25 <= 32 MTLResidencySet Arena (no placeholder production path, runtime_commit_count tracked,
     TOCTOU-safe >= 1.0 s idle-only refresh, transactional mid-loop rollback on Hybrid KV failure,
     strict Un-map-Before-Grow 7->1 Engram detach BEFORE 3->9 KV grow, and 32+10=42 multi-queue).
  4. Single MTL4CommandBuffer + triple-buffered 256 KiB StepDescriptor (768 KiB) + startup
     StaticOpArgsTable[960] with exact op/static checksum verification, safe last_token_only guard,
     and CPU enqueue_ms < 0.20 ms.
  5. >= 960 GB/s full-entropy SplitMix64 PRNG uint4 x 4 DRAM streaming at 4,096 TGs (13.04 GB).
  6. <= 160-TG persistent coherent(device) super-op cross-die barriers (exact + < 1.90 us/step).
  7. Live > 4 GiB (5 GiB) chunked <= 2 GiB Metal 4 & Metal 3 copyFromBuffer:/fillBuffer: canaries PASS.
  8. MAP_SHARED mmap + newBufferWithBytesNoCopy: 2-phase loader with exact per-page xor_checksum,
     mincore_after_pct == 100.0, and strict MAP_PRIVATE rejection.
  9. DEV-02 UAF fix: RAII LoadedChunkHandle retains resident Metal buffers after return, verified
     post-gc.collect() via BOTH exact disk SHA-256 parity AND live Metal 4.1 GPU readback!
 10. DEV-16: 36T ARM64 NEON C4 scale & SplitZip-12b lossless pack-on-load (0 bit diffs across all
     65,536 BF16 patterns!), default disk-stream Engram posture + bottleneck-gated RAM promotion,
     and async Phase 2 Engram loading on direct unpacked .safetensors.
"""

from __future__ import annotations

import gc
import hashlib
import json
import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest

from omlx.patches.deepseek_v41.metal41_engine import (
    _SHADERS_DIR,
    EXPECTED_ABI_CONSTANTS,
    DeepSeekV41Metal41Engine,
    is_safe_last_token_only,
    plan_safetensors_two_phase,
)

pytestmark = pytest.mark.gpu

ACTIVE_CHECKPOINT = Path(
    "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"
)


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    archive_dir = tmp_path_factory.mktemp("v41_p1_archives")
    eng = DeepSeekV41Metal41Engine(
        activation_scratch_bytes=8 << 20,
        archive_dir=archive_dir,
        engram_posture="disk_stream",
    )
    try:
        yield eng
    finally:
        eng.close()


def test_abi_single_source_of_truth_and_msl41_compile(engine: DeepSeekV41Metal41Engine):
    abi = engine.abi_info()
    for key, expected in EXPECTED_ABI_CONSTANTS.items():
        assert abi[key] == expected, f"ABI mismatch for {key}: {abi[key]} != {expected}"

    # Verify lightweight static device name query matches live runtime device name
    assert engine.ext.default_device_name() == engine.runtime.device_name()
    assert "Apple" in engine.runtime.device_name()

    # NP-1: Production engine MUST NOT allocate dead 15.334 MiB StepDispatcher!
    assert not hasattr(engine, "dispatcher")
    tmp_disp = engine.ext.StepDispatcher(engine.runtime, 8 << 20)
    try:
        step_desc_ring_b = tmp_disp.step_descriptor_ring_bytes()
        static_ops_b = tmp_disp.static_ops_table_bytes()
        assert step_desc_ring_b == 3 * 262_144
        assert static_ops_b == 61_440
    finally:
        tmp_disp.close()

    # Production startup does single-pass MTL4Compiler compile (no redundant double compile!)
    cm = engine.compile_receipts["p1_barriers_common"]
    assert cm["ok"] is True
    assert cm["used_math_mode_safe"] is True
    assert cm["verified_device_new_library"] is False

    # Explicit cross-check via MTLDevice::newLibraryWithSource: also passes cleanly
    cm_dual = engine.runtime.compile_metal_file(
        str(_SHADERS_DIR / "p1_barriers_common.metal"),
        "p1_barriers_common_device_check",
        math_mode_safe=True,
        also_verify_device_library=True,
    )
    assert cm_dual["ok"] is True
    assert cm_dual["verified_device_new_library"] is True

    for fn_name, persistent in DeepSeekV41Metal41Engine.P1_PIPELINES:
        pm = engine.pipeline_receipts[fn_name]
        assert pm["ok"] is True
        assert pm["persistent"] is persistent
        assert pm["thread_execution_width"] == 32

    print(
        f"[P1-ABI] device={engine.runtime.device_name()} "
        f"compile_ms={cm['compile_ms']:.2f} "
        f"step_desc_ring={step_desc_ring_b}B "
        f"static_ops={static_ops_b}B"
    )


def test_mtl4_archive_pso_cache_reload(engine: DeepSeekV41Metal41Engine):
    arch = engine.archive_path
    assert arch is not None and arch.is_file(), f"MTL4Archive was not saved at {arch}"
    assert arch.stat().st_size > 0

    with DeepSeekV41Metal41Engine(
        activation_scratch_bytes=1 << 20,
        archive_dir=arch.parent,
        engram_posture="disk_stream",
    ) as warm_eng:
        assert warm_eng.runtime.has_loaded_archive() is True
        for fn_name, _ in DeepSeekV41Metal41Engine.P1_PIPELINES:
            pm = warm_eng.pipeline_receipts[fn_name]
            assert pm["ok"] is True
            # DEV-18: strictly assert every PSO actually came from MTL4Archive binary cache!
            assert pm["loaded_from_archive"] is True, (
                f"Expected {fn_name} to load from MTL4Archive, got loaded_from_archive=False"
            )
        print(
            f"[P1-ARCHIVE] path={arch.name} size={arch.stat().st_size}B "
            f"all_6_loaded_from_archive=True warm_build_ms="
            f"{ {k: round(v['build_ms'], 3) for k, v in warm_eng.pipeline_receipts.items()} }"
        )


def test_25_set_residency_arena_unmap_before_grow_rollback_and_idle_refresh(
    engine: DeepSeekV41Metal41Engine,
):
    # 1. Verify disk-stream opt-out plan vs canonical full-RAM NP-10 24/32 plan
    plan_disk = engine.canonical_residency_plan(high_kv_b2_mode=False, disk_stream_engram=True)
    assert plan_disk["num_sets"] == 24
    assert (plan_disk["mode_flags"] & 0x3) == 2  # kEngramHybridSsd (bits[1:0])
    assert (plan_disk["mode_flags"] & (1 << 2)) != 0  # bit2: DSpark MTP co-resident in Set 12
    assert plan_disk["free_kv_headroom_bytes"] > (190 << 30)  # ~197.73 GiB free KV!

    plan_ram = engine.canonical_residency_plan(high_kv_b2_mode=False, disk_stream_engram=False)
    assert plan_ram["num_sets"] == 24
    assert plan_ram["max_set_bytes_limit"] == (23 << 30)
    assert plan_ram["max_blit_chunk_limit"] == (2 << 30)
    active_entries = [e for e in plan_ram["entries"] if e["active_on_queue"] == 1]
    assert len(active_entries) == 24
    max_plan_set_gib = max(e["total_bytes"] for e in active_entries) / (1 << 30)
    assert max_plan_set_gib <= 22.61, f"Canonical set exceeded 22.60 GiB: {max_plan_set_gib:.3f}"

    # 2. Verify production attach_25_set_arena rejects empty placeholder specs (DEV-18)
    with pytest.raises(RuntimeError, match="placeholder"):
        engine.runtime.attach_25_set_arena([])

    # 3. Attach explicit synthetic NP-10 24/32 test arena (12 MoE + 1 Dense + 7 Engram + 3 KV/Idx+State32 + 1 Scratch; Set 23 free!)
    try:
        st = engine.runtime.test_attach_synthetic_25_set_arena(65536)
        assert st["active_sets_on_queue"] == 24
        assert st["max_residency_sets"] == 32
        assert st["moe_active_sets"] == 12
        assert st["dense_active_sets"] == 1
        assert st["engram_active_sets"] == 7
        assert st["kv_idx_active_sets"] == 3
        assert st["state_pool_active_sets"] == 0
        assert st["scratch_active_sets"] == 1
        assert st["unmap_before_grow_state"] == 0
        # DEV-16: runtime_commit_count MUST accurately track [rs commit] calls (no longer hardcoded 0!)
        assert st["runtime_commit_count"] >= 24

        # 4. Verify >= 1.0 s idle-only [rs requestResidency] refresh (#4609) with ZERO extra [rs commit]!
        commits_before_idle = st["runtime_commit_count"]
        engine.runtime.test_rewind_last_activity_seconds(0.0)
        before_refresh = engine.residency_stats()["idle_refresh_count"]
        assert engine.runtime.refresh_residency_if_idle(1.0) is False
        assert engine.residency_stats()["idle_refresh_count"] == before_refresh
        engine.runtime.test_rewind_last_activity_seconds(1.25)
        assert engine.runtime.refresh_residency_if_idle(1.0) is True
        st_ref = engine.residency_stats()
        assert st_ref["idle_refresh_count"] == before_refresh + 1
        assert st_ref["runtime_commit_count"] == commits_before_idle  # Zero [rs commit] on idle refresh!

        # 5. DEV-16: Verify transactional rollback on mid-loop failure in transition_to_hybrid_ssd!
        engine.runtime.test_inject_hybrid_kv_failure_at_index(2)
        with pytest.raises(RuntimeError, match="injected mid-loop Hybrid KV failure"):
            engine.runtime.transition_to_hybrid_ssd([65536] * 6)
        st_rb = engine.residency_stats()
        assert st_rb["unmap_before_grow_state"] == 0, "State stuck at 1u after mid-loop failure!"
        assert st_rb["active_sets_on_queue"] == 24
        assert st_rb["engram_active_sets"] == 7
        assert st_rb["kv_idx_active_sets"] == 3
        assert st_rb["peak_active_sets_observed"] <= 24 <= 32

        # 6. Verify strict Un-map-Before-Grow transition at KV > 42 GiB
        st_hyb = engine.update_kv_pressure(43 << 30, extra_kv_slab_bytes=65536)
        assert st_hyb["transitioned"] is True
        assert st_hyb["unmap_before_grow_state"] == 2
        assert st_hyb["engram_mode"] == 2
        assert st_hyb["engram_active_sets"] == 1
        assert st_hyb["kv_idx_active_sets"] == 9
        assert st_hyb["active_sets_on_queue"] == 24
        assert st_hyb["detach_preceded_grow"] is True
        assert st_hyb["min_active_sets_during_last_transition"] == 18
        assert st_hyb["peak_active_sets_observed"] <= 24 <= 32
        assert engine.engram_posture == "disk_stream"

        # 7. Hysteresis band (38 GiB stays in Hybrid SSD)
        st_hyst = engine.update_kv_pressure(38 << 30)
        assert st_hyst["transitioned"] is False
        assert st_hyst["unmap_before_grow_state"] == 2

        # 7b. DEV-06: Verify mid-loop Phase 2 rollback in transition_to_full_ram!
        engine.runtime.test_inject_full_ram_failure_at_index(2)
        with pytest.raises(RuntimeError, match="injected mid-loop Full-RAM"):
            engine.runtime.transition_to_full_ram()
        st_rb_ram = engine.residency_stats()
        assert st_rb_ram["unmap_before_grow_state"] == 2, (
            "State corrupted after mid-loop transition_to_full_ram failure!"
        )
        assert st_rb_ram["active_sets_on_queue"] == 24
        assert st_rb_ram["engram_active_sets"] == 1
        assert st_rb_ram["kv_idx_active_sets"] == 9
        assert st_rb_ram["peak_active_sets_observed"] <= 24 <= 32

        # 8. Symmetric revert at KV <= 36 GiB (zero extra [rs commit] needed for re-attaching Engram!)
        commits_before_revert = st_rb_ram["runtime_commit_count"]
        st_ram = engine.update_kv_pressure(35 << 30)
        assert st_ram["transitioned"] is True
        assert st_ram["unmap_before_grow_state"] == 0
        assert st_ram["engram_active_sets"] == 7
        assert st_ram["kv_idx_active_sets"] == 3
        assert st_ram["active_sets_on_queue"] == 24
        assert st_ram["min_active_sets_during_last_transition"] == 18
        assert st_ram["runtime_commit_count"] == commits_before_revert
        assert engine.engram_posture == "ram_ecf4"

        # 9. Multi-queue coexistence (32 q4 + 10 q3 = 42 sets, 0 SIGABRT)
        mq = engine.runtime.verify_multiqueue_coexistence(32, 10)
        assert mq["ok"] is True
        assert mq["pass_no_sigabrt"] is True
        assert mq["total_active_sets"] == 42
    finally:
        # Always restore clean 25-set arena even if an assertion above fails (NP-1: no dead engine.dispatcher!)
        engine.runtime.test_attach_synthetic_25_set_arena(65536)

    print(
        f"[P1-RESIDENCY] sets={st['active_sets_on_queue']}/32 max_plan_gib={max_plan_set_gib:.3f} "
        f"commits={st_ram['runtime_commit_count']} hybrid_rb=OK full_ram_rb=OK "
        f"hybrid_min_active={st_hyb['min_active_sets_during_last_transition']} "
        f"peak={st_ram['peak_active_sets_observed']} mq_42_pass={mq['pass_no_sigabrt']}"
    )


def test_single_cb_step_dispatcher_checksums_guard_and_enqueue_latency(
    engine: DeepSeekV41Metal41Engine,
):
    assert not hasattr(engine, "dispatcher")
    disp = engine.ext.StepDispatcher(engine.runtime, 8 << 20)
    assert disp.is_ready() is True
    try:
        # Configure startup StaticOpArgsTable[960] entries ([[buffer(1)]])
        for layer in range(40):
            for slot in range(24):
                disp.configure_static_op(
                    layer_idx=layer,
                    op_slot=slot,
                    weight_ptr=0x10000 + layer * 4096 + slot * 64,
                    scale_ptr=0x20000 + layer * 256,
                    n_dim=5120,
                    k_dim=5120,
                    op_kind=slot,
                )

        # Enforce hard <= 160-TG guard on persistent super-ops
        with pytest.raises(RuntimeError, match="kMaxPersistentTGs"):
            disp.add_dispatch(
                "v41_p1_persist_barrier_verify",
                grid_x=161,
                tg_x=256,
                op_idx=0,
                persistent=True,
            )

        # Register a 39-op (odd count!) single-CB plan and compute EXACT non-zero expected GPU checksums (DEV-18!)
        disp.clear_plan()
        n_verify_ops = 39
        expected_op_chk = 0
        expected_sta_chk = 0
        mask32 = 0xFFFFFFFF
        for i in range(n_verify_ops):
            disp.add_dispatch(
                "v41_p1_step_dispatch_verify",
                grid_x=1,
                tg_x=32,
                op_idx=i,
                barrier_after=(i < n_verify_ops - 1),
            )
            m_or_b = 1
            n_dim = 5120
            k_dim = 5120
            li = i % 40
            si = i % 24
            dyn_chk = (m_or_b ^ ((n_dim * 2654435761) & mask32) ^ k_dim ^ li ^ si) & mask32
            sta_chk = (n_dim ^ ((k_dim * 40503) & mask32) ^ li ^ si ^ 113 ^ 112 ^ 128) & mask32
            expected_op_chk ^= dyn_chk
            expected_sta_chk ^= sta_chk
        assert expected_op_chk != 0 and expected_sta_chk != 0

        commits_before_steps = engine.residency_stats()["runtime_commit_count"]
        test_in_ptr = 0x1000000000001110
        test_logits_ptr = 0x2000000000002220
        test_img_ptr = 0x3000000000003330
        test_rope_ptr = 0x4000000000004440
        expected_io_xor = test_in_ptr ^ test_logits_ptr ^ test_img_ptr ^ test_rope_ptr

        seen_slots = []
        for step_id in range(1, 7):
            res = disp.submit_step(
                step_id=step_id,
                batch_size_b=1,
                total_tokens_m=1,
                is_prefill=False,
                lm_head_mode=0,
                engram_mode=2,
                last_token_only=False,
                num_dynamic_ops=n_verify_ops,
                input_ids_gpu_ptr=test_in_ptr,
                logits_out_gpu_ptr=test_logits_ptr,
                image_mask_gpu_ptr=test_img_ptr,
                rope_pos_gpu_ptr=test_rope_ptr,
                wait_for_completion=True,
                collect_gpu_timing=True,
            )
            assert res["ok"] is True
            assert res["diag_magic"] == 0x4D34315634314142
            assert res["diag_step_id"] == step_id
            assert res["diag_io_ptrs_xor"] == expected_io_xor
            assert res["diag_slot_idx"] == res["slot_idx"]
            assert res["diag_num_ops"] == n_verify_ops
            assert res["diag_dispatch_count"] == n_verify_ops
            assert res["diag_op_checksum"] == expected_op_chk
            assert res["diag_static_checksum"] == expected_sta_chk
            seen_slots.append(res["slot_idx"])
        assert seen_slots == [0, 1, 2, 0, 1, 2]
        # Verify StepDispatcher default engram_mode == kEngramEcf4BitPackRam (0) directly on C++ binding!
        r_def = disp.submit_step(step_id=99, num_dynamic_ops=n_verify_ops)
        assert r_def["ok"] is True
        assert r_def["diag_engram_mode"] == 0
        assert engine.residency_stats()["runtime_commit_count"] == commits_before_steps

        # DEV-16: Verify safe last_token_only guard directly (NP-1 deleted dead engine wrapper)!
        assert is_safe_last_token_only(last_token_only=True) is True
        for unsafe_kwargs in (
            {"capture": True},
            {"return_hidden": True},
            {"verify_states": object()},
            {"drafter": object()},
            {"echo": True},
            {"prompt_logprobs": 5},
            {"padded": True},
        ):
            assert is_safe_last_token_only(last_token_only=True, **unsafe_kwargs) is False, (
                f"last_token_only guard failed for {unsafe_kwargs}"
            )

        # Benchmark pure CPU enqueue latency across 400 dispatches + 200 barriers (< 0.20 ms gate!)
        eb = disp.benchmark_enqueue_latency(
            num_dispatches=400, num_barriers=200, iters=200
        )
        assert eb["ok"] is True
        assert eb["enqueue_med_ms"] < 0.20, (
            f"CPU enqueue median {eb['enqueue_med_ms']:.4f} ms >= 0.20 ms v3 gate!"
        )
        print(
            f"[P1-ENQUEUE] dispatches={eb['num_dispatches']} barriers={eb['num_barriers']} "
            f"min={eb['enqueue_min_ms']:.4f}ms med={eb['enqueue_med_ms']:.4f}ms "
            f"p95={eb['enqueue_p95_ms']:.4f}ms op_chk=0x{expected_op_chk:08x} "
            f"sta_chk=0x{expected_sta_chk:08x} lto_guard=OK"
        )
    finally:
        disp.close()


def test_prng_streaming_bandwidth_ge_960_gbs(engine: DeepSeekV41Metal41Engine):
    bw = engine.runtime.benchmark_prng_stream(
        total_bytes=13_041_664_000,
        num_slabs=10,
        num_tgs=4096,
        tg_size=256,
        warmup=3,
        iters=8,
    )
    assert bw["ok"] is True, bw["error"]
    assert bw["nonzero"] is True
    assert bw["gpu_med_gbs"] >= 960.0, (
        f"PRNG uint4x4 streaming bandwidth {bw['gpu_med_gbs']:.2f} GB/s < 960 GB/s v3 gate!"
    )
    print(
        f"[P1-PRNG-BW] total_gb={bw['total_bytes']/1e9:.3f} slabs={bw['num_slabs']} "
        f"tgs={bw['num_tgs']} gpu_med_ms={bw['gpu_med_ms']:.3f} "
        f"gpu_med_gbs={bw['gpu_med_gbs']:.2f} gpu_peak_gbs={bw['gpu_peak_gbs']:.2f} "
        f"wall_med_gbs={bw['wall_med_gbs']:.2f}"
    )


def test_coherent_device_persistent_barriers_160tg(engine: DeepSeekV41Metal41Engine):
    bad = engine.runtime.benchmark_coherent_barriers(
        num_tgs=161, n_rounds=16, payload_bytes=4096, warmup=0, iters=1
    )
    assert bad["ok"] is False

    cb = engine.runtime.benchmark_coherent_barriers(
        num_tgs=160, n_rounds=560, payload_bytes=16384, warmup=4, iters=8
    )
    assert cb["ok"] is True, cb["error"]
    assert cb["cross_die_exact"] is True
    assert cb["matched"] == cb["expected"] == 4096
    assert cb["us_per_step"] < 1.90, f"coherent(device) barrier too slow: {cb['us_per_step']:.3f} us"
    print(
        f"[P1-COHERENT-BAR] tgs={cb['num_tgs']} rounds={cb['n_rounds']} "
        f"gpu_med_ms={cb['gpu_med_ms']:.3f} us_per_step={cb['us_per_step']:.3f} "
        f"cross_die_exact={cb['cross_die_exact']} ({cb['matched']}/{cb['expected']})"
    )


def test_gt4gib_chunked_copy_and_fill_canaries(engine: DeepSeekV41Metal41Engine):
    res = engine.runtime.verify_gt4gib_copy_fill_canaries(5 << 30)
    assert res["ok"] is True, res["error"]
    assert res["mtl4_copy_chunks"] == 3
    assert res["mtl4_fill_chunks"] == 3
    assert res["mtl3_copy_chunks"] == 3
    assert res["mtl3_fill_chunks"] == 3
    assert res["mtl4_copy_pass"] is True
    assert res["mtl4_fill_pass"] is True
    assert res["mtl3_copy_pass"] is True
    assert res["mtl3_fill_pass"] is True
    assert res["mtl4_copy_cpu_val"] == 0xCAFEBABE
    assert res["mtl4_copy_gpu_val"] == 0xCAFEBABE
    assert res["mtl4_fill_cpu_val"] == 0x5A5A5A5A
    assert res["mtl4_fill_gpu_val"] == 0x5A5A5A5A
    assert res["mtl3_copy_cpu_val"] == 0xDEADBEEF
    assert res["mtl3_fill_cpu_val"] == 0xA5A5A5A5
    print(
        f"[P1-GT4GIB-CANARY] buf_gib={res['buffer_bytes']/(1<<30):.1f} "
        f"offset=0x{res['canary_offset']:x} "
        f"m4_copy=0x{res['mtl4_copy_gpu_val']:08x} m4_fill=0x{res['mtl4_fill_gpu_val']:08x} "
        f"m3_copy=0x{res['mtl3_copy_cpu_val']:08x} m3_fill=0x{res['mtl3_fill_cpu_val']:08x} ALL_PASS"
    )


def test_map_shared_mmap_two_phase_loader_checksum_mincore_and_ban_map_private(
    engine: DeepSeekV41Metal41Engine,
):
    ext = engine.ext
    abi = engine.abi_info()

    priv_chk = ext.validate_mmap_flags(abi["MAP_PRIVATE"])
    assert priv_chk["ok"] is False
    assert "BANNED" in priv_chk["error"]
    assert ext.validate_mmap_flags(abi["MAP_SHARED"])["ok"] is True

    # Build slabs with unique per-16KiB-page first uint32 word so GPU XOR checksum is deterministic & non-zero!
    def _make_patterned_slab(n_pages: int, seed: int) -> tuple[bytes, int]:
        arr = np.zeros((n_pages, 4096), dtype=np.uint32)
        words = np.array(
            [((pg * 0x9E3779B9) ^ seed) & 0xFFFFFFFF for pg in range(n_pages)], dtype=np.uint32
        )
        arr[:, 0] = words
        arr[:, 1] = 0xCAFEBABE
        xor_expected = 0
        for w in words.tolist():
            xor_expected ^= w
        return arr.tobytes(), xor_expected

    slab0_data, xor0_expected = _make_patterned_slab(257, 0x13579BDF)   # odd page count -> ~4.01 MiB
    slab12_data, _ = _make_patterned_slab(129, 0x2468ACE0)              # ~2.01 MiB
    slab13_data, xor13_expected = _make_patterned_slab(513, 0xFEEDFACE) # ~8.01 MiB
    assert xor0_expected != 0 and xor13_expected != 0

    with tempfile.TemporaryDirectory(prefix="v41_p1_arena_") as td:
        arena_path = Path(td) / "test_model.omlx_v41_arena"
        ext.write_arena_file(
            str(arena_path),
            [
                {"slab_id": 0, "role": 0, "layer_lo": 0, "layer_hi": 3, "data": slab0_data},
                {"slab_id": 12, "role": 1, "layer_lo": 0, "layer_hi": 40, "data": slab12_data},
                {"slab_id": 13, "role": 2, "layer_lo": 1, "layer_hi": 1, "data": slab13_data},
            ],
            use_nocache=True,
        )

        with pytest.raises(ValueError, match="MAP_PRIVATE"):
            engine.runtime.map_file_shared_nocopy(
                str(arena_path),
                file_offset=16384,
                byte_length=len(slab0_data),
                slab_id=0,
                role=0,
                mmap_flags=abi["MAP_PRIVATE"],
            )

        # DEV-11: Default load_arena returns non-blocking ArenaLoadHandle IMMEDIATELY after Phase 1
        # with verify_sha256=False (zero synchronous CC_SHA256 on Phase 1 TTFT critical path!).
        ah_fast = engine.load_arena(arena_path)  # default verify_sha256=False, wait_engram=False
        p1_fast = ah_fast.phase1_result()
        assert p1_fast["ok"] is True
        assert p1_fast["phase1_slabs"] == 2
        for s in p1_fast["slabs"]:
            assert s["non_nil"] is True
            assert s["sha256_verified"] is False
            assert s["sha256_s"] == 0.0
        res_fast = ah_fast.wait_engram_ready()
        assert res_fast["ok"] is True
        assert res_fast["phase1_slabs"] == 2
        assert res_fast["phase2_slabs"] == 1

        # Optional async background SHA-256 verification (still off Phase 1 critical path!)
        ah_sha = engine.load_arena(arena_path, verify_sha256=True, wait_engram=False)
        p1_sha = ah_sha.phase1_result()
        assert p1_sha["ok"] is True
        for s in p1_sha["slabs"]:
            # Phase 1 did NOT block on synchronous SHA-256!
            assert s["sha256_verified"] is False
        res = ah_sha.wait_engram_ready()
        assert res["ok"] is True
        assert res["phase1_slabs"] == 2
        assert res["phase2_slabs"] == 1
        for s in res["slabs"]:
            assert s["non_nil"] is True
            assert s["sha256_verified"] is True
            assert s["gpu_address"] != 0

        # DEV-18: Verify EXACT GPU xor_checksum AND 100.0% mincore residency after GPU page touch!
        t0 = engine.runtime.gpu_touch_slab(0)
        t13 = engine.runtime.gpu_touch_slab(13)
        assert t0["xor_checksum"] == xor0_expected, (
            f"slab 0 GPU xor_checksum 0x{t0['xor_checksum']:08x} != expected 0x{xor0_expected:08x}"
        )
        assert t13["xor_checksum"] == xor13_expected, (
            f"slab 13 GPU xor_checksum 0x{t13['xor_checksum']:08x} != expected 0x{xor13_expected:08x}"
        )
        assert t0["mincore_after_pct"] == 100.0
        assert t13["mincore_after_pct"] == 100.0

        # Detach mapped slabs cleanly before temp file unlinks (NP-1: no dead engine.dispatcher!)
        engine.runtime.test_attach_synthetic_25_set_arena(65536)

        print(
            f"[P1-MMAP-ARENA] xor0=0x{t0['xor_checksum']:08x} xor13=0x{t13['xor_checksum']:08x} "
            f"mincore=({t0['mincore_after_pct']:.1f}%,{t13['mincore_after_pct']:.1f}%) "
            f"gpu_touch_ms=({t0['elapsed_ms']:.2f},{t13['elapsed_ms']:.2f})"
        )


def test_dev02_loaded_chunk_handle_gpu_readback_and_sha256_no_uaf(
    engine: DeepSeekV41Metal41Engine,
):
    if not (ACTIVE_CHECKPOINT / "model.safetensors.index.json").is_file():
        pytest.skip(f"Active checkpoint not present at {ACTIVE_CHECKPOINT}")

    plan = plan_safetensors_two_phase(ACTIVE_CHECKPOINT)
    first_shard = plan.backbone_shards[0]
    first_keys = plan.backbone_tensors[first_shard][:4]
    shard_path = ACTIVE_CHECKPOINT / first_shard

    # Load into RAII LoadedChunkHandle (DEV-02: buffers stay retained & resident on q4!)
    handle = engine.load_safetensors_shard_nocache(
        shard_path,
        tensor_filter=first_keys,
        max_chunk_bytes=2 << 30,
    )
    try:
        # Force GC & memory allocation pressure to verify zero use-after-free!
        gc.collect()
        _pressure = [bytearray(1 << 20) for _ in range(16)]
        del _pressure
        gc.collect()

        assert handle.is_resident is True
        assert handle.is_closed is False
        assert handle.tensor_count == len(first_keys)
        assert handle.total_bytes_loaded > 0
        assert handle.max_chunk_bytes_used <= (2 << 30)
        assert all(addr != 0 for addr in handle.buffer_gpu_addresses)

        # Read the exact same first tensor directly from disk and compare BOTH SHA-256 AND live GPU readback!
        tmeta = handle.tensors[0]
        bidx = tmeta["buffer_index"]
        boff = tmeta["buffer_offset"]
        tbytes = tmeta["bytes"]
        assert tbytes >= 16

        with open(shard_path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            data_base = 8 + hdr_len
            f.seek(data_base + tmeta["data_begin"])
            disk_bytes = f.read(tbytes)
        assert len(disk_bytes) == tbytes

        # 1. Exact SHA-256 parity on retained buffer contents!
        buf_bytes = handle.read_bytes(bidx, boff, tbytes)
        disk_sha = hashlib.sha256(disk_bytes).hexdigest()
        mem_sha = hashlib.sha256(buf_bytes).hexdigest()
        assert mem_sha == disk_sha, f"SHA-256 mismatch: {mem_sha} != {disk_sha}"
        if boff == 0 and tbytes == handle.buffer_lengths[bidx]:
            assert handle.sha256_hex(bidx, tbytes) == disk_sha

        # 2. Live Metal 4.1 GPU readback via v41_p1_read_u32_at_offset at start, middle, and tail!
        check_offsets = [0, ((tbytes // 2) & ~3), ((tbytes - 4) & ~3)]
        gpu_words = []
        for rel_off in check_offsets:
            expected_u32 = struct.unpack_from("<I", disk_bytes, rel_off)[0]
            gpu_u32 = engine.runtime.gpu_read_u32_from_handle(handle, bidx, boff + rel_off)
            assert gpu_u32 == expected_u32, (
                f"GPU readback mismatch at offset {rel_off}: 0x{gpu_u32:08x} != 0x{expected_u32:08x}"
            )
            gpu_words.append(f"0x{gpu_u32:08x}")

        print(
            f"[P1-DEV02-RAII] shard={first_shard} tensor={tmeta['name']} "
            f"bytes={tbytes} sha256={disk_sha[:16]}... "
            f"gpu_readback_exact={gpu_words} gb_s={handle.gb_s:.2f}"
        )
    finally:
        handle.close()
        assert handle.is_closed is True
        assert handle.is_resident is False


def test_dev16_neon_36t_pack_on_load_and_disk_stream_engram_async_phase2(
    engine: DeepSeekV41Metal41Engine,
):
    # 1. Verify 36T ARM64 NEON C4 4-bit scale packer (16 MiB raw UE8M0 scales -> 8 MiB packed, 0 bit errors!)
    rng = np.random.default_rng(42)
    raw_c4 = rng.integers(113, 129, size=16 * 1024 * 1024, dtype=np.uint8)
    r_c4 = engine.pack_c4_scales_neon_36t(raw_c4.tobytes(), c4_exp_base=113, num_threads=36)
    assert r_c4["ok"] is True
    assert r_c4["escape_count"] == 0
    assert r_c4["packed_bytes"] == raw_c4.size // 2
    pk = np.frombuffer(r_c4["packed"], dtype=np.uint8)
    unpacked_even = (pk & 0x0F).astype(np.uint8) + 113
    unpacked_odd = ((pk >> 4) & 0x0F).astype(np.uint8) + 113
    reconstructed = np.empty_like(raw_c4)
    reconstructed[0::2] = unpacked_even
    reconstructed[1::2] = unpacked_odd
    assert np.array_equal(reconstructed, raw_c4), "36T NEON C4 scale unpack mismatch!"

    # DEV-11: Strict out-of-range rejection in pack_c4_scales_neon_36t (ZERO silent d & 0x0F truncation!)
    raw_with_esc = raw_c4[:1024].copy()
    raw_with_esc[7] = 112
    raw_with_esc[513] = 129
    with pytest.raises(ValueError, match="DEV-11 C4 scale range overflow"):
        engine.pack_c4_scales_neon_36t(raw_with_esc.tobytes(), c4_exp_base=113, num_threads=4)

    # DEV-11: Verify 36T ARM64 NEON 128B C4 MoE tile swizzle packer for BOTH W13 (32+32=64 rows) & W2 (64 rows)!
    def _verify_c4_swizzle_layout(is_w13: bool) -> dict:
        E, N_rows, K = 2, (64 if is_w13 else 128), 256
        w1_fp4 = rng.integers(0, 256, size=(E, N_rows, K // 2), dtype=np.uint8)
        w1_sc = rng.integers(113, 129, size=(E, N_rows, K // 32), dtype=np.uint8)
        w3_fp4 = rng.integers(0, 256, size=(E, N_rows, K // 2), dtype=np.uint8) if is_w13 else np.empty(0, dtype=np.uint8)
        w3_sc = rng.integers(113, 129, size=(E, N_rows, K // 32), dtype=np.uint8) if is_w13 else np.empty(0, dtype=np.uint8)
        res_sw = engine.pack_w13_w2_c4_swizzle_neon_36t(
            w1_fp4.tobytes(),
            w1_sc.tobytes(),
            w3_fp4=w3_fp4.tobytes(),
            w3_sc=w3_sc.tobytes(),
            num_experts=E,
            n_rows=N_rows,
            k_dim=K,
            is_w13=is_w13,
            c4_exp_base=113,
            num_threads=8,
        )
        nt = N_rows // 32 if is_w13 else N_rows // 64
        kt = K // 128
        assert res_sw["ok"] is True
        assert res_sw["nt"] == nt and res_sw["kt"] == kt
        assert res_sw["total_tiles"] == E * nt * kt
        assert res_sw["output_bytes"] == E * nt * kt * 4224
        packed = np.frombuffer(res_sw["packed_tiles"], dtype=np.uint8).reshape(E, nt, kt, 4224)
        for e in range(E):
            for t_n in range(nt):
                for t_k in range(kt):
                    tile = packed[e, t_n, t_k]
                    sc_part = tile[:128].reshape(64, 2)
                    fp4_part = tile[128:].reshape(64, 64)
                    for r in range(64):
                        if is_w13:
                            if r < 32:
                                exp_fp4 = w1_fp4[e, t_n * 32 + r, t_k * 64 : (t_k + 1) * 64]
                                exp_sc = w1_sc[e, t_n * 32 + r, t_k * 4 : (t_k + 1) * 4]
                            else:
                                exp_fp4 = w3_fp4[e, t_n * 32 + (r - 32), t_k * 64 : (t_k + 1) * 64]
                                exp_sc = w3_sc[e, t_n * 32 + (r - 32), t_k * 4 : (t_k + 1) * 4]
                        else:
                            exp_fp4 = w1_fp4[e, t_n * 64 + r, t_k * 64 : (t_k + 1) * 64]
                            exp_sc = w1_sc[e, t_n * 64 + r, t_k * 4 : (t_k + 1) * 4]
                        assert np.array_equal(fp4_part[r], exp_fp4)
                        sc0 = (sc_part[r, 0] & 0x0F) + 113
                        sc1 = ((sc_part[r, 0] >> 4) & 0x0F) + 113
                        sc2 = (sc_part[r, 1] & 0x0F) + 113
                        sc3 = ((sc_part[r, 1] >> 4) & 0x0F) + 113
                        assert [sc0, sc1, sc2, sc3] == exp_sc.tolist()
        # Out-of-range scale in W13/W2 MUST also be rejected cleanly!
        bad_sc = w1_sc.copy()
        bad_sc[0, 0, 0] = 130
        with pytest.raises(ValueError, match="DEV-11 C4 swizzle scale overflow"):
            engine.pack_w13_w2_c4_swizzle_neon_36t(
                w1_fp4.tobytes(),
                bad_sc.tobytes(),
                w3_fp4=w3_fp4.tobytes(),
                w3_sc=w3_sc.tobytes(),
                num_experts=E,
                n_rows=N_rows,
                k_dim=K,
                is_w13=is_w13,
                c4_exp_base=113,
                num_threads=4,
            )
        return res_sw

    r_sw13 = _verify_c4_swizzle_layout(is_w13=True)
    r_sw2 = _verify_c4_swizzle_layout(is_w13=False)

    # 2. Verify 36T ARM64 NEON SplitZip-12b lossless packer across ALL 65,536 possible BF16 bit patterns!
    all_bf16 = np.arange(65536, dtype=np.uint16)
    tiled_bf16 = np.tile(all_bf16, 64)  # 4,194,304 BF16 elements (8 MiB)
    r_sz = engine.pack_splitzip12_bf16_neon_36t(tiled_bf16.tobytes(), exp_base=112, num_threads=36)
    assert r_sz["ok"] is True
    assert r_sz["num_elems"] == tiled_bf16.size
    exp4_pk = np.frombuffer(r_sz["exp4_pk"], dtype=np.uint8)
    sm_u8 = np.frombuffer(r_sz["sm_u8"], dtype=np.uint8)
    codes = np.empty(tiled_bf16.size, dtype=np.uint8)
    codes[0::2] = exp4_pk & 0x0F
    codes[1::2] = (exp4_pk >> 4) & 0x0F

    # Lossless decode: normal codes (0..14) reconstruct bf16 from (exp_base+code, sm_u8); code 15 patched from escapes!
    sign = ((sm_u8.astype(np.uint16) & 0x80) << 8)
    mant = (sm_u8.astype(np.uint16) & 0x7F)
    exp_rec = ((codes.astype(np.uint16) + 112) & 0xFF) << 7
    dec_bf16 = (sign | exp_rec | mant).astype(np.uint16)
    esc_idx = np.array(r_sz["esc_indices"], dtype=np.uint32)
    esc_val = np.array(r_sz["esc_vals"], dtype=np.uint16)
    dec_bf16[esc_idx] = esc_val
    mismatches = int(np.count_nonzero(dec_bf16 != tiled_bf16))
    assert mismatches == 0, f"SplitZip-12b 36T NEON lossless roundtrip had {mismatches} bit mismatches!"

    # DEV-11: Verify 36T ARM64 NEON 2D tiled SplitZip-12b encoder (`tile_esc_off` + packed `tile_esc_val` + row CSR)!
    rows2d, cols2d = 64, 256
    mat2d = rng.integers(0, 65536, size=(rows2d, cols2d), dtype=np.uint16)
    # Mix in mostly in-range exponents (112..126) + deliberate escapes (including 0, NaN, Inf)
    in_range_exp = rng.integers(112, 127, size=(rows2d, cols2d), dtype=np.uint16) << 7
    mat2d = (mat2d & 0x807F) | in_range_exp
    mat2d[0, 3] = 0x0000
    mat2d[17, 130] = 0x7F80
    mat2d[33, 255] = 0xFFFF
    mat2d[63, 127] = 0x3F80  # exp=127 (out of 112..126 -> escape!)

    r_szt = engine.pack_splitzip12_tile_esc_off_neon_36t(
        mat2d.tobytes(), rows=rows2d, cols=cols2d, exp_base=112, num_threads=8
    )
    assert r_szt["ok"] is True
    assert r_szt["tiles_r"] == 2 and r_szt["tiles_k"] == 2 and r_szt["total_tiles"] == 4
    tile_esc_off = r_szt["tile_esc_off"]
    tile_esc_val = r_szt["tile_esc_val"]
    row_esc_off = r_szt["row_esc_off"]
    row_esc_idx = r_szt["row_esc_idx"]
    row_esc_val = r_szt["row_esc_val"]
    assert len(tile_esc_off) == r_szt["total_tiles"] + 1
    assert tile_esc_off[-1] == r_szt["escape_count"] == len(tile_esc_val) == 4
    assert len(row_esc_off) == rows2d + 1
    assert row_esc_off[-1] == 4

    # Reconstruct 2D matrix losslessly via BOTH tile_esc_off/val AND row_esc_off/idx/val!
    e2_pk = np.frombuffer(r_szt["exp4_pk"], dtype=np.uint8)
    s2_u8 = np.frombuffer(r_szt["sm_u8"], dtype=np.uint8).reshape(rows2d, cols2d)
    c2 = np.empty(rows2d * cols2d, dtype=np.uint8)
    c2[0::2] = e2_pk & 0x0F
    c2[1::2] = (e2_pk >> 4) & 0x0F
    c2 = c2.reshape(rows2d, cols2d)
    base_dec = (
        ((s2_u8.astype(np.uint16) & 0x80) << 8)
        | (((c2.astype(np.uint16) + 112) & 0xFF) << 7)
        | (s2_u8.astype(np.uint16) & 0x7F)
    )
    # Path A: tile_esc_off/val (GEMM B>=17)
    dec_tile = base_dec.copy()
    for tr in range(r_szt["tiles_r"]):
        for tk in range(r_szt["tiles_k"]):
            tid = tr * r_szt["tiles_k"] + tk
            for idx in range(tile_esc_off[tid], tile_esc_off[tid + 1]):
                entry = tile_esc_val[idx]
                lr = (entry >> 24) & 0x1F
                lc = (entry >> 16) & 0x7F
                bf16_v = entry & 0xFFFF
                dec_tile[tr * 32 + lr, tk * 128 + lc] = bf16_v
    assert np.array_equal(dec_tile, mat2d), "SplitZip-12b 2D tile_esc_off decode mismatch!"
    # Path B: row_esc_off/idx/val (GEMV B=1..16)
    dec_row = base_dec.copy()
    for r in range(rows2d):
        for idx in range(row_esc_off[r], row_esc_off[r + 1]):
            dec_row[r, row_esc_idx[idx]] = row_esc_val[idx]
    assert np.array_equal(dec_row, mat2d), "SplitZip-12b 2D row_esc_off decode mismatch!"

    # 3. DEV-06: Verify explicit disk_stream posture, EMPTY arena promotion FAILS LOUDLY
    #    (never fake promoted=True!), and promotion succeeds ONLY when Engram sets 14..19 exist!
    with DeepSeekV41Metal41Engine(
        activation_scratch_bytes=1 << 20, archive_dir=None, engram_posture="disk_stream"
    ) as fresh_eng:
        assert fresh_eng.engram_posture == "disk_stream"
        # Not bottlenecked (0.35 ms < v4 B=1 default 0.5 ms) -> stays on disk!
        no_prom = fresh_eng.promote_engram_to_ram_if_bottlenecked(0.35)
        assert no_prom["promoted"] is False
        assert no_prom["threshold_ms"] == 0.5
        assert fresh_eng.engram_posture == "disk_stream"
        # Prefill M=2048 default threshold is 2.0 ms -> 1.5 ms stays on disk!
        no_prom_pf = fresh_eng.promote_engram_to_ram_if_bottlenecked(1.5, is_prefill=True)
        assert no_prom_pf["promoted"] is False
        assert no_prom_pf["threshold_ms"] == 2.0
        # Empty disk_stream arena MUST raise RuntimeError loudly when promotion is requested!
        with pytest.raises(RuntimeError, match="DEV-06 GUARD"):
            fresh_eng.promote_engram_to_ram_if_bottlenecked(2.4, active_kv_bytes=10 << 30)
        assert fresh_eng.engram_posture == "disk_stream"

        # Now allocate full 25-set arena -> switch to Hybrid SSD -> bottleneck promotion SUCCEEDS!
        fresh_eng.runtime.test_attach_synthetic_25_set_arena(65536)
        fresh_eng.runtime.transition_to_hybrid_ssd([65536] * 6)
        prom = fresh_eng.promote_engram_to_ram_if_bottlenecked(2.4, active_kv_bytes=10 << 30)
        assert prom["promoted"] is True
        assert fresh_eng.engram_posture == "ram_ecf4"
        assert prom["engram_active_sets"] == 7

        # Free extra arena slots cleanly before loading safetensors chunks (NP-1: no dead dispatcher!)
        fresh_eng.runtime.close()

    with DeepSeekV41Metal41Engine(
        activation_scratch_bytes=1 << 20, archive_dir=None, engram_posture="disk_stream"
    ) as fresh_eng:
        # 4. Direct unpacked .safetensors 2-phase loader:
        #    (a) Explicit disk_stream opt-out on real active checkpoint: zero Engram RAM lockup
        if (ACTIVE_CHECKPOINT / "model.safetensors.index.json").is_file():
            h_disk = fresh_eng.load_safetensors_checkpoint_two_phase(
                ACTIVE_CHECKPOINT,
                max_backbone_shards=1,
                max_tensors_per_shard=2,
                promote_engram_to_ram=False,
            )
            try:
                assert h_disk.engram_posture == "disk_stream"
                assert h_disk.phase2_future is None
                assert h_disk.phase1_bytes > 0
                assert h_disk.engram_ready() is True
            finally:
                h_disk.close()

        #    (b) Async Phase 2 background Engram load on a 2-shard unpacked .safetensors fixture
        with tempfile.TemporaryDirectory(prefix="v41_p2_async_st_") as td:
            td_path = Path(td)

            def _write_st(p: Path, tensors: dict[str, bytes]) -> None:
                hdr = {}
                off = 0
                payloads = []
                for k, b in tensors.items():
                    hdr[k] = {"dtype": "U8", "shape": [len(b)], "data_offsets": [off, off + len(b)]}
                    off += len(b)
                    payloads.append(b)
                hbytes = json.dumps(hdr).encode("utf-8")
                with open(p, "wb") as f:
                    f.write(struct.pack("<Q", len(hbytes)))
                    f.write(hbytes)
                    for b in payloads:
                        f.write(b)

            bb_bytes = (b"\xAB\xCD\xEF\x01" * 1024) * 256   # 1 MiB backbone tensor
            eng_bytes = (b"\x11\x22\x33\x44" * 1024) * 512  # 2 MiB engram tensor
            _write_st(td_path / "model-00001-of-00002.safetensors", {"model.layers.0.attn.wq_a.weight": bb_bytes})
            _write_st(td_path / "model-00002-of-00002.safetensors", {"model.layers.1.engram.embed.scales": eng_bytes})
            (td_path / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {
                    "model.layers.0.attn.wq_a.weight": "model-00001-of-00002.safetensors",
                    "model.layers.1.engram.embed.scales": "model-00002-of-00002.safetensors",
                    "mtp.layers.0.weight": "model-00001-of-00002.safetensors",
                }
            }))

            h_async = fresh_eng.load_safetensors_checkpoint_two_phase(
                td_path,
                promote_engram_to_ram=True,
                max_chunk_bytes=2 << 30,
            )
            try:
                assert h_async.engram_posture == "ram_ecf4_async"
                assert h_async.phase1_bytes == len(bb_bytes)
                assert h_async.phase2_future is not None
                p2_res = h_async.wait_engram_ready(timeout_s=30.0)
                assert p2_res["phase2_shards_loaded"] == 1
                assert p2_res["phase2_bytes"] == len(eng_bytes)
                assert len(h_async.phase2_handles) == 1
                eh = h_async.phase2_handles[0]
                assert eh.is_resident is True
                # DEV-18: async Phase 2 handle MUST be tracked in engine._owned_handles!
                assert eh in fresh_eng._owned_handles
                assert eh.sha256_hex(0, len(eng_bytes)) == hashlib.sha256(eng_bytes).hexdigest()
                # Live GPU readback on async-loaded Phase 2 Engram buffer!
                gpu_word = fresh_eng.runtime.gpu_read_u32_from_handle(eh, 0, 0)
                assert gpu_word == 0x44332211
            finally:
                h_async.close()

    print(
        f"[P1-DEV16-NEON36T] C4_16MiB={r_c4['elapsed_ms']:.2f}ms ({r_c4['gb_s']:.1f}GB/s, thr={r_c4['threads_used']}) "
        f"W13_tiles={r_sw13['total_tiles']} W2_tiles={r_sw2['total_tiles']} "
        f"SZ12_8MiB={r_sz['elapsed_ms']:.2f}ms ({r_sz['gb_s']:.1f}GB/s, 0/4.19M bit_err) "
        f"SZ12_2D_tiles={r_szt['total_tiles']} (tile+row_exact=OK) "
        f"disk_stream_optout=OK async_phase2=OK"
    )


def test_dev06_and_dev18_external_residency_cap_32_and_slab_handle_status():
    """DEV-06 + DEV-18: Standalone LoadedChunkHandle sets MUST be counted against active_sets_on_queue <= 32,
    increment runtime_commit_count, cleanly reject #33 (0 SIGABRT!), and report accurate slab status."""
    with tempfile.TemporaryDirectory(prefix="v41_dev06_cap32_") as td:
        st_path = Path(td) / "tiny.safetensors"
        payload = b"\xDE\xAD\xBE\xEF" * 4096  # 16 KiB
        hdr = {"t0": {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]}}
        hbytes = json.dumps(hdr).encode("utf-8")
        with open(st_path, "wb") as f:
            f.write(struct.pack("<Q", len(hbytes)))
            f.write(hbytes)
            f.write(payload)

        with DeepSeekV41Metal41Engine(
            activation_scratch_bytes=1 << 20, archive_dir=None, engram_posture="disk_stream"
        ) as eng:
            # Attach NP-10 24-set arena -> 8 external slots remain before hitting the 32-set Metal limit!
            st0 = eng.runtime.test_attach_synthetic_25_set_arena(65536)
            assert st0["active_sets_on_queue"] == 24
            assert st0["external_active_sets"] == 0
            commits0 = st0["runtime_commit_count"]

            handles = []
            try:
                for i in range(8):
                    h = eng.load_safetensors_shard_nocache(st_path, max_chunk_bytes=1 << 20)
                    handles.append(h)
                    st_i = eng.residency_stats()
                    assert st_i["external_active_sets"] == i + 1
                    assert st_i["active_sets_on_queue"] == 24 + i + 1
                    # DEV-18: Every standalone LoadedChunkHandle [rs commit] increments runtime_commit_count!
                    assert st_i["runtime_commit_count"] == commits0 + i + 1

                assert eng.residency_stats()["active_sets_on_queue"] == 32

                # #33 MUST be rejected cleanly with RuntimeError (ZERO SIGABRT!)
                with pytest.raises(RuntimeError, match="32"):
                    eng.load_safetensors_shard_nocache(st_path, max_chunk_bytes=1 << 20)
                assert eng.residency_stats()["active_sets_on_queue"] == 32

                # Closing one handle frees slot #32 -> next load succeeds!
                handles.pop().close()
                assert eng.residency_stats()["active_sets_on_queue"] == 31
                h_reused = eng.load_safetensors_shard_nocache(st_path, max_chunk_bytes=1 << 20)
                handles.append(h_reused)
                assert eng.residency_stats()["active_sets_on_queue"] == 32

                # DEV-18: Verify target_slab_id >= 0 handle reports accurate residency before & after close()
                h_slab = eng.load_safetensors_shard_nocache(
                    st_path, max_chunk_bytes=1 << 20, target_slab_id=12, role=1
                )
                assert h_slab.target_slab_id == 12
                assert h_slab.is_resident is True
                assert h_slab.arena_slab_still_resident is True
                h_slab.close()
                assert h_slab.is_closed is True
                assert h_slab.is_resident is False
                # Slab 12 itself remains attached & resident inside ResidencyArena!
                assert h_slab.arena_slab_still_resident is True
            finally:
                for h in handles:
                    h.close()

            st_end = eng.residency_stats()
            assert st_end["external_active_sets"] == 0
            assert st_end["active_sets_on_queue"] == 24
            print(
                f"[P1-DEV06-CAP32] arena=24 + ext=8 -> 32/32 cap_33_rejected=OK "
                f"commits_tracked=+{st_end['runtime_commit_count'] - commits0} "
                f"slab_handle_status=OK"
            )
