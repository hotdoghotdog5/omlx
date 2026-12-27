# SPDX-License-Identifier: MIT
"""Pure-CPU, Linux-safe tests for Campaign UP-5 Pillar UP5-P6 telemetry & replay.

Zero MLX, torch, or macOS-only hard imports. Zero pytest.mark.skip usage.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

import pytest

from omlx.speculative.up5 import (
    ELIG_NEURAL_DRAFT_SOURCE,
    ELIG_NO_GRAMMAR,
    ELIG_NO_MHC_VL_BIAS_ACTIVE,
    ELIG_NO_PENALTIES,
    ELIG_NO_PII_HIT,
    ELIG_NO_PREFIX_CACHE_DIVERG,
    ELIG_PINNED_QUANT_AND_MAP,
    ELIG_REQUIRED_MASK,
    ELIG_TARGET_LOGITS_AVAIL,
    ELIG_TENANT_WHITELISTED,
    ELIG_TEXT_ONLY,
    GATE_A_MAX_KL_NATS,
    METRICS_EVENT_BYTES,
    REPLAY_CHUNK_BYTES,
    REPLAY_META_BYTES,
    REPLAY_SLOT_SOA_BYTES,
    SHARD_CODEC_RAW,
    SHARD_CODEC_ZLIB6,
    EligibilityInputs,
    TenantWhitelist,
    Up5TelemetryFlusher,
    WholeSessionPiiDropper,
    compute_replay_eligibility_mask,
    crc32c,
    decode_metrics_event,
    decode_replay_chunks,
    encode_metrics_event,
    encode_replay_chunks,
    f32_to_f16_rne,
    is_replay_eligible,
    read_shard_file,
    replay_chunk_count,
    validate_gate_a_bucket_kl,
    validate_gate_b_teacher_quant_drift,
    verify_metrics_event_crc,
    verify_replay_chunk_crc,
)
from omlx.speculative.up5.telemetry_flusher import (
    TelemetryFlusherConfig,
    _open_new_shard_fd,
    scan_text_for_pii,
    scrub_text_pii,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "spec"
RT_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime"
SPSC_H = SPEC_DIR / "up5_spsc_telemetry.h"
SPSC_CPP = SPEC_DIR / "up5_spsc_telemetry.cpp"
CH_H = RT_DIR / "up5_counter_heap.h"
CH_MM = RT_DIR / "up5_counter_heap.mm"
Z3_PROOF = REPO_ROOT / "formal" / "z3" / "13_up5_p6_spsc_wraparound.smt2"


def _make_sample_meta(
    *,
    session_id: int = 101,
    cycle_id: int = 7,
    eligibility_mask: int = ELIG_REQUIRED_MASK,
    top_l_count: int = 0,
) -> dict[str, object]:
    return {
        "session_id": session_id,
        "cycle_id": cycle_id,
        "prefix_hash_lo": 0x0102030405060708,
        "prefix_hash_hi": 0x1112131415161718,
        "rng_seed": 42,
        "rng_counter": 99,
        "target_quant_id": 0xDEAD0001,
        "grammar_schema_id": 0,
        "drafter_sha256": bytes(range(32)),
        "anchor_pos": 128,
        "replay_eligibility_mask": eligibility_mask,
        "target_bonus_token": 77,
        "target_r_break_lse": 1.25,
        "target_r_break_entropy": 0.5,
        "target_r_break_rejected_logp": -2.0,
        "target_r_break_bonus_logp": -0.25,
        "draft_r_break_rejected_logp": -1.5,
        "temp": 0.6,
        "top_p": 0.95,
        "min_p": 0.0,
        "top_k": 0,
        "min_tokens_to_keep": 1,
        "token_map_ver": 3,
        "n_accepted": 5,
        "r_break_idx": 4,
        "engram_mode": 1,
        "ced_mode": 0,
        "prefix_hit_flags": 0,
        "penalty_flags": 0,
        "top_l_count": top_l_count,
        "domain_segment": 2,
        "timing_src": 2,
        "flags": 0,
        "draft_us": 1200,
        "verify_us": 4500,
    }


def _make_clean_elig(tenant_id: str = "tenant_alpha") -> EligibilityInputs:
    return EligibilityInputs(
        target_quant_id=0xDEAD0001,
        tenant_id=tenant_id,
        token_map_ver=3,
        has_image_mask=False,
        has_inputs_embeds=False,
        has_active_grammar=False,
        has_penalties=False,
        has_kernel1b=False,
        has_ced_partial=False,
        has_unpinned_prefix_cache=False,
        has_vl_bias_active=False,
        has_target_logits_avail=True,
        is_neural_draft_source=True,
        pii_clean_verified=True,
    )


def _make_soa(n_slots: int) -> bytes:
    return bytes((i * 17 + 3) & 0xFF for i in range(n_slots * REPLAY_SLOT_SOA_BYTES))


# ============================================================================
# 1. WIRE CODEC, CRC32C, FP16 RNE
# ============================================================================


def test_wire_constants_and_chunk_framing() -> None:
    assert METRICS_EVENT_BYTES == 128
    assert REPLAY_CHUNK_BYTES == 1024
    assert REPLAY_META_BYTES == 168
    assert REPLAY_SLOT_SOA_BYTES == 38
    assert ELIG_REQUIRED_MASK == 0x027F

    assert replay_chunk_count(0) == 0
    assert replay_chunk_count(16) == 1
    assert replay_chunk_count(32) == 2
    assert replay_chunk_count(48) == 2
    assert replay_chunk_count(64) == 3
    assert replay_chunk_count(65) == 0


def test_crc32c_standard_vector_and_fp16_rne() -> None:
    # Standard Castagnoli CRC32C check value for ASCII "123456789"
    assert crc32c(b"123456789") == 0xE3069283

    assert f32_to_f16_rne(0.0) == 0x0000
    assert f32_to_f16_rne(-0.0) == 0x8000
    assert f32_to_f16_rne(1.0) == 0x3C00
    assert f32_to_f16_rne(-2.0) == 0xC000
    assert f32_to_f16_rne(float("inf")) == 0x7C00
    assert f32_to_f16_rne(float("-inf")) == 0xFC00
    assert (f32_to_f16_rne(float("nan")) & 0x7E00) == 0x7E00
    # Overflow -> +inf
    assert f32_to_f16_rne(1e9) == 0x7C00
    # Underflow -> +0
    assert f32_to_f16_rne(1e-12) == 0x0000
    # Subnormal exact smallest positive half: 2^-24
    assert f32_to_f16_rne(2.0**-24) == 0x0001
    # Round-to-nearest-even at 1.0 + 2^-11 (exact halfway between 0x3C00 and 0x3C01 -> even 0x3C00)
    assert f32_to_f16_rne(1.0 + 2.0**-11) == 0x3C00
    # Round-to-nearest-even at 1.0 + 3*2^-11 (halfway between 0x3C01 and 0x3C02 -> even 0x3C02)
    assert f32_to_f16_rne(1.0 + 3.0 * 2.0**-11) == 0x3C02


def test_metrics_event_roundtrip_and_tamper_detection() -> None:
    acc = bytes(range(32))
    rbrk = bytes((255 - i) for i in range(32))
    raw = encode_metrics_event(
        {
            "cycle_id": 123456789,
            "ts_mono_ns": 9876543210,
            "draft_us": 250,
            "verify_us": 4100,
            "cpu_gap_us": 40,
            "batch_size_b": 16,
            "m_total": 128,
            "e_unique_x16": 64,
            "mean_tau_x256": 896,
            "temp_fp16": f32_to_f16_rne(0.6),
            "top_p_fp16": f32_to_f16_rne(0.95),
            "min_p_fp16": 0,
            "top_k": 50,
            "mode_flags": 3,
            "k_max_proposed": 8,
            "timing_src": 2,
            "acc_hist_32": acc,
            "r_break_hist_32": rbrk,
        }
    )
    assert len(raw) == 128
    assert verify_metrics_event_crc(raw)
    decoded = decode_metrics_event(raw)
    assert decoded["cycle_id"] == 123456789
    assert decoded["verify_us"] == 4100
    assert decoded["acc_hist_32"] == acc
    assert decoded["r_break_hist_32"] == rbrk

    # Flip one byte -> rejected
    bad = bytearray(raw)
    bad[10] ^= 0x01
    assert not verify_metrics_event_crc(bytes(bad))
    with pytest.raises(ValueError):
        decode_metrics_event(bytes(bad))

    # Wrong schema_ver -> rejected
    assert not verify_metrics_event_crc(b"\x00" * 128)


@pytest.mark.parametrize(("n_slots", "expected_chunks"), [(16, 1), (32, 2), (48, 2), (64, 3)])
def test_replay_chunks_roundtrip_and_top_l_zero(n_slots: int, expected_chunks: int) -> None:
    meta = _make_sample_meta()
    soa = _make_soa(n_slots)
    chunks = encode_replay_chunks(meta, soa, n_slots=n_slots, frame_seq=77)
    assert len(chunks) == expected_chunks
    for ch in chunks:
        assert len(ch) == 1024
        assert verify_replay_chunk_crc(ch)

    rec = decode_replay_chunks(chunks)
    assert rec.n_slots == n_slots
    assert rec.frame_seq == 77
    assert rec.soa_bytes == soa
    assert rec.meta["top_l_count"] == 0
    assert rec.meta["drafter_sha256"] == bytes(range(32))
    assert rec.meta["target_quant_id"] == 0xDEAD0001

    # Tamper chunk CRC -> fail closed
    tampered = list(chunks)
    b = bytearray(tampered[0])
    b[200] ^= 0x80
    tampered[0] = bytes(b)
    with pytest.raises(ValueError):
        decode_replay_chunks(tampered)

    # Non-zero top_l_count -> fail closed
    with pytest.raises(ValueError, match="top_l_count"):
        encode_replay_chunks(_make_sample_meta(top_l_count=4), soa, n_slots=n_slots, frame_seq=78)


# ============================================================================
# 2. FAIL-CLOSED ELIGIBILITY MASK & STRICT TENANT WHITELIST
# ============================================================================


def test_tenant_whitelist_rejects_wildcards_and_separators() -> None:
    wl = TenantWhitelist.from_csv("tenant_alpha, tenant_beta")
    assert wl.is_allowed("tenant_alpha")
    assert wl.is_allowed("tenant_beta")
    assert not wl.is_allowed("tenant_gamma")
    assert not wl.is_allowed("*")

    for bad in ("", "*", "tenant-*", "a?b", "a b", "a,b", "a/b", "a\\b", "bad\ntoken"):
        with pytest.raises(ValueError):
            wl.add(bad)
        assert not wl.is_allowed(bad)
    for bad_csv in ("*", "tenant-*", "a?b", "a b", "a/b", "a\\b", "bad\ntoken", "a,,b"):
        with pytest.raises(ValueError):
            TenantWhitelist.from_csv(bad_csv)

    assert len(TenantWhitelist.from_csv("")) == 0


def test_eligibility_mask_fail_closed_all_conditions() -> None:
    wl = TenantWhitelist(["tenant_alpha"])
    clean = _make_clean_elig("tenant_alpha")
    mask = compute_replay_eligibility_mask(clean, wl)
    assert is_replay_eligible(mask)
    assert (mask & ELIG_REQUIRED_MASK) == ELIG_REQUIRED_MASK
    assert mask & ELIG_TARGET_LOGITS_AVAIL
    assert mask & ELIG_NEURAL_DRAFT_SOURCE

    # Default EligibilityInputs has has_vl_bias_active=True & pii_clean_verified=False -> fail closed
    default_in = EligibilityInputs(target_quant_id=1, tenant_id="tenant_alpha", token_map_ver=1)
    assert not is_replay_eligible(compute_replay_eligibility_mask(default_in, wl))

    # Flipping ANY single required condition must fail closed
    cases = [
        ({"has_image_mask": True}, ELIG_TEXT_ONLY),
        ({"has_inputs_embeds": True}, ELIG_TEXT_ONLY),
        ({"has_active_grammar": True}, ELIG_NO_GRAMMAR),
        ({"has_penalties": True}, ELIG_NO_PENALTIES),
        ({"has_kernel1b": True}, ELIG_NO_PENALTIES),
        ({"tenant_id": "unlisted_tenant"}, ELIG_TENANT_WHITELISTED),
        ({"pii_clean_verified": False}, ELIG_NO_PII_HIT),
        ({"has_ced_partial": True}, ELIG_NO_PREFIX_CACHE_DIVERG),
        ({"has_unpinned_prefix_cache": True}, ELIG_NO_PREFIX_CACHE_DIVERG),
        ({"target_quant_id": 0}, ELIG_PINNED_QUANT_AND_MAP),
        ({"token_map_ver": 0}, ELIG_PINNED_QUANT_AND_MAP),
        ({"has_vl_bias_active": True}, ELIG_NO_MHC_VL_BIAS_ACTIVE),
    ]
    for overrides, expected_missing_bit in cases:
        kw = {
            "target_quant_id": clean.target_quant_id,
            "tenant_id": clean.tenant_id,
            "token_map_ver": clean.token_map_ver,
            "has_image_mask": clean.has_image_mask,
            "has_inputs_embeds": clean.has_inputs_embeds,
            "has_active_grammar": clean.has_active_grammar,
            "has_penalties": clean.has_penalties,
            "has_kernel1b": clean.has_kernel1b,
            "has_ced_partial": clean.has_ced_partial,
            "has_unpinned_prefix_cache": clean.has_unpinned_prefix_cache,
            "has_vl_bias_active": clean.has_vl_bias_active,
            "has_target_logits_avail": clean.has_target_logits_avail,
            "is_neural_draft_source": clean.is_neural_draft_source,
            "pii_clean_verified": clean.pii_clean_verified,
        }
        kw.update(overrides)
        m = compute_replay_eligibility_mask(EligibilityInputs(**kw), wl)
        assert not (m & expected_missing_bit), f"Expected bit {expected_missing_bit:#x} cleared for {overrides}"
        assert not is_replay_eligible(m), f"Expected fail-closed for {overrides}"


# ============================================================================
# 3. WHOLE-SESSION PII SCRUBBER/DROPPER & SHARDED FLUSHER
# ============================================================================


def test_pii_scanner_scrubber_and_whole_session_drop() -> None:
    sample = (
        "Contact alice@example.com or 415-555-0199; SSN 123-45-6789; "
        "IP 10.20.30.40; card 4532-0151-1283-0366; "
        "key AKIAIOSFODNN7EXAMPLE; tok sk-abcdefghijklmnopqrstuvwx"
    )
    cats = {h.category for h in scan_text_for_pii(sample)}
    assert {"email", "phone_us", "ssn", "ipv4", "credit_card", "aws_access_key", "api_token"} <= cats
    # Luhn-invalid 16 digits must NOT trigger credit_card
    assert "credit_card" not in {h.category for h in scan_text_for_pii("order 4532-0151-1283-0367")}

    scrubbed, hits = scrub_text_pii(sample)
    assert hits
    assert "alice@example.com" not in scrubbed
    assert "123-45-6789" not in scrubbed
    assert "AKIAIOSFODNN7EXAMPLE" not in scrubbed
    assert "[REDACTED:" in scrubbed

    dropper = WholeSessionPiiDropper()
    assert dropper.ingest(1, "clean turn 1", b"r1")
    assert dropper.ingest(1, "clean turn 2", b"r2")
    assert dropper.ingest(2, "clean sibling", b"s1")
    # Later turn leaks email -> retroactively drops ENTIRE session 1!
    assert not dropper.ingest(1, "reach me at bob@secret.org", b"r3")
    assert dropper.is_tainted(1)
    assert dropper.ingest(1, "clean turn 4 after taint", b"r4") is False
    assert dropper.finalize_session(1) == []
    assert dropper.finalize_session(2) == [b"s1"]
    assert dropper.dropped_sessions == 1
    assert dropper.dropped_records == 4


def test_flusher_sharding_rotation_permissions_and_nofollow() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "shards"
        out_dir.mkdir(mode=0o700)
        link_dir = Path(tmp) / "link_to_shards"
        os.symlink(out_dir, link_dir)

        wl = TenantWhitelist(["tenant_alpha"])
        # Symlink output_dir must fail closed!
        with pytest.raises(ValueError, match="symlink"):
            Up5TelemetryFlusher(TelemetryFlusherConfig(output_dir=link_dir, tenant_whitelist=wl))

        # Invalid shard filename traversal must fail closed!
        with pytest.raises(ValueError, match="Invalid shard filename"):
            _open_new_shard_fd(out_dir, "../escape.up5s")

        cfg = TelemetryFlusherConfig(
            output_dir=out_dir,
            tenant_whitelist=wl,
            codec="zlib-6",
            max_shard_bytes=2500,  # force rotation across 2 records (2,048 B each for N=32)
        )
        flusher = Up5TelemetryFlusher(cfg)
        meta = _make_sample_meta(session_id=7)
        soa = _make_soa(32)
        assert flusher.ingest_replay_record(
            meta=meta, soa_bytes=soa, n_slots=32, elig_inputs=_make_clean_elig(), session_text="ok 1", frame_seq=1
        )
        assert flusher.ingest_replay_record(
            meta=meta, soa_bytes=soa, n_slots=32, elig_inputs=_make_clean_elig(), session_text="ok 2", frame_seq=2
        )
        # Ineligible VLM record rejected
        vlm_in = EligibilityInputs(
            target_quant_id=1, tenant_id="tenant_alpha", token_map_ver=1,
            has_image_mask=True, has_vl_bias_active=False, pii_clean_verified=True,
        )
        assert not flusher.ingest_replay_record(
            meta=meta, soa_bytes=soa, n_slots=32, elig_inputs=vlm_in, session_text="vlm", frame_seq=3
        )
        # Tainted session dropped retroactively
        tainted_meta = _make_sample_meta(session_id=9)
        assert flusher.ingest_replay_record(
            meta=tainted_meta, soa_bytes=soa, n_slots=32, elig_inputs=_make_clean_elig(), session_text="clean", frame_seq=4
        )
        assert not flusher.ingest_replay_record(
            meta=tainted_meta, soa_bytes=soa, n_slots=32, elig_inputs=_make_clean_elig(),
            session_text="token glpat-0123456789abcdefghijkl", frame_seq=5,
        )
        assert flusher.flush_session(
            9, target_quant_id=0xDEAD0001, drafter_sha256=bytes(range(32)), engram_mode=1, min_tokens_to_keep=1
        ) == []

        manifests = flusher.flush_session(
            7, target_quant_id=0xDEAD0001, drafter_sha256=bytes(range(32)), engram_mode=1, min_tokens_to_keep=1
        )
        assert len(manifests) == 2
        for entry in manifests:
            assert entry.codec_id == SHARD_CODEC_ZLIB6
            assert entry.target_quant_id == 0xDEAD0001
            assert entry.drafter_sha256_hex == bytes(range(32)).hex()
            p = out_dir / entry.filename
            mode = stat.S_IMODE(os.lstat(p).st_mode)
            assert mode == 0o600
            codec_id, recs = read_shard_file(p)
            assert codec_id == SHARD_CODEC_ZLIB6
            assert len(recs) == 1
            ch0, ch1 = recs[0][:1024], recs[0][1024:]
            decoded = decode_replay_chunks([ch0, ch1])
            assert decoded.soa_bytes == soa

        manifest_path = flusher.write_manifest_json()
        mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert mdata["written_records"] == 2
        assert mdata["pii_dropped_sessions"] == 1
        assert mdata["dropped_ineligible"] == 2

        # O_NOFOLLOW reader must reject symlink to shard
        bad_link = out_dir / "symlink_shard.up5s"
        os.symlink(out_dir / manifests[0].filename, bad_link)
        with pytest.raises(OSError):
            read_shard_file(bad_link)

        # Raw codec round-trip + quota drop check
        raw_dir = Path(tmp) / "raw_shards"
        raw_dir.mkdir(mode=0o700)
        raw_flusher = Up5TelemetryFlusher(
            TelemetryFlusherConfig(output_dir=raw_dir, tenant_whitelist=wl, codec="raw", max_dir_bytes=512)
        )
        assert raw_flusher.ingest_replay_record(
            meta=meta, soa_bytes=soa, n_slots=32, elig_inputs=_make_clean_elig(), session_text="ok", frame_seq=10
        )
        assert raw_flusher.flush_session(
            7, target_quant_id=1, drafter_sha256=b"\x01" * 32, engram_mode=0, min_tokens_to_keep=1
        ) == []
        assert raw_flusher.dropped_quota == 1
        assert SHARD_CODEC_RAW == 0


# ============================================================================
# 4. SPLIT VALIDATORS: GATE A (KL <= 0.003) & GATE B (P-TEACHER-QUANT-DRIFT)
# ============================================================================


def test_gate_a_and_gate_b_validators() -> None:
    # Peaked holdout distribution: 99.8% in top 4 tokens, tiny uniform tail over 252 tokens
    peaked = [0.60, 0.25, 0.10, 0.048] + [0.002 / 252] * 252
    res_a_ok = validate_gate_a_bucket_kl([peaked], top_k=64)
    assert res_a_ok.passed
    assert res_a_ok.max_kl_nats <= GATE_A_MAX_KL_NATS

    # Broad Zipf-like distribution fails Gate A bucket truncation
    zipf = [1.0 / ((i + 1) ** 1.15) for i in range(1024)]
    res_a_fail = validate_gate_a_bucket_kl([zipf], top_k=64)
    assert not res_a_fail.passed
    assert res_a_fail.max_kl_nats > GATE_A_MAX_KL_NATS

    # Gate B: identical / near-identical oQ4e vs BF16 passes with top-512 recall == 1.0 > 0.995
    vocab = 1024
    ref = [math.exp(-0.01 * i) for i in range(vocab)]
    near = [v * (1.0 + (0.002 if i % 2 == 0 else -0.002)) for i, v in enumerate(ref)]
    res_b_ok = validate_gate_b_teacher_quant_drift([ref], [near], recall_k=512)
    assert res_b_ok.passed
    assert res_b_ok.min_top_k_recall > 0.995

    # Heavily perturbed teacher fails Gate B (low recall & high KL)
    drifted = list(reversed(ref))
    res_b_fail = validate_gate_b_teacher_quant_drift([ref], [drifted], recall_k=512)
    assert not res_b_fail.passed
    assert res_b_fail.min_top_k_recall < 0.995


# ============================================================================
# 5. STATIC SOURCE CONTRACTS & Z3 PROOF CHECK
# ============================================================================


def test_native_contracts_fnocache_counterheap_and_z3() -> None:
    spsc_h = SPSC_H.read_text(encoding="utf-8")
    spsc_cpp = SPSC_CPP.read_text(encoding="utf-8")
    ch_h = CH_H.read_text(encoding="utf-8")
    ch_mm = CH_MM.read_text(encoding="utf-8")

    # Exact ABI static_asserts & pageable (no mlock) contract
    assert "static_assert(sizeof(Up5MetricsEvent) == 128 && alignof(Up5MetricsEvent) == 128" in spsc_h
    assert "static_assert(sizeof(Up5ReplayChunk1K) == 1024 && alignof(Up5ReplayChunk1K) == 128" in spsc_h
    assert "static_assert(kUp5EligRequiredMask == 0x0000027Fu" in spsc_h
    spsc_cpp_code = "\n".join(
        ln for ln in spsc_cpp.splitlines() if not ln.lstrip().startswith("//")
    )
    assert "mlock(" not in spsc_cpp_code
    assert "QOS_CLASS_BACKGROUND" in spsc_cpp
    assert "O_NOFOLLOW" in spsc_cpp
    assert "realpath(" in spsc_cpp

    # Semgrep F_NOCACHE + F_RDAHEAD pairing within <= 260 chars
    bad_pat = re.compile(
        r"(?m)^(?![ \t]*//)[^\n]*\bfcntl[ \t]*\([^,\n;]+,[ \t]*F_NOCACHE\b(?!(?s:.{0,260})\bF_RDAHEAD\b)"
    )
    assert bad_pat.findall(spsc_cpp) == []
    m1 = re.search(r"fcntl\s*\([^,\n;]+,\s*F_NOCACHE\s*,\s*1\s*\)", spsc_cpp)
    assert m1 is not None
    m2 = re.search(r"fcntl\s*\([^,\n;]+,\s*F_RDAHEAD\s*,\s*0\s*\)", spsc_cpp[m1.start() :])
    assert m2 is not None and m2.start() <= 260

    # MTL4Counters.h + id<MTLFence> (NO MTL4Fence!) + @autoreleasepool
    assert "<Metal/MTL4Counters.h>" in ch_h
    assert "<Metal/MTL4Counters.h>" in ch_mm
    assert "id<MTLFence>" in ch_h
    assert "id<MTLFence>" in ch_mm
    assert "MTL4Fence" not in ch_h
    assert "MTL4Fence" not in ch_mm
    assert "@autoreleasepool" in ch_mm
    assert "resolveCounterRange:" in ch_mm
    assert "disable_gpu_resolve" in ch_h
    assert "disable_gpu_resolve" in ch_mm
    assert "::unlink(full_path.c_str())" in spsc_cpp

    # Public lifecycle/config/stats wiring + Set 24 residency fallback + Mode 2 replay hooks
    fwd_h = (RT_DIR / "v41_integrated_forward.h").read_text(encoding="utf-8")
    fwd_mm = (RT_DIR / "v41_integrated_forward.mm").read_text(encoding="utf-8")
    exec_mm = (RT_DIR / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    ext_mm = (RT_DIR / "v41_metal41_ext.mm").read_text(encoding="utf-8")
    for sym in (
        "init_up5_counter_heap",
        "start_up5_telemetry",
        "stop_up5_telemetry",
        "up5_telemetry_stats",
        "set_up5_replay_context",
    ):
        assert sym in fwd_h, f"{sym} missing in v41_integrated_forward.h"
        assert sym in fwd_mm, f"{sym} missing in v41_integrated_forward.mm"
        assert sym in ext_mm, f"{sym} missing in v41_metal41_ext.mm"
    assert "attach_up5_counter_heap_residency" in exec_mm
    assert "attach_up5_counter_heap_residency" in fwd_mm
    assert "disable_gpu_resolve()" in exec_mm
    assert "disable_gpu_resolve()" in fwd_mm
    assert "try_push_replay_record(" in exec_mm
    assert "try_push_token_stream(" in exec_mm

    # Single-line (check-sat) in Z3 proof
    z3_text = Z3_PROOF.read_text(encoding="utf-8")
    check_sats = [ln.strip() for ln in z3_text.splitlines() if ln.strip() == "(check-sat)"]
    assert len(check_sats) == 1
    assert z3_text.count("(check-sat)") == 1
    z3_bin = shutil.which("z3")
    if z3_bin is not None:
        proc = subprocess.run([z3_bin, str(Z3_PROOF)], capture_output=True, text=True, check=False, timeout=30)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "unsat"


# ============================================================================
# 6. NATIVE C++20 1M-EVENT WRAPAROUND, DROP, CONCURRENCY, & DIRECT I/O TEST
# ============================================================================


def test_native_cpp20_1m_event_spsc_and_direct_writer() -> None:
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        return  # Pure-Python CI image without C++ toolchain; native checks run on build runners.

    harness = r"""
#include "up5_spsc_telemetry.h"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace omlx::v41::up5;
namespace fs = std::filesystem;

int main() {
    std::string err;

    // 1. Mode 0 allocates 0 B
    {
        Up5TelemetrySession s;
        Up5TelemetryConfig cfg;
        cfg.mode = Up5TelemetryMode::Off;
        assert(s.start(cfg, err));
        assert(s.total_allocated_bytes() == 0ULL);
    }

    // 2. Non-POT ring capacity rejected
    {
        Up5SpscRing<Up5MetricsEvent> bad;
        assert(!bad.init(12288ULL, err));
    }

    // 3. Wraparound + atomic drop test on small POT ring (cap=64)
    {
        Up5SpscRing<Up5MetricsEvent> ring;
        assert(ring.init(64ULL, err));
        Up5MetricsEvent ev{};
        ev.schema_ver = kUp5TelemetrySchemaVer;
        for (uint64_t i = 0; i < 64; ++i) {
            ev.cycle_id = i + 1;
            ev.crc32c = up5_metrics_event_crc32c(ev);
            assert(ring.try_push_one(ev));
        }
        ev.cycle_id = 999;
        assert(!ring.try_push_one(ev));
        assert(ring.dropped_events() == 1ULL);
        assert(ring.dropped_chunks() == 1ULL);

        std::vector<Up5MetricsEvent> out(64);
        assert(ring.pop_batch(out.data(), 64) == 64ULL);
        for (uint64_t i = 0; i < 64; ++i) {
            assert(out[i].cycle_id == i + 1);
            assert(up5_verify_metrics_event_crc(out[i]));
        }
    }

    // 4. 1,000,000-event concurrent SPSC wraparound test on 4 MiB metrics ring
    {
        Up5SpscRing<Up5MetricsEvent> ring;
        assert(ring.init(kUp5MetricsRingCap, err));
        assert(ring.allocated_bytes() == 4ULL * 1024ULL * 1024ULL);

        constexpr uint64_t kTotal = 1000000ULL;
        std::atomic<uint64_t> pushed{0ULL};
        std::atomic<uint64_t> popped{0ULL};
        std::atomic<bool> prod_done{false};

        std::thread producer([&]() {
            Up5MetricsEvent ev{};
            ev.schema_ver = kUp5TelemetrySchemaVer;
            for (uint64_t i = 1; i <= kTotal; ++i) {
                ev.cycle_id = i;
                ev.verify_us = static_cast<uint32_t>(i & 0xFFFFu);
                ev.crc32c = up5_metrics_event_crc32c(ev);
                if (ring.try_push_one(ev)) {
                    pushed.fetch_add(1ULL, std::memory_order_relaxed);
                }
            }
            prod_done.store(true, std::memory_order_release);
        });

        std::thread consumer([&]() {
            Up5MetricsEvent batch[256]{};
            uint64_t last_id = 0ULL;
            while (!prod_done.load(std::memory_order_acquire) || ring.head() != ring.tail()) {
                const uint64_t n = ring.pop_batch(batch, 256ULL);
                for (uint64_t i = 0; i < n; ++i) {
                    assert(up5_verify_metrics_event_crc(batch[i]));
                    assert(batch[i].cycle_id > last_id);
                    last_id = batch[i].cycle_id;
                }
                popped.fetch_add(n, std::memory_order_relaxed);
                if (n == 0ULL) {
                    std::this_thread::yield();
                }
            }
        });

        producer.join();
        consumer.join();
        assert(pushed.load() + ring.dropped_events() == kTotal);
        assert(pushed.load() == popped.load());
        assert(pushed.load() > 0ULL);
    }

    // 5. SoA Replay N=16/32/48/64 framing + top_l_count==0 + strict whitelist + elig mask
    {
        Up5TenantWhitelist wl;
        assert(!wl.load_csv("*", err));
        assert(!wl.load_csv("tenant-*", err));
        assert(wl.load_csv("tenant_a,tenant_b", err));

        Up5EligibilityInputs elig{};
        elig.target_quant_id = 42ULL;
        elig.tenant_id = "tenant_a";
        elig.token_map_ver = 1u;
        elig.pii_clean_verified = true;
        elig.has_vl_bias_active = false;
        assert(up5_is_replay_eligible(up5_compute_replay_eligibility_mask(elig, wl)));
        elig.has_vl_bias_active = true;
        assert(!up5_is_replay_eligible(up5_compute_replay_eligibility_mask(elig, wl)));
        elig.has_vl_bias_active = false;
        elig.has_image_mask = true;
        assert(!up5_is_replay_eligible(up5_compute_replay_eligibility_mask(elig, wl)));

        const uint32_t ns_list[4] = {16u, 32u, 48u, 64u};
        const uint8_t  exp_ch[4]  = {1u, 2u, 2u, 3u};
        for (int idx = 0; idx < 4; ++idx) {
            const uint32_t n = ns_list[idx];
            std::vector<uint32_t> tok(n, 7u), topm_id(n * 4u, 9u);
            std::vector<uint16_t> conf(n, 1u), ent(n, 2u), probs(n * 4u, 3u), tail(n, 4u), logp(n, 5u);
            std::vector<int8_t> par(n, -1);
            std::vector<uint8_t> src(n, 1u);
            Up5ReplaySlotView view{tok.data(), topm_id.data(), conf.data(), ent.data(), probs.data(),
                                   tail.data(), logp.data(), par.data(), src.data(), n, 0u};
            Up5ReplayMeta meta{};
            meta.top_l_count = 0u;
            meta.replay_eligibility_mask = kUp5EligRequiredMask;
            Up5ReplayChunk1K chunks[kUp5ReplayMaxChunksPerRecord]{};
            uint8_t got_ch = 0u;
            assert(up5_encode_replay_chunks(meta, view, 11u + idx, chunks, got_ch, err));
            assert(got_ch == exp_ch[idx]);
            Up5ReplayMeta out_meta{};
            std::vector<uint8_t> out_soa;
            assert(up5_decode_replay_chunks(chunks, got_ch, out_meta, out_soa, err));
            assert(out_soa.size() == size_t(n) * kUp5ReplaySlotSoaBytes);
            meta.top_l_count = 1u;
            assert(!up5_encode_replay_chunks(meta, view, 99u, chunks, got_ch, err));
        }
    }

    // 6. Mode 2 end-to-end flusher + direct shard writer + symlink rejection
    {
        fs::path tmp = fs::temp_directory_path() / ("up5_p6_cpp_" + std::to_string(::getpid()));
        fs::remove_all(tmp);
        fs::create_directories(tmp);
        fs::path sym = tmp / "sym_dir";
        fs::create_directory_symlink(tmp, sym);

        Up5DirectShardWriter w_sym;
        Up5ShardWriterConfig bad_cfg;
        bad_cfg.output_dir = sym.string();
        assert(!w_sym.init(bad_cfg, err));

        Up5TelemetrySession s;
        Up5TelemetryConfig cfg;
        cfg.mode = Up5TelemetryMode::MetricsAndReplay;
        cfg.writer.output_dir = tmp.string();
        cfg.writer.min_free_bytes = 0ULL;
        cfg.tenant_whitelist_csv = "tenant_a";
        cfg.flush_interval_ms = 5u;
        assert(s.start(cfg, err));
        assert(s.total_allocated_bytes() == 12ULL * 1024ULL * 1024ULL);

        Up5MetricsEvent mev{};
        mev.cycle_id = 42ULL;
        assert(s.try_push_metrics(mev));
        s.stop();
        assert(s.flushed_metrics_events() == 1ULL);
        assert(s.flusher_errors() == 0ULL);
        fs::remove_all(tmp);
    }

    std::puts("NATIVE_UP5_P6_OK");
    return 0;
}
"""

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "test_up5_p6_native.cpp"
        exe = Path(tmp) / "test_up5_p6_native"
        src.write_text(harness, encoding="utf-8")
        compile_spsc = subprocess.run(
            [
                compiler,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpadded",
                f"-I{SPEC_DIR}",
                "-c",
                str(SPSC_CPP),
                "-o",
                str(Path(tmp) / "up5_spsc.o"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_spsc.returncode == 0, f"SPSC -Wpadded failed:\n{compile_spsc.stderr}"

        cmd_link = [
            compiler,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f"-I{SPEC_DIR}",
            str(Path(tmp) / "up5_spsc.o"),
            str(src),
            "-o",
            str(exe),
        ]
        compile_run = subprocess.run(cmd_link, capture_output=True, text=True, check=False)
        assert compile_run.returncode == 0, f"Harness compile failed:\n{compile_run.stderr}"

        run_res = subprocess.run([str(exe)], capture_output=True, text=True, check=False, timeout=60)
        assert run_res.returncode == 0, f"Harness failed:\nstdout={run_res.stdout}\nstderr={run_res.stderr}"
        assert "NATIVE_UP5_P6_OK" in run_res.stdout
