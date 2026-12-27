# SPDX-License-Identifier: MIT
"""Campaign UP-5 Pillar UP5-P6: Privacy-Safe Offline Replay Flusher & Validators.

Pure-Python (zero MLX/torch/macOS-only hard imports) module matching the exact
wire layout of ``omlx/native/deepseek_v41_metal41/spec/up5_spsc_telemetry.h``:

- ``Up5MetricsEvent`` (128 B, Castagnoli CRC32C)
- ``Up5ReplayFrameHdr`` (16 B) + ``Up5ReplayChunk1K`` (1,024 B, 1..3 chunks/record)
- ``Up5ReplayMeta`` (168 B, ``top_l_count == 0`` invariant on serving hot path)
- ``Up5ReplaySlotSoA`` (38 B/slot, ``N in [1..64]``)
- Fail-closed 10-bit ``replay_eligibility_mask`` (``ELIG_REQUIRED_MASK == 0x027F``)
- Strict explicit ``TenantWhitelist`` (rejects ``*``, ``?``, whitespace, separators)
- Whole-session PII scrubber/dropper (retroactively drops tainted ``session_id``s)
- Owner-only ``0600`` symlink-safe shard writer (``realpath()`` + ``O_NOFOLLOW``)
  with optional ZSTD-6 (via lazy ``zstandard``), stdlib ZLIB-6, or raw framing
- Split replay validators (RT2-D5-19):
  - Gate A: sparse tail-bucket truncation ``KL <= 0.003`` nats on peaked holdout
  - Gate B: ``P-TEACHER-QUANT-DRIFT`` calibrated ``oQ4e`` vs ``BF16`` drift &
    ``top-512`` recall ``> 0.995``
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import stat
import struct
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# ============================================================================
# 1. WIRE CONSTANTS (EXACT MIRROR OF spec/up5_spsc_telemetry.h)
# ============================================================================

SCHEMA_VER = 2
REPLAY_MAGIC = 0x35505255  # "URP5" LE
TOKEN_STREAM_MAGIC = 0x35545255  # "URT5" LE
SHARD_ENVELOPE_MAGIC = b"UP5SHRD\x01"

SHARD_CODEC_RAW = 0
SHARD_CODEC_ZLIB6 = 1
SHARD_CODEC_ZSTD6 = 2

METRICS_EVENT_BYTES = 128
REPLAY_FRAME_HDR_BYTES = 16
REPLAY_FRAME_BODY_BYTES = 1008
REPLAY_CHUNK_BYTES = 1024
REPLAY_META_BYTES = 168
REPLAY_SLOT_SOA_BYTES = 38
REPLAY_MAX_SLOTS = 64
REPLAY_MAX_CHUNKS = 3
REPLAY_TOP_M = 4
TOKEN_STREAM_MAX_TOKENS = 240

# Fail-closed Mode 2 replay_eligibility_mask bits
ELIG_TEXT_ONLY = 1 << 0
ELIG_NO_GRAMMAR = 1 << 1
ELIG_NO_PENALTIES = 1 << 2
ELIG_TENANT_WHITELISTED = 1 << 3
ELIG_NO_PII_HIT = 1 << 4
ELIG_NO_PREFIX_CACHE_DIVERG = 1 << 5
ELIG_PINNED_QUANT_AND_MAP = 1 << 6
ELIG_TARGET_LOGITS_AVAIL = 1 << 7  # informational
ELIG_NEURAL_DRAFT_SOURCE = 1 << 8  # informational tag bit
ELIG_NO_MHC_VL_BIAS_ACTIVE = 1 << 9  # 40/40 live 1214 target layers carry bias_vl!

ELIG_REQUIRED_MASK = (
    ELIG_TEXT_ONLY
    | ELIG_NO_GRAMMAR
    | ELIG_NO_PENALTIES
    | ELIG_TENANT_WHITELISTED
    | ELIG_NO_PII_HIT
    | ELIG_NO_PREFIX_CACHE_DIVERG
    | ELIG_PINNED_QUANT_AND_MAP
    | ELIG_NO_MHC_VL_BIAS_ACTIVE
)
assert ELIG_REQUIRED_MASK == 0x027F

# RT2-D5-19 split validation thresholds
GATE_A_MAX_KL_NATS = 0.003
GATE_B_MIN_TOP512_RECALL = 0.995
GATE_B_DEFAULT_MAX_MEAN_KL_NATS = 0.015
GATE_B_DEFAULT_MAX_ROW_KL_NATS = 0.05

# Struct formats (exact AAPCS64 LE layouts, zero implicit padding)
_METRICS_STRUCT = struct.Struct("<QQIIIIHHHHHHHHHHHBBBBBBBBBB32s32s")
_FRAME_HDR_STRUCT = struct.Struct("<IIIBBBB")
_REPLAY_META_STRUCT = struct.Struct("<QQQQQQQQ32sIIiffffffffIHHHHBBBBBBBBII")
_SHARD_ENV_STRUCT = struct.Struct("<8sB3xIIQ")  # magic, codec, raw_len, crc32c, payload_len

assert _METRICS_STRUCT.size == METRICS_EVENT_BYTES
assert _FRAME_HDR_STRUCT.size == REPLAY_FRAME_HDR_BYTES
assert _REPLAY_META_STRUCT.size == REPLAY_META_BYTES

# Castagnoli CRC32C table (polynomial 0x82F63B78)
_CRC32C_TABLE: tuple[int, ...] = tuple(
    (
        lambda x: [
            x := ((x >> 1) ^ 0x82F63B78) if (x & 1) else (x >> 1)
            for _ in range(8)
        ][-1]
    )(i)
    for i in range(256)
)


# ============================================================================
# 2. CRC32C, FP16 RNE, & WIRE CODEC
# ============================================================================


def crc32c_update(crc: int, data: bytes | bytearray | memoryview) -> int:
    """Update Castagnoli CRC32C accumulator."""
    c = crc & 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        c = tbl[(c ^ b) & 0xFF] ^ (c >> 8)
    return c & 0xFFFFFFFF


def crc32c(data: bytes | bytearray | memoryview) -> int:
    """Compute Castagnoli CRC32C matching C++20 ``up5_crc32c()``."""
    return (~crc32c_update(0xFFFFFFFF, data)) & 0xFFFFFFFF


def f32_to_f16_rne(value: float) -> int:
    """Convert IEEE-754 float32 to float16 bits using round-to-nearest-even."""
    bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    sign = (bits >> 16) & 0x8000
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x007FFFFF

    if exp == 0xFF:
        if mant == 0:
            return sign | 0x7C00
        return sign | 0x7E00 | ((mant >> 13) & 0x03FF)

    half_exp = exp - 127 + 15
    if half_exp >= 31:
        return sign | 0x7C00
    if half_exp <= 0:
        if half_exp < -10:
            return sign
        full_mant = mant | 0x00800000
        shift = 14 - half_exp
        h_mant = full_mant >> shift
        rem = full_mant & ((1 << shift) - 1)
        halfway = 1 << (shift - 1)
        if rem > halfway or (rem == halfway and (h_mant & 1) != 0):
            h_mant += 1
        return sign | h_mant

    h_exp = half_exp
    h_mant = mant >> 13
    rem = mant & 0x1FFF
    if rem > 0x1000 or (rem == 0x1000 and (h_mant & 1) != 0):
        h_mant += 1
        if h_mant == 0x400:
            h_mant = 0
            h_exp += 1
            if h_exp >= 31:
                return sign | 0x7C00
    return sign | (h_exp << 10) | h_mant


def replay_chunk_count(n_slots: int) -> int:
    """Return framed 1,024 B chunk count for ``n_slots`` in ``[1..64]``."""
    if n_slots <= 0 or n_slots > REPLAY_MAX_SLOTS:
        return 0
    payload = REPLAY_META_BYTES + n_slots * REPLAY_SLOT_SOA_BYTES
    return (payload + REPLAY_FRAME_BODY_BYTES - 1) // REPLAY_FRAME_BODY_BYTES


def metrics_event_crc32c(raw: bytes | bytearray | memoryview) -> int:
    """Compute CRC32C over Up5MetricsEvent bytes excluding offset 28..31."""
    if len(raw) != METRICS_EVENT_BYTES:
        raise ValueError(f"Expected {METRICS_EVENT_BYTES} B metrics event, got {len(raw)}")
    c = crc32c_update(0xFFFFFFFF, raw[:28])
    c = crc32c_update(c, raw[32:])
    return (~c) & 0xFFFFFFFF


def verify_metrics_event_crc(raw: bytes) -> bool:
    """Return True iff schema_ver == 2 and CRC32C matches."""
    if len(raw) != METRICS_EVENT_BYTES:
        return False
    schema_ver = raw[62]
    stored_crc = struct.unpack_from("<I", raw, 28)[0]
    return schema_ver == SCHEMA_VER and stored_crc == metrics_event_crc32c(raw)


def encode_metrics_event(fields: Mapping[str, Any]) -> bytes:
    """Pack a 128 B Up5MetricsEvent with computed CRC32C."""
    acc = bytes(fields.get("acc_hist_32", b"\x00" * 32))
    rbrk = bytes(fields.get("r_break_hist_32", b"\x00" * 32))
    if len(acc) != 32 or len(rbrk) != 32:
        raise ValueError("acc_hist_32 and r_break_hist_32 must each be exactly 32 bytes")
    buf = bytearray(
        _METRICS_STRUCT.pack(
            int(fields.get("cycle_id", 0)),
            int(fields.get("ts_mono_ns", 0)),
            int(fields.get("draft_us", 0)),
            int(fields.get("verify_us", 0)),
            int(fields.get("cpu_gap_us", 0)),
            0,  # crc32c filled below
            int(fields.get("batch_size_b", 0)),
            int(fields.get("m_total", 0)),
            int(fields.get("e_unique_x16", 0)),
            int(fields.get("mean_tau_x256", 0)),
            int(fields.get("temp_fp16", 0)),
            int(fields.get("top_p_fp16", 0)),
            int(fields.get("min_p_fp16", 0)),
            int(fields.get("top_k", 0)),
            int(fields.get("mode_flags", 0)),
            int(fields.get("entropy_decile_mask", 0)),
            int(fields.get("top1_prob_decile_mask", 0)),
            int(fields.get("ctx_bucket", 0)),
            int(fields.get("draft_source", 0)),
            int(fields.get("domain_segment", 0)),
            int(fields.get("k_max_proposed", 0)),
            int(fields.get("r_break_min", 0)),
            int(fields.get("platt_pred_decile", 0)),
            int(fields.get("k0_reason", 0)),
            int(fields.get("timing_src", 0)),
            SCHEMA_VER,
            0,  # _pad0
            acc,
            rbrk,
        )
    )
    struct.pack_into("<I", buf, 28, metrics_event_crc32c(buf))
    return bytes(buf)


def decode_metrics_event(raw: bytes) -> dict[str, Any]:
    """Decode and CRC-verify a 128 B Up5MetricsEvent."""
    if not verify_metrics_event_crc(raw):
        raise ValueError("Invalid Up5MetricsEvent length, schema_ver, or CRC32C")
    vals = _METRICS_STRUCT.unpack(raw)
    keys = (
        "cycle_id",
        "ts_mono_ns",
        "draft_us",
        "verify_us",
        "cpu_gap_us",
        "crc32c",
        "batch_size_b",
        "m_total",
        "e_unique_x16",
        "mean_tau_x256",
        "temp_fp16",
        "top_p_fp16",
        "min_p_fp16",
        "top_k",
        "mode_flags",
        "entropy_decile_mask",
        "top1_prob_decile_mask",
        "ctx_bucket",
        "draft_source",
        "domain_segment",
        "k_max_proposed",
        "r_break_min",
        "platt_pred_decile",
        "k0_reason",
        "timing_src",
        "schema_ver",
        "_pad0",
        "acc_hist_32",
        "r_break_hist_32",
    )
    return dict(zip(keys, vals))


def replay_chunk_crc32c(raw: bytes | bytearray | memoryview) -> int:
    """Compute CRC32C over a 1,024 B Up5ReplayChunk1K excluding offset 4..7."""
    if len(raw) != REPLAY_CHUNK_BYTES:
        raise ValueError(f"Expected {REPLAY_CHUNK_BYTES} B replay chunk, got {len(raw)}")
    c = crc32c_update(0xFFFFFFFF, raw[:4])
    c = crc32c_update(c, raw[8:])
    return (~c) & 0xFFFFFFFF


def verify_replay_chunk_crc(raw: bytes) -> bool:
    """Return True iff magic is URP5/URT5, schema_ver == 2, and CRC32C matches."""
    if len(raw) != REPLAY_CHUNK_BYTES:
        return False
    magic, stored_crc, _seq, _rc, _ci, _ns, schema_ver = _FRAME_HDR_STRUCT.unpack_from(raw, 0)
    if schema_ver != SCHEMA_VER or magic not in (REPLAY_MAGIC, TOKEN_STREAM_MAGIC):
        return False
    return stored_crc == replay_chunk_crc32c(raw)


@dataclasses.dataclass(frozen=True)
class ReplayRecord:
    """Decoded replay record with strict ``top_l_count == 0`` invariant."""

    meta: dict[str, Any]
    n_slots: int
    soa_bytes: bytes
    frame_seq: int


def encode_replay_chunks(
    meta: Mapping[str, Any],
    soa_bytes: bytes,
    n_slots: int,
    frame_seq: int,
) -> list[bytes]:
    """Encode metadata + raw SoA bytes into 1..3 framed 1,024 B chunks."""
    top_l = int(meta.get("top_l_count", 0))
    if top_l != 0:
        raise ValueError(f"Serving hot path requires top_l_count == 0, got {top_l}")
    n_chunks = replay_chunk_count(n_slots)
    if n_chunks == 0:
        raise ValueError(f"n_slots must be in [1..{REPLAY_MAX_SLOTS}], got {n_slots}")
    expected_soa = n_slots * REPLAY_SLOT_SOA_BYTES
    if len(soa_bytes) != expected_soa:
        raise ValueError(f"Expected {expected_soa} B SoA payload for n_slots={n_slots}, got {len(soa_bytes)}")
    sha = bytes(meta.get("drafter_sha256", b"\x00" * 32))
    if len(sha) != 32:
        raise ValueError("drafter_sha256 must be exactly 32 bytes")

    meta_bytes = _REPLAY_META_STRUCT.pack(
        int(meta.get("session_id", 0)),
        int(meta.get("cycle_id", 0)),
        int(meta.get("prefix_hash_lo", 0)),
        int(meta.get("prefix_hash_hi", 0)),
        int(meta.get("rng_seed", 0)),
        int(meta.get("rng_counter", 0)),
        int(meta.get("target_quant_id", 0)),
        int(meta.get("grammar_schema_id", 0)),
        sha,
        int(meta.get("anchor_pos", 0)),
        int(meta.get("replay_eligibility_mask", 0)),
        int(meta.get("target_bonus_token", -1)),
        float(meta.get("target_r_break_lse", 0.0)),
        float(meta.get("target_r_break_entropy", math.nan)),
        float(meta.get("target_r_break_rejected_logp", math.nan)),
        float(meta.get("target_r_break_bonus_logp", 0.0)),
        float(meta.get("draft_r_break_rejected_logp", 0.0)),
        float(meta.get("temp", 0.0)),
        float(meta.get("top_p", 1.0)),
        float(meta.get("min_p", 0.0)),
        int(meta.get("top_k", 0)),
        int(meta.get("min_tokens_to_keep", 1)),
        int(meta.get("token_map_ver", 0)),
        int(meta.get("n_accepted", 0)),
        int(meta.get("r_break_idx", 0)),
        int(meta.get("engram_mode", 0)),
        int(meta.get("ced_mode", 0)),
        int(meta.get("prefix_hit_flags", 0)),
        int(meta.get("penalty_flags", 0)),
        0,  # top_l_count strictly 0
        int(meta.get("domain_segment", 0)),
        int(meta.get("timing_src", 0)),
        int(meta.get("flags", 0)),
        int(meta.get("draft_us", 0)),
        int(meta.get("verify_us", 0)),
    )

    linear = bytearray(n_chunks * REPLAY_FRAME_BODY_BYTES)
    linear[: len(meta_bytes)] = meta_bytes
    linear[len(meta_bytes) : len(meta_bytes) + len(soa_bytes)] = soa_bytes

    chunks: list[bytes] = []
    for ci in range(n_chunks):
        ch = bytearray(REPLAY_CHUNK_BYTES)
        _FRAME_HDR_STRUCT.pack_into(ch, 0, REPLAY_MAGIC, 0, frame_seq, n_chunks, ci, n_slots, SCHEMA_VER)
        start = ci * REPLAY_FRAME_BODY_BYTES
        ch[REPLAY_FRAME_HDR_BYTES:] = linear[start : start + REPLAY_FRAME_BODY_BYTES]
        struct.pack_into("<I", ch, 4, replay_chunk_crc32c(ch))
        chunks.append(bytes(ch))
    return chunks


_META_KEYS = (
    "session_id",
    "cycle_id",
    "prefix_hash_lo",
    "prefix_hash_hi",
    "rng_seed",
    "rng_counter",
    "target_quant_id",
    "grammar_schema_id",
    "drafter_sha256",
    "anchor_pos",
    "replay_eligibility_mask",
    "target_bonus_token",
    "target_r_break_lse",
    "target_r_break_entropy",
    "target_r_break_rejected_logp",
    "target_r_break_bonus_logp",
    "draft_r_break_rejected_logp",
    "temp",
    "top_p",
    "min_p",
    "top_k",
    "min_tokens_to_keep",
    "token_map_ver",
    "n_accepted",
    "r_break_idx",
    "engram_mode",
    "ced_mode",
    "prefix_hit_flags",
    "penalty_flags",
    "top_l_count",
    "domain_segment",
    "timing_src",
    "flags",
    "draft_us",
    "verify_us",
)


def decode_replay_chunks(chunks: Sequence[bytes]) -> ReplayRecord:
    """Decode and CRC-verify 1..3 framed ``Up5ReplayChunk1K`` chunks."""
    chunk_count = len(chunks)
    if chunk_count == 0 or chunk_count > REPLAY_MAX_CHUNKS:
        raise ValueError(f"Invalid replay chunk count: {chunk_count}")
    magic0, _crc0, seq0, rc0, ci0, n_slots0, ver0 = _FRAME_HDR_STRUCT.unpack_from(chunks[0], 0)
    if magic0 != REPLAY_MAGIC or ver0 != SCHEMA_VER or ci0 != 0 or rc0 != chunk_count:
        raise ValueError("Invalid header in replay chunk 0")
    if replay_chunk_count(n_slots0) != chunk_count:
        raise ValueError("Replay chunk_count does not match n_slots framing")

    linear = bytearray()
    for idx, ch in enumerate(chunks):
        if not verify_replay_chunk_crc(ch):
            raise ValueError(f"Replay chunk {idx} failed CRC32C check")
        magic, _crc, seq, rc, ci, ns, ver = _FRAME_HDR_STRUCT.unpack_from(ch, 0)
        if (magic, seq, rc, ci, ns, ver) != (REPLAY_MAGIC, seq0, chunk_count, idx, n_slots0, SCHEMA_VER):
            raise ValueError(f"Replay chunk {idx} header sequence mismatch")
        linear.extend(ch[REPLAY_FRAME_HDR_BYTES:])

    meta_dict = dict(zip(_META_KEYS, _REPLAY_META_STRUCT.unpack_from(linear, 0)))
    if meta_dict["top_l_count"] != 0:
        raise ValueError("Decoded replay record violates top_l_count == 0 invariant")
    soa_end = REPLAY_META_BYTES + n_slots0 * REPLAY_SLOT_SOA_BYTES
    return ReplayRecord(
        meta=meta_dict,
        n_slots=n_slots0,
        soa_bytes=bytes(linear[REPLAY_META_BYTES:soa_end]),
        frame_seq=seq0,
    )


# ============================================================================
# 3. STRICT TENANT WHITELIST & FAIL-CLOSED ELIGIBILITY MASK
# ============================================================================


def _is_valid_tenant_token(tenant_id: str) -> bool:
    if not tenant_id or len(tenant_id) > 128:
        return False
    for ch in tenant_id:
        code = ord(ch)
        if code <= 0x20 or code >= 0x7F or ch in ("*", "?", ",", "/", "\\"):
            return False
    return True


class TenantWhitelist:
    """Explicit exact-match tenant whitelist (wildcards ``*``/``?`` forbidden)."""

    def __init__(self, tenants: Sequence[str] = ()) -> None:
        self._allowed: set[str] = set()
        for t in tenants:
            self.add(t)

    def add(self, tenant_id: str) -> None:
        if not _is_valid_tenant_token(tenant_id):
            raise ValueError(
                f"Invalid tenant_id {tenant_id!r}: empty, wildcard '*', '?', whitespace, "
                "and path/list separators are forbidden"
            )
        self._allowed.add(tenant_id)

    @classmethod
    def from_csv(cls, csv_text: str) -> TenantWhitelist:
        wl = cls()
        if not csv_text:
            return wl
        for raw_item in csv_text.split(","):
            token = raw_item.strip(" \t")
            wl.add(token)
        return wl

    def is_allowed(self, tenant_id: str) -> bool:
        if not _is_valid_tenant_token(tenant_id):
            return False
        return tenant_id in self._allowed

    def __len__(self) -> int:
        return len(self._allowed)


@dataclasses.dataclass(frozen=True)
class EligibilityInputs:
    """Fail-closed Mode 2 eligibility inputs (mirroring ``Up5EligibilityInputs``)."""

    target_quant_id: int
    tenant_id: str
    token_map_ver: int
    has_image_mask: bool = False
    has_inputs_embeds: bool = False
    has_active_grammar: bool = False
    has_penalties: bool = False
    has_kernel1b: bool = False
    has_ced_partial: bool = False
    has_unpinned_prefix_cache: bool = False
    has_vl_bias_active: bool = True  # Fail-closed default: 40/40 live 1214 target layers have bias_vl!
    has_target_logits_avail: bool = False
    is_neural_draft_source: bool = False
    pii_clean_verified: bool = False


def compute_replay_eligibility_mask(
    inputs: EligibilityInputs,
    whitelist: TenantWhitelist,
) -> int:
    """Compute 10-bit fail-closed ``replay_eligibility_mask``."""
    mask = 0
    if not inputs.has_image_mask and not inputs.has_inputs_embeds:
        mask |= ELIG_TEXT_ONLY
    if not inputs.has_active_grammar:
        mask |= ELIG_NO_GRAMMAR
    if not inputs.has_penalties and not inputs.has_kernel1b:
        mask |= ELIG_NO_PENALTIES
    if whitelist.is_allowed(inputs.tenant_id):
        mask |= ELIG_TENANT_WHITELISTED
    if inputs.pii_clean_verified:
        mask |= ELIG_NO_PII_HIT
    if not inputs.has_ced_partial and not inputs.has_unpinned_prefix_cache:
        mask |= ELIG_NO_PREFIX_CACHE_DIVERG
    if inputs.target_quant_id != 0 and inputs.token_map_ver != 0:
        mask |= ELIG_PINNED_QUANT_AND_MAP
    if inputs.has_target_logits_avail:
        mask |= ELIG_TARGET_LOGITS_AVAIL
    if inputs.is_neural_draft_source:
        mask |= ELIG_NEURAL_DRAFT_SOURCE
    if not inputs.has_vl_bias_active:
        mask |= ELIG_NO_MHC_VL_BIAS_ACTIVE
    return mask


def is_replay_eligible(mask: int) -> bool:
    """Return True iff every required bit in ``ELIG_REQUIRED_MASK`` (0x027F) is set."""
    return (mask & ELIG_REQUIRED_MASK) == ELIG_REQUIRED_MASK


# ============================================================================
# 4. WHOLE-SESSION PII SCRUBBER & DROPPER
# ============================================================================


@dataclasses.dataclass(frozen=True)
class PiiHit:
    """Structured PII detection hit (never stores the matched secret text)."""

    category: str
    start: int
    end: int


_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("ssn", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    ("pem_private_key", re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("api_token", re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{20,}|glpat-[A-Za-z0-9_\-]{20,}|ghp_[A-Za-z0-9]{20,})\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]{16,}=*", re.IGNORECASE)),
    ("ipv4", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
    ("phone_us", re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?[2-9]\d{2}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")),
)

_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


def _luhn_ok(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    parity = len(digits) % 2
    for idx, ch in enumerate(digits):
        d = ord(ch) - 48
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (total % 10) == 0


def scan_text_for_pii(text: str) -> list[PiiHit]:
    """Return non-secret PII hit descriptors for ``text``."""
    hits: list[PiiHit] = []
    for category, pat in _PII_PATTERNS:
        for m in pat.finditer(text):
            hits.append(PiiHit(category=category, start=m.start(), end=m.end()))
    for m in _CARD_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if _luhn_ok(digits):
            hits.append(PiiHit(category="credit_card", start=m.start(), end=m.end()))
    hits.sort(key=lambda h: (h.start, h.end, h.category))
    return hits


def scrub_text_pii(text: str) -> tuple[str, list[PiiHit]]:
    """Redact detected PII spans in ``text`` with ``[REDACTED:<category>]``."""
    hits = scan_text_for_pii(text)
    if not hits:
        return text, []
    # Merge overlapping spans deterministically (earliest start, longest end).
    merged: list[PiiHit] = []
    for hit in hits:
        if merged and hit.start < merged[-1].end:
            if hit.end > merged[-1].end:
                merged[-1] = PiiHit(category=merged[-1].category, start=merged[-1].start, end=hit.end)
            continue
        merged.append(hit)
    out: list[str] = []
    cursor = 0
    for hit in merged:
        out.append(text[cursor : hit.start])
        out.append(f"[REDACTED:{hit.category}]")
        cursor = hit.end
    out.append(text[cursor:])
    return "".join(out), hits


class WholeSessionPiiDropper:
    """Buffers records per session and drops the ENTIRE session on any PII hit."""

    def __init__(self) -> None:
        self._buffered: dict[int, list[bytes]] = {}
        self._tainted_sessions: set[int] = set()
        self.dropped_sessions: int = 0
        self.dropped_records: int = 0
        self.hit_categories: dict[str, int] = {}

    def ingest(self, session_id: int, text: str, record_payload: bytes) -> bool:
        """Buffer ``record_payload`` iff ``session_id`` stays completely PII-free.

        Returns False and retroactively purges all prior records for ``session_id``
        when any PII hit is detected in ``text`` or if ``session_id`` was tainted.
        """
        if session_id in self._tainted_sessions:
            self.dropped_records += 1
            return False
        hits = scan_text_for_pii(text)
        if hits:
            self._tainted_sessions.add(session_id)
            prior = self._buffered.pop(session_id, [])
            self.dropped_sessions += 1
            self.dropped_records += len(prior) + 1
            for h in hits:
                self.hit_categories[h.category] = self.hit_categories.get(h.category, 0) + 1
            return False
        self._buffered.setdefault(session_id, []).append(record_payload)
        return True

    def finalize_session(self, session_id: int) -> list[bytes]:
        """Release all buffered records for a clean session (empty if tainted/absent)."""
        if session_id in self._tainted_sessions:
            self._buffered.pop(session_id, None)
            return []
        return self._buffered.pop(session_id, [])

    def is_tainted(self, session_id: int) -> bool:
        return session_id in self._tainted_sessions

    def drain_clean_sessions(self) -> dict[int, list[bytes]]:
        """Release and clear all currently clean buffered sessions."""
        out = dict(self._buffered)
        self._buffered.clear()
        return out


# ============================================================================
# 5. CHUNKED ZSTD-6 / ZLIB-6 / RAW SHARD WRITER & READER (O_NOFOLLOW + 0600)
# ============================================================================


def _compress_payload(raw: bytes, codec: str) -> tuple[int, bytes]:
    if codec == "raw":
        return SHARD_CODEC_RAW, raw
    if codec == "zlib-6":
        return SHARD_CODEC_ZLIB6, zlib.compress(raw, level=6)
    if codec == "zstd-6":
        try:
            import zstandard  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Requested codec='zstd-6' but optional package 'zstandard' is not installed"
            ) from exc
        cctx = zstandard.ZstdCompressor(level=6)
        return SHARD_CODEC_ZSTD6, cctx.compress(raw)
    if codec == "auto":
        try:
            import zstandard  # type: ignore[import-not-found]
        except ImportError:
            return SHARD_CODEC_ZLIB6, zlib.compress(raw, level=6)
        cctx = zstandard.ZstdCompressor(level=6)
        return SHARD_CODEC_ZSTD6, cctx.compress(raw)
    raise ValueError(f"Unsupported shard codec: {codec!r}")


def _decompress_payload(codec_id: int, payload: bytes, raw_len: int) -> bytes:
    if codec_id == SHARD_CODEC_RAW:
        raw = payload
    elif codec_id == SHARD_CODEC_ZLIB6:
        raw = zlib.decompress(payload)
    elif codec_id == SHARD_CODEC_ZSTD6:
        try:
            import zstandard  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Shard uses ZSTD-6 but optional package 'zstandard' is not installed"
            ) from exc
        dctx = zstandard.ZstdDecompressor()
        raw = dctx.decompress(payload, max_output_size=raw_len)
    else:
        raise ValueError(f"Unknown shard codec_id={codec_id}")
    if len(raw) != raw_len:
        raise ValueError(f"Decompressed shard length mismatch: expected {raw_len}, got {len(raw)}")
    return raw


def _validate_output_dir(output_dir: Path, require_non_symlink: bool = True) -> Path:
    lst = os.lstat(output_dir)
    if require_non_symlink and stat.S_ISLNK(lst.st_mode):
        raise ValueError(f"Refusing symlink output_dir: {output_dir}")
    resolved = Path(os.path.realpath(output_dir))
    rst = os.stat(resolved)
    if not stat.S_ISDIR(rst.st_mode):
        raise ValueError(f"Resolved output_dir is not a directory: {resolved}")
    if require_non_symlink and (lst.st_dev != rst.st_dev or lst.st_ino != rst.st_ino):
        raise ValueError(f"Symlink component detected in output_dir: {output_dir}")
    return resolved


def _open_new_shard_fd(resolved_dir: Path, filename: str) -> int:
    if (
        not filename
        or len(filename) > 192
        or filename.startswith(".")
        or ".." in filename
        or "/" in filename
        or "\\" in filename
    ):
        raise ValueError(f"Invalid shard filename: {filename!r}")
    full_path = resolved_dir / filename
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    fd = os.open(full_path, flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise ValueError(f"Shard path is not a single-link regular file: {full_path}")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        n = os.write(fd, view[written:])
        if n <= 0:
            raise OSError("os.write() returned <= 0 bytes")
        written += n


def read_shard_file(path: Path) -> tuple[int, list[bytes]]:
    """Read, decompress, CRC32C-verify, and split a length-prefixed shard file."""
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    fd = os.open(path, flags)
    try:
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        blob = b"".join(chunks)
    finally:
        os.close(fd)

    if len(blob) < _SHARD_ENV_STRUCT.size:
        raise ValueError("Truncated UP5 shard envelope")
    magic, codec_id, raw_len, expected_crc, payload_len = _SHARD_ENV_STRUCT.unpack_from(blob, 0)
    if magic != SHARD_ENVELOPE_MAGIC:
        raise ValueError("Invalid UP5 shard envelope magic")
    payload = blob[_SHARD_ENV_STRUCT.size :]
    if len(payload) != payload_len:
        raise ValueError("UP5 shard payload length mismatch")
    raw = _decompress_payload(codec_id, payload, raw_len)
    if crc32c(raw) != expected_crc:
        raise ValueError("UP5 shard CRC32C verification failed")

    records: list[bytes] = []
    pos = 0
    while pos < len(raw):
        if pos + 4 > len(raw):
            raise ValueError("Truncated record length prefix inside UP5 shard")
        rec_len = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        if pos + rec_len > len(raw):
            raise ValueError("Truncated record body inside UP5 shard")
        records.append(raw[pos : pos + rec_len])
        pos += rec_len
    return codec_id, records


@dataclasses.dataclass(frozen=True)
class TelemetryFlusherConfig:
    """Configuration for ``Up5TelemetryFlusher``."""

    output_dir: Path
    tenant_whitelist: TenantWhitelist
    codec: str = "auto"  # "auto" (zstd-6 if installed else zlib-6), "zstd-6", "zlib-6", "raw"
    max_shard_bytes: int = 64 * 1024 * 1024
    max_dir_bytes: int = 4 * 1024 * 1024 * 1024
    min_free_bytes: int = 0
    require_non_symlink: bool = True


@dataclasses.dataclass(frozen=True)
class ShardManifestEntry:
    """Metadata emitted per written offline replay shard."""

    filename: str
    codec_id: int
    record_count: int
    raw_bytes: int
    stored_bytes: int
    raw_crc32c: int
    file_sha256: str
    target_quant_id: int
    drafter_sha256_hex: str
    engram_mode: int
    min_tokens_to_keep: int
    schema_ver: int = SCHEMA_VER


class Up5TelemetryFlusher:
    """Fail-closed offline replay flusher with whole-session PII drop and shard rotation."""

    def __init__(self, config: TelemetryFlusherConfig) -> None:
        self._cfg = config
        self._resolved_dir = _validate_output_dir(
            Path(config.output_dir), require_non_symlink=config.require_non_symlink
        )
        self._pii = WholeSessionPiiDropper()
        self._shard_idx = 0
        self._dir_bytes_used = self._compute_dir_bytes()
        self.dropped_ineligible = 0
        self.dropped_quota = 0
        self.written_records = 0
        self.manifests: list[ShardManifestEntry] = []

    @property
    def pii_dropper(self) -> WholeSessionPiiDropper:
        return self._pii

    @property
    def resolved_dir(self) -> Path:
        return self._resolved_dir

    def _compute_dir_bytes(self) -> int:
        total = 0
        for entry in os.scandir(self._resolved_dir):
            st = entry.stat(follow_symlinks=False)
            if stat.S_ISREG(st.st_mode):
                total += st.st_size
        return total

    def ingest_replay_record(
        self,
        *,
        meta: Mapping[str, Any],
        soa_bytes: bytes,
        n_slots: int,
        elig_inputs: EligibilityInputs,
        session_text: str,
        frame_seq: int = 1,
    ) -> bool:
        """Gate on fail-closed eligibility + ``top_l_count == 0`` + whole-session PII."""
        computed_mask = compute_replay_eligibility_mask(elig_inputs, self._cfg.tenant_whitelist)
        declared_mask = int(meta.get("replay_eligibility_mask", 0))
        if not is_replay_eligible(computed_mask) or not is_replay_eligible(declared_mask):
            self.dropped_ineligible += 1
            return False
        if int(meta.get("top_l_count", 0)) != 0:
            self.dropped_ineligible += 1
            return False

        tagged_meta = dict(meta)
        tagged_meta["replay_eligibility_mask"] = computed_mask
        chunks = encode_replay_chunks(tagged_meta, soa_bytes, n_slots=n_slots, frame_seq=frame_seq)
        packed = b"".join(chunks)
        session_id = int(tagged_meta.get("session_id", 0))
        ok = self._pii.ingest(session_id, session_text, packed)
        if not ok:
            self.dropped_ineligible += 1
        return ok

    def flush_session(
        self,
        session_id: int,
        *,
        target_quant_id: int,
        drafter_sha256: bytes,
        engram_mode: int,
        min_tokens_to_keep: int,
    ) -> list[ShardManifestEntry]:
        """Flush a clean finalized session into 1+ owner-only ``0600`` shards."""
        records = self._pii.finalize_session(session_id)
        if not records:
            return []
        return self._write_records_sharded(
            records,
            target_quant_id=target_quant_id,
            drafter_sha256=drafter_sha256,
            engram_mode=engram_mode,
            min_tokens_to_keep=min_tokens_to_keep,
        )

    def _check_quota(self, add_bytes: int) -> bool:
        if self._cfg.max_dir_bytes > 0 and self._dir_bytes_used + add_bytes > self._cfg.max_dir_bytes:
            self.dropped_quota += 1
            return False
        if self._cfg.min_free_bytes > 0:
            free = shutil.disk_usage(self._resolved_dir).free
            if free < self._cfg.min_free_bytes or (free - self._cfg.min_free_bytes) < add_bytes:
                self.dropped_quota += 1
                return False
        return True

    def _write_one_shard(
        self,
        batch: Sequence[bytes],
        *,
        target_quant_id: int,
        drafter_sha256: bytes,
        engram_mode: int,
        min_tokens_to_keep: int,
    ) -> ShardManifestEntry | None:
        if len(drafter_sha256) != 32:
            raise ValueError("drafter_sha256 must be exactly 32 bytes")
        raw = bytearray()
        for rec in batch:
            raw.extend(struct.pack("<I", len(rec)))
            raw.extend(rec)
        raw_bytes = bytes(raw)
        raw_crc = crc32c(raw_bytes)
        codec_id, payload = _compress_payload(raw_bytes, self._cfg.codec)
        env = _SHARD_ENV_STRUCT.pack(
            SHARD_ENVELOPE_MAGIC, codec_id, len(raw_bytes), raw_crc, len(payload)
        )
        blob = env + payload
        if not self._check_quota(len(blob)):
            return None

        filename = f"replay_shard_{self._shard_idx:06d}.up5s"
        self._shard_idx += 1
        fd = _open_new_shard_fd(self._resolved_dir, filename)
        try:
            _write_all(fd, blob)
        finally:
            os.close(fd)

        self._dir_bytes_used += len(blob)
        self.written_records += len(batch)
        entry = ShardManifestEntry(
            filename=filename,
            codec_id=codec_id,
            record_count=len(batch),
            raw_bytes=len(raw_bytes),
            stored_bytes=len(blob),
            raw_crc32c=raw_crc,
            file_sha256=hashlib.sha256(blob).hexdigest(),
            target_quant_id=target_quant_id,
            drafter_sha256_hex=drafter_sha256.hex(),
            engram_mode=engram_mode,
            min_tokens_to_keep=min_tokens_to_keep,
        )
        self.manifests.append(entry)
        return entry

    def _write_records_sharded(
        self,
        records: Sequence[bytes],
        *,
        target_quant_id: int,
        drafter_sha256: bytes,
        engram_mode: int,
        min_tokens_to_keep: int,
    ) -> list[ShardManifestEntry]:
        emitted: list[ShardManifestEntry] = []
        batch: list[bytes] = []
        batch_bytes = 0
        for rec in records:
            rec_total = len(rec) + 4
            if batch and batch_bytes + rec_total > self._cfg.max_shard_bytes:
                entry = self._write_one_shard(
                    batch,
                    target_quant_id=target_quant_id,
                    drafter_sha256=drafter_sha256,
                    engram_mode=engram_mode,
                    min_tokens_to_keep=min_tokens_to_keep,
                )
                if entry is not None:
                    emitted.append(entry)
                batch = []
                batch_bytes = 0
            batch.append(rec)
            batch_bytes += rec_total
        if batch:
            entry = self._write_one_shard(
                batch,
                target_quant_id=target_quant_id,
                drafter_sha256=drafter_sha256,
                engram_mode=engram_mode,
                min_tokens_to_keep=min_tokens_to_keep,
            )
            if entry is not None:
                emitted.append(entry)
        return emitted

    def write_manifest_json(self, filename: str = "manifest.json") -> Path:
        """Write an owner-only ``0600`` JSON manifest summarizing written shards."""
        fd = _open_new_shard_fd(self._resolved_dir, filename)
        payload = json.dumps(
            {
                "schema_ver": SCHEMA_VER,
                "written_records": self.written_records,
                "dropped_ineligible": self.dropped_ineligible,
                "dropped_quota": self.dropped_quota,
                "pii_dropped_sessions": self._pii.dropped_sessions,
                "pii_dropped_records": self._pii.dropped_records,
                "pii_hit_categories": self._pii.hit_categories,
                "shards": [dataclasses.asdict(m) for m in self.manifests],
            },
            indent=2,
            sort_keys=True,
        ).encode("utf-8")
        try:
            _write_all(fd, payload)
        finally:
            os.close(fd)
        return self._resolved_dir / filename


# ============================================================================
# 6. SPLIT REPLAY VALIDATORS (RT2-D5-19: GATE A + GATE B)
# ============================================================================


def _normalize_probs(vec: Sequence[float], name: str) -> list[float]:
    if not vec:
        raise ValueError(f"{name} must be non-empty")
    out: list[float] = []
    total = 0.0
    for v in vec:
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            raise ValueError(f"{name} contains invalid probability {fv!r}")
        out.append(fv)
        total += fv
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError(f"{name} sums to non-positive/non-finite mass {total!r}")
    return [x / total for x in out]


def _kl_divergence_nats(p: Sequence[float], q: Sequence[float], eps: float = 1e-15) -> float:
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0.0:
            total += pi * math.log(pi / max(qi, eps))
    return total


def _reconstruct_bucket_approx(p: Sequence[float], top_k: int) -> list[float]:
    if top_k <= 0 or top_k >= len(p):
        return list(p)
    order = sorted(range(len(p)), key=lambda i: p[i], reverse=True)
    head = order[:top_k]
    tail = order[top_k:]
    tail_mass = sum(p[i] for i in tail)
    q = [0.0] * len(p)
    for i in head:
        q[i] = p[i]
    if tail:
        u = tail_mass / len(tail)
        for i in tail:
            q[i] = u
    return q


@dataclasses.dataclass(frozen=True)
class GateAResult:
    """Result of Gate A (peaked holdout sparse tail-bucket KL truncation check)."""

    passed: bool
    mean_kl_nats: float
    max_kl_nats: float
    threshold_nats: float
    top_k: int
    row_count: int


def validate_gate_a_bucket_kl(
    exact_rows: Sequence[Sequence[float]],
    *,
    top_k: int = 64,
    approx_rows: Sequence[Sequence[float]] | None = None,
    max_kl_nats: float = GATE_A_MAX_KL_NATS,
) -> GateAResult:
    """Validate Gate A: ``KL_bucket_err <= 0.003`` nats on peaked holdout rows.

    When ``approx_rows`` is omitted, reconstructs the canonical top-K + uniform
    tail bucket approximation from each exact row.
    """
    if not exact_rows:
        raise ValueError("exact_rows must be non-empty")
    if approx_rows is not None and len(approx_rows) != len(exact_rows):
        raise ValueError("approx_rows length must match exact_rows")

    kls: list[float] = []
    for idx, row in enumerate(exact_rows):
        p = _normalize_probs(row, f"exact_rows[{idx}]")
        if approx_rows is not None:
            q = _normalize_probs(approx_rows[idx], f"approx_rows[{idx}]")
            if len(q) != len(p):
                raise ValueError(f"Row {idx} vocabulary length mismatch")
        else:
            q = _reconstruct_bucket_approx(p, top_k)
        kl = _kl_divergence_nats(p, q)
        if not math.isfinite(kl):
            return GateAResult(
                passed=False,
                mean_kl_nats=math.inf,
                max_kl_nats=math.inf,
                threshold_nats=max_kl_nats,
                top_k=top_k,
                row_count=len(exact_rows),
            )
        kls.append(kl)

    mean_kl = sum(kls) / len(kls)
    max_kl = max(kls)
    return GateAResult(
        passed=(max_kl <= max_kl_nats),
        mean_kl_nats=mean_kl,
        max_kl_nats=max_kl,
        threshold_nats=max_kl_nats,
        top_k=top_k,
        row_count=len(exact_rows),
    )


@dataclasses.dataclass(frozen=True)
class GateBResult:
    """Result of Gate B (``P-TEACHER-QUANT-DRIFT``: oQ4e vs BF16 + top-K recall)."""

    passed: bool
    mean_kl_nats: float
    max_kl_nats: float
    min_top_k_recall: float
    mean_top_k_recall: float
    recall_k: int
    row_count: int
    max_mean_kl_nats: float
    max_row_kl_nats: float
    min_recall_threshold: float


def validate_gate_b_teacher_quant_drift(
    bf16_rows: Sequence[Sequence[float]],
    oq4e_rows: Sequence[Sequence[float]],
    *,
    recall_k: int = 512,
    min_recall: float = GATE_B_MIN_TOP512_RECALL,
    max_mean_kl_nats: float = GATE_B_DEFAULT_MAX_MEAN_KL_NATS,
    max_row_kl_nats: float = GATE_B_DEFAULT_MAX_ROW_KL_NATS,
) -> GateBResult:
    """Validate Gate B: ``P-TEACHER-QUANT-DRIFT`` between BF16 and oQ4e teachers."""
    if not bf16_rows or len(bf16_rows) != len(oq4e_rows):
        raise ValueError("bf16_rows and oq4e_rows must be non-empty and equal length")
    if recall_k <= 0:
        raise ValueError("recall_k must be positive")

    kls: list[float] = []
    recalls: list[float] = []
    for idx, (r_ref, r_q) in enumerate(zip(bf16_rows, oq4e_rows)):
        p = _normalize_probs(r_ref, f"bf16_rows[{idx}]")
        q = _normalize_probs(r_q, f"oq4e_rows[{idx}]")
        if len(p) != len(q):
            raise ValueError(f"Row {idx} vocabulary length mismatch")
        kl = _kl_divergence_nats(p, q)
        if not math.isfinite(kl):
            return GateBResult(
                passed=False,
                mean_kl_nats=math.inf,
                max_kl_nats=math.inf,
                min_top_k_recall=0.0,
                mean_top_k_recall=0.0,
                recall_k=recall_k,
                row_count=len(bf16_rows),
                max_mean_kl_nats=max_mean_kl_nats,
                max_row_kl_nats=max_row_kl_nats,
                min_recall_threshold=min_recall,
            )
        kls.append(kl)
        eff_k = min(recall_k, len(p))
        top_ref = set(sorted(range(len(p)), key=lambda i: p[i], reverse=True)[:eff_k])
        top_q = set(sorted(range(len(q)), key=lambda i: q[i], reverse=True)[:eff_k])
        recalls.append(len(top_ref & top_q) / eff_k)

    mean_kl = sum(kls) / len(kls)
    max_kl = max(kls)
    min_rec = min(recalls)
    mean_rec = sum(recalls) / len(recalls)
    passed = (
        mean_kl <= max_mean_kl_nats
        and max_kl <= max_row_kl_nats
        and min_rec > min_recall
    )
    return GateBResult(
        passed=passed,
        mean_kl_nats=mean_kl,
        max_kl_nats=max_kl,
        min_top_k_recall=min_rec,
        mean_top_k_recall=mean_rec,
        recall_k=recall_k,
        row_count=len(bf16_rows),
        max_mean_kl_nats=max_mean_kl_nats,
        max_row_kl_nats=max_row_kl_nats,
        min_recall_threshold=min_recall,
    )
