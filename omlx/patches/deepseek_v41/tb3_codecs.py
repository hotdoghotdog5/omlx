# SPDX-License-Identifier: MIT
"""Track B (TB-3) Strictly Opt-In Bounded-KLD Compression Policy & Byte Accounting.

All Track B TB-3 compression flags are STRICTLY OFF by default (`none` / `False`)
so Track A (`0.000`-nat lossless / Gate-2 effectively-lossless) experiences
0.000000% drift unless the operator explicitly opts in via CLI flags:

  --opt-in-engram-codec={none,fp6_e2m3_if_g2_fail,fp6_e2m3_nz,l1_lossless_l14_fp6_nz,fp6_sc127,q5_g256,q4_g64,m5eng_pq}
    (`fp6_e2m3_if_g2_fail` is an explicit alias for `fp6_e2m3_nz` when Gate 2 fails)
  --opt-in-moe-q3-g64
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# Canonical Track B TB-3 Engram codec IDs matching codecs/tb3_engram_codecs.h
TB3_ENGRAM_CODEC_NONE = 0
TB3_ENGRAM_CODEC_FP6_E2M3_NZ = 1
TB3_ENGRAM_CODEC_L1_LOSSLESS_L14_FP6_NZ = 2
TB3_ENGRAM_CODEC_FP6_SC127 = 3
TB3_ENGRAM_CODEC_Q5_G256 = 4
TB3_ENGRAM_CODEC_Q4_G64 = 5
TB3_ENGRAM_CODEC_M5ENG_PQ = 6

TB3_ENGRAM_CODEC_CHOICES: tuple[str, ...] = (
    "none",
    "fp6_e2m3_if_g2_fail",
    "fp6_e2m3_nz",
    "l1_lossless_l14_fp6_nz",
    "fp6_sc127",
    "q5_g256",
    "q4_g64",
    "m5eng_pq",
)

TB3_ENGRAM_CODEC_NAME_TO_ID: dict[str, int] = {
    "none": TB3_ENGRAM_CODEC_NONE,
    "fp6_e2m3_if_g2_fail": TB3_ENGRAM_CODEC_FP6_E2M3_NZ,
    "fp6_e2m3_nz": TB3_ENGRAM_CODEC_FP6_E2M3_NZ,
    "l1_lossless_l14_fp6_nz": TB3_ENGRAM_CODEC_L1_LOSSLESS_L14_FP6_NZ,
    "fp6_sc127": TB3_ENGRAM_CODEC_FP6_SC127,
    "q5_g256": TB3_ENGRAM_CODEC_Q5_G256,
    "q4_g64": TB3_ENGRAM_CODEC_Q4_G64,
    "m5eng_pq": TB3_ENGRAM_CODEC_M5ENG_PQ,
}

# Exact 1214 Engram & MoE geometry constants (matching v41_metal41_abi.h & RT1-D2-24)
ENGRAM_L1_ROWS = 384_006_168
ENGRAM_L14_ROWS = 384_016_682
ENGRAM_TOTAL_ROWS = ENGRAM_L1_ROWS + ENGRAM_L14_ROWS  # 768,022,850

MOE_NUM_LAYERS = 40
MOE_NUM_EXPERTS = 384
MOE_W13_NT = 72
MOE_W13_KT = 40
MOE_W2_NT = 80
MOE_W2_KT = 18
MOE_Q3_G64_TILE_BYTES = 3584  # 512 B (scale,bias) + 3,072 B 3-bit codes = 3.50 b/wt exact
MOE_Q3_G64_W13_LAYER_BYTES = MOE_NUM_EXPERTS * MOE_W13_NT * MOE_W13_KT * MOE_Q3_G64_TILE_BYTES
MOE_Q3_G64_W2_LAYER_BYTES = MOE_NUM_EXPERTS * MOE_W2_NT * MOE_W2_KT * MOE_Q3_G64_TILE_BYTES
MOE_Q3_G64_TOTAL_40L_BYTES = MOE_NUM_LAYERS * (MOE_Q3_G64_W13_LAYER_BYTES + MOE_Q3_G64_W2_LAYER_BYTES)

# RT1-D2-24 exact reconciled MoE baseline byte totals (cpu_w03_moe_240_census.json / v3 §5.2)
MOE_RAW_MXFP4_G32_40L_BYTES = 288_777_830_400  # 268.9453125 GiB (4.25 b/wt)
MOE_LIVE_36B2_4C4_40L_BYTES = 276_462_834_752  # 257.476074 GiB
MOE_TRACK_A_2C_40L_BYTES = 276_040_886_272     # 257.083090 GiB (2c default: 79/80 B2_14S2 + L39.W2 B2(120))
MOE_TRACK_A_36B1_4B2_40L_BYTES = 274_508_963_840  # 255.656402 GiB
MOE_TRACK_A_40L_B1_40L_BYTES = 274_341_314_560    # 255.500259 GiB

_GIB = float(1 << 30)


@dataclass(frozen=True)
class Tb3OptInConfig:
    """Immutable Track B TB-3 opt-in configuration (strictly OFF by default)."""

    opt_in_engram_codec: str = "none"
    opt_in_moe_q3_g64: bool = False
    pq_code_bytes: int = 16

    def __post_init__(self) -> None:
        if self.opt_in_engram_codec not in TB3_ENGRAM_CODEC_NAME_TO_ID:
            raise ValueError(
                f"opt_in_engram_codec must be one of {TB3_ENGRAM_CODEC_CHOICES}, "
                f"got {self.opt_in_engram_codec!r}"
            )
        if type(self.opt_in_moe_q3_g64) is not bool:
            raise TypeError(
                f"opt_in_moe_q3_g64 must be bool, got {type(self.opt_in_moe_q3_g64).__name__}"
            )
        if self.pq_code_bytes not in (8, 16, 24):
            raise ValueError(
                f"pq_code_bytes must be 8, 16, or 24, got {self.pq_code_bytes!r}"
            )

    @property
    def is_track_a_untouched(self) -> bool:
        """True iff both Track B TB-3 flags are strictly OFF (default Track A path)."""
        return self.opt_in_engram_codec == "none" and not self.opt_in_moe_q3_g64

    @property
    def engram_codec_id(self) -> int:
        """Numeric V41Tb3EngramCodec enum ID."""
        return TB3_ENGRAM_CODEC_NAME_TO_ID[self.opt_in_engram_codec]

    @property
    def engram_residency_sets(self) -> int:
        """Exact MTLResidencySet count required for Engram under this codec."""
        if self.opt_in_engram_codec in ("fp6_e2m3_if_g2_fail", "fp6_e2m3_nz", "fp6_sc127"):
            return 6
        if self.opt_in_engram_codec == "q5_g256":
            return 6
        if self.opt_in_engram_codec == "q4_g64":
            return 5
        if self.opt_in_engram_codec == "m5eng_pq":
            return 1
        # "none" (Track A ECF4/tANS) and "l1_lossless_l14_fp6_nz" use 7 sets (24/32 map).
        return 7


def validate_opt_in_engram_codec(value: str | None) -> str:
    """Validate and normalize --opt-in-engram-codec value, defaulting strictly to 'none'."""
    if value is None:
        return "none"
    norm = str(value).strip().lower()
    if norm not in TB3_ENGRAM_CODEC_NAME_TO_ID:
        raise ValueError(
            f"Invalid --opt-in-engram-codec {value!r}; expected one of {TB3_ENGRAM_CODEC_CHOICES}"
        )
    return norm


def engram_codec_full_model_bytes(codec: str, pq_code_bytes: int = 16) -> int:
    """Exact full-model (768,022,850 rows) Engram footprint in bytes."""
    norm = validate_opt_in_engram_codec(codec)
    if norm == "none":
        return 169_805_725_216  # Track A trimmed ECF4 (~158.144 GiB)
    if norm in ("fp6_e2m3_if_g2_fail", "fp6_e2m3_nz"):
        return (
            ENGRAM_TOTAL_ROWS * 192
            + (ENGRAM_L1_ROWS + 3) // 4
            + (ENGRAM_L14_ROWS + 3) // 4
        )
    if norm == "l1_lossless_l14_fp6_nz":
        # Theoretical tANS12_2s L1 size (76.433 GiB); runtime ram_engram_ecf4 is ~79.1 GiB (both fit 7 sets).
        l1_tans_2s_bytes = 82_069_365_760
        l14_fp6_bytes = ENGRAM_L14_ROWS * 192 + (ENGRAM_L14_ROWS + 3) // 4
        return l1_tans_2s_bytes + l14_fp6_bytes
    if norm == "fp6_sc127":
        return ENGRAM_TOTAL_ROWS * 192
    if norm == "q5_g256":
        return ENGRAM_TOTAL_ROWS * 164
    if norm == "q4_g64":
        return ENGRAM_TOTAL_ROWS * 144
    if norm == "m5eng_pq":
        if pq_code_bytes not in (8, 16, 24):
            raise ValueError(f"pq_code_bytes must be 8, 16, or 24, got {pq_code_bytes!r}")
        # 128 KiB (8/16 B/r) or 256 KiB (24 B/r RVQ) codebook per table * 2 tables (L1 + L14)
        cb_bytes = (256 * 1024 * 2) if pq_code_bytes == 24 else (128 * 1024 * 2)
        return ENGRAM_TOTAL_ROWS * pq_code_bytes + cb_bytes
    raise ValueError(f"Unsupported codec: {codec!r}")


def moe_q3_g64_byte_accounting() -> dict[str, float | int]:
    """Exact RT1-D2-24 verified 40-layer MoE q3_g64 byte & GiB accounting."""
    return {
        "tile_bytes": MOE_Q3_G64_TILE_BYTES,
        "w13_layer_bytes": MOE_Q3_G64_W13_LAYER_BYTES,
        "w2_layer_bytes": MOE_Q3_G64_W2_LAYER_BYTES,
        "total_40l_bytes": MOE_Q3_G64_TOTAL_40L_BYTES,
        "total_40l_gib": MOE_Q3_G64_TOTAL_40L_BYTES / _GIB,
        "delta_vs_raw_mxfp4_gib": (MOE_Q3_G64_TOTAL_40L_BYTES - MOE_RAW_MXFP4_G32_40L_BYTES) / _GIB,
        "delta_vs_live_36b2_4c4_gib": (MOE_Q3_G64_TOTAL_40L_BYTES - MOE_LIVE_36B2_4C4_40L_BYTES) / _GIB,
        "delta_vs_2c_default_gib": (MOE_Q3_G64_TOTAL_40L_BYTES - MOE_TRACK_A_2C_40L_BYTES) / _GIB,
        "delta_vs_36b1_4b2_gib": (MOE_Q3_G64_TOTAL_40L_BYTES - MOE_TRACK_A_36B1_4B2_40L_BYTES) / _GIB,
        "delta_vs_40l_b1_gib": (MOE_Q3_G64_TOTAL_40L_BYTES - MOE_TRACK_A_40L_B1_40L_BYTES) / _GIB,
    }


def resolve_tb3_opt_in_config(
    opt_in_engram_codec: str | None = None,
    opt_in_moe_q3_g64: bool | None = None,
    pq_code_bytes: int = 16,
) -> Tb3OptInConfig:
    """Resolve explicit CLI/API Track B TB-3 config (strictly OFF by default)."""
    if opt_in_engram_codec is None:
        raw_codec = os.environ.get("OMLX_TB3_OPT_IN_ENGRAM_CODEC", "none")
        codec = validate_opt_in_engram_codec(raw_codec)
    else:
        codec = validate_opt_in_engram_codec(opt_in_engram_codec)

    if opt_in_moe_q3_g64 is None:
        raw_q3 = os.environ.get("OMLX_TB3_OPT_IN_MOE_Q3_G64", "0").strip().lower()
        if raw_q3 in ("1", "true", "yes", "on"):
            moe_q3 = True
        elif raw_q3 in ("0", "false", "no", "off", ""):
            moe_q3 = False
        else:
            raise ValueError(
                f"Invalid OMLX_TB3_OPT_IN_MOE_Q3_G64={raw_q3!r}; expected 1/true/yes/on or 0/false/no/off"
            )
    else:
        if type(opt_in_moe_q3_g64) is not bool:
            raise TypeError(
                f"opt_in_moe_q3_g64 must be bool or None, got {type(opt_in_moe_q3_g64).__name__}"
            )
        moe_q3 = opt_in_moe_q3_g64

    return Tb3OptInConfig(
        opt_in_engram_codec=codec,
        opt_in_moe_q3_g64=moe_q3,
        pq_code_bytes=pq_code_bytes,
    )


def apply_tb3_cli_flags_to_env(args: object) -> Tb3OptInConfig:
    """Apply parsed `omlx serve` TB-3 CLI flags to process env (no-op when default OFF)."""
    codec = validate_opt_in_engram_codec(getattr(args, "opt_in_engram_codec", "none"))
    moe_q3 = bool(getattr(args, "opt_in_moe_q3_g64", False))
    cfg = Tb3OptInConfig(opt_in_engram_codec=codec, opt_in_moe_q3_g64=moe_q3)
    if cfg.opt_in_engram_codec != "none":
        os.environ["OMLX_TB3_OPT_IN_ENGRAM_CODEC"] = cfg.opt_in_engram_codec
    else:
        os.environ.pop("OMLX_TB3_OPT_IN_ENGRAM_CODEC", None)
    if cfg.opt_in_moe_q3_g64:
        os.environ["OMLX_TB3_OPT_IN_MOE_Q3_G64"] = "1"
    else:
        os.environ.pop("OMLX_TB3_OPT_IN_MOE_Q3_G64", None)
    return cfg
