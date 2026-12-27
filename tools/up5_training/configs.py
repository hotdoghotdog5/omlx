# SPDX-License-Identifier: MIT
"""UP-5 Track II declarative architecture, post-head, and campaign configs.

Pure-Python dataclasses with JSON and safe-YAML serialization and strict
validation for DFly2-Apex (3L x 128E primary, 3L x 128E + MoUE1(k2+1),
4L x 80E lead iso-RAM P4b challenger), Built-in DSpark Expansion (oQ4e
MTP.0..2, C4), and mutually exclusive P_LC_vs_HC_AC post-head arms.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Verified DeepSeek-V4.1-Flash / DFly2-Apex hardware & structural constants.
VOCAB_SIZE = 129_280
HIDDEN_DIM = 5_120
INTERMEDIATE_DIM = 2_304
TARGET_LAYERS = 40
TARGET_EXPERTS = 384
TARGET_TOPK = 6
PER_EXPERT_PARAMS = 3 * HIDDEN_DIM * INTERMEDIATE_DIM  # 35,389,440
PER_EXPERT_B2_BYTES = 17_971_200
NON_ROUTED_PER_LAYER_PARAMS = 163_000_182
NON_ROUTED_PER_LAYER_BYTES = 166_119_896
GATE_PER_EXPERT_PARAMS = 5_122
GATE_PER_EXPERT_BYTES = 20_488
ONE_X_FUSION_NORM_PARAMS = 52_449_280
ONE_X_FUSION_NORM_BYTES = 52_520_960
SET12_BASE_W2_GIB = 8.9467
SET12_SZ7_GIB = 5.7374
SET12_CAP_GIB = 23.0
SLC_BYTES = 64 * 1024 * 1024
B2_SCALE_MIN_DEFAULT = 119
B2_SCALE_MAX_DEFAULT = 122
AFF8_EXTRA_MIB_ALL37 = 47.25
E_LOWRANK_Q8_G64_MIB = 34.13 / (1024.0 * 1024.0) * 1e6  # 32.55 MiB (33.55 MiB Q8 g32)
E_LOWRANK_Q8_G32_MIB = 33.55
WAVE2_HUFF8_AVAIL_GIB_BASE = 32.063  # Headroom before Aff8 (+47.25M -> 32.017G); +E_lowrank -> 31.984G < 32G


@dataclass(frozen=True)
class ArchitectureConfig:
    """Draft model architecture configuration for UP5-P7."""

    name: str
    role: str
    source_target_layers: tuple[int, ...]
    n_experts_per_layer: int
    topk_routed: int
    n_universal_shared: int = 0
    block_size_train: int = 16
    block_size_ablation: tuple[int, ...] = (24,)
    block_size_32_gate_r_min: float = 0.995
    pack_format: str = "B2_14S2"
    b2_base: int = B2_SCALE_MIN_DEFAULT
    pure_weights_gib: float = 0.0
    set12_plus_sz7_gib: float = 0.0
    active_gflops_w16: float = 0.0
    swiglu_limit: float = 10.0
    has_vl_bias: bool = False
    use_expert_coactivation_loss: bool = True
    expert_coactivation_weight: float = 0.01
    use_global_sparse_kv: bool = True
    kv_window_tokens: int = 128
    post_head_arm: str = "c3_star"
    quant_mode: str = "wave2_mxfp8"
    use_aff8_fallback: bool = False
    use_e_lowrank: bool = True
    dominated_by: str | None = None
    notes: str = ""

    @property
    def n_layers(self) -> int:
        return len(self.source_target_layers)

    @property
    def skips_l20_ced_partial(self) -> bool:
        return 20 not in self.source_target_layers

    @property
    def total_routed_experts(self) -> int:
        return self.n_layers * self.n_experts_per_layer

    def validate(self) -> None:
        if not self.source_target_layers:
            raise ValueError(f"{self.name}: source_target_layers cannot be empty")
        if self.n_experts_per_layer < self.topk_routed or self.topk_routed <= 0:
            raise ValueError(f"{self.name}: invalid expert/topk counts")
        if self.n_universal_shared < 0:
            raise ValueError(f"{self.name}: n_universal_shared must be >= 0")
        if self.pack_format not in ("B2_14S2", "C4", "MLX_BF16"):
            raise ValueError(f"{self.name}: unsupported pack_format {self.pack_format!r}")
        if not (1 <= self.b2_base <= 251):
            raise ValueError(f"{self.name}: b2_base {self.b2_base} outside [1, 251]")
        if self.set12_plus_sz7_gib > SET12_CAP_GIB:
            raise ValueError(
                f"{self.name}: Set12+SZ7 {self.set12_plus_sz7_gib:.3f} GiB exceeds "
                f"{SET12_CAP_GIB:.2f} GiB cap"
            )
        if not math.isclose(self.swiglu_limit, 10.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                f"{self.name}: DSV41HiddenCorrection/MoE swiglu_limit must be 10.0, got {self.swiglu_limit}"
            )
        if self.block_size_train < 5 or self.block_size_train > 32:
            raise ValueError(f"{self.name}: block_size_train {self.block_size_train} out of [5, 32]")
        if self.use_aff8_fallback and self.use_e_lowrank:
            # Lockfile rule: Aff8 (+47.25 MiB) and E_lowrank (+33.55 MiB) cannot both stack under 32.0 GiB!
            avail_after = WAVE2_HUFF8_AVAIL_GIB_BASE - (
                (AFF8_EXTRA_MIB_ALL37 + E_LOWRANK_Q8_G32_MIB) / 1024.0
            )
            if avail_after < 32.0:
                raise ValueError(
                    f"{self.name}: Aff8 (+{AFF8_EXTRA_MIB_ALL37:.2f} MiB) and "
                    f"E_lowrank (+{E_LOWRANK_Q8_G32_MIB:.2f} MiB) cannot both stack under 32.0 GiB"
                )


@dataclass(frozen=True)
class PostHeadArmConfig:
    """Mutually exclusive P_LC_vs_HC_AC post-head arm configuration."""

    name: str
    kind: str  # "c3_star" | "dfly21_lc" | "dblast_lr_k4" | "hc_topk64_ac" | "dblast_aux_branch" | "dblast_shortlist"
    lc_rank: int = 0
    embed_rank: int = 0
    dblast_k: int = 1
    dblast_shortlist_c: int = 0
    includes_acorr: bool = False
    includes_par_ac: bool = False
    includes_hc_topk64: bool = False
    sample_from_anchor: bool = False
    eval_or_opd_mode: bool = True
    target_temp_gt_zero: bool = True
    alpha_eff_min: float | None = None
    seq_bytes_mb_fp8: float = 0.0
    bf16_slot_mb: float = 0.0
    extra_latency_b32_ms: float = 0.0
    slc_hot_b32: bool = False
    notes: str = ""

    def validate(self) -> None:
        if self.includes_hc_topk64 and (self.lc_rank > 0 or self.kind == "dfly21_lc"):
            raise ValueError(
                f"{self.name}: AngelSpec#27 forbids combining HC_topk64 with standalone DFly2.1 LC"
            )
        if self.sample_from_anchor and self.eval_or_opd_mode:
            raise ValueError(
                f"{self.name}: sample_from_anchor=True is disallowed in OPD/eval (NotImplementedError upstream)"
            )
        if self.kind == "dblast_aux_branch" and self.target_temp_gt_zero:
            raise ValueError(
                f"{self.name}: kDfly2ModeDblastAuxBranch is banned for untruncated T>0 "
                "(collision collapse sum(pi^2) = 2^-H2(pi))"
            )
        if self.kind == "dblast_shortlist":
            if 0 < self.dblast_shortlist_c <= 32 and self.target_temp_gt_zero:
                raise ValueError(
                    f"{self.name}: DBLAST top-C={self.dblast_shortlist_c} (<=32) is banned "
                    "for untruncated T>0 (-35% minority eviction)"
                )
            if self.alpha_eff_min is None or self.alpha_eff_min < 1.30:
                raise ValueError(
                    f"{self.name}: DBLAST-SL C=256..1024 requires alpha_eff_min >= 1.30"
                )
        if self.kind == "dblast_lr_k4":
            if self.dblast_k != 4:
                raise ValueError(f"{self.name}: dblast_lr_k4 requires dblast_k=4")
            if not (64 <= self.lc_rank <= 256):
                raise ValueError(
                    f"{self.name}: dblast_lr_k4 rank must be in [64, 256], got {self.lc_rank}"
                )
        if self.kind == "c3_star" and (not self.includes_par_ac or self.embed_rank != 256 or self.lc_rank != 128):
            raise ValueError(
                f"{self.name}: c3_star requires Par-AC + e_rank=256 + LC r=128"
            )
        if self.kind == "hc_topk64_ac" and (not self.includes_hc_topk64 or not self.includes_acorr):
            raise ValueError(
                f"{self.name}: hc_topk64_ac requires both HC_topk64 and DSV41AttentiveCorrection"
            )


@dataclass(frozen=True)
class TrainingCampaignBundle:
    """Top-level serializable UP-5 training configuration bundle."""

    status: str = "READY_FOR_SPARROW_TAB36_WINNER"
    architecture: ArchitectureConfig = field(
        default_factory=lambda: default_architecture_configs()["dfly2_apex_3l128e"]
    )
    post_head: PostHeadArmConfig = field(
        default_factory=lambda: default_post_head_arms()["c3_star"]
    )

    def validate(self) -> None:
        if self.status not in ("READY_FOR_SPARROW_TAB36_WINNER", "SPARROW_TAB36_WINNER_LOCKED"):
            raise ValueError(f"invalid campaign status: {self.status!r}")
        self.architecture.validate()
        self.post_head.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingCampaignBundle:
        arch_raw = dict(data["architecture"])
        arch_raw["source_target_layers"] = tuple(int(x) for x in arch_raw["source_target_layers"])
        arch_raw["block_size_ablation"] = tuple(int(x) for x in arch_raw["block_size_ablation"])
        post_raw = dict(data["post_head"])
        return cls(
            status=str(data["status"]),
            architecture=ArchitectureConfig(**arch_raw),
            post_head=PostHeadArmConfig(**post_raw),
        )


def default_architecture_configs() -> dict[str, ArchitectureConfig]:
    """Return canonical UP-5 v3 architecture configs."""
    return {
        "dfly2_apex_3l128e": ArchitectureConfig(
            name="dfly2_apex_3l128e",
            role="primary",
            source_target_layers=(28, 32, 36),
            n_experts_per_layer=128,
            topk_routed=3,
            n_universal_shared=0,
            block_size_train=16,
            block_size_ablation=(24,),
            pack_format="B2_14S2",
            b2_base=119,
            pure_weights_gib=6.9474,
            set12_plus_sz7_gib=21.433,
            active_gflops_w16=1.8769,
            use_expert_coactivation_loss=True,
            expert_coactivation_weight=0.01,
            use_global_sparse_kv=True,
            post_head_arm="c3_star",
            quant_mode="wave2_mxfp8",
            use_aff8_fallback=False,
            use_e_lowrank=True,
            notes="Primary DFly2-Apex 3L x 128E ([28,32,36], pure B2 = 6.9474 GiB).",
        ),
        "dfly2_apex_3l128e_moue1_k2p1": ArchitectureConfig(
            name="dfly2_apex_3l128e_moue1_k2p1",
            role="p4b_moue_ablation",
            source_target_layers=(28, 32, 36),
            n_experts_per_layer=128,
            topk_routed=2,
            n_universal_shared=1,
            block_size_train=16,
            block_size_ablation=(24,),
            pack_format="B2_14S2",
            b2_base=119,
            pure_weights_gib=6.9641,
            set12_plus_sz7_gib=21.6482,
            active_gflops_w16=1.8769,
            use_expert_coactivation_loss=True,
            use_global_sparse_kv=True,
            post_head_arm="c3_star",
            quant_mode="wave2_mxfp8",
            use_aff8_fallback=False,
            use_e_lowrank=True,
            notes="Wins 12/25 (B,W) pts; B=1 W=16 = 2.03 ms vs 2.63 ms (-22.8%).",
        ),
        "dfly2_p4b_4l80e": ArchitectureConfig(
            name="dfly2_p4b_4l80e",
            role="p4b_lead_iso_ram_challenger",
            source_target_layers=(24, 28, 32, 36),
            n_experts_per_layer=80,
            topk_routed=3,
            n_universal_shared=0,
            block_size_train=16,
            block_size_ablation=(24,),
            pack_format="B2_14S2",
            b2_base=119,
            pure_weights_gib=6.0297,
            set12_plus_sz7_gib=20.7138,
            active_gflops_w16=2.5006,
            use_expert_coactivation_loss=True,
            use_global_sparse_kv=True,
            post_head_arm="c3_star",
            quant_mode="wave2_mxfp8",
            use_aff8_fallback=False,
            use_e_lowrank=True,
            notes="Beats 5L x 64E on 25/25 (B,W) pts (-20% FLOPs, skips L20 CED_PARTIAL).",
        ),
        "dfly2_p4b_5l64e_deprecated": ArchitectureConfig(
            name="dfly2_p4b_5l64e_deprecated",
            role="deprecated_dominated_reference",
            source_target_layers=(20, 24, 28, 32, 36),
            n_experts_per_layer=64,
            topk_routed=3,
            n_universal_shared=0,
            block_size_train=16,
            block_size_ablation=(24,),
            pack_format="B2_14S2",
            b2_base=119,
            pure_weights_gib=6.1844,
            set12_plus_sz7_gib=20.8685,
            active_gflops_w16=3.1249,
            use_expert_coactivation_loss=False,
            use_global_sparse_kv=True,
            post_head_arm="c3_star",
            quant_mode="wave2_mxfp8",
            use_aff8_fallback=False,
            use_e_lowrank=True,
            dominated_by="dfly2_p4b_4l80e",
            notes="OVERTURNED in v3: strictly dominated 25/25 by 4L x 80E; kept as reference only.",
        ),
        "dspark_expansion_c4": ArchitectureConfig(
            name="dspark_expansion_c4",
            role="builtin_dspark_expansion_arm",
            source_target_layers=(37, 38, 39),
            n_experts_per_layer=128,
            topk_routed=3,
            n_universal_shared=0,
            block_size_train=16,
            block_size_ablation=(24,),
            pack_format="C4",
            b2_base=112,
            pure_weights_gib=7.1776,
            set12_plus_sz7_gib=21.8617,
            active_gflops_w16=0.954,
            use_expert_coactivation_loss=False,
            use_global_sparse_kv=False,
            kv_window_tokens=128,
            post_head_arm="hc_topk64_ac",
            quant_mode="wave2_mxfp8",
            use_aff8_fallback=False,
            use_e_lowrank=False,
            notes="oQ4e MTP.0..2 (14.2254B params, w2 [112..127] requires C4, 128w KV only).",
        ),
    }


def default_post_head_arms() -> dict[str, PostHeadArmConfig]:
    """Return mutually exclusive P_LC_vs_HC_AC post-head arms."""
    return {
        "c3_star": PostHeadArmConfig(
            name="c3_star",
            kind="c3_star",
            lc_rank=128,
            embed_rank=256,
            includes_par_ac=True,
            includes_acorr=False,
            includes_hc_topk64=False,
            seq_bytes_mb_fp8=19.84,
            extra_latency_b32_ms=8.46,
            slc_hot_b32=True,
            notes="Primary SLC-hot hybrid: Par-AC + e_rank=256 LC r=128 (26.82 MiB @ B=32).",
        ),
        "dfly21_lc_r94_mxfp8": PostHeadArmConfig(
            name="dfly21_lc_r94_mxfp8",
            kind="dfly21_lc",
            lc_rank=94,
            embed_rank=0,
            seq_bytes_mb_fp8=63.9,
            slc_hot_b32=True,
            notes="Max MXFP8 rank fitting 64 MiB SLC (excl. acts); FP8 max SLC rank is r=109.",
        ),
        "dfly21_lc_r128_mxfp8": PostHeadArmConfig(
            name="dfly21_lc_r128_mxfp8",
            kind="dfly21_lc",
            lc_rank=128,
            embed_rank=0,
            seq_bytes_mb_fp8=66.41,
            bf16_slot_mb=244.14,
            slc_hot_b32=False,
            notes="AngelSpec#27 r=128: 66.4-68.5 MiB MXFP8 (barely misses 64 MiB SLC).",
        ),
        "dblast_lr_k4_r256": PostHeadArmConfig(
            name="dblast_lr_k4_r256",
            kind="dblast_lr_k4",
            lc_rank=256,
            dblast_k=4,
            seq_bytes_mb_fp8=33.13,
            extra_latency_b32_ms=1.97,
            slc_hot_b32=True,
            notes="Co-tested T>0 fused online-LSE full-vocab DBLAST K=4 (+0.42..+1.97 ms delta vs 4x SZ12 +23.40 ms).",
        ),
        "hc_topk64_ac": PostHeadArmConfig(
            name="hc_topk64_ac",
            kind="hc_topk64_ac",
            includes_hc_topk64=True,
            includes_acorr=True,
            bf16_slot_mb=411.84,
            extra_latency_b32_ms=13.57,
            slc_hot_b32=False,
            notes="Control arm: HC_topk64 + DSV41AttentiveCorrection (411.84 MB/slot BF16; 206.12 MB/slot MXFP8).",
        ),
    }


def serialize_config(bundle: TrainingCampaignBundle, fmt: str = "yaml") -> str:
    """Serialize a validated TrainingCampaignBundle as YAML or JSON."""
    bundle.validate()
    payload = bundle.to_dict()
    if fmt == "json":
        return json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if fmt == "yaml":
        # Convert tuples to lists so yaml.safe_dump emits standard YAML sequences.
        normalized = json.loads(json.dumps(payload))
        return yaml.safe_dump(normalized, sort_keys=False)
    raise ValueError(f"unsupported serialization format: {fmt!r}")


def deserialize_config(text: str, fmt: str = "yaml") -> TrainingCampaignBundle:
    """Deserialize and validate a TrainingCampaignBundle from YAML or JSON."""
    if fmt == "json":
        raw = json.loads(text)
    elif fmt == "yaml":
        raw = yaml.safe_load(text)
    else:
        raise ValueError(f"unsupported serialization format: {fmt!r}")
    if not isinstance(raw, dict):
        raise ValueError("config payload must be a mapping")
    bundle = TrainingCampaignBundle.from_dict(raw)
    bundle.validate()
    return bundle


def load_config_file(path: Path) -> TrainingCampaignBundle:
    """Load a YAML or JSON TrainingCampaignBundle from disk."""
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        fmt = "yaml"
    elif suffix == ".json":
        fmt = "json"
    else:
        raise ValueError(f"unsupported config file suffix: {path.suffix!r}")
    return deserialize_config(path.read_text(encoding="utf-8"), fmt=fmt)


def write_config_file(path: Path, bundle: TrainingCampaignBundle) -> None:
    """Write a validated TrainingCampaignBundle as YAML or JSON."""
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        fmt = "yaml"
    elif suffix == ".json":
        fmt = "json"
    else:
        raise ValueError(f"unsupported config file suffix: {path.suffix!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize_config(bundle, fmt=fmt), encoding="utf-8")


__all__ = [
    "AFF8_EXTRA_MIB_ALL37",
    "B2_SCALE_MAX_DEFAULT",
    "B2_SCALE_MIN_DEFAULT",
    "E_LOWRANK_Q8_G32_MIB",
    "E_LOWRANK_Q8_G64_MIB",
    "HIDDEN_DIM",
    "INTERMEDIATE_DIM",
    "PER_EXPERT_B2_BYTES",
    "PER_EXPERT_PARAMS",
    "SET12_CAP_GIB",
    "SLC_BYTES",
    "TARGET_EXPERTS",
    "TARGET_LAYERS",
    "TARGET_TOPK",
    "VOCAB_SIZE",
    "WAVE2_HUFF8_AVAIL_GIB_BASE",
    "ArchitectureConfig",
    "PostHeadArmConfig",
    "TrainingCampaignBundle",
    "default_architecture_configs",
    "default_post_head_arms",
    "deserialize_config",
    "load_config_file",
    "serialize_config",
    "write_config_file",
]
