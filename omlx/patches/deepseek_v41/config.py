# SPDX-License-Identifier: MIT
"""DeepSeek V4.1 configuration; field defaults follow the official reference."""

from dataclasses import dataclass, fields, replace
from typing import Any, Literal


@dataclass(frozen=True)
class TensorSplit:
    """An uneven tensor-parallel split, as each rank's share in whole units.

    ``attention`` counts output groups (each holds ``n_heads / o_groups``
    heads) and ``experts`` counts equal blocks of every routed and shared
    expert's neurons. The planner picks the block width, so ``experts`` totals
    ``moe_inter_dim / width``. Both are listed in rank order.
    """

    attention: tuple[int, ...]
    experts: tuple[int, ...]

    @classmethod
    def from_dict(cls, payload: Any) -> "TensorSplit | None":
        if not payload:
            return None
        try:
            attention = tuple(int(part) for part in payload["attention"])
            experts = tuple(int(part) for part in payload["experts"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid DeepSeek V4.1 tensor split") from exc
        return cls(attention, experts)

    def validate(self, config: "ModelConfig", size: int) -> None:
        if len(self.attention) != size or len(self.experts) != size:
            raise ValueError(f"DeepSeek V4.1 tensor split must list {size} ranks")
        if min(self.attention + self.experts) < 1:
            raise ValueError("every DeepSeek V4.1 tensor-parallel rank needs a share")
        if config.n_heads % config.o_groups or sum(self.attention) != config.o_groups:
            raise ValueError(
                f"DeepSeek V4.1 attention split must total {config.o_groups} "
                "output groups"
            )
        if config.moe_inter_dim % sum(self.experts):
            raise ValueError(
                f"DeepSeek V4.1 expert split of {sum(self.experts)} blocks does "
                f"not divide {config.moe_inter_dim} neurons"
            )

    def bounds(self, kind: str, rank: int, length: int) -> tuple[int, int]:
        """``rank``'s [start, end) of an axis of ``length`` split by ``kind``."""

        parts = self.experts if kind == "experts" else self.attention
        total = sum(parts)
        if length % total:
            raise ValueError(f"axis of {length} cannot be split in {total} parts")
        step = length // total
        start = sum(parts[:rank]) * step
        return start, start + parts[rank] * step


@dataclass
class ModelConfig:
    """Field names are exactly the config JSON keys. The defaults are a small model that
    `python model.py` can run, not the released shapes -- though the scale-independent
    values (norm_eps, score_func, hc_*, engram_*) do match it."""

    # runtime limits rather than model shape: they size the KV caches
    max_batch_size: int = 4
    max_seq_len: int = 4096
    temperature: float = 1
    dtype: Literal["bf16", "fp8"] = "fp8"
    expert_dtype: Literal["fp4"] | None = "fp4"
    vocab_size: int = 129280
    dim: int = 1024
    moe_inter_dim: int = 1024
    n_layers: int = 5
    n_mtp_layers: int = (
        1  # extra draft layers appended after the backbone, indices n_layers..
    )
    n_heads: int = 16
    # moe
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    n_activated_experts: int = 2
    score_func: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus"
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    route_scale: float = 1.0
    swiglu_limit: float = 0.0
    # attention: latent q/kv projections, plus a LoRA-factorised output projection over o_groups
    q_lora_rank: int = 256
    head_dim: int = 128
    rope_head_dim: int = 32
    norm_eps: float = 1e-20
    o_groups: int = 8
    o_lora_rank: int = 256
    # sparse attention: every layer attends over a sliding window, and may add compressed KV on top
    window_size: int = 128
    # one entry per layer, MTP layers included: 0 = sliding window only, r = KV compressed r-to-1
    compress_ratios: tuple[int, ...] = (0, 2, 2, 1, 1, 0)
    # layers sharing a ratio also share one compressed KV and one indexer, produced by the first
    kv_source_layers: tuple[int, ...] = (1, 3)
    index_source_layers: tuple[int, ...] = (1, 3)
    # rope, with YaRN extrapolation when original_seq_len > 0. Compressed KV rotates at its own
    # theta because one latent stands for compress_ratio tokens, so its positions are further apart.
    compress_rope_theta: float = 40000.0
    original_seq_len: int = 0
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    # the indexer: a small extra attention that scores compressed positions, so each query can keep
    # just `index_topk` of them. Names match DeepSeek-V3.2-Exp, where this mechanism first appeared.
    index_n_heads: int = 16
    index_head_dim: int = 64
    index_topk: int = 64
    # candidate pre-filtering: candidate_source_layer < 0 turns it off and the other two are unused
    candidate_source_layer: int = -1
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 0
    # hyper-connections: the residual stream is carried as hc_mult parallel copies
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    # engram: n-gram hash lookups added into the residual stream at a few layers
    engram_layer_ids: tuple[int, ...] = ()
    engram_num_embeddings: tuple[
        int, ...
    ] = ()  # unpadded table rows; each rank allocates ceil(rows / world_size)
    engram_max_ngram_size: int = 1
    engram_vocab_size: int = (
        0  # bucket size each (n-gram size, head) starts searching primes from
    )
    engram_n_heads: int = 0
    engram_head_dim: int = 0
    engram_pad_id: int = (
        2  # token that fills n-gram slots with no history; matches training
    )
    # size of the compressed tokenizer vocab; every hash multiplier is derived from it
    engram_compressed_vocab_size: int = 0
    # vision (VL); vision_n_layers == 0 disables the vision path
    vision_n_layers: int = 0
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_patch_size: int = 14
    vision_rope_theta: float = 10000.0
    vision_downsample_ratio: int = 3
    vision_max_n_token: int = 1024
    vision_min_pixels: int = 544 * 544
    vision_max_wh_ratio: int | None = None
    # raw id of <｜deepseek_image｜>; every position of an image span carries this id in input_ids
    image_token_id: int = 129264
    # Draft weights and standalone forward are separate from server verification.
    preserve_mtp: bool = False
    # CED prefill skip: the decoder half forwards only the trailing
    # window-size tokens; its global KV is produced by the midpoint CSA2
    # layer projecting the encoder-final hidden states.
    ced_prefill: bool = False
    # Exact lossless CED prefill (Workstream 1): skips L20 query/attn/MoE and
    # L21..L39 on prefix tokens while preserving 100% mathematical bit-identity
    # via exact minimum replay tail T_exact = W + (n_layers - mid - 1) * (W - 1)
    # (= 128 + 19 * 127 = 2,541 on 40L/W=128) and optional triangular wedge.
    lossless_ced_prefill: bool = True
    ced_tail_mode: Literal["window", "exact", "exact_flat", "exact_wedge"] = "exact_wedge"
    # Prefill chunks of at least a8_prefill_min_tokens tokens with INT8
    # activations on GPUs with INT8 tensor units.
    a8_prefill: bool = False
    a8_prefill_min_tokens: int = 128
    # Track B (TB-1) strictly opt-in bounded-KLD unnormalized k=5 MoE routing.
    # Strictly OFF by default (0.000000% Track A drift). Default scope when
    # enabled: R=1 decode only; SpecDec R>=2 stacking requires opt_in_moe_k5_specdec.
    opt_in_moe_k5_unnorm: bool = False
    opt_in_moe_k5_specdec: bool = False
    # Track B TB-4 strictly opt-in flags (default=False; 0.000000% Track A drift when off)
    opt_in_nondet_moe_combine: bool = False
    opt_in_ane_late_dense: bool = False
    dspark_block_size: int = 0
    dspark_noise_token_id: int = 0
    dspark_target_layer_ids: tuple[int, ...] = ()
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 0
    dspark_n_activated_experts: int = 0

    @property
    def vision_enabled(self) -> bool:
        return self.vision_n_layers > 0

    def get_moe_config(self, layer_id: int) -> tuple[int, int]:
        """Return the routed/activated expert counts for a given layer."""
        if layer_id < self.n_layers:
            return self.n_routed_experts, self.n_activated_experts
        return (
            self.dspark_n_routed_experts or self.n_routed_experts,
            self.dspark_n_activated_experts or self.n_activated_experts,
        )

    def resolve_moe_topk_routing(
        self,
        *,
        is_prefill: bool,
        is_verify: bool = False,
    ) -> tuple[int, int, bool]:
        """Resolve (emit_topk, norm_ref_topk, tb1_active) mirroring native v41::p8::resolve_moe_topk_routing.

        Strictly returns (n_activated_experts, 0, False) whenever opt_in_moe_k5_unnorm is False
        (0.000000% Track A drift). When enabled on k=6 models, activates k=5 unnormalized
        (norm_ref_topk=6) on R=1 decode (!is_prefill and !is_verify), and on SpecDec verify
        (is_verify) ONLY when secondary opt-in opt_in_moe_k5_specdec is also True (v3 RT1-D2-22 /
        W0-TB1-TAU). Pure prefill (is_prefill and not is_verify) ALWAYS stays at k=6.
        """
        base_topk = int(self.n_activated_experts)
        if not self.opt_in_moe_k5_unnorm or base_topk != 6:
            return base_topk, 0, False
        allow_step = (not is_prefill and not bool(is_verify)) or (
            bool(is_verify) and bool(self.opt_in_moe_k5_specdec)
        )
        if not allow_step:
            return base_topk, 0, False
        return 5, 6, True

    model_type: str = "deepseek_v41"

    @classmethod
    def from_dict(cls, config):
        text = config.get("text_config") or config
        aliases = {
            "hidden_size": "dim",
            "moe_intermediate_size": "moe_inter_dim",
            "num_hidden_layers": "n_layers",
            "num_attention_heads": "n_heads",
            "num_experts_per_tok": "n_activated_experts",
            "scoring_func": "score_func",
            "routed_scaling_factor": "route_scale",
            "qk_rope_head_dim": "rope_head_dim",
            "rms_norm_eps": "norm_eps",
            "sliding_window": "window_size",
            "kv_source_layer_ids": "kv_source_layers",
            "index_source_layer_ids": "index_source_layers",
            "candidate_source_layer_id": "candidate_source_layer",
            "engram_pad_token_id": "engram_pad_id",
            "num_nextn_predict_layers": "n_mtp_layers",
            "dspark_num_experts_per_tok": "dspark_n_activated_experts",
            "max_position_embeddings": "max_seq_len",
        }
        values = {aliases.get(k, k): v for k, v in text.items()}
        values["preserve_mtp"] = bool(
            config.get("omlx_deepseek_v41", {}).get("preserve_mtp", False)
        )
        rope = text.get("rope_scaling") or {}
        values.update(
            {
                aliases.get(k, k): v
                for k, v in config.items()
                if k in ("image_token_id", "model_type")
            }
        )
        values.update(
            {
                "original_seq_len": rope.get("original_max_position_embeddings", 0),
                "rope_factor": rope.get("factor", 1),
                "beta_fast": rope.get("beta_fast", 32),
                "beta_slow": rope.get("beta_slow", 1),
            }
        )
        vision = config.get("vision_config")
        if vision:
            va = {
                "num_hidden_layers": "n_layers",
                "hidden_size": "dim",
                "num_attention_heads": "n_heads",
                "intermediate_size": "inter_dim",
                "max_image_tokens": "max_n_token",
            }
            values.update({"vision_" + va.get(k, k): v for k, v in vision.items()})
        fields_set = {f.name for f in fields(cls)}
        result = cls(**{k: v for k, v in values.items() if k in fields_set})
        result.validate()
        return result

    def validate(self):
        if len(self.compress_ratios) < self.n_layers:
            raise ValueError("compress_ratios must cover every backbone layer")
        if self.n_heads % self.o_groups or self.head_dim % 32:
            raise ValueError(
                "Attention heads must divide into groups; head_dim must divide by 32"
            )
        if self.rope_head_dim % 2 or self.rope_head_dim > min(
            self.head_dim, self.index_head_dim
        ):
            raise ValueError("Invalid RoPE head dimension")
        if self.index_head_dim % 32 or self.n_shared_experts != 1:
            raise ValueError("Expected 32-aligned index heads and one shared expert")
        if not 1 <= self.n_activated_experts <= self.n_routed_experts:
            raise ValueError("Invalid routed expert count")
        source = None
        index = None
        for i, ratio in enumerate(self.compress_ratios[: self.n_layers]):
            if i in self.kv_source_layers:
                source = i
                index = None
            if i in self.index_source_layers:
                index = i
            if ratio and (
                source is None or index is None or self.compress_ratios[source] != ratio
            ):
                raise ValueError(f"Layer {i} has no compatible KV/index source")
        if len(self.engram_layer_ids) != len(self.engram_num_embeddings):
            raise ValueError("Engram layer/table counts differ")
        if self.ced_prefill and not self.ced_layout_supported():
            raise ValueError("CED prefill is not supported by this layer layout")
        if self.lossless_ced_prefill and not self.ced_layout_supported():
            # Non-CED tiny/test layouts fall back cleanly instead of breaking default ModelConfig() construction.
            self.lossless_ced_prefill = False
        if self.ced_tail_mode not in ("window", "exact", "exact_flat", "exact_wedge"):
            raise ValueError(
                f"Invalid ced_tail_mode {self.ced_tail_mode!r}; "
                "expected 'window', 'exact', 'exact_flat', or 'exact_wedge'"
            )
        if self.opt_in_ane_late_dense and self.a8_prefill:
            raise ValueError(
                "opt_in_ane_late_dense cannot be combined with rejected a8_prefill"
            )

    def pipeline_stage_starts(self) -> tuple[int, ...]:
        """Layers a later pipeline stage may start at.

        A compressed-attention layer reads the KV, index and candidate state
        of earlier source layers from the forward's shared state, so a stage
        may not start between a source and a layer that reads it.
        """

        def sources(layer):
            if not self.compress_ratios[layer]:
                return ()
            kv = max(i for i in self.kv_source_layers if i <= layer)
            index = max(i for i in self.index_source_layers if i <= layer)
            if 0 <= self.candidate_source_layer < index:
                return (kv, index, self.candidate_source_layer)
            return (kv, index)

        return tuple(
            start
            for start in range(1, self.n_layers)
            if all(
                source >= start
                for layer in range(start, self.n_layers)
                for source in sources(layer)
            )
        )

    def tensor_shard(
        self, size: int, rank: int = 0, split: "TensorSplit | None" = None
    ) -> "ModelConfig":
        """The shapes tensor-parallel ``rank`` of ``size`` holds.

        A rank keeps whole attention heads, output groups and expert neurons.
        Without ``split`` every rank holds an equal share; with one, ``rank``
        holds its own share of output groups and expert units.
        """

        if split is None:
            for name in ("n_heads", "o_groups", "moe_inter_dim"):
                if getattr(self, name) % size:
                    raise ValueError(
                        f"DeepSeek V4.1 {name} ({getattr(self, name)}) is not "
                        f"divisible by {size} ranks"
                    )
            return replace(
                self,
                n_heads=self.n_heads // size,
                o_groups=self.o_groups // size,
                moe_inter_dim=self.moe_inter_dim // size,
            )
        split.validate(self, size)
        return replace(
            self,
            n_heads=split.attention[rank] * (self.n_heads // self.o_groups),
            o_groups=split.attention[rank],
            moe_inter_dim=self.moe_inter_dim
            // sum(split.experts)
            * split.experts[rank],
        )

    def ced_layout_supported(self) -> bool:
        # CED requires an even split whose midpoint CSA2 layer owns the whole
        # ratio-1 decoder half: it projects global KV from encoder-final
        # hidden states while decoder queries attend from the SWA tail.
        mid = self.n_layers // 2
        return (
            self.n_layers % 2 == 0
            and self.window_size > 0
            and mid in self.kv_source_layers
            and mid in self.index_source_layers
            and self.compress_ratios[mid] == 1
            and all(r == 1 for r in self.compress_ratios[mid + 1 : self.n_layers])
            and not any(
                i in self.kv_source_layers for i in range(mid + 1, self.n_layers)
            )
            and all(i < mid for i in self.engram_layer_ids)
        )

    def ced_exact_tail_tokens(self, capture_tail: int = 0) -> int:
        """Exact minimum lossless CED replay tail T_exact entering midpoint layer `mid`.

        For `W = window_size`, `mid = n_layers // 2`, and `C = max(W, capture_tail)`
        trailing positions exact at `L_{n_layers - 1}` input (covering all `W` slots
        of `win_ring[mid..n_layers-1]`, DSpark taps `[37, 38, 39]` over the last `C`
        positions, and final prompt logits at `t = L - 1` whose 20-layer SWA cone is
        `1 + 20 * 127 = 2,541 = 128 + 19 * 127`):
            T_exact(C) = C + (n_layers - mid - 1) * (W - 1)
        """
        mid = self.n_layers // 2
        c_tail = max(int(self.window_size), int(capture_tail))
        decoder_transitions = max(0, self.n_layers - mid - 1)
        return c_tail + decoder_transitions * (int(self.window_size) - 1)

    def ced_layer_active_start(
        self,
        layer_idx: int,
        total_prompt_len: int,
        *,
        tail_mode: str | None = None,
        capture_tail: int = 0,
        tail_override: int | None = None,
    ) -> int:
        """Global start position `t_start(layer_idx)` for layer `layer_idx >= mid`.

        - `exact` / `exact_wedge`: triangular wedge tapering by `W - 1` per layer
          from `L - T` at `mid` down to `L - C` at `n_layers - 1`.
        - `exact_flat`: flat replay `L - T` across all decoder layers `mid..n_layers-1`.
        """
        mid = self.n_layers // 2
        if layer_idx < mid:
            return 0
        mode = tail_mode or self.ced_tail_mode
        if mode == "window":
            mode = "exact"
        t_req = (
            int(tail_override)
            if tail_override is not None and int(tail_override) > 0
            else self.ced_exact_tail_tokens(capture_tail=capture_tail)
        )
        if mode == "exact_flat":
            return max(0, int(total_prompt_len) - t_req)
        # UP3-P3: Clamp triangular wedge ts = max(0, L - cone(l)) for ALL L >= 2!
        c_tail = max(int(self.window_size), int(capture_tail))
        if tail_override is not None and int(tail_override) > 0:
            dec_steps = max(0, (self.n_layers - mid - 1) * (int(self.window_size) - 1))
            if int(tail_override) > dec_steps:
                c_tail = max(c_tail, int(tail_override) - dec_steps)
        cone = c_tail + (self.n_layers - 1 - int(layer_idx)) * (int(self.window_size) - 1)
        return max(0, int(total_prompt_len) - cone)

    def resolve_lossless_ced_plan(
        self,
        *,
        start: int,
        chunk_len: int,
        skip_logits: bool,
        last_token_only: bool,
        verify_states: Any = None,
        distributed: bool = False,
        num_seqs: int = 1,
        skip_kv_update: bool = False,
        kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve exact lossless CED prefill execution plan + mandatory safety guards.

        Pure-Python single source of truth shared by Python MLX (`LanguageModel`) and
        CPU-only unit tests (mirrors C++ guards in `v41_integrated_model_exec.mm`).
        """
        kw = kwargs or {}
        eff_num_seqs = int(kw.get("num_seqs", num_seqs))
        eff_skip_kv = bool(kw.get("skip_kv_update", skip_kv_update))
        mid = self.n_layers // 2
        req_flag = kw.get("lossless_ced_prefill")
        req_mode = kw.get("ced_tail_mode")
        requested = bool(
            (req_flag is True)
            or (req_flag is None and self.lossless_ced_prefill)
            or (req_mode in ("exact", "exact_flat", "exact_wedge"))
        )
        if req_flag is False:
            requested = False
        # Preserve explicit legacy window-CED callers (e.g. test_deepseek_v41_ced.py tiny_ced(ced_prefill=True))
        # when lossless_ced_prefill / ced_tail_mode were NOT explicitly passed per-call.
        if req_flag is None and req_mode is None and self.ced_prefill:
            requested = False
        cap_tail = int(kw.get("ced_capture_tail") or 0)
        t_exact = (
            self.ced_exact_tail_tokens(capture_tail=cap_tail)
            if self.ced_layout_supported()
            else 0
        )
        tail_override = kw.get("ced_tail_override")
        t_eff = (
            int(tail_override)
            if (tail_override is not None and int(tail_override) > 0)
            else t_exact
        )
        remaining = int(kw.get("next_prefill_tokens") or 0)
        chunk_end = int(start) + int(chunk_len)
        total_L = int(kw.get("ced_total_prompt_len") or (chunk_end + remaining))
        mode = req_mode or (
            self.ced_tail_mode if self.ced_tail_mode != "window" else "exact"
        )
        if mode == "exact":
            mode = "exact_wedge"
        if mode not in ("exact_wedge", "exact_flat"):
            mode = "exact_wedge"

        def _inactive(reason: str) -> dict[str, Any]:
            return {
                "active": False,
                "mode": "off",
                "t_exact": t_exact,
                "t_eff": t_eff,
                "total_prompt_len": total_L,
                "fallback_reason": reason,
                "layer_starts": {},
                "a_start": {},
                "a_len": {},
                "prior_limit": {},
                "wedge": mode == "exact_wedge",
                "l20_39_active_token_layers": (self.n_layers - mid) * int(chunk_len),
                "layers_skipped": 0,
            }

        if not requested:
            return _inactive("disabled")
        if not self.ced_layout_supported():
            return _inactive("unsupported_layout")
        if verify_states is not None:
            return _inactive("verify_states")
        if distributed:
            return _inactive("distributed")
        if eff_num_seqs != 1:
            return _inactive("multi_seq")
        if chunk_len <= 1:
            return _inactive("decode_step")
        # UP3-P3: Clamp exact_wedge for ALL L >= 2; keep exact_flat guard for L <= T_eff.
        if total_L < 2 or (mode != "exact_wedge" and total_L <= t_eff):
            return _inactive("short_prompt")
        # NP-7 (RT1-D5-16): Suffix from cached prefix boundary < T_exact requires full 40L or CED_PARTIAL replay
        if not eff_skip_kv and int(start) > 0 and (total_L - int(start)) < t_eff:
            return _inactive("short_suffix_lt_t_eff")
        # Mandatory Safety Guard #2: mid-prompt prefix-cache snapshot at any position
        # < total_L - 1 (or any intermediate chunk boundary < total_L) requires valid
        # win_ring[20..39] at that snapshot boundary -> automatic fallback to full 40L!
        if bool(kw.get("ced_forbid_skip_for_prefix_snapshot", False)):
            return _inactive("prefix_cache_snapshot")
        snap_pos = kw.get("prefix_cache_snapshot_pos")
        if snap_pos is not None and int(snap_pos) < (total_L - 1):
            return _inactive("prefix_cache_snapshot")
        if bool(kw.get("prefix_cache_snapshot", False)) and chunk_end < total_L:
            return _inactive("prefix_cache_snapshot")
        # Unified _safe_last_token_only caller guards:
        if bool(kw.get("echo", False)):
            return _inactive("echo")
        if kw.get("prompt_logprobs") is not None:
            return _inactive("prompt_logprobs")
        if bool(kw.get("return_hidden", False)) or bool(kw.get("return_final_hidden", False)):
            return _inactive("return_hidden")
        if kw.get("capture_layer_ids") is not None:
            return _inactive("capture_layer_ids")
        if kw.get("drafter") is not None:
            return _inactive("drafter")
        if bool(kw.get("return_dspark_hidden", False)) and not last_token_only:
            return _inactive("full_seq_dspark_hidden")
        if skip_logits and not last_token_only and (
            bool(kw.get("return_hidden", False)) or bool(kw.get("return_final_hidden", False))
        ):
            return _inactive("full_seq_hidden")
        # Mandatory Safety Guard #3: full-sequence logits requested across all tokens
        if not skip_logits and not last_token_only:
            return _inactive("full_seq_logits")
        if not skip_logits and chunk_end < total_L:
            return _inactive("intermediate_logits_requested")

        layer_starts: dict[int, int] = {}
        a_start: dict[int, int] = {}
        a_len: dict[int, int] = {}
        q_len: dict[int, int] = {}
        prior_limit: dict[int, int] = {}
        total_active = 0
        total_post_attn = 0
        layers_skipped = 0
        need_final_tok = (not skip_logits) or bool(kw.get("return_hidden", False)) or bool(kw.get("return_final_hidden", False))
        for l_idx in range(mid, self.n_layers):
            ts = self.ced_layer_active_start(
                l_idx,
                total_L,
                tail_mode=mode,
                capture_tail=cap_tail,
                tail_override=tail_override,
            )
            a_s = max(int(start), ts)
            a_l = max(0, chunk_end - a_s)
            p_lim = 0 if a_s <= ts else min(a_s - ts, self.window_size)
            if mode == "exact_wedge":
                if l_idx + 1 < self.n_layers:
                    ts_next = self.ced_layer_active_start(
                        l_idx + 1,
                        total_L,
                        tail_mode=mode,
                        capture_tail=cap_tail,
                        tail_override=tail_override,
                    )
                    m_q = max(0, chunk_end - max(a_s, ts_next))
                else:
                    m_q = 0 if (a_l == 0 or not need_final_tok) else 1
            else:
                m_q = a_l
            layer_starts[l_idx] = ts
            a_start[l_idx] = a_s
            a_len[l_idx] = a_l
            q_len[l_idx] = m_q
            prior_limit[l_idx] = p_lim
            total_active += a_l
            total_post_attn += m_q
            if a_l == 0:
                layers_skipped += 1
        l39_post_attn_m1 = (mode == "exact_wedge") and (q_len.get(self.n_layers - 1, 0) == 1)
        return {
            "active": True,
            "mode": mode,
            "t_exact": t_exact,
            "t_eff": t_eff,
            "total_prompt_len": total_L,
            "fallback_reason": "",
            "layer_starts": layer_starts,
            "a_start": a_start,
            "a_len": a_len,
            "q_len": q_len,
            "prior_limit": prior_limit,
            "wedge": mode == "exact_wedge",
            "l39_post_attn_m1": l39_post_attn_m1,
            "l20_39_active_token_layers": total_active,
            "l20_39_post_attn_token_layers": total_post_attn,
            "layers_skipped": layers_skipped,
        }


# ---------------------------------------------------------------------------
# NP-7 Helpers: CED_FULL / CED_PARTIAL (10/10 + C1..C3), Standalone Snapshot
# Math (RT1-D5-18), GVR-M1 Materialized Bridge (RT1-D3-20), & D3-P5c f_rope Gate
# ---------------------------------------------------------------------------
CED_BLOCK_TAG_FULL = "CED_FULL"
CED_BLOCK_TAG_PARTIAL = "CED_PARTIAL"
WAY_1A_MAX_WIDTH = 4096


def ced_cache_block_tag(
    *,
    skip_decoder: bool = False,
    ced_partial: bool = False,
    has_l20_39_window: bool = True,
) -> str:
    """Return canonical NP-7 prefix-cache block tag (`CED_FULL` vs `CED_PARTIAL`)."""
    if ced_partial or skip_decoder or not has_l20_39_window:
        return CED_BLOCK_TAG_PARTIAL
    return CED_BLOCK_TAG_FULL


def compute_image_mask_digest(image_mask: Any) -> str:
    """Compute canonical SHA-256 hex digest of a token-level image_mask (NP-7 C2 / NP-12)."""
    import hashlib
    if image_mask is None:
        return ""
    raw = bytes(int(bool(v)) for v in image_mask)
    if not any(raw):
        return ""
    return hashlib.sha256(raw).hexdigest()


def resolve_ced_partial_replay_plan(
    *,
    prefix_len: int,
    s0: int,
    total_prompt_len: int,
    t_exact: int = 2541,
    has_image_mask: bool = False,
    image_mask_digest: str = "",
    way_1a_max_width: int = WAY_1A_MAX_WIDTH,
) -> dict[str, Any]:
    """Resolve NP-7 CED_PARTIAL two-pass replay plan enforcing 10/10 + C1..C3.

    - Zero Engram short_conv tensors exist (RT1-D5-31): only L1 & L14 engram_hist[3] + image_mask.
    - C1: P_k - s0 > 4,096 routes to `way_1b_or_chunked` (<= 4,096 chunk width).
    - C2: image_mask propagates across all 40L and must be keyed in prefix cache.
    - C3: Both GPU (:4103-4120) and host (:3759) engram_hist commit sites skipped on replay.
    """
    if prefix_len < 0 or s0 < 0 or s0 > prefix_len or total_prompt_len < prefix_len:
        raise ValueError(
            f"Invalid CED_PARTIAL replay bounds: prefix_len={prefix_len}, s0={s0}, total_prompt_len={total_prompt_len}"
        )
    replay_width = int(prefix_len) - int(s0)
    if has_image_mask and not image_mask_digest:
        raise ValueError("NP-7 C2 violation: has_image_mask=True requires non-empty image_mask_digest")
    if replay_width == 0:
        route = "none"
        chunk_width = 0
        skip_kv = False
        stop_l = 39
    elif replay_width > int(way_1a_max_width):
        route = "way_1b_or_chunked"
        chunk_width = int(way_1a_max_width)
        skip_kv = False
        stop_l = 39
    else:
        route = "way_1a"
        chunk_width = replay_width
        skip_kv = True
        stop_l = 19
    return {
        "route": route,
        "replay_start": int(s0),
        "replay_end": int(prefix_len),
        "replay_width": replay_width,
        "chunk_width": chunk_width,
        "skip_kv_update": skip_kv,
        "stop_after_layer": stop_l,
        "t_exact": int(t_exact),
        "needs_replay": bool(replay_width > 0),
        "engram_hist_layers": (1, 14),
        "zero_engram_short_conv": True,
        "skip_engram_hist_commit_gpu": bool(skip_kv),
        "skip_engram_hist_commit_host": bool(skip_kv),
        "image_mask_all_40l": bool(has_image_mask),
        "image_mask_key_required": bool(has_image_mask),
        "image_mask_digest": str(image_mask_digest) if has_image_mask else "",
    }


def ced_partial_standalone_snapshot_savings(
    *,
    block_tokens: int,
    n_layers: int = 40,
    n_kv_src_layers: int = 4,
    n_ratio2_layers: int = 3,
    win_row_bytes: int = 528,
    comp_row_bytes: int = 288,
    idx_row_bytes: int = 68,
    win_size: int = 128,
    partial_kv_bytes: int = 12288,
    partial_gate_bytes: int = 12288,
) -> dict[str, Any]:
    """Exact standalone boundary-snapshot bytes & savings for CED_PARTIAL (RT1-D5-18).

    Scoped strictly to standalone snapshots (NOT delta-chain amortized bytes).
    At canonical 40L/W=128/win=528B/comp=288B/idx=68B:
      - With partial_kv + partial_gate (24 KiB, full StatePool): B=256 -45.73%, B=2048 -29.70%, B=4096 -21.21%
      - With partial_kv only (12 KiB, RT1-D5-18 table):         B=256 -45.92%, B=2048 -29.78%, B=4096 -21.25%
    """
    b = int(block_tokens)
    if b <= 0:
        raise ValueError("block_tokens must be > 0")
    win_rows = min(b, int(win_size))
    full_win_bytes = int(n_layers) * win_rows * int(win_row_bytes)
    partial_win_bytes = (int(n_layers) // 2) * win_rows * int(win_row_bytes)
    # 3 ratio=2 KV-source layers + 1 ratio=1 (L20) KV-source layer + partial_kv/partial_gate
    kv_idx_bytes = (
        int(n_ratio2_layers) * (b // 2) + (int(n_kv_src_layers) - int(n_ratio2_layers)) * b
    ) * (int(comp_row_bytes) + int(idx_row_bytes)) + int(partial_kv_bytes) + int(partial_gate_bytes)
    full_total = full_win_bytes + kv_idx_bytes
    partial_total = partial_win_bytes + kv_idx_bytes
    savings_pct = ((partial_total - full_total) / full_total) * 100.0
    return {
        "block_tokens": b,
        "full_bytes": full_total,
        "partial_bytes": partial_total,
        "saved_bytes": full_total - partial_total,
        "delta_pct": savings_pct,
        "scope": "standalone_boundary_snapshot_only",
    }


def p5_gvr_m1_bridge_eligible(
    *,
    batch_size: int,
    verify_rows: int,
    pooled_len: int,
    cap: int = 8192,
    target: int = 2048,
    streaming_np2_active: bool = False,
) -> dict[str, Any]:
    """NP-7 / RT1-D3-20: Temporary 0.000-nat GVR-M1 bridge strictly for live materialized
    `p5_verify_indexer_bq16` at B>=8, R>=6, 1M until NP-2 streaming lands.
    Pass 1A -12 ms claim is permanently struck (real Pass 1A = 2.925 ms).
    """
    eligible = (
        not streaming_np2_active
        and int(batch_size) >= 8
        and int(verify_rows) >= 6
        and int(pooled_len) >= 500_000
    )
    return {
        "eligible": eligible,
        "cap": int(cap),
        "target": int(target),
        "expected_win_ms_range": (0.53, 2.12) if eligible else (0.0, 0.0),
        "pass_1a_12ms_struck": True,
        "reason": (
            "materialized_bridge_active"
            if eligible
            else ("np2_streaming_active" if streaming_np2_active else "below_B8_R6_longctx_threshold")
        ),
    }


def d3_p5c_f_rope_gate(
    f_rope: float,
    *,
    has_fp8_kpar_ekerr_signoff: bool = False,
    avail_plus_vis_ok: bool = False,
    safe_ub_verified: bool = True,
) -> dict[str, Any]:
    """NP-7 / RT1-D3-22: Gate D3-P5c on measured real 1214 f_rope energy share.
    Fast-prune immediately if f_rope >= 0.20; allow only if f_rope < 0.15 with
    safe_ub_bf16_exact_u16 + FP8 k_par + 1B e_kerr (+1.56 GiB) + global avail_+vis sign-off.
    """
    fr = float(f_rope)
    if fr >= 0.20:
        return {"status": "pruned", "reason": "f_rope_ge_0.20", "f_rope": fr, "ram_delta_gib": 0.0}
    if fr >= 0.15:
        return {"status": "hold_borderline", "reason": "f_rope_in_0.15_0.20", "f_rope": fr, "ram_delta_gib": 1.56}
    if not safe_ub_verified:
        return {"status": "blocked", "reason": "missing_safe_ub_bf16_exact_u16", "f_rope": fr, "ram_delta_gib": 1.56}
    if not (has_fp8_kpar_ekerr_signoff and avail_plus_vis_ok):
        return {
            "status": "gated_pending_signoff",
            "reason": "requires_fp8_kpar_ekerr_and_global_avail_plus_vis",
            "f_rope": fr,
            "ram_delta_gib": 1.56,
        }
    return {"status": "eligible", "reason": "ok", "f_rope": fr, "ram_delta_gib": 1.56}
