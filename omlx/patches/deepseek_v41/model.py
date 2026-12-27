# SPDX-License-Identifier: MIT
"""V4.1 text/vision model exposing the mlx-vlm embedding adapter contract."""

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.base import InputEmbeddingsFeatures

from .ane_sync_guard import (
    AneRamAdmissionInput,
    check_ane_ram_admission,
    check_rmsnorm_epsilon_canary,
    run_ane_load_canary,
    run_vit_preimage_overlap,
)
from .ane_vit import (
    VISION_BACKEND_ANE_M2,
    AneViTRoutingPolicy,
    DualAneVisionExecutor,
)
from .config import ModelConfig
from .language import LanguageModel
from .vision import Aligner, ViT


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config)
        self._ane_vit_policy = AneViTRoutingPolicy.from_env_and_config(config)
        self._ane_vision_executor: DualAneVisionExecutor | None = None
        if config.vision_enabled:
            self.vision = ViT(config)
            self.aligner = Aligner(config)
            self.image_start = mx.zeros((config.dim,))
            self.image_newline = mx.zeros((config.dim,))
            self.image_end = mx.zeros((config.dim,))

    def prepare_vit_ane_dispatch(
        self,
        *,
        admission_input: AneRamAdmissionInput | None = None,
        load_fn=None,
        canary_eval_fn=None,
        rmsnorm_fn=None,
        timeout_s: float = 30.0,
        max_latency_ms: float = 250.0,
    ):
        """Run fail-closed UP1-P14 admission, #2912 load, and #2821 RMSNorm canaries."""
        if admission_input is not None:
            adm = check_ane_ram_admission(admission_input)
            if not adm.admitted:
                return False, f"ram_admission_rejected: {adm.reason}", None
        loaded = None
        if load_fn is not None:
            load_res = run_ane_load_canary(
                load_fn,
                timeout_s=timeout_s,
                max_latency_ms=max_latency_ms,
                canary_eval_fn=canary_eval_fn,
            )
            if not load_res.ok:
                return False, load_res.reason, None
            loaded = load_res.value
        if rmsnorm_fn is not None:
            rms_res = check_rmsnorm_epsilon_canary(rmsnorm_fn)
            if not rms_res.ok:
                return False, rms_res.reason, None
        return True, "OK", loaded

    def vision_backend_for_grids(
        self, image_grids: list[tuple[int, int]] | None
    ) -> str:
        """Select homogeneous vision backend tag (gpu_bf16 vs ane_fp16_m2_v1)."""
        return self._ane_vit_policy.select_backend_for_grids(image_grids)

    def encode_images(self, pixel_values, image_grids=None, **kwargs):
        """Encode one or more images into aligned LLM-space feature tensors."""
        if not self.config.vision_enabled:
            raise ValueError("No vision encoder in this configuration")
        if not image_grids:
            raise ValueError("Missing image_grids for DeepSeek V4.1 vision encoding")
        grids = [(int(h), int(w)) for h, w in image_grids]
        patch_slices = []
        offset = 0
        for height, width in grids:
            count = height * width
            if offset + count > pixel_values.shape[0]:
                raise ValueError("Image patches shorter than image_grids total")
            patch_slices.append(pixel_values[offset : offset + count])
            offset += count
        if offset != pixel_values.shape[0]:
            raise ValueError("Unused image patches")

        backend = kwargs.get("vision_backend") or self.vision_backend_for_grids(grids)
        if backend == VISION_BACKEND_ANE_M2:
            if self._ane_vision_executor is None:
                self._ane_vision_executor = DualAneVisionExecutor(
                    self.vision,
                    self.aligner,
                    policy=self._ane_vit_policy,
                )
            return self._ane_vision_executor.encode_images_async(patch_slices, grids)

        return [
            self.aligner(self.vision(patches, height, width), height, width)
            for patches, (height, width) in zip(patch_slices, grids)
        ]

    def get_input_embeddings(self, input_ids, pixel_values=None, **kwargs):
        h = self.language_model.embed(input_ids)
        cached = kwargs.get("cached_image_features")
        if pixel_values is None and cached is None:
            has_image_meta = (
                kwargs.get("image_grids") is not None
                or kwargs.get("image_spans") is not None
                or kwargs.get("image_types") is not None
            )
            if has_image_meta:
                raise ValueError("Missing pixels for image tokens")
            if getattr(self.config, "vision_enabled", False) and kwargs.get("check_image_tokens", False):
                if bool(mx.any(input_ids == self.config.image_token_id).item()):
                    raise ValueError("Missing pixels for image tokens")
            return InputEmbeddingsFeatures(inputs_embeds=h)
        if not self.config.vision_enabled:
            raise ValueError("No vision encoder in this configuration")
        if input_ids.shape[0] != 1:
            raise ValueError("Prepare image embeddings per request")
        grids, spans, types = (
            kwargs[k] for k in ("image_grids", "image_spans", "image_types")
        )
        if not (len(grids) == len(spans) == len(types)):
            raise ValueError("Image metadata counts differ")

        preimage_prefill_fn = kwargs.get("preimage_prefill_fn")
        ane_healthy = bool(kwargs.get("ane_vit_canary_ok", True))
        if ane_healthy and (
            kwargs.get("ane_vit_admission") is not None
            or kwargs.get("ane_vit_load_fn") is not None
            or kwargs.get("ane_vit_rmsnorm_fn") is not None
        ):
            ane_healthy, ane_reason, _ = self.prepare_vit_ane_dispatch(
                admission_input=kwargs.get("ane_vit_admission"),
                load_fn=kwargs.get("ane_vit_load_fn"),
                canary_eval_fn=kwargs.get("ane_vit_canary_eval_fn"),
                rmsnorm_fn=kwargs.get("ane_vit_rmsnorm_fn"),
            )
            self._last_ane_vit_canary_reason = ane_reason

        def _encode_all_images():
            if cached is not None:
                if isinstance(cached, (list, tuple)):
                    if len(cached) != len(grids):
                        raise ValueError("Cached vision feature count differs from image grids")
                    per_image_features = list(cached)
                else:
                    expected_counts = [kinds.count(1) for kinds in types]
                    if sum(expected_counts) != int(cached.shape[0]):
                        raise ValueError("Cached vision feature rows do not match image layout")
                    if len(expected_counts) == 1:
                        per_image_features = [cached]
                    else:
                        offsets = []
                        acc = 0
                        for cnt in expected_counts[:-1]:
                            acc += cnt
                            offsets.append(acc)
                        per_image_features = list(mx.split(cached, offsets, axis=0))
            else:
                per_image_features = self.encode_images(
                    pixel_values, image_grids=grids, vision_backend=kwargs.get("vision_backend")
                )
            return [
                (start, length, kinds, features)
                for features, (start, length), kinds in zip(per_image_features, spans, types)
            ]

        # Track O (UP1-P14): overlap ViT encoding with pre-image text prefill
        # strictly ahead of the first image span (zero output change).
        image_span_pairs = [(int(s), int(length)) for s, length in spans]
        overlap_res = run_vit_preimage_overlap(
            image_span_pairs,
            int(input_ids.shape[1]),
            _encode_all_images,
            preimage_prefill_fn,
            ane_healthy=ane_healthy,
        )
        encoded_images = overlap_res.vit_output

        delimiters = {0: self.image_start, 2: self.image_newline, 3: self.image_end}
        for start, length, kinds, features in encoded_images:
            if (
                kinds.count(1) != len(features)
                or length != len(kinds)
                or int(features.shape[-1]) != self.config.dim
            ):
                raise ValueError("Image layout does not match aligned features")
            values, index = [], 0
            for kind in kinds:
                if kind == 1:
                    values.append(features[index])
                    index += 1
                else:
                    values.append(delimiters[kind])
            if not bool(
                mx.all(
                    input_ids[0, start : start + length] == self.config.image_token_id
                ).item()
            ):
                raise ValueError("Image span does not cover image token ids")
            h[:, start : start + length] = mx.stack(values).astype(h.dtype)
        self._last_preimage_output = overlap_res.preimage_output
        out = InputEmbeddingsFeatures(inputs_embeds=h)
        out.preimage_output = overlap_res.preimage_output
        return out

    def __call__(self, input_ids, pixel_values=None, cache=None, **kwargs):
        cached = kwargs.get("cached_image_features")
        if pixel_values is None and cached is None:
            if (
                kwargs.get("image_grids") is not None
                or kwargs.get("image_spans") is not None
                or kwargs.get("image_types") is not None
            ):
                raise ValueError("Missing pixels for image tokens")
            # Zero-sync text-only fast path: never call mx.any(...).item() on every step!
            inputs_embeds = kwargs.get("inputs_embeds", None)
        else:
            embeddings = self.get_input_embeddings(input_ids, pixel_values, **kwargs)
            inputs_embeds = embeddings.inputs_embeds
            if kwargs.get("image_mask") is None:
                kwargs["image_mask"] = input_ids == self.config.image_token_id

        fwd_kwargs = {
            k: kwargs[k]
            for k in (
                "return_hidden",
                "return_final_hidden",
                "return_dspark_hidden",
                "n_confirmed",
                "capture_layer_ids",
                "tree_parents",
                "tree_depths",
                "skip_logits",
                "last_token_only",
                "image_mask",
                "_ced_prefill",
                "next_prefill_tokens",
                "lossless_ced_prefill",
                "ced_tail_mode",
                "ced_total_prompt_len",
                "ced_tail_override",
                "ced_capture_tail",
                "prefix_cache_snapshot",
                "prefix_cache_snapshot_pos",
                "skip_kv_update",
                "stop_after_layer",
                "engram_hist_override_l1",
                "engram_hist_override_l14",
                "ced_forbid_skip_for_prefix_snapshot",
                "strict_bitwise_ced_invariance",
                "echo",
                "prompt_logprobs",
                "drafter",
            )
            if k in kwargs
        }
        if kwargs.get("skip_lm_head", False) and "skip_logits" not in fwd_kwargs:
            fwd_kwargs["skip_logits"] = True

        return self.language_model(
            input_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            **fwd_kwargs,
        )

    def mtp_tree_verify_ok(self, cache, n_nodes):
        return self.language_model.mtp_tree_verify_ok(cache, n_nodes)

    def mtp_tree_commit(self, cache, win_nodes, *, defer_eval=False, commit_arrays=None):
        return self.language_model.mtp_tree_commit(
            cache, win_nodes, defer_eval=defer_eval, commit_arrays=commit_arrays
        )

    def mtp_tree_commit_batch(self, row_caches, win_nodes_list, *, defer_eval=False, commit_arrays=None):
        return self.language_model.mtp_tree_commit_batch(
            row_caches, win_nodes_list, defer_eval=defer_eval, commit_arrays=commit_arrays
        )

    def mtp_verify_trees_ok(self, row_caches, n_nodes):
        return self.language_model.mtp_verify_trees_ok(row_caches, n_nodes)

    def mtp_verify_trees(self, inputs, row_caches, tree_parents_list, tree_depths_list, **kwargs):
        return self.language_model.mtp_verify_trees(
            inputs, row_caches, tree_parents_list, tree_depths_list, **kwargs
        )

    def close(self):
        closers = []
        if self._ane_vision_executor is not None:
            closers.append(self._ane_vision_executor.close)
        native_eng = getattr(self.language_model, "_native_metal41_engine", None)
        if native_eng is not None and hasattr(native_eng, "close"):
            closers.append(native_eng.close)
        sz_head = getattr(self.language_model, "_splitzip12_head", None)
        if sz_head is not None and hasattr(sz_head, "close"):
            closers.append(sz_head.close)
        # W6-19: Selectively evict this model's own head.weight from _SZ12_HEAD_CACHE
        head_mod = getattr(self.language_model, "head", None)
        head_weight = getattr(head_mod, "weight", None) if head_mod is not None else None
        if head_weight is not None:
            from .head import evict_sz12_head_cache

            closers.append(lambda _w=head_weight: evict_sz12_head_cache(_w))
        embed_close = getattr(self.language_model.embed, "close", None)
        if embed_close is not None:
            closers.append(embed_close)
        offload = getattr(self, "_moe_offload_plan", None)
        if offload is not None:
            closers.append(offload.close)
        for name in ("_engram_prefetch", "_engram_next_prefetch"):
            prefetch = getattr(self.language_model, name, None)
            if prefetch is not None:
                closers.append(prefetch.close)
        for layer in self.language_model.pipeline_layers:
            if "engram" in layer:
                close = getattr(layer.engram.embed, "close", None)
                if close is not None:
                    closers.append(close)

        # Drain the prefetch worker before unmapping tables, even if another
        # cleanup fails. Attempt every closer and preserve the first error.
        error = None
        for close in closers:
            try:
                close()
            except BaseException as exc:
                if error is None:
                    error = exc
        # D-0115#4: Balance loader GC freeze when native_eng is None (or did not unfreeze).
        if getattr(self, "_v41_gc_frozen_by_loader", False):
            self._v41_gc_frozen_by_loader = False
            if native_eng is None or getattr(native_eng, "_gc_frozen_by_loader", False):
                import gc as _gc

                _gc.unfreeze()
                _gc.set_threshold(700, 10, 10)
                if native_eng is not None:
                    native_eng._gc_frozen_by_loader = False
        if error is not None:
            raise error
