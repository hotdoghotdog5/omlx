# SPDX-License-Identifier: MIT
"""DSpark integration with oMLX's shared speculative acceptance loop."""

import math
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np

from . import decode_fused, growth
from .head import project_logits, project_logits_coarse_q4


def _layer_capture_output(result, capture_layer_ids, targets):
    """Present a concatenated tap capture as per-layer hidden states.

    The Lightning MTP backbone contract (``batch_generator._call_backbone_impl``)
    reads a ``LanguageModelOutput``-shaped object whose ``hidden_states`` list
    holds one entry per requested capture plus a stand-in for the MTP head's
    hidden. A block drafter reads only the captures; while one is attached no
    embedded head runs, so the last tap stands in for the head hidden.
    """
    served = [int(i) for i in targets]
    requested = [int(i) for i in capture_layer_ids]
    if requested != served:
        raise ValueError(
            f"capture_layer_ids {requested} are not this target's capture taps "
            f"{served}; DeepSeek-V4.1 captures the layers it was told to"
        )
    if not isinstance(result, tuple) or len(result) != 2:
        raise TypeError(
            "DeepSeek-V4.1 forward returned "
            f"{type(result).__name__}, expected (logits, hidden)"
        )
    logits, hidden = result
    if hidden is None:
        # A cache-only CED chunk carries no hidden states.
        return SimpleNamespace(logits=logits, hidden_states=None)
    width = int(hidden.shape[-1]) // len(served)
    parts = [hidden[..., i * width : (i + 1) * width] for i in range(len(served))]
    return SimpleNamespace(logits=logits, hidden_states=parts + [parts[-1]])


class AcceptanceDepthController:
    """Choose verification shapes from token acceptance, never wall-clock time.

    V4.1's quantized backbone can round differently at different row counts.
    Timing-based scheduling would therefore let system load change greedy text.
    A rejection retains one lookahead beyond the accepted prefix; fully accepted
    blocks grow by one until the configured depth is reached.
    """

    def __init__(self, depth):
        self.max_depth = max(1, int(depth))
        self.cur = self.max_depth
        self._warmup = False
        self.exit_streak = 0
        self.t = {}

    def observe(self, used, accepted, cycle_ms, time_sample=True):
        accepted = max(0, min(int(accepted), int(used)))
        self.cur = min(self.max_depth, accepted + 1)

    def should_exit(self):
        # Timing-based handoff would also change the subsequent numeric path.
        return False


class DSparkMixin:
    _omlx_mtp_multi_request = True

    def _omlx_prefill(self, input_ids, cache=None, next_prefill_tokens=0, **kwargs):
        """Scheduler cache-only entry; normal forward retains full logits."""
        return self(
            input_ids,
            cache=cache,
            _ced_prefill=True,
            next_prefill_tokens=next_prefill_tokens,
            **kwargs,
        )

    @property
    def args(self):
        return self._config

    @property
    def dspark_dfly2_active(self) -> bool:
        return getattr(self, "_dfly2", None) is not None

    def configure_mtp(self, enabled, depth=5, *, verify_only=False):
        """Arm DSpark (or DFly2) decoding.

        ``verify_only`` is a cluster rank without the draft head: it runs the
        verify forwards and rollbacks rank zero chose, but never captures
        target taps or drafts.
        """
        native_m41 = self._native_m41_loaded()
        has_native_mtp = (
            native_m41 is not None
            and callable(getattr(native_m41, "dspark_has_native_mtp", None))
            and native_m41.dspark_has_native_mtp()
        )
        if (
            enabled
            and not verify_only
            and not self._config.preserve_mtp
            and not self.dspark_dfly2_active
            and not has_native_mtp
        ):
            raise ValueError("DSpark decoding requires preserved MTP weights")
        self._omlx_mtp_verify_only = bool(enabled and verify_only)
        self._omlx_mtp_decode_enabled = bool(enabled)
        self._omlx_dspark_decode_enabled = bool(enabled)
        self._omlx_mtp_chain = True
        self._omlx_mtp_head_clone = False
        self._omlx_mtp_rowwise_unsupported = True
        self._omlx_mtp_independent_verify = True
        max_d = (
            self._dfly2.cfg.block_size - 1
            if self.dspark_dfly2_active
            else self._config.dspark_block_size
        )
        self._omlx_mtp_depth = max(1, min(depth, max_d))
        # One-token decode then runs the kernels of verify blocks (decode_fused), so a
        # verified draft gets the logits that decoding it alone gives.
        dfly_idx_set = set(self._dfly2.cfg.target_index_layers) if self.dspark_dfly2_active else ()
        for l_i, layer in enumerate(getattr(self, "layers", ())):
            # A pipeline stage holds None in place of other ranks' layers.
            if layer is not None:
                object.__setattr__(layer, "_omlx_verify_exact", bool(enabled))
                if l_i in dfly_idx_set and hasattr(layer, "attn"):
                    object.__setattr__(layer.attn, "_dfly_capture_top", bool(enabled))

    def make_mtp_depth_controller(self, depth):
        return AcceptanceDepthController(depth)

    def make_mtp_cache(self):
        if self.dspark_dfly2_active:
            return []
        return self.make_dspark_cache()

    def _native_m41_loaded(self):
        """Return the attached native Metal 4.1 engine when its weights are loaded."""
        eng = getattr(self, "_native_metal41_engine", None)
        if eng is not None and getattr(eng, "has_loaded_weights", False):
            return eng
        return None

    def dspark_append_context(self, main_hidden, cache, *, start_offset=None):
        if self.dspark_dfly2_active:
            return
        eng = self._native_m41_loaded()
        cap_off = int(getattr(main_hidden, "_v41_capture_row_offset", 0) or 0)
        meta = (
            eng.consume_capture_meta(main_hidden)
            if (eng is not None and hasattr(eng, "consume_capture_meta"))
            else None
        )
        # Coordinate-system alignment: C++ capture_row_offset is chunk-local while
        # `_capture_prompt` passes absolute `start_offset = chunk_start_pos`.
        if meta is not None:
            meta_off = int(meta[0] or 0)
            chunk_start = int(meta[1] or 0)
            row0_abs = chunk_start + max(cap_off, meta_off)
        elif cap_off > 0:
            row0_abs = cap_off
        else:
            row0_abs = int(start_offset) if start_offset is not None else 0
        eff_start = (
            row0_abs
            if (meta is not None or cap_off > 0 or start_offset is not None)
            else None
        )

        if eng is not None and eng.dspark_has_native_mtp():
            skip_rows = (
                0
                if start_offset is None
                else max(0, int(start_offset) - row0_abs)
            )
            native_hid = main_hidden
            do_append = True
            if skip_rows > 0 and hasattr(main_hidden, "ndim") and int(main_hidden.ndim) >= 2:
                seq_dim = (
                    int(main_hidden.shape[1])
                    if int(main_hidden.ndim) == 3
                    else int(main_hidden.shape[0])
                )
                if skip_rows >= seq_dim:
                    do_append = False
                elif int(main_hidden.ndim) == 3:
                    native_hid = main_hidden[:, skip_rows:, :]
                else:
                    native_hid = main_hidden[skip_rows:, :]
            if do_append:
                eng.get_native_drafter().append_context(native_hid, cache)
            if not getattr(self, "mtp", None):
                return
        if not getattr(self, "mtp", None):
            raise RuntimeError(
                "NP-11 FAIL-CLOSED (RT1-D1-24): dspark_append_context fell through to MLX MTP "
                "path while self.mtp is None (native Metal 4.1 DSpark MTP must be active)"
            )
        start_offset = eff_start
        if start_offset is not None:
            hid_len = int(main_hidden.shape[1])
            for item in cache:
                if (
                    item.keys is not None
                    and item.offset != int(start_offset)
                    and hid_len >= item.max_size
                ):
                    item.keys = None
                    item.offset = int(start_offset)
        first = self.mtp[0]
        projected = first.main_norm(first.main_proj(main_hidden))
        for stage, item in zip(self.mtp, cache):
            stage.attn.append_context(projected, item, start_offset=start_offset)

    def dspark_dfly2_prepare(
        self, prev_hiddens, anchor_ids, target_caches, *, draft_length=None
    ):
        """Run DFly2 MTPFusion + 3-layer mHC MoE backbone for B requests."""
        prev_h = mx.concatenate([h[:, -1, :] for h in prev_hiddens], axis=0)
        anc = mx.concatenate([a.reshape(1) for a in anchor_ids], axis=0)
        kv_src = self._dfly2.cfg.kv_source_layer
        anchor_positions = [int(tc[kv_src].size()) for tc in target_caches]
        return self._dfly2.prepare_block(
            self.embed,
            prev_h,
            anc,
            target_caches,
            anchor_positions,
            draft_length=draft_length,
        )

    def dspark_dfly2_step_logits(self, dfly_state, draft_idx, prev_token_ids):
        """Run DFly2 hidden_correction + attentive_correction + target LM head for one slot."""
        from .dspark import fast_dspark_enabled

        h_corr = self._dfly2.step_hidden(
            dfly_state, draft_idx, prev_token_ids, self.embed
        )
        eng = self._native_m41_loaded()
        if eng is not None and hasattr(eng, "project_lm_head"):
            return eng.project_lm_head(h_corr)
        proj = project_logits_coarse_q4 if fast_dspark_enabled() else project_logits
        return proj(h_corr[:, None, :], self.head.weight)[:, 0, :]

    def dspark_forward(self, main_hidden, anchor_ids, cache=None, *, draft_length=None):
        from .dspark import proposal_forward

        cache = self.make_mtp_cache() if cache is None else cache
        self.dspark_append_context(main_hidden, cache)
        return proposal_forward(self, anchor_ids, cache, draft_length)

    def dspark_hidden_rows(
        self, main_hiddens, anchor_ids, caches, *, draft_length=None, draft_lengths=None
    ):
        """The hidden dspark_forward returns, for several requests in one pass over the
        stages: [B, L, D]. Each request appends its own committed rows to its own context
        rings, which may differ in length."""
        from .dspark import proposal_hidden

        if not getattr(self, "mtp", None):
            raise RuntimeError(
                "NP-11 FAIL-CLOSED (RT1-D1-24): dspark_hidden_rows requires MLX self.mtp "
                "stages, but self.mtp is None (use native Metal 4.1 DSpark cycle)"
            )
        first = self.mtp[0]
        row_lens = [int(h.shape[1]) for h in main_hiddens]
        cat_h = mx.concatenate(main_hiddens, axis=1)
        mp_q4 = (
            getattr(first.main_proj, "_omlx_q4_shadow", None)
            if (len(caches) >= 4 and mx.default_device() != mx.cpu)
            else None
        )
        if mp_q4 is not None:
            projected = first.main_norm(
                mx.quantized_matmul(
                    cat_h.astype(mx.bfloat16), mp_q4[0], mp_q4[1], mp_q4[2],
                    transpose=True, group_size=64, bits=4, mode="affine",
                )
            )
        else:
            projected = first.main_norm(first.main_proj(cat_h))
        by_stage = [[cache[s] for cache in caches] for s in range(len(self.mtp))]
        ring_outs = []
        # Wave 42C: Fused 3-layer DSpark append (1x wkv3 + 1x norm/rope/aq + 1x ring_upd_3l
        # replaces 15 launches + 3 numpy RoPE builds; 0.00e+00 bit-exact!).
        c_cfg = self._config
        b_cnt_ds = len(caches)
        use_fused_3l_append = (
            len(self.mtp) == 3
            and b_cnt_ds >= 2
            and mx.default_device() != mx.cpu
            and c_cfg.head_dim == 512
            and c_cfg.rope_head_dim == 64
            and projected.dtype == mx.bfloat16
            and all(
                getattr(st.attn.wkv, "mode", None) == "mxfp8"
                and getattr(st.attn.wkv, "bits", 0) == 8
                and getattr(st.attn.wkv, "group_size", 0) == 32
                for st in self.mtp
            )
            and all(
                item.keys is not None
                and item.keys.dtype == mx.bfloat16
                and int(item.keys.shape[2]) == item.max_size
                and item.max_size == by_stage[0][0].max_size
                and 0 < l_i < item.max_size
                for items in by_stage
                for l_i, item in zip(row_lens, items)
            )
        )
        if use_fused_3l_append:
            from . import decode_fused as _df_ds
            from . import decode_layer as _dl_ds
            from .dspark import fast_dspark_enabled

            if fast_dspark_enabled():
                wkv3_cache = getattr(self, "_omlx_dspark_wkv3", None)
                w0_ref = self.mtp[0].attn.wkv.weight
                if wkv3_cache is None or wkv3_cache[0] is not w0_ref:
                    w_cat = mx.concatenate([st.attn.wkv.weight for st in self.mtp], axis=0)
                    s_cat = mx.concatenate([st.attn.wkv.scales for st in self.mtp], axis=0)
                    mx.eval(w_cat, s_cat)
                    wkv3_cache = (w0_ref, w_cat, s_cat)
                    object.__setattr__(self, "_omlx_dspark_wkv3", wkv3_cache)
                _, w_cat, s_cat = wkv3_cache
                tot_rows_ds = sum(row_lens)
                positions_ds = [
                    p
                    for l_i, item in zip(row_lens, by_stage[0])
                    for p in range(item.offset, item.offset + l_i)
                ]
                cos_ds, sin_ds = _df_ds._cos_sin_nb(c_cfg, False, positions_ds)
                eps_ds, _ = _df_ds._scalars(c_cfg)
                from . import decode_moe as _dm_ds

                kv3_raw = _dm_ds.qmm_pad6(
                    projected[0], w_cat, s_cat, None,
                    group_size=32, bits=8, mode="mxfp8",
                ).reshape(tot_rows_ds, 3, 512)
                (new3_kv,) = _dl_ds.dspark_append_nraq_3l_kernel()(
                    inputs=[
                        kv3_raw,
                        self.mtp[0].attn.kv_norm.weight,
                        self.mtp[1].attn.kv_norm.weight,
                        self.mtp[2].attn.kv_norm.weight,
                        mx.contiguous(cos_ds),
                        mx.contiguous(sin_ds),
                        eps_ds,
                    ],
                    grid=(tot_rows_ds * 128, 3, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(3, tot_rows_ds, 512)],
                    output_dtypes=[mx.bfloat16],
                )
                w_ring = int(by_stage[0][0].max_size)
                old_rings_3 = []
                c_ids_3 = []
                for stage, items in zip(self.mtp, by_stage):
                    c_ids = tuple(id(item) for item in items)
                    c_gens = tuple(getattr(item, "_ring_gen", -1) for item in items)
                    prev_br = getattr(stage.attn, "_omlx_batched_rings", None)
                    if prev_br is not None and prev_br[0] == c_ids and prev_br[1] == c_gens:
                        old_r = prev_br[2]
                    else:
                        old_r = mx.concatenate([item.keys[:, 0] for item in items], axis=0)
                    old_rings_3.append(mx.contiguous(old_r))
                    c_ids_3.append(c_ids)
                meta_l = []
                at = 0
                for l_i, item in zip(row_lens, by_stage[0]):
                    meta_l.extend((int(item.offset % w_ring), l_i, at))
                    at += l_i
                if len(meta_l) < 8:
                    meta_l.extend([0] * (8 - len(meta_l)))
                meta_arr = mx.array(meta_l, dtype=mx.int32)
                new_rings_3 = _dl_ds.dspark_ring_upd_3l_kernel()(
                    inputs=[old_rings_3[0], old_rings_3[1], old_rings_3[2], new3_kv, meta_arr],
                    grid=(b_cnt_ds * w_ring * 64, 3, 1),
                    threadgroup=(64, 1, 1),
                    output_shapes=[(b_cnt_ds, w_ring, 512)] * 3,
                    output_dtypes=[mx.bfloat16] * 3,
                )
                for stg_i, (stage, items, nr, c_ids) in enumerate(zip(self.mtp, by_stage, new_rings_3, c_ids_3)):
                    new_gens = []
                    for b_i, (l_i, item) in enumerate(zip(row_lens, items)):
                        item.keys = nr[b_i : b_i + 1, None]
                        item.offset += l_i
                        ng = getattr(item, "_ring_gen", 0) + 1
                        item._ring_gen = ng
                        new_gens.append(ng)
                    object.__setattr__(stage.attn, "_omlx_batched_rings", (c_ids, tuple(new_gens), nr))
                    ring_outs.append(nr)
            else:
                use_fused_3l_append = False
        if not use_fused_3l_append:
            for stage, items in zip(self.mtp, by_stage):
                stage.attn.append_context_rows(
                    None, items, projected_cat=projected, row_lens=row_lens
                )
                br = getattr(stage.attn, "_omlx_batched_rings", None)
                if br is not None:
                    ring_outs.append(br[2])
        if ring_outs and len(caches) >= 4:
            # Wave 36: Wake GPU immediately with main_proj + 3x wkv + 3x ring_upd (~0.25ms after sync_acc)
            # instead of letting the GPU sit idle for ~1.0ms while CPU builds DSpark L0.
            mx.async_eval(*ring_outs)
        return proposal_hidden(
            self,
            mx.concatenate(anchor_ids, axis=0),
            by_stage,
            draft_length,
            draft_lengths=draft_lengths,
        )

    def dspark_logits(self, hidden):
        """The DSpark vocabulary head of dspark_hidden_rows outputs (any number of rows)."""
        eng = self._native_m41_loaded()
        if eng is not None:
            if not getattr(self, "mtp", None):
                raise RuntimeError(
                    "NP-11 FAIL-CLOSED (RT1-D1-24): dspark_logits cannot dereference self.mtp[-1].norm "
                    "when self.mtp is None (use native Metal 4.1 DSpark cycle instead of MLX fallback)"
                )
            x_norm = self.mtp[-1].norm(hidden)
            return eng.project_lm_head(x_norm)
        if not getattr(self, "mtp", None):
            raise RuntimeError(
                "NP-11 FAIL-CLOSED (RT1-D1-24): dspark_logits requires MLX self.mtp, but self.mtp is None"
            )
        import os as _os
        from .dspark import fast_dspark_enabled
        from .head import project_logits_coarse_q8

        if not fast_dspark_enabled():
            return project_logits(self.mtp[-1].norm(hidden), self.head.weight)
        mode = _os.environ.get("OMLX_V41_DSPARK_LOGITS_MODE", "q4").strip().lower()
        x_norm = self.mtp[-1].norm(hidden)
        if mode == "q3":
            from .head import project_logits_coarse_q3

            return project_logits_coarse_q3(x_norm, self.head.weight)
        if mode == "q8":
            return project_logits_coarse_q8(x_norm, self.head.weight)
        if mode == "bf16":
            return (x_norm.astype(mx.bfloat16) @ self.head.weight.T)
        return project_logits_coarse_q4(x_norm, self.head.weight)

    def dspark_markov(self, token_ids, *, return_bf16: bool = False):
        if not getattr(self, "mtp", None):
            raise RuntimeError(
                "NP-11 FAIL-CLOSED (RT1-D1-24): dspark_markov requires MLX self.mtp, but self.mtp is None"
            )
        return self.mtp[-1].markov_head(token_ids, return_bf16=return_bf16)

    def dspark_confidence(self, hidden, markov_embeddings):
        """Return sigmoid survival probabilities [B, L] from DSpark confidence_head."""
        if not getattr(self, "mtp", None):
            raise RuntimeError(
                "NP-11 FAIL-CLOSED (RT1-D1-24): dspark_confidence requires MLX self.mtp, but self.mtp is None"
            )
        final = self.mtp[-1]
        head = getattr(final, "confidence_head", None)
        if head is None:
            return None
        return mx.sigmoid(head(hidden, markov_embeddings))

    def dspark_confidence_split(self, hidden):
        """Wave 38: Cached BF16 split projection of ConfidenceHead (`[B, L]` + `[rank, 1]`)
        so batched tree drafting computes exact per-parent survival with zero FP32 weight casts."""
        if not getattr(self, "mtp", None):
            raise RuntimeError(
                "NP-11 FAIL-CLOSED (RT1-D1-24): dspark_confidence_split requires MLX self.mtp, but self.mtp is None"
            )
        final = self.mtp[-1]
        head = getattr(final, "confidence_head", None)
        if head is None:
            return None
        dim = int(hidden.shape[-1])
        w = head.proj.weight
        cached = getattr(head, "_omlx_split_bf16", None)
        if cached is None or cached[0] is not w:
            w_bf = w.astype(mx.bfloat16)
            w_h_t = mx.contiguous(w_bf[:, :dim].T)
            w_m_t = mx.contiguous(w_bf[:, dim:].T)
            mx.eval(w_h_t, w_m_t)
            cached = (w, w_h_t, w_m_t)
            object.__setattr__(head, "_omlx_split_bf16", cached)
        _, w_h_t, w_m_t = cached
        h_logit = (hidden.astype(mx.bfloat16) @ w_h_t).squeeze(-1)
        return h_logit, w_m_t

    def mtp_forward(
        self, hidden, input_ids, cache=None, return_hidden=False, logits_keep=0
    ):
        logits, states = self.dspark_forward(hidden, input_ids, cache)
        if logits_keep:
            logits, states = logits[:, -logits_keep:], states[:, -logits_keep:]
        return (logits, states) if return_hidden else logits

    def mtp_take_primed(self, cache, main_token, *, uid=None, cache_offset=None):
        if self.dspark_dfly2_active:
            return None
        from ..mlx_lm_mtp.deepseek_v4_dspark import take_primed

        return take_primed(self, cache, main_token, uid=uid, cache_offset=cache_offset)

    def mtp_batch_activation_ok(self, cache, rows):
        """Whether one batched decode can advance these rows requests by a token and
        return their DSpark target hidden."""
        if self._native_m41_loaded() is not None and self.pipeline_size == 1:
            return 1 <= int(rows) <= 512
        return self._batched_decode_ok((rows, 1), cache, cache[0].make_mask(1), None, True, {})

    @property
    def _omlx_mtp_max_verify_rows(self):
        """Rows one request's verify forward can hold (None = no fused verify).

        Read at drafter-load time between forwards, where pipeline ranks cannot vote.
        """
        if self.pipeline_size > 1:
            return None
        if self._native_m41_loaded() is not None:
            return 512
        if getattr(self._stage()[0][1], "_tensor_group", None) is not None:
            return None
        return decode_fused.MAX_BATCH if self._stages_decode_fused() else None

    def mtp_shared_verify_rows(self):
        """Rows one mtp_verify_rows forward holds, or 0 when requests cannot verify together
        (layers off the fused kernels, tensor ranks). Pipeline ranks vote on the first call,
        which every rank's batch generator makes at the same step."""
        if self._native_m41_loaded() is not None and self.pipeline_size == 1:
            return 512
        if getattr(self._stage()[0][1], "_tensor_group", None) is not None:
            return 0
        return decode_fused.max_verify_rows() if self._stages_decode_fused() else 0

    def mtp_cluster_batch_ok(self):
        """Whether cluster ranks may run batched Lightning MTP: pipeline ranks verify the
        requests' blocks together (mtp_verify_rows); tensor ranks do not."""
        return getattr(self._stage()[0][1], "_tensor_group", None) is None

    def mtp_verify_rows_ok(self, row_caches, width):
        """Whether mtp_verify_rows can verify these requests' blocks of `width` tokens."""
        b_n = len(row_caches)
        if b_n < 2:
            return False
        if self._native_m41_loaded() is not None and self.pipeline_size == 1:
            # NP-3 RT1-D3-12: Unified M_cap = 512 (1 <= w <= 64, sum(R_i) <= 512; stale B>=16 192 cap cleared!)
            w = int(width)
            if not (1 <= w <= 64 and b_n * w <= 512):
                return False
            for rc in row_caches:
                if not rc or any(item.has_pending() or item.empty() for item in rc):
                    return False
                sz0 = rc[0].size()
                if any(item.size() != sz0 for item in rc):
                    return False
            return True
        if getattr(self._stage()[0][1], "_tensor_group", None) is not None:
            return False
        if not (1 <= int(width) and b_n * int(width) <= decode_fused.max_verify_rows()):
            return False
        for rc in row_caches:
            if not rc or any(item.has_pending() or item.empty() for item in rc):
                return False
        return self._stages_decode_fused()

    def _native_capture_targets(self):
        """Return capture layer IDs for native Metal 4.1 DSpark taps (falls back to final 3 layers
        when MLX `mtp` submodule was not loaded)."""
        taps = self._capture_targets()
        if taps:
            return taps
        n_l = int(getattr(self._config, "n_layers", 40) or 40)
        return tuple(range(max(0, n_l - 3), n_l))

    def mtp_verify_rows(self, inputs, row_caches, *, skip_logits: bool = False):
        """Verify B requests' MTP blocks (inputs: [B, R]) in one forward.

        row_caches holds each request's cache. Returns (logits [B, R, V], DSpark target
        hidden [B, R, taps * dim], the requests' advanced caches): each request's cache
        and rollback record are those of its own verify forward, so mtp_partial_rollback
        then runs on each request alone.
        """
        eng = self._native_m41_loaded()
        if eng is not None and self.pipeline_size == 1:
            return eng.forward_verify_batch(
                inputs,
                row_caches,
                skip_logits=skip_logits,
                capture_layer_ids=self._native_capture_targets(),
            )
        if (
            self.pipeline_size == 1
            and getattr(self._stage()[0][1], "_tensor_group", None) is None
            and self._stages_decode_fused()
        ):
            # Wave 30: Direct in-place row verify — zero merge(), zero extract(), zero _row_copy()!
            b_n = len(row_caches)
            verify_only = getattr(self, "_omlx_mtp_verify_only", False)
            before = [rc[0].size() for rc in row_caches]
            snapshots = [
                [
                    (
                        [
                            None, None, None, None, None, None,
                            None
                            if (
                                getattr(rc[0], "_v41_native_slot_id", None) is not None
                                or bool(getattr(rc[0], "_v41_native_slot_ids", None))
                            )
                            else rc[0][6],
                        ],
                        rc[0].left_padding,
                        rc[0].lengths,
                    )
                    if i == 0
                    else (None, item.left_padding, item.lengths)
                    for i, item in enumerate(rc)
                ]
                for rc in row_caches
            ]
            verify_states = [[{} for _ in row_caches[0]] for _ in range(b_n)]
            res = self._forward_verify_batched(
                inputs,
                None,
                verify_states,
                capture=not verify_only,
                skip_logits=skip_logits,
                direct_row_caches=row_caches,
            )
            logits, hidden = (res, None) if verify_only else res
            for r in range(b_n):
                rc0 = row_caches[r][0]
                ec = getattr(rc0, "_verify_engram_ctx", None)
                if ec is not None:
                    rc0._verify_engram_ctx = None
                    if verify_states[r]:
                        verify_states[r][0]["_engram_ctx"] = ec
                rc0._mtp_draft_stash = (
                    inputs[r : r + 1],
                    snapshots[r],
                    before[r],
                    verify_states[r],
                )
            return logits, hidden, row_caches
        merged = [type(row_caches[0][i]).merge([rc[i] for rc in row_caches]) for i in range(len(row_caches[0]))]
        logits, hidden = self(inputs, cache=merged, return_hidden=True, n_confirmed=1)
        stashes = merged[0]._mtp_row_stashes
        merged[0]._mtp_row_stashes = None
        out = []
        for r, stash in enumerate(stashes):
            rc = [item.extract(r) for item in merged]
            rc[0]._mtp_draft_stash = stash
            out.append(rc)
        return logits, hidden, out

    def mtp_verify_trees_ok(self, row_caches, n_nodes):
        """Whether mtp_verify_trees can verify B requests' uniform or heterogeneous trees."""
        b_n = len(row_caches)
        if self._native_m41_loaded() is not None and self.pipeline_size == 1:
            if b_n < 1:
                return False
            if isinstance(n_nodes, (list, tuple)):
                if len(n_nodes) != b_n or any(int(v) < 1 or int(v) > 64 for v in n_nodes):
                    return False
                tot_n = sum(int(v) for v in n_nodes)
            else:
                v = int(n_nodes)
                if not (1 <= v <= 64):
                    return False
                tot_n = b_n * v
            if tot_n > 512:
                return False
            for rc in row_caches:
                if not rc or any(item.has_pending() or item.empty() for item in rc):
                    return False
                sz0 = rc[0].size()
                if any(item.size() != sz0 for item in rc):
                    return False
            return True
        if b_n < 2 or self.pipeline_size != 1:
            return False
        if getattr(self._stage()[0][1], "_tensor_group", None) is not None:
            return False
        if isinstance(n_nodes, (list, tuple)):
            if len(n_nodes) != b_n or any(int(v) < 1 for v in n_nodes):
                return False
            tot_n = sum(int(v) for v in n_nodes)
        else:
            if int(n_nodes) < 2:
                return False
            tot_n = b_n * int(n_nodes)
        if tot_n > decode_fused.max_verify_rows():
            return False
        w = self._config.window_size
        for rc in row_caches:
            if not rc or any(item.has_pending() for item in rc):
                return False
            start = rc[0].size()
            if start < w or any(item.size() != start for item in rc):
                return False
            if any(
                (item.win_len() < w)
                if hasattr(item, "win_len")
                else (item[1] is None or int(item[1].shape[1]) < w)
                for item in rc
            ):
                return False
        return self._stages_decode_fused()

    def mtp_verify_trees(
        self,
        inputs,
        row_caches,
        tree_parents_list,
        tree_depths_list,
        *,
        skip_logits: bool = False,
        tree_r_ns=None,
    ):
        """Verify B requests' PCTree plans (`inputs: [B, T]` or Wave 37 flat `[1, sum(tree_r_ns)]`)
        in ONE batched forward.

        Each request gets its own `_mtp_tree_stash`, so `mtp_tree_commit(rc, win_nodes)`
        commits each request's winning tree path bit-exactly and independently.
        """
        eng = self._native_m41_loaded()
        if eng is not None and self.pipeline_size == 1:
            # Option 3B v3 (S1-C1 / O3B-P1 + O3B-P5): Native Metal 4.1 ragged tree verify!
            b_n = len(row_caches)
            seq_lens = (
                [int(x) for x in tree_r_ns]
                if tree_r_ns is not None
                else [int(inputs.shape[1])] * b_n
            )
            flat_anc: list[int] = []
            flat_depths: list[int] = []
            flat_parents: list[int] = []
            for r in range(b_n):
                n_r = seq_lens[r]
                pars_r = [int(p) for p in tree_parents_list[r][:n_r]]
                deps_r = (
                    [int(d) for d in tree_depths_list[r][:n_r]]
                    if tree_depths_list is not None and r < len(tree_depths_list)
                    else None
                )
                anc_r = [0] * n_r
                comp_deps = [0] * n_r
                for u in range(n_r):
                    p = pars_r[u]
                    if u == 0:
                        if p >= 0:
                            raise ValueError(
                                f"mtp_verify_trees: root u=0 must have parent < 0, got {p} (row {r})"
                            )
                        anc_r[u] = 1
                        comp_deps[u] = 0
                        flat_parents.append(0xFFFF)
                    else:
                        if not (0 <= p < u):
                            raise ValueError(
                                f"mtp_verify_trees: non-topological tree_parents[{r}][{u}]={p}"
                            )
                        anc_r[u] = anc_r[p] | (1 << u)
                        comp_deps[u] = comp_deps[p] + 1
                        flat_parents.append(p)
                flat_anc.extend(anc_r)
                flat_depths.extend(deps_r if deps_r is not None else comp_deps)

            before = [int(rc[0].size()) for rc in row_caches]
            logits, hidden, out_caches = eng.forward_verify_batch(
                inputs,
                row_caches,
                skip_logits=skip_logits,
                capture_layer_ids=self._native_capture_targets(),
                seq_lens=seq_lens,
                tree_anc_masks=flat_anc,
                tree_depths=flat_depths,
                tree_parents=flat_parents,
                transactional_verify=True,
            )
            r_off = 0
            for r in range(b_n):
                rc0 = out_caches[r][0]
                n_r = seq_lens[r]
                req_in = (
                    inputs[:, r_off : r_off + n_r]
                    if tree_r_ns is not None
                    else inputs[r : r + 1, :n_r]
                )
                r_off += n_r
                rc0._mtp_tree_stash = (
                    "native_metal41_tree",
                    eng,
                    r,
                    b_n,
                    before[r],
                    req_in,
                    hidden,
                    seq_lens,
                )
            return logits, hidden, out_caches
        if (
            self.pipeline_size == 1
            and self._stage()[0][1]._tensor_group is None
            and self._stages_decode_fused()
        ):
            # Wave 30E: When ALL trees in the batch are uniform pure linear spines [0, 1, ..., T-1],
            # delegate to mtp_verify_rows (WIS=0, vectorized Engram hash, zero pair_idx/tail_masks,
            # O(1) full-accept commit in mtp_partial_rollback!).
            if tree_r_ns is None:
                t_w = int(inputs.shape[1])
                linear_p = tuple(range(-1, t_w - 1))
                if all(tuple(p) == linear_p for p in tree_parents_list):
                    return self.mtp_verify_rows(inputs, row_caches, skip_logits=skip_logits)
            # Wave 30/37: Direct in-place row tree verify — zero merge(), zero extract(), zero _row_copy()!
            b_n = len(row_caches)
            verify_only = getattr(self, "_omlx_mtp_verify_only", False)
            before = [rc[0].size() for rc in row_caches]
            snapshots = [
                [
                    (
                        [
                            None, None, None, None, None, None,
                            None
                            if (
                                getattr(rc[0], "_v41_native_slot_id", None) is not None
                                or bool(getattr(rc[0], "_v41_native_slot_ids", None))
                            )
                            else rc[0][6],
                        ],
                        rc[0].left_padding,
                        rc[0].lengths,
                    )
                    if i == 0
                    else (None, item.left_padding, item.lengths)
                    for i, item in enumerate(rc)
                ]
                for rc in row_caches
            ]
            verify_states = [[{} for _ in row_caches[0]] for _ in range(b_n)]
            res = self._forward_verify_batched(
                inputs,
                None,
                verify_states,
                capture=not verify_only,
                skip_logits=skip_logits,
                tree_parents=tree_parents_list,
                tree_depths=tree_depths_list,
                tree_r_ns=tree_r_ns,
                direct_row_caches=row_caches,
            )
            logits, hidden = (res, None) if verify_only else res
            r_off = 0
            for r in range(b_n):
                rc0 = row_caches[r][0]
                ec = getattr(rc0, "_verify_engram_ctx", None)
                if ec is not None:
                    rc0._verify_engram_ctx = None
                    if verify_states[r]:
                        verify_states[r][0]["_engram_ctx"] = ec
                if tree_r_ns is not None:
                    ri = int(tree_r_ns[r])
                    in_r = inputs[:, r_off : r_off + ri]
                    r_off += ri
                else:
                    in_r = inputs[r : r + 1]
                rc0._mtp_tree_stash = (
                    in_r,
                    snapshots[r],
                    before[r],
                    verify_states[r],
                )
            return logits, hidden, row_caches
        merged = [type(row_caches[0][i]).merge([rc[i] for rc in row_caches]) for i in range(len(row_caches[0]))]
        logits, hidden = self(
            inputs,
            cache=merged,
            return_hidden=True,
            n_confirmed=1,
            tree_parents=tree_parents_list,
            tree_depths=tree_depths_list,
        )
        stashes = merged[0]._mtp_row_stashes
        merged[0]._mtp_row_stashes = None
        out = []
        for r, stash in enumerate(stashes):
            rc = [item.extract(r) for item in merged]
            rc[0]._mtp_tree_stash = stash
            out.append(rc)
        return logits, hidden, out

    def mtp_partial_rollback(
        self, cache, accepted, num_drafts, *, defer_eval=False, rollback_arrays=None
    ):
        import os as _os
        import time as _time
        from omlx import telemetry_opt210 as _opt210

        _prof = _opt210.is_profile_mode()
        _rb_t0 = _time.perf_counter() if _prof else 0.0
        if not 0 <= accepted <= num_drafts:
            return False
        if not cache:
            return accepted == num_drafts
        c0_rows = getattr(cache[0], "_rows", None)
        row0 = c0_rows[0] if (c0_rows is not None and len(c0_rows) == 1) else None
        stash = getattr(row0, "_mtp_draft_stash", None) if row0 is not None else None
        stash_holder = row0 if stash is not None else cache[0]
        if stash is None:
            stash = getattr(cache[0], "_mtp_draft_stash", None)
        if stash is None:
            return accepted == num_drafts
        if isinstance(stash, tuple) and len(stash) >= 1 and stash[0] == "native_metal41":
            eng = self._native_m41_loaded()
            if eng is None:
                raise RuntimeError(
                    "Cannot roll back native_metal41 MTP stash without a loaded native Metal 4.1 engine"
                )
            ok = eng.rollback_slot_verify(cache, accepted, num_drafts)
            if _prof:
                _opt210.record_rollback_profile((_time.perf_counter() - _rb_t0) * 1000.0)
            return ok
        inputs, snapshots, before, verify_states = stash
        if inputs.shape[1] != num_drafts + 1:
            return False
        if any(item.size() != before + inputs.shape[1] for item in cache):
            return False
        stash_holder._mtp_draft_stash = None
        if stash_holder is not cache[0]:
            cache[0]._mtp_draft_stash = None
        if self.dspark_dfly2_active:
            for l_idx in self._dfly2.cfg.target_index_layers:
                if l_idx < len(cache):
                    cl = cache[l_idx]
                    cl_rows = getattr(cl, "_rows", None)
                    cl_r0 = cl_rows[0] if (cl_rows is not None and len(cl_rows) == 1) else None
                    top_blk = getattr(cl_r0, "_dfly_top_idx", None) if cl_r0 is not None else None
                    if top_blk is None:
                        top_blk = getattr(cl, "_dfly_top_idx", None)
                    if top_blk is not None and int(accepted) < len(top_blk):
                        anc_top = top_blk[int(accepted)]
                        cl._dfly_anchor_top = anc_top
                        cl._dfly_top_idx = None
                        if cl_r0 is not None:
                            cl_r0._dfly_anchor_top = anc_top
                            cl_r0._dfly_top_idx = None
        if accepted == num_drafts:
            if _prof:
                _opt210.record_rollback_profile((_time.perf_counter() - _rb_t0) * 1000.0)
            return True
        # Commit the already-computed causal prefix, including projections that
        # became an incomplete compression group after rejecting later tokens.
        count = accepted + 1
        end = before + count
        end_mx = mx.array([end], mx.int32)
        history = None
        if self._hasher is not None:
            engram_ctx = verify_states[0].get("_engram_ctx") if verify_states else None
            if engram_ctx is not None:
                ids_np, prev_hist_np = engram_ctx
                history = self._hasher.advance_history(ids_np[:, :count], prev_hist_np)
            elif snapshots and snapshots[0][0][6] is not None:
                history = self._hasher.advance_history(
                    np.asarray(inputs)[:, :count], snapshots[0][0][6]
                )
        mutated = rollback_arrays if rollback_arrays is not None else ([] if not defer_eval else None)
        if mutated is not None:
            mutated.append(end_mx)
        has_set_off = hasattr(cache[0], "set_offset") if cache else False
        for i, (item, snapshot, state) in enumerate(
            zip(cache, snapshots, verify_states)
        ):
            _, padding, lengths = snapshot
            window_end = min(before, self._config.window_size) + count
            item[1] = state["window"][
                :, max(0, window_end - self._config.window_size) : window_end
            ]
            ratio = item.compress_ratio
            if ratio:
                growth.truncate(item, 2, end // ratio)
                growth.truncate(item, 3, end // ratio)
                if ratio > 1 and "compressor" in state:
                    kv, gate = state["compressor"]
                    projected_end = before % ratio + count
                    cutoff = projected_end // ratio * ratio
                    item[4] = kv[:, cutoff:projected_end]
                    item[5] = gate[:, cutoff:projected_end]
                    if mutated is not None:
                        mutated.append(item[4])
                        mutated.append(item[5])
            if has_set_off:
                item.set_offset(end, end_mx)
            else:
                item[0] = end_mx
            if i == 0 and history is not None:
                h_arr = mx.array(history, mx.int64)
                item[6] = h_arr
                item._engram_hist_np = history
                item._engram_hist_ref = h_arr
                if mutated is not None:
                    mutated.append(h_arr)
            if padding is not None or lengths is not None:
                item.left_padding, item.lengths = padding, lengths
                item.advance(count)
            elif item.left_padding is not None or item.lengths is not None:
                item.left_padding = None
                item.lengths = None
        _raw_coalesce = _os.environ.get("OMLX_V41_COALESCE_ROLLBACK")
        _coalesce = (
            True
            if _raw_coalesce is None
            else _raw_coalesce.strip().lower() not in ("", "0", "false", "no", "off")
        )
        if not defer_eval:
            if _coalesce and not _prof:
                if mutated:
                    mx.async_eval(mutated)
            else:
                mx.eval([item.state for item in cache])
        if _prof:
            _opt210.record_rollback_profile((_time.perf_counter() - _rb_t0) * 1000.0)
        return True

    def mtp_tree_verify_ok(self, cache, n_nodes):
        """Whether B=1 branch-aware fused tree verify can run on `cache`."""
        if self._native_m41_loaded() is not None:
            return False
        if not cache or self.pipeline_size != 1:
            return False
        if getattr(self._stage()[0][1], "_tensor_group", None) is not None:
            return False
        if not (1 <= int(n_nodes) <= decode_fused.max_verify_rows()):
            return False
        if any(item.has_pending() for item in cache):
            return False
        start = cache[0].size()
        if start < self._config.window_size:
            return False
        if any(item.size() != start for item in cache):
            return False
        if any(item[1] is None or int(item[1].shape[1]) < self._config.window_size for item in cache):
            return False
        return self._stages_decode_fused()

    def mtp_tree_commit(self, cache, win_nodes, *, defer_eval=False, commit_arrays=None):
        """Commit winning tree path `win_nodes = [0, n_1, ..., n_m]` bit-exactly."""
        import os as _os
        import time as _time
        from omlx import telemetry_opt210 as _opt210

        _prof = _opt210.is_profile_mode()
        _rb_t0 = _time.perf_counter() if _prof else 0.0
        stash = getattr(cache[0], "_mtp_tree_stash", None)
        if stash is None:
            draft_stash = getattr(cache[0], "_mtp_draft_stash", None)
            if draft_stash is not None and win_nodes:
                count_l = len(win_nodes)
                if all(int(win_nodes[j]) == j for j in range(count_l)):
                    t_w = int(draft_stash[0].shape[1])
                    return self.mtp_partial_rollback(
                        cache,
                        count_l - 1,
                        t_w - 1,
                        defer_eval=defer_eval,
                        rollback_arrays=commit_arrays,
                    )
            return False
        if isinstance(stash, tuple) and stash and stash[0] == "native_metal41_tree":
            _, eng, r_idx, b_n, before, req_in, _hidden_all, _seq_lens = stash
            # A-H4: Multi-row native tree verify MUST be committed via mtp_tree_commit_batch;
            # reject single-row commit for b_n > 1 BEFORE mutating stash or MLX cache offsets!
            if b_n > 1:
                return False
            cache[0]._mtp_tree_stash = None
            if not win_nodes or int(win_nodes[0]) != 0:
                eng.commit_verify_accepted([0], None)
                return False
            wn = [int(n) for n in win_nodes]
            count = len(wn)
            slot_id = eng._resolve_cache_slots(cache, 1)[0][0]
            eng.commit_verify_accepted([count], [wn], slot_ids=[slot_id])
            end = before + count
            end_mx = mx.array([end], mx.int32)
            has_set_off = hasattr(cache[0], "set_offset") if cache else False
            for item in cache:
                if has_set_off:
                    item.set_offset(end, end_mx)
                else:
                    item[0] = end_mx
            return True
        inputs, snapshots, before, verify_states = stash
        cache[0]._mtp_tree_stash = None
        if getattr(cache[0], "_mtp_batch_full_all", None) is not None:
            cache[0]._mtp_batch_full_all = None
        if self.dspark_dfly2_active and win_nodes:
            last_node = int(win_nodes[-1])
            for l_idx in self._dfly2.cfg.target_index_layers:
                if l_idx < len(cache):
                    cl = cache[l_idx]
                    cl_rows = getattr(cl, "_rows", None)
                    cl_r0 = cl_rows[0] if (cl_rows is not None and len(cl_rows) == 1) else None
                    top_blk = getattr(cl_r0, "_dfly_top_idx", None) if cl_r0 is not None else None
                    if top_blk is None:
                        top_blk = getattr(cl, "_dfly_top_idx", None)
                    if top_blk is not None and 0 <= last_node < len(top_blk):
                        anc_top = top_blk[last_node]
                        cl._dfly_anchor_top = anc_top
                        cl._dfly_top_idx = None
                        if cl_r0 is not None:
                            cl_r0._dfly_anchor_top = anc_top
                            cl_r0._dfly_top_idx = None
        if not win_nodes or int(win_nodes[0]) != 0:
            return False
        t_n = int(inputs.shape[1])
        if any(not (0 <= int(n) < t_n) for n in win_nodes):
            return False
        count = len(win_nodes)
        end = before + count
        w = self._config.window_size
        is_linear_win = all(int(win_nodes[j]) == j for j in range(count))
        win_mx = None if is_linear_win else mx.array(win_nodes, dtype=mx.int32)
        end_mx = mx.array([end], mx.int32)
        if is_linear_win:
            win_idx = None
        elif count < w:
            win_idx = mx.array(
                list(range(count, w)) + [w + int(n) for n in win_nodes], dtype=mx.int32
            )
        else:
            win_idx = mx.array([w + int(n) for n in win_nodes[-w:]], dtype=mx.int32)

        # Compute exact Engram history along the committed path (pure NumPy, zero GPU sync)
        history = None
        if self._hasher is not None:
            engram_ctx = verify_states[0].get("_engram_ctx") if verify_states else None
            if engram_ctx is not None:
                ids_np, prev_hist_np = engram_ctx
                win_ids = ids_np[:, :count] if is_linear_win else ids_np[:, win_nodes]
                history = self._hasher.advance_history(win_ids, prev_hist_np)
            elif snapshots and snapshots[0][0][6] is not None:
                win_inputs = np.asarray(inputs)[:, :count] if is_linear_win else np.asarray(inputs)[:, win_nodes]
                history = self._hasher.advance_history(win_inputs, snapshots[0][0][6])

        if commit_arrays is None and not defer_eval:
            commit_arrays = []
        if commit_arrays is not None and not is_linear_win:
            commit_arrays.append(end_mx)

        has_set_off = hasattr(cache[0], "set_offset") if cache else False
        _s_mx_cache: dict[tuple, mx.array] = {}
        _t_mx_cache: dict[int, mx.array] = {}
        for i, (item, snapshot, state) in enumerate(
            zip(cache, snapshots, verify_states)
        ):
            _, padding, lengths = snapshot
            if "window_split" in state:
                w_old_all, pk_all, r_slot, r_off_s, r_cnt_s = state["window_split"]
                full = mx.concatenate(
                    [w_old_all[r_slot : r_slot + 1], pk_all[r_off_s : r_off_s + r_cnt_s][None]],
                    axis=1,
                )
            else:
                full = state["window"]  # [1, W + T, WROW]
            # Fast zero-copy slice when winning path is a contiguous prefix [0..count-1]
            if is_linear_win:
                item[1] = full[:, count : count + w] if count < w else full[:, w + count - w : w + count]
            else:
                win_arr = mx.take(full, win_idx, axis=1)
                item[1] = win_arr
                if commit_arrays is not None:
                    commit_arrays.append(win_arr)

            ratio = item.compress_ratio
            if ratio and "tree_kv_ik" in state:
                tki = state["tree_kv_ik"]
                if len(tki) == 6:
                    r_chk, base_n, new_kv, new_ik, comp_extra, deferred_append = tki
                else:
                    r_chk, base_n, new_kv, new_ik, comp_extra = tki
                    deferred_append = False
                if r_chk == 1:
                    if deferred_append:
                        sel_kv = new_kv[:, :count] if is_linear_win else mx.take(new_kv, win_mx, axis=1)
                        sel_ik = new_ik[:, :count] if is_linear_win else mx.take(new_ik, win_mx, axis=1)
                        item[2] = growth.append_inplace(item, 2, sel_kv, base_n)
                        item[3] = growth.append_inplace(item, 3, sel_ik, base_n)
                        if commit_arrays is not None:
                            commit_arrays.append(item[2])
                            commit_arrays.append(item[3])
                    elif is_linear_win:
                        # Wave 30: item[2]/item[3] ALREADY contain new_kv[:, :count] at base_n!
                        growth.truncate(item, 2, base_n + count)
                        growth.truncate(item, 3, base_n + count)
                    else:
                        growth.truncate(item, 2, base_n)
                        growth.truncate(item, 3, base_n)
                        sel_kv = mx.take(new_kv, win_mx, axis=1)
                        sel_ik = mx.take(new_ik, win_mx, axis=1)
                        item[2] = growth.append(item, 2, item[2], sel_kv, base_n)
                        item[3] = growth.append(item, 3, item[3], sel_ik, base_n)
                        if commit_arrays is not None:
                            commit_arrays.append(item[2])
                            commit_arrays.append(item[3])
                else:
                    kv_new, gate_new, old_kv4, old_gate5, odd_slot = comp_extra
                    win_slots = [odd_slot[int(u)] for u in win_nodes if int(u) in odd_slot]
                    if deferred_append:
                        if win_slots:
                            if len(win_slots) == 1:
                                s0 = win_slots[0]
                                sel_kv = new_kv[:, s0 : s0 + 1]
                                sel_ik = new_ik[:, s0 : s0 + 1]
                            elif all(win_slots[j] == j for j in range(len(win_slots))):
                                sel_kv = new_kv[:, : len(win_slots)]
                                sel_ik = new_ik[:, : len(win_slots)]
                            else:
                                ws_key = tuple(win_slots)
                                s_mx = _s_mx_cache.get(ws_key)
                                if s_mx is None:
                                    s_mx = mx.array(win_slots, dtype=mx.int32)
                                    _s_mx_cache[ws_key] = s_mx
                                sel_kv = mx.take(new_kv, s_mx, axis=1)
                                sel_ik = mx.take(new_ik, s_mx, axis=1)
                            item[2] = growth.append_inplace(item, 2, sel_kv, base_n)
                            item[3] = growth.append_inplace(item, 3, sel_ik, base_n)
                            if commit_arrays is not None:
                                commit_arrays.append(item[2])
                                commit_arrays.append(item[3])
                    elif win_slots and all(win_slots[j] == j for j in range(len(win_slots))):
                        # Wave 30: item[2]/item[3] ALREADY contain the exact prefix at base_n!
                        growth.truncate(item, 2, base_n + len(win_slots))
                        growth.truncate(item, 3, base_n + len(win_slots))
                    else:
                        growth.truncate(item, 2, base_n)
                        growth.truncate(item, 3, base_n)
                        if win_slots:
                            if len(win_slots) == 1:
                                s0 = win_slots[0]
                                sel_kv = new_kv[:, s0 : s0 + 1]
                                sel_ik = new_ik[:, s0 : s0 + 1]
                            else:
                                ws_key = tuple(win_slots)
                                s_mx = _s_mx_cache.get(ws_key)
                                if s_mx is None:
                                    s_mx = mx.array(win_slots, dtype=mx.int32)
                                    _s_mx_cache[ws_key] = s_mx
                                sel_kv = mx.take(new_kv, s_mx, axis=1)
                                sel_ik = mx.take(new_ik, s_mx, axis=1)
                            item[2] = growth.append(item, 2, item[2], sel_kv, base_n)
                            item[3] = growth.append(item, 3, item[3], sel_ik, base_n)
                            if commit_arrays is not None:
                                commit_arrays.append(item[2])
                                commit_arrays.append(item[3])
                    rem_end = end % r_chk
                    if rem_end > 0:
                        if is_linear_win:
                            item[4] = kv_new[:, count - rem_end : count]
                            item[5] = gate_new[:, count - rem_end : count]
                        elif rem_end == 1:
                            u_last = int(win_nodes[-1])
                            item[4] = kv_new[:, u_last : u_last + 1]
                            item[5] = gate_new[:, u_last : u_last + 1]
                        else:
                            t_mx = _t_mx_cache.get(rem_end)
                            if t_mx is None:
                                t_mx = mx.array(win_nodes[-rem_end:], dtype=mx.int32)
                                _t_mx_cache[rem_end] = t_mx
                            item[4] = mx.take(kv_new, t_mx, axis=1)
                            item[5] = mx.take(gate_new, t_mx, axis=1)
                            if commit_arrays is not None:
                                commit_arrays.append(item[4])
                                commit_arrays.append(item[5])
                    else:
                        item[4] = kv_new[:, :0]
                        item[5] = gate_new[:, :0]

            if has_set_off:
                item.set_offset(end, end_mx)
            else:
                item[0] = end_mx
            if i == 0 and history is not None:
                h_arr = mx.array(history, mx.int64)
                item[6] = h_arr
                item._engram_hist_np = history
                item._engram_hist_ref = h_arr
                if commit_arrays is not None:
                    commit_arrays.append(h_arr)
            if padding is not None or lengths is not None:
                item.left_padding, item.lengths = padding, lengths
                item.advance(count)
            elif item.left_padding is not None or item.lengths is not None:
                item.left_padding = None
                item.lengths = None

        _raw_coalesce = _os.environ.get("OMLX_V41_COALESCE_ROLLBACK")
        _coalesce = (
            True
            if _raw_coalesce is None
            else _raw_coalesce.strip().lower() not in ("", "0", "false", "no", "off")
        )
        if not defer_eval:
            if _coalesce and not _prof:
                if commit_arrays:
                    mx.async_eval(commit_arrays)
            else:
                mx.eval([item.state for item in cache])
        if _prof:
            _opt210.record_rollback_profile((_time.perf_counter() - _rb_t0) * 1000.0)
        return True

    def mtp_tree_commit_batch(
        self, row_caches, win_nodes_list, *, defer_eval=False, commit_arrays=None
    ):
        """Wave 40B: Batched tree commit across B requests using 8-layer coalesced uint4 window
        gather (5 Metal launches total instead of N_nonlin * 40 `mx.take` launches). Bit-exact."""
        import os as _os_chk

        b_cnt = len(row_caches)
        if b_cnt == 0:
            return True
        # Option 3B v3 (S1-C1 / O3B-P1): Single-dispatch native Metal 4.1 batch tree commit!
        first_stash = getattr(row_caches[0][0], "_mtp_tree_stash", None)
        if (
            isinstance(first_stash, tuple)
            and first_stash
            and first_stash[0] == "native_metal41_tree"
        ):
            eng = first_stash[1]
            # A-H4: Validate ALL rows BEFORE mutating/clearing any _mtp_tree_stash, and abort
            # transactional verify_stage_pending via commit_verify_accepted([0]*b_cnt, None) on error!
            acc_counts: list[int] = []
            acc_nodes: list[list[int]] = []
            slot_ids: list[int] = []
            befores: list[int] = []
            valid = len(win_nodes_list) == b_cnt
            if valid:
                for rc, wn in zip(row_caches, win_nodes_list):
                    st = getattr(rc[0], "_mtp_tree_stash", None)
                    if (
                        not (isinstance(st, tuple) and st and st[0] == "native_metal41_tree")
                        or not wn
                        or int(wn[0]) != 0
                    ):
                        valid = False
                        break
                    wn_i = [int(n) for n in wn]
                    acc_counts.append(len(wn_i))
                    acc_nodes.append(wn_i)
                    befores.append(int(st[4]))
                    slot_ids.append(eng._resolve_cache_slots(rc, 1)[0][0])
            if not valid:
                for rc in row_caches:
                    if hasattr(rc[0], "_mtp_tree_stash"):
                        rc[0]._mtp_tree_stash = None
                try:
                    eng.commit_verify_accepted([0] * b_cnt, None)
                except Exception:
                    pass
                return False
            for rc in row_caches:
                rc[0]._mtp_tree_stash = None
            eng.commit_verify_accepted(acc_counts, acc_nodes, slot_ids=slot_ids)
            has_set_off = hasattr(row_caches[0][0], "set_offset")
            for rc, before, cnt in zip(row_caches, befores, acc_counts):
                end = before + cnt
                end_mx = mx.array([end], mx.int32)
                for item in rc:
                    if has_set_off:
                        item.set_offset(end, end_mx)
                    else:
                        item[0] = end_mx
            return True
        if (
            b_cnt == 1
            or mx.default_device() == mx.cpu
            or _os_chk.environ.get("OMLX_V41_BATCH_WIN_COMMIT", "1").strip().lower()
            in ("", "0", "false", "no", "off")
        ):
            return all(
                self.mtp_tree_commit(
                    rc, wn, defer_eval=defer_eval, commit_arrays=commit_arrays
                )
                for rc, wn in zip(row_caches, win_nodes_list)
            )
        bfa_info = None
        bws_info = None
        for rc in row_caches:
            info = getattr(rc[0], "_mtp_batch_full_all", None)
            if info is not None:
                bfa_info = info
                rc[0]._mtp_batch_full_all = None
            info_ws = getattr(rc[0], "_mtp_batch_win_split", None)
            if info_ws is not None:
                bws_info = info_ws
                rc[0]._mtp_batch_win_split = None
        if bws_info is not None:
            bws_dict, rc_id_map, r_offs_eff, r_ns_eff = bws_info
            n_layers = len(row_caches[0])
            w = self._config.window_size
            stashes = []
            ws_valid = (
                len(bws_dict) == n_layers
                and r_offs_eff is not None
                and r_ns_eff is not None
                and len(rc_id_map) == b_cnt
            )
            if ws_valid:
                for r_i, (rc, wn) in enumerate(zip(row_caches, win_nodes_list)):
                    st = getattr(rc[0], "_mtp_tree_stash", None)
                    if st is None or not wn or int(wn[0]) != 0 or id(rc) not in rc_id_map:
                        ws_valid = False
                        break
                    t_n_r = int(st[0].shape[1])
                    if any(not (0 <= int(n) < t_n_r) for n in wn):
                        ws_valid = False
                        break
                    stashes.append(st)
            if ws_valid:
                att0, old0, pk0 = bws_dict[0]
                wrow = int(old0.shape[2])
                win_dtype = old0.dtype
                if wrow % 16 == 0 and int(old0.shape[0]) == b_cnt and int(old0.shape[1]) == w:
                    import os as _os
                    import time as _time
                    from omlx import telemetry_opt210 as _opt210
                    from . import decode_layer as DL

                    _prof = _opt210.is_profile_mode()
                    _rb_t0 = _time.perf_counter() if _prof else 0.0
                    if commit_arrays is None and not defer_eval:
                        commit_arrays = []

                    w_tot = b_cnt * w
                    # Build win_idx [B, W] in batch-slot order (matching old0 [B, W, WROW] rows!)
                    # Map local row_caches index -> batch slot index
                    slot_to_local = [0] * b_cnt
                    win_idx_rows = [None] * b_cnt
                    is_lin_flags = [False] * b_cnt
                    for r_i, (rc, wn) in enumerate(zip(row_caches, win_nodes_list)):
                        b_slot = rc_id_map[id(rc)]
                        slot_to_local[b_slot] = r_i
                        cnt = len(wn)
                        is_lin_flags[r_i] = all(int(wn[j]) == j for j in range(cnt))
                        ro_s = int(r_offs_eff[b_slot])
                        if cnt < w:
                            win_idx_rows[b_slot] = (
                                [b_slot * w + j for j in range(cnt, w)]
                                + [w_tot + ro_s + int(n) for n in wn]
                            )
                        else:
                            win_idx_rows[b_slot] = [w_tot + ro_s + int(n) for n in wn[-w:]]
                    win_idx_all = mx.array(win_idx_rows, dtype=mx.int32)
                    meta_arr = mx.array([w_tot, wrow // 16, w, 0, 0, 0, 0, 0], dtype=mx.int32)
                    commit_k = DL.batch_tree_win_commit_split_4l_kernel()
                    new_win_by_layer = [None] * n_layers
                    atts_by_layer = [bws_dict[l_i][0] for l_i in range(n_layers)]
                    olds_by_layer = [bws_dict[l_i][1] for l_i in range(n_layers)]
                    pks_by_layer = [bws_dict[l_i][2] for l_i in range(n_layers)]
                    for blk in range(0, n_layers, 4):
                        ch_old = olds_by_layer[blk : blk + 4]
                        ch_pk = pks_by_layer[blk : blk + 4]
                        n_ch = len(ch_old)
                        if n_ch < 4:
                            ch_old = ch_old + [ch_old[0]] * (4 - n_ch)
                            ch_pk = ch_pk + [ch_pk[0]] * (4 - n_ch)
                        res = commit_k(
                            inputs=[*ch_old, *ch_pk, win_idx_all, meta_arr],
                            grid=(b_cnt * 128, n_ch, 1),
                            threadgroup=(128, 1, 1),
                            output_shapes=[(b_cnt, w, wrow)] * 4,
                            output_dtypes=[win_dtype] * 4,
                        )
                        for off_l in range(n_ch):
                            arr_l = res[off_l]
                            new_win_by_layer[blk + off_l] = arr_l
                            if commit_arrays is not None:
                                commit_arrays.append(arr_l)

                    has_set_off = hasattr(row_caches[0][0], "set_offset")
                    kv_layers = tuple(self._config.kv_source_layers)
                    kv_layer_set = set(kv_layers)
                    has_set_bwin = hasattr(row_caches[0][0], "set_batched_win")
                    # Pre-compute slot-ordered cache item lists to update att._omlx_batched_win cleanly
                    ordered_rcs = [row_caches[slot_to_local[bs]] for bs in range(b_cnt)]
                    for l_i in range(n_layers):
                        nw_l = new_win_by_layer[l_i]
                        c_ids_l = []
                        c_gens_l = []
                        c_refs_l = []
                        for bs in range(b_cnt):
                            it = ordered_rcs[bs][l_i]
                            ng = getattr(it, "_win_gen", 0) + 1
                            if has_set_bwin:
                                it.set_batched_win(nw_l, bs, ng)
                                c_refs_l.append(None)
                            else:
                                view_r = nw_l[bs : bs + 1]
                                it[1] = view_r
                                it._win_gen = ng
                                c_refs_l.append(view_r)
                            c_ids_l.append(id(it))
                            c_gens_l.append(ng)
                        object.__setattr__(
                            atts_by_layer[l_i],
                            "_omlx_batched_win",
                            (tuple(c_ids_l), tuple(c_gens_l), tuple(c_refs_l), nw_l),
                        )

                    for r_i, (cache, win_nodes, stash) in enumerate(zip(row_caches, win_nodes_list, stashes)):
                        inputs, snapshots, before, verify_states = stash
                        cache[0]._mtp_tree_stash = None
                        if self.dspark_dfly2_active and win_nodes:
                            last_node = int(win_nodes[-1])
                            for l_idx in self._dfly2.cfg.target_index_layers:
                                if l_idx < len(cache):
                                    top_blk = getattr(cache[l_idx], "_dfly_top_idx", None)
                                    if top_blk is not None and 0 <= last_node < len(top_blk):
                                        cache[l_idx]._dfly_anchor_top = top_blk[last_node]
                                        cache[l_idx]._dfly_top_idx = None
                        count = len(win_nodes)
                        end = before + count
                        is_linear_win = is_lin_flags[r_i]
                        win_mx = None if is_linear_win else mx.array(win_nodes, dtype=mx.int32)
                        end_mx = mx.array([end], mx.int32)
                        if commit_arrays is not None and not is_linear_win:
                            commit_arrays.append(end_mx)

                        history = None
                        if self._hasher is not None:
                            engram_ctx = verify_states[0].get("_engram_ctx") if verify_states else None
                            if engram_ctx is not None:
                                ids_np, prev_hist_np = engram_ctx
                                win_ids = ids_np[:, :count] if is_linear_win else ids_np[:, win_nodes]
                                history = self._hasher.advance_history(win_ids, prev_hist_np)
                            elif snapshots and snapshots[0][0][6] is not None:
                                win_inputs = np.asarray(inputs)[:, :count] if is_linear_win else np.asarray(inputs)[:, win_nodes]
                                history = self._hasher.advance_history(win_inputs, snapshots[0][0][6])

                        _s_mx_cache: dict[tuple, mx.array] = {}
                        _t_mx_cache: dict[int, mx.array] = {}
                        for i in range(n_layers):
                            item = cache[i]
                            _, padding, lengths = snapshots[i]
                            state = verify_states[i]
                            if i in kv_layer_set and item.compress_ratio and "tree_kv_ik" in state:
                                tki = state["tree_kv_ik"]
                                if len(tki) == 6:
                                    r_chk, base_n, new_kv, new_ik, comp_extra, deferred_append = tki
                                else:
                                    r_chk, base_n, new_kv, new_ik, comp_extra = tki
                                    deferred_append = False
                                if r_chk == 1:
                                    if deferred_append:
                                        sel_kv = new_kv[:, :count] if is_linear_win else mx.take(new_kv, win_mx, axis=1)
                                        sel_ik = new_ik[:, :count] if is_linear_win else mx.take(new_ik, win_mx, axis=1)
                                        item[2] = growth.append_inplace(item, 2, sel_kv, base_n)
                                        item[3] = growth.append_inplace(item, 3, sel_ik, base_n)
                                        if commit_arrays is not None:
                                            commit_arrays.append(item[2])
                                            commit_arrays.append(item[3])
                                    elif is_linear_win:
                                        growth.truncate(item, 2, base_n + count)
                                        growth.truncate(item, 3, base_n + count)
                                    else:
                                        growth.truncate(item, 2, base_n)
                                        growth.truncate(item, 3, base_n)
                                        sel_kv = mx.take(new_kv, win_mx, axis=1)
                                        sel_ik = mx.take(new_ik, win_mx, axis=1)
                                        item[2] = growth.append(item, 2, item[2], sel_kv, base_n)
                                        item[3] = growth.append(item, 3, item[3], sel_ik, base_n)
                                        if commit_arrays is not None:
                                            commit_arrays.append(item[2])
                                            commit_arrays.append(item[3])
                                else:
                                    kv_new, gate_new, old_kv4, old_gate5, odd_slot = comp_extra
                                    win_slots = [odd_slot[int(u)] for u in win_nodes if int(u) in odd_slot]
                                    if deferred_append:
                                        if win_slots:
                                            if len(win_slots) == 1:
                                                s0 = win_slots[0]
                                                sel_kv = new_kv[:, s0 : s0 + 1]
                                                sel_ik = new_ik[:, s0 : s0 + 1]
                                            elif all(win_slots[j] == j for j in range(len(win_slots))):
                                                sel_kv = new_kv[:, : len(win_slots)]
                                                sel_ik = new_ik[:, : len(win_slots)]
                                            else:
                                                ws_key = tuple(win_slots)
                                                s_mx = _s_mx_cache.get(ws_key)
                                                if s_mx is None:
                                                    s_mx = mx.array(win_slots, dtype=mx.int32)
                                                    _s_mx_cache[ws_key] = s_mx
                                                sel_kv = mx.take(new_kv, s_mx, axis=1)
                                                sel_ik = mx.take(new_ik, s_mx, axis=1)
                                            item[2] = growth.append_inplace(item, 2, sel_kv, base_n)
                                            item[3] = growth.append_inplace(item, 3, sel_ik, base_n)
                                            if commit_arrays is not None:
                                                commit_arrays.append(item[2])
                                                commit_arrays.append(item[3])
                                    elif win_slots and all(win_slots[j] == j for j in range(len(win_slots))):
                                        growth.truncate(item, 2, base_n + len(win_slots))
                                        growth.truncate(item, 3, base_n + len(win_slots))
                                    else:
                                        growth.truncate(item, 2, base_n)
                                        growth.truncate(item, 3, base_n)
                                        if win_slots:
                                            if len(win_slots) == 1:
                                                s0 = win_slots[0]
                                                sel_kv = new_kv[:, s0 : s0 + 1]
                                                sel_ik = new_ik[:, s0 : s0 + 1]
                                            else:
                                                ws_key = tuple(win_slots)
                                                s_mx = _s_mx_cache.get(ws_key)
                                                if s_mx is None:
                                                    s_mx = mx.array(win_slots, dtype=mx.int32)
                                                    _s_mx_cache[ws_key] = s_mx
                                                sel_kv = mx.take(new_kv, s_mx, axis=1)
                                                sel_ik = mx.take(new_ik, s_mx, axis=1)
                                            item[2] = growth.append(item, 2, item[2], sel_kv, base_n)
                                            item[3] = growth.append(item, 3, item[3], sel_ik, base_n)
                                            if commit_arrays is not None:
                                                commit_arrays.append(item[2])
                                                commit_arrays.append(item[3])
                                    rem_end = end % r_chk
                                    if rem_end > 0:
                                        if is_linear_win:
                                            item[4] = kv_new[:, count - rem_end : count]
                                            item[5] = gate_new[:, count - rem_end : count]
                                        elif rem_end == 1:
                                            u_last = int(win_nodes[-1])
                                            item[4] = kv_new[:, u_last : u_last + 1]
                                            item[5] = gate_new[:, u_last : u_last + 1]
                                        else:
                                            t_mx = _t_mx_cache.get(rem_end)
                                            if t_mx is None:
                                                t_mx = mx.array(win_nodes[-rem_end:], dtype=mx.int32)
                                                _t_mx_cache[rem_end] = t_mx
                                            item[4] = mx.take(kv_new, t_mx, axis=1)
                                            item[5] = mx.take(gate_new, t_mx, axis=1)
                                            if commit_arrays is not None:
                                                commit_arrays.append(item[4])
                                                commit_arrays.append(item[5])
                                    else:
                                        item[4] = kv_new[:, :0]
                                        item[5] = gate_new[:, :0]
                            if has_set_off:
                                item.set_offset(end, end_mx)
                            else:
                                item[0] = end_mx
                            if i == 0 and history is not None:
                                h_arr = mx.array(history, mx.int64)
                                item[6] = h_arr
                                item._engram_hist_np = history
                                item._engram_hist_ref = h_arr
                                if commit_arrays is not None:
                                    commit_arrays.append(h_arr)
                            if padding is not None or lengths is not None:
                                item.left_padding, item.lengths = padding, lengths
                                item.advance(count)
                            elif item.left_padding is not None or item.lengths is not None:
                                item.left_padding = None
                                item.lengths = None

                    _raw_coalesce = _os.environ.get("OMLX_V41_COALESCE_ROLLBACK")
                    _coalesce = (
                        True
                        if _raw_coalesce is None
                        else _raw_coalesce.strip().lower() not in ("", "0", "false", "no", "off")
                    )
                    if not defer_eval:
                        if _coalesce and not _prof:
                            if commit_arrays:
                                mx.async_eval(commit_arrays)
                        else:
                            mx.eval([item.state for rc in row_caches for item in rc])
                    if _prof:
                        _opt210.record_rollback_profile((_time.perf_counter() - _rb_t0) * 1000.0)
                    return True
        if bfa_info is None:
            return all(
                self.mtp_tree_commit(
                    rc, wn, defer_eval=defer_eval, commit_arrays=commit_arrays
                )
                for rc, wn in zip(row_caches, win_nodes_list)
            )
        bfa_dict, rc_id_map = bfa_info
        n_layers = len(row_caches[0])
        if len(bfa_dict) != n_layers:
            return all(
                self.mtp_tree_commit(
                    rc, wn, defer_eval=defer_eval, commit_arrays=commit_arrays
                )
                for rc, wn in zip(row_caches, win_nodes_list)
            )
        # Validate every request has a valid tree stash and matching batch full_all slot
        stashes = []
        w = self._config.window_size
        for r_i, (rc, wn) in enumerate(zip(row_caches, win_nodes_list)):
            st = getattr(rc[0], "_mtp_tree_stash", None)
            if st is None or not wn or int(wn[0]) != 0 or id(rc) not in rc_id_map:
                return all(
                    self.mtp_tree_commit(
                        rc_k, wn_k, defer_eval=defer_eval, commit_arrays=commit_arrays
                    )
                    for rc_k, wn_k in zip(row_caches, win_nodes_list)
                )
            t_n_r = int(st[0].shape[1])
            if any(not (0 <= int(n) < t_n_r) for n in wn):
                return all(
                    self.mtp_tree_commit(
                        rc_k, wn_k, defer_eval=defer_eval, commit_arrays=commit_arrays
                    )
                    for rc_k, wn_k in zip(row_caches, win_nodes_list)
                )
            stashes.append(st)

        full0 = bfa_dict.get(0)
        if full0 is None or int(full0.shape[2]) % 16 != 0:
            return all(
                self.mtp_tree_commit(
                    rc, wn, defer_eval=defer_eval, commit_arrays=commit_arrays
                )
                for rc, wn in zip(row_caches, win_nodes_list)
            )
        stride_rows = int(full0.shape[1])
        wrow = int(full0.shape[2])
        win_dtype = full0.dtype
        # Check every layer's full_all has identical [B, stride_rows, wrow] geometry
        full_list = []
        for l_i in range(n_layers):
            fl = bfa_dict.get(l_i)
            if (
                fl is None
                or int(fl.shape[1]) != stride_rows
                or int(fl.shape[2]) != wrow
                or fl.dtype != win_dtype
            ):
                return all(
                    self.mtp_tree_commit(
                        rc, wn, defer_eval=defer_eval, commit_arrays=commit_arrays
                    )
                    for rc, wn in zip(row_caches, win_nodes_list)
                )
            full_list.append(fl)

        import os as _os
        import time as _time
        from omlx import telemetry_opt210 as _opt210
        from . import decode_layer as DL

        _prof = _opt210.is_profile_mode()
        _rb_t0 = _time.perf_counter() if _prof else 0.0
        if commit_arrays is None and not defer_eval:
            commit_arrays = []

        # Partition linear vs non-linear requests
        nl_local_idxs = []
        nl_orig_reqs = []
        nl_win_idxs = []
        is_lin_flags = []
        for r_i, (rc, wn) in enumerate(zip(row_caches, win_nodes_list)):
            cnt = len(wn)
            is_lin = all(int(wn[j]) == j for j in range(cnt))
            is_lin_flags.append(is_lin)
            if not is_lin:
                nl_local_idxs.append(r_i)
                nl_orig_reqs.append(rc_id_map[id(rc)])
                if cnt < w:
                    nl_win_idxs.append(list(range(cnt, w)) + [w + int(n) for n in wn])
                else:
                    nl_win_idxs.append([w + int(n) for n in wn[-w:]])

        # Batched 8-layer coalesced uint4 gather for ALL non-linear requests across ALL layers
        nl_out_by_layer = None
        if nl_local_idxs:
            n_nl = len(nl_local_idxs)
            win_idx_all = mx.array(nl_win_idxs, dtype=mx.int32)
            req_map_pad = nl_orig_reqs + [0] * max(0, 8 - n_nl)
            req_map_arr = mx.array(req_map_pad, dtype=mx.int32)
            meta_arr = mx.array([stride_rows, wrow // 16, w, 0, 0, 0, 0, 0], dtype=mx.int32)
            commit_k = DL.batch_tree_win_commit_8l_kernel()
            nl_out_by_layer = [None] * n_layers
            for blk in range(0, n_layers, 8):
                chunk = full_list[blk : blk + 8]
                n_ch = len(chunk)
                if n_ch < 8:
                    chunk = chunk + [chunk[0]] * (8 - n_ch)
                res = commit_k(
                    inputs=[*chunk, win_idx_all, req_map_arr, meta_arr],
                    grid=(n_nl * 128, n_ch, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(n_nl, w, wrow)] * 8,
                    output_dtypes=[win_dtype] * 8,
                )
                for off_l in range(n_ch):
                    arr_l = res[off_l]
                    nl_out_by_layer[blk + off_l] = arr_l
                    if commit_arrays is not None:
                        commit_arrays.append(arr_l)

        nl_pos_of = {r_local: k_i for k_i, r_local in enumerate(nl_local_idxs)}
        has_set_off = hasattr(row_caches[0][0], "set_offset")
        kv_layers = tuple(self._config.kv_source_layers)
        kv_layer_set = set(kv_layers)

        for r_i, (cache, win_nodes, stash) in enumerate(zip(row_caches, win_nodes_list, stashes)):
            inputs, snapshots, before, verify_states = stash
            cache[0]._mtp_tree_stash = None
            if self.dspark_dfly2_active and win_nodes:
                last_node = int(win_nodes[-1])
                for l_idx in self._dfly2.cfg.target_index_layers:
                    if l_idx < len(cache):
                        top_blk = getattr(cache[l_idx], "_dfly_top_idx", None)
                        if top_blk is not None and 0 <= last_node < len(top_blk):
                            cache[l_idx]._dfly_anchor_top = top_blk[last_node]
                            cache[l_idx]._dfly_top_idx = None
            count = len(win_nodes)
            end = before + count
            is_linear_win = is_lin_flags[r_i]
            win_mx = None if is_linear_win else mx.array(win_nodes, dtype=mx.int32)
            end_mx = mx.array([end], mx.int32)
            if commit_arrays is not None and not is_linear_win:
                commit_arrays.append(end_mx)

            history = None
            if self._hasher is not None:
                engram_ctx = verify_states[0].get("_engram_ctx") if verify_states else None
                if engram_ctx is not None:
                    ids_np, prev_hist_np = engram_ctx
                    win_ids = ids_np[:, :count] if is_linear_win else ids_np[:, win_nodes]
                    history = self._hasher.advance_history(win_ids, prev_hist_np)
                elif snapshots and snapshots[0][0][6] is not None:
                    win_inputs = np.asarray(inputs)[:, :count] if is_linear_win else np.asarray(inputs)[:, win_nodes]
                    history = self._hasher.advance_history(win_inputs, snapshots[0][0][6])

            k_nl = nl_pos_of.get(r_i, -1)
            _s_mx_cache: dict[tuple, mx.array] = {}
            _t_mx_cache: dict[int, mx.array] = {}
            for i in range(n_layers):
                item = cache[i]
                _, padding, lengths = snapshots[i]
                state = verify_states[i]
                if is_linear_win:
                    full = state["window"]
                    item[1] = full[:, count : count + w] if count < w else full[:, w + count - w : w + count]
                else:
                    item[1] = nl_out_by_layer[i][k_nl : k_nl + 1]

                if i in kv_layer_set and item.compress_ratio and "tree_kv_ik" in state:
                    tki = state["tree_kv_ik"]
                    if len(tki) == 6:
                        r_chk, base_n, new_kv, new_ik, comp_extra, deferred_append = tki
                    else:
                        r_chk, base_n, new_kv, new_ik, comp_extra = tki
                        deferred_append = False
                    if r_chk == 1:
                        if deferred_append:
                            sel_kv = new_kv[:, :count] if is_linear_win else mx.take(new_kv, win_mx, axis=1)
                            sel_ik = new_ik[:, :count] if is_linear_win else mx.take(new_ik, win_mx, axis=1)
                            item[2] = growth.append_inplace(item, 2, sel_kv, base_n)
                            item[3] = growth.append_inplace(item, 3, sel_ik, base_n)
                            if commit_arrays is not None:
                                commit_arrays.append(item[2])
                                commit_arrays.append(item[3])
                        elif is_linear_win:
                            growth.truncate(item, 2, base_n + count)
                            growth.truncate(item, 3, base_n + count)
                        else:
                            growth.truncate(item, 2, base_n)
                            growth.truncate(item, 3, base_n)
                            sel_kv = mx.take(new_kv, win_mx, axis=1)
                            sel_ik = mx.take(new_ik, win_mx, axis=1)
                            item[2] = growth.append(item, 2, item[2], sel_kv, base_n)
                            item[3] = growth.append(item, 3, item[3], sel_ik, base_n)
                            if commit_arrays is not None:
                                commit_arrays.append(item[2])
                                commit_arrays.append(item[3])
                    else:
                        kv_new, gate_new, old_kv4, old_gate5, odd_slot = comp_extra
                        win_slots = [odd_slot[int(u)] for u in win_nodes if int(u) in odd_slot]
                        if deferred_append:
                            if win_slots:
                                if len(win_slots) == 1:
                                    s0 = win_slots[0]
                                    sel_kv = new_kv[:, s0 : s0 + 1]
                                    sel_ik = new_ik[:, s0 : s0 + 1]
                                elif all(win_slots[j] == j for j in range(len(win_slots))):
                                    sel_kv = new_kv[:, : len(win_slots)]
                                    sel_ik = new_ik[:, : len(win_slots)]
                                else:
                                    ws_key = tuple(win_slots)
                                    s_mx = _s_mx_cache.get(ws_key)
                                    if s_mx is None:
                                        s_mx = mx.array(win_slots, dtype=mx.int32)
                                        _s_mx_cache[ws_key] = s_mx
                                    sel_kv = mx.take(new_kv, s_mx, axis=1)
                                    sel_ik = mx.take(new_ik, s_mx, axis=1)
                                item[2] = growth.append_inplace(item, 2, sel_kv, base_n)
                                item[3] = growth.append_inplace(item, 3, sel_ik, base_n)
                                if commit_arrays is not None:
                                    commit_arrays.append(item[2])
                                    commit_arrays.append(item[3])
                        elif win_slots and all(win_slots[j] == j for j in range(len(win_slots))):
                            growth.truncate(item, 2, base_n + len(win_slots))
                            growth.truncate(item, 3, base_n + len(win_slots))
                        else:
                            growth.truncate(item, 2, base_n)
                            growth.truncate(item, 3, base_n)
                            if win_slots:
                                if len(win_slots) == 1:
                                    s0 = win_slots[0]
                                    sel_kv = new_kv[:, s0 : s0 + 1]
                                    sel_ik = new_ik[:, s0 : s0 + 1]
                                else:
                                    ws_key = tuple(win_slots)
                                    s_mx = _s_mx_cache.get(ws_key)
                                    if s_mx is None:
                                        s_mx = mx.array(win_slots, dtype=mx.int32)
                                        _s_mx_cache[ws_key] = s_mx
                                    sel_kv = mx.take(new_kv, s_mx, axis=1)
                                    sel_ik = mx.take(new_ik, s_mx, axis=1)
                                item[2] = growth.append(item, 2, item[2], sel_kv, base_n)
                                item[3] = growth.append(item, 3, item[3], sel_ik, base_n)
                                if commit_arrays is not None:
                                    commit_arrays.append(item[2])
                                    commit_arrays.append(item[3])
                        rem_end = end % r_chk
                        if rem_end > 0:
                            if is_linear_win:
                                item[4] = kv_new[:, count - rem_end : count]
                                item[5] = gate_new[:, count - rem_end : count]
                            elif rem_end == 1:
                                u_last = int(win_nodes[-1])
                                item[4] = kv_new[:, u_last : u_last + 1]
                                item[5] = gate_new[:, u_last : u_last + 1]
                            else:
                                t_mx = _t_mx_cache.get(rem_end)
                                if t_mx is None:
                                    t_mx = mx.array(win_nodes[-rem_end:], dtype=mx.int32)
                                    _t_mx_cache[rem_end] = t_mx
                                item[4] = mx.take(kv_new, t_mx, axis=1)
                                item[5] = mx.take(gate_new, t_mx, axis=1)
                                if commit_arrays is not None:
                                    commit_arrays.append(item[4])
                                    commit_arrays.append(item[5])
                        else:
                            item[4] = kv_new[:, :0]
                            item[5] = gate_new[:, :0]

                if has_set_off:
                    item.set_offset(end, end_mx)
                else:
                    item[0] = end_mx
                if i == 0 and history is not None:
                    h_arr = mx.array(history, mx.int64)
                    item[6] = h_arr
                    item._engram_hist_np = history
                    item._engram_hist_ref = h_arr
                    if commit_arrays is not None:
                        commit_arrays.append(h_arr)
                if padding is not None or lengths is not None:
                    item.left_padding, item.lengths = padding, lengths
                    item.advance(count)
                elif item.left_padding is not None or item.lengths is not None:
                    item.left_padding = None
                    item.lengths = None

        _raw_coalesce = _os.environ.get("OMLX_V41_COALESCE_ROLLBACK")
        _coalesce = (
            True
            if _raw_coalesce is None
            else _raw_coalesce.strip().lower() not in ("", "0", "false", "no", "off")
        )
        if not defer_eval:
            if _coalesce and not _prof:
                if commit_arrays:
                    mx.async_eval(commit_arrays)
            else:
                mx.eval([item.state for rc in row_caches for item in rc])
        if _prof:
            _opt210.record_rollback_profile((_time.perf_counter() - _rb_t0) * 1000.0)
        return True

    def __call__(
        self, input_ids, cache=None, inputs_embeds=None, token_types=None, **kwargs
    ):
        from ..mlx_lm_mtp.deepseek_v4_dspark import capture_prompt

        cache = self.make_cache() if cache is None else cache
        return_hidden = bool(kwargs.pop("return_hidden", False))
        target_verify = kwargs.pop("target_verify", False)
        n_confirmed = kwargs.pop("n_confirmed", 0)
        tree_parents = kwargs.pop("tree_parents", None)
        tree_depths = kwargs.pop("tree_depths", None)
        verify = bool(target_verify or n_confirmed)
        verify_only = getattr(self, "_omlx_mtp_verify_only", False)
        active = getattr(self, "_omlx_dspark_decode_enabled", False) and not verify_only
        capture_dspark = kwargs.pop("return_dspark_hidden", False)
        # An external block drafter captures through the Lightning MTP
        # contract, which names its layers per call.
        capture_layer_ids = kwargs.pop("capture_layer_ids", None)
        # A verify-only rank may not hold the target layers the taps come from.
        capture = (
            return_hidden or bool(capture_dspark) or bool(capture_layer_ids)
        ) and not verify_only
        drafter = getattr(self, "_omlx_drafter", None)
        scope = getattr(drafter, "scope_uids", None)
        observe = bool(
            drafter is not None
            and not verify_only
            and not capture
            and not verify
            and scope
            and inputs_embeds is None
            and input_ids.ndim == 2
            and tuple(input_ids.shape) == (len(scope), 1)
        )
        decoder_ced_capture = bool(
            kwargs.get("_ced_prefill", False)
            and self._config.ced_prefill
            and capture_layer_ids
            and not return_hidden
            and not capture_dspark
            and not verify
            and min(int(i) for i in capture_layer_ids) > self._config.n_layers // 2
        )
        if kwargs.get("_ced_prefill", False) and self._config.ced_prefill:
            if input_ids.shape[0] != 1 and self._stage()[0][1]._tensor_group is None:
                raise ValueError("CED scheduler prefill requires one request row")
            if verify or (capture and not decoder_ced_capture):
                raise ValueError("CED prefill cannot supply full hidden/verify states")
        prime = (
            active
            and not self.dspark_dfly2_active
            and drafter is None
            and not capture
            and not verify
            and input_ids.shape[0] == 1
        )
        verify_states = None
        rows = input_ids.shape[0]
        native_m41_verify = bool(
            self._native_m41_loaded() is not None and self.pipeline_size == 1
        )
        if verify:
            if inputs_embeds is not None:
                raise ValueError("DSpark verification requires text decode rows")
            if not native_m41_verify:
                if rows == 1:
                    before = cache[0].size()
                    snapshots = [(list(c.cache), c.left_padding, c.lengths) for c in cache]
                    verify_states = [{} for _ in cache]
                else:
                    # Several requests' blocks in one forward: each row keeps the rollback
                    # record its own verify forward would leave (see mtp_verify_rows).
                    row_caches = [[c.extract(r) for c in cache] for r in range(rows)]
                    before = [rc[0].size() for rc in row_caches]
                    snapshots = [
                        [(list(c.cache), c.left_padding, c.lengths) for c in rc]
                        for rc in row_caches
                    ]
                    verify_states = [[{} for _ in cache] for _ in range(rows)]
        native_save_verify = bool(
            native_m41_verify and verify and int(input_ids.shape[1]) > 1
        )
        forward_kwargs = dict(kwargs)
        if capture_layer_ids is not None and native_m41_verify:
            forward_kwargs["capture_layer_ids"] = list(capture_layer_ids)
        if native_save_verify:
            forward_kwargs["_native_save_verify_state"] = True
        result = self._forward(
            input_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            token_types=token_types,
            return_dspark_hidden=capture or prime or observe,
            mtp_verify_states=verify_states,
            _dspark_prime=prime or decoder_ced_capture,
            _tree_parents=tree_parents,
            _tree_depths=tree_depths,
            **forward_kwargs,
        )
        if verify and not native_m41_verify:
            if rows == 1:
                c0_rows = getattr(cache[0], "_rows", None)
                c0_r0 = c0_rows[0] if (c0_rows is not None and len(c0_rows) == 1) else None
                ec = getattr(c0_r0, "_verify_engram_ctx", None) if c0_r0 is not None else None
                if ec is not None:
                    c0_r0._verify_engram_ctx = None
                else:
                    ec = getattr(cache[0], "_verify_engram_ctx", None)
                    if ec is not None:
                        cache[0]._verify_engram_ctx = None
                if ec is not None and verify_states:
                    verify_states[0]["_engram_ctx"] = ec
                if tree_parents is not None:
                    cache[0]._mtp_tree_stash = (input_ids, snapshots, before, verify_states)
                else:
                    cache[0]._mtp_draft_stash = (input_ids, snapshots, before, verify_states)
            else:
                c0_rows = getattr(cache[0], "_rows", None)
                if c0_rows is not None and len(c0_rows) == rows:
                    for r in range(rows):
                        ec = getattr(c0_rows[r], "_verify_engram_ctx", None)
                        if ec is not None:
                            c0_rows[r]._verify_engram_ctx = None
                            if verify_states[r]:
                                verify_states[r][0]["_engram_ctx"] = ec
                cache[0]._mtp_row_stashes = [
                    (input_ids[r : r + 1], snapshots[r], before[r], verify_states[r])
                    for r in range(rows)
                ]
        if observe:
            logits, hidden = result
            if hidden is not None:
                n_taps = len(drafter.target_layer_ids)
                if n_taps > 0 and int(hidden.shape[-1]) % n_taps == 0:
                    tap_width = int(hidden.shape[-1]) // n_taps
                    drafter.observe(
                        scope,
                        [
                            hidden[..., t * tap_width : (t + 1) * tap_width]
                            for t in range(n_taps)
                        ],
                    )
                else:
                    drafter.observe(scope, hidden)
            return logits
        if prime:
            logits, hidden = result
            # The draft ring retains one window; reset across omitted spans
            # using the existing absolute-position prompt-capture contract.
            # A chunk that skipped its decoder layers returns no hidden. The
            # rows may start before input_ids when a skipped window was replayed;
            # the capture only reads their count.
            if hidden is not None:
                capture_prompt(self, hidden[..., 0], hidden, cache)
            return logits
        if capture_layer_ids and capture:
            return _layer_capture_output(
                result, capture_layer_ids, self._capture_targets()
            )
        if capture_layer_ids:
            # A verify-only rank (no draft head, so no drafter) cannot serve the
            # Lightning MTP capture contract; say so instead of returning the
            # plain tuple, which the caller would reject with a shape error.
            raise ValueError(
                "DeepSeek-V4.1 verify-only rank cannot serve capture_layer_ids"
            )
        if verify_only and return_hidden:
            return result, None
        return result

    def mtp_native_speculative_cycle(
        self,
        row_caches,
        anchor_tokens,
        *,
        req_ids=None,
        tenant_ids=None,
        prompt_tokens_list=None,
        recent_tails=None,
        prev_drafts=None,
        prev_tree_plans=None,
        prev_draft_confs=None,
        prev_draft_ids=None,
        prev_draft_probs=None,
        temperatures=None,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        min_tokens_to_keep: int = 1,
        eos_token_id: int = -1,
        k_max: int = 5,
        max_k_per_req=None,
        grammar_processors=None,
        canonical_bpe_drafts=None,
    ) -> dict:
        """Option 3B v3 (S1-C1 / O3B-P1..P5): Live production speculative cycle coordinator!

        Drives `eng.get_spec_scheduler()` (`SASAMSpinPool` + `AdaptiveSpecController`
        Temp-Split Platt + 2-cycle `K=0` + Tier 2 2D KKT + `TreeSpark` 3-tier policy)
        and routes live serving batches to:
          1. `eng.step_speculative_verify_and_draft(...)` (Strict 1-CB single-event linear
             verify + reject + commit + `dspark_append_context` + `main_proj + mtp.{0,1,2}` +
             draft head + Q8 MarkovHead) for linear chains (`T=0` & `T>0`),
          2. `eng.step_treespark_verify_and_commit(...)` (transactional `step_verify_tree_batch` +
             host C++20 FP64 `Tree HSD` + `commit_verify_accepted` + `dspark_append_context`) +
             `NativeDsparkMetal41Drafter.propose(...)` for branching `TreeSpark` (`B=1..4, 24`)
             & zero-extra-row `Fixed-M (N=6)` swap (`B=8, 12, 16, 32`), and
          3. `K=0` / `SA+SAM` bypass with unconditional `dspark_append_context(...)`!
        """
        import time as _time

        eng = self._native_m41_loaded()
        if eng is None or not eng.dspark_has_native_mtp():
            raise RuntimeError("mtp_native_speculative_cycle requires loaded native Metal 4.1 DSpark MTP")

        b_n = len(row_caches)
        if b_n == 0:
            return {
                "mode": "empty",
                "emitted_tokens": [],
                "next_drafts": [],
                "next_tree_plans": [],
                "next_draft_confs": [],
                "next_draft_ids": [],
                "next_draft_probs": [],
                "accepted_counts": [],
                "step_ms": 0.0,
            }

        t0 = _time.perf_counter()
        sched = eng.get_spec_scheduler()
        drafter = eng.get_native_drafter()

        slots = [eng._resolve_cache_slots(rc, 1)[0][0] for rc in row_caches]
        starts = [max(0, eng.get_slot_pos(s) + 1) for s in slots]
        temps = (
            [float(t) for t in temperatures]
            if temperatures is not None
            else [0.0] * b_n
        )
        eff_temp = max(temps) if temps else 0.0
        is_stochastic = bool(eff_temp > 0.0)
        eff_top_p = float(top_p) if top_p is not None else 1.0
        eff_top_k = max(0, int(top_k or 0))
        eff_min_p = max(0.0, float(min_p or 0.0))
        eff_min_keep = max(1, int(min_tokens_to_keep or 1))
        anchors = [int(a) for a in anchor_tokens]

        if prompt_tokens_list is not None:
            for i, (s, ptoks) in enumerate(zip(slots, prompt_tokens_list)):
                if ptoks:
                    if tenant_ids is not None and i < len(tenant_ids) and str(tenant_ids[i] or "").strip():
                        tid = str(tenant_ids[i]).strip()
                    elif req_ids is not None and i < len(req_ids) and str(req_ids[i] or "").strip():
                        # NP-9 zero cross-tenant leakage: isolate per request ID when no tenant_id provided
                        # (NEVER pool unrelated requests under a shared "default" tenant!)
                        tid = f"req:{req_ids[i]}"
                    else:
                        tid = f"slot:{int(s)}"
                    sched.register_slot(s, tid, ptoks)
                elif hasattr(sched, "ensure_slot_alpha"):
                    sched.ensure_slot_alpha(s)
        elif hasattr(sched, "ensure_slot_alpha"):
            for s in slots:
                sched.ensure_slot_alpha(s)

        # Consult NP-8 Renewal-Reward Dinkelbach + HierPlatt + 40-cell 2D-RLS SpecBatchScheduler.
        # Pass full multi-depth `per_req_raw_confs` directly (removing 90/10 scalar EMA dilution)
        # along with `ctx_len` for 40-cell 2D-RLS bin lookup!
        confs_in = (
            [list(c) for c in prev_draft_confs]
            if prev_draft_confs is not None
            else [[0.85] * k_max for _ in range(b_n)]
        )
        tails_in = (
            [[int(x) for x in row] for row in recent_tails]
            if recent_tails is not None
            else [[a] for a in anchors]
        )
        max_ctx_len = max((int(st) for st in starts), default=0)
        plan_kwargs: dict[str, Any] = dict(
            per_req_raw_confs=confs_in,
            new_tokens=[[a] for a in anchors],
            tails=tails_in,
            is_stochastic=is_stochastic,
        )
        if hasattr(sched, "effective_alphas_for_slots"):
            plan_kwargs["alphas"] = sched.effective_alphas_for_slots(
                slots,
                confs_in,
                is_stochastic=is_stochastic,
            )
        try:
            plan = sched.plan_decode_step(
                slots,
                ctx_len=max_ctx_len,
                temperature=eff_temp,
                top_k=eff_top_k,
                has_sampling_filters=bool(
                    is_stochastic
                    and ((0.0 < eff_top_p < 1.0) or (eff_top_k > 0) or (0.0 < eff_min_p <= 1.0))
                ),
                **plan_kwargs,
            )
        except TypeError:
            plan = sched.plan_decode_step(
                slots,
                per_req_raw_confs=confs_in,
                new_tokens=[[a] for a in anchors],
                tails=tails_in,
                is_stochastic=is_stochastic,
            )
        except TypeError:
            plan = sched.plan_decode_step(slots, **plan_kwargs)

        # Determine whether this batch has an active branching tree plan to verify.
        # Audit #3 [HIGH] FIX: TreeSpark branching (`step_treespark_verify_and_commit` +
        # `drafter.propose`) does not run `p9_filter_logits_row`; gate branching off when
        # stochastic sampling filters (`top_p < 1` / `top_k > 0` / `min_p > 0`) are active
        # so filtered T>0 requests stay 100% lossless on Path 1 (`step_speculative_verify_and_draft`)!
        has_sampling_filters = bool(
            is_stochastic
            and ((0.0 < eff_top_p < 1.0) or (eff_top_k > 0) or (0.0 < eff_min_p <= 1.0))
        )
        has_active_grammar = bool(
            grammar_processors is not None
            and any(gp is not None and not getattr(gp, "is_terminated", False) for gp in grammar_processors)
        )
        has_branching_tree = False
        if (
            not has_sampling_filters
            and not has_active_grammar
            and prev_tree_plans is not None
            and len(prev_tree_plans) == b_n
        ):
            for tp in prev_tree_plans:
                if tp is not None and len(tp) >= 2:
                    pars = tp[1]
                    if any(int(pars[u]) != u - 1 for u in range(1, len(pars))):
                        has_branching_tree = True
                        break

        emitted_tokens: list[list[int]] = []
        accepted_counts: list[int] = []
        next_drafts: list[list[int]] = []
        next_tree_plans: list[Any] = []
        next_draft_confs: list[list[float]] = []
        next_draft_ids: list[Any] = []
        next_draft_probs: list[Any] = []
        verified_k_used: list[int] = [0] * b_n
        verified_mode_a: list[bool] = [False] * b_n
        gpu_ms_obs = 0.0
        verified_grammar_forced: list[bool] = [False] * b_n
        mode_used = "linear_1cb"
        # NP-9 + NP-3: Decouple neural DSpark draft cap (kDraftMaxNeural=5) from 64u readout/verify width (M <= 512)!
        eff_k_max = min(int(k_max), int(drafter.max_draft_len))
        eff_verify_k_cap = min(63 if b_n <= 4 else 11, max(0, (512 // max(1, b_n)) - 1))

        if has_branching_tree:
            # Path 2: Branching TreeSpark / Fixed-M swap via step_treespark_verify_and_commit!
            mode_used = "treespark_branching"
            tree_toks: list[list[int]] = []
            tree_pars: list[list[int]] = []
            tree_is_spine: list[list[int]] = []
            # NP-9 (RT1-D5-11) + UP5-P0b: Preserve is_spine_first and fail closed on missing stochastic is_graft_det!
            tree_is_graft: list[list[int]] = []
            for b_idx, tp in enumerate(prev_tree_plans):
                if tp is None:
                    # Mixed batch: synthesize linear chain for non-branching row
                    pd_i = [int(t) for t in prev_drafts[b_idx]] if b_idx < len(prev_drafts) and prev_drafts[b_idx] else []
                    toks_i = [int(anchors[b_idx])] + pd_i
                    pars_i = [-1] + list(range(len(pd_i)))
                    tree_toks.append(toks_i)
                    tree_pars.append(pars_i)
                    tree_is_spine.append([1] * len(toks_i))
                    tree_is_graft.append([0] * len(toks_i))
                    continue
                if hasattr(tp, "token_ids") and hasattr(tp, "parents"):
                    toks_i = [int(t) for t in tp.token_ids]
                    pars_i = [int(p) for p in tp.parents]
                    sf_raw = getattr(tp, "is_spine_first", None)
                    gd_raw = getattr(tp, "is_graft_det", None)
                else:
                    toks_i = [int(t) for t in tp[0]]
                    pars_i = [int(p) for p in tp[1]]
                    sf_raw = tp[2] if len(tp) >= 3 else None
                    gd_raw = tp[3] if len(tp) >= 4 else None
                n_i = len(toks_i)
                if sf_raw is not None and len(sf_raw) == n_i:
                    sf_i = [1 if bool(x) else 0 for x in sf_raw]
                else:
                    first_child_i: dict[int, int] = {}
                    sf_i = []
                    for u_i in range(n_i):
                        if u_i == 0:
                            sf_i.append(1)
                        else:
                            p_i = pars_i[u_i]
                            if p_i >= 0 and p_i not in first_child_i:
                                first_child_i[p_i] = u_i
                                sf_i.append(1)
                            else:
                                sf_i.append(0)
                if gd_raw is not None:
                    if len(gd_raw) != n_i:
                        raise ValueError(
                            f"mtp_native_speculative_cycle: prev_tree_plans[{b_idx}] is_graft_det length mismatch"
                        )
                    gd_i = [1 if bool(x) else 0 for x in gd_raw]
                elif is_stochastic:
                    raise ValueError(
                        f"mtp_native_speculative_cycle(temperature > 0): prev_tree_plans[{b_idx}] missing "
                        "non-optional is_graft_det (refusing silent [0]*n_b default — prevents E8 L1=0.7000!)"
                    )
                else:
                    # UP5-P0b fail-closed: non-primary nodes default to deterministic graft (1)
                    gd_i = [0 if (u_i == 0 or sf_i[u_i] != 0) else 1 for u_i in range(n_i)]
                tree_toks.append(toks_i)
                tree_pars.append(pars_i)
                tree_is_spine.append(sf_i)
                tree_is_graft.append(gd_i)
            ts_res = eng.step_treespark_verify_and_commit(
                slots,
                tree_toks,
                tree_pars,
                seq_start_pos=starts,
                temperature=eff_temp,
                is_spine_first=tree_is_spine,
                is_graft_det=tree_is_graft,
                draft_ids=prev_draft_ids if is_stochastic else None,
                draft_probs=prev_draft_probs if is_stochastic else None,
                capture_layer_ids=self._native_capture_targets(),
                update_dspark_ring=True,
            )
            emitted_tokens = [list(map(int, row)) for row in ts_res["emitted_tokens"]]
            accepted_counts = [int(c) for c in ts_res["accepted_counts"]]
            verified_k_used = [max(0, len(t) - 1) for t in tree_toks]
            verified_mode_a = [False] * b_n

            # Sync MLX shadow cache offsets to committed positions
            has_set_off = hasattr(row_caches[0][0], "set_offset")
            for i, (rc, acc_c) in enumerate(zip(row_caches, accepted_counts)):
                end = int(starts[i]) + acc_c
                end_mx = mx.array([end], mx.int32)
                for item in rc:
                    if has_set_off:
                        item.set_offset(end, end_mx)
                    else:
                        item[0] = end_mx

            # Propose next draft block using NativeDsparkMetal41Drafter (using planned K_i)
            k_per_req = [max(0, int(r_i) - 1) for r_i in plan.r_per_req]
            if max_k_per_req is not None:
                k_per_req = [
                    min(k_per_req[i], max(0, int(max_k_per_req[i])))
                    for i in range(b_n)
                ]
            k_next = min(eff_k_max, max(k_per_req, default=0))
            last_emitted = [row[-1] if row else anchors[i] for i, row in enumerate(emitted_tokens)]
            if k_next > 0:
                # A-H1: append_context=False prevents double-appending to DSparkContextCache(128)
                # since step_treespark_verify_and_commit already appended accepted target hidden states!
                prop = drafter.propose(
                    last_emitted,
                    ts_res.get("last_accepted_hidden_u16"),
                    slots,
                    draft_length=k_next,
                    draft_lengths=k_per_req,
                    temperature=eff_temp,
                    batch_size=b_n,
                    append_context=False,
                )
                prop_toks = np.asarray(prop.tokens).reshape(b_n, -1)
                # A-M2 + NP-8 (SD-01): Convert full multi-depth conf_logits [B, K] to sigmoid probs!
                raw_cl = prop.confidences
                cl_arr = (
                    np.asarray(raw_cl, dtype=np.float64)
                    if raw_cl is not None and np.asarray(raw_cl).size > 0
                    else None
                )
                for i in range(b_n):
                    ki = min(k_per_req[i], int(prop_toks.shape[1]))
                    toks_i = [int(x) for x in prop_toks[i, :ki].tolist()]
                    next_drafts.append(toks_i)
                    if cl_arr is not None and cl_arr.ndim == 2 and i < cl_arr.shape[0]:
                        c_list = [
                            float(1.0 / (1.0 + np.exp(-np.clip(float(v), -20.0, 20.0))))
                            if math.isfinite(float(v))
                            else 0.70
                            for v in cl_arr[i, : len(toks_i)].tolist()
                        ]
                        while len(c_list) < len(toks_i):
                            c_list.append(c_list[-1] if c_list else 0.85)
                        next_draft_confs.append(c_list)
                    elif cl_arr is not None and cl_arr.ndim == 1 and i < cl_arr.size:
                        vf = float(cl_arr[i])
                        c_prob = (
                            float(1.0 / (1.0 + np.exp(-np.clip(vf, -20.0, 20.0))))
                            if math.isfinite(vf)
                            else 0.70
                        )
                        next_draft_confs.append([c_prob] * len(toks_i))
                    else:
                        next_draft_confs.append([0.85] * len(toks_i))
                    # UP2-P11 G1 FIX (Path 2): Populate next_tree_plans when branching is active
                    tp_p2: Any = None
                    if (
                        not has_sampling_filters
                        and not has_active_grammar
                        and not is_stochastic
                        and i < len(plan.treespark_decisions)
                        and len(toks_i) >= 3
                    ):
                        alt_p2 = getattr(prop, "alt_root_tokens", None)
                        ts_dec2 = plan.treespark_decisions[i]
                        if (
                            ts_dec2.mode in ("fixed_m_swap", "adaptive_expand")
                            and ts_dec2.swap_tail_for_branch
                            and alt_p2 is not None
                            and i < len(alt_p2)
                            and alt_p2[i] is not None
                        ):
                            from omlx.patches.mlx_lm_mtp import pctree as _pctree

                            spine2 = [int(last_emitted[i])] + [int(t) for t in toks_i]
                            if int(alt_p2[i]) >= 0 and int(alt_p2[i]) != spine2[1]:
                                tplan2 = _pctree.build_fixed_m_swap_plan(
                                    spine2, int(alt_p2[i]), is_stochastic=False, swap=True
                                )
                                tp_p2 = (list(tplan2.token_ids), list(tplan2.parents))
                    next_tree_plans.append(tp_p2)
                    next_draft_ids.append(None)
                    next_draft_probs.append(None)
                # Track exact-match per-slot stochastic cache signature (paired with C++ dspark_prev_draft_by_slot!)
                # drafter.propose runs unfiltered T>0 softmax, so ONLY stamp unfiltered (1.0, 0, 0.0, 1)!
                _sig_p2 = (
                    tuple(slots),
                    float(eff_temp),
                    1.0,
                    0,
                    0.0,
                    1,
                    int(k_next),
                    bool(is_stochastic),
                )
                if hasattr(eng, "_set_stoch_cache_sig"):
                    eng._set_stoch_cache_sig(slots, _sig_p2)
                else:
                    setattr(eng, "_v41_stoch_cache_sig", _sig_p2)
            else:
                if hasattr(eng, "_clear_stoch_cache_sig"):
                    eng._clear_stoch_cache_sig()
                else:
                    setattr(eng, "_v41_stoch_cache_sig", None)
                for i in range(b_n):
                    next_drafts.append([])
                    # Bug #1b: Decay last known confidence gently toward 0.70 rather than clobbering to []
                    raw_c_row = confs_in[i] if i < len(confs_in) and confs_in[i] else [0.70]
                    fin_c_row = [float(v) for v in raw_c_row if math.isfinite(float(v))]
                    prev_mean = (
                        float(sum(fin_c_row) / len(fin_c_row)) if fin_c_row else 0.70
                    )
                    next_draft_confs.append([0.85 * prev_mean + 0.15 * 0.70])
                    tp_gram: Any = None
                    next_tree_plans.append(tp_gram)
                    next_draft_ids.append(None)
                    next_draft_probs.append(None)
        else:
            # Path 1 & 3: Linear chain Strict 1-CB (`step_speculative_verify_and_draft`)
            # with per-request K=0 / SA+SAM bypass!
            k_per_req = [max(0, int(r_i) - 1) for r_i in plan.r_per_req]
            if max_k_per_req is not None:
                k_per_req = [
                    min(k_per_req[i], max(0, int(max_k_per_req[i])))
                    for i in range(b_n)
                ]
            # Verify already-drafted `prev_drafts[i]` bounded ONLY by remaining `max_tokens` budget
            # and `eff_k_max` (NEVER clipped to the *next* step's `k_per_req[i]`, which caused
            # `T>0` stochastic signature mismatch & ping-pong `R=1` seed thrashing whenever `K` shifted!).
            # `k_per_req[i]` is strictly for (a) Mode A SA+SAM candidates when `prev_drafts[i]` is
            # empty, and (b) sizing `k_next` for the *next* draft cycle.
            cands_per_req: list[list[int]] = []
            sam_used_flags: list[bool] = [False] * b_n
            gram_forced_flags: list[bool] = [False] * b_n
            for i in range(b_n):
                rem_lim = min(
                    eff_verify_k_cap,
                    max(0, int(max_k_per_req[i])) if max_k_per_req is not None else eff_verify_k_cap,
                )
                ki_lim = min(rem_lim, max(0, int(k_per_req[i])))
                cand: list[int] = []
                gp_i = (
                    grammar_processors[i]
                    if (grammar_processors is not None and i < len(grammar_processors))
                    else None
                )
                if gp_i is not None and not getattr(gp_i, "is_terminated", False) and rem_lim > 0:
                    from .spec_scheduler import extract_grammar_forced_prefix_draft

                    cbpe_i = (
                        canonical_bpe_drafts[i]
                        if (canonical_bpe_drafts is not None and i < len(canonical_bpe_drafts))
                        else getattr(gp_i, "canonical_bpe_tokens", None)
                    )
                    g_toks, _g_flags, _all_l1 = extract_grammar_forced_prefix_draft(
                        gp_i,
                        canonical_bpe_tokens=cbpe_i,
                        max_tokens=min(rem_lim, 16),
                    )
                    if g_toks:
                        cand = g_toks
                        gram_forced_flags[i] = True
                if not cand and prev_drafts is not None and i < len(prev_drafts) and prev_drafts[i]:
                    if rem_lim > 0:
                        cand = [int(x) for x in prev_drafts[i][:rem_lim]]
                elif not cand and ki_lim > 0 and plan.mode_a_flags[i] and plan.mode_a_draft_tokens[i]:
                    cand = [int(x) for x in plan.mode_a_draft_tokens[i][:ki_lim]]
                    sam_used_flags[i] = True
                cands_per_req.append(cand)

            # Enforce M = sum(1 + len(c)) <= 512 (NP-3 lifted kVerifyCaptureCapM to 512)
            total_m = sum(1 + len(c) for c in cands_per_req)
            while total_m > 512:
                longest_idx = max(range(b_n), key=lambda idx: len(cands_per_req[idx]))
                if not cands_per_req[longest_idx]:
                    break
                cands_per_req[longest_idx].pop()
                total_m -= 1

            # NP-9 Item 2: Route T>0 deterministic is_graft_det=1 grammar/canonical-BPE drafts
            # through exact Tree HSD verification WITHOUT discarding them or wasting neural SZ12 steps!
            cand_k_max = max((len(c) for c in cands_per_req), default=0)
            route_grammar_tree_hsd = bool(is_stochastic and cand_k_max > 0 and any(gram_forced_flags))
            blocks_per_req: list[list[int]] = []
            if route_grammar_tree_hsd:
                # NP-9 Round-2 Audit #1 [P0]: Only grammar-forced rows carry deterministic
                # is_graft_det=1 drafts without Q_draft. Trim non-grammar rows (stochastic neural
                # prev_drafts / Mode A SAM drafts) to [anchor] so they are NEVER mislabeled as
                # is_graft_det=1 with draft_ids=None (which would corrupt Tree HSD L1!).
                for i in range(b_n):
                    if not gram_forced_flags[i]:
                        cands_per_req[i] = []
                        sam_used_flags[i] = False
                blocks_per_req = [[anchors[i]] + cands_per_req[i] for i in range(b_n)]
                tree_pars = [[-1] + list(range(len(blk) - 1)) for blk in blocks_per_req]
                tree_sf = [[1] * len(blk) for blk in blocks_per_req]
                tree_gd = [[0] + [1] * len(cands_per_req[i]) for i in range(b_n)]
                gram_bm_arr = None
                gram_row_act = None
                if has_active_grammar:
                    from .spec_scheduler import build_speculative_grammar_bitmask_rows

                    gram_bm_arr, gram_row_act = build_speculative_grammar_bitmask_rows(
                        grammar_processors,
                        blocks_per_req,
                    )
                ts_kwargs: dict[str, Any] = dict(
                    seq_start_pos=starts,
                    temperature=eff_temp,
                    is_spine_first=tree_sf,
                    is_graft_det=tree_gd,
                    draft_ids=None,
                    draft_probs=None,
                    capture_layer_ids=self._native_capture_targets(),
                    update_dspark_ring=True,
                )
                if has_active_grammar:
                    ts_kwargs["grammar_bitmask"] = gram_bm_arr
                    ts_kwargs["grammar_row_active"] = gram_row_act
                if has_sampling_filters:
                    ts_kwargs["top_p"] = eff_top_p
                    ts_kwargs["top_k"] = eff_top_k
                    ts_kwargs["min_p"] = eff_min_p
                    ts_kwargs["min_tokens_to_keep"] = eff_min_keep
                ts_res = eng.step_treespark_verify_and_commit(
                    slots,
                    blocks_per_req,
                    tree_pars,
                    **ts_kwargs,
                )
                mode_used = "grammar_tree_hsd"
                emitted_tokens = [list(map(int, row)) for row in ts_res["emitted_tokens"]]
                accepted_counts = [int(c) for c in ts_res["accepted_counts"]]
                verified_k_used = [len(c) for c in cands_per_req]
                verified_mode_a = list(sam_used_flags)
                verified_grammar_forced = list(gram_forced_flags)
                if hasattr(eng, "_clear_stoch_cache_sig"):
                    eng._clear_stoch_cache_sig(slots)
                eng._v41_stoch_cache_sig = None
                has_set_off = hasattr(row_caches[0][0], "set_offset")
                for i in range(b_n):
                    end = int(starts[i]) + accepted_counts[i]
                    end_mx = mx.array([end], mx.int32)
                    for item in row_caches[i]:
                        if has_set_off:
                            item.set_offset(end, end_mx)
                        else:
                            item[0] = end_mx
                    next_drafts.append([])
                    raw_c_row = confs_in[i] if i < len(confs_in) and confs_in[i] else [0.70]
                    fin_c_row = [float(v) for v in raw_c_row if math.isfinite(float(v))]
                    prev_mean = float(sum(fin_c_row) / len(fin_c_row)) if fin_c_row else 0.70
                    next_draft_confs.append([0.85 * prev_mean + 0.15 * 0.70])
                    tp_gram: Any = None
                    next_tree_plans.append(tp_gram)
                    next_draft_ids.append(None)
                    next_draft_probs.append(None)
            else:
                # A-C2 + Bug #2 + NP-8 + UP2-P11 G5: Per-slot stochastic cache signature check
                # accepting cand_k_max <= prev_k when slots/temp/filters match!
                prev_stoch_sig = getattr(eng, "_v41_stoch_cache_sig", None)
                if is_stochastic and cand_k_max > 0:
                    want_sig = (
                        tuple(slots),
                        float(eff_temp),
                        float(eff_top_p),
                        int(eff_top_k),
                        float(eff_min_p),
                        int(eff_min_keep),
                        int(cand_k_max),
                        True,
                    )
                    if hasattr(eng, "_match_stoch_cache_sig"):
                        sig_ok = bool(eng._match_stoch_cache_sig(slots, want_sig))
                    else:
                        sig_ok = (
                            isinstance(prev_stoch_sig, tuple)
                            and len(prev_stoch_sig) == 8
                            and prev_stoch_sig[:6] == want_sig[:6]
                            and int(cand_k_max) <= int(prev_stoch_sig[6])
                            and bool(prev_stoch_sig[7]) is True
                        )
                    if not sig_ok:
                        cands_per_req = [[] for _ in range(b_n)]
                        sam_used_flags = [False] * b_n
                        gram_forced_flags = [False] * b_n
                        cand_k_max = 0
                    elif any(sam_used_flags):
                        # D-0070#6: Mixed-batch T>0 clears only Mode A SAM rows, preserving neural siblings.
                        for i in range(b_n):
                            if sam_used_flags[i]:
                                cands_per_req[i] = []
                                sam_used_flags[i] = False
                        cand_k_max = max((len(c) for c in cands_per_req), default=0)

                flat_block: list[int] = []
                blocks_per_req = []
                seq_lens: list[int] = []
                all_k0 = True
                for i in range(b_n):
                    cand = cands_per_req[i]
                    if not cand:
                        block_i = [anchors[i]]
                    else:
                        all_k0 = False
                        block_i = [anchors[i]] + cand
                    blocks_per_req.append(block_i)
                    seq_lens.append(len(block_i))
                    flat_block.extend(block_i)

                # NP-9: Build packed [M, 4040] int32 (16,160 B/row) grammar bitmasks for spare slots 17..19
                gram_bm_arr = None
                gram_row_act = None
                if has_active_grammar:
                    from .spec_scheduler import build_speculative_grammar_bitmask_rows

                    gram_bm_arr, gram_row_act = build_speculative_grammar_bitmask_rows(
                        grammar_processors,
                        blocks_per_req,
                    )

                # A-M3: Only pass sam_bypass=True when ALL rows are Mode A SA+SAM (never starve non-SAM rows!)
                all_sam = bool(b_n > 0 and all(sam_used_flags))
                verified_k_used = [len(c) for c in cands_per_req]
                verified_mode_a = list(sam_used_flags)
                verified_grammar_forced = list(gram_forced_flags)
                k_next = min(eff_k_max, max(k_per_req, default=0))
                if (plan.k0_bypass or all_k0) and k_next == 0:
                    mode_used = "k0_bypass"
                elif all_sam:
                    mode_used = "sam_linear_1cb"
                elif has_active_grammar:
                    mode_used = "grammar_linear_1cb"
                else:
                    mode_used = "linear_1cb"

                # A-C2 + Bug #2 + NP-9: Pass native exact top_p/top_k/min_p/temperature filters & grammar bitmask to GPU!
                step_kwargs: dict[str, Any] = dict(
                    active_slots=slots,
                    draft_tokens=flat_block,
                    seq_lens=seq_lens,
                    seq_start_pos=starts,
                    k_draft=max(0, int(k_next)),
                    temperature=eff_temp,
                    top_p=eff_top_p,
                    top_k=eff_top_k,
                    min_p=eff_min_p,
                    min_tokens_to_keep=eff_min_keep,
                    needs_kernel1b=False,
                    eos_token_id=int(eos_token_id),
                    run_target_verify=True,
                    sam_bypass=all_sam,
                )
                if has_active_grammar:
                    step_kwargs["grammar_active"] = True
                    step_kwargs["grammar_bitmask"] = gram_bm_arr
                    step_kwargs["grammar_row_active"] = gram_row_act
                step_res = eng.step_speculative_verify_and_draft(**step_kwargs)
                # NP-9 (RT1-D5-09): Fail closed on V41CycleReadout 64u overflow or empty grammar mask!
                if bool(step_res.get("overflow", False)):
                    if hasattr(eng, "_clear_stoch_cache_sig"):
                        eng._clear_stoch_cache_sig()
                    eng._v41_stoch_cache_sig = None
                    raise AssertionError(
                        f"NP-9 V41CycleReadout overflow detected! seq_lens={seq_lens}, "
                        f"accepted_counts={step_res.get('accepted_counts')}"
                    )
                if bool(step_res.get("empty_mask", False)):
                    if hasattr(eng, "_clear_stoch_cache_sig"):
                        eng._clear_stoch_cache_sig()
                    eng._v41_stoch_cache_sig = None
                    raise RuntimeError(
                        "NP-9 fail-closed empty grammar mask / non-finite logits detected "
                        "(kP9ReadoutFlagEmptyMask set, kP9InvalidTokenSentinel=-1 emitted; refusing silent BOS 0!)"
                    )
                # Bug #1a + Audit #7 + NP-8 FIX: Subtract estimated draft_q4_ms(B, exec_k_draft) from combined
                # Strict 1-CB gpu_ms before feeding observe_verify_ms (passing batch_size + ctx_len for 40-cell 2D-RLS!).
                gpu_ms_obs = float(step_res.get("gpu_ms", 0.0) or 0.0)
                if gpu_ms_obs > 0.0 and hasattr(sched, "observe_verify_ms"):
                    exec_k_draft = 0 if all_sam else max(0, int(k_next))
                    try:
                        draft_est_ms = float(
                            sched.controller.draft_q4_ms(
                                b_n,
                                exec_k_draft,
                                bool(is_stochastic),
                                bool(has_sampling_filters),
                            )
                        )
                    except TypeError:
                        draft_est_ms = float(sched.controller.draft_q4_ms(b_n, exec_k_draft))
                    verify_only_ms = gpu_ms_obs - draft_est_ms
                    if verify_only_ms > 1.0:
                        try:
                            sched.observe_verify_ms(
                                sum(seq_lens),
                                is_k0=(max(seq_lens, default=1) <= 1),
                                elapsed_ms=verify_only_ms,
                                batch_size=b_n,
                                ctx_len=max_ctx_len,
                            )
                        except TypeError:
                            sched.observe_verify_ms(
                                sum(seq_lens),
                                is_k0=(max(seq_lens, default=1) <= 1),
                                elapsed_ms=verify_only_ms,
                            )
                acc_counts_raw = [int(c) for c in step_res.get("accepted_counts", [1] * b_n)]
                # A-C1: Read REAL C++ `emitted_tokens: list[list[int]]` (NOT nonexistent `bonus_tokens`!)
                emitted_raw = step_res.get("emitted_tokens")
                next_draft_raw = step_res.get("next_draft_tokens", [])
                conf_logits_raw = step_res.get("conf_logits", [])
                alt_root_raw = step_res.get("next_alt_root_tokens")
                next_k = max(0, int(k_next))

                # Update exact-match stochastic cache signature for next T>0 verify cycle (A-C2 + Bug #2)
                if is_stochastic and next_k > 0 and not all_sam:
                    eng._v41_stoch_cache_sig = (
                        tuple(slots),
                        float(eff_temp),
                        float(eff_top_p),
                        int(eff_top_k),
                        float(eff_min_p),
                        int(eff_min_keep),
                        int(next_k),
                        True,
                    )
                if is_stochastic and next_k > 0 and not all_sam:
                    if hasattr(eng, "_set_stoch_cache_sig"):
                        eng._set_stoch_cache_sig(slots, eng._v41_stoch_cache_sig)
                else:
                    if hasattr(eng, "_clear_stoch_cache_sig"):
                        eng._clear_stoch_cache_sig()
                    eng._v41_stoch_cache_sig = None

                row_off = 0
                has_set_off = hasattr(row_caches[0][0], "set_offset")
                is_2d_drafts = bool(
                    isinstance(next_draft_raw, (list, tuple))
                    and next_draft_raw
                    and isinstance(next_draft_raw[0], (list, tuple, np.ndarray))
                )
                for i in range(b_n):
                    r_i = seq_lens[i]
                    acc_i = max(1, min(acc_counts_raw[i], r_i))
                    accepted_counts.append(acc_i)
                    if emitted_raw is not None and i < len(emitted_raw) and emitted_raw[i]:
                        emitted_i = [int(x) for x in emitted_raw[i]]
                    else:
                        # Fallback only if a test mock omitted emitted_tokens
                        bonus_raw = step_res.get("bonus_tokens", anchors)
                        emitted_i = [int(x) for x in flat_block[row_off + 1 : row_off + acc_i]]
                        emitted_i.append(int(bonus_raw[i]))
                    emitted_tokens.append(emitted_i)
                    row_off += r_i

                    end = int(starts[i]) + acc_i
                    end_mx = mx.array([end], mx.int32)
                    for item in row_caches[i]:
                        if has_set_off:
                            item.set_offset(end, end_mx)
                        else:
                            item[0] = end_mx

                    # A-C1: Read 2D next_draft_tokens[i][:ki_req] (with safe 1D fallback for mocks)
                    ki_req = min(k_per_req[i], next_k)
                    if next_k > 0 and ki_req > 0:
                        if is_2d_drafts and i < len(next_draft_raw):
                            nd_i = [int(x) for x in list(next_draft_raw[i])[:ki_req]]
                        elif not is_2d_drafts and len(next_draft_raw) >= (i + 1) * next_k:
                            nd_i = [
                                int(x)
                                for x in next_draft_raw[i * next_k : i * next_k + ki_req]
                            ]
                        else:
                            nd_i = []
                    else:
                        nd_i = []
                    next_drafts.append(nd_i)

                    # A-M2 + Bug #1b: Real sigmoid(conf_logits[i]) when drafting; on K=0 bypass (len(nd_i)==0)
                    # preserve a gently decayed prior instead of clobbering to []!
                    if len(nd_i) == 0:
                        raw_c_row = confs_in[i] if i < len(confs_in) and confs_in[i] else [0.70]
                        fin_c_row = [float(v) for v in raw_c_row if math.isfinite(float(v))]
                        prev_mean = (
                            float(sum(fin_c_row) / len(fin_c_row)) if fin_c_row else 0.70
                        )
                        next_draft_confs.append([0.85 * prev_mean + 0.15 * 0.70])
                    elif conf_logits_raw is not None and i < len(conf_logits_raw):
                        cl_i = conf_logits_raw[i]
                        if isinstance(cl_i, (list, tuple, np.ndarray)):
                            c_list = []
                            for v in list(cl_i)[: len(nd_i)]:
                                vf = float(v)
                                if math.isfinite(vf):
                                    c_list.append(
                                        float(1.0 / (1.0 + np.exp(-np.clip(vf, -20.0, 20.0))))
                                    )
                                else:
                                    c_list.append(0.70)
                            while len(c_list) < len(nd_i):
                                c_list.append(c_list[-1] if c_list else 0.85)
                            next_draft_confs.append(c_list)
                        else:
                            vf = float(cl_i)
                            c_prob = (
                                float(1.0 / (1.0 + np.exp(-np.clip(vf, -20.0, 20.0))))
                                if math.isfinite(vf)
                                else 0.70
                            )
                            next_draft_confs.append([c_prob] * len(nd_i))
                    else:
                        next_draft_confs.append([0.85] * len(nd_i))
                    # D-0070#1: Wire fixed_m_swap / next_alt_root_tokens into Path 1 next_tree_plans
                    tp_p1: Any = None
                    if (
                        not has_sampling_filters
                        and not has_active_grammar
                        and not is_stochastic
                        and i < len(plan.treespark_decisions)
                        and len(nd_i) >= 3
                    ):
                        ts_dec1 = plan.treespark_decisions[i]
                        if (
                            ts_dec1.mode in ("fixed_m_swap", "adaptive_expand")
                            and ts_dec1.swap_tail_for_branch
                            and alt_root_raw is not None
                            and i < len(alt_root_raw)
                            and alt_root_raw[i] is not None
                        ):
                            from omlx.patches.mlx_lm_mtp import pctree as _pctree

                            alt_tok = int(alt_root_raw[i])
                            spine = [int(emitted_i[-1])] + [int(t) for t in nd_i]
                            if alt_tok >= 0 and alt_tok != spine[1]:
                                tplan1 = _pctree.build_fixed_m_swap_plan(
                                    spine, alt_tok, is_stochastic=False, swap=True
                                )
                                tp_p1 = (list(tplan1.token_ids), list(tplan1.parents))
                    next_tree_plans.append(tp_p1)
                    next_draft_ids.append(None)
                    next_draft_probs.append(None)

        # NP-9: Synchronize GrammarMatcher state (accept emitted tokens cleanly; rollback already done pre-verify)
        if has_active_grammar and grammar_processors is not None:
            from .spec_scheduler import sync_grammar_matcher_after_verify

            for i in range(b_n):
                gp_i = grammar_processors[i] if i < len(grammar_processors) else None
                if gp_i is not None and not getattr(gp_i, "is_terminated", False):
                    sync_grammar_matcher_after_verify(gp_i, emitted_tokens[i])

        step_ms = (_time.perf_counter() - t0) * 1000.0
        # NP-8 (RT1-D5-02): Feed realized renewal-reward cycle tokens & duration into Dinkelbach lambda_hat EWMA
        if hasattr(sched, "observe_cycle_reward"):
            cyc_ms = gpu_ms_obs if gpu_ms_obs > 0.5 else step_ms
            sched.observe_cycle_reward(
                float(sum(accepted_counts)),
                cyc_ms,
                batch_size=b_n,
                ctx_len=max_ctx_len,
            )

        # A-M1 + NP-8 (RT1-D5-03): Uncensored conditional feedback ONLY up to first rejection
        # `range(min(acc_draft + 1, k_used, len(raw_c_i)))` with explicit depth index `pos_j`!
        # Also exclude Mode A SA+SAM rows from Platt & acceptance EMA (RT1-D5-13 coherence).
        # A-M1 + NP-9 (RT1-D5-13): Feedback using ACTUAL verified candidates (`verified_k_used`,
        # `verified_mode_a`, `verified_grammar_forced`), STRICTLY excluding BOTH `GRAMMAR_FORCED`
        # and `SA_SAM_WORKSPACE` from `TempSplitOnlinePlatt::update` AND `observe_acceptance_ema`!
        for i, s in enumerate(slots):
            k_used = int(verified_k_used[i])
            acc_draft = max(0, accepted_counts[i] - 1)
            is_mode_a_i = bool(verified_mode_a[i])
            is_gram_forced_i = bool(verified_grammar_forced[i])
            if k_used > 0:
                sched.observe_mode_a_outcome(s, k_used, acc_draft, is_mode_a_i)
                if not is_mode_a_i:
                    if not is_gram_forced_i:
                        if hasattr(sched, "observe_acceptance_ema"):
                            sched.observe_acceptance_ema(s, k_used, acc_draft)
                        if plan.k0_bypass and acc_draft < 2 and hasattr(sched, "observe_k0_bypass_step"):
                            sched.observe_k0_bypass_step(s)
                        raw_c_i = confs_in[i] if i < len(confs_in) else []
                        for pos_j in range(min(acc_draft + 1, k_used, len(raw_c_i))):
                            try:
                                sched.observe_confidence(
                                    float(raw_c_i[pos_j]),
                                    pos_j < acc_draft,
                                    is_stochastic=is_stochastic,
                                    depth=pos_j,
                                )
                            except TypeError:
                                sched.observe_confidence(
                                    float(raw_c_i[pos_j]),
                                    pos_j < acc_draft,
                                    is_stochastic=is_stochastic,
                                )
            elif plan.k0_bypass and hasattr(sched, "observe_k0_bypass_step"):
                sched.observe_k0_bypass_step(s)

        return {
            "mode": mode_used,
            "emitted_tokens": emitted_tokens,
            "next_drafts": next_drafts,
            "next_tree_plans": next_tree_plans,
            "next_draft_confs": next_draft_confs,
            "next_draft_ids": next_draft_ids,
            "next_draft_probs": next_draft_probs,
            "accepted_counts": accepted_counts,
            "step_ms": step_ms,
            "plan": plan,
        }
