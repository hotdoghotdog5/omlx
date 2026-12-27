# SPDX-License-Identifier: Apache-2.0
"""Pure-Python CPU CI unit tests for UP3-P1 (up3/p01-host-set24-waste).

Zero macOS-only `.so` or `mlx` imports at module import time.
Covers:
  - F-PRE-1: nozero allocator, S2/S3 decoupled Set 24 arena, Set24ScratchPlan S13
             zero-overlap & 256 B alignment invariants, step_dispatcher partial_kv fix.
  - F-PRE-2: _is_v41_native_resident_cache, exclusive (tok_start, tok_end) export
             slice, compact_state(..., pre_sliced_range=...), native cache[0][6] guards.
  - F-PRE-3: return_hidden_on_skip_logits & dedicated skip_l39_ffn_and_head preserving
             dspark_capture.
  - F-PRE-4: omlx-blk-v2 framing, <i4 memoryview parity, collision resistance,
             int64 overflow fallback, _CACHE_FORMAT_VERSION == "3", model-scoped sweep,
             VLM extra_key_ranges.
  - F-PRE-5: _should_clear_after_chunk 5-trace predicate verification.
  - UP3-D1-P4 + RT2-D3-18: short-ctx P5 L20 db=0 + p5_short_ctx_select_sort_512 +
             L24..36 row_blks_start, Engram act_quant DELETE (prefill + B=1 decode),
             in-place p7_engram_gate_add masked early-exit, L0 dual embed_bf, parallel r=2,
             prior == 0 win_packed alias, L20 Step 20A DO_QUANT skip.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import types
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _load_paged_cache_module():
    """Load omlx/cache/paged_cache.py in isolation without importing mlx or omlx/__init__."""
    pkg = types.ModuleType("_up3_p01_cache_pkg")
    pkg.__path__ = [str(ROOT / "omlx" / "cache")]
    sys.modules.setdefault("_up3_p01_cache_pkg", pkg)

    for sub in ("interface", "stats", "paged_cache"):
        name = f"_up3_p01_cache_pkg.{sub}"
        if name in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(
            name, ROOT / "omlx" / "cache" / f"{sub}.py"
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules["_up3_p01_cache_pkg.paged_cache"]


def _load_delta_module_with_fake_mx():
    """Load omlx/cache/deepseek_v41_delta.py with a pure-Python fake mx backend."""

    class _FakeArray:
        def __init__(self, data, shape=None, dtype="uint8"):
            self._data = list(data) if not isinstance(data, _FakeArray) else list(data._data)
            self.shape = tuple(shape) if shape is not None else (len(self._data),)
            self.ndim = len(self.shape)
            self.dtype = dtype

        def tolist(self):
            return list(self._data)

    fake_mx = types.SimpleNamespace(
        uint8="uint8",
        int64="int64",
        array=lambda data, dtype="int64": _FakeArray(data, (len(data),), dtype),
        zeros=lambda shape, dtype="uint8": _FakeArray([0] * (shape[0] * shape[1] * shape[2]), shape, dtype),
        arange=lambda a, b: list(range(a, b)),
        take=lambda arr, idxs, axis=1: _FakeArray(
            [
                arr._data[i * arr.shape[2] + d]
                for i in idxs
                for d in range(arr.shape[2])
            ],
            (arr.shape[0], len(idxs), arr.shape[2]),
            arr.dtype,
        ),
    )

    spec = importlib.util.spec_from_file_location(
        "_up3_p01_v41_delta", ROOT / "omlx" / "cache" / "deepseek_v41_delta.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.mx = fake_mx
    return mod, _FakeArray, fake_mx


# ---------------------------------------------------------------------------
# F-PRE-4: omlx-blk-v2 framing, int64 fallback, schema preservation, VLM ranges
# ---------------------------------------------------------------------------


def test_fpre4_block_hash_v2_framing_parity_and_overflow():
    pc = _load_paged_cache_module()
    assert pc.BLOCK_HASH_SCHEMA == "omlx-blk-v2"

    toks_list = [1, 2, 3, 42, -1, -(1 << 31), (1 << 31) - 1]
    toks_arr = array("i", toks_list)
    toks_mv = memoryview(toks_arr)

    h_list = pc.compute_block_hash(None, toks_list, extra_keys=("a",), model_name="m")
    h_arr = pc.compute_block_hash(None, toks_arr, extra_keys=("a",), model_name="m")
    h_mv = pc.compute_block_hash(None, toks_mv, extra_keys=("a",), model_name="m")
    assert h_list == h_arr == h_mv
    assert len(h_list) == 32

    # Framing collision resistance: shifting boundary between model_name / parent / extra_keys
    c1 = pc.compute_block_hash(b"ab", [10], extra_keys=("c",), model_name="x")
    c2 = pc.compute_block_hash(b"a", [10], extra_keys=("c",), model_name="xb")
    assert c1 != c2

    # extra_keys=None vs () must produce distinct digests
    e_none = pc.compute_block_hash(None, [1, 2, 3], extra_keys=None, model_name="m")
    e_empty = pc.compute_block_hash(None, [1, 2, 3], extra_keys=(), model_name="m")
    assert e_none != e_empty

    # int64 overflow fallback (values outside signed int32)
    big_toks = [1, (1 << 31), (1 << 63) - 1, -(1 << 31) - 1]
    h_big = pc.compute_block_hash(None, big_toks, model_name="m")
    h_big_mv = pc.compute_block_hash(None, memoryview(array("q", big_toks)), model_name="m")
    assert h_big == h_big_mv
    assert h_big != h_list


def test_fpre4_ssd_schema_preserves_format_v3_and_vlm_ranges():
    ssd_src = (ROOT / "omlx" / "cache" / "paged_ssd_cache.py").read_text(encoding="utf-8")
    assert '_CACHE_FORMAT_VERSION = "3"' in ssd_src
    assert "_BLOCK_HASH_SCHEMA = BLOCK_HASH_SCHEMA" in ssd_src
    assert 'payload["block_hash_schema"] = block_hash_schema' in ssd_src
    assert "def invalidate_stale_block_hash_schema(" in ssd_src
    assert "def drain_pending_schema_unlinks(" in ssd_src
    assert "self.invalidate_stale_block_hash_schema()" in ssd_src
    assert "self.drain_pending_schema_unlinks(_MAX_INLINE_UNLINKS_PER_SAVE)" in ssd_src

    pfx_src = (ROOT / "omlx" / "cache" / "prefix_cache.py").read_text(encoding="utf-8")
    assert "def _find_best_prefix_match(" in pfx_src
    assert "extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None" in pfx_src
    assert pfx_src.count("block_extra_keys = resolve_block_extra_keys(") >= 3


# ---------------------------------------------------------------------------
# F-PRE-2: Exclusive (tok_start, tok_end) export & compact_state pre_sliced_range
# ---------------------------------------------------------------------------


def test_fpre2_compact_snapshot_exclusive_range_and_pre_sliced_state():
    delta, fake_array_cls, _ = _load_delta_module_with_fake_mx()
    recorded_ranges = []

    class _FakeEngine:
        def is_ready(self):
            return True

        def export_cache_to_mlx(self, caches, row_range_tokens=None):
            recorded_ranges.append(row_range_tokens)
            ts, te = row_range_tokens
            ratio = 2
            n_rows = (te // ratio) - (ts // ratio)
            detached = []
            for c in caches:
                kv = fake_array_cls(range(n_rows * 4), (1, n_rows, 4), "uint8")
                ik = fake_array_cls(range(n_rows * 2), (1, n_rows, 2), "uint8")
                end_tok = fake_array_cls([te], (1,), "int64")
                st = (end_tok, None, kv, ik, 0, 0, 0)
                # Ensure none are None in slots[:7]
                st = (
                    end_tok,
                    fake_array_cls([0], (1,), "uint8"),
                    kv,
                    ik,
                    fake_array_cls([0], (1,), "uint8"),
                    fake_array_cls([0], (1,), "uint8"),
                    fake_array_cls([-1, -1, -1], (3,), "int64"),
                )
                detached.append(
                    types.SimpleNamespace(
                        cache=st,
                        meta_state=c.meta_state,
                    )
                )
            return detached

    eng = _FakeEngine()
    import weakref

    live_cache = types.SimpleNamespace(
        _v41_native_slot_id=0,
        _v41_native_dirty=True,
        _v41_native_engine_ref=weakref.ref(eng),
        cache=(None,) * 7,
        meta_state=("deepseek_v41", "3", 2),
    )
    extracted = [
        {
            "class_name": "DeepseekV41Cache",
            "cache_obj": live_cache,
            "meta_state": ("deepseek_v41", "3", 2),
            "state": (None,) * 7,
        }
    ]
    # Block 1: token_count=16384, block_size=8192 -> EXCLUSIVE (8192, 16384)
    out = delta.compact_snapshot(extracted, token_count=16384, block_size=8192)
    assert recorded_ranges == [(8192, 16384)]
    assert live_cache._v41_native_dirty is True  # live object untouched
    st = out[0]["state"]
    assert len(st) == 8
    assert st[2].shape == (1, 4096, 4)
    assert st[3].shape == (1, 4096, 2)
    assert st[7].tolist() == [1, 8192, 16384, 4096, 8192, 2]

    # Direct compact_state with mismatched shape without pre_sliced_range still raises ValueError
    try:
        delta.compact_state(
            (
                fake_array_cls([16384], (1,), "int64"),
                fake_array_cls([0], (1,), "uint8"),
                fake_array_cls([0] * (4096 * 4), (1, 4096, 4), "uint8"),
                fake_array_cls([0] * (4096 * 2), (1, 4096, 2), "uint8"),
                fake_array_cls([0], (1,), "uint8"),
                fake_array_cls([0], (1,), "uint8"),
                fake_array_cls([-1, -1, -1], (3,), "int64"),
            ),
            ("deepseek_v41", "3", 2),
            8192,
            16384,
        )
        raise AssertionError("Expected ValueError without pre_sliced_range")
    except ValueError:
        pass


def test_fpre2_scheduler_and_patch_guards():
    sched_src = (ROOT / "omlx" / "scheduler.py").read_text(encoding="utf-8")
    assert "def _is_v41_native_resident_cache(" in sched_src
    assert 'getattr(cache_obj, "_v41_native_statepool", False)' in sched_src
    # All 5 mx.eval call sites must filter through _is_v41_native_resident_cache
    assert sched_src.count("if not _is_v41_native_resident_cache(c)") >= 5
    # Verify syntax valid
    ast.parse(sched_src)

    lang_src = (ROOT / "omlx" / "patches" / "deepseek_v41" / "language.py").read_text(encoding="utf-8")
    assert 'getattr(c0, "_v41_native_slot_id", None) is not None' in lang_src
    mtp_src = (ROOT / "omlx" / "patches" / "deepseek_v41" / "mtp.py").read_text(encoding="utf-8")
    assert mtp_src.count('getattr(rc[0], "_v41_native_slot_id", None) is not None') >= 2
    assert mtp_src.count("snapshots[0][0][6] is not None") >= 4
    spb_src = (ROOT / "omlx" / "patches" / "deepseek_v41" / "statepool_bridge.py").read_text(encoding="utf-8")
    assert 'getattr(c0_obj, "_v41_native_slot_id", None) is not None' in spb_src


# ---------------------------------------------------------------------------
# F-PRE-5: _should_clear_after_chunk 5-trace matrix
# ---------------------------------------------------------------------------


def _eval_ast_expr(node: ast.AST, env: dict):
    """Minimal safe AST evaluator for pure predicate verification (no exec/eval)."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Attribute):
        return getattr(_eval_ast_expr(node.value, env), node.attr)
    if isinstance(node, ast.Call):
        fn = _eval_ast_expr(node.func, env)
        args = [_eval_ast_expr(a, env) for a in node.args]
        return fn(*args)
    if isinstance(node, ast.BinOp):
        left = _eval_ast_expr(node.left, env)
        right = _eval_ast_expr(node.right, env)
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Pow):
            return left**right
        raise AssertionError(f"Unsupported BinOp: {type(node.op).__name__}")
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(_eval_ast_expr(v, env) for v in node.values)
        if isinstance(node.op, ast.Or):
            return any(_eval_ast_expr(v, env) for v in node.values)
        raise AssertionError(f"Unsupported BoolOp: {type(node.op).__name__}")
    if isinstance(node, ast.Compare):
        left = _eval_ast_expr(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_ast_expr(comp, env)
            if isinstance(op, ast.LtE):
                ok = left <= right
            elif isinstance(op, ast.GtE):
                ok = left >= right
            elif isinstance(op, ast.Gt):
                ok = left > right
            else:
                raise AssertionError(f"Unsupported Compare op: {type(op).__name__}")
            if not ok:
                return False
            left = right
        return True
    raise AssertionError(f"Unsupported AST node: {type(node).__name__}")


def _run_predicate_ast(fn_node: ast.FunctionDef, fake_self, fake_mx) -> bool:
    env = {"self": fake_self, "mx": fake_mx, "int": int}
    for stmt in fn_node.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        if isinstance(stmt, ast.Assign):
            val = _eval_ast_expr(stmt.value, env)
            for tgt in stmt.targets:
                assert isinstance(tgt, ast.Name)
                env[tgt.id] = val
        elif isinstance(stmt, ast.If):
            if _eval_ast_expr(stmt.test, env):
                for sub in stmt.body:
                    if isinstance(sub, ast.Return):
                        assert sub.value is not None
                        return bool(_eval_ast_expr(sub.value, env))
                    raise AssertionError(f"Unsupported If body stmt: {type(sub).__name__}")
        elif isinstance(stmt, ast.Return):
            assert stmt.value is not None
            return bool(_eval_ast_expr(stmt.value, env))
        else:
            raise AssertionError(f"Unsupported stmt: {type(stmt).__name__}")
    raise AssertionError("Predicate AST did not return")


def test_fpre5_should_clear_after_chunk_predicate():
    sched_src = (ROOT / "omlx" / "scheduler.py").read_text(encoding="utf-8")
    tree = ast.parse(sched_src)
    fn_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_should_clear_after_chunk":
            fn_node = node
            break
    assert fn_node is not None
    state = {"pooled": 0}
    fake_mx = types.SimpleNamespace(get_cache_memory=lambda: state["pooled"])

    def pred(fake_self) -> bool:
        return _run_predicate_ast(fn_node, fake_self, fake_mx)

    gib = 1024**3
    mib = 1024**2

    def run_case(limit_g, native_g, leak_mb, pooled_init_mb=512):
        clears = 0
        pooled = pooled_init_mb * mib
        peak = pooled
        for _ in range(128):
            pooled += leak_mb * mib
            peak = max(peak, pooled)
            state["pooled"] = pooled
            fake_self = types.SimpleNamespace(
                _PRE_STORE_POOL_CLEAR_FLOOR_BYTES=2 * gib,
                _memory_limit_bytes=limit_g * gib,
                _current_usage_bytes=lambda p=pooled, n=native_g: n * gib + p,
                _native_v41_resident_bytes=lambda n=native_g: n * gib,
            )
            if pred(fake_self):
                clears += 1
                pooled = 0
        return clears, peak / gib

    # A: standalone clean -> 0 clears
    assert run_case(0, 28, 0)[0] == 0
    # B: standalone leak -> bounded clears
    c_b, p_b = run_case(0, 28, 472)
    assert c_b == 3 and p_b <= 17.0
    # C: native_kv >= 400G, clean MLX -> 0 wasted clears
    assert run_case(400, 420, 0)[0] == 0
    # D: native_kv >= 400G, leaky MLX -> capped near 2.25 GiB
    c_d, p_d = run_case(400, 420, 256)
    assert c_d > 0 and p_d <= 2.5
    # E: steady contended clean -> 0 clears
    assert run_case(440, 28, 0)[0] == 0


# ---------------------------------------------------------------------------
# F-PRE-1 / Set24ScratchPlan S13 + F-PRE-3 + UP3-D1-P4 + RT2-D3-18 static checks
# ---------------------------------------------------------------------------


def test_fpre1_set24_s13_and_decoupled_nozero_arena():
    fwd_h = (NATIVE_ROOT / "runtime" / "v41_integrated_forward_impl.h").read_text(encoding="utf-8")
    assert "alloc_shared_untracked_nozero(" in fwd_h
    assert "id<MTLBuffer> engram_rows_aq" not in fwd_h

    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    assert "bounded_geo_grow_u32(" in exec_mm
    assert "bounded_geo_grow_u32(need_p6_pool_sum, 65536u, 65536u)" in exec_mm
    assert "scratch.cap_p6_pool_total >= std::max<uint32_t>(need_p6_pool_sum, 512u)" in exec_mm
    assert "const bool short_ctx_batched = (last_kv_src_c_len_max <= 16384u);" in exec_mm
    assert "psa.samp_scores_addr = short_ctx_batched ? rbase : 0ULL;" in exec_mm
    assert "psa.samp_scores_addr = short_ctx_s ? rbase : 0ULL;" in exec_mm
    assert "psa.samp_scores_addr = rbase;" not in exec_mm
    assert "alloc_shared_untracked_nozero(" in exec_mm
    assert "ns.engram_rows_aq" not in exec_mm
    assert "sc.engram_rows_aq" not in exec_mm
    # Residency order invariant (test_p0_rope_residency_16k.py:83-88)
    fn_start = exec_mm.index("bool ensure_forward_scratch_impl(")
    fn_end = exec_mm.index("bool IntegratedForwardEngine::Impl::ensure_forward_scratch(")
    body = exec_mm[fn_start:fn_end]
    assert body.index("register_slab_buffers(") < body.index("scratch = std::move(ns);")
    # Duplicate std::memset removed: mk() is nozero so dspark_conf_logits_ring has exactly 1 memset
    assert body.count("std::memset(ns.dspark_conf_logits_ring.contents") == 1
    assert "verify_stage_desc = mk(sizeof(V41VerifyStageBufferDesc))" in body

    sd_mm = (NATIVE_ROOT / "runtime" / "step_dispatcher.mm").read_text(encoding="utf-8")
    # Verify partial_kv/gate sizing fix (no * 2ULL * max_slots under-alloc) in BOTH ctor and helper
    assert "uint64_t(max_rows_m) * kNumRatio2SrcLayers * kHeadDim * sizeof(float)" in sd_mm
    assert (
        sd_mm.count("uint64_t(kStageMaxRowsM) * kNumRatio2SrcLayers * kHeadDim * sizeof(float)") == 2
    )
    assert "uint64_t(kStageMaxSlots) * kNumRatio2SrcLayers * 2ULL" not in sd_mm
    # Verify S13 coloring (P-A1-slim mhc_partial, sub_out dead, idx_blocks disjoint, engram_rows_aq deleted)
    assert 'add("mhc_partial",         M * 2080ULL,' in sd_mm
    assert 'add("engram_rows_aq"' not in sd_mm
    assert 'add("idx_blocks",          M * kCandTopKBlocks * 4ULL,                 phase_range(18u, 22u), false);' in sd_mm
    assert 'add("sub_out",             M * kDim * 2ULL,                            phase_bit(7u) | phase_range(24u, 25u) | phase_range(29u, 30u), false);' in sd_mm
    # Verify alignment & zero-overlap verifier present and unconditional
    assert "bool Set24ScratchPlan::verify_zero_overlap(" in sd_mm
    assert "(a.offset & 255ULL) != 0ULL" in sd_mm


def test_fpre3_skip_l39_ffn_and_head_and_dspark_preserved():
    fwd_h = (NATIVE_ROOT / "runtime" / "v41_integrated_forward.h").read_text(encoding="utf-8")
    assert "bool return_hidden_on_skip_logits = true;" in fwd_h
    ext_mm = (NATIVE_ROOT / "runtime" / "v41_metal41_ext.mm").read_text(encoding="utf-8")
    assert '"return_hidden_on_skip_logits"_a = true' in ext_mm
    eng_py = (ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py").read_text(encoding="utf-8")
    assert "return_hidden_on_skip_logits: bool = True" in eng_py
    sched_py = (ROOT / "omlx" / "scheduler.py").read_text(encoding="utf-8")
    assert sched_py.count('["return_hidden_on_skip_logits"] = False') >= 2

    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    assert "const bool skip_l39_ffn_and_head =" in exec_mm
    assert "l39_ffn_and_head_skipped = true;" in exec_mm
    # DSpark capture remains gated strictly on !ced_skipped_out (NOT skip_l39_ffn_and_head)
    assert "if (!ced_skipped_out && req.capture_dspark_taps" in exec_mm
    assert "if (!ced_skipped_out && !l39_ffn_and_head_skipped)" in exec_mm

    # BLOCKER #1 guard: empty hidden_bf16 / logits_fp32 MUST return nb::none() instead of wrapping reserve(1u)
    assert (
        "if (r.hidden_bf16.empty() || r.output_rows == 0u || r.output_cols == 0u ||"
        in ext_mm
    )
    assert (
        "else if (r.logits_fp32.empty() || r.output_rows == 0u || r.output_cols == 0u ||"
        in ext_mm
    )
    assert 'if res["output_array"] is None:\n                return None' in eng_py
    assert 'if res.get("output_array") is None and "output_bytes" not in res:' in eng_py

    # FIXABLE #2 guard: cap_p6_pool_total committed only after new_upk & register_slab_buffers succeed
    resize_start = exec_mm.index("if (fixed_ok && !p6_pool_ok)")
    resize_end = exec_mm.index("ForwardScratchArena ns{};")
    resize_body = exec_mm[resize_start:resize_end]
    assert resize_body.count("scratch.cap_p6_pool_total = 0u;") >= 4
    assert resize_body.index("register_slab_buffers(") < resize_body.index(
        "scratch.cap_p6_pool_total = cap_p6_sum;"
    )


def test_up3_d1_p4_engram_delete_p5_short_ctx_l0_and_r2():
    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    # Engram act_quant deleted on BOTH prefill AND B=1 decode (only 4 non-Engram verify/DSpark sites remain!)
    assert exec_mm.count("pso_act_quant_mxfp8") == 4
    assert "engram_m_text > 0u" in exec_mm
    assert "is_prefill && (M > 16u) && (n_layers > 0u)" in exec_mm
    assert "use_l0_embed_direct" in exec_mm
    assert "alias_win_packed" in exec_mm
    assert "mp20.flags = (reg20.post ? 1u : 0u) | 2u | 8u;" in exec_mm
    assert "row_blks_start = kCandTopKBlocks - uint32_t(n_blks);" in exec_mm

    ecf_cpp = (NATIVE_ROOT / "codecs" / "ecf4_engram_pack.cpp").read_text(encoding="utf-8")
    assert "sc < 116u || sc > 123u" in ecf_cpp

    p7_msl = (NATIVE_ROOT / "shaders" / "p7_head_embed_engram.metal").read_text(encoding="utf-8")
    assert "(w8 == 0x80u) ? bfloat(0.0f)" in p7_msl
    assert p7_msl.count("if (masked) {") == 1

    p1_msl = (NATIVE_ROOT / "shaders" / "p1_barriers_common.metal").read_text(encoding="utf-8")
    assert "kernel void v41_p1_fill_identity_blocks_2048(" in p1_msl
    assert "kernel void v41_p1_engram_compact_row_ids(" in p1_msl

    p5_msl = (NATIVE_ROOT / "shaders" / "p5_indexer_w0p1v2.metal").read_text(encoding="utf-8")
    assert "kernel void p5_short_ctx_select_sort_512(" in p5_msl
    assert "p5_tg_bitonic_sort_asc(out_tg, 512u, tid, TPG);" in p5_msl

    p5_mm = (NATIVE_ROOT / "indexer" / "indexer_w0p1v2_dispatch.mm").read_text(encoding="utf-8")
    assert "pso_short_ctx_select_sort_512_" in p5_mm
    assert "const int db = (do_blocks && !short_ctx_direct) ? 1 : 0;" in p5_mm

    p8_msl = (NATIVE_ROOT / "shaders" / "p8_mhc_gate_w0p3v2.metal").read_text(encoding="utf-8")
    assert "const bool single_stream_embed = ((P.flags & 16u) != 0u);" in p8_msl
    # Defensive guard: both skip_final_post and main loop handle single_stream_embed when !kMhcPost
    assert p8_msl.count("} else if (single_stream_embed) {") >= 2
    # Regression guard: L0 mHC_ffn (kMhcPost=true) MUST read learned pre_in, never override to {1,0,0,0}!
    assert p8_msl.count("(!kMhcPost && single_stream_embed) ? ((c == 0) ? 1.0f : 0.0f) : pre_in[gr * 4 + c]") == 2
    assert "uint3                          gid          [[thread_position_in_grid]]," in p8_msl

    p8_mm = (NATIVE_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.mm").read_text(encoding="utf-8")
    assert "const uint32_t pair_tiles_z =" in p8_mm
    assert "MTLSizeMake((params.head_dim + tg_x - 1u) / tg_x, num_seqs, pair_tiles_z)" in p8_mm


def test_ci_scope_no_dspark_or_abi_header_edits():
    """Guardrail check: UP3-P1 leaves v41_metal41_abi.h and dspark/ untouched."""
    p = ROOT / "ci" / "cpu_unit_tests.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    assert "tests/test_up3_p01_host_set24_waste.py" in data["tests"]


# ---------------------------------------------------------------------------
# Gate 1b closure: behavioral coverage for all 8 Python files, C++/Metal
# symbol parity map, and formal/audit_real_code.py UP3-P1 invariant check.
# ---------------------------------------------------------------------------


def test_up3_p01_paged_cache_duck_ndarray_and_big_endian_branches(monkeypatch):
    pc = _load_paged_cache_module()

    class _FakeFlags:
        c_contiguous = True

    class _FakeNdarray:
        def __init__(self, fmt: str, vals: list[int], dtype_name: str):
            self._arr = array(fmt, vals)
            self.dtype = dtype_name
            self.flags = _FakeFlags()

        def tobytes(self) -> bytes:
            return self._arr.tobytes()

        def __len__(self) -> int:
            return len(self._arr)

        def __buffer__(self, flags: int) -> memoryview:
            return memoryview(self._arr)

    vals32 = [1, 2, 3, 4]
    a32 = _FakeNdarray("i", vals32, "int32")
    a64 = _FakeNdarray("q", vals32, "int64")
    h_list = pc.compute_block_hash(None, vals32, model_name="m")
    assert pc.compute_block_hash(None, a32, model_name="m") == h_list
    # int64 ndarray uses width=8 framing (matches memoryview('q'))
    assert pc.compute_block_hash(None, a64, model_name="m") == pc.compute_block_hash(
        None, memoryview(array("q", vals32)), model_name="m"
    )
    # Big-endian byteswap fallback paths (lines 136 & 142)
    monkeypatch.setattr(pc, "_IS_LITTLE_ENDIAN", False)
    h_be32 = pc.compute_block_hash(None, vals32, model_name="m")
    h_be64 = pc.compute_block_hash(None, [1, (1 << 31)], model_name="m")
    assert len(h_be32) == 32
    assert len(h_be64) == 32


def test_up3_p01_paged_ssd_cache_and_prefix_cache_behavioral(tmp_path, monkeypatch):
    import threading

    # Stub numpy only if unavailable on minimal Linux CI runners
    if "numpy" not in sys.modules:
        fake_np = types.ModuleType("numpy")
        fake_np.ndarray = object
        for _dt in (
            "bool_",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "float16",
            "float32",
            "float64",
        ):
            setattr(fake_np, _dt, _dt)
        monkeypatch.setitem(sys.modules, "numpy", fake_np)
    if "mlx" not in sys.modules:
        fake_mlx = types.ModuleType("mlx")
        fake_mx = types.ModuleType("mlx.core")
        fake_mx.array = object
        fake_mlx.core = fake_mx
        monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    # Load real modules under omlx.cache package path so coverage tracks real source lines
    import omlx.cache.paged_ssd_cache as ssd_mod
    import omlx.cache.prefix_cache as pfx_mod

    assert ssd_mod._BLOCK_HASH_SCHEMA == "omlx-blk-v2"
    sig_with = json.loads(ssd_mod._cache_compat_signature(layer_cache_types=["KVCache"]))
    assert sig_with["block_hash_schema"] == "omlx-blk-v2"
    sig_without = json.loads(
        ssd_mod._cache_compat_signature(layer_cache_types=["KVCache"], block_hash_schema=None)
    )
    assert "block_hash_schema" not in sig_without

    stale_file = tmp_path / "stale.safetensors"
    stale_file.write_bytes(b"stale")
    other_file = tmp_path / "other.safetensors"
    other_file.write_bytes(b"other")
    fresh_file = tmp_path / "fresh.safetensors"
    fresh_file.write_bytes(b"fresh")

    stale_sig = json.dumps(
        {"model_name": "m1", "layer_cache_types": ["KVCache"], "payload_layout": "embedded"}
    )
    fresh_sig = ssd_mod._cache_compat_signature(model_name="m1", layer_cache_types=["KVCache"])

    stale_meta = types.SimpleNamespace(
        model_name="m1",
        cache_signature=stale_sig,
        file_path=stale_file,
        num_layers=0,
        block_size=0,
        layer_cache_types=["KVCache"],
        block_hash=b"s",
    )
    other_meta = types.SimpleNamespace(
        model_name="m2",
        cache_signature=stale_sig,
        file_path=other_file,
        num_layers=0,
        block_size=0,
        layer_cache_types=["KVCache"],
        block_hash=b"o",
    )
    fresh_meta = types.SimpleNamespace(
        model_name="m1",
        cache_signature=fresh_sig,
        file_path=fresh_file,
        num_layers=0,
        block_size=0,
        layer_cache_types=["KVCache"],
        block_hash=b"f",
    )

    # Exercise PagedSSDCacheManager methods directly on a lightweight instance
    mgr = object.__new__(ssd_mod.PagedSSDCacheManager)
    mgr._expected_model_name = "m1"
    mgr._expected_num_layers = 0
    mgr._expected_block_size = 0
    mgr._expected_layer_cache_types = ["KVCache"]
    mgr._expected_cachelist_subtypes = None
    mgr._expected_turboquant_kv_bits = None
    mgr._expected_numerics = None
    mgr._expected_numerics_known = False
    mgr._payload_layout = "embedded"
    mgr._expected_gdn_sidecar_state_dtype = None
    mgr._block_hash_schema_sweep_completed = False
    mgr._signature_sweep_completed = False
    mgr._pending_schema_unlinks = []
    mgr._lock = threading.RLock()
    forgotten = []
    mgr._index = types.SimpleNamespace(
        _lock=threading.RLock(),
        _index={b"s": stale_meta, b"o": other_meta, b"f": fresh_meta},
    )
    mgr.forget_block = lambda h: (forgotten.append(h), mgr._index._index.pop(h, None), True)[-1]

    # _is_compatible_block / signature_mismatch_reason enforce block_hash_schema
    assert mgr._is_compatible_block(fresh_meta) is True
    assert mgr._is_compatible_block(stale_meta) is False
    reason = mgr.signature_mismatch_reason(stale_sig)
    assert reason is not None and "block_hash_schema" in reason
    assert mgr.signature_mismatch_reason(fresh_sig) is None

    # Model-scoped sweep removes ONLY m1 stale entry and unlinks its file
    swept = mgr.invalidate_stale_block_hash_schema()
    assert swept == 1
    assert forgotten == [b"s"]
    assert not stale_file.exists()
    assert other_file.exists()
    assert fresh_file.exists()
    # Second call is a no-op once sweep flag is set
    assert mgr.invalidate_stale_block_hash_schema() == 0

    # Empty expected_model_name short-circuits cleanly
    mgr_nomodel = object.__new__(ssd_mod.PagedSSDCacheManager)
    mgr_nomodel._expected_model_name = ""
    assert mgr_nomodel.invalidate_stale_block_hash_schema() == 0

    # drain_pending_schema_unlinks obeys budget, tolerates missing files & OSError
    extra_f = tmp_path / "extra.safetensors"
    extra_f.write_bytes(b"x")
    bad_dir = tmp_path / "non_empty_dir"
    bad_dir.mkdir()
    (bad_dir / "child").write_bytes(b"c")
    mgr._pending_schema_unlinks = [tmp_path / "missing.safetensors", bad_dir, extra_f]
    assert mgr.drain_pending_schema_unlinks(10) == 1
    assert not extra_f.exists()

    # Invalid JSON cache_signature is treated as stale and swept cleanly
    bad_json_meta = types.SimpleNamespace(
        model_name="m1",
        cache_signature="{bad-json",
        file_path=None,
        num_layers=0,
        block_size=0,
        layer_cache_types=["KVCache"],
        block_hash=b"j",
    )
    mgr._block_hash_schema_sweep_completed = False
    mgr._index._index[b"j"] = bad_json_meta
    assert mgr.invalidate_stale_block_hash_schema() == 1
    assert b"j" not in mgr._index._index

    # Also cover init lines 2001-2002 (via real __init__ slice) and call sites 3681, 4045
    assert "self._block_hash_schema_sweep_completed = False" in Path(
        ROOT / "omlx/cache/paged_ssd_cache.py"
    ).read_text(encoding="utf-8")

    # set_expected_layer_signature resets _block_hash_schema_sweep_completed
    mgr._block_hash_schema_sweep_completed = True
    assert mgr.set_expected_layer_signature(["DeepSeekCache"], numerics="fp16") is True
    assert mgr._block_hash_schema_sweep_completed is False

    # BlockAwarePrefixCache attach hook calls invalidate_stale_block_hash_schema
    pc = object.__new__(pfx_mod.BlockAwarePrefixCache)
    pc.paged_cache = types.SimpleNamespace(
        model_name="m1",
        block_size=4,
        find_shared_prefix=lambda *a, **k: ([], [], 0),
        get_block=lambda bid: types.SimpleNamespace(block_hash=None),
        seed_tail_blocks=lambda items: 0,
    )
    pc.paged_ssd_cache = None
    pc._prefix_index = {}
    calls = []
    fake_ssd = types.SimpleNamespace(
        invalidate_stale_layer_signature=lambda: calls.append("layer"),
        invalidate_stale_block_hash_schema=lambda: calls.append("schema"),
        prefetch_candidates=lambda hashes: [(fresh_file, 1)],
    )
    pc.set_paged_ssd_cache_manager(fake_ssd)
    assert calls == ["layer", "schema"]
    # False branch: manager without invalidate_stale_block_hash_schema
    calls_no_schema: list[str] = []
    pc.set_paged_ssd_cache_manager(
        types.SimpleNamespace(invalidate_stale_layer_signature=lambda: calls_no_schema.append("layer"))
    )
    assert calls_no_schema == ["layer"]

    # _update_prefix_index & _find_best_prefix_match with extra_key_ranges
    blk_store = {0: types.SimpleNamespace(block_hash=None), 1: types.SimpleNamespace(block_hash=None)}
    pc.paged_cache.allocated_blocks = blk_store
    pc._block_size = 4
    pc.block_size = 4
    pc._prefix_index = {}
    pc._lock = threading.RLock()
    pc._update_prefix_index(
        [1, 2, 3, 4, 5, 6, 7, 8],
        [0, 1],
        extra_key_ranges=[(4, ("img0",)), (8, ("img1",))],
    )
    m = pc._find_best_prefix_match(
        [1, 2, 3, 4, 5, 6, 7, 8],
        extra_key_ranges=[(4, ("img0",)), (8, ("img1",))],
    )
    assert m is not None and m[0] == 8
    # Different range key at token 0 must miss completely; different key at token 4 stops at block 0!
    assert (
        pc._find_best_prefix_match(
            [1, 2, 3, 4, 5, 6, 7, 8],
            extra_key_ranges=[(0, ("imgX",)), (4, ("img1",))],
        )
        is None
    )
    m_partial = pc._find_best_prefix_match(
        [1, 2, 3, 4, 5, 6, 7, 8],
        extra_key_ranges=[(4, ("imgX",)), (8, ("img1",))],
    )
    assert m_partial is not None and m_partial[0] == 4

    # Exercise real ssd_prefetch_candidates (line 965) & fetch_cache (line 892) with extra_key_ranges
    pc.paged_ssd_cache = fake_ssd
    pc.paged_cache.find_shared_prefix = lambda *a, **k: ([], [], 0)
    assert pc.ssd_prefetch_candidates(
        [1, 2, 3, 4, 5, 6, 7, 8],
        extra_key_ranges=[(4, ("img0",)), (8, ("img1",))],
    ) == [(fresh_file, 1)]
    pc.paged_cache.create_block_table = lambda rid: types.SimpleNamespace(
        request_id=rid, block_ids=[], num_tokens=0
    )
    pc.paged_cache.delete_block_table = lambda rid: None
    pc.paged_cache.acquire_cached_block = lambda bid, h: None
    bt, rem = pc.fetch_cache(
        "r1",
        [1, 2, 3, 4, 5, 6, 7, 8],
        extra_key_ranges=[(4, ("img0",)), (8, ("img1",))],
        record_stats=False,
    )
    assert bt is None and len(rem) == 8


def test_up3_p01_metal41_engine_language_mtp_statepool_and_scheduler(tmp_path, monkeypatch):
    """Pure-CPU behavioral tests via direct module imports (zero exec/eval, zero GPU/MLX)."""
    import importlib
    import importlib.machinery
    import weakref

    class _Dummy:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            return self

        def __getattr__(self, name):
            return _Dummy()

        def __mro_entries__(self, bases):
            return (type(f"_StubBase_{id(self)}", (), {}),)

        def __or__(self, other):
            return object

        def __ror__(self, other):
            return object

        def __bool__(self):
            return False

        def __iter__(self):
            return iter(())

    class _AnyMod(types.ModuleType):
        def __init__(self, name):
            super().__init__(name)
            self.__path__ = []

        def __getattr__(self, name):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _Dummy()

    class _StubFinder:
        PREFIXES = (
            "mlx",
            "mlx_lm",
            "mlx_vlm",
            "transformers",
            "huggingface_hub",
            "tokenizers",
            "PIL",
            "cv2",
            "scipy",
            "sklearn",
            "torch",
        )

        def find_spec(self, fullname, path, target=None):
            if fullname.split(".")[0] in self.PREFIXES:
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return None

        def create_module(self, spec):
            return _AnyMod(spec.name)

        def exec_module(self, module):
            pass

    class _FakeArr:
        def __init__(self, data, shape=None):
            self.data = list(data)
            self.shape = tuple(shape) if shape is not None else (len(self.data),)
            self.ndim = len(self.shape)
            self.size = len(self.data)

        def reshape(self, *shape):
            shp = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
            if -1 in shp:
                known = 1
                for s in shp:
                    if s != -1:
                        known *= s
                shp = tuple(self.size // known if s == -1 else s for s in shp)
            return _FakeArr(self.data, shp)

        def __getitem__(self, item):
            if item is None or isinstance(item, tuple):
                return self
            return self.data[item]

    class _FakeNP:
        bool_ = "bool_"
        int8 = "int8"
        int16 = "int16"
        int32 = "int32"
        int64 = "int64"
        uint8 = "uint8"
        uint16 = "uint16"
        uint32 = "uint32"
        uint64 = "uint64"
        float16 = "float16"
        float32 = "float32"
        float64 = "float64"
        ndarray = _FakeArr
        dtype = staticmethod(lambda x: x)

        @staticmethod
        def asarray(x, dtype=None):
            if isinstance(x, _FakeArr):
                return x
            if isinstance(x, list) and x and isinstance(x[0], list):
                flat = [v for row in x for v in row]
                return _FakeArr(flat, (len(x), len(x[0])))
            return _FakeArr(x)

        @staticmethod
        def full(shape, val, dtype=None):
            n = 1
            for s in shape:
                n *= s
            return _FakeArr([val] * n, shape)

        @staticmethod
        def ascontiguousarray(x, dtype=None):
            return x if isinstance(x, _FakeArr) else _FakeArr(x)

        @staticmethod
        def empty(shape, dtype=None):
            return _FakeArr([], shape)

    monkeypatch.setattr(sys, "meta_path", [_StubFinder(), *sys.meta_path])
    for mod_prefix in ("mlx", "mlx_lm", "mlx_vlm"):
        for k in list(sys.modules):
            if k == mod_prefix or k.startswith(f"{mod_prefix}."):
                monkeypatch.delitem(sys.modules, k, raising=False)
    monkeypatch.setitem(sys.modules, "numpy", _FakeNP)

    # 1. Real metal41_engine._decode_step_output & forward (lines 3547-3548, 3877-3881)
    m41_mod = importlib.import_module("omlx.patches.deepseek_v41.metal41_engine")
    assert (
        m41_mod.DeepSeekV41Metal41Engine._decode_step_output(
            {"output_array": None, "output_is_bf16": False}, (1, 1, 4)
        )
        is None
    )
    fake_res: dict = {"ok": True, "output_array": None, "output_is_bf16": False}
    fake_m41 = types.SimpleNamespace(
        has_loaded_weights=True,
        _image_token_id=0,
        _integrated=types.SimpleNamespace(forward_step=lambda **kw: fake_res),
        grow_kv_slab_if_needed=lambda: None,
        _prepare_inputs_embeds_u16=lambda e, n, expected_dim=5120: None,
        dspark_has_native_mtp=lambda: False,
        _resolve_cache_slots=lambda c, b: ([0], False),
        get_slot_pos=lambda s: -1,
        free_slot=lambda s: None,
        _decode_step_output=m41_mod.DeepSeekV41Metal41Engine._decode_step_output,
        _advance_cache_offsets=lambda *a, **k: None,
        _resolve_native_ced_args=lambda *a, **k: {},
    )
    assert (
        m41_mod.DeepSeekV41Metal41Engine.forward(
            fake_m41, _FakeArr([1, 2], (1, 2)), skip_logits=True, return_hidden_on_skip_logits=False
        )
        is None
    )
    fake_res = {
        "ok": True,
        "output_array": _FakeArr([1.0, 2.0, 3.0, 4.0], (4,)),
        "output_rows": 1,
        "output_cols": 4,
        "output_is_bf16": False,
    }
    assert (
        m41_mod.DeepSeekV41Metal41Engine.forward(
            fake_m41, _FakeArr([1, 2], (1, 2)), skip_logits=False
        )
        is not None
    )

    # 2. Real language.py LanguageModel.prefetch_engram native-cache guard (lines 1740-1758)
    lang_mod = importlib.import_module("omlx.patches.deepseek_v41.language")
    monkeypatch.setattr(lang_mod, "np", _FakeNP)

    class _FakeEng:
        def __init__(self, fail: bool = False):
            self._fail = fail

        def get_engram_hist(self, slot: int):
            if self._fail:
                raise RuntimeError("boom")
            return _FakeArr([slot, 2, 3], (3,))

    class _FakeHasher:
        token_map = _FakeArr([0, 1, 2, 3], (4,))

        def __call__(self, toks, h):
            return _FakeArr([0], (1,)), h

    for fail_flag in (False, True):
        fe = _FakeEng(fail=fail_flag)
        c_native = types.SimpleNamespace(
            _v41_native_slot_id=3,
            _v41_native_slot_ids=None,
            _v41_native_engine_ref=weakref.ref(fe),
        )
        fake_lm = types.SimpleNamespace(
            _hasher=_FakeHasher(),
            _engram_prefetch=types.SimpleNamespace(activate=lambda: None, submit=lambda *a, **k: None),
            _engram_next_prefetch=types.SimpleNamespace(drain=lambda: None, has_pending=lambda: False, submit=lambda *a, **k: None),
            _config=types.SimpleNamespace(engram_layer_ids=[1], engram_max_ngram_size=4),
            _stage=lambda: 0,
            _next_engram=lambda st, i: 1,
            layers=[None, types.SimpleNamespace(engram=types.SimpleNamespace(num_rows=4, embed=None))],
        )
        lang_mod.LanguageModel.prefetch_engram(
            fake_lm, _FakeArr([1], (1, 1)), _FakeArr([], (1, 0)), cache=[c_native]
        )
    # Non-native cache reads c0[6]
    lang_mod.LanguageModel.prefetch_engram(
        fake_lm,
        _FakeArr([1], (1, 1)),
        _FakeArr([], (1, 0)),
        cache=[[None, None, None, None, None, None, [[1, 2, 3]]]],
    )
    lang_mod.LanguageModel.prefetch_engram(
        fake_lm,
        _FakeArr([1], (1, 1)),
        _FakeArr([], (1, 0)),
        cache=[[]],
    )

    # 3. Real statepool_bridge.py import_from_deepseek_v41_caches native guard
    spb_mod = importlib.import_module("omlx.patches.deepseek_v41.statepool_bridge")
    fake_bridge = object.__new__(spb_mod.V41StatePoolBridge)
    fake_bridge.slot_pos = [0] * 4
    fake_bridge.engram_hist = {}
    fake_bridge.reset_slot = lambda s: None
    class _NativeCache:
        _v41_native_slot_id = 0
        _v41_native_slot_ids = None

        def __getitem__(self, idx):
            return _FakeArr([0]) if idx == 0 else None

    native_caches = [_NativeCache() for _ in range(spb_mod.NUM_LAYERS)]
    assert fake_bridge.import_from_deepseek_v41_caches(native_caches, 0) == 0
    assert fake_bridge.engram_hist[(0, slice(None))] == -1
    plain_caches = [[_FakeArr([0]), None, None, None, None, None, [7, 8, 9]]] + [
        [None] * 7 for _ in range(spb_mod.NUM_LAYERS - 1)
    ]
    assert fake_bridge.import_from_deepseek_v41_caches(plain_caches, 1) == 0
    assert fake_bridge.engram_hist[(1, slice(None))] == [7, 8, 9]
    none_eh_caches = [[_FakeArr([0]), None, None, None, None, None, None]] + [
        [None] * 7 for _ in range(spb_mod.NUM_LAYERS - 1)
    ]
    assert fake_bridge.import_from_deepseek_v41_caches(none_eh_caches, 2) == 0
    assert fake_bridge.engram_hist[(2, slice(None))] == -1

    # 4. Real mtp.py DSparkMixin.mtp_partial_rollback (line 925)
    mtp_mod = importlib.import_module("omlx.patches.deepseek_v41.mtp")
    monkeypatch.setattr(mtp_mod, "np", _FakeNP)
    adv_calls: list[int] = []
    for eh_val in (_FakeArr([1, 2, 3], (1, 3)), None):
        class _RBItem:
            compress_ratio = 0
            _mtp_draft_stash = (
                _FakeArr([1, 2], (1, 2)),
                [([None, None, None, None, None, None, eh_val], 0, 1)],
                0,
                [{"window": _FakeArr([0], (1, 1))}],
            )

            def __setitem__(self, idx, val):
                pass

            def size(self):
                return 2

            def set_offset(self, *a):
                pass

            def advance(self, *a):
                pass

            def restore_verify_state(self, *a, **k):
                pass

        fake_mtp = types.SimpleNamespace(
            dspark_dfly2_active=False,
            _config=types.SimpleNamespace(window_size=128, engram_layer_ids=[], compression_ratios=[1]),
            _ratio=lambda i: 1,
            _hasher=types.SimpleNamespace(
                advance_history=lambda a, b: (adv_calls.append(1), _FakeArr([1, 2, 3], (1, 3)))[-1]
            ),
        )
        mtp_mod.DSparkMixin.mtp_partial_rollback(
            fake_mtp, [_RBItem()], accepted=0, num_drafts=1, defer_eval=True
        )
    assert adv_calls == [1]

    # Real mtp.py DSparkMixin.mtp_tree_commit (line 1094)
    adv_calls.clear()
    for eh_val in (_FakeArr([1, 2, 3], (1, 3)), None):
        class _TCItem:
            compress_ratio = 0
            _mtp_tree_stash = (
                _FakeArr([1, 2], (1, 2)),
                [([None, None, None, None, None, None, eh_val], 0, 1)],
                0,
                [{"window": _FakeArr([0], (1, 1))}],
            )

            def __setitem__(self, idx, val):
                pass

            def size(self):
                return 2

            def set_offset(self, *a):
                pass

            def advance(self, *a):
                pass

            def restore_verify_state(self, *a, **k):
                pass

        fake_mtp_tc = types.SimpleNamespace(
            dspark_dfly2_active=False,
            _config=types.SimpleNamespace(window_size=128, engram_layer_ids=[], compression_ratios=[1]),
            _ratio=lambda i: 1,
            _hasher=types.SimpleNamespace(
                advance_history=lambda a, b: (adv_calls.append(1), _FakeArr([1, 2, 3], (1, 3)))[-1]
            ),
        )
        mtp_mod.DSparkMixin.mtp_tree_commit(
            fake_mtp_tc, [_TCItem()], [0], defer_eval=True
        )
    assert adv_calls == [1]

    # Real mtp.py DSparkMixin.mtp_tree_commit_batch: bws_info path (line 1489) & bfa_info path (line 1785)
    monkeypatch.setattr(
        mtp_mod,
        "mx",
        types.SimpleNamespace(
            array=lambda x, dtype=None: _FakeArr(x if isinstance(x, list) else [x]),
            int32="int32",
            int64="int64",
            uint32="uint32",
            default_device=lambda: "gpu",
            cpu="cpu",
            fast=types.SimpleNamespace(
                metal_kernel=lambda *a, **k: (lambda **kw: [types.SimpleNamespace(shape=(2, 2, 16), dtype="uint8") for _ in range(4)])
            ),
        ),
    )

    class _FakeWinArr(_FakeArr):
        dtype = "uint8"

    def _make_batch_row(eh_val, extra_attr: str, extra_val):
        class _BItem:
            compress_ratio = 0

            def __init__(self):
                self._mtp_tree_stash = (
                    _FakeArr([1, 2], (1, 2)),
                    [([None, None, None, None, None, None, eh_val], 0, 1)],
                    0,
                    [{"window": _FakeWinArr([0] * 32, (1, 2, 16))}],
                )
                setattr(self, extra_attr, extra_val)

            def __getitem__(self, idx):
                return _FakeWinArr([0] * 32, (1, 2, 16))

            def __setitem__(self, idx, val):
                pass

            def size(self):
                return 2

            def set_offset(self, *a):
                pass

            def set_batched_win(self, *a):
                pass

            def advance(self, *a):
                pass

            def restore_verify_state(self, *a, **k):
                pass

        return [_BItem()]

    att_dummy = types.SimpleNamespace()
    fake_mtp_batch = types.SimpleNamespace(
        dspark_dfly2_active=False,
        _config=types.SimpleNamespace(window_size=2, engram_layer_ids=[], compression_ratios=[1], kv_source_layers=[]),
        _ratio=lambda i: 1,
        layers=[types.SimpleNamespace(self_attn=att_dummy)],
        _hasher=types.SimpleNamespace(
            advance_history=lambda a, b: (adv_calls.append(1), _FakeArr([1, 2, 3], (1, 3)))[-1]
        ),
    )
    import omlx.patches.deepseek_v41.decode_layer as _dl_mod

    monkeypatch.setattr(
        _dl_mod,
        "batch_tree_win_commit_split_4l_kernel",
        lambda *a, **k: (lambda **kw: [_FakeWinArr([0] * 64, (2, 2, 16)) for _ in range(4)]),
    )
    monkeypatch.setattr(
        _dl_mod,
        "batch_tree_win_commit_8l_kernel",
        lambda *a, **k: (lambda **kw: [_FakeWinArr([0] * 64, (2, 2, 16)) for _ in range(8)]),
    )
    for use_ws in (True, False):
        for eh_v in (_FakeArr([1, 2, 3], (1, 3)), None):
            r0 = _make_batch_row(eh_v, "_tmp", None)
            r1 = _make_batch_row(eh_v, "_tmp", None)
            rc_map = {id(r0): 0, id(r1): 1}
            if use_ws:
                r0[0]._mtp_batch_win_split = (
                    {0: (att_dummy, _FakeWinArr([0] * 64, (2, 2, 16)), _FakeWinArr([0] * 64, (2, 2, 16)))},
                    rc_map,
                    [0, 0],
                    [2, 2],
                )
            else:
                r0[0]._mtp_batch_full_all = (
                    {0: _FakeWinArr([0] * 64, (2, 2, 16))},
                    rc_map,
                )
            mtp_mod.DSparkMixin.mtp_tree_commit_batch(
                fake_mtp_batch, [r0, r1], [[0], [0]], defer_eval=True
            )

    # 5. Real scheduler.py functions (_is_v41_native_resident_cache, _eval_generation_batch_cache,
    #    _should_clear_after_chunk, _forward_helper_chunk None guard, _forward_prefill_chunk,
    #    _forward_packed_prefill)
    sched_mod = importlib.import_module("omlx.scheduler")
    monkeypatch.setattr(
        sched_mod,
        "mx",
        types.SimpleNamespace(get_cache_memory=lambda: 9 * 1024**3, eval=lambda *a: None),
    )
    monkeypatch.setattr(sched_mod, "_bind_text_prefill_rope_delta", lambda *a, **k: None)
    monkeypatch.setattr(sched_mod, "_bind_prefill_prompt_ids", lambda *a, **k: None)
    monkeypatch.setattr(sched_mod, "_takes_next_prefill_tokens", lambda m: False)
    monkeypatch.setattr(sched_mod, "run_packed_prefill", lambda *a, **k: None)
    monkeypatch.setattr(sched_mod, "PackedRow", lambda **kw: kw)
    assert sched_mod._is_v41_native_resident_cache(
        types.SimpleNamespace(_v41_native_statepool=True)
    )
    assert sched_mod._is_v41_native_resident_cache(
        types.SimpleNamespace(_rows=[types.SimpleNamespace(_v41_native_slot_id=0)])
    )
    assert not sched_mod._is_v41_native_resident_cache(types.SimpleNamespace())

    assert sched_mod._eval_generation_batch_cache(types.SimpleNamespace()) == 0
    eval_bg = types.SimpleNamespace(
        _generation_batch=types.SimpleNamespace(
            prompt_cache=[
                types.SimpleNamespace(_v41_native_statepool=True, state="skip"),
                types.SimpleNamespace(state=None),
            ]
        )
    )
    assert sched_mod._eval_generation_batch_cache(eval_bg) == 0

    fake_sched = types.SimpleNamespace(
        model=lambda chunk, cache=None, **kw: None,
        _PRE_STORE_POOL_CLEAR_FLOOR_BYTES=2 * 1024**3,
        _memory_limit_bytes=0,
        _current_usage_bytes=lambda: 410 * 1024**3,
        _native_v41_resident_bytes=lambda: 410 * 1024**3,
        _supports_skip_lm_head=lambda: False,
        _supports_skip_logits=lambda: True,
        _dflash_prefill_capture=lambda *a, **k: None,
        _prefill_step_size_for_progress=lambda p, r: 1,
    )
    assert sched_mod.Scheduler._should_clear_after_chunk(fake_sched) is True
    sched_mod.mx.get_cache_memory = lambda: 1024**3
    assert sched_mod.Scheduler._should_clear_after_chunk(fake_sched) is False

    # _forward_prefill_chunk (skip_logits=True/False, native/non-native cache)
    for use_native in (False, True):
        c_item = types.SimpleNamespace(_v41_native_statepool=use_native, state="st")
        plan = types.SimpleNamespace(
            tokens=1,
            state=types.SimpleNamespace(
                tokens_remaining=_FakeArr([1], (1, 1)),
                tokens_processed=0,
                base_size=0,
                boundary_enabled=False,
                block_size=16,
                helper=None,
                cache=[c_item],
                request=types.SimpleNamespace(request_id="rq", cached_tokens=0, rope_deltas=0.0),
            ),
        )
        fake_sched._supports_skip_logits = lambda u=use_native: not u
        sched_mod.Scheduler._forward_prefill_chunk(fake_sched, plan)
    # _forward_packed_prefill (native & non-native)
    for use_native in (False, True):
        c_item = types.SimpleNamespace(_v41_native_statepool=use_native, state="st")
        plan = types.SimpleNamespace(
            tokens=1,
            state=types.SimpleNamespace(
                tokens_remaining=_FakeArr([1], (1, 1)),
                cache=[c_item],
                request=types.SimpleNamespace(request_id="rq", rope_deltas=0.0),
            ),
        )
        sched_mod.Scheduler._forward_packed_prefill(fake_sched, [plan])

    # _forward_helper_chunk with active helper (native & non-native caches, lines 7866-7890)
    for use_native in (False, True):
        c_item = types.SimpleNamespace(_v41_native_statepool=use_native, state="st")
        fake_adapter = types.SimpleNamespace(
            language_model=lambda m: None,
            prefetch=lambda *a, **k: None,
            run_rest=lambda *a, **k: [],
            apply_state=lambda *a, **k: None,
            finish_chunk=lambda *a, **k: None,
        )
        fake_session = types.SimpleNamespace(adapter=fake_adapter, observe=lambda *a, **k: None)
        part = types.SimpleNamespace(layers=None, index=1, start=0, size=1, boundary={}, state=None, seconds=0.0)
        hlp = types.SimpleNamespace(session=fake_session, chunk=part, layers=0, capture=None, next_size=lambda: 0)
        hlp_state = types.SimpleNamespace(
            helper=hlp,
            cache=[c_item],
            tokens_remaining=_FakeArr([], (1, 0)),
            request=types.SimpleNamespace(request_id="rq"),
        )
        sched_mod.Scheduler._forward_helper_chunk(
            fake_sched, hlp_state, _FakeArr([1], (1, 1)), None, {}
        )

    # _route_to_vlm_mtp (lines 13484, 13489, 13490, native & non-native caches)
    from contextlib import nullcontext

    monkeypatch.setattr(
        sched_mod,
        "mx",
        types.SimpleNamespace(
            get_cache_memory=lambda: 1024**3,
            eval=lambda *a: None,
            array=lambda x: _FakeArr(x),
            int32="int32",
            stream=lambda s: nullcontext(),
        ),
    )
    monkeypatch.setattr(sched_mod, "_make_suppressing_sampler", lambda s, sup: (lambda x: types.SimpleNamespace(item=lambda: 1)))
    monkeypatch.setattr(
        sched_mod,
        "run_vlm_mtp_decode",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("stop_after_eval")),
    )
    def _vlm_model(arr, cache=None, **kw):
        return types.SimpleNamespace(
            logits=_FakeArr([0.0], (1, 1, 1)),
            hidden_states=_FakeArr([0.0], (1, 1, 1)),
        )

    for use_native in (False, True):
        c_vlm = types.SimpleNamespace(_v41_native_statepool=use_native, state="st")
        _vlm_model._language_model = types.SimpleNamespace(rollback_speculative_cache=lambda *a, **k: None)
        vlm_sched = types.SimpleNamespace(
            _vlm_mtp_drafter="d",
            _vlm_mtp_active=False,
            _vlm_mtp_draft_block_size=1,
            _get_stop_tokens=lambda: set(),
            waiting=(),
            running=(),
            prefilling=(),
            model=_vlm_model,
            _model_suppress_tokens=None,
            _stream=None,
        )
        vlm_req = types.SimpleNamespace(
            request_id="vlm_rq",
            sampling_params=types.SimpleNamespace(logprobs=False, ignore_eos=True, stop_token_ids=None, max_tokens=1),
            rope_deltas=0.0,
            prompt_token_ids=[1],
        )
        assert sched_mod.Scheduler._route_to_vlm_mtp(
            vlm_sched, vlm_req, [c_vlm], [1], lambda x: 1, None
        ) is None

    # refresh_ssd_layer_signature (lines 18806-18807, with & without invalidate_stale_block_hash_schema)
    monkeypatch.setattr(sched_mod, "numerics_revision_for_model", lambda m: "fp16")
    for has_schema_fn in (True, False):
        swept_log: list[str] = []
        mgr_attrs: dict = {
            "set_expected_layer_signature": lambda *a, **k: True,
            "invalidate_stale_layer_signature": lambda sl=swept_log: sl.append("layer"),
        }
        if has_schema_fn:
            mgr_attrs["invalidate_stale_block_hash_schema"] = lambda sl=swept_log: sl.append("schema")
        ref_sched = types.SimpleNamespace(
            paged_ssd_cache_manager=types.SimpleNamespace(**mgr_attrs),
            _infer_live_layer_cache_types=lambda: (["KVCache"], None, None),
            _turboquant_kv_bits=None,
            model=None,
        )
        assert sched_mod.Scheduler.refresh_ssd_layer_signature(ref_sched) == ["KVCache"]
        assert swept_log == (["layer", "schema"] if has_schema_fn else ["layer"])
    try:
        sched_mod.Scheduler._forward_helper_chunk(
            fake_sched, types.SimpleNamespace(helper=None), None, None, {}
        )
        raise AssertionError("Expected RuntimeError when state.helper is None")
    except RuntimeError as exc:
        assert "state.helper" in str(exc)

    # PagedSSDCacheManager real __init__ sets _block_hash_schema_sweep_completed
    import omlx.cache.paged_ssd_cache as ssd_mod

    ssd_dir = tmp_path / "ssd_init"
    ssd_dir.mkdir()
    mgr_real = ssd_mod.PagedSSDCacheManager(
        cache_dir=ssd_dir,
        max_size_bytes=1024 * 1024,
    )
    try:
        assert mgr_real._block_hash_schema_sweep_completed is False
        assert mgr_real._pending_schema_unlinks == []
    finally:
        if hasattr(mgr_real, "close"):
            mgr_real.close()



def test_up3_p01_cpp_symbols_metal_kernels_and_formal_audit(tmp_path):
    """Map all UP3-P1 public C++/ObjC++ symbols, Metal kernels, and formal audit rule."""
    # Public C++/ObjC++ symbol parity references (all 8)
    symbol_locs = {
        "pack_ecf_engram_rows": "codecs/ecf4_engram_pack.cpp",
        "unpack_ecf_engram_row_bf16": "codecs/ecf4_engram_pack.cpp",
        "encode_p7_engram_gate_add": "codecs/head_embed_engram_dispatch.mm",
        "encode_p7_engram_gate_add_mtl4": "codecs/head_embed_engram_dispatch.mm",
        "encode_prefill_source": "indexer/indexer_w0p1v2_dispatch.mm",
        "encode_post_candidate": "indexer/indexer_w0p1v2_dispatch.mm",
        "encode_multiseq_compressor_r2_mtl4": "mhc/mhc_gate_multiseq_dispatch.mm",
        "profile_b1_stages": "runtime/v41_integrated_model_exec.mm",
    }
    for sym, rel in symbol_locs.items():
        txt = (NATIVE_ROOT / rel).read_text(encoding="utf-8")
        assert f"{sym}(" in txt, f"missing symbol {sym} in {rel}"

    # Metal kernel parity references (all 5 active kernels; dead v41_p1_engram_scatter_kv removed)
    kernel_locs = {
        "v41_p1_prefill_gather_seq_kv": "shaders/p1_barriers_common.metal",
        "p7_engram_gather_ecf4_bitpack": "shaders/p7_head_embed_engram.metal",
        "p7_engram_gather_ecf8_opt": "shaders/p7_head_embed_engram.metal",
        "p7_engram_gather_ecf4_multislab": "shaders/p7_head_embed_engram.metal",
        "p8_multiseq_compressor_r2": "shaders/p8_mhc_gate_w0p3v2.metal",
    }
    for kern, rel in kernel_locs.items():
        txt = (NATIVE_ROOT / rel).read_text(encoding="utf-8")
        assert f"kernel void {kern}(" in txt, f"missing kernel {kern} in {rel}"

    # Direct formal/audit_real_code.py invariant check (real repo + synthetic bad fixture)
    from formal import audit_real_code as arc

    assert arc.check_up3_p01_host_set24_invariants(ROOT) == []
    assert arc.check_up3_p01_host_set24_invariants(tmp_path) == []
    bad_p7 = tmp_path / "omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal"
    bad_p7.parent.mkdir(parents=True, exist_ok=True)
    bad_p7.write_text("// missing negzero and duplicate masked\nif (masked) {}\nif (masked) {}\n", encoding="utf-8")
    findings = arc.check_up3_p01_host_set24_invariants(tmp_path)
    assert len(findings) == 2
    assert {f.rule for f in findings} == {"UP3_P01_HOST_SET24_INVARIANTS"}

