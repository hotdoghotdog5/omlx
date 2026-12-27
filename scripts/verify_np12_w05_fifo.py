#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""NP-12 Phase B FIFO Hardware Verification Harness (10-Item W0-5 + 10-Break VisionCache).

Runs strictly via the global FIFO hardware queue wrapped in
`/Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh` during Phase B.
In Phase A (`--cpu-verify-only`), runs 100% pure-CPU verification with ZERO
GPU/ANE/40L execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_PATH = Path(
    "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"
)
DEFAULT_W05_SCRIPT = Path(
    "/Users/omlx/dsp41-dspine/omlx-085/.unbounded-pillars/probes/np-v3-wave0/w0_d_40l/w0_5_ane_vit.py"
)
DEFAULT_W05_MIL_BIN = Path(
    "/Users/omlx/dsp41-dspine/omlx-085/.unbounded-pillars/probes/np-v3-wave0/w0_d_40l/build/w0_5_ane_mil_probe"
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return hashlib.sha256(raw).hexdigest()


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    den = float(np.linalg.norm(b64))
    if den < 1e-30:
        return float(np.linalg.norm(a64))
    return float(np.linalg.norm(a64 - b64) / den)


def run_cpu_verify_only(out_path: Path) -> int:
    """Pure-CPU verification of production NP-12 M2_c4_fixed math, MIL, & policy."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from omlx.patches.deepseek_v41.ane_vit import (
        S_MAX_ANE_DENSE_16H,
        S_MAX_ANE_FUSED_CEILING,
        S_MAX_ANE_FUSED_DEFAULT,
        VISION_BACKEND_ANE_M2,
        VISION_BACKEND_GPU_BF16,
        AneViTRoutingPolicy,
        aligner_spatial_merge_np,
        ane_fp16_ftz,
        build_m2_c4_fixed_aligner_mil,
        build_m2_c4_fixed_block_mil,
        build_m2_c4_fixed_final_norm_mil,
        build_m2_c4_fixed_patch_embed_mil,
        compute_host_2d_rope_cos_sin_fp16,
        gelu_ane_fp16_safe,
        rms_norm_m2_c4_fixed,
        run_m2_c4_fixed_vit_aligner_cpu_ref,
        silu_ane_fp16_safe,
    )

    t0 = time.perf_counter()
    rng = np.random.default_rng(20261225)
    dim = 1024
    w0 = np.ones((dim,), dtype=np.float32)

    # 1. RMSNorm M2_c4_fixed edge cases (pure_zero, tiny_1e-5..1e-3, spiky_1344, near_inf_30000)
    edge_cases = {
        "pure_zero": np.zeros((2, dim), dtype=np.float32),
        "tiny_1e-5": np.full((2, dim), 1e-5, dtype=np.float32),
        "tiny_1e-4": np.full((2, dim), 1e-4, dtype=np.float32),
        "tiny_1e-3": np.full((2, dim), 1e-3, dtype=np.float32),
        "spiky_1344": rng.normal(0.0, 0.1, (2, dim)).astype(np.float32),
        "near_inf_30000": rng.normal(0.0, 0.1, (2, dim)).astype(np.float32),
    }
    edge_cases["spiky_1344"][:, 0] = 1344.0
    edge_cases["near_inf_30000"][:, 0] = 30000.0

    rms_summary: dict[str, Any] = {}
    for name, vec in edge_cases.items():
        y = rms_norm_m2_c4_fixed(vec, w0)
        nf = int(np.sum(~np.isfinite(y)))
        nz_in = np.max(np.abs(ane_fp16_ftz(vec)), axis=-1) > 0.0
        col = int(np.sum(nz_in & (np.max(np.abs(y), axis=-1) == 0.0)))
        if nf != 0 or col != 0:
            raise AssertionError(f"M2_c4_fixed RMSNorm failed on {name}: nf={nf}, col={col}")
        rms_summary[name] = {"nonfinite": nf, "collapsed": col}

    # 2. Host 2D RoPE wpos >= 2048 (Anemll#60)
    cos_9k, sin_9k = compute_host_2d_rope_cos_sin_fp16(3, 3063, rope_dim=32)
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, 32, 2, dtype=np.float64) / 32))
    hpos = np.broadcast_to(np.arange(3, dtype=np.float64)[:, None], (3, 3063))
    wpos = np.broadcast_to(np.arange(3063, dtype=np.float64)[None, :], (3, 3063))
    freqs = (np.stack([hpos, wpos], axis=-1).reshape(-1, 2, 1) * inv_freq).reshape(-1, 32)
    rope_max_err = max(
        float(np.max(np.abs(cos_9k.reshape(-1, 32).astype(np.float64) - np.cos(freqs)))),
        float(np.max(np.abs(sin_9k.reshape(-1, 32).astype(np.float64) - np.sin(freqs)))),
    )
    if rope_max_err > 5e-4:
        raise AssertionError(f"Host 2D RoPE max_err={rope_max_err} > 5e-4")

    # 3. Activations & MIL emission check
    xs = np.linspace(-200.0, 200.0, 4096, dtype=np.float32)
    silu_xs = silu_ane_fp16_safe(xs)
    if not np.all(np.isfinite(silu_xs)):
        raise AssertionError("silu_ane_fp16_safe produced non-finite values")
    if float(np.max(np.abs(silu_ane_fp16_safe(np.array([-200.0, -2000.0], dtype=np.float32))))) >= 1e-6:
        raise AssertionError("silu_ane_fp16_safe leaked non-zero value on large negative input")
    if not np.all(np.isfinite(gelu_ane_fp16_safe(xs))):
        raise AssertionError("gelu_ane_fp16_safe produced non-finite values")

    # Tiny synthetic MIL generation check (fused + dense + aligner + patch_embed + vnorm)
    d_t, h_t, inter_t, s_t = 64, 4, 128, 36
    pe_mil, pe_blob = build_m2_c4_fixed_patch_embed_mil(
        rng.normal(0, 0.05, (d_t, 12)).astype(np.float32),
        np.zeros((d_t,), dtype=np.float32),
        s_t,
    )
    blk_arrs: dict[str, np.ndarray] = {
        "n1": np.ones((d_t,), dtype=np.float32),
        "wqkv_w": rng.normal(0, 0.05, (3 * d_t, d_t)).astype(np.float32),
        "wqkv_b": np.zeros((3 * d_t,), dtype=np.float32),
        "wo_w": rng.normal(0, 0.05, (d_t, d_t)).astype(np.float32),
        "wo_b": np.zeros((d_t,), dtype=np.float32),
        "n2": np.ones((d_t,), dtype=np.float32),
        "w1_w": rng.normal(0, 0.05, (2 * inter_t, d_t)).astype(np.float32),
        "w2_w": rng.normal(0, 0.05, (d_t, inter_t)).astype(np.float32),
    }
    bf_mil, bf_blob = build_m2_c4_fixed_block_mil(**blk_arrs, seq_len=s_t, n_heads=h_t, use_fused_sdpa=True)
    bd_mil, bd_blob = build_m2_c4_fixed_block_mil(**blk_arrs, seq_len=s_t, n_heads=h_t, use_fused_sdpa=False)
    vn_mil, vn_blob = build_m2_c4_fixed_final_norm_mil(np.ones((d_t,), dtype=np.float32), s_t)
    al_mil, al_blob = build_m2_c4_fixed_aligner_mil(
        rng.normal(0, 0.05, (128, d_t * 9)).astype(np.float32),
        np.zeros((128,), dtype=np.float32),
        rng.normal(0, 0.05, (128, 128)).astype(np.float32),
        np.zeros((128,), dtype=np.float32),
        4,
    )
    def _require(cond: bool, msg: str) -> None:
        if not cond:
            raise AssertionError(msg)

    _require("scaled_dot_product_attention" in bf_mil and "sshift" in bd_mil, "MIL attention ops missing")
    _require("pe_xmsafe = maximum(" in pe_mil and "w2_unex1 = real_div(" in bf_mil, "MIL overflow guards missing")
    _require('name=string("qk_u2")' in bd_mil, "dense SDPA dynamic Q*K^T unscale missing")
    _require(all(len(b) > 64 for b in (pe_blob, bf_blob, bd_blob, vn_blob, al_blob)), "empty MIL weight blob")

    # 4. Dual-Regime S_max_ane Policy checks
    p_def = AneViTRoutingPolicy()
    _require(not p_def.active and p_def.select_backend_for_grids([(39, 39)]) == VISION_BACKEND_GPU_BF16, "default policy must be OFF")
    p_dense = AneViTRoutingPolicy(enabled=True, w0_5_verified=True, fused_sdpa_available=False)
    _require(p_dense.s_max_ane == S_MAX_ANE_DENSE_16H, "dense S_max_ane mismatch")
    _require(p_dense.select_backend_for_grids([(32, 32)]) == VISION_BACKEND_ANE_M2, "dense 1024 should route ANE")
    _require(p_dense.select_backend_for_grids([(39, 39)]) == VISION_BACKEND_GPU_BF16, "dense 1521 should route GPU")
    p_fused = AneViTRoutingPolicy(
        enabled=True, w0_5_verified=True, fused_sdpa_available=True, s_max_ane_fused=S_MAX_ANE_FUSED_CEILING
    )
    _require(p_fused.s_max_ane == S_MAX_ANE_FUSED_CEILING, "fused S_max_ane mismatch")
    _require(p_fused.select_backend_for_grids([(64, 96)]) == VISION_BACKEND_ANE_M2, "fused 6144 should route ANE")
    _require(p_fused.select_backend_for_grids([(96, 96)]) == VISION_BACKEND_GPU_BF16, "fused 9216 should route GPU")

    # 5. Tiny end-to-end M2_c4_fixed CPU reference sanity
    xn, al, col, nf = run_m2_c4_fixed_vit_aligner_cpu_ref(
        rng.normal(0, 0.5, (s_t, 12)).astype(np.float32),
        6,
        6,
        pe_w=rng.normal(0, 0.05, (d_t, 12)).astype(np.float32),
        pe_b=np.zeros((d_t,), dtype=np.float32),
        blocks=[blk_arrs],
        vnorm_w=np.ones((d_t,), dtype=np.float32),
        al_w1=rng.normal(0, 0.05, (128, d_t * 9)).astype(np.float32),
        al_b1=np.zeros((128,), dtype=np.float32),
        al_w2=rng.normal(0, 0.05, (128, 128)).astype(np.float32),
        al_b2=np.zeros((128,), dtype=np.float32),
        n_heads=h_t,
        downsample_ratio=3,
    )
    _require(xn.shape == (36, d_t) and al.shape == (4, 128) and col == 0 and nf == 0, "M2 CPU ref output invalid")
    _require(aligner_spatial_merge_np(xn, 6, 6, 3).shape == (4, d_t * 9), "aligner spatial merge shape mismatch")

    receipt = {
        "script": "verify_np12_w05_fifo",
        "mode": "cpu_verify_only",
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "rmsnorm_edges": rms_summary,
        "rope_wpos_3063_max_err": round(rope_max_err, 6),
        "s_max_ane_defaults": {
            "dense_16h": S_MAX_ANE_DENSE_16H,
            "fused_default": S_MAX_ANE_FUSED_DEFAULT,
            "fused_ceiling": S_MAX_ANE_FUSED_CEILING,
        },
        "mil_bytes": {
            "patch_embed": len(pe_mil),
            "block_fused": len(bf_mil),
            "block_dense": len(bd_mil),
            "final_norm": len(vn_mil),
            "aligner": len(al_mil),
        },
    }
    sha = _atomic_write_json(out_path, receipt)
    print(f"[verify_np12_w05_fifo] CPU_VERIFY_ONLY PASS in {receipt['elapsed_s']}s -> {out_path} ({sha[:16]})")
    return 0


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).reshape(-1)
    b64 = np.asarray(b, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(a64))
    nb = float(np.linalg.norm(b64))
    if na < 1e-30 and nb < 1e-30:
        return 1.0
    if na < 1e-30 or nb < 1e-30:
        return 0.0
    return float(np.dot(a64, b64) / (na * nb))


def _snapshot_vm_stat() -> dict[str, int | float] | None:
    """Capture macOS vm_stat pageouts, swapouts, and compressor GiB (None if incomplete)."""
    try:
        out = subprocess.check_output(["/usr/bin/vm_stat"], text=True, stderr=subprocess.DEVNULL)
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    page_size = 16384
    m = re.search(r"page size of (\d+) bytes", out)
    if m is not None:
        page_size = int(m.group(1))
    counts: dict[str, int] = {}
    for line in out.splitlines():
        for label, key in (
            ("Pageouts", "pageouts"),
            ("Swapouts", "swapouts"),
            ("Pages occupied by compressor", "compressor_pages"),
        ):
            if line.startswith(f"{label}:"):
                val = line.split(":", 1)[1].strip().rstrip(".")
                if val.isdigit():
                    counts[key] = int(val)
    if not all(k in counts for k in ("pageouts", "swapouts", "compressor_pages")):
        return None
    return {
        "pageouts": counts["pageouts"],
        "swapouts": counts["swapouts"],
        "compressor_gib": (counts["compressor_pages"] * page_size) / float(1024**3),
    }


def _check_ane_multi_io_in_child() -> bool:
    probe_code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from omlx.custom_kernels.quant_matmul import ane; "
        "sys.exit(0 if ane.ane_multi_io_available() else 1)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code, str(REPO_ROOT)],
        cwd=str(REPO_ROOT),
        check=False,
    )
    return proc.returncode == 0


def _ensure_quant_matmul_ane_ext() -> None:
    """Verify quant_matmul._ext in a clean child process; rebuild with --with-custom-kernel if missing."""
    if not _check_ane_multi_io_in_child():
        subprocess.check_call(
            [sys.executable, "setup.py", "--with-custom-kernel", "build_ext", "--inplace"],
            cwd=str(REPO_ROOT),
        )
        if not _check_ane_multi_io_in_child():
            raise RuntimeError(
                "quant_matmul._ext rebuilt with --with-custom-kernel yet ane_multi_io_available() is still False"
            )
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from omlx.custom_kernels.quant_matmul import ane as ane_mod

    if not ane_mod.ane_multi_io_available():
        raise RuntimeError(
            "quant_matmul._ext check passed in child process yet ane_multi_io_available() is False in parent"
        )


def _load_real_compact_vit_weights(model_path: Path) -> dict[str, Any]:
    """Load real DeepSeek-V4.1 patch_embed, block 0, final norm, and aligner weights on CPU."""
    import contextlib
    import mmap
    import struct

    idx = json.loads((model_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx["weight_map"]
    handles: dict[str, tuple[mmap.mmap, int, dict[str, Any]]] = {}
    with contextlib.ExitStack() as stack:
        def _load_f32(key: str) -> np.ndarray:
            sh = weight_map[key]
            if sh not in handles:
                fh = stack.enter_context((model_path / sh).open("rb"))
                mm = stack.enter_context(mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ))
                hl = struct.unpack_from("<Q", mm, 0)[0]
                hdr = json.loads(mm[8 : 8 + hl].decode("utf-8"))
                handles[sh] = (mm, 8 + hl, hdr)
            mm, base, hdr = handles[sh]
            info = hdr[key]
            raw = mm[base + info["data_offsets"][0] : base + info["data_offsets"][1]]
            if info["dtype"] == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16)
                arr = (u16.astype(np.uint32) << 16).view(np.float32)
            elif info["dtype"] == "F32":
                arr = np.frombuffer(raw, dtype=np.float32)
            elif info["dtype"] == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            else:
                raise ValueError(
                    f"Unsupported safetensors dtype {info['dtype']!r} for {key}"
                )
            return arr.reshape(tuple(info["shape"])).copy()

        return {
            "pe_w": _load_f32("vision.patch_embed.proj.weight"),
            "pe_b": _load_f32("vision.patch_embed.proj.bias"),
            "vnorm_w": _load_f32("vision.norm.weight"),
            "al_w1": _load_f32("aligner.w1.weight"),
            "al_b1": _load_f32("aligner.w1.bias"),
            "al_w2": _load_f32("aligner.w2.weight"),
            "al_b2": _load_f32("aligner.w2.bias"),
            "block0": {
                "n1": _load_f32("vision.blocks.0.norm1.weight"),
                "wqkv_w": _load_f32("vision.blocks.0.attn.wqkv.weight"),
                "wqkv_b": _load_f32("vision.blocks.0.attn.wqkv.bias"),
                "wo_w": _load_f32("vision.blocks.0.attn.wo.weight"),
                "wo_b": _load_f32("vision.blocks.0.attn.wo.bias"),
                "n2": _load_f32("vision.blocks.0.norm2.weight"),
                "w1_w": _load_f32("vision.blocks.0.ffn.w1.weight"),
                "w2_w": _load_f32("vision.blocks.0.ffn.w2.weight"),
            },
        }


def _verify_production_ane_executor_live(
    model_path: Path,
    *,
    compile_fn: Any = None,
    weights: dict[str, Any] | None = None,
    check_vm_stat: bool = False,
) -> dict[str, Any]:
    """Execute production ane_vit.py MIL builders live through DualAneVisionExecutor (dies 1 & 2)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from types import SimpleNamespace

    import mlx.core as mx

    from omlx.patches.deepseek_v41.ane_vit import (
        AneViTRoutingPolicy,
        DualAneVisionExecutor,
        run_m2_c4_fixed_vit_aligner_cpu_ref,
    )

    w = weights if weights is not None else _load_real_compact_vit_weights(model_path)
    blk = w["block0"]
    n_h, n_w, ratio = 12, 12, 3
    dim = int(w["pe_w"].shape[0])
    n_heads = max(1, dim // 64)
    in_patch_dim = int(w["pe_w"].shape[1])

    def _lin(wt: np.ndarray, bi: np.ndarray | None = None) -> Any:
        ns = SimpleNamespace(weight=mx.array(wt, dtype=mx.float32))
        if bi is not None:
            ns.bias = mx.array(bi, dtype=mx.float32)
        return ns

    vision_mod = SimpleNamespace(
        patch_embed=SimpleNamespace(proj=_lin(w["pe_w"], w["pe_b"])),
        blocks=[
            SimpleNamespace(
                norm1=SimpleNamespace(weight=mx.array(blk["n1"], dtype=mx.float32)),
                attn=SimpleNamespace(
                    n_heads=n_heads,
                    wqkv=_lin(blk["wqkv_w"], blk["wqkv_b"]),
                    wo=_lin(blk["wo_w"], blk["wo_b"]),
                ),
                norm2=SimpleNamespace(weight=mx.array(blk["n2"], dtype=mx.float32)),
                ffn=SimpleNamespace(w1=_lin(blk["w1_w"]), w2=_lin(blk["w2_w"])),
            )
        ],
        norm=SimpleNamespace(weight=mx.array(w["vnorm_w"], dtype=mx.float32)),
        rope_theta=10000.0,
    )
    aligner_mod = SimpleNamespace(
        w1=_lin(w["al_w1"], w["al_b1"]),
        w2=_lin(w["al_w2"], w["al_b2"]),
        downsample_ratio=ratio,
    )
    rng = np.random.default_rng(20261229)
    patches = rng.uniform(-0.8, 0.8, (n_h * n_w, in_patch_dim)).astype(np.float32)
    _, ref_al, ref_col, ref_nf = run_m2_c4_fixed_vit_aligner_cpu_ref(
        patches,
        n_h,
        n_w,
        pe_w=w["pe_w"],
        pe_b=w["pe_b"],
        blocks=[blk],
        vnorm_w=w["vnorm_w"],
        al_w1=w["al_w1"],
        al_b1=w["al_b1"],
        al_w2=w["al_w2"],
        al_b2=w["al_b2"],
        n_heads=n_heads,
        downsample_ratio=ratio,
    )
    if ref_col != 0 or ref_nf != 0:
        raise RuntimeError(f"Production M2 CPU ref failed: col={ref_col}, nf={ref_nf}")

    vm_before = _snapshot_vm_stat()
    results: dict[str, Any] = {}
    for mode_name, fused_ok in (("fused_sdpa", True), ("dense_16h", False)):
        policy = AneViTRoutingPolicy(
            enabled=True,
            w0_5_verified=True,
            fused_sdpa_available=fused_ok,
        )
        exe = DualAneVisionExecutor(
            vision_mod, aligner_mod, policy=policy, compile_fn=compile_fn
        )
        try:
            mode_dies: dict[str, Any] = {}
            for die_id in (1, 2):
                out_al = exe.encode_single_image_on_die(patches, n_h, n_w, die_id=die_id)
                nf = int(np.sum(~np.isfinite(out_al)))
                rel = _rel_l2(out_al, ref_al)
                cs = _cos_sim(out_al, ref_al)
                if nf != 0 or rel >= 0.02 or cs <= 0.999:
                    raise RuntimeError(
                        f"Production ANE executor parity failed ({mode_name} die={die_id}): "
                        f"nf={nf}, rel_l2={rel:.6f}, cos={cs:.6f}"
                    )
                mode_dies[f"die{die_id}"] = {
                    "nonfinite": nf,
                    "rel_l2_vs_m2_cpu_ref": round(rel, 6),
                    "cos_vs_m2_cpu_ref": round(cs, 7),
                }
            results[mode_name] = mode_dies
        finally:
            exe.close()
    vm_after = _snapshot_vm_stat()
    vm_delta: dict[str, int] | None = None
    comp_delta_gib: float | None = None
    comp_abs_gib: float | None = None
    if check_vm_stat and (vm_before is None or vm_after is None):
        raise RuntimeError(
            f"Production ANE executor vm_stat snapshot unavailable: before={vm_before!r}, after={vm_after!r}"
        )
    if vm_before is not None and vm_after is not None:
        vm_delta = {
            "pageouts": int(vm_after["pageouts"] - vm_before["pageouts"]),
            "swapouts": int(vm_after["swapouts"] - vm_before["swapouts"]),
        }
        comp_delta_gib = float(vm_after["compressor_gib"] - vm_before["compressor_gib"])
        comp_abs_gib = float(vm_after["compressor_gib"])
        if check_vm_stat and not (
            vm_delta["pageouts"] == 0
            and vm_delta["swapouts"] == 0
            and comp_delta_gib <= 2.0
            and comp_abs_gib <= 16.0
        ):
            raise RuntimeError(
                "Production ANE executor VM pressure detected: "
                f"delta={vm_delta!r}, comp_delta_gib={comp_delta_gib:.4f}, comp_abs_gib={comp_abs_gib:.4f}"
            )
    results["vm_stat"] = {
        "before": vm_before,
        "after": vm_after,
        "delta": vm_delta,
        "comp_delta_gib": comp_delta_gib,
        "comp_abs_gib": comp_abs_gib,
    }
    return results


def _validate_w05_results_fail_closed(w05_data: dict[str, Any]) -> None:
    """Fail closed unless every mandatory W0-5 Gate 2 check passed strictly."""
    if w05_data.get("status") != "PASS":
        raise RuntimeError(f"W0-5 status != PASS: {w05_data.get('status')!r}")
    vm = w05_data.get("vm_guard") or {}
    if vm.get("vm_guard_ok") is not True:
        raise RuntimeError(f"W0-5 vm_guard_ok != True: {vm!r}")
    mil = w05_data.get("items_6_and_8_dual_ane_mil_clpc") or {}
    if mil.get("clpc_rootless_available") is not True:
        raise RuntimeError(f"W0-5 clpc_rootless_available != True: {mil!r}")
    if (
        int(mil.get("s_max_ane_fused_sdpa", 0)) <= 0
        and int(mil.get("s_max_ane_dense_16h", 0)) <= 0
    ):
        raise RuntimeError(f"W0-5 both fused and dense ANE SDPA failed: {mil!r}")
    rope = w05_data.get("item_7_anemll60_2d_rope") or {}
    if rope.get("all_host_iosurface_pass") is not True:
        raise RuntimeError(f"W0-5 Anemll#60 2D RoPE failed: {rope!r}")
    cache_audit = w05_data.get("item_10a_vision_cache_10_breaks") or {}
    if int(cache_audit.get("remaining_np12_breaks_to_fix", 1)) != 0:
        raise RuntimeError(f"W0-5 10-break cache audit incomplete: {cache_audit!r}")
    sweep = w05_data.get("items_1_to_5_vit_aligner_sweep")
    if not isinstance(sweep, dict) or not sweep:
        raise RuntimeError("W0-5 items_1_to_5_vit_aligner_sweep missing or empty")
    for shape_key, images in sweep.items():
        if not isinstance(images, dict) or not images:
            raise RuntimeError(f"W0-5 sweep shape empty: {shape_key}")
        for img_name, metrics in images.items():
            for part_key in ("vit_dual_parity", "aligner_dual_parity"):
                part = (metrics or {}).get(part_key) or {}
                if (
                    int(part.get("collapsed", -1)) != 0
                    or int(part.get("nonfinite", -1)) != 0
                    or part.get("dual_parity_pass") is not True
                ):
                    raise RuntimeError(
                        f"W0-5 dual parity failed at {shape_key}/{img_name}/{part_key}: {part!r}"
                    )
    uma = w05_data.get("item_9_b3_to_b7_uma_droop")
    if not isinstance(uma, dict) or not uma:
        raise RuntimeError(
            f"W0-5 item_9_b3_to_b7_uma_droop missing or empty: {uma!r}"
        )
    mm = w05_data.get("item_10b_40l_multimodal_gate2_kld") or {}
    m2_gate2 = (mm.get("m2_vs_fp32_ref") or {}).get("gate2") or {}
    if m2_gate2.get("gate2_option_a_pass") is not True:
        raise RuntimeError(f"W0-5 40L multimodal Gate 2 KLD failed: {m2_gate2!r}")


def run_phase_b_live(args: argparse.Namespace) -> int:
    """Phase B live Dual-ANE + 40L multimodal W0-5 execution (invoked inside FIFO slot)."""
    t0 = time.perf_counter()
    # 0. Ensure native quant_matmul._ext exposes multi-IO ANE compiler
    _ensure_quant_matmul_ane_ext()

    # 1. Verify production NP-12 10-break VisionFeatureSSDCache unit suite
    pytest_rc = subprocess.call(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            str(REPO_ROOT / "tests" / "test_np12_vision_cache_cpu.py"),
            str(REPO_ROOT / "tests" / "test_np12_vision_cache_ane_vit.py"),
            str(REPO_ROOT / "tests" / "test_vision_feature_cache.py"),
            str(REPO_ROOT / "tests" / "test_vlm_cached_vision_inputs.py"),
            str(REPO_ROOT / "tests" / "test_vlm_partial_vision_encode.py"),
        ],
        cwd=str(REPO_ROOT),
    )
    if pytest_rc != 0:
        raise RuntimeError(f"NP-12 unit/cache verification failed rc={pytest_rc}")

    # 2. Execute production ane_vit.py MIL builders live through DualAneVisionExecutor (dies 1 & 2)
    prod_exec_res = _verify_production_ane_executor_live(
        Path(args.model_path), check_vm_stat=True
    )

    # 3. Run 10-item W0-5 Gate 2 suite targeting this NP-12 worktree with explicit --build-dir
    w05_out = Path(args.out).parent / "w0_5_np12_live_results.json"
    cmd = [
        sys.executable,
        str(args.w05_script),
        "--model-path",
        str(args.model_path),
        "--launchpad-root",
        str(REPO_ROOT),
        "--build-dir",
        str(args.build_dir),
        "--mil-probe-bin",
        str(args.mil_probe_bin),
        "--ane-reps",
        str(args.ane_reps),
        "--out",
        str(w05_out),
    ]
    subprocess.check_call(cmd)
    w05_data = json.loads(w05_out.read_text(encoding="utf-8"))
    _validate_w05_results_fail_closed(w05_data)

    summary = {
        "script": "verify_np12_w05_fifo",
        "mode": "phase_b_live",
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "production_ane_executor_live": prod_exec_res,
        "w0_5_results_path": str(w05_out),
        "w0_5_summary": {
            k: w05_data.get(k)
            for k in (
                "status",
                "items_1_to_5_vit_aligner_sweep",
                "items_6_and_8_dual_ane_mil_clpc",
                "item_7_anemll60_2d_rope",
                "item_9_b3_to_b7_uma_droop",
                "item_10a_vision_cache_10_breaks",
                "item_10b_40l_multimodal_gate2_kld",
                "vm_guard",
            )
            if k in w05_data
        },
    }
    sha = _atomic_write_json(Path(args.out), summary)
    print(f"[verify_np12_w05_fifo] PHASE B PASS -> {args.out} ({sha[:16]})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="NP-12 VisionCache + Dual-ANE ViT FIFO verification")
    ap.add_argument("--cpu-verify-only", action="store_true")
    ap.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--build-dir", type=Path, default=REPO_ROOT / "build")
    ap.add_argument("--w05-script", type=Path, default=DEFAULT_W05_SCRIPT)
    ap.add_argument("--mil-probe-bin", type=Path, default=DEFAULT_W05_MIL_BIN)
    ap.add_argument("--ane-reps", type=int, default=15)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(tempfile.gettempdir()) / "np12_w05_verify.json",
    )
    args = ap.parse_args()
    if args.cpu_verify_only:
        return run_cpu_verify_only(args.out)
    return run_phase_b_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
