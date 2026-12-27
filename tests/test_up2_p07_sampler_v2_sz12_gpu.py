# SPDX-License-Identifier: MIT
"""FIFO-gated Metal 4.1 GPU parity suite for UP2-P7 (run strictly via .fifo_queue!).

Compiles p7_head_embed_engram.metal and p9_dspark_q4_mtp.metal live via MTL4Compiler
(MTLLanguageVersion4_1 + MTLMathModeSafe) with an explicit MTLResidencySet and verifies:
  1. p7_head_sz12_bm64_32_asym_8sg_dram (M=72, B_pad=96) &
     p7_head_sz12_bm128_32_asym_8sg_dram (M=144, B_pad=160) &
     p7_head_sz12_bm128_64_asym_8sg_dram (M=160, B_pad=192) with kP7FlagGuardM canary tail check!
  2. p7_head_sz12_bm64_bn64_fused_topk + p7_head_sz12_fused_topk_merge (16,384 B union +
     SLC-hot device local_topk[K] -> exact [B, K] + df64 LSE vs FP64 oracle).
  3. All 3 tiers of p9_filter_logits_v2 (Tier 0 BN=128/BN=64, Tier 1 1,024-elem bitonic +
     512-merge, Tier 2 4-stage 2^40 radix + CW-10 df64_exp) vs FP64 oracle, including:
       - prob == 1.0 (q40 == 2^40) clamping into bin 1023
       - tokens differing in low bits 9..2 (bin_mask = 1023u across all 4 rounds)
       - kSparseOverflowSentinel dense masking fallback (FIXABLE-4)
       - tie preservation gate (FIXABLE-5)
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _expand_includes(src: str, base_dir: Path, seen: set[Path] | None = None) -> str:
    if seen is None:
        seen = set()
    out: list[str] = []
    for line in src.splitlines():
        s = line.lstrip()
        if s.startswith('#include "') and s.endswith('"'):
            rel = s.split('"', 2)[1]
            target = (base_dir / rel).resolve()
            if target in seen:
                continue
            inc_src = target.read_text()
            if "#pragma once" in inc_src:
                seen.add(target)
            out.append(_expand_includes(inc_src, target.parent, seen))
            continue
        if s.startswith("#pragma once"):
            continue
        out.append(line)
    return "\n".join(out)


def _pack_splitzip12_py(w_bf16: np.ndarray, exp_base: int = 112):
    """Exact CPU SplitZip-12b packer matching splitzip12_pack.cpp (BN=64, BK=64)."""
    n_rows, k_cols = w_bf16.shape
    sm_u8 = np.zeros((n_rows, k_cols), dtype=np.uint8)
    exp4_pk = np.zeros((n_rows, k_cols // 2), dtype=np.uint8)
    n_nt = n_rows // 64
    n_kt = k_cols // 64
    tile_escs: list[list[int]] = [[] for _ in range(n_nt * n_kt)]
    for r in range(n_rows):
        for k in range(0, k_cols, 2):
            vals = (int(w_bf16[r, k]), int(w_bf16[r, k + 1]))
            codes = []
            for j, b in enumerate(vals):
                s = (b >> 15) & 1
                e = (b >> 7) & 0xFF
                m = b & 0x7F
                c = e - exp_base
                if 0 <= c <= 14:
                    sm_u8[r, k + j] = (s << 7) | m
                    codes.append(c)
                else:
                    sm_u8[r, k + j] = 0
                    codes.append(15)
                    ti = (r // 64) * n_kt + ((k + j) // 64)
                    loc = ((r & 63) << 6) | ((k + j) & 63)
                    tile_escs[ti].append((b << 16) | loc)
            exp4_pk[r, k // 2] = codes[0] | (codes[1] << 4)
    tile_esc_off = np.zeros(n_nt * n_kt + 1, dtype=np.uint32)
    flat_val: list[int] = []
    for ti, es in enumerate(tile_escs):
        tile_esc_off[ti] = len(flat_val)
        flat_val.extend(es)
    tile_esc_off[n_nt * n_kt] = len(flat_val)
    tile_esc_val = np.array(flat_val if flat_val else [0], dtype=np.uint32)
    return sm_u8, exp4_pk, tile_esc_off, tile_esc_val


def _bf16_bits_from_f32(x: np.ndarray) -> np.ndarray:
    u32 = x.astype(np.float32).view(np.uint32)
    u32 = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return (u32 >> np.uint32(16)).astype(np.uint16)


def _f32_from_bf16_bits(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _mtl4_session():
    """Creates a live Metal 4.1 MTLDevice, MTL4CommandQueue, MTL4Compiler, and MTLResidencySet."""
    import Metal  # type: ignore[import-not-found]
    import objc  # type: ignore[import-not-found]

    dev = Metal.MTLCreateSystemDefaultDevice()
    assert dev is not None, "Metal device unavailable inside FIFO GPU test"
    q4 = dev.newMTL4CommandQueue()
    cd = Metal.MTL4CompilerDescriptor.new()
    comp = dev.newCompilerWithDescriptor_error_(cd, None)[0]
    rsd = Metal.MTLResidencySetDescriptor.new()
    rsd.setInitialCapacity_(64)
    rset = dev.newResidencySetWithDescriptor_error_(rsd, None)[0]
    q4.addResidencySet_(rset)
    ev = dev.newSharedEvent()
    return Metal, objc, dev, q4, comp, rset, ev


def _compile_mtl4_lib(Metal, comp, shader_path: Path):
    src = _expand_includes(shader_path.read_text(), shader_path.parent)
    opts = Metal.MTLCompileOptions.new()
    opts.setLanguageVersion_(Metal.MTLLanguageVersion4_1)
    opts.setMathMode_(Metal.MTLMathModeSafe)
    ld = Metal.MTL4LibraryDescriptor.new()
    ld.setSource_(src)
    ld.setOptions_(opts)
    lib, err = comp.newLibraryWithDescriptor_error_(ld, None)
    assert lib is not None, f"Metal 4.1 compile failed for {shader_path.name}: {err}"
    return lib


def _make_pso(Metal, comp, lib, name: str):
    fd = Metal.MTL4LibraryFunctionDescriptor.new()
    fd.setLibrary_(lib)
    fd.setName_(name)
    pd = Metal.MTL4ComputePipelineDescriptor.new()
    pd.setComputeFunctionDescriptor_(fd)
    pd.setThreadGroupSizeIsMultipleOfThreadExecutionWidth_(True)
    pso, err = comp.newComputePipelineStateWithDescriptor_compilerTaskOptions_error_(pd, None, None)
    assert pso is not None, f"PSO compile failed for {name}: {err}"
    return pso


def _alloc_buf(Metal, dev, rset, arr: np.ndarray):
    nbytes = max(int(arr.nbytes), 64)
    buf = dev.newBufferWithLength_options_(nbytes, Metal.MTLResourceStorageModeShared)
    mv = buf.contents().as_buffer(nbytes)
    mv[:arr.nbytes] = arr.tobytes()
    rset.addAllocation_(buf)
    return buf


def _read_buf(buf, dtype, count: int) -> np.ndarray:
    nbytes = count * np.dtype(dtype).itemsize
    mv = buf.contents().as_buffer(nbytes)
    return np.frombuffer(bytes(mv[:nbytes]), dtype=dtype).copy()


def _dispatch_one_cb(Metal, dev, q4, rset, ev, ev_val: int, encode_fn):
    rset.commit()
    rset.requestResidency()
    alloc = dev.newCommandAllocator()
    cb = dev.newCommandBuffer()
    atd = Metal.MTL4ArgumentTableDescriptor.new()
    atd.setMaxBufferBindCount_(31)
    at = dev.newArgumentTableWithDescriptor_error_(atd, None)[0]
    cb.beginCommandBufferWithAllocator_(alloc)
    enc = cb.computeCommandEncoder()
    enc.setArgumentTable_(at)
    encode_fn(enc, at)
    enc.endEncoding()
    cb.endCommandBuffer()
    q4.commit_count_([cb], 1)
    q4.signalEvent_value_(ev, ev_val)
    ok = ev.waitUntilSignaledValue_timeoutMS_(ev_val, 30000)
    assert ok, "MTL4CommandBuffer timed out"


def test_up2_p07_sz12_asym_guard_m_and_fused_topk_gpu():
    Metal, _objc, dev, q4, comp, rset, ev = _mtl4_session()
    p7_lib = _compile_mtl4_lib(Metal, comp, NATIVE_ROOT / "shaders" / "p7_head_embed_engram.metal")

    rng = np.random.default_rng(42)
    N, K = 256, 128
    w_bf = _bf16_bits_from_f32((rng.standard_normal((N, K)) * 0.2).astype(np.float32))
    w_f32 = _f32_from_bf16_bits(w_bf)
    sm_u8, exp4_pk, tile_esc_off, tile_esc_val = _pack_splitzip12_py(w_bf, exp_base=112)

    b_sm = _alloc_buf(Metal, dev, rset, sm_u8)
    b_ep = _alloc_buf(Metal, dev, rset, exp4_pk)
    b_to = _alloc_buf(Metal, dev, rset, tile_esc_off)
    b_tv = _alloc_buf(Metal, dev, rset, tile_esc_val)

    ev_val = 0
    # 1. Verify bm64_32 (M=72, B_pad=96), bm128_32 (M=144, B_pad=160), bm128_64 (M=160, B_pad=192) + GUARD_M canary
    for pso_name, m_true, b_pad in [
        ("p7_head_sz12_bm64_32_asym_8sg_dram", 72, 96),
        ("p7_head_sz12_bm128_32_asym_8sg_dram", 144, 160),
        ("p7_head_sz12_bm128_64_asym_8sg_dram", 160, 192),
    ]:
        pso = _make_pso(Metal, comp, p7_lib, pso_name)
        x_bf = np.zeros((b_pad, K), dtype=np.uint16)
        x_bf[:m_true] = _bf16_bits_from_f32((rng.standard_normal((m_true, K)) * 0.3).astype(np.float32))
        x_f32 = _f32_from_bf16_bits(x_bf[:m_true])
        y_init = np.full((b_pad, N), -777.0, dtype=np.float32)
        params = np.array([m_true, b_pad, N, K, 112, N // 64, 1, 0], dtype=np.uint32)  # flags=kP7FlagGuardM

        b_x = _alloc_buf(Metal, dev, rset, x_bf)
        b_y = _alloc_buf(Metal, dev, rset, y_init)
        b_p = _alloc_buf(Metal, dev, rset, params)

        ev_val += 1

        def _enc(enc, at, _pso=pso, _bx=b_x, _by=b_y, _bp=b_p):
            at.setAddress_atIndex_(_bx.gpuAddress(), 0)
            at.setAddress_atIndex_(b_sm.gpuAddress(), 1)
            at.setAddress_atIndex_(b_ep.gpuAddress(), 2)
            at.setAddress_atIndex_(b_to.gpuAddress(), 3)
            at.setAddress_atIndex_(b_tv.gpuAddress(), 4)
            at.setAddress_atIndex_(_by.gpuAddress(), 5)
            at.setAddress_atIndex_(_bp.gpuAddress(), 6)
            enc.setComputePipelineState_(_pso)
            enc.dispatchThreadgroups_threadsPerThreadgroup_((N // 64, 1, 1), (256, 1, 1))

        _dispatch_one_cb(Metal, dev, q4, rset, ev, ev_val, _enc)
        got = _read_buf(b_y, np.float32, b_pad * N).reshape(b_pad, N)
        ref = x_f32.astype(np.float64) @ w_f32.astype(np.float64).T
        assert np.max(np.abs(got[:m_true] - ref)) < 1e-3, f"{pso_name} parity error"
        assert np.all(got[m_true:] == -777.0), f"{pso_name} GUARD_M wrote past row {m_true}!"

    # 2. Verify fused SZ12 BM=64,BN=64 top-K + cross-tgid_x merge kernel vs FP64 oracle
    pso_fk = _make_pso(Metal, comp, p7_lib, "p7_head_sz12_bm64_bn64_fused_topk")
    pso_mg = _make_pso(Metal, comp, p7_lib, "p7_head_sz12_fused_topk_merge")
    m_fk, b_pad_fk, gx, k_fk = 72, 128, 4, 20
    x_bf = np.zeros((b_pad_fk, K), dtype=np.uint16)
    x_bf[:m_fk] = _bf16_bits_from_f32((rng.standard_normal((m_fk, K)) * 0.3).astype(np.float32))
    ref_logits = _f32_from_bf16_bits(x_bf[:m_fk]).astype(np.float64) @ w_f32.astype(np.float64).T
    params_fk = np.array([m_fk, b_pad_fk, N, K, 112, gx, (1 << 4), k_fk], dtype=np.uint32)

    b_x = _alloc_buf(Metal, dev, rset, x_bf)
    b_dk = _alloc_buf(Metal, dev, rset, np.zeros(gx * b_pad_fk * 4 * k_fk, dtype=np.uint32))
    b_di = _alloc_buf(Metal, dev, rset, np.zeros(gx * b_pad_fk * 4 * k_fk, dtype=np.uint32))
    b_ds = _alloc_buf(Metal, dev, rset, np.zeros(gx * b_pad_fk * 4 * 4, dtype=np.float32))
    b_ok = _alloc_buf(Metal, dev, rset, np.zeros(m_fk * k_fk, dtype=np.uint32))
    b_oi = _alloc_buf(Metal, dev, rset, np.zeros(m_fk * k_fk, dtype=np.uint32))
    b_ot = _alloc_buf(Metal, dev, rset, np.zeros(m_fk, dtype=np.uint32))
    b_om = _alloc_buf(Metal, dev, rset, np.zeros(m_fk, dtype=np.float32))
    b_ol = _alloc_buf(Metal, dev, rset, np.zeros(m_fk, dtype=np.float32))
    b_pf = _alloc_buf(Metal, dev, rset, params_fk)

    ev_val += 1

    def _enc_fk(enc, at):
        at.setAddress_atIndex_(b_x.gpuAddress(), 0)
        at.setAddress_atIndex_(b_sm.gpuAddress(), 1)
        at.setAddress_atIndex_(b_ep.gpuAddress(), 2)
        at.setAddress_atIndex_(b_to.gpuAddress(), 3)
        at.setAddress_atIndex_(b_tv.gpuAddress(), 4)
        at.setAddress_atIndex_(b_dk.gpuAddress(), 5)
        at.setAddress_atIndex_(b_di.gpuAddress(), 6)
        at.setAddress_atIndex_(b_ds.gpuAddress(), 7)
        at.setAddress_atIndex_(b_dk.gpuAddress(), 8)
        at.setAddress_atIndex_(b_pf.gpuAddress(), 9)
        enc.setComputePipelineState_(pso_fk)
        enc.dispatchThreadgroups_threadsPerThreadgroup_((gx, 1, 1), (256, 1, 1))
        enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions_(
            Metal.MTLStageDispatch, Metal.MTLStageDispatch, Metal.MTL4VisibilityOptionDevice
        )
        at.setAddress_atIndex_(b_dk.gpuAddress(), 0)
        at.setAddress_atIndex_(b_di.gpuAddress(), 1)
        at.setAddress_atIndex_(b_ds.gpuAddress(), 2)
        at.setAddress_atIndex_(b_ok.gpuAddress(), 3)
        at.setAddress_atIndex_(b_oi.gpuAddress(), 4)
        at.setAddress_atIndex_(b_ot.gpuAddress(), 5)
        at.setAddress_atIndex_(b_om.gpuAddress(), 6)
        at.setAddress_atIndex_(b_ol.gpuAddress(), 7)
        at.setAddress_atIndex_(b_pf.gpuAddress(), 8)
        enc.setComputePipelineState_(pso_mg)
        enc.dispatchThreadgroups_threadsPerThreadgroup_((m_fk, 1, 1), (32, 1, 1))

    _dispatch_one_cb(Metal, dev, q4, rset, ev, ev_val, _enc_fk)
    got_ids = _read_buf(b_oi, np.uint32, m_fk * k_fk).reshape(m_fk, k_fk)
    got_lse = _read_buf(b_ol, np.float32, m_fk)
    for r in range(m_fk):
        ref_top = np.argsort(-ref_logits[r], kind="stable")[:k_fk]
        assert np.array_equal(got_ids[r], ref_top), f"fused top-K mismatch row {r}"
        rm = float(np.max(ref_logits[r]))
        ref_lse = rm + math.log(float(np.sum(np.exp(ref_logits[r] - rm))))
        assert abs(float(got_lse[r]) - ref_lse) < 1e-4, f"fused LSE mismatch row {r}"


def test_up2_p07_p9_filter_v2_all_3_tiers_gpu():
    Metal, _objc, dev, q4, comp, rset, ev = _mtl4_session()
    p9_lib = _compile_mtl4_lib(Metal, comp, NATIVE_ROOT / "shaders" / "p9_dspark_q4_mtp.metal")

    rng = np.random.default_rng(123)
    M, V, S = 2, 2048, 4
    logits = rng.standard_normal((M, V)).astype(np.float32) * 2.0
    logits[0, 17] = 100.0  # prob ~ 1.0 -> exercises q40 == 2^40 clamping (FIXABLE-3)
    logits[1, :6] = np.array([10.0, 9.9, 9.8, 9.7, 9.6, 9.5], dtype=np.float32)

    def pack_params(
        top_k: int,
        top_p: float,
        min_p: float,
        flags: int,
        inv_temp: float = 1.0,
        *,
        num_rows: int = M,
        step: int = 0,
        k_steps: int = 1,
        sample_markov: int = 0,
        min_tokens_to_keep: int = 1,
    ):
        return np.frombuffer(
            struct.pack(
                "<QIIIIIIIIfffII",
                1,
                num_rows,
                V,
                step,
                k_steps,
                top_k,
                min_tokens_to_keep,
                256,
                sample_markov,
                inv_temp,
                top_p,
                min_p,
                flags,
                0,
            )
            + b"\x00" * 4,
            dtype=np.uint8,
        )

    def pack_ext(n_blocks: int, blk_n: int, n_splits: int, sparse_cap: int):
        return np.array([n_blocks, blk_n, n_splits, sparse_cap, (V + 31) // 32, 0, 0, 0], dtype=np.uint32)

    ev_val = 0
    # Tier 1: 1,024-elem bitonic + 512-merge + FIXABLE-4 sparse overflow dense masking check
    pso_t1_p1 = _make_pso(Metal, comp, p9_lib, "p9_filter_v2_tier1_splitv_topk")
    pso_t1_p2 = _make_pso(Metal, comp, p9_lib, "p9_filter_v2_tier1_merge_sample")
    b_log = _alloc_buf(Metal, dev, rset, logits.copy())
    b_sk = _alloc_buf(Metal, dev, rset, np.zeros(M * S * 256, dtype=np.uint32))
    b_si = _alloc_buf(Metal, dev, rset, np.zeros(M * S * 256, dtype=np.uint32))
    b_ss = _alloc_buf(Metal, dev, rset, np.zeros(M * S * 4, dtype=np.float32))
    b_rs = _alloc_buf(Metal, dev, rset, np.zeros(M * 64, dtype=np.uint8))
    b_sd = _alloc_buf(Metal, dev, rset, np.ones(256, dtype=np.uint64))
    b_sl = _alloc_buf(Metal, dev, rset, np.zeros(M, dtype=np.uint16))
    b_ct = _alloc_buf(Metal, dev, rset, np.zeros(M, dtype=np.int32))
    b_ot = _alloc_buf(Metal, dev, rset, np.zeros(M, dtype=np.int32))
    b_ol = _alloc_buf(Metal, dev, rset, np.zeros(M, dtype=np.float32))
    b_op = _alloc_buf(Metal, dev, rset, np.zeros(M, dtype=np.float32))
    b_ro = _alloc_buf(Metal, dev, rset, np.zeros(3 * 8704, dtype=np.uint8))
    b_sp_id = _alloc_buf(Metal, dev, rset, np.zeros(M * 4, dtype=np.uint32))
    b_sp_z = _alloc_buf(Metal, dev, rset, np.zeros(M * 4, dtype=np.float32))
    b_sp_c = _alloc_buf(Metal, dev, rset, np.zeros(M, dtype=np.uint32))
    b_p = _alloc_buf(Metal, dev, rset, pack_params(10, 1.0, 0.0, (1 << 4)))  # sparse_cap=4 < top_k=10 -> sp_ovf!
    b_e = _alloc_buf(Metal, dev, rset, pack_ext(V // 64, 64, S, 4))

    ev_val += 1

    def _enc_t1(enc, at):
        at.setAddress_atIndex_(b_log.gpuAddress(), 0)
        at.setAddress_atIndex_(b_sk.gpuAddress(), 1)
        at.setAddress_atIndex_(b_si.gpuAddress(), 2)
        at.setAddress_atIndex_(b_ss.gpuAddress(), 3)
        at.setAddress_atIndex_(b_sk.gpuAddress(), 4)
        at.setAddress_atIndex_(b_p.gpuAddress(), 5)
        at.setAddress_atIndex_(b_e.gpuAddress(), 6)
        enc.setComputePipelineState_(pso_t1_p1)
        enc.dispatchThreadgroups_threadsPerThreadgroup_((S, M, 1), (256, 1, 1))
        enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions_(
            Metal.MTLStageDispatch, Metal.MTLStageDispatch, Metal.MTL4VisibilityOptionDevice
        )
        at.setAddress_atIndex_(b_log.gpuAddress(), 0)
        at.setAddress_atIndex_(b_sd.gpuAddress(), 1)
        at.setAddress_atIndex_(b_sl.gpuAddress(), 2)
        at.setAddress_atIndex_(b_ct.gpuAddress(), 3)
        at.setAddress_atIndex_(b_ot.gpuAddress(), 4)
        at.setAddress_atIndex_(b_ol.gpuAddress(), 5)
        at.setAddress_atIndex_(b_op.gpuAddress(), 6)
        at.setAddress_atIndex_(b_p.gpuAddress(), 7)
        at.setAddress_atIndex_(b_ro.gpuAddress(), 8)
        at.setAddress_atIndex_(b_sk.gpuAddress(), 10)
        at.setAddress_atIndex_(b_si.gpuAddress(), 11)
        at.setAddress_atIndex_(b_ss.gpuAddress(), 12)
        at.setAddress_atIndex_(b_rs.gpuAddress(), 13)
        at.setAddress_atIndex_(b_sp_id.gpuAddress(), 14)
        at.setAddress_atIndex_(b_sp_z.gpuAddress(), 15)
        at.setAddress_atIndex_(b_sp_c.gpuAddress(), 16)
        at.setAddress_atIndex_(b_e.gpuAddress(), 17)
        enc.setComputePipelineState_(pso_t1_p2)
        enc.dispatchThreadgroups_threadsPerThreadgroup_((M, 1, 1), (32, 1, 1))

    _dispatch_one_cb(Metal, dev, q4, rset, ev, ev_val, _enc_t1)
    sp_cnt = _read_buf(b_sp_c, np.uint32, M)
    masked = _read_buf(b_log, np.float32, M * V).reshape(M, V)
    assert sp_cnt[1] == 0xFFFFFFFF  # overflow sentinel triggered
    assert int(np.sum(np.isfinite(masked[1]))) == 10  # FIXABLE-4: row_logits MUST still be masked!

    # Tier 2: 4-stage 2^40 radix + CW10 df64_exp on row 0 (prob ~ 1.0) & row 1 (top_p=0.95)
    pso_t2_p1 = _make_pso(Metal, comp, p9_lib, "p9_filter_v2_tier2_pass1_stats")
    pso_t2_rx = _make_pso(Metal, comp, p9_lib, "p9_filter_v2_tier2_radix_select")
    pso_t2_bs = _make_pso(Metal, comp, p9_lib, "p9_filter_v2_tier2_bstar_verify")
    pso_t2_fn = _make_pso(Metal, comp, p9_lib, "p9_filter_v2_tier2_final_apply")
    b_log2 = _alloc_buf(Metal, dev, rset, logits.copy())
    b_rh = _alloc_buf(Metal, dev, rset, np.zeros(M * 1024, dtype=np.uint32))
    b_p2 = _alloc_buf(Metal, dev, rset, pack_params(0, 0.95, 0.0, (1 << 5) | (1 << 7)))  # strict CW10 + ForceTier2
    b_e2 = _alloc_buf(Metal, dev, rset, pack_ext(V // 64, 64, S, 0))

    ev_val += 1

    def _enc_t2(enc, at):
        at.setAddress_atIndex_(b_log2.gpuAddress(), 0)
        at.setAddress_atIndex_(b_rh.gpuAddress(), 1)
        at.setAddress_atIndex_(b_rs.gpuAddress(), 2)
        at.setAddress_atIndex_(b_p2.gpuAddress(), 3)
        at.setAddress_atIndex_(b_e2.gpuAddress(), 4)
        enc.setComputePipelineState_(pso_t2_p1)
        enc.dispatchThreadgroups_threadsPerThreadgroup_((M, 1, 1), (256, 1, 1))
        enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions_(
            Metal.MTLStageDispatch, Metal.MTLStageDispatch, Metal.MTL4VisibilityOptionDevice
        )
        at.setAddress_atIndex_(b_log2.gpuAddress(), 0)
        at.setAddress_atIndex_(b_rh.gpuAddress(), 1)
        at.setAddress_atIndex_(b_rs.gpuAddress(), 2)
        at.setAddress_atIndex_(b_rh.gpuAddress(), 3)
        at.setAddress_atIndex_(b_p2.gpuAddress(), 4)
        at.setAddress_atIndex_(b_e2.gpuAddress(), 5)
        enc.setComputePipelineState_(pso_t2_rx)
        enc.dispatchThreadgroups_threadsPerThreadgroup_((M, 1, 1), (256, 1, 1))
        enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions_(
            Metal.MTLStageDispatch, Metal.MTLStageDispatch, Metal.MTL4VisibilityOptionDevice
        )
        at.setAddress_atIndex_(b_log2.gpuAddress(), 0)
        at.setAddress_atIndex_(b_rh.gpuAddress(), 1)
        at.setAddress_atIndex_(b_rs.gpuAddress(), 2)
        at.setAddress_atIndex_(b_p2.gpuAddress(), 3)
        at.setAddress_atIndex_(b_e2.gpuAddress(), 4)
        enc.setComputePipelineState_(pso_t2_bs)
        enc.dispatchThreadgroups_threadsPerThreadgroup_((M, 1, 1), (256, 1, 1))
        enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions_(
            Metal.MTLStageDispatch, Metal.MTLStageDispatch, Metal.MTL4VisibilityOptionDevice
        )
        at.setAddress_atIndex_(b_log2.gpuAddress(), 0)
        at.setAddress_atIndex_(b_sd.gpuAddress(), 1)
        at.setAddress_atIndex_(b_sl.gpuAddress(), 2)
        at.setAddress_atIndex_(b_ct.gpuAddress(), 3)
        at.setAddress_atIndex_(b_ot.gpuAddress(), 4)
        at.setAddress_atIndex_(b_ol.gpuAddress(), 5)
        at.setAddress_atIndex_(b_op.gpuAddress(), 6)
        at.setAddress_atIndex_(b_p2.gpuAddress(), 7)
        at.setAddress_atIndex_(b_ro.gpuAddress(), 8)
        at.setAddress_atIndex_(b_rh.gpuAddress(), 9)
        at.setAddress_atIndex_(b_rs.gpuAddress(), 10)
        at.setAddress_atIndex_(b_sp_id.gpuAddress(), 11)
        at.setAddress_atIndex_(b_sp_z.gpuAddress(), 12)
        at.setAddress_atIndex_(b_sp_c.gpuAddress(), 13)
        at.setAddress_atIndex_(b_e2.gpuAddress(), 14)
        enc.setComputePipelineState_(pso_t2_fn)
        enc.dispatchThreadgroups_threadsPerThreadgroup_((M, 1, 1), (256, 1, 1))

    _dispatch_one_cb(Metal, dev, q4, rset, ev, ev_val, _enc_t2)
    masked2 = _read_buf(b_log2, np.float32, M * V).reshape(M, V)
    assert np.isfinite(masked2[0, 17]) and int(np.sum(np.isfinite(masked2[0]))) == 1
    assert np.isfinite(masked2[1, 0]) and int(np.sum(np.isfinite(masked2[1]))) >= 1

    # Tier 0: post-bitmask unscaled (blk_max_raw, blk_se_raw) for BOTH BN=128 and BN=64!
    pso_t0 = _make_pso(Metal, comp, p9_lib, "p9_filter_v2_tier0_blockmax")
    for blk_n in (128, 64):
        n_blk = V // blk_n
        blk_max = np.max(logits.reshape(M, n_blk, blk_n), axis=2).astype(np.float32)
        blk_se = np.sum(
            np.exp(logits.reshape(M, n_blk, blk_n).astype(np.float64) - blk_max[:, :, None].astype(np.float64)),
            axis=2,
        ).astype(np.float32)
        b_log0 = _alloc_buf(Metal, dev, rset, logits.copy())
        b_bm = _alloc_buf(Metal, dev, rset, blk_max)
        b_bs = _alloc_buf(Metal, dev, rset, blk_se)
        b_p0 = _alloc_buf(Metal, dev, rset, pack_params(10, 1.0, 0.0, (1 << 3)))  # kP9FilterFlagValidUnscaledBlkStats
        b_e0 = _alloc_buf(Metal, dev, rset, pack_ext(n_blk, blk_n, S, 0))
        ev_val += 1

        def _enc_t0(enc, at, _bl=b_log0, _bm=b_bm, _bs=b_bs, _bp=b_p0, _be=b_e0):
            at.setAddress_atIndex_(_bl.gpuAddress(), 0)
            at.setAddress_atIndex_(b_sd.gpuAddress(), 1)
            at.setAddress_atIndex_(b_sl.gpuAddress(), 2)
            at.setAddress_atIndex_(b_ct.gpuAddress(), 3)
            at.setAddress_atIndex_(b_ot.gpuAddress(), 4)
            at.setAddress_atIndex_(b_ol.gpuAddress(), 5)
            at.setAddress_atIndex_(b_op.gpuAddress(), 6)
            at.setAddress_atIndex_(_bp.gpuAddress(), 7)
            at.setAddress_atIndex_(b_ro.gpuAddress(), 8)
            at.setAddress_atIndex_(b_rh.gpuAddress(), 9)
            at.setAddress_atIndex_(_bm.gpuAddress(), 10)
            at.setAddress_atIndex_(_bs.gpuAddress(), 11)
            at.setAddress_atIndex_(b_rs.gpuAddress(), 12)
            at.setAddress_atIndex_(b_sp_id.gpuAddress(), 13)
            at.setAddress_atIndex_(b_sp_z.gpuAddress(), 14)
            at.setAddress_atIndex_(b_sp_c.gpuAddress(), 15)
            at.setAddress_atIndex_(_be.gpuAddress(), 16)
            enc.setComputePipelineState_(pso_t0)
            enc.dispatchThreadgroups_threadsPerThreadgroup_((M, 1, 1), (256, 1, 1))

        _dispatch_one_cb(Metal, dev, q4, rset, ev, ev_val, _enc_t0)
        masked0 = _read_buf(b_log0, np.float32, M * V).reshape(M, V)
        got_tok0 = _read_buf(b_ot, np.int32, M)
        assert int(got_tok0[0]) == 17
        assert int(np.sum(np.isfinite(masked0[1]))) == 10

    # Tier 2 (a): Low-bits-9..2 cutoff regression check (bin_mask = 1023u in round 3, NOT 3u!)
    # Token 0: z=0.0 (e=1.0)
    # Tokens 1..300: z=-21.0 (q40 ~= 833, bits 9..2 = 0b11010000, hi bits 39..10 == 0, sum ~= 2.27e-7)
    # Tokens 301..600: z=-22.0 (q40 ~= 306, bits 9..2 = 0b01001100, hi bits 39..10 == 0, sum ~= 8.38e-8)
    # top_p = float32(1.0 - 2^-23) ~= 0.9999998808 sits strictly inside tokens 1..300 mass!
    # Old buggy bin_mask=3u aliased 833->1 and 306->2, keeping wrong tokens!
    logits_lowbits = np.full((1, V), -np.inf, dtype=np.float32)
    logits_lowbits[0, 0] = 0.0
    logits_lowbits[0, 1:301] = -21.0
    logits_lowbits[0, 301:601] = -22.0
    top_p_lb = float(np.float32(1.0 - (2.0**-23)))
    b_log_lb = _alloc_buf(Metal, dev, rset, logits_lowbits)
    b_rs_1 = _alloc_buf(Metal, dev, rset, np.zeros(64, dtype=np.uint8))
    b_rh_1 = _alloc_buf(Metal, dev, rset, np.zeros(1024, dtype=np.uint32))
    b_ot_1 = _alloc_buf(Metal, dev, rset, np.zeros(1, dtype=np.int32))
    b_ol_1 = _alloc_buf(Metal, dev, rset, np.zeros(1, dtype=np.float32))
    b_p_lb = _alloc_buf(
        Metal, dev, rset,
        pack_params(0, top_p_lb, 0.0, (1 << 5) | (1 << 7), num_rows=1),
    )
    b_e_lb = _alloc_buf(Metal, dev, rset, pack_ext(V // 64, 64, S, 0))
    ev_val += 1

    def _enc_t2_1row(enc, at, _bl=b_log_lb, _bp=b_p_lb, _be=b_e_lb):
        at.setAddress_atIndex_(_bl.gpuAddress(), 0)
        at.setAddress_atIndex_(b_rh_1.gpuAddress(), 1)
        at.setAddress_atIndex_(b_rs_1.gpuAddress(), 2)
        at.setAddress_atIndex_(_bp.gpuAddress(), 3)
        at.setAddress_atIndex_(_be.gpuAddress(), 4)
        enc.setComputePipelineState_(pso_t2_p1)
        enc.dispatchThreadgroups_threadsPerThreadgroup_((1, 1, 1), (256, 1, 1))
        enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions_(
            Metal.MTLStageDispatch, Metal.MTLStageDispatch, Metal.MTL4VisibilityOptionDevice
        )
        at.setAddress_atIndex_(_bl.gpuAddress(), 0)
        at.setAddress_atIndex_(b_rh_1.gpuAddress(), 1)
        at.setAddress_atIndex_(b_rs_1.gpuAddress(), 2)
        at.setAddress_atIndex_(b_rh_1.gpuAddress(), 3)
        at.setAddress_atIndex_(_bp.gpuAddress(), 4)
        at.setAddress_atIndex_(_be.gpuAddress(), 5)
        enc.setComputePipelineState_(pso_t2_rx)
        enc.dispatchThreadgroups_threadsPerThreadgroup_((1, 1, 1), (256, 1, 1))
        enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions_(
            Metal.MTLStageDispatch, Metal.MTLStageDispatch, Metal.MTL4VisibilityOptionDevice
        )
        at.setAddress_atIndex_(_bl.gpuAddress(), 0)
        at.setAddress_atIndex_(b_rh_1.gpuAddress(), 1)
        at.setAddress_atIndex_(b_rs_1.gpuAddress(), 2)
        at.setAddress_atIndex_(_bp.gpuAddress(), 3)
        at.setAddress_atIndex_(_be.gpuAddress(), 4)
        enc.setComputePipelineState_(pso_t2_bs)
        enc.dispatchThreadgroups_threadsPerThreadgroup_((1, 1, 1), (256, 1, 1))
        enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions_(
            Metal.MTLStageDispatch, Metal.MTLStageDispatch, Metal.MTL4VisibilityOptionDevice
        )
        at.setAddress_atIndex_(_bl.gpuAddress(), 0)
        at.setAddress_atIndex_(b_sd.gpuAddress(), 1)
        at.setAddress_atIndex_(b_sl.gpuAddress(), 2)
        at.setAddress_atIndex_(b_ct.gpuAddress(), 3)
        at.setAddress_atIndex_(b_ot_1.gpuAddress(), 4)
        at.setAddress_atIndex_(b_ol_1.gpuAddress(), 5)
        at.setAddress_atIndex_(b_op.gpuAddress(), 6)
        at.setAddress_atIndex_(_bp.gpuAddress(), 7)
        at.setAddress_atIndex_(b_ro.gpuAddress(), 8)
        at.setAddress_atIndex_(b_rh_1.gpuAddress(), 9)
        at.setAddress_atIndex_(b_rs_1.gpuAddress(), 10)
        at.setAddress_atIndex_(b_sp_id.gpuAddress(), 11)
        at.setAddress_atIndex_(b_sp_z.gpuAddress(), 12)
        at.setAddress_atIndex_(b_sp_c.gpuAddress(), 13)
        at.setAddress_atIndex_(_be.gpuAddress(), 14)
        enc.setComputePipelineState_(pso_t2_fn)
        enc.dispatchThreadgroups_threadsPerThreadgroup_((1, 1, 1), (256, 1, 1))

    _dispatch_one_cb(Metal, dev, q4, rset, ev, ev_val, _enc_t2_1row)
    masked_lb = _read_buf(b_log_lb, np.float32, V)
    assert np.isfinite(masked_lb[0]), "low-bits-9..2 test dropped peak token 0"
    assert np.all(np.isfinite(masked_lb[1:301])), "low-bits-9..2 test dropped z=-21.0 tie band"
    assert np.all(~np.isfinite(masked_lb[301:601])), "low-bits-9..2 test failed to mask z=-22.0 band (bin_mask regression!)"
    assert int(np.sum(np.isfinite(masked_lb))) == 301

    # Tier 2 (b): Tied-cutoff preservation (top_k=0, top_p=0.5 with 4 tied peak logits)
    logits_tie = np.full((1, V), -np.inf, dtype=np.float32)
    logits_tie[0, [5, 19, 42, 77]] = 10.0
    b_log_tie = _alloc_buf(Metal, dev, rset, logits_tie)
    b_p_tie = _alloc_buf(
        Metal, dev, rset,
        pack_params(0, 0.5, 0.0, (1 << 5) | (1 << 7), num_rows=1),
    )
    ev_val += 1
    _dispatch_one_cb(
        Metal, dev, q4, rset, ev, ev_val,
        lambda enc, at: _enc_t2_1row(enc, at, b_log_tie, b_p_tie, b_e_lb),
    )
    masked_tie = _read_buf(b_log_tie, np.float32, V)
    assert np.all(np.isfinite(masked_tie[[5, 19, 42, 77]])), "Tier 2 truncated tied cutoff tokens!"
    assert int(np.sum(np.isfinite(masked_tie))) == 4

    # (c) sample_markov=1 (B=2, k_steps=2) exact [B, k_steps, V] row indexing across ALL 3 tiers!
    B_mk, K_mk = 2, 2
    peaks = np.array([[101, 202], [303, 404]], dtype=np.int32)
    logits_mk_base = np.zeros((B_mk, K_mk, V), dtype=np.float32)
    for b in range(B_mk):
        for st in range(K_mk):
            logits_mk_base[b, st, peaks[b, st]] = 100.0
    b_mk_sl = _alloc_buf(Metal, dev, rset, np.array([0, 1], dtype=np.uint16))
    b_mk_ct = _alloc_buf(Metal, dev, rset, np.zeros(B_mk, dtype=np.int32))
    b_mk_ot = _alloc_buf(Metal, dev, rset, np.full((B_mk, K_mk), -1, dtype=np.int32))
    b_mk_ol = _alloc_buf(Metal, dev, rset, np.zeros((B_mk, K_mk), dtype=np.float32))
    b_mk_op = _alloc_buf(Metal, dev, rset, np.zeros((B_mk, K_mk), dtype=np.float32))
    b_mk_e = _alloc_buf(Metal, dev, rset, pack_ext(V // 64, 64, S, 0))

    for tier_name in ("tier0", "tier1", "tier2"):
        b_mk_log = _alloc_buf(Metal, dev, rset, logits_mk_base.copy())
        for st in range(K_mk):
            flags = (1 << 5)
            top_k_mk = 4
            if tier_name == "tier0":
                flags |= (1 << 3)
                step_slice = logits_mk_base[:, st, :]
                blk_max = np.max(step_slice.reshape(B_mk, V // 64, 64), axis=2).astype(np.float32)
                blk_se = np.sum(
                    np.exp(step_slice.reshape(B_mk, V // 64, 64).astype(np.float64) - blk_max[:, :, None].astype(np.float64)),
                    axis=2,
                ).astype(np.float32)
                b_mk_bm = _alloc_buf(Metal, dev, rset, blk_max)
                b_mk_bs = _alloc_buf(Metal, dev, rset, blk_se)
            elif tier_name == "tier1":
                flags |= (1 << 6)
                b_mk_bm = b_log
                b_mk_bs = b_log
            else:
                flags |= (1 << 7)
                top_k_mk = 0
                b_mk_bm = b_log
                b_mk_bs = b_log

            b_mk_p = _alloc_buf(
                Metal, dev, rset,
                pack_params(
                    top_k_mk, 0.95, 0.0, flags,
                    num_rows=B_mk, step=st, k_steps=K_mk, sample_markov=1,
                ),
            )
            ev_val += 1

            def _enc_mk(enc, at, _tn=tier_name, _bl=b_mk_log, _bp=b_mk_p, _bm=b_mk_bm, _bs=b_mk_bs):
                if _tn == "tier0":
                    at.setAddress_atIndex_(_bl.gpuAddress(), 0)
                    at.setAddress_atIndex_(b_sd.gpuAddress(), 1)
                    at.setAddress_atIndex_(b_mk_sl.gpuAddress(), 2)
                    at.setAddress_atIndex_(b_mk_ct.gpuAddress(), 3)
                    at.setAddress_atIndex_(b_mk_ot.gpuAddress(), 4)
                    at.setAddress_atIndex_(b_mk_ol.gpuAddress(), 5)
                    at.setAddress_atIndex_(b_mk_op.gpuAddress(), 6)
                    at.setAddress_atIndex_(_bp.gpuAddress(), 7)
                    at.setAddress_atIndex_(b_ro.gpuAddress(), 8)
                    at.setAddress_atIndex_(b_rh.gpuAddress(), 9)
                    at.setAddress_atIndex_(_bm.gpuAddress(), 10)
                    at.setAddress_atIndex_(_bs.gpuAddress(), 11)
                    at.setAddress_atIndex_(b_rs.gpuAddress(), 12)
                    at.setAddress_atIndex_(b_sp_id.gpuAddress(), 13)
                    at.setAddress_atIndex_(b_sp_z.gpuAddress(), 14)
                    at.setAddress_atIndex_(b_sp_c.gpuAddress(), 15)
                    at.setAddress_atIndex_(b_mk_e.gpuAddress(), 16)
                    enc.setComputePipelineState_(pso_t0)
                    enc.dispatchThreadgroups_threadsPerThreadgroup_((B_mk, 1, 1), (256, 1, 1))
                elif _tn == "tier1":
                    at.setAddress_atIndex_(_bl.gpuAddress(), 0)
                    at.setAddress_atIndex_(b_sk.gpuAddress(), 1)
                    at.setAddress_atIndex_(b_si.gpuAddress(), 2)
                    at.setAddress_atIndex_(b_ss.gpuAddress(), 3)
                    at.setAddress_atIndex_(b_sk.gpuAddress(), 4)
                    at.setAddress_atIndex_(_bp.gpuAddress(), 5)
                    at.setAddress_atIndex_(b_mk_e.gpuAddress(), 6)
                    enc.setComputePipelineState_(pso_t1_p1)
                    enc.dispatchThreadgroups_threadsPerThreadgroup_((S, B_mk, 1), (256, 1, 1))
                    enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions_(
                        Metal.MTLStageDispatch, Metal.MTLStageDispatch, Metal.MTL4VisibilityOptionDevice
                    )
                    at.setAddress_atIndex_(_bl.gpuAddress(), 0)
                    at.setAddress_atIndex_(b_sd.gpuAddress(), 1)
                    at.setAddress_atIndex_(b_mk_sl.gpuAddress(), 2)
                    at.setAddress_atIndex_(b_mk_ct.gpuAddress(), 3)
                    at.setAddress_atIndex_(b_mk_ot.gpuAddress(), 4)
                    at.setAddress_atIndex_(b_mk_ol.gpuAddress(), 5)
                    at.setAddress_atIndex_(b_mk_op.gpuAddress(), 6)
                    at.setAddress_atIndex_(_bp.gpuAddress(), 7)
                    at.setAddress_atIndex_(b_ro.gpuAddress(), 8)
                    at.setAddress_atIndex_(b_sk.gpuAddress(), 10)
                    at.setAddress_atIndex_(b_si.gpuAddress(), 11)
                    at.setAddress_atIndex_(b_ss.gpuAddress(), 12)
                    at.setAddress_atIndex_(b_rs.gpuAddress(), 13)
                    at.setAddress_atIndex_(b_sp_id.gpuAddress(), 14)
                    at.setAddress_atIndex_(b_sp_z.gpuAddress(), 15)
                    at.setAddress_atIndex_(b_sp_c.gpuAddress(), 16)
                    at.setAddress_atIndex_(b_mk_e.gpuAddress(), 17)
                    enc.setComputePipelineState_(pso_t1_p2)
                    enc.dispatchThreadgroups_threadsPerThreadgroup_((B_mk, 1, 1), (32, 1, 1))
                else:
                    at.setAddress_atIndex_(_bl.gpuAddress(), 0)
                    at.setAddress_atIndex_(b_rh.gpuAddress(), 1)
                    at.setAddress_atIndex_(b_rs.gpuAddress(), 2)
                    at.setAddress_atIndex_(_bp.gpuAddress(), 3)
                    at.setAddress_atIndex_(b_mk_e.gpuAddress(), 4)
                    enc.setComputePipelineState_(pso_t2_p1)
                    enc.dispatchThreadgroups_threadsPerThreadgroup_((B_mk, 1, 1), (256, 1, 1))
                    enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions_(
                        Metal.MTLStageDispatch, Metal.MTLStageDispatch, Metal.MTL4VisibilityOptionDevice
                    )
                    at.setAddress_atIndex_(_bl.gpuAddress(), 0)
                    at.setAddress_atIndex_(b_rh.gpuAddress(), 1)
                    at.setAddress_atIndex_(b_rs.gpuAddress(), 2)
                    at.setAddress_atIndex_(b_rh.gpuAddress(), 3)
                    at.setAddress_atIndex_(_bp.gpuAddress(), 4)
                    at.setAddress_atIndex_(b_mk_e.gpuAddress(), 5)
                    enc.setComputePipelineState_(pso_t2_rx)
                    enc.dispatchThreadgroups_threadsPerThreadgroup_((B_mk, 1, 1), (256, 1, 1))
                    enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions_(
                        Metal.MTLStageDispatch, Metal.MTLStageDispatch, Metal.MTL4VisibilityOptionDevice
                    )
                    at.setAddress_atIndex_(_bl.gpuAddress(), 0)
                    at.setAddress_atIndex_(b_rh.gpuAddress(), 1)
                    at.setAddress_atIndex_(b_rs.gpuAddress(), 2)
                    at.setAddress_atIndex_(_bp.gpuAddress(), 3)
                    at.setAddress_atIndex_(b_mk_e.gpuAddress(), 4)
                    enc.setComputePipelineState_(pso_t2_bs)
                    enc.dispatchThreadgroups_threadsPerThreadgroup_((B_mk, 1, 1), (256, 1, 1))
                    enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions_(
                        Metal.MTLStageDispatch, Metal.MTLStageDispatch, Metal.MTL4VisibilityOptionDevice
                    )
                    at.setAddress_atIndex_(_bl.gpuAddress(), 0)
                    at.setAddress_atIndex_(b_sd.gpuAddress(), 1)
                    at.setAddress_atIndex_(b_mk_sl.gpuAddress(), 2)
                    at.setAddress_atIndex_(b_mk_ct.gpuAddress(), 3)
                    at.setAddress_atIndex_(b_mk_ot.gpuAddress(), 4)
                    at.setAddress_atIndex_(b_mk_ol.gpuAddress(), 5)
                    at.setAddress_atIndex_(b_mk_op.gpuAddress(), 6)
                    at.setAddress_atIndex_(_bp.gpuAddress(), 7)
                    at.setAddress_atIndex_(b_ro.gpuAddress(), 8)
                    at.setAddress_atIndex_(b_rh.gpuAddress(), 9)
                    at.setAddress_atIndex_(b_rs.gpuAddress(), 10)
                    at.setAddress_atIndex_(b_sp_id.gpuAddress(), 11)
                    at.setAddress_atIndex_(b_sp_z.gpuAddress(), 12)
                    at.setAddress_atIndex_(b_sp_c.gpuAddress(), 13)
                    at.setAddress_atIndex_(b_mk_e.gpuAddress(), 14)
                    enc.setComputePipelineState_(pso_t2_fn)
                    enc.dispatchThreadgroups_threadsPerThreadgroup_((B_mk, 1, 1), (256, 1, 1))

            _dispatch_one_cb(Metal, dev, q4, rset, ev, ev_val, _enc_mk)
            got_ct = _read_buf(b_mk_ct, np.int32, B_mk)
            got_ot = _read_buf(b_mk_ot, np.int32, B_mk * K_mk).reshape(B_mk, K_mk)
            got_mk_log = _read_buf(b_mk_log, np.float32, B_mk * K_mk * V).reshape(B_mk, K_mk, V)
            for b in range(B_mk):
                assert int(got_ct[b]) == int(peaks[b, st]), f"{tier_name} markov cur_tok[{b}] step={st} wrong"
                assert int(got_ot[b, st]) == int(peaks[b, st]), f"{tier_name} markov out_tok[{b},{st}] wrong"
                assert np.isfinite(got_mk_log[b, st, peaks[b, st]])
                assert int(np.sum(np.isfinite(got_mk_log[b, st]))) == 1, f"{tier_name} markov row [{b},{st}] not masked"
                if st == 0:
                    # Step 1 slice MUST remain completely untouched while processing step 0!
                    assert int(np.sum(np.isfinite(got_mk_log[b, 1]))) == V, f"{tier_name} step 0 clobbered step 1!"
