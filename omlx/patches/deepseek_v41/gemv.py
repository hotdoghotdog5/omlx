# SPDX-License-Identifier: MIT
"""MXFP8 GEMV for decode rows and short verify blocks.

Both kernels repeat the arithmetic of MLX's fp_qmv_fast (one row) and
fp_qmv_wide (four or five rows), so results match mx.quantized_matmul bit for
bit. Only the mapping of output rows to SIMD groups changes.
"""

from functools import cache

import mlx.core as mx

from .convert import is_mxfp8_2d_scale_tensor

_HEADER = r"""
inline float v41_fp8_e4m3(uchar bits) {
    ushort v = bits & 127;
    ushort sign_bit = ((ushort)((bits >> 7) & 1)) << 15;
    ushort u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
    half converted = as_type<half>(u);
    half scaled = converted * 256.0;
    return static_cast<float>(scaled);
}
inline float v41_e8m0(uchar bits) {
    uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint16_t>(bits) << 23));
    return as_type<float>(out);
}
// MLX qdot for 8-bit values, kept as a separate function like the original.
inline float v41_qdot8(
    const device uint8_t* w, const thread float* x_thread, float scale) {
    float accum = 0;
    for (int i = 0; i < 8; i++) {
        accum += x_thread[i] * v41_fp8_e4m3(w[i]);
    }
    return scale * accum;
}
"""

# fp_qmv_fast with one output row per SIMD group instead of four, so thin
# projections run four times as many SIMD groups. Each lane keeps its 8-value
# slice of every 256-value block and the same accumulation order.
_ONE_ROW_SOURCE = r"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int G = K / 32;
    const int out_row = tid.y * 2 + simd_gid;
    const device uint8_t* ws =
        (const device uint8_t*)w + size_t(out_row) * K + simd_lid * 8;
    const int scale_row = SCALE_2D ? (out_row >> 5) : out_row;
    const device uint8_t* sl = scales + size_t(scale_row) * G + simd_lid / 4;
    const device T* xp = x + simd_lid * 8;
    float result = 0;
    for (int k = 0; k < K; k += 256) {
        float x_thread[8];
        for (int i = 0; i < 8; i++) x_thread[i] = xp[i];
        const float s = v41_e8m0(sl[0]);
        result += v41_qdot8(ws, x_thread, s);
        ws += 256;
        sl += 8;
        xp += 256;
    }
    result = simd_sum(result);
    if (simd_lid == 0) y[out_row] = static_cast<T>(result);
"""

# _ONE_ROW_SOURCE for M vectors: SG=8 simdgroups share x_tg[M][32] in threadgroup SRAM (8x fewer x
# device loads) and unpack each lane's 8-byte weight slice ONCE across all M vectors, keeping exact
# one-row accumulation order (0.0 diff vs fp_qmv_fast; 1.97 -> 0.91ms at M=8 across 2 Engram layers).
_ONE_ROW_EACH_SOURCE = r"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int G = K / 32;
    const int out_row = tid.y * 8 + simd_gid;
    const device uint8_t* ws =
        (const device uint8_t*)w + size_t(out_row) * K + simd_lid * 8;
    const int scale_row = SCALE_2D ? (out_row >> 5) : out_row;
    const device uint8_t* sl = scales + size_t(scale_row) * G + simd_lid / 4;
    threadgroup uint4 x_tg[M][32];
    const uint flat_t = simd_gid * 32u + simd_lid;
    float result[M];
    #pragma clang loop unroll(full)
    for (int v = 0; v < M; v++) result[v] = 0;
    for (int k = 0; k < K; k += 256) {
        for (uint idx = flat_t; idx < uint(M * 32); idx += 256u) {
            const uint vr = idx >> 5;
            const uint ln = idx & 31u;
            x_tg[vr][ln] = *(const device uint4*)(x + size_t(vr) * K + k + ln * 8u);
        }
        const float s = v41_e8m0(sl[0]);
        const uint2 wp = *(const device uint2*)ws;
        const float w0 = v41_fp8_e4m3(uchar(wp.x & 0xFFu));
        const float w1 = v41_fp8_e4m3(uchar((wp.x >> 8) & 0xFFu));
        const float w2 = v41_fp8_e4m3(uchar((wp.x >> 16) & 0xFFu));
        const float w3 = v41_fp8_e4m3(uchar(wp.x >> 24));
        const float w4 = v41_fp8_e4m3(uchar(wp.y & 0xFFu));
        const float w5 = v41_fp8_e4m3(uchar((wp.y >> 8) & 0xFFu));
        const float w6 = v41_fp8_e4m3(uchar((wp.y >> 16) & 0xFFu));
        const float w7 = v41_fp8_e4m3(uchar(wp.y >> 24));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int v = 0; v < M; v++) {
            const uint4 xv = x_tg[v][simd_lid];
            const vec<T, 4> x0 = as_type<vec<T, 4>>(xv.xy);
            const vec<T, 4> x1 = as_type<vec<T, 4>>(xv.zw);
            float accum = 0;
            accum += float(x0[0]) * w0;
            accum += float(x0[1]) * w1;
            accum += float(x0[2]) * w2;
            accum += float(x0[3]) * w3;
            accum += float(x1[0]) * w4;
            accum += float(x1[1]) * w5;
            accum += float(x1[2]) * w6;
            accum += float(x1[3]) * w7;
            result[v] += s * accum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ws += 256;
        sl += 8;
    }
    for (int v = 0; v < M; v++) {
        const float r = simd_sum(result[v]);
        if (simd_lid == 0) y[v * N + out_row] = static_cast<T>(r);
    }
"""

# fp_qmv_wide (16 K lanes, one tile of M vectors) where each lane serves two
# consecutive rows, so every activation chunk it loads feeds both rows. Group
# order, expressions and the shuffle-down reduction are unchanged.
_ROWS_SOURCE = r"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int G = K / 32;
    constexpr int R = 2;
    const short k_lane = simd_lid % 16;
    const short half_id = simd_lid / 16;
    const int row0 = tid.y * (4 * R) + simd_gid * (2 * R) + half_id * R;
    const device uint8_t* wrow[R];
    const device uint8_t* srow[R];
    for (int r = 0; r < R; r++) {
        const int row = min(row0 + r, N - 1);
        const int s_row = SCALE_2D ? (row >> 5) : row;
        wrow[r] = (const device uint8_t*)w + size_t(row) * K;
        srow[r] = scales + size_t(s_row) * G;
    }
    const device T* xv[M];
    for (int v = 0; v < M; v++) xv[v] = x + v * K;
    float result[R][M];
    for (int r = 0; r < R; r++) for (int v = 0; v < M; v++) result[r][v] = 0;
    for (int g = k_lane; g < G; g += 16) {
        const int k0 = g * 32;
        float s[R];
        for (int r = 0; r < R; r++) s[r] = v41_e8m0(srow[r][g]);
        float acc[R][M];
        for (int r = 0; r < R; r++) for (int v = 0; v < M; v++) acc[r][v] = 0;
        for (int j = 0; j < 8; j++) {
            float4 xq[M];
            for (int v = 0; v < M; v++)
                xq[v] = float4(((const device vec<T, 4>*)(xv[v] + k0))[j]);
            for (int r = 0; r < R; r++) {
                const device uint8_t* wg = wrow[r] + k0 + 4 * j;
                const float4 w4 = float4(
                    v41_fp8_e4m3(wg[0]), v41_fp8_e4m3(wg[1]),
                    v41_fp8_e4m3(wg[2]), v41_fp8_e4m3(wg[3]));
                for (int v = 0; v < M; v++) acc[r][v] += dot(w4, xq[v]);
            }
        }
        for (int r = 0; r < R; r++)
            for (int v = 0; v < M; v++) result[r][v] += s[r] * acc[r][v];
    }
    for (int r = 0; r < R; r++) {
        for (int v = 0; v < M; v++) {
            result[r][v] += simd_shuffle_down(result[r][v], 8);
            result[r][v] += simd_shuffle_down(result[r][v], 4);
            result[r][v] += simd_shuffle_down(result[r][v], 2);
            result[r][v] += simd_shuffle_down(result[r][v], 1);
        }
    }
    if (k_lane == 0)
        for (int r = 0; r < R; r++)
            if (row0 + r < N)
                for (int v = 0; v < M; v++)
                    y[v * N + row0 + r] = static_cast<T>(result[r][v]);
"""


@cache
def _kernel(rows):
    names = {False: "one_row", True: "rows", "each": "each_row"}
    sources = {False: _ONE_ROW_SOURCE, True: _ROWS_SOURCE, "each": _ONE_ROW_EACH_SOURCE}
    return mx.fast.metal_kernel(
        name=f"v41_mxfp8_gemv_{names[rows]}",
        input_names=["w", "scales", "x"],
        output_names=["y"],
        source=sources[rows],
        header=_HEADER,
    )


def mxfp8_gemv(x, weight, scales):
    """Return ``mx.quantized_matmul(x, weight, scales, mode="mxfp8")`` for one,
    four or five rows, or None when MLX would pick another kernel.

    Supports both native 2D ``[ceil(N/32), K//32]`` (Pillar 4, ZERO 32x expansion!)
    and 1D ``[N, K//32]`` UE8M0 scales, with the ``n > 8192`` Engram wkv cap removed.
    """
    k = x.shape[-1]
    n = weight.shape[0]
    rows = x.shape[-2] if x.ndim > 1 else 1
    scale_1d = tuple(scales.shape) == (n, k // 32)
    scale_2d = (not scale_1d) and is_mxfp8_2d_scale_tensor(scales, n, k)
    if (
        x.dtype not in (mx.bfloat16, mx.float16)
        or x.size != rows * k
        or weight.ndim != 2
        or weight.dtype != mx.uint32
        or weight.shape[1] * 4 != k
        or not (scale_1d or scale_2d)
        or k % 256
        or mx.default_device() != mx.gpu
    ):
        return None
    if rows == 1:
        # One row per SIMD group pays off for long rows (including Engram wkv N=25600, K=6144!).
        if n % 8 or k < 4096:
            return None
        return _kernel(False)(
            inputs=[weight, scales, x],
            template=[("T", x.dtype), ("K", k), ("SCALE_2D", scale_2d)],
            grid=(32, n, 1),
            threadgroup=(32, 2, 1),
            output_shapes=[(*x.shape[:-1], n)],
            output_dtypes=[x.dtype],
        )[0]
    # Two and three rows run fewer threadgroups than MLX and measure slower.
    if rows not in (4, 5):
        return None
    return _kernel(True)(
        inputs=[weight, scales, x],
        template=[("T", x.dtype), ("K", k), ("N", n), ("M", rows), ("SCALE_2D", scale_2d)],
        grid=(32, (n + 7) // 8 * 2, 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(*x.shape[:-1], n)],
        output_dtypes=[x.dtype],
    )[0]


def mxfp8_gemv_each(x, weight, scales):
    """Rows of x ([M, K], M <= 8) projected one by one with MLX's one-row arithmetic
    (fp_qmv_fast): row r equals ``mx.quantized_matmul(x[r : r + 1], ...)`` bit for bit,
    while the weights are read once for all rows. Supports native 2D ``[ceil(N/32), K//32]``
    and 1D ``[N, K//32]`` UE8M0 scales directly on GPU (ZERO 32x expansion!)."""
    k = x.shape[-1]
    n = weight.shape[0]
    scale_1d = tuple(scales.shape) == (n, k // 32)
    scale_2d = (not scale_1d) and is_mxfp8_2d_scale_tensor(scales, n, k)
    if (
        x.ndim != 2
        or not 1 <= x.shape[0] <= 8
        or x.dtype not in (mx.bfloat16, mx.float16)
        or weight.ndim != 2
        or weight.dtype != mx.uint32
        or weight.shape[1] * 4 != k
        or not (scale_1d or scale_2d)
        or k % 256
        or n % 8
        or mx.default_device() != mx.gpu
    ):
        return None
    return _kernel("each")(
        inputs=[weight, scales, x],
        template=[("T", x.dtype), ("K", k), ("N", n), ("M", x.shape[0]), ("SCALE_2D", scale_2d)],
        grid=(32, n, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[(x.shape[0], n)],
        output_dtypes=[x.dtype],
    )[0]
