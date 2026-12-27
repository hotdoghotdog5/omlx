// SPDX-License-Identifier: MIT
// Isolated Native Metal 4.1 wo_b LoRA Kernels (T105_stage2_think_r1_s1: r <= 128, L15..L21)
// STRICT mlx#4603 RULE: ZERO `bfloat +=` anywhere! Accumulate strictly in FP32 (`float`) and
// fuse epilogue as `bfloat(fma(scale, acc, float(y[idx])))`.
// Target: Apple M5 Ultra (Mac17,15), Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe).
// Bounds: 0 B stack spill, <= 16 KiB threadgroup memory (max used: 6,336 B).

#include <metal_stdlib>
using namespace metal;

struct alignas(16) P4WoBLoraParams {
    uint64_t x_ptr;   // [M, K] bfloat (wo_a_out)
    uint64_t a_ptr;   // [R, K] bfloat (row-major lora_A)
    uint64_t b_ptr;   // [N, R] bfloat (row-major lora_B)
    uint64_t mid_ptr; // [M, R] float  (FP32 intermediate activation)
    uint64_t y_ptr;   // [M, N] bfloat (sub_out, in/out)
    uint32_t M;       // Token/batch count (>= 1)
    uint32_t R;       // LoRA rank (1..128)
    uint32_t K;       // Input width (8192 for wo_b)
    uint32_t N;       // Output width (5120 for wo_b)
    float    scale;   // lora_alpha / r
    uint32_t _pad0;   // Pad to exact 64 B
};
static_assert(sizeof(P4WoBLoraParams) == 64u, "P4WoBLoraParams must be exactly 64 bytes");

// ============================================================================
// Pass A (Small-M: M <= 32): mid[m, r] = float(x[m, :]) . float(A[r, :])
// Grid:  (R, M, 1) threadgroups
// Block: (256, 1, 1) threads (8 simdgroups per rank -> 128 TGs @ B=1, R=128)
// TGMem: 32 B (8 floats)
// ============================================================================
kernel void p4_wo_b_lora_a_small_bf16(
    constant P4WoBLoraParams& p [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint r = tgid.x;
    const uint m = tgid.y;
    if (r >= p.R || m >= p.M) return;

    const device bfloat* x_row = reinterpret_cast<const device bfloat*>(p.x_ptr) + ulong(m) * ulong(p.K);
    const device bfloat* a_row = reinterpret_cast<const device bfloat*>(p.a_ptr) + ulong(r) * ulong(p.K);

    float acc = 0.0f;
    const uint k_vec = p.K >> 2u;
    const uint k_tail = k_vec << 2u;
    if ((p.x_ptr & 7ULL) == 0ULL && (p.a_ptr & 7ULL) == 0ULL) {
        const device bfloat4* xv = reinterpret_cast<const device bfloat4*>(x_row);
        const device bfloat4* av = reinterpret_cast<const device bfloat4*>(a_row);
        for (uint kv = tid; kv < k_vec; kv += 256u) {
            const float4 xf = float4(xv[kv]);
            const float4 af = float4(av[kv]);
            acc = fma(xf.x, af.x, acc);
            acc = fma(xf.y, af.y, acc);
            acc = fma(xf.z, af.z, acc);
            acc = fma(xf.w, af.w, acc);
        }
        if ((p.K & 3u) != 0u) {
            for (uint k = k_tail + tid; k < p.K; k += 256u) {
                acc = fma(float(x_row[k]), float(a_row[k]), acc);
            }
        }
    } else {
        for (uint k = tid; k < p.K; k += 256u) {
            acc = fma(float(x_row[k]), float(a_row[k]), acc);
        }
    }

    const float sg_sum = simd_sum(acc);
    threadgroup float partials[8];
    if (lane == 0u) {
        partials[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            total += partials[i];
        }
        device float* mid = reinterpret_cast<device float*>(p.mid_ptr);
        mid[ulong(m) * ulong(p.R) + ulong(r)] = total;
    }
}

// ============================================================================
// Pass A (Large-M: M > 32): Tiled GEMM mid[M, R] = float(x[M, K]) @ float(A[R, K])^T
// Tile:  BM=32, BN=32, BK=32; Block: 128 threads (8 x 16 -> each thread owns 4 x 2 FP32 acc)
// Grid:  (ceil(R / 32), ceil(M / 32), 1) threadgroups
// TGMem: xs[32][33] + as[32][33] in bfloat = 4,224 B (<< 16 KiB!)
// ============================================================================
kernel void p4_wo_b_lora_a_tiled_bf16(
    constant P4WoBLoraParams& p [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint m0 = tgid.y * 32u;
    const uint r0 = tgid.x * 32u;
    if (m0 >= p.M || r0 >= p.R) return;

    const device bfloat* x_base = reinterpret_cast<const device bfloat*>(p.x_ptr);
    const device bfloat* a_base = reinterpret_cast<const device bfloat*>(p.a_ptr);
    device float* mid_base = reinterpret_cast<device float*>(p.mid_ptr);

    // Bank-conflict-free +1 padded tiles: 2 * 32 * 33 * 2 B = 4,224 B (<= 16 KiB)
    threadgroup bfloat xs[32][33];
    threadgroup bfloat as[32][33];

    // 128 threads arranged as 8 rows (tm_id=0..7, 4 rows/thread) x 16 cols (tr_id=0..15, 2 ranks/thread)
    const uint tm_id = tid >> 4u;    // 0..7
    const uint tr_id = tid & 15u;    // 0..15
    const uint m_sub = tm_id * 4u;   // 0, 4, ..., 28
    const uint r_sub = tr_id * 2u;   // 0, 2, ..., 30

    float acc[4][2] = {
        {0.0f, 0.0f},
        {0.0f, 0.0f},
        {0.0f, 0.0f},
        {0.0f, 0.0f},
    };

    // Each thread loads 8 elements per tile (1024 / 128 = 8): 2 bfloat4s or scalar fallback
    const bool k_aligned4 = ((p.K & 3u) == 0u) && ((p.x_ptr & 7ULL) == 0ULL) && ((p.a_ptr & 7ULL) == 0ULL);
    const uint ld_row = tid >> 2u;        // 0..31
    const uint ld_col4 = (tid & 3u) * 4u; // 0, 4, 8, 12 (loads first half, then +16)

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (k_aligned4 && (k0 + 32u <= p.K)) {
            const uint gm = m0 + ld_row;
            const uint gr = r0 + ld_row;
            if (gm < p.M) {
                const device bfloat* xr = x_base + ulong(gm) * ulong(p.K) + ulong(k0 + ld_col4);
                const bfloat4 v0 = *reinterpret_cast<const device bfloat4*>(xr);
                const bfloat4 v1 = *reinterpret_cast<const device bfloat4*>(xr + 16u);
                xs[ld_row][ld_col4 + 0u] = v0.x;
                xs[ld_row][ld_col4 + 1u] = v0.y;
                xs[ld_row][ld_col4 + 2u] = v0.z;
                xs[ld_row][ld_col4 + 3u] = v0.w;
                xs[ld_row][ld_col4 + 16u] = v1.x;
                xs[ld_row][ld_col4 + 17u] = v1.y;
                xs[ld_row][ld_col4 + 18u] = v1.z;
                xs[ld_row][ld_col4 + 19u] = v1.w;
            } else {
                for (uint c = 0u; c < 4u; ++c) {
                    xs[ld_row][ld_col4 + c] = bfloat(0.0f);
                    xs[ld_row][ld_col4 + 16u + c] = bfloat(0.0f);
                }
            }
            if (gr < p.R) {
                const device bfloat* ar = a_base + ulong(gr) * ulong(p.K) + ulong(k0 + ld_col4);
                const bfloat4 v0 = *reinterpret_cast<const device bfloat4*>(ar);
                const bfloat4 v1 = *reinterpret_cast<const device bfloat4*>(ar + 16u);
                as[ld_row][ld_col4 + 0u] = v0.x;
                as[ld_row][ld_col4 + 1u] = v0.y;
                as[ld_row][ld_col4 + 2u] = v0.z;
                as[ld_row][ld_col4 + 3u] = v0.w;
                as[ld_row][ld_col4 + 16u] = v1.x;
                as[ld_row][ld_col4 + 17u] = v1.y;
                as[ld_row][ld_col4 + 18u] = v1.z;
                as[ld_row][ld_col4 + 19u] = v1.w;
            } else {
                for (uint c = 0u; c < 4u; ++c) {
                    as[ld_row][ld_col4 + c] = bfloat(0.0f);
                    as[ld_row][ld_col4 + 16u + c] = bfloat(0.0f);
                }
            }
        } else {
            const uint gm = m0 + ld_row;
            const uint gr = r0 + ld_row;
            for (uint half_k = 0u; half_k < 2u; ++half_k) {
                const uint base_c = ld_col4 + half_k * 16u;
                for (uint c = 0u; c < 4u; ++c) {
                    const uint col = base_c + c;
                    const uint gk = k0 + col;
                    xs[ld_row][col] = (gm < p.M && gk < p.K)
                        ? x_base[ulong(gm) * ulong(p.K) + ulong(gk)]
                        : bfloat(0.0f);
                    as[ld_row][col] = (gr < p.R && gk < p.K)
                        ? a_base[ulong(gr) * ulong(p.K) + ulong(gk)]
                        : bfloat(0.0f);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_end = min(32u, p.K - k0);
        for (uint kk = 0u; kk < k_end; ++kk) {
            const float xv0 = float(xs[m_sub + 0u][kk]);
            const float xv1 = float(xs[m_sub + 1u][kk]);
            const float xv2 = float(xs[m_sub + 2u][kk]);
            const float xv3 = float(xs[m_sub + 3u][kk]);
            const float av0 = float(as[r_sub + 0u][kk]);
            const float av1 = float(as[r_sub + 1u][kk]);
            acc[0][0] = fma(xv0, av0, acc[0][0]);
            acc[0][1] = fma(xv0, av1, acc[0][1]);
            acc[1][0] = fma(xv1, av0, acc[1][0]);
            acc[1][1] = fma(xv1, av1, acc[1][1]);
            acc[2][0] = fma(xv2, av0, acc[2][0]);
            acc[2][1] = fma(xv2, av1, acc[2][1]);
            acc[3][0] = fma(xv3, av0, acc[3][0]);
            acc[3][1] = fma(xv3, av1, acc[3][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 4u; ++i) {
        const uint gm = m0 + m_sub + i;
        if (gm >= p.M) continue;
        for (uint j = 0u; j < 2u; ++j) {
            const uint gr = r0 + r_sub + j;
            if (gr >= p.R) continue;
            mid_base[ulong(gm) * ulong(p.R) + ulong(gr)] = acc[i][j];
        }
    }
}

// ============================================================================
// Pass B (Small-M: M <= 32):
//   y[m, n] = bfloat(fma(scale, mid[m, :] . float(B[n, :]), float(y[m, n])))
// Grid:  (ceil(N / 8), M, 1) threadgroups (640 exact TGs @ N=5120, M=1 = 8.0 waves!)
// Block: (256, 1, 1) threads (8 simdgroups -> 1 SG per output column n)
// TGMem: 0 B, Barriers: 0, STRICT mlx#4603 (ZERO `bfloat +=`!)
// ============================================================================
kernel void p4_wo_b_lora_b_add_small_bf16(
    constant P4WoBLoraParams& p [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 8u + sg;
    const uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;

    const device float* mid_row = reinterpret_cast<const device float*>(p.mid_ptr) + ulong(m) * ulong(p.R);
    const device bfloat* b_row = reinterpret_cast<const device bfloat*>(p.b_ptr) + ulong(n) * ulong(p.R);
    device bfloat* y_base = reinterpret_cast<device bfloat*>(p.y_ptr);

    float acc = 0.0f;
    for (uint r = lane; r < p.R; r += 32u) {
        acc = fma(mid_row[r], float(b_row[r]), acc);
    }
    const float dot_val = simd_sum(acc);

    if (lane == 0u) {
        const ulong y_idx = ulong(m) * ulong(p.N) + ulong(n);
        const float y0 = float(y_base[y_idx]);
        y_base[y_idx] = bfloat(fma(p.scale, dot_val, y0));
    }
}

// ============================================================================
// Pass B (Large-M: M > 32):
//   y[M, N] = bfloat(fma(scale, mid[M, R] @ float(B[N, R])^T, float(y[M, N])))
// Tile:  BM=32, BN=32, BR=32; Block: 128 threads (4 x 2 FP32 accumulators per thread)
// Grid:  (ceil(N / 32), ceil(M / 32), 1) threadgroups
// TGMem: ms[32][33] float (4,224 B) + bs[32][33] bfloat (2,112 B) = 6,336 B (<< 16 KiB!)
// STRICT mlx#4603: ZERO `bfloat +=`!
// ============================================================================
kernel void p4_wo_b_lora_b_add_tiled_bf16(
    constant P4WoBLoraParams& p [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    const device float* mid_base = reinterpret_cast<const device float*>(p.mid_ptr);
    const device bfloat* b_base = reinterpret_cast<const device bfloat*>(p.b_ptr);
    device bfloat* y_base = reinterpret_cast<device bfloat*>(p.y_ptr);

    threadgroup float  ms[32][33]; // 4,224 B
    threadgroup bfloat bs[32][33]; // 2,112 B -> total 6,336 B

    const uint tm_id = tid >> 4u;  // 0..7 (4 rows/thread)
    const uint tn_id = tid & 15u;  // 0..15 (2 cols/thread)
    const uint m_sub = tm_id * 4u; // 0..28
    const uint n_sub = tn_id * 2u; // 0..30

    float acc[4][2] = {
        {0.0f, 0.0f},
        {0.0f, 0.0f},
        {0.0f, 0.0f},
        {0.0f, 0.0f},
    };

    const uint ld_row = tid >> 2u;        // 0..31
    const uint ld_col4 = (tid & 3u) * 4u; // 0, 4, 8, 12

    for (uint r0 = 0u; r0 < p.R; r0 += 32u) {
        const uint gm = m0 + ld_row;
        const uint gn = n0 + ld_row;
        for (uint half_r = 0u; half_r < 2u; ++half_r) {
            const uint base_c = ld_col4 + half_r * 16u;
            for (uint c = 0u; c < 4u; ++c) {
                const uint col = base_c + c;
                const uint gr = r0 + col;
                ms[ld_row][col] = (gm < p.M && gr < p.R)
                    ? mid_base[ulong(gm) * ulong(p.R) + ulong(gr)]
                    : 0.0f;
                bs[ld_row][col] = (gn < p.N && gr < p.R)
                    ? b_base[ulong(gn) * ulong(p.R) + ulong(gr)]
                    : bfloat(0.0f);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint r_end = min(32u, p.R - r0);
        for (uint rr = 0u; rr < r_end; ++rr) {
            const float mv0 = ms[m_sub + 0u][rr];
            const float mv1 = ms[m_sub + 1u][rr];
            const float mv2 = ms[m_sub + 2u][rr];
            const float mv3 = ms[m_sub + 3u][rr];
            const float bv0 = float(bs[n_sub + 0u][rr]);
            const float bv1 = float(bs[n_sub + 1u][rr]);
            acc[0][0] = fma(mv0, bv0, acc[0][0]);
            acc[0][1] = fma(mv0, bv1, acc[0][1]);
            acc[1][0] = fma(mv1, bv0, acc[1][0]);
            acc[1][1] = fma(mv1, bv1, acc[1][1]);
            acc[2][0] = fma(mv2, bv0, acc[2][0]);
            acc[2][1] = fma(mv2, bv1, acc[2][1]);
            acc[3][0] = fma(mv3, bv0, acc[3][0]);
            acc[3][1] = fma(mv3, bv1, acc[3][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 4u; ++i) {
        const uint gm = m0 + m_sub + i;
        if (gm >= p.M) continue;
        for (uint j = 0u; j < 2u; ++j) {
            const uint gn = n0 + n_sub + j;
            if (gn >= p.N) continue;
            const ulong y_idx = ulong(gm) * ulong(p.N) + ulong(gn);
            const float y0 = float(y_base[y_idx]);
            y_base[y_idx] = bfloat(fma(p.scale, acc[i][j], y0));
        }
    }
}
