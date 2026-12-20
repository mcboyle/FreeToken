// SPDX-License-Identifier: Apache-2.0
// Standalone Turing (sm_75) Tensor Core head_dim=256 Sparse QSA Prefill Kernel.
// Original Apache-2.0 implementation using inline-PTX mma.sync.aligned.m16n8k8
// and ldmatrix.sync.aligned.m8n8.x4 within a 32 KiB per-CTA shared memory budget
// (2 CTAs/SM = 64 KiB/SM on Turing). Zero cp.async; CUDA-graph safe.

#pragma once

#include <ATen/ATen.h>
#include <c10/util/Optional.h>

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cmath>

namespace qsa_sm75 {

// Geometry constants for head_dim = 256 on Turing (sm_75).
constexpr int QSA_HD = 256;
constexpr int QSA_BM = 64;                      // 4 warps x 16 query rows
constexpr int QSA_BN = 16;                      // 16 keys per KV sub-tile
constexpr int QSA_NWARPS = 4;
constexpr int QSA_NTHREADS = QSA_NWARPS * 32;   // 128 threads/CTA
constexpr int QSA_ROW_CHUNKS = QSA_HD / 8;      // 32 x 16-byte chunks (8 fp16 each) per 512 B row
constexpr int QSA_HALF_CHUNKS = QSA_ROW_CHUNKS / 2;  // 16 chunks = 128 dims

// Shared memory layout (total = 32,768 bytes = 32 KiB per CTA):
//   [    0,  8192): K tile [BN=16, HD=256] fp16, XOR-swizzled
//   [ 8192, 16384): V tile [BN=16, HD=256] fp16, XOR-swizzled
//   [16384, 32768): Q high [BM=64, 128..255] fp16, XOR-swizzled (persistent)
// During prologue only, [0, 16384) stages Q low [BM=64, 0..127] before loading into registers.
constexpr uint32_t QSA_KV_TILE_BYTES = QSA_BN * QSA_HD * 2;  // 8,192 B
constexpr uint32_t QSA_SV_OFF = QSA_KV_TILE_BYTES;           // 8,192 B
constexpr uint32_t QSA_QH_OFF = 2 * QSA_KV_TILE_BYTES;       // 16,384 B
constexpr uint32_t QSA_SMEM_BYTES = QSA_BM * QSA_HD * 2;     // 32,768 B

static_assert(QSA_QH_OFF == (QSA_BM * (QSA_HD / 2) * 2), "QH must occupy upper 16 KiB");
static_assert(QSA_SMEM_BYTES == 32768, "Total static SMEM must be 32 KiB (2 CTAs/SM <= 64 KiB)");

// XOR-swizzled byte offsets (bank-conflict-free for 128-bit stores & ldmatrix.x4 loads).
static __device__ __forceinline__ uint32_t tile_off(int r, int c)
{
    return static_cast<uint32_t>((r * QSA_ROW_CHUNKS + (c ^ (r & 7))) * 16);
}

static __device__ __forceinline__ uint32_t ql_off(int r, int c)
{
    return static_cast<uint32_t>((r * QSA_HALF_CHUNKS + (c ^ (r & 7))) * 16);
}

static __device__ __forceinline__ uint32_t qh_off(int r, int c)
{
    return QSA_QH_OFF + static_cast<uint32_t>((r * QSA_HALF_CHUNKS + (c ^ (r & 7))) * 16);
}

// Inline-PTX Turing (sm_75+) Tensor Core MMA: D = A * B + C, shape m16n8k8.
// Lane decomposition: group = lane >> 2 (0..7), tid = lane & 3 (0..3).
// A: [16, 8] row-major fp16 (a0: rows g,   cols 2t,2t+1; a1: rows g+8, cols 2t,2t+1).
// B: [8, 8]  col-major fp16 (b0: rows 2t,2t+1, col g; equivalently [N=8,K=8] row-major).
// C: [16, 8] row-major f32  (c0..c1: row g cols 2t,2t+1; c2..c3: row g+8 cols 2t,2t+1).
static __device__ __forceinline__ void mma_m16n8k8_f32(
    float* c, uint32_t a0, uint32_t a1, uint32_t b)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b));
}

// Optional fp16-accumulate m16n8k8 for 2x throughput on GeForce Turing (RTX 20xx).
// Accumulates within each 16-key tile (P in [0, 1]) before widening into fp32 oacc.
static __device__ __forceinline__ void mma_m16n8k8_f16(
    uint32_t* c, uint32_t a0, uint32_t a1, uint32_t b)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3}, {%4}, {%0, %1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a0), "r"(a1), "r"(b));
}

// Inline-PTX ldmatrix: 4 x 8x8 b16 matrices from shared memory (lane addr = row lr of matrix lm).
static __device__ __forceinline__ void ldmatrix_x4(uint32_t* r, uint32_t saddr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(saddr));
}

// Transposed ldmatrix for V tile (k=key row, n=head_dim col -> col-major B fragment).
static __device__ __forceinline__ void ldmatrix_x4_trans(uint32_t* r, uint32_t saddr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(saddr));
}

static __device__ __forceinline__ float fast_exp2f(float x)
{
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

static __device__ __forceinline__ uint32_t pack_h2(float a, float b)
{
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

static __device__ __forceinline__ int32_t extract_i8(uint32_t w, int shift)
{
    return static_cast<int32_t>(static_cast<int8_t>((w >> shift) & 0xFFu));
}

static __device__ __forceinline__ uint4 unpack_i8x8_to_h8(uint2 raw)
{
    return make_uint4(
        pack_h2(static_cast<float>(extract_i8(raw.x, 0)),
                static_cast<float>(extract_i8(raw.x, 8))),
        pack_h2(static_cast<float>(extract_i8(raw.x, 16)),
                static_cast<float>(extract_i8(raw.x, 24))),
        pack_h2(static_cast<float>(extract_i8(raw.y, 0)),
                static_cast<float>(extract_i8(raw.y, 8))),
        pack_h2(static_cast<float>(extract_i8(raw.y, 16)),
                static_cast<float>(extract_i8(raw.y, 24))));
}

// Find next valid, non-future BN-key sub-tile across the sparse selected pages.
// Returns n_total_tiles when no more visible sub-tiles remain.
static __device__ __forceinline__ int find_next_valid_subtile(
    int start_kt,
    int n_total_tiles,
    int sub_per_page,
    int page_size,
    int num_pages,
    int causal,
    int64_t max_q_tok,
    const int32_t* __restrict__ bi_row,
    int64_t bi_s_stride,
    int& out_pid,
    int& out_off0)
{
    for (int t = start_kt; t < n_total_tiles; ++t)
    {
        const int sel = t / sub_per_page;
        const int off0 = (t - sel * sub_per_page) * QSA_BN;
        const int pid = bi_row[static_cast<int64_t>(sel) * bi_s_stride];
        if (pid < 0 || pid >= num_pages) continue;
        if (causal && (static_cast<int64_t>(pid) * page_size + off0 > max_q_tok)) continue;
        out_pid = pid;
        out_off0 = off0;
        return t;
    }
    return n_total_tiles;
}

// Stage Q [64, 256]: dims 0..127 -> warp register fragments qf[16][2] (32 regs);
// dims 128..255 -> persistent upper 16 KiB of shared memory (QH).
static __device__ __forceinline__ void load_q_stage(
    uint8_t* sm,
    uint32_t sbase,
    const half* __restrict__ q_head_ptr,
    int64_t q_row_stride,
    int m0,
    int Tq,
    int t_id,
    int warp,
    int lr,
    int lm,
    uint32_t qf[QSA_HD / 16][2])
{
    #pragma unroll
    for (int j = 0; j < (QSA_BM * QSA_ROW_CHUNKS) / QSA_NTHREADS; ++j)
    {
        const int idx = t_id + j * QSA_NTHREADS;
        const int r = idx / QSA_ROW_CHUNKS;
        const int c = idx % QSA_ROW_CHUNKS;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (m0 + r < Tq)
        {
            val = *reinterpret_cast<const uint4*>(
                q_head_ptr + static_cast<int64_t>(m0 + r) * q_row_stride + c * 8);
        }
        if (c < QSA_HALF_CHUNKS)
        {
            *reinterpret_cast<uint4*>(sm + ql_off(r, c)) = val;
        }
        else
        {
            *reinterpret_cast<uint4*>(sm + qh_off(r, c - QSA_HALF_CHUNKS)) = val;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < QSA_HD / 16; kk += 2)
    {
        uint32_t r4[4];
        const int row = 16 * warp + lr + (lm & 1) * 8;
        ldmatrix_x4(r4, sbase + ql_off(row, kk + (lm >> 1)));
        qf[kk][0] = r4[0];
        qf[kk][1] = r4[1];
        qf[kk + 1][0] = r4[2];
        qf[kk + 1][1] = r4[3];
    }
    __syncthreads();
}

// Compute S = Q @ K^T (16x16 per warp: two m16n8 tiles) using persistent qf + QH + sK.
static __device__ __forceinline__ void compute_qk_scores(
    uint32_t sbase,
    uint32_t sK,
    int warp,
    int lr,
    int lm,
    const uint32_t qf[QSA_HD / 16][2],
    float s[2][4])
{
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt)
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i) s[nt][i] = 0.0f;
    }

    #pragma unroll
    for (int kk = 0; kk < QSA_HD / 8; kk += 2)
    {
        uint32_t b[4];
        ldmatrix_x4(b, sK + tile_off(8 * (lm & 1) + lr, kk + (lm >> 1)));
        uint32_t a[4];
        if (kk < QSA_HD / 16)
        {
            a[0] = qf[kk][0];
            a[1] = qf[kk][1];
            a[2] = qf[kk + 1][0];
            a[3] = qf[kk + 1][1];
        }
        else
        {
            ldmatrix_x4(a, sbase + qh_off(16 * warp + lr + (lm & 1) * 8,
                                          kk - QSA_HD / 16 + (lm >> 1)));
        }
        mma_m16n8k8_f32(s[0], a[0], a[1], b[0]);
        mma_m16n8k8_f32(s[1], a[0], a[1], b[1]);
        mma_m16n8k8_f32(s[0], a[2], a[3], b[2]);
        mma_m16n8k8_f32(s[1], a[2], a[3], b[3]);
    }
}

// Accumulate O += P @ V for one 16-key tile from sV.
// When FP16_ACC_PV is true: accumulates each 16-key tile in fp16 MMA (2x GeForce Turing rate)
// then widens into fp32 oacc. When false: accumulates directly into fp32 oacc (zero temp regs).
template <bool FP16_ACC_PV>
static __device__ __forceinline__ void accumulate_pv(
    uint32_t sV,
    int lr,
    int lm,
    const float s[2][4],
    float oacc[QSA_HD / 8][4])
{
    uint32_t pa[QSA_BN / 8][2];
    #pragma unroll
    for (int j = 0; j < QSA_BN / 8; ++j)
    {
        pa[j][0] = pack_h2(s[j][0], s[j][1]);
        pa[j][1] = pack_h2(s[j][2], s[j][3]);
    }

    #pragma unroll
    for (int dn = 0; dn < QSA_HD / 8; dn += 4)
    {
        if constexpr (FP16_ACC_PV)
        {
            uint32_t t[4][2] = {};
            #pragma unroll
            for (int j = 0; j < QSA_BN / 8; ++j)
            {
                uint32_t b[4];
                ldmatrix_x4_trans(b, sV + tile_off(8 * j + lr, dn + lm));
                #pragma unroll
                for (int x = 0; x < 4; ++x)
                {
                    mma_m16n8k8_f16(t[x], pa[j][0], pa[j][1], b[x]);
                }
            }
            #pragma unroll
            for (int x = 0; x < 4; ++x)
            {
                const float2 lo = __half22float2(*reinterpret_cast<const half2*>(&t[x][0]));
                const float2 hi = __half22float2(*reinterpret_cast<const half2*>(&t[x][1]));
                oacc[dn + x][0] += lo.x;
                oacc[dn + x][1] += lo.y;
                oacc[dn + x][2] += hi.x;
                oacc[dn + x][3] += hi.y;
            }
        }
        else
        {
            #pragma unroll
            for (int j = 0; j < QSA_BN / 8; ++j)
            {
                uint32_t b[4];
                ldmatrix_x4_trans(b, sV + tile_off(8 * j + lr, dn + lm));
                #pragma unroll
                for (int x = 0; x < 4; ++x)
                {
                    mma_m16n8k8_f32(oacc[dn + x], pa[j][0], pa[j][1], b[x]);
                }
            }
        }
    }
}

// Normalize and store final fp16 output rows [Tq, Hq, 256] contiguous.
static __device__ __forceinline__ void store_output(
    half* __restrict__ o,
    int Tq,
    int Hq,
    int hq,
    int row0,
    int cq,
    const float oacc[QSA_HD / 8][4],
    const float lrow[2])
{
    #pragma unroll
    for (int hh = 0; hh < 2; ++hh)
    {
        float l = lrow[hh];
        l += __shfl_xor_sync(0xffffffff, l, 1);
        l += __shfl_xor_sync(0xffffffff, l, 2);
        const int row = row0 + hh * 8;
        if (row < Tq)
        {
            const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            half* o_row = o + (static_cast<int64_t>(row) * Hq + hq) * QSA_HD;
            #pragma unroll
            for (int dn = 0; dn < QSA_HD / 8; ++dn)
            {
                *reinterpret_cast<uint32_t*>(o_row + 8 * dn + 2 * cq) =
                    pack_h2(oacc[dn][2 * hh] * inv, oacc[dn][2 * hh + 1] * inv);
            }
        }
    }
}

}  // namespace qsa_sm75
#endif  // __CUDACC__

// Host entry points (exposed via pybind11 in binding.cpp).
// Both kernels accept at::cuda::getCurrentCUDAStream() for CUDA-graph safety.
at::Tensor qsa_prefill_fp16_sm75(
    at::Tensor q,
    at::Tensor k_pages,
    at::Tensor v_pages,
    at::Tensor block_indices,
    at::Tensor block_counts,
    double scale,
    bool causal,
    c10::optional<int64_t> q_offset = c10::nullopt,
    bool fp16_acc_pv = false);

at::Tensor qsa_prefill_k8v5_sm75(
    at::Tensor q,
    at::Tensor k_int8_pages,
    at::Tensor k_scales,
    at::Tensor v_q5_pages,
    at::Tensor v_scales,
    c10::optional<at::Tensor> v_zeros,
    at::Tensor block_indices,
    at::Tensor block_counts,
    double scale,
    bool causal,
    c10::optional<int64_t> q_offset = c10::nullopt,
    bool fp16_acc_pv = false);
