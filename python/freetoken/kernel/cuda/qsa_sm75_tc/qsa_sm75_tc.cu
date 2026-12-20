// SPDX-License-Identifier: Apache-2.0
// Standalone Turing (sm_75) Tensor Core head_dim=256 Sparse QSA Prefill Kernels:
//   1. qsa_prefill_fp16_sm75  (FP16 paged KV cache)
//   2. qsa_prefill_k8v5_sm75  (INT8 K + packed 5-bit V paged KV cache)
//
// K8V5 storage contract:
//   - k_int8_pages: [num_pages, page_size, Hkv, 256] int8, dequantized as k_i8 * k_scale
//     (cast int8->fp16 exactly into SMEM; k_scale applied in fp32 to QK scores).
//   - v_q5_pages:   [num_pages, page_size, Hkv, 160] uint8 (8 x 5-bit fields per 5-byte
//     little-endian group, field i at bits [5i, 5i+5)).
//     * v_zeros == None: two's-complement signed int5 (f ^ 16) - 16 in [-16, 15],
//       dequant = signed_v * v_scale (exact FreeToken K8V5 wire layout).
//     * v_zeros != None: unsigned uint5 f in [0, 31], dequant = f * v_scale + v_zero.
//   - k_scales, v_scales, v_zeros: [num_pages, page_size, Hkv] float32.
//
// SMEM usage: exactly 32,768 bytes (32 KiB) per CTA -> 2 CTAs/SM = 64 KiB/SM on sm_75.
// Uses inline-PTX mma.sync.aligned.m16n8k8 and ldmatrix.sync.aligned.m8n8.x4(.trans).
// Zero cp.async; zero host-device syncs; CUDA-graph safe via getCurrentCUDAStream().

#include "qsa_sm75_tc.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <type_traits>

namespace qsa_sm75 {

// ---------------------------------------------------------------------------
// Kernel 1: FP16 sparse-paged QSA prefill (head_dim = 256)
// ---------------------------------------------------------------------------
template <bool FP16_ACC_PV>
__global__ void __launch_bounds__(QSA_NTHREADS, 2)
qsa_prefill_fp16_kernel(
    const half* __restrict__ q,
    int64_t q_row_stride,
    int64_t q_head_stride,
    const half* __restrict__ k_pages,
    int64_t k_page_stride,
    int64_t k_tok_stride,
    int64_t k_head_stride,
    const half* __restrict__ v_pages,
    int64_t v_page_stride,
    int64_t v_tok_stride,
    int64_t v_head_stride,
    const int32_t* __restrict__ block_indices,
    int64_t bi_q_stride,
    int64_t bi_h_stride,
    int64_t bi_s_stride,
    const int32_t* __restrict__ block_counts,
    int64_t bc_q_stride,
    int64_t bc_h_stride,
    half* __restrict__ o,
    int Tq,
    int Hq,
    int Hkv,
    int num_pages,
    int page_size,
    int max_selected,
    float scale_log2,
    int causal,
    int64_t offs)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 750)
    __trap();
#else
    __shared__ __align__(128) uint8_t sm[QSA_SMEM_BYTES];
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    const uint32_t sK = sbase;
    const uint32_t sV = sbase + QSA_SV_OFF;

    const int t_id = threadIdx.x;
    const int warp = t_id >> 5;
    const int lane = t_id & 31;
    const int gq = lane >> 2;
    const int cq = lane & 3;
    const int lr = lane & 7;
    const int lm = lane >> 3;

    // Schedule heaviest (latest) query blocks first under causal masking.
    const int m_tile = gridDim.x - 1 - blockIdx.x;
    const int hq = blockIdx.y;
    const int hk = hq / (Hq / Hkv);
    const int m0 = m_tile * QSA_BM;
    const int row0 = m0 + 16 * warp + gq;

    uint32_t qf[QSA_HD / 16][2];
    load_q_stage(
        sm, sbase,
        q + static_cast<int64_t>(hq) * q_head_stride,
        q_row_stride, m0, Tq, t_id, warp, lr, lm, qf);

    float oacc[QSA_HD / 8][4];
    #pragma unroll
    for (int dn = 0; dn < QSA_HD / 8; ++dn)
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i) oacc[dn][i] = 0.0f;
    }
    float mrow[2] = {-INFINITY, -INFINITY};
    float lrow[2] = {0.0f, 0.0f};

    int cnt = block_counts[static_cast<int64_t>(m_tile) * bc_q_stride +
                           static_cast<int64_t>(hk) * bc_h_stride];
    if (cnt < 0) cnt = 0;
    if (cnt > max_selected) cnt = max_selected;

    const int sub_per_page = page_size / QSA_BN;
    const int n_total_tiles = cnt * sub_per_page;
    const int32_t* bi_row = block_indices +
                            static_cast<int64_t>(m_tile) * bi_q_stride +
                            static_cast<int64_t>(hk) * bi_h_stride;
    const int last_row_in_block = min(m0 + QSA_BM, Tq) - 1;
    const int64_t max_q_tok = static_cast<int64_t>(last_row_in_block) + offs;
    const int64_t min_warp_q_tok = static_cast<int64_t>(m0 + 16 * warp) + offs;

    const half* k_hk = k_pages + static_cast<int64_t>(hk) * k_head_stride;
    const half* v_hk = v_pages + static_cast<int64_t>(hk) * v_head_stride;

    constexpr int TILE_VEC = (QSA_BN * QSA_ROW_CHUNKS) / QSA_NTHREADS;  // 4 x uint4/thread
    auto load_kv = [&](const half* base_hk, int64_t p_stride, int64_t t_stride,
                       int pid, int off0, uint4* reg)
    {
        const half* page_base = base_hk +
                                static_cast<int64_t>(pid) * p_stride +
                                static_cast<int64_t>(off0) * t_stride;
        #pragma unroll
        for (int j = 0; j < TILE_VEC; ++j)
        {
            const int idx = t_id + j * QSA_NTHREADS;
            const int r = idx / QSA_ROW_CHUNKS;
            const int c = idx % QSA_ROW_CHUNKS;
            reg[j] = *reinterpret_cast<const uint4*>(
                page_base + static_cast<int64_t>(r) * t_stride + c * 8);
        }
    };
    auto store_kv = [&](uint32_t sm_off, const uint4* reg)
    {
        #pragma unroll
        for (int j = 0; j < TILE_VEC; ++j)
        {
            const int idx = t_id + j * QSA_NTHREADS;
            const int r = idx / QSA_ROW_CHUNKS;
            const int c = idx % QSA_ROW_CHUNKS;
            *reinterpret_cast<uint4*>(sm + sm_off + tile_off(r, c)) = reg[j];
        }
    };

    uint4 stage[TILE_VEC];
    int cur_pid = 0;
    int cur_off0 = 0;
    int cur_kt = find_next_valid_subtile(
        0, n_total_tiles, sub_per_page, page_size, num_pages,
        causal, max_q_tok, bi_row, bi_s_stride, cur_pid, cur_off0);

    if (cur_kt < n_total_tiles)
    {
        load_kv(k_hk, k_page_stride, k_tok_stride, cur_pid, cur_off0, stage);
        store_kv(0, stage);
    }
    __syncthreads();

    while (cur_kt < n_total_tiles)
    {
        int next_pid = 0;
        int next_off0 = 0;
        const int next_kt = find_next_valid_subtile(
            cur_kt + 1, n_total_tiles, sub_per_page, page_size, num_pages,
            causal, max_q_tok, bi_row, bi_s_stride, next_pid, next_off0);
        const bool more = (next_kt < n_total_tiles);

        // Prefetch V(cur) into registers while computing Q @ K(cur)^T.
        load_kv(v_hk, v_page_stride, v_tok_stride, cur_pid, cur_off0, stage);

        float s[2][4];
        compute_qk_scores(sbase, sK, warp, lr, lm, qf, s);
        store_kv(QSA_SV_OFF, stage);

        // Prefetch K(next) into registers while running online softmax and P @ V(cur).
        if (more)
        {
            load_kv(k_hk, k_page_stride, k_tok_stride, next_pid, next_off0, stage);
        }

        const int64_t key_base = static_cast<int64_t>(cur_pid) * page_size + cur_off0;
        const bool need_mask = (causal != 0) && (key_base + QSA_BN - 1 > min_warp_q_tok);

        #pragma unroll
        for (int hh = 0; hh < 2; ++hh)
        {
            const int64_t max_allowed = static_cast<int64_t>(row0 + hh * 8) + offs;
            float mx = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt)
            {
                #pragma unroll
                for (int e = 0; e < 2; ++e)
                {
                    float x = s[nt][2 * hh + e] * scale_log2;
                    if (need_mask)
                    {
                        const int64_t key_tok = key_base + 8 * nt + 2 * cq + e;
                        if (key_tok > max_allowed) x = -INFINITY;
                    }
                    s[nt][2 * hh + e] = x;
                    mx = fmaxf(mx, x);
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            const float m_new = fmaxf(mrow[hh], mx);
            const float alpha = (mrow[hh] == -INFINITY || m_new == -INFINITY)
                                    ? 0.0f
                                    : fast_exp2f(mrow[hh] - m_new);
            mrow[hh] = m_new;
            float sum = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt)
            {
                #pragma unroll
                for (int e = 0; e < 2; ++e)
                {
                    const float x = s[nt][2 * hh + e];
                    const float p = (x == -INFINITY) ? 0.0f : fast_exp2f(x - m_new);
                    s[nt][2 * hh + e] = p;
                    sum += p;
                }
            }
            lrow[hh] = lrow[hh] * alpha + sum;
            #pragma unroll
            for (int dn = 0; dn < QSA_HD / 8; ++dn)
            {
                oacc[dn][2 * hh] *= alpha;
                oacc[dn][2 * hh + 1] *= alpha;
            }
        }
        __syncthreads();  // V(cur) visible in sV; all warps done reading K(cur)

        accumulate_pv<FP16_ACC_PV>(sV, lr, lm, s, oacc);

        if (more)
        {
            store_kv(0, stage);
        }
        __syncthreads();  // K(next) visible in sK; all warps done reading V(cur)

        cur_kt = next_kt;
        cur_pid = next_pid;
        cur_off0 = next_off0;
    }

    store_output(o, Tq, Hq, hq, row0, cq, oacc, lrow);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: K8V5 (INT8 K + packed 5-bit V) sparse-paged QSA prefill
// ---------------------------------------------------------------------------
template <bool HAS_V_ZERO, bool FP16_ACC_PV>
__global__ void __launch_bounds__(QSA_NTHREADS, 2)
qsa_prefill_k8v5_kernel(
    const half* __restrict__ q,
    int64_t q_row_stride,
    int64_t q_head_stride,
    const int8_t* __restrict__ k_int8,
    int64_t k_page_stride,
    int64_t k_tok_stride,
    int64_t k_head_stride,
    const float* __restrict__ k_scales,
    int64_t ks_page_stride,
    int64_t ks_tok_stride,
    int64_t ks_head_stride,
    const uint8_t* __restrict__ v_q5,
    int64_t v_page_stride,
    int64_t v_tok_stride,
    int64_t v_head_stride,
    const float* __restrict__ v_scales,
    int64_t vs_page_stride,
    int64_t vs_tok_stride,
    int64_t vs_head_stride,
    const float* __restrict__ v_zeros,
    int64_t vz_page_stride,
    int64_t vz_tok_stride,
    int64_t vz_head_stride,
    const int32_t* __restrict__ block_indices,
    int64_t bi_q_stride,
    int64_t bi_h_stride,
    int64_t bi_s_stride,
    const int32_t* __restrict__ block_counts,
    int64_t bc_q_stride,
    int64_t bc_h_stride,
    half* __restrict__ o,
    int Tq,
    int Hq,
    int Hkv,
    int num_pages,
    int page_size,
    int max_selected,
    float scale_log2,
    int causal,
    int64_t offs)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 750)
    __trap();
#else
    __shared__ __align__(128) uint8_t sm[QSA_SMEM_BYTES];
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    const uint32_t sK = sbase;
    const uint32_t sV = sbase + QSA_SV_OFF;

    const int t_id = threadIdx.x;
    const int warp = t_id >> 5;
    const int lane = t_id & 31;
    const int gq = lane >> 2;
    const int cq = lane & 3;
    const int lr = lane & 7;
    const int lm = lane >> 3;

    const int m_tile = gridDim.x - 1 - blockIdx.x;
    const int hq = blockIdx.y;
    const int hk = hq / (Hq / Hkv);
    const int m0 = m_tile * QSA_BM;
    const int row0 = m0 + 16 * warp + gq;

    uint32_t qf[QSA_HD / 16][2];
    load_q_stage(
        sm, sbase,
        q + static_cast<int64_t>(hq) * q_head_stride,
        q_row_stride, m0, Tq, t_id, warp, lr, lm, qf);

    float oacc[QSA_HD / 8][4];
    #pragma unroll
    for (int dn = 0; dn < QSA_HD / 8; ++dn)
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i) oacc[dn][i] = 0.0f;
    }
    float mrow[2] = {-INFINITY, -INFINITY};
    float lrow[2] = {0.0f, 0.0f};

    int cnt = block_counts[static_cast<int64_t>(m_tile) * bc_q_stride +
                           static_cast<int64_t>(hk) * bc_h_stride];
    if (cnt < 0) cnt = 0;
    if (cnt > max_selected) cnt = max_selected;

    const int sub_per_page = page_size / QSA_BN;
    const int n_total_tiles = cnt * sub_per_page;
    const int32_t* bi_row = block_indices +
                            static_cast<int64_t>(m_tile) * bi_q_stride +
                            static_cast<int64_t>(hk) * bi_h_stride;
    const int last_row_in_block = min(m0 + QSA_BM, Tq) - 1;
    const int64_t max_q_tok = static_cast<int64_t>(last_row_in_block) + offs;
    const int64_t min_warp_q_tok = static_cast<int64_t>(m0 + 16 * warp) + offs;

    const int8_t* k_hk = k_int8 + static_cast<int64_t>(hk) * k_head_stride;
    const float* ks_hk = k_scales + static_cast<int64_t>(hk) * ks_head_stride;
    const uint8_t* v_hk = v_q5 + static_cast<int64_t>(hk) * v_head_stride;
    const float* vs_hk = v_scales + static_cast<int64_t>(hk) * vs_head_stride;
    const float* vz_hk = HAS_V_ZERO
                             ? (v_zeros + static_cast<int64_t>(hk) * vz_head_stride)
                             : nullptr;

    // 4 warps x 4 row iterations = 16 rows; 32 lanes = 32 chunks (8 dims/lane).
    constexpr int ROW_ITERS = QSA_BN / QSA_NWARPS;  // 4

    // K (int8): each lane loads 8 contiguous bytes (uint2) per row, exact coalesced 256 B/row.
    auto load_k_i8 = [&](int pid, int off0, uint2* k_reg)
    {
        const int8_t* page_base = k_hk +
                                  static_cast<int64_t>(pid) * k_page_stride +
                                  static_cast<int64_t>(off0) * k_tok_stride;
        #pragma unroll
        for (int j = 0; j < ROW_ITERS; ++j)
        {
            const int r = warp + j * QSA_NWARPS;
            k_reg[j] = *reinterpret_cast<const uint2*>(
                page_base + static_cast<int64_t>(r) * k_tok_stride + lane * 8);
        }
    };

    // Convert int8 -> fp16 exactly into sK (k_scale is applied in fp32 on QK scores).
    auto store_k_i8 = [&](const uint2* k_reg)
    {
        #pragma unroll
        for (int j = 0; j < ROW_ITERS; ++j)
        {
            const int r = warp + j * QSA_NWARPS;
            *reinterpret_cast<uint4*>(sm + tile_off(r, lane)) = unpack_i8x8_to_h8(k_reg[j]);
        }
    };

    // V (packed int5, 160 B/row = 40 uint32/row = 32 x 5-byte groups):
    // Aligned coalesced load: w0 holds words 0..31 (128 B), w1 holds words 32..39 (32 B).
    auto load_v_q5 = [&](int pid, int off0, uint32_t* w0, uint32_t* w1)
    {
        const uint8_t* page_base = v_hk +
                                   static_cast<int64_t>(pid) * v_page_stride +
                                   static_cast<int64_t>(off0) * v_tok_stride;
        #pragma unroll
        for (int j = 0; j < ROW_ITERS; ++j)
        {
            const int r = warp + j * QSA_NWARPS;
            const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(
                page_base + static_cast<int64_t>(r) * v_tok_stride);
            w0[j] = row_u32[lane];
            w1[j] = (lane < 8) ? row_u32[32 + lane] : 0u;
        }
    };

    // Lane g reconstructs 5-byte group g (bytes [5g, 5g+5)) via warp shuffle, unpacks
    // 8 x 5-bit fields, dequantizes in fp32 with per-(token, head) scale (and optional zero),
    // and writes 8 fp16 (uint4) into XOR-swizzled sV.
    const uint32_t b0 = 5u * static_cast<uint32_t>(lane);
    const uint32_t wi = b0 >> 2;
    const uint32_t wi1 = wi + 1u;
    const uint32_t bs = (b0 & 3u) * 8u;
    const int src_lo0 = static_cast<int>(wi & 31u);
    const int src_lo1 = static_cast<int>(wi & 7u);
    const int src_hi0 = static_cast<int>(wi1 & 31u);
    const int src_hi1 = static_cast<int>(wi1 & 7u);

    auto store_v_q5 = [&](int pid, int off0, const uint32_t* w0, const uint32_t* w1)
    {
        const float* vs_base = vs_hk +
                               static_cast<int64_t>(pid) * vs_page_stride +
                               static_cast<int64_t>(off0) * vs_tok_stride;
        const float* vz_base = HAS_V_ZERO
                                   ? (vz_hk +
                                      static_cast<int64_t>(pid) * vz_page_stride +
                                      static_cast<int64_t>(off0) * vz_tok_stride)
                                   : nullptr;
        #pragma unroll
        for (int j = 0; j < ROW_ITERS; ++j)
        {
            const int r = warp + j * QSA_NWARPS;
            const uint32_t lo_a = __shfl_sync(0xffffffff, w0[j], src_lo0);
            const uint32_t lo_b = __shfl_sync(0xffffffff, w1[j], src_lo1);
            const uint32_t word_lo = (wi < 32u) ? lo_a : lo_b;
            const uint32_t hi_a = __shfl_sync(0xffffffff, w0[j], src_hi0);
            const uint32_t hi_b = __shfl_sync(0xffffffff, w1[j], src_hi1);
            const uint32_t word_hi = (wi1 < 32u) ? hi_a : hi_b;
            const uint64_t grp40 =
                (static_cast<uint64_t>(word_lo) | (static_cast<uint64_t>(word_hi) << 32)) >> bs;

            const float vs = vs_base[static_cast<int64_t>(r) * vs_tok_stride];
            float vz = 0.0f;
            if constexpr (HAS_V_ZERO)
            {
                vz = vz_base[static_cast<int64_t>(r) * vz_tok_stride];
            }
            float vf[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                const uint32_t f = static_cast<uint32_t>((grp40 >> (5 * i)) & 0x1Fu);
                if constexpr (HAS_V_ZERO)
                {
                    vf[i] = static_cast<float>(f) * vs + vz;
                }
                else
                {
                    const int32_t sv = static_cast<int32_t>(f ^ 16u) - 16;
                    vf[i] = static_cast<float>(sv) * vs;
                }
            }
            *reinterpret_cast<uint4*>(sm + QSA_SV_OFF + tile_off(r, lane)) = make_uint4(
                pack_h2(vf[0], vf[1]),
                pack_h2(vf[2], vf[3]),
                pack_h2(vf[4], vf[5]),
                pack_h2(vf[6], vf[7]));
        }
    };

    uint2 k_stage[ROW_ITERS];       // 8 regs (non-overlapping liveness with v_stage)
    uint32_t v_w0[ROW_ITERS];       // 4 regs
    uint32_t v_w1[ROW_ITERS];       // 4 regs

    int cur_pid = 0;
    int cur_off0 = 0;
    int cur_kt = find_next_valid_subtile(
        0, n_total_tiles, sub_per_page, page_size, num_pages,
        causal, max_q_tok, bi_row, bi_s_stride, cur_pid, cur_off0);

    if (cur_kt < n_total_tiles)
    {
        load_k_i8(cur_pid, cur_off0, k_stage);
        store_k_i8(k_stage);
    }
    __syncthreads();

    while (cur_kt < n_total_tiles)
    {
        int next_pid = 0;
        int next_off0 = 0;
        const int next_kt = find_next_valid_subtile(
            cur_kt + 1, n_total_tiles, sub_per_page, page_size, num_pages,
            causal, max_q_tok, bi_row, bi_s_stride, next_pid, next_off0);
        const bool more = (next_kt < n_total_tiles);

        // Prefetch packed int5 V(cur) during Q @ K(cur)^T.
        load_v_q5(cur_pid, cur_off0, v_w0, v_w1);

        float s[2][4];
        compute_qk_scores(sbase, sK, warp, lr, lm, qf, s);
        store_v_q5(cur_pid, cur_off0, v_w0, v_w1);

        // Prefetch int8 K(next) during online softmax and P @ V(cur).
        if (more)
        {
            load_k_i8(next_pid, next_off0, k_stage);
        }

        const float* ks_base = ks_hk +
                               static_cast<int64_t>(cur_pid) * ks_page_stride +
                               static_cast<int64_t>(cur_off0) * ks_tok_stride;
        float ks_eff[2][2];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
        {
            #pragma unroll
            for (int e = 0; e < 2; ++e)
            {
                const int k_local = 8 * nt + 2 * cq + e;
                ks_eff[nt][e] = scale_log2 *
                                ks_base[static_cast<int64_t>(k_local) * ks_tok_stride];
            }
        }

        const int64_t key_base = static_cast<int64_t>(cur_pid) * page_size + cur_off0;
        const bool need_mask = (causal != 0) && (key_base + QSA_BN - 1 > min_warp_q_tok);

        #pragma unroll
        for (int hh = 0; hh < 2; ++hh)
        {
            const int64_t max_allowed = static_cast<int64_t>(row0 + hh * 8) + offs;
            float mx = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt)
            {
                #pragma unroll
                for (int e = 0; e < 2; ++e)
                {
                    float x = s[nt][2 * hh + e] * ks_eff[nt][e];
                    if (need_mask)
                    {
                        const int64_t key_tok = key_base + 8 * nt + 2 * cq + e;
                        if (key_tok > max_allowed) x = -INFINITY;
                    }
                    s[nt][2 * hh + e] = x;
                    mx = fmaxf(mx, x);
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            const float m_new = fmaxf(mrow[hh], mx);
            const float alpha = (mrow[hh] == -INFINITY || m_new == -INFINITY)
                                    ? 0.0f
                                    : fast_exp2f(mrow[hh] - m_new);
            mrow[hh] = m_new;
            float sum = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt)
            {
                #pragma unroll
                for (int e = 0; e < 2; ++e)
                {
                    const float x = s[nt][2 * hh + e];
                    const float p = (x == -INFINITY) ? 0.0f : fast_exp2f(x - m_new);
                    s[nt][2 * hh + e] = p;
                    sum += p;
                }
            }
            lrow[hh] = lrow[hh] * alpha + sum;
            #pragma unroll
            for (int dn = 0; dn < QSA_HD / 8; ++dn)
            {
                oacc[dn][2 * hh] *= alpha;
                oacc[dn][2 * hh + 1] *= alpha;
            }
        }
        __syncthreads();  // V(cur) visible in sV; all warps done reading K(cur)

        accumulate_pv<FP16_ACC_PV>(sV, lr, lm, s, oacc);

        if (more)
        {
            store_k_i8(k_stage);
        }
        __syncthreads();  // K(next) visible in sK; all warps done reading V(cur)

        cur_kt = next_kt;
        cur_pid = next_pid;
        cur_off0 = next_off0;
    }

    store_output(o, Tq, Hq, hq, row0, cq, oacc, lrow);
#endif
}

}  // namespace qsa_sm75

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------
static constexpr double kLog2e = 1.4426950408889634;

at::Tensor qsa_prefill_fp16_sm75(
    at::Tensor q,
    at::Tensor k_pages,
    at::Tensor v_pages,
    at::Tensor block_indices,
    at::Tensor block_counts,
    double scale,
    bool causal,
    c10::optional<int64_t> q_offset,
    bool fp16_acc_pv)
{
    TORCH_CHECK(q.is_cuda() && k_pages.is_cuda() && v_pages.is_cuda() &&
                    block_indices.is_cuda() && block_counts.is_cuda(),
                "all inputs must be CUDA tensors");
    const at::cuda::OptionalCUDAGuard guard(q.device());

    TORCH_CHECK(q.dtype() == at::kHalf && k_pages.dtype() == at::kHalf &&
                    v_pages.dtype() == at::kHalf,
                "q, k_pages, v_pages must be float16");
    TORCH_CHECK(block_indices.dtype() == at::kInt && block_counts.dtype() == at::kInt,
                "block_indices and block_counts must be int32");
    TORCH_CHECK(q.dim() == 3 && k_pages.dim() == 4 && v_pages.dim() == 4,
                "expected q [Tq, Hq, 256], k_pages/v_pages [num_pages, page_size, Hkv, 256]");
    TORCH_CHECK(block_indices.dim() == 3 && block_counts.dim() == 2,
                "expected block_indices [num_q_blocks, Hkv, max_selected], "
                "block_counts [num_q_blocks, Hkv]");

    const int64_t Tq = q.size(0);
    const int64_t Hq = q.size(1);
    const int64_t num_pages = k_pages.size(0);
    const int64_t page_size = k_pages.size(1);
    const int64_t Hkv = k_pages.size(2);
    const int64_t max_selected = block_indices.size(2);
    const int64_t num_q_blocks = (Tq + qsa_sm75::QSA_BM - 1) / qsa_sm75::QSA_BM;

    TORCH_CHECK(q.size(2) == qsa_sm75::QSA_HD && k_pages.size(3) == qsa_sm75::QSA_HD &&
                    v_pages.size(3) == qsa_sm75::QSA_HD,
                "head_dim must be 256");
    TORCH_CHECK(v_pages.sizes() == k_pages.sizes(), "v_pages shape must match k_pages");
    TORCH_CHECK(Hkv > 0 && Hq > 0 && (Hq % Hkv) == 0, "Hq must be divisible by Hkv");
    TORCH_CHECK(page_size > 0 && (page_size % qsa_sm75::QSA_BN) == 0,
                "page_size must be a positive multiple of 16");
    TORCH_CHECK(max_selected >= 0, "max_selected must be non-negative");
    TORCH_CHECK(block_indices.size(0) == num_q_blocks && block_indices.size(1) == Hkv,
                "block_indices shape mismatch (expected [ceil(Tq/64), Hkv, max_selected])");
    TORCH_CHECK(block_counts.size(0) == num_q_blocks && block_counts.size(1) == Hkv,
                "block_counts shape mismatch (expected [ceil(Tq/64), Hkv])");

    TORCH_CHECK(q.stride(2) == 1 && k_pages.stride(3) == 1 && v_pages.stride(3) == 1,
                "last dim of q, k_pages, v_pages must be contiguous");
    TORCH_CHECK((q.stride(0) % 8) == 0 && (q.stride(1) % 8) == 0 &&
                    (k_pages.stride(0) % 8) == 0 && (k_pages.stride(1) % 8) == 0 &&
                    (k_pages.stride(2) % 8) == 0 && (v_pages.stride(0) % 8) == 0 &&
                    (v_pages.stride(1) % 8) == 0 && (v_pages.stride(2) % 8) == 0,
                "q, k_pages, v_pages strides must be 16-byte (8-half) aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(q.data_ptr()) & 15) == 0 &&
                    (reinterpret_cast<uintptr_t>(k_pages.data_ptr()) & 15) == 0 &&
                    (reinterpret_cast<uintptr_t>(v_pages.data_ptr()) & 15) == 0,
                "q, k_pages, v_pages pointers must be 16-byte aligned");

    at::Tensor o = at::empty({Tq, Hq, qsa_sm75::QSA_HD}, q.options());
    if (Tq == 0) return o;
    TORCH_CHECK((reinterpret_cast<uintptr_t>(o.data_ptr()) & 3) == 0,
                "output pointer must be 4-byte aligned");

    const int64_t Tkv = num_pages * page_size;
    const int64_t offs = q_offset.has_value() ? q_offset.value() : (Tkv - Tq);
    const float scale_log2 = static_cast<float>(scale * kLog2e);
    const dim3 grid(static_cast<unsigned int>(num_q_blocks), static_cast<unsigned int>(Hq));
    const auto stream = at::cuda::getCurrentCUDAStream();

    if (fp16_acc_pv)
    {
        qsa_sm75::qsa_prefill_fp16_kernel<true><<<grid, qsa_sm75::QSA_NTHREADS, 0, stream>>>(
            reinterpret_cast<const half*>(q.data_ptr()),
            q.stride(0), q.stride(1),
            reinterpret_cast<const half*>(k_pages.data_ptr()),
            k_pages.stride(0), k_pages.stride(1), k_pages.stride(2),
            reinterpret_cast<const half*>(v_pages.data_ptr()),
            v_pages.stride(0), v_pages.stride(1), v_pages.stride(2),
            block_indices.data_ptr<int32_t>(),
            block_indices.stride(0), block_indices.stride(1), block_indices.stride(2),
            block_counts.data_ptr<int32_t>(),
            block_counts.stride(0), block_counts.stride(1),
            reinterpret_cast<half*>(o.data_ptr()),
            static_cast<int>(Tq), static_cast<int>(Hq), static_cast<int>(Hkv),
            static_cast<int>(num_pages), static_cast<int>(page_size),
            static_cast<int>(max_selected), scale_log2, causal ? 1 : 0, offs);
    }
    else
    {
        qsa_sm75::qsa_prefill_fp16_kernel<false><<<grid, qsa_sm75::QSA_NTHREADS, 0, stream>>>(
            reinterpret_cast<const half*>(q.data_ptr()),
            q.stride(0), q.stride(1),
            reinterpret_cast<const half*>(k_pages.data_ptr()),
            k_pages.stride(0), k_pages.stride(1), k_pages.stride(2),
            reinterpret_cast<const half*>(v_pages.data_ptr()),
            v_pages.stride(0), v_pages.stride(1), v_pages.stride(2),
            block_indices.data_ptr<int32_t>(),
            block_indices.stride(0), block_indices.stride(1), block_indices.stride(2),
            block_counts.data_ptr<int32_t>(),
            block_counts.stride(0), block_counts.stride(1),
            reinterpret_cast<half*>(o.data_ptr()),
            static_cast<int>(Tq), static_cast<int>(Hq), static_cast<int>(Hkv),
            static_cast<int>(num_pages), static_cast<int>(page_size),
            static_cast<int>(max_selected), scale_log2, causal ? 1 : 0, offs);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return o;
}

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
    c10::optional<int64_t> q_offset,
    bool fp16_acc_pv)
{
    const bool has_v_zero = v_zeros.has_value() && v_zeros.value().defined();
    TORCH_CHECK(q.is_cuda() && k_int8_pages.is_cuda() && k_scales.is_cuda() &&
                    v_q5_pages.is_cuda() && v_scales.is_cuda() &&
                    block_indices.is_cuda() && block_counts.is_cuda(),
                "all inputs must be CUDA tensors");
    if (has_v_zero)
    {
        TORCH_CHECK(v_zeros.value().is_cuda(), "v_zeros must be a CUDA tensor");
    }
    const at::cuda::OptionalCUDAGuard guard(q.device());

    constexpr int64_t V_PACKED_BYTES = (qsa_sm75::QSA_HD * 5) / 8;  // 160 bytes
    TORCH_CHECK(q.dtype() == at::kHalf, "q must be float16");
    TORCH_CHECK(k_int8_pages.dtype() == at::kChar, "k_int8_pages must be int8");
    TORCH_CHECK(v_q5_pages.dtype() == at::kByte, "v_q5_pages must be uint8");
    TORCH_CHECK(k_scales.dtype() == at::kFloat && v_scales.dtype() == at::kFloat,
                "k_scales and v_scales must be float32");
    if (has_v_zero)
    {
        TORCH_CHECK(v_zeros.value().dtype() == at::kFloat, "v_zeros must be float32");
    }
    TORCH_CHECK(block_indices.dtype() == at::kInt && block_counts.dtype() == at::kInt,
                "block_indices and block_counts must be int32");

    TORCH_CHECK(q.dim() == 3 && k_int8_pages.dim() == 4 && v_q5_pages.dim() == 4,
                "expected q [Tq, Hq, 256], k_int8_pages [P, S, Hkv, 256], "
                "v_q5_pages [P, S, Hkv, 160]");
    TORCH_CHECK(k_scales.dim() == 3 && v_scales.dim() == 3,
                "k_scales and v_scales must be [num_pages, page_size, Hkv]");
    TORCH_CHECK(block_indices.dim() == 3 && block_counts.dim() == 2,
                "expected block_indices [num_q_blocks, Hkv, max_selected], "
                "block_counts [num_q_blocks, Hkv]");

    const int64_t Tq = q.size(0);
    const int64_t Hq = q.size(1);
    const int64_t num_pages = k_int8_pages.size(0);
    const int64_t page_size = k_int8_pages.size(1);
    const int64_t Hkv = k_int8_pages.size(2);
    const int64_t max_selected = block_indices.size(2);
    const int64_t num_q_blocks = (Tq + qsa_sm75::QSA_BM - 1) / qsa_sm75::QSA_BM;

    TORCH_CHECK(q.size(2) == qsa_sm75::QSA_HD && k_int8_pages.size(3) == qsa_sm75::QSA_HD,
                "head_dim must be 256");
    TORCH_CHECK(v_q5_pages.size(0) == num_pages && v_q5_pages.size(1) == page_size &&
                    v_q5_pages.size(2) == Hkv && v_q5_pages.size(3) == V_PACKED_BYTES,
                "v_q5_pages must have shape [num_pages, page_size, Hkv, 160]");
    TORCH_CHECK(k_scales.size(0) == num_pages && k_scales.size(1) == page_size &&
                    k_scales.size(2) == Hkv,
                "k_scales shape mismatch");
    TORCH_CHECK(v_scales.size(0) == num_pages && v_scales.size(1) == page_size &&
                    v_scales.size(2) == Hkv,
                "v_scales shape mismatch");
    if (has_v_zero)
    {
        const at::Tensor& vz = v_zeros.value();
        TORCH_CHECK(vz.dim() == 3 && vz.size(0) == num_pages &&
                        vz.size(1) == page_size && vz.size(2) == Hkv,
                    "v_zeros shape mismatch (expected [num_pages, page_size, Hkv])");
    }

    TORCH_CHECK(Hkv > 0 && Hq > 0 && (Hq % Hkv) == 0, "Hq must be divisible by Hkv");
    TORCH_CHECK(page_size > 0 && (page_size % qsa_sm75::QSA_BN) == 0,
                "page_size must be a positive multiple of 16");
    TORCH_CHECK(max_selected >= 0, "max_selected must be non-negative");
    TORCH_CHECK(block_indices.size(0) == num_q_blocks && block_indices.size(1) == Hkv,
                "block_indices shape mismatch (expected [ceil(Tq/64), Hkv, max_selected])");
    TORCH_CHECK(block_counts.size(0) == num_q_blocks && block_counts.size(1) == Hkv,
                "block_counts shape mismatch (expected [ceil(Tq/64), Hkv])");

    TORCH_CHECK(q.stride(2) == 1 && k_int8_pages.stride(3) == 1 && v_q5_pages.stride(3) == 1,
                "last dim of q, k_int8_pages, v_q5_pages must be contiguous");
    TORCH_CHECK((q.stride(0) % 8) == 0 && (q.stride(1) % 8) == 0 &&
                    (k_int8_pages.stride(0) % 8) == 0 && (k_int8_pages.stride(1) % 8) == 0 &&
                    (k_int8_pages.stride(2) % 8) == 0 && (v_q5_pages.stride(0) % 4) == 0 &&
                    (v_q5_pages.stride(1) % 4) == 0 && (v_q5_pages.stride(2) % 4) == 0,
                "stride alignment violated (q: 16 B, k_int8: 8 B, v_q5: 4 B)");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(q.data_ptr()) & 15) == 0 &&
                    (reinterpret_cast<uintptr_t>(k_int8_pages.data_ptr()) & 7) == 0 &&
                    (reinterpret_cast<uintptr_t>(v_q5_pages.data_ptr()) & 3) == 0,
                "pointer alignment violated (q: 16 B, k_int8: 8 B, v_q5: 4 B)");

    at::Tensor o = at::empty({Tq, Hq, qsa_sm75::QSA_HD}, q.options());
    if (Tq == 0) return o;
    TORCH_CHECK((reinterpret_cast<uintptr_t>(o.data_ptr()) & 3) == 0,
                "output pointer must be 4-byte aligned");

    const float* vz_ptr = nullptr;
    int64_t vz_ps = 0, vz_ts = 0, vz_hs = 0;
    if (has_v_zero)
    {
        const at::Tensor& vz = v_zeros.value();
        vz_ptr = vz.data_ptr<float>();
        vz_ps = vz.stride(0);
        vz_ts = vz.stride(1);
        vz_hs = vz.stride(2);
    }

    const int64_t Tkv = num_pages * page_size;
    const int64_t offs = q_offset.has_value() ? q_offset.value() : (Tkv - Tq);
    const float scale_log2 = static_cast<float>(scale * kLog2e);
    const dim3 grid(static_cast<unsigned int>(num_q_blocks), static_cast<unsigned int>(Hq));
    const auto stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&](auto hz_tag, auto fp16_tag)
    {
        constexpr bool HZ = decltype(hz_tag)::value;
        constexpr bool FA = decltype(fp16_tag)::value;
        qsa_sm75::qsa_prefill_k8v5_kernel<HZ, FA><<<grid, qsa_sm75::QSA_NTHREADS, 0, stream>>>(
            reinterpret_cast<const half*>(q.data_ptr()),
            q.stride(0), q.stride(1),
            k_int8_pages.data_ptr<int8_t>(),
            k_int8_pages.stride(0), k_int8_pages.stride(1), k_int8_pages.stride(2),
            k_scales.data_ptr<float>(),
            k_scales.stride(0), k_scales.stride(1), k_scales.stride(2),
            v_q5_pages.data_ptr<uint8_t>(),
            v_q5_pages.stride(0), v_q5_pages.stride(1), v_q5_pages.stride(2),
            v_scales.data_ptr<float>(),
            v_scales.stride(0), v_scales.stride(1), v_scales.stride(2),
            vz_ptr, vz_ps, vz_ts, vz_hs,
            block_indices.data_ptr<int32_t>(),
            block_indices.stride(0), block_indices.stride(1), block_indices.stride(2),
            block_counts.data_ptr<int32_t>(),
            block_counts.stride(0), block_counts.stride(1),
            reinterpret_cast<half*>(o.data_ptr()),
            static_cast<int>(Tq), static_cast<int>(Hq), static_cast<int>(Hkv),
            static_cast<int>(num_pages), static_cast<int>(page_size),
            static_cast<int>(max_selected), scale_log2, causal ? 1 : 0, offs);
    };

    if (has_v_zero)
    {
        if (fp16_acc_pv) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    }
    else
    {
        if (fp16_acc_pv) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return o;
}
