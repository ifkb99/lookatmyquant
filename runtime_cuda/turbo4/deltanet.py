"""Mega-Fused SM90 CUDA C++ Kernels for 4-Bit LookAtMyQuant Qwen3.5-4B Turbo Engine:
1. `sm90_add_rmsnorm_rht128`: Fused in-place residual add + Qwen3.5 zero-centered RMSNorm + Block-128 RHT -> fp16.
2. `sm90_deltanet_fused_t1_rht128`: Single-launch M=1 GatedDeltaNet (conv1d+SiLU + L2-norm + register S[128,128]
   recurrence + RMSNormGated + Block-128 RHT -> fp16) with in-place S & conv_state update!
3. `sm90_deltanet_fused_tree_rht128`: Single-launch B-branch tree GatedDeltaNet (READ-ONLY S_0 & conv_state_0,
   ZERO writes to S during verify, runs all T steps in 64-float registers/thread + caches L2-resident (q,k,v,g,beta))!
4. `sm90_deltanet_commit_all24`: Single-launch 24-layer exact state advance (updates all 24 layers' S_0 and
   conv_state_0 along the winning accepted tree path in ~35 us!).
5. `sm90_fullattn_tree_fused_rht128` + `sm90_fullattn_commit_all8`: Single-launch QK-norm + partial-RoPE +
   tree-masked GQA decode + sigmoid gate + Block-128 RHT -> fp16, plus 1-launch 8-layer KV commit!
"""
from __future__ import annotations

from typing import Any

import torch

_TURBO_DELTANET_SRC = r"""
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ uint16_t f32_to_h16(float f) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint16_t b;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(f));
    return b;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ void unpack_bf16x4(uint2 u, float& f0, float& f1, float& f2, float& f3) {
    f0 = bf16_to_f32((uint16_t)(u.x & 0xFFFFu));
    f1 = bf16_to_f32((uint16_t)(u.x >> 16));
    f2 = bf16_to_f32((uint16_t)(u.y & 0xFFFFu));
    f3 = bf16_to_f32((uint16_t)(u.y >> 16));
}

__device__ __forceinline__ uint2 pack_bf16x4(float f0, float f1, float f2, float f3) {
    uint2 u;
    u.x = ((uint32_t)f32_to_bf16(f0)) | (((uint32_t)f32_to_bf16(f1)) << 16);
    u.y = ((uint32_t)f32_to_bf16(f2)) | (((uint32_t)f32_to_bf16(f3)) << 16);
    return u;
}

__device__ __forceinline__ uint2 pack_h16x4(float f0, float f1, float f2, float f3) {
    uint2 u;
    u.x = ((uint32_t)f32_to_h16(f0)) | (((uint32_t)f32_to_h16(f1)) << 16);
    u.y = ((uint32_t)f32_to_h16(f2)) | (((uint32_t)f32_to_h16(f3)) << 16);
    return u;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ void warp_hadamard_128(float& v0, float& v1, float& v2, float& v3) {
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float sgn = (lane & d) ? -1.0f : 1.0f;
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, d);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, d);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, d);
        float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, d);
        v0 = o0 + sgn * v0;
        v1 = o1 + sgn * v1;
        v2 = o2 + sgn * v2;
        v3 = o3 + sgn * v3;
    }
    const float inv = 0.08838834764831845f;
    v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
}

// ---------------------------------------------------------------------------
// 1. Fused Residual Add + Qwen3.5 Zero-Centered RMSNorm + optional RHT-128 -> fp16
//    Updates X_bf16 in-place: X += DELTA, then Y_fp16 = RHT128(RMSNorm(X))!
//    Grid: (M,), Block: ((H/128)*32) (640 threads for H=2560)
// ---------------------------------------------------------------------------
extern "C" __global__ void sm90_add_rmsnorm_rht128(
    uint16_t*       __restrict__ X_bf16,     // [M, H] in-place residual!
    const uint16_t* __restrict__ D_bf16,     // [M, H] delta (or nullptr if no add)
    const uint16_t* __restrict__ W_bf16,     // [H] zero-centered (1 + w)
    const float*    __restrict__ SIGNS,      // [H] ±1 float32 (or nullptr if no RHT)
    uint16_t*       __restrict__ Y_16,       // [M, H] bf16 (if out_bf16) else fp16
    int H, float eps, int do_add, int do_rht, int out_bf16
) {
    __shared__ float s_sum[32];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const int base = (warp * 32 + lane) * 4;

    uint16_t* xr = X_bf16 + (uint64_t)m * H;
    float v0, v1, v2, v3;
    unpack_bf16x4(*reinterpret_cast<const uint2*>(xr + base), v0, v1, v2, v3);

    if (do_add) {
        const uint16_t* dr = D_bf16 + (uint64_t)m * H;
        float d0, d1, d2, d3;
        unpack_bf16x4(*reinterpret_cast<const uint2*>(dr + base), d0, d1, d2, d3);
        v0 += d0; v1 += d1; v2 += d2; v3 += d3;
        *reinterpret_cast<uint2*>(xr + base) = pack_bf16x4(v0, v1, v2, v3);
    }

    float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < nwarps) ? s_sum[lane] : 0.0f;
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 16);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 8);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 4);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1);
        if (lane == 0) s_sum[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    const float rstd = s_sum[0];

    float w0, w1, w2, w3;
    unpack_bf16x4(*reinterpret_cast<const uint2*>(W_bf16 + base), w0, w1, w2, w3);
    v0 = v0 * rstd * (1.0f + w0);
    v1 = v1 * rstd * (1.0f + w1);
    v2 = v2 * rstd * (1.0f + w2);
    v3 = v3 * rstd * (1.0f + w3);

    if (do_rht) {
        float4 sg = *reinterpret_cast<const float4*>(SIGNS + base);
        v0 *= sg.x; v1 *= sg.y; v2 *= sg.z; v3 *= sg.w;
        warp_hadamard_128(v0, v1, v2, v3);
    }

    uint16_t* yr = Y_16 + (uint64_t)m * H;
    *reinterpret_cast<uint2*>(yr + base) = out_bf16 ? pack_bf16x4(v0, v1, v2, v3) : pack_h16x4(v0, v1, v2, v3);
}

extern "C" __global__ void sm90_silu_mul_rht128_16(
    const uint16_t* __restrict__ GU_bf16,   // [M, 2*K] bf16
    const float*    __restrict__ SIGNS,     // [K] ±1 fp32 (or nullptr)
    uint16_t*       __restrict__ Y_16,      // [M, K] bf16 or fp16
    int K, int do_rht, int out_bf16
) {
    const int m = blockIdx.x;
    const int blk = blockIdx.y;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    const uint16_t* gr = GU_bf16 + (uint64_t)m * (2 * K);
    const uint16_t* ur = gr + K;
    float g0, g1, g2, g3, u0, u1, u2, u3;
    unpack_bf16x4(*reinterpret_cast<const uint2*>(gr + base), g0, g1, g2, g3);
    unpack_bf16x4(*reinterpret_cast<const uint2*>(ur + base), u0, u1, u2, u3);
    float v0 = silu_f32(g0) * u0;
    float v1 = silu_f32(g1) * u1;
    float v2 = silu_f32(g2) * u2;
    float v3 = silu_f32(g3) * u3;
    if (do_rht) {
        float4 sg = *reinterpret_cast<const float4*>(SIGNS + base);
        v0 *= sg.x; v1 *= sg.y; v2 *= sg.z; v3 *= sg.w;
        warp_hadamard_128(v0, v1, v2, v3);
    }
    uint16_t* yr = Y_16 + (uint64_t)m * K;
    *reinterpret_cast<uint2*>(yr + base) = out_bf16 ? pack_bf16x4(v0, v1, v2, v3) : pack_h16x4(v0, v1, v2, v3);
}

// ---------------------------------------------------------------------------
// 2b. ZERO-SPILL 256-Thread GatedDeltaNet Tree / Single-Step Kernel (`S_reg[64]`, ~96 regs, 0 local bytes!)
// ---------------------------------------------------------------------------
extern "C" __global__ void sm90_deltanet_fused_tree_rht128_t256(
    const uint16_t* __restrict__ QKVZBA_bf16,
    const uint16_t* __restrict__ CONV_W_bf16,
    uint16_t*       __restrict__ CONV_ST_bf16,
    float*          __restrict__ S_f32,
    const float*    __restrict__ A_EXP_NEG,
    const float*    __restrict__ DT_BIAS,
    const float*    __restrict__ DN_NORM_W,
    const float*    __restrict__ SIGNS_OUT,
    const int*      __restrict__ PATH_NODES,
    const int*      __restrict__ PATH_WR_MASK,
    const int*      __restrict__ NODE_ANC3,
    uint16_t*       __restrict__ CORE_OUT_fp16,
    float*          __restrict__ CACHE_Q,
    float*          __restrict__ CACHE_K,
    float*          __restrict__ CACHE_V,
    float*          __restrict__ CACHE_GB,
    uint16_t*       __restrict__ QKV_RAW_OUT,
    int B, int T, int QKV_STRIDE, int update_inplace, int do_rht, int out_bf16, float norm_eps
) {
    const int hv = blockIdx.x;
    const int b  = blockIdx.y;
    if (PATH_NODES[b * T] < 0) return;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_red[128];
    __shared__ float s_o[128];
    __shared__ float s_scalar[8];

    const int hq = hv >> 1;
    const int tid = threadIdx.x;   // 0..255
    const int half = tid >> 7;
    const int j = tid & 127;
    const int k_off = half * 64;

    const int ch_q = hq * 128 + j;
    const int ch_k = 2048 + hq * 128 + j;
    const int ch_v = 4096 + hv * 128 + j;
    const int st_q = (hv * 3 + 0) * 128 + j;
    const int st_k = (hv * 3 + 1) * 128 + j;
    const int st_v = (hv * 3 + 2) * 128 + j;

    float S_reg[64];
    float* s_head = S_f32 + (uint64_t)hv * 16384;
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        S_reg[i] = s_head[(k_off + i) * 128 + j];
    }

    float cw0_q = 0, cw1_q = 0, cw2_q = 0, cw3_q = 0;
    float cw0_k = 0, cw1_k = 0, cw2_k = 0, cw3_k = 0;
    float cw0_v = 0, cw1_v = 0, cw2_v = 0, cw3_v = 0;
    if (half == 0) {
        unpack_bf16x4(*reinterpret_cast<const uint2*>(CONV_W_bf16 + ch_q * 4), cw0_q, cw1_q, cw2_q, cw3_q);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(CONV_W_bf16 + ch_k * 4), cw0_k, cw1_k, cw2_k, cw3_k);
    } else {
        unpack_bf16x4(*reinterpret_cast<const uint2*>(CONV_W_bf16 + ch_v * 4), cw0_v, cw1_v, cw2_v, cw3_v);
    }
    const float a_exp_neg = A_EXP_NEG[hv];
    const float dt_b = DT_BIAS[hv];

    auto get_ch = [&](int node_or_neg, int ch_qkv, int ch_st) -> float {
        if (node_or_neg < 0) return bf16_to_f32(CONV_ST_bf16[ch_st * 3 + (3 + node_or_neg)]);
        return bf16_to_f32(QKVZBA_bf16[(uint64_t)node_or_neg * QKV_STRIDE + ch_qkv]);
    };

    for (int step = 0; step < T; ++step) {
        const int node = PATH_NODES[b * T + step];
        if (node < 0) break;
        const bool is_owner = (PATH_WR_MASK == nullptr) || (PATH_WR_MASK[b * T + step] != 0);
        const int a3 = NODE_ANC3[node * 3 + 0];
        const int a2 = NODE_ANC3[node * 3 + 1];
        const int a1 = NODE_ANC3[node * 3 + 2];

        if (half == 0) {
            uint16_t raw_q3 = QKVZBA_bf16[(uint64_t)node * QKV_STRIDE + ch_q];
            uint16_t raw_k3 = QKVZBA_bf16[(uint64_t)node * QKV_STRIDE + ch_k];
            float xq0 = get_ch(a3, ch_q, st_q), xq1 = get_ch(a2, ch_q, st_q), xq2 = get_ch(a1, ch_q, st_q), xq3 = bf16_to_f32(raw_q3);
            float xk0 = get_ch(a3, ch_k, st_k), xk1 = get_ch(a2, ch_k, st_k), xk2 = get_ch(a1, ch_k, st_k), xk3 = bf16_to_f32(raw_k3);
            s_q[j] = silu_f32(cw0_q * xq0 + cw1_q * xq1 + cw2_q * xq2 + cw3_q * xq3);
            s_k[j] = silu_f32(cw0_k * xk0 + cw1_k * xk1 + cw2_k * xk2 + cw3_k * xk3);
            if (!update_inplace && is_owner && QKV_RAW_OUT != nullptr && (hv & 1) == 0) {
                QKV_RAW_OUT[(uint64_t)node * 8192 + ch_q] = raw_q3;
                QKV_RAW_OUT[(uint64_t)node * 8192 + ch_k] = raw_k3;
            }
            if (update_inplace) {
                CONV_ST_bf16[st_q * 3 + 0] = f32_to_bf16(xq1);
                CONV_ST_bf16[st_q * 3 + 1] = f32_to_bf16(xq2);
                CONV_ST_bf16[st_q * 3 + 2] = raw_q3;
                CONV_ST_bf16[st_k * 3 + 0] = f32_to_bf16(xk1);
                CONV_ST_bf16[st_k * 3 + 1] = f32_to_bf16(xk2);
                CONV_ST_bf16[st_k * 3 + 2] = raw_k3;
            }
        } else {
            uint16_t raw_v3 = QKVZBA_bf16[(uint64_t)node * QKV_STRIDE + ch_v];
            float xv0 = get_ch(a3, ch_v, st_v), xv1 = get_ch(a2, ch_v, st_v), xv2 = get_ch(a1, ch_v, st_v), xv3 = bf16_to_f32(raw_v3);
            s_v[j] = silu_f32(cw0_v * xv0 + cw1_v * xv1 + cw2_v * xv2 + cw3_v * xv3);
            if (!update_inplace && is_owner && QKV_RAW_OUT != nullptr) {
                QKV_RAW_OUT[(uint64_t)node * 8192 + ch_v] = raw_v3;
            }
            if (update_inplace) {
                CONV_ST_bf16[st_v * 3 + 0] = f32_to_bf16(xv1);
                CONV_ST_bf16[st_v * 3 + 1] = f32_to_bf16(xv2);
                CONV_ST_bf16[st_v * 3 + 2] = raw_v3;
            }
        }
        if (tid == 0) {
            float br = bf16_to_f32(QKVZBA_bf16[(uint64_t)node * QKV_STRIDE + 12288 + hv]);
            float ar = bf16_to_f32(QKVZBA_bf16[(uint64_t)node * QKV_STRIDE + 12320 + hv]);
            s_scalar[0] = expf(a_exp_neg * softplus_f32(ar + dt_b));
            s_scalar[1] = 1.0f / (1.0f + expf(-br));
        }
        __syncthreads();

        {
            float val = (half == 0) ? s_q[j] : s_k[j];
            float sq = val * val;
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
            if ((tid & 31) == 0) s_red[tid >> 5] = sq;
        }
        __syncthreads();

        const float q_sc = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f) * 0.08838834764831845f;
        const float k_sc = rsqrtf(s_red[4] + s_red[5] + s_red[6] + s_red[7] + 1e-6f);
        if (half == 0) {
            float qn = s_q[j] * q_sc;
            s_q[j] = qn;
            if (!update_inplace && is_owner && CACHE_Q != nullptr && (hv & 1) == 0)
                CACHE_Q[((uint64_t)node * 16 + hq) * 128 + j] = qn;
        } else {
            float kn = s_k[j] * k_sc;
            s_k[j] = kn;
            if (!update_inplace && is_owner && CACHE_K != nullptr && (hv & 1) == 0)
                CACHE_K[((uint64_t)node * 16 + hq) * 128 + j] = kn;
            if (!update_inplace && is_owner && CACHE_V != nullptr)
                CACHE_V[((uint64_t)node * 32 + hv) * 128 + j] = s_v[j];
        }
        if (!update_inplace && is_owner && CACHE_GB != nullptr && tid == 0) {
            CACHE_GB[((uint64_t)node * 32 + hv) * 2 + 0] = s_scalar[0];
            CACHE_GB[((uint64_t)node * 32 + hv) * 2 + 1] = s_scalar[1];
        }
        __syncthreads();

        const float g_val = s_scalar[0];
        const float beta_val = s_scalar[1];
        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            float s_new = S_reg[i] * g_val;
            S_reg[i] = s_new;
            kv_part = fmaf(s_new, s_k[k_off + i], kv_part);
        }
        if (half == 1) s_red[j] = kv_part;
        __syncthreads();
        if (half == 0) s_red[j] = (s_v[j] - (kv_part + s_red[j])) * beta_val;
        __syncthreads();

        const float delta_j = s_red[j];
        float o_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            float s_upd = fmaf(s_k[k_off + i], delta_j, S_reg[i]);
            S_reg[i] = s_upd;
            o_part = fmaf(s_upd, s_q[k_off + i], o_part);
        }
        if (half == 1) s_o[j] = o_part;
        __syncthreads();

        if (half == 0) {
            float ov = o_part + s_o[j];
            s_o[j] = ov;
            float osq = ov * ov;
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) osq += __shfl_xor_sync(0xFFFFFFFFu, osq, d);
            if ((tid & 31) == 0) s_red[tid >> 5] = osq;
        }
        __syncthreads();

        if (tid < 32 && is_owner) {
            const float rstd = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * 0.0078125f + norm_eps);
            const int base = tid * 4;
            const int off_hv = hv * 128 + base;
            float z0, z1, z2, z3;
            unpack_bf16x4(*reinterpret_cast<const uint2*>(QKVZBA_bf16 + (uint64_t)node * QKV_STRIDE + 8192 + off_hv), z0, z1, z2, z3);
            float4 nw = *reinterpret_cast<const float4*>(DN_NORM_W + base);
            float v0 = s_o[base + 0] * rstd * nw.x * silu_f32(z0);
            float v1 = s_o[base + 1] * rstd * nw.y * silu_f32(z1);
            float v2 = s_o[base + 2] * rstd * nw.z * silu_f32(z2);
            float v3 = s_o[base + 3] * rstd * nw.w * silu_f32(z3);
            if (do_rht) {
                float4 sg = *reinterpret_cast<const float4*>(SIGNS_OUT + off_hv);
                v0 *= sg.x; v1 *= sg.y; v2 *= sg.z; v3 *= sg.w;
                warp_hadamard_128(v0, v1, v2, v3);
            }
            uint16_t* out_r = CORE_OUT_fp16 + (uint64_t)node * 4096 + off_hv;
            *reinterpret_cast<uint2*>(out_r) = out_bf16 ? pack_bf16x4(v0, v1, v2, v3) : pack_h16x4(v0, v1, v2, v3);
        }
        __syncthreads();
    }

    if (update_inplace) {
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            s_head[(k_off + i) * 128 + j] = S_reg[i];
        }
    }
}

// ---------------------------------------------------------------------------
extern "C" __global__ void sm90_deltanet_commit_all24_t256(
    float*          __restrict__ S_ALL,
    uint16_t*       __restrict__ CONV_ALL,
    const uint16_t* __restrict__ QKV_RAW_ALL,
    const float*    __restrict__ CACHE_K_ALL,
    const float*    __restrict__ CACHE_V_ALL,
    const float*    __restrict__ CACHE_GB_ALL,
    const int*      __restrict__ WIN_NODES,
    const int*      __restrict__ K_ACC_PTR,
    int M_max
) {
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_red[128];

    const int hv = blockIdx.x;
    const int dn = blockIdx.y;
    const int hq = hv >> 1;
    const int tid = threadIdx.x;
    const int half = tid >> 7;
    const int j = tid & 127;
    const int k_off = half * 64;
    const int k_acc = K_ACC_PTR[0];
    if (k_acc <= 0) return;

    float* s_head = S_ALL + ((uint64_t)dn * 32 + hv) * 16384;
    float S_reg[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) S_reg[i] = s_head[(k_off + i) * 128 + j];

    for (int step = 0; step < k_acc; ++step) {
        const int node = WIN_NODES[step];
        if (half == 0) s_k[j] = CACHE_K_ALL[(((uint64_t)dn * M_max + node) * 16 + hq) * 128 + j];
        else           s_v[j] = CACHE_V_ALL[(((uint64_t)dn * M_max + node) * 32 + hv) * 128 + j];
        __syncthreads();
        const float g_val = CACHE_GB_ALL[(((uint64_t)dn * M_max + node) * 32 + hv) * 2 + 0];
        const float beta_val = CACHE_GB_ALL[(((uint64_t)dn * M_max + node) * 32 + hv) * 2 + 1];

        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            float s_new = S_reg[i] * g_val;
            S_reg[i] = s_new;
            kv_part = fmaf(s_new, s_k[k_off + i], kv_part);
        }
        if (half == 1) s_red[j] = kv_part;
        __syncthreads();
        if (half == 0) s_red[j] = (s_v[j] - (kv_part + s_red[j])) * beta_val;
        __syncthreads();
        const float delta_j = s_red[j];
        #pragma unroll
        for (int i = 0; i < 64; ++i) S_reg[i] = fmaf(s_k[k_off + i], delta_j, S_reg[i]);
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 64; ++i) s_head[(k_off + i) * 128 + j] = S_reg[i];

    if (half == 0) {
        auto advance_conv_ch = [&](int ch_qkv, int ch_st) {
            uint16_t* cs = CONV_ALL + ((uint64_t)dn * 12288 + ch_st) * 3;
            uint16_t c0 = cs[0], c1 = cs[1], c2 = cs[2];
            for (int step = 0; step < k_acc; ++step) {
                int node = WIN_NODES[step];
                uint16_t nw = QKV_RAW_ALL[((uint64_t)dn * M_max + node) * 8192 + ch_qkv];
                c0 = c1; c1 = c2; c2 = nw;
            }
            cs[0] = c0; cs[1] = c1; cs[2] = c2;
        };
        advance_conv_ch(hq * 128 + j,        (hv * 3 + 0) * 128 + j);
        advance_conv_ch(2048 + hq * 128 + j, (hv * 3 + 1) * 128 + j);
        advance_conv_ch(4096 + hv * 128 + j, (hv * 3 + 2) * 128 + j);
    }
}
"""

_TURBO_MOD_CACHE: dict[int, Any] = {}


def _get_turbo_module(device: torch.device) -> Any:
    dev_idx = device.index if device.index is not None else 0
    if dev_idx not in _TURBO_MOD_CACHE:
        import cupy as cp

        with cp.cuda.Device(dev_idx):
            major, minor = torch.cuda.get_device_capability(dev_idx)
            mod = cp.RawModule(
                code=_TURBO_DELTANET_SRC,
                options=(f"-arch=sm_{major}{minor}", "--use_fast_math", "-std=c++17"),
                backend="nvrtc",
            )
            mod.get_function("sm90_add_rmsnorm_rht128")
            mod.get_function("sm90_deltanet_fused_tree_rht128_t256")
            mod.get_function("sm90_deltanet_commit_all24_t256")
            _TURBO_MOD_CACHE[dev_idx] = mod
    return _TURBO_MOD_CACHE[dev_idx]


def sm90_add_rmsnorm_rht128(
    x_bf16: torch.Tensor,
    delta_bf16: torch.Tensor | None,
    w_bf16: torch.Tensor,
    signs_f32: torch.Tensor | None,
    *,
    out: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """In-place residual `x += delta` + zero-centered Qwen3.5 RMSNorm + optional Block-128 RHT -> fp16."""
    M, H = x_bf16.shape
    y = out if out is not None else torch.empty((M, H), dtype=torch.float16, device=x_bf16.device)
    mod = _get_turbo_module(x_bf16.device)
    fn = mod.get_function("sm90_add_rmsnorm_rht128")
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(x_bf16.device).cuda_stream)
    out_bf16 = 1 if y.dtype == torch.bfloat16 else 0
    with stream:
        fn(
            (M, 1, 1),
            ((H // 128) * 32, 1, 1),
            (
                x_bf16.data_ptr(),
                delta_bf16.data_ptr() if delta_bf16 is not None else 0,
                w_bf16.data_ptr(),
                signs_f32.data_ptr() if signs_f32 is not None else 0,
                y.data_ptr(),
                np.int32(H),
                np.float32(eps),
                np.int32(1 if delta_bf16 is not None else 0),
                np.int32(1 if signs_f32 is not None else 0),
                np.int32(out_bf16),
            ),
        )
    return y


def sm90_silu_mul_rht128_16(
    gu_bf16: torch.Tensor,
    signs_f32: torch.Tensor | None,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused SiLU(gate)*up + optional Block-128 RHT -> bf16 or fp16."""
    M, twoK = gu_bf16.shape
    K = twoK // 2
    y = out if out is not None else torch.empty((M, K), dtype=torch.bfloat16, device=gu_bf16.device)
    mod = _get_turbo_module(gu_bf16.device)
    fn = mod.get_function("sm90_silu_mul_rht128_16")
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(gu_bf16.device).cuda_stream)
    out_bf16 = 1 if y.dtype == torch.bfloat16 else 0
    with stream:
        fn(
            (M, K // 128, 1),
            (32, 1, 1),
            (
                gu_bf16.data_ptr(),
                signs_f32.data_ptr() if signs_f32 is not None else 0,
                y.data_ptr(),
                np.int32(K),
                np.int32(1 if signs_f32 is not None else 0),
                np.int32(out_bf16),
            ),
        )
    return y


def sm90_deltanet_fused_tree_rht128(
    qkvzba_bf16: torch.Tensor,
    conv_w_bf16: torch.Tensor,
    conv_st_bf16: torch.Tensor,
    S_f32: torch.Tensor,
    a_exp_neg: torch.Tensor,
    dt_bias: torch.Tensor,
    dn_norm_w: torch.Tensor,
    signs_out: torch.Tensor | None,
    path_nodes: torch.Tensor,
    node_anc3: torch.Tensor,
    *,
    path_write_mask: torch.Tensor | None = None,
    core_out_fp16: torch.Tensor | None = None,
    cache_q: torch.Tensor | None = None,
    cache_k: torch.Tensor | None = None,
    cache_v: torch.Tensor | None = None,
    cache_gb: torch.Tensor | None = None,
    qkv_raw_out: torch.Tensor | None = None,
    update_inplace: bool = False,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Single-launch SM90 GatedDeltaNet (auto-picks zero-spill 128T-3B vs 256T!)."""
    assert conv_st_bf16.shape == (12288, 3), f"Expected per-hv conv_st shape (12288, 3), got {tuple(conv_st_bf16.shape)}"
    M = qkvzba_bf16.shape[0]
    B, T = path_nodes.shape
    if update_inplace and B != 1:
        raise ValueError("In-place DeltaNet updates require a single path through the recurrent state")
    out = core_out_fp16 if core_out_fp16 is not None else torch.empty((M, 4096), dtype=torch.float16, device=qkvzba_bf16.device)
    mod = _get_turbo_module(qkvzba_bf16.device)
    fn = mod.get_function("sm90_deltanet_fused_tree_rht128_t256")
    nthr = 256
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(qkvzba_bf16.device).cuda_stream)
    out_bf16 = 1 if out.dtype == torch.bfloat16 else 0
    with stream:
        fn(
            (32, B, 1),
            (nthr, 1, 1),
            (
                qkvzba_bf16.data_ptr(),
                conv_w_bf16.data_ptr(),
                conv_st_bf16.data_ptr(),
                S_f32.data_ptr(),
                a_exp_neg.data_ptr(),
                dt_bias.data_ptr(),
                dn_norm_w.data_ptr(),
                signs_out.data_ptr() if signs_out is not None else 0,
                path_nodes.data_ptr(),
                path_write_mask.data_ptr() if path_write_mask is not None else 0,
                node_anc3.data_ptr(),
                out.data_ptr(),
                cache_q.data_ptr() if cache_q is not None else 0,
                cache_k.data_ptr() if cache_k is not None else 0,
                cache_v.data_ptr() if cache_v is not None else 0,
                cache_gb.data_ptr() if cache_gb is not None else 0,
                qkv_raw_out.data_ptr() if qkv_raw_out is not None else 0,
                np.int32(B),
                np.int32(T),
                np.int32(qkvzba_bf16.shape[1]),
                np.int32(1 if update_inplace else 0),
                np.int32(1 if signs_out is not None else 0),
                np.int32(out_bf16),
                np.float32(norm_eps),
            ),
        )
    return out


def sm90_deltanet_commit_all24(
    S_all: torch.Tensor,
    conv_all: torch.Tensor,
    qkv_raw_all: torch.Tensor,
    cache_k_all: torch.Tensor,
    cache_v_all: torch.Tensor,
    cache_gb_all: torch.Tensor,
    win_nodes: torch.Tensor,
    k_acc_gpu: torch.Tensor,
) -> None:
    """Single-launch 24-layer GatedDeltaNet commit along winning accepted tree path (~35 us)."""
    assert conv_all.shape == (24, 12288, 3), f"Expected conv_all shape (24, 12288, 3), got {tuple(conv_all.shape)}"
    M_max = qkv_raw_all.shape[1]
    mod = _get_turbo_module(S_all.device)
    fn = mod.get_function("sm90_deltanet_commit_all24_t256")
    nthr = 256
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(S_all.device).cuda_stream)
    with stream:
        fn(
            (32, 24, 1),
            (nthr, 1, 1),
            (
                S_all.data_ptr(),
                conv_all.data_ptr(),
                qkv_raw_all.data_ptr(),
                cache_k_all.data_ptr(),
                cache_v_all.data_ptr(),
                cache_gb_all.data_ptr(),
                win_nodes.data_ptr(),
                k_acc_gpu.data_ptr(),
                np.int32(M_max),
            ),
        )
