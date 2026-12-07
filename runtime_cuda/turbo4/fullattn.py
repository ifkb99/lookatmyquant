"""Mega-Fused SM90 CUDA C++ Kernels for FullAttn (8 layers + MTP layer), Tree Verify & Argmax:
1. `sm90_fullattn_kv_prep`: Qwen3.5 zero-centered K-RMSNorm + 64-dim partial RoPE + V copy to temporary or persistent KV storage.
2. `sm90_fullattn_tree_attn_rht128`: Fused Q-RMSNorm + 64-dim partial RoPE + tree-masked GQA decode (past KV cache + tree ancestors)
   + sigmoid gate + optional Block-128 RHT -> fp16!
3. `sm90_fullattn_commit_all8`: Single-launch 8-layer KV commit along winning accepted tree path (~3 us!).
4. `sm90_tree_verify_accept`: Single-warp GPU greedy tree verifier (0 CPU loops!).
5. `sm90_argmax_bf16`: Fast GPU argmax over `[M, V]` bf16 logits (~5 us!).

Chunked prefill uses the same query preparation and output gate around tiled causal attention.
Long-context decode groups queries sharing a KV head and splits the prefix by absolute tile number.
"""
from __future__ import annotations

from typing import Any

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

NUM_SPLITS = 32
_DECODE_TILE = 64

_TURBO_FULLATTN_SRC = r"""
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
// 1. KV Prep: K zero-centered RMSNorm + 64-dim partial RoPE + V copy
//    Grid: (M, 4), Block: (64,) -> 4 elements per thread across head_dim=256!
//    If write_to_cache == 1: writes straight to K_cache[kv_h, base_pos + node_depth[m]]!
//    Else: writes to K_tmp[m, kv_h, :] and V_tmp[m, kv_h, :]!
// ---------------------------------------------------------------------------
extern "C" __global__ void sm90_fullattn_kv_prep(
    const uint16_t* __restrict__ QKV_bf16,    // [M, 10240] (8192..9216 = 4*k256, 9216..10240 = 4*v256)
    const uint16_t* __restrict__ KW_bf16,     // [256] zero-centered (1 + w)
    const float*    __restrict__ COS_TAB,     // [MAX_SEQ, 64] fp32
    const float*    __restrict__ SIN_TAB,     // [MAX_SEQ, 64] fp32
    const int*      __restrict__ BASE_POS_PTR,// [1] int32
    const int*      __restrict__ NODE_DEPTH,  // [M] int32 (0 for root, 1 for depth-1, ...)
    uint16_t*       __restrict__ K_DST_bf16,  // [4, MAX_SEQ, 256] if write_to_cache else [M, 4, 256]
    uint16_t*       __restrict__ V_DST_bf16,  // [4, MAX_SEQ, 256] if write_to_cache else [M, 4, 256]
    int MAX_SEQ, int write_to_cache, float eps
) {
    __shared__ float s_k[256];
    __shared__ float s_sum[4];
    const int m = blockIdx.x;      // the sequence dimension can exceed 65,535
    const int kv_h = blockIdx.y;   // 0..3
    const int tid = threadIdx.x;   // 0..63
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint16_t* k_src = QKV_bf16 + (uint64_t)m * 10240 + 8192 + kv_h * 256;
    const uint16_t* v_src = QKV_bf16 + (uint64_t)m * 10240 + 9216 + kv_h * 256;

    // Load 4 elems/thread: indices tid, tid+64, tid+128, tid+192
    float k0 = bf16_to_f32(k_src[tid]);
    float k1 = bf16_to_f32(k_src[tid + 64]);
    float k2 = bf16_to_f32(k_src[tid + 128]);
    float k3 = bf16_to_f32(k_src[tid + 192]);

    float sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    const float rstd = rsqrtf((s_sum[0] + s_sum[1]) * 0.00390625f + eps);  // / 256

    s_k[tid]       = k0 * rstd * (1.0f + bf16_to_f32(KW_bf16[tid]));
    s_k[tid + 64]  = k1 * rstd * (1.0f + bf16_to_f32(KW_bf16[tid + 64]));
    s_k[tid + 128] = k2 * rstd * (1.0f + bf16_to_f32(KW_bf16[tid + 128]));
    s_k[tid + 192] = k3 * rstd * (1.0f + bf16_to_f32(KW_bf16[tid + 192]));
    __syncthreads();

    const int pos = BASE_POS_PTR[0] + NODE_DEPTH[m];
    if (tid < 32) {
        const float c = COS_TAB[(uint64_t)pos * 64 + tid];
        const float s = SIN_TAB[(uint64_t)pos * 64 + tid];
        const float x0 = s_k[tid];
        const float x1 = s_k[tid + 32];
        s_k[tid]      = x0 * c - x1 * s;
        s_k[tid + 32] = x1 * c + x0 * s;
    }
    __syncthreads();

    uint16_t* k_dst;
    uint16_t* v_dst;
    if (write_to_cache) {
        k_dst = K_DST_bf16 + ((uint64_t)kv_h * MAX_SEQ + pos) * 256;
        v_dst = V_DST_bf16 + ((uint64_t)kv_h * MAX_SEQ + pos) * 256;
    } else {
        k_dst = K_DST_bf16 + ((uint64_t)m * 4 + kv_h) * 256;
        v_dst = V_DST_bf16 + ((uint64_t)m * 4 + kv_h) * 256;
    }
    k_dst[tid]       = f32_to_bf16(s_k[tid]);
    k_dst[tid + 64]  = f32_to_bf16(s_k[tid + 64]);
    k_dst[tid + 128] = f32_to_bf16(s_k[tid + 128]);
    k_dst[tid + 192] = f32_to_bf16(s_k[tid + 192]);

    v_dst[tid]       = v_src[tid];
    v_dst[tid + 64]  = v_src[tid + 64];
    v_dst[tid + 128] = v_src[tid + 128];
    v_dst[tid + 192] = v_src[tid + 192];
}

// ---------------------------------------------------------------------------
// 2. 4-WARP SPLIT-KV Fused Q-RMSNorm + Partial RoPE + Tree-Masked Online-Softmax GQA
//    + Sigmoid Gate + Block-128 RHT -> bf16 (or fp16)!
//    Grid: (16, M), Block: (128,) -> 4 warps split past_len into 4 parallel chunks!
//    ZERO __syncthreads() inside KV loop; ONE final merge across 4 warps! (~5x faster than 1-warp!)
// ---------------------------------------------------------------------------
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

// One warp prepares one query head. The original decode keeps FP32 registers;
// the tensor-core paths round once when writing BF16 queries.
__device__ __forceinline__ void prepare_q_head(
    const uint16_t* q_src, const uint16_t* QW_bf16, const float* COS_TAB,
    const float* SIN_TAB, int pos, float eps,
    float& q0, float& q1, float& q2, float& q3, float& q4, float& q5, float& q6, float& q7
) {
    const int lane = threadIdx.x & 31;
    const int d0 = lane * 4, d1 = 128 + d0;
    unpack_bf16x4(*reinterpret_cast<const uint2*>(q_src + d0), q0, q1, q2, q3);
    unpack_bf16x4(*reinterpret_cast<const uint2*>(q_src + d1), q4, q5, q6, q7);

    float sq = q0*q0 + q1*q1 + q2*q2 + q3*q3 + q4*q4 + q5*q5 + q6*q6 + q7*q7;
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
    const float rstd = rsqrtf(sq * 0.00390625f + eps);

    float w0, w1, w2, w3, w4, w5, w6, w7;
    unpack_bf16x4(*reinterpret_cast<const uint2*>(QW_bf16 + d0), w0, w1, w2, w3);
    unpack_bf16x4(*reinterpret_cast<const uint2*>(QW_bf16 + d1), w4, w5, w6, w7);
    q0 *= rstd * (1.0f + w0); q1 *= rstd * (1.0f + w1);
    q2 *= rstd * (1.0f + w2); q3 *= rstd * (1.0f + w3);
    q4 *= rstd * (1.0f + w4); q5 *= rstd * (1.0f + w5);
    q6 *= rstd * (1.0f + w6); q7 *= rstd * (1.0f + w7);

    {
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, q0, 8);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, q1, 8);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, q2, 8);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, q3, 8);
        if (lane < 16) {
            const int r_off = (lane & 7) * 4;
            const float c0 = COS_TAB[(uint64_t)pos * 64 + r_off + 0];
            const float c1 = COS_TAB[(uint64_t)pos * 64 + r_off + 1];
            const float c2 = COS_TAB[(uint64_t)pos * 64 + r_off + 2];
            const float c3 = COS_TAB[(uint64_t)pos * 64 + r_off + 3];
            const float s0 = SIN_TAB[(uint64_t)pos * 64 + r_off + 0];
            const float s1 = SIN_TAB[(uint64_t)pos * 64 + r_off + 1];
            const float s2 = SIN_TAB[(uint64_t)pos * 64 + r_off + 2];
            const float s3 = SIN_TAB[(uint64_t)pos * 64 + r_off + 3];
            if (lane < 8) {
                q0 = q0 * c0 - p0 * s0; q1 = q1 * c1 - p1 * s1;
                q2 = q2 * c2 - p2 * s2; q3 = q3 * c3 - p3 * s3;
            } else {
                q0 = q0 * c0 + p0 * s0; q1 = q1 * c1 + p1 * s1;
                q2 = q2 * c2 + p2 * s2; q3 = q3 * c3 + p3 * s3;
            }
        }
    }
}

__device__ __forceinline__ void store_q_head(
    uint16_t* dst, float q0, float q1, float q2, float q3,
    float q4, float q5, float q6, float q7
) {
    *reinterpret_cast<uint2*>(dst)       = pack_bf16x4(q0, q1, q2, q3);
    *reinterpret_cast<uint2*>(dst + 128) = pack_bf16x4(q4, q5, q6, q7);
}

extern "C" __global__ void sm90_fullattn_q_prep(
    const uint16_t* QKV, const uint16_t* QW, const float* COS_TAB, const float* SIN_TAB,
    uint16_t* Q, int C, int start_pos, float eps
) {
    const int m = blockIdx.x, hq = blockIdx.y;
    const int d0 = threadIdx.x * 4;
    const uint16_t* q_src = QKV + (uint64_t)m * 10240 + hq * 512;
    float q0, q1, q2, q3, q4, q5, q6, q7;
    prepare_q_head(q_src, QW, COS_TAB, SIN_TAB, start_pos + m, eps,
                   q0, q1, q2, q3, q4, q5, q6, q7);
    uint16_t* dst = Q + ((uint64_t)hq * C + m) * 256 + d0;
    store_q_head(dst, q0, q1, q2, q3, q4, q5, q6, q7);
}

extern "C" __global__ void sm90_fullattn_q_prep_dynamic(
    const uint16_t* QKV, const uint16_t* QW, const float* COS_TAB, const float* SIN_TAB,
    const int* BASE_POS, const int* DEPTH, uint16_t* Q, int rows_per_head, float eps
) {
    const int m = blockIdx.x, hq = blockIdx.y;
    const int row = (hq >> 2) * rows_per_head + m * 4 + (hq & 3);
    float q0, q1, q2, q3, q4, q5, q6, q7;
    prepare_q_head(QKV + (uint64_t)m * 10240 + hq * 512, QW, COS_TAB, SIN_TAB,
                   BASE_POS[0] + DEPTH[m], eps, q0, q1, q2, q3, q4, q5, q6, q7);
    store_q_head(Q + row * 256 + threadIdx.x * 4, q0, q1, q2, q3, q4, q5, q6, q7);
}

// Each warp applies the gate and optional signed Hadamard transform to 128 channels.
__device__ __forceinline__ void store_gated_half(
    float o0, float o1, float o2, float o3, const uint16_t* g_src, const float* SIGNS_O,
    uint16_t* OUT_16, int m, int hq, int d, int do_rht, int out_bf16
) {
    float g0, g1, g2, g3;
    unpack_bf16x4(*reinterpret_cast<const uint2*>(g_src + d), g0, g1, g2, g3);
    o0 /= (1.0f + expf(-g0)); o1 /= (1.0f + expf(-g1));
    o2 /= (1.0f + expf(-g2)); o3 /= (1.0f + expf(-g3));

    const int off = hq * 256 + d;
    if (do_rht) {
        float4 s = *reinterpret_cast<const float4*>(SIGNS_O + off);
        o0 *= s.x; o1 *= s.y; o2 *= s.z; o3 *= s.w;
        warp_hadamard_128(o0, o1, o2, o3);
    }
    uint16_t* dst = OUT_16 + (uint64_t)m * 4096 + off;
    *reinterpret_cast<uint2*>(dst) = out_bf16 ? pack_bf16x4(o0, o1, o2, o3) : pack_h16x4(o0, o1, o2, o3);
}

extern "C" __global__ void sm90_fullattn_gate_rht128(
    const uint16_t* ATTN, const uint16_t* QKV, const float* SIGNS_O, uint16_t* OUT
) {
    const int m = blockIdx.x, hq = blockIdx.y;
    const int d = threadIdx.x * 4;  // two warps, one per half head
    const uint16_t* attn_src = ATTN + ((uint64_t)m * 16 + hq) * 256 + d;
    const uint16_t* g_src = QKV + (uint64_t)m * 10240 + hq * 512 + 256;
    float o0, o1, o2, o3;
    unpack_bf16x4(*reinterpret_cast<const uint2*>(attn_src), o0, o1, o2, o3);
    store_gated_half(o0, o1, o2, o3, g_src, SIGNS_O, OUT, m, hq, d, SIGNS_O != nullptr, 1);
}

extern "C" __global__ void sm90_fullattn_split_reduce_rht128(
    const float* MAXIMA, const float* SUMS, const float* ACC, const uint16_t* QKV,
    const float* SIGNS_O, uint16_t* OUT, int splits, int rows_per_head, int out_bf16
) {
    const int m = blockIdx.x, hq = blockIdx.y, d = threadIdx.x * 4;
    const int row = (hq >> 2) * splits * rows_per_head + m * 4 + (hq & 3);
    float gm = __int_as_float(0xff800000);  // Empty split slots have maximum -infinity.
    for (int s = 0; s < splits; ++s) gm = fmaxf(gm, MAXIMA[row + s * rows_per_head]);

    float denom = 0.0f;
    float4 lo = make_float4(0, 0, 0, 0), hi = make_float4(0, 0, 0, 0);
    for (int s = 0; s < splits; ++s) {
        const int i = row + s * rows_per_head;
        const float l = SUMS[i];
        if (l > 0.0f) {
            const float w = expf(MAXIMA[i] - gm);
            denom = fmaf(l, w, denom);
            const float* a = ACC + i * 256 + d;
            const float4 x = *reinterpret_cast<const float4*>(a);
            const float4 y = *reinterpret_cast<const float4*>(a + 128);
            lo.x = fmaf(x.x, w, lo.x); lo.y = fmaf(x.y, w, lo.y);
            lo.z = fmaf(x.z, w, lo.z); lo.w = fmaf(x.w, w, lo.w);
            hi.x = fmaf(y.x, w, hi.x); hi.y = fmaf(y.y, w, hi.y);
            hi.z = fmaf(y.z, w, hi.z); hi.w = fmaf(y.w, w, hi.w);
        }
    }
    const float inv = 1.0f / fmaxf(denom, 1e-12f);
    const uint16_t* gate = QKV + (uint64_t)m * 10240 + hq * 512 + 256;
    store_gated_half(lo.x * inv, lo.y * inv, lo.z * inv, lo.w * inv,
                     gate, SIGNS_O, OUT, m, hq, d, SIGNS_O != nullptr, out_bf16);
    store_gated_half(hi.x * inv, hi.y * inv, hi.z * inv, hi.w * inv,
                     gate, SIGNS_O, OUT, m, hq, d + 128, SIGNS_O != nullptr, out_bf16);
}

// ---------------------------------------------------------------------------
// 2. 8-WARP SPLIT-KV Fused Q-RMSNorm + Partial RoPE + Tree-Masked Online-Softmax GQA
//    + Sigmoid Gate + Block-128 RHT -> bf16 (or fp16)!
//    Grid: (16, M), Block: (256,) -> 8 warps split past_len into 8 parallel chunks!
//    tree_mode: 0 = Dense T=1 (past_len = base_pos + 1);
//               1 = Tree Verify (past_len = base_pos + K_TMP/V_TMP via ANC_MASK, exact 8-warp parity with Dense T=1!);
//               2 = Causal Sync (past_len = base_pos + NODE_DEPTH[m] + 1 directly from K_CACHE/V_CACHE, 0 K_TMP copy!).
// ---------------------------------------------------------------------------
extern "C" __global__ void sm90_fullattn_tree_attn_rht128(
    const uint16_t* __restrict__ QKV_bf16,    // [M, 10240]
    const uint16_t* __restrict__ QW_bf16,     // [256] zero-centered (1 + w)
    const float*    __restrict__ COS_TAB,     // [MAX_SEQ, 64]
    const float*    __restrict__ SIN_TAB,     // [MAX_SEQ, 64]
    const uint16_t* __restrict__ K_CACHE,     // [4, MAX_SEQ, 256] bf16
    const uint16_t* __restrict__ V_CACHE,     // [4, MAX_SEQ, 256] bf16
    const uint16_t* __restrict__ K_TMP,       // [M, 4, 256] bf16 (nullptr if tree_mode!=1)
    const uint16_t* __restrict__ V_TMP,       // [M, 4, 256] bf16 (nullptr if tree_mode!=1)
    const int*      __restrict__ BASE_POS_PTR,// [1] int32
    const int*      __restrict__ NODE_DEPTH,  // [M] int32
    const uint32_t* __restrict__ ANC_MASK,    // [M] uint32 bitmask
    const float*    __restrict__ SIGNS_O,     // [4096] ±1 fp32 (or nullptr if !do_rht)
    uint16_t*       __restrict__ OUT_16,      // [M, 4096] bf16 (if out_bf16) else fp16
    int M, int MAX_SEQ, int tree_mode, int do_rht, int out_bf16, float eps
) {
    __shared__ float s_acc[8][256];
    __shared__ float s_m[8];
    __shared__ float s_l[8];

    const int hq   = blockIdx.x;    // 0..15
    const int m    = blockIdx.y;    // 0..M-1
    const int kv_h = hq >> 2;       // 4:1 GQA (0..3)
    const int tid  = threadIdx.x;   // 0..255
    const int warp = tid >> 5;      // 0..7 (8-way Split-KV shard!)
    const int lane = tid & 31;      // 0..31
    const int d0   = lane * 4;      // 0..124
    const int d1   = 128 + d0;      // 128..252

    const uint16_t* q_src = QKV_bf16 + (uint64_t)m * 10240 + hq * 512;
    const uint16_t* g_src = q_src + 256;

    const int base_pos = BASE_POS_PTR[0];
    const int ndepth = NODE_DEPTH[m];
    const int pos = base_pos + ndepth;
    float q0, q1, q2, q3, q4, q5, q6, q7;
    prepare_q_head(q_src, QW_bf16, COS_TAB, SIN_TAB, pos, eps, q0, q1, q2, q3, q4, q5, q6, q7);

    q0 *= 0.0625f; q1 *= 0.0625f; q2 *= 0.0625f; q3 *= 0.0625f;
    q4 *= 0.0625f; q5 *= 0.0625f; q6 *= 0.0625f; q7 *= 0.0625f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    const uint16_t* kc_h = K_CACHE + (uint64_t)kv_h * MAX_SEQ * 256;
    const uint16_t* vc_h = V_CACHE + (uint64_t)kv_h * MAX_SEQ * 256;
    const int past_len = (tree_mode == 1) ? base_pos : ((tree_mode == 2) ? (base_pos + ndepth + 1) : (base_pos + 1));

    auto attend_kv = [&](const uint16_t* k_row, const uint16_t* v_row) {
        float k0, k1, k2, k3, k4, k5, k6, k7;
        unpack_bf16x4(*reinterpret_cast<const uint2*>(k_row + d0), k0, k1, k2, k3);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(k_row + d1), k4, k5, k6, k7);
        float dp = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, fmaf(q3, k3,
                   fmaf(q4, k4, fmaf(q5, k5, fmaf(q6, k6, q7 * k7)))))));
        dp += __shfl_xor_sync(0xFFFFFFFFu, dp, 16);
        dp += __shfl_xor_sync(0xFFFFFFFFu, dp, 8);
        dp += __shfl_xor_sync(0xFFFFFFFFu, dp, 4);
        dp += __shfl_xor_sync(0xFFFFFFFFu, dp, 2);
        dp += __shfl_xor_sync(0xFFFFFFFFu, dp, 1);

        const float new_m = fmaxf(m_max, dp);
        const float alpha = expf(m_max - new_m);
        const float w = expf(dp - new_m);
        l_sum = l_sum * alpha + w;

        float v0, v1, v2, v3, v4, v5, v6, v7;
        unpack_bf16x4(*reinterpret_cast<const uint2*>(v_row + d0), v0, v1, v2, v3);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(v_row + d1), v4, v5, v6, v7);
        a0 = fmaf(a0, alpha, w * v0); a1 = fmaf(a1, alpha, w * v1);
        a2 = fmaf(a2, alpha, w * v2); a3 = fmaf(a3, alpha, w * v3);
        a4 = fmaf(a4, alpha, w * v4); a5 = fmaf(a5, alpha, w * v5);
        a6 = fmaf(a6, alpha, w * v6); a7 = fmaf(a7, alpha, w * v7);
        m_max = new_m;
    };

    // Each of the 8 warps handles strided 1/8 of past KV cache (`(t & 7) == warp`) in ascending order!
    for (int t = warp; t < past_len; t += 8) {
        attend_kv(kc_h + (uint64_t)t * 256, vc_h + (uint64_t)t * 256);
    }

    // All 8 warps handle tree ancestor nodes in ascending depth order (`((base_pos + step_anc) & 7) == warp`)
    // -> 100.000% BITWISE IDENTICAL warp summation order to Dense T=1!
    if (tree_mode == 1) {
        uint32_t m_bits = ANC_MASK[m];
        int step_anc = 0;
        while (m_bits != 0u) {
            const int j = __ffs(m_bits) - 1;
            m_bits &= (m_bits - 1u);
            if (((base_pos + step_anc) & 7) == warp) {
                const uint64_t off = ((uint64_t)j * 4 + kv_h) * 256;
                attend_kv(K_TMP + off, V_TMP + off);
            }
            ++step_anc;
        }
    }

    // Store each warp's partial (m_max, l_sum, a0..a7) and merge ONCE in warp 0!
    s_acc[warp][d0 + 0] = a0; s_acc[warp][d0 + 1] = a1;
    s_acc[warp][d0 + 2] = a2; s_acc[warp][d0 + 3] = a3;
    s_acc[warp][d1 + 0] = a4; s_acc[warp][d1 + 1] = a5;
    s_acc[warp][d1 + 2] = a6; s_acc[warp][d1 + 3] = a7;
    if (lane == 0) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float gm0 = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float gm1 = fmaxf(fmaxf(s_m[4], s_m[5]), fmaxf(s_m[6], s_m[7]));
        float gm = fmaxf(gm0, gm1);
        float ws0 = (s_l[0] > 0.0f) ? expf(s_m[0] - gm) : 0.0f;
        float ws1 = (s_l[1] > 0.0f) ? expf(s_m[1] - gm) : 0.0f;
        float ws2 = (s_l[2] > 0.0f) ? expf(s_m[2] - gm) : 0.0f;
        float ws3 = (s_l[3] > 0.0f) ? expf(s_m[3] - gm) : 0.0f;
        float ws4 = (s_l[4] > 0.0f) ? expf(s_m[4] - gm) : 0.0f;
        float ws5 = (s_l[5] > 0.0f) ? expf(s_m[5] - gm) : 0.0f;
        float ws6 = (s_l[6] > 0.0f) ? expf(s_m[6] - gm) : 0.0f;
        float ws7 = (s_l[7] > 0.0f) ? expf(s_m[7] - gm) : 0.0f;
        float gl = (s_l[0]*ws0 + s_l[1]*ws1 + s_l[2]*ws2 + s_l[3]*ws3)
                 + (s_l[4]*ws4 + s_l[5]*ws5 + s_l[6]*ws6 + s_l[7]*ws7);
        float inv_l = 1.0f / fmaxf(gl, 1e-12f);

        auto comb = [&](int idx) -> float {
            float p0 = s_acc[0][idx]*ws0 + s_acc[1][idx]*ws1 + s_acc[2][idx]*ws2 + s_acc[3][idx]*ws3;
            float p1 = s_acc[4][idx]*ws4 + s_acc[5][idx]*ws5 + s_acc[6][idx]*ws6 + s_acc[7][idx]*ws7;
            return (p0 + p1) * inv_l;
        };
        float o0 = comb(d0 + 0), o1 = comb(d0 + 1), o2 = comb(d0 + 2), o3 = comb(d0 + 3);
        float o4 = comb(d1 + 0), o5 = comb(d1 + 1), o6 = comb(d1 + 2), o7 = comb(d1 + 3);

        store_gated_half(o0, o1, o2, o3, g_src, SIGNS_O, OUT_16, m, hq, d0, do_rht, out_bf16);
        store_gated_half(o4, o5, o6, o7, g_src, SIGNS_O, OUT_16, m, hq, d1, do_rht, out_bf16);
    }
}

// ---------------------------------------------------------------------------
// 3. Single-launch 8-layer FullAttn KV commit along winning accepted path (~3 us)
//    Grid: (4, 8) = 32 blocks (4 KV heads x 8 layers), Block: (128,)
// ---------------------------------------------------------------------------
extern "C" __global__ void sm90_fullattn_commit_all8(
    uint16_t*       __restrict__ K_CACHE_ALL, // [8, 4, MAX_SEQ, 256] bf16
    uint16_t*       __restrict__ V_CACHE_ALL, // [8, 4, MAX_SEQ, 256] bf16
    const uint16_t* __restrict__ K_TMP_ALL,   // [8, M_max, 4, 256] bf16
    const uint16_t* __restrict__ V_TMP_ALL,   // [8, M_max, 4, 256] bf16
    const int*      __restrict__ WIN_NODES,   // [max_depth]
    const int*      __restrict__ K_ACC_PTR,   // [1] int32
    int*            __restrict__ BASE_POS_PTR,// [1] int32 (advanced by k_acc by block (0,0) thread 0? No: caller advances!)
    int MAX_SEQ, int M_max
) {
    const int kv_h = blockIdx.x;  // 0..3
    const int fa   = blockIdx.y;  // 0..7
    const int tid  = threadIdx.x; // 0..127
    const int k_acc = K_ACC_PTR[0];
    const int base_pos = BASE_POS_PTR[0];

    for (int s = 0; s < k_acc; ++s) {
        const int node = WIN_NODES[s];
        const uint64_t src_off = (((uint64_t)fa * M_max + node) * 4 + kv_h) * 256;
        const uint64_t dst_off = (((uint64_t)fa * 4 + kv_h) * MAX_SEQ + (base_pos + s)) * 256;
        K_CACHE_ALL[dst_off + tid]       = K_TMP_ALL[src_off + tid];
        K_CACHE_ALL[dst_off + tid + 128] = K_TMP_ALL[src_off + tid + 128];
        V_CACHE_ALL[dst_off + tid]       = V_TMP_ALL[src_off + tid];
        V_CACHE_ALL[dst_off + tid + 128] = V_TMP_ALL[src_off + tid + 128];
    }
}

// ---------------------------------------------------------------------------
// 4. Fast 1-launch Vectorized uint4 GPU Argmax over [M, V] bf16 logits (V % 8 == 0, 1024 threads/row!)
// ---------------------------------------------------------------------------
extern "C" __global__ void sm90_argmax_bf16(
    const uint16_t* __restrict__ LOGITS_bf16, // [M, V]
    int*            __restrict__ OUT_IDX,     // [M] int32
    int V
) {
    __shared__ float s_val[32];
    __shared__ int   s_idx[32];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;   // 0..1023
    const int warp = tid >> 5;     // 0..31
    const int lane = tid & 31;

    const uint4* row8 = reinterpret_cast<const uint4*>(LOGITS_bf16 + (uint64_t)m * V);
    const int V8 = V >> 3;
    float best_v = -1e30f;
    int best_i = 0;
    auto chk = [&](float v, int idx) {
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    };
    for (int k = tid; k < V8; k += 1024) {
        uint4 u = row8[k];
        int base = k << 3;
        chk(bf16_to_f32((uint16_t)(u.x & 0xFFFFu)), base + 0);
        chk(bf16_to_f32((uint16_t)(u.x >> 16)),     base + 1);
        chk(bf16_to_f32((uint16_t)(u.y & 0xFFFFu)), base + 2);
        chk(bf16_to_f32((uint16_t)(u.y >> 16)),     base + 3);
        chk(bf16_to_f32((uint16_t)(u.z & 0xFFFFu)), base + 4);
        chk(bf16_to_f32((uint16_t)(u.z >> 16)),     base + 5);
        chk(bf16_to_f32((uint16_t)(u.w & 0xFFFFu)), base + 6);
        chk(bf16_to_f32((uint16_t)(u.w >> 16)),     base + 7);
    }
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
        int oi   = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float bv = s_val[lane];
        int bi   = s_idx[lane];
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, d);
            int oi   = __shfl_xor_sync(0xFFFFFFFFu, bi, d);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) OUT_IDX[m] = bi;
    }
}

// ---------------------------------------------------------------------------
// 5. Single-thread GPU Greedy Tree Verifier (< 1 us!)
//    Walks tree from root 0 using TREE_CHILDREN[M, MAX_DEG] (-1 terminated).
// ---------------------------------------------------------------------------
extern "C" __global__ void sm90_tree_verify_accept(
    const int* __restrict__ ARGMAX_TOK,    // [M] target argmax at each tree node
    const int* __restrict__ DRAFT_TOK,     // [M] input token of each tree node
    const int* __restrict__ TREE_CHILDREN, // [M, MAX_DEG] child node indices (-1 = none)
    int*       __restrict__ WIN_NODES,     // [MAX_DEPTH] accepted node indices (starts with 0)
    int*       __restrict__ ACCEPTED_TOKS, // [MAX_DEPTH] newly emitted token IDs (len = k_acc)
    int*       __restrict__ K_ACC_PTR,     // [1] count of accepted tokens (1..MAX_DEPTH)
    int*       __restrict__ LAST_NODE_PTR, // [1] last accepted node index (for MTP hidden state!)
    int MAX_DEG, int MAX_DEPTH
) {
    if (threadIdx.x != 0) return;
    int cur = 0;
    int k = 0;
    while (k < MAX_DEPTH) {
        WIN_NODES[k] = cur;
        int pred = ARGMAX_TOK[cur];
        ACCEPTED_TOKS[k] = pred;
        k += 1;
        // Check if any child of `cur` matches `pred`!
        int matched = -1;
        for (int d = 0; d < MAX_DEG; ++d) {
            int ch = TREE_CHILDREN[cur * MAX_DEG + d];
            if (ch < 0) break;
            if (DRAFT_TOK[ch] == pred) {
                matched = ch;
                break;
            }
        }
        if (matched < 0) break;
        cur = matched;
    }
    K_ACC_PTR[0] = k;
    LAST_NODE_PTR[0] = cur;
}

// ---------------------------------------------------------------------------
// 6. Fast 1024-thread Parallel-Merge GPU Top-3 Shortlist Mapper (`[B, V]` bf16 -> `[B, 3]` vocab IDs int32, ~5 us!)
// ---------------------------------------------------------------------------
extern "C" __global__ void sm90_topk3_shortlist_bf16(
    const uint16_t* __restrict__ LOGITS_bf16, // [B, V] (V multiple of 8)
    const int*      __restrict__ SL_IDS,      // [V] int32 vocab IDs (or nullptr for identity)
    int*            __restrict__ OUT_TOK3,    // [B, 3] int32 top-3 token IDs
    float*          __restrict__ OUT_PROB,    // [B, 2] fp32 [p_top1, p_top3] (or nullptr)
    int V
) {
    __shared__ float sv[32][3];
    __shared__ int   si[32][3];
    __shared__ float s_max[4];
    __shared__ float s_sum[32];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;   // 0..1023
    const int warp = tid >> 5;     // 0..31
    const int lane = tid & 31;

    const uint16_t* row = LOGITS_bf16 + (uint64_t)b * V;
    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f;
    int   i0 = -1,     i1 = -1,     i2 = -1;

    auto better = [](float va, int ia, float vb, int ib) -> bool {
        return (va > vb) || (va == vb && ia < ib);
    };
    auto push = [&](float v, int idx) {
        if (idx < 0 || idx == i0 || idx == i1 || idx == i2) return;
        if (i0 < 0 || better(v, idx, v0, i0)) {
            v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = idx;
        } else if (i1 < 0 || better(v, idx, v1, i1)) {
            v2 = v1; i2 = i1; v1 = v; i1 = idx;
        } else if (i2 < 0 || better(v, idx, v2, i2)) {
            v2 = v; i2 = idx;
        }
    };

    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    const int V8 = V >> 3;
    for (int k = tid; k < V8; k += 1024) {
        uint4 u = row8[k];
        int base = k << 3;
        float f0 = bf16_to_f32((uint16_t)(u.x & 0xFFFFu));
        float f1 = bf16_to_f32((uint16_t)(u.x >> 16));
        float f2 = bf16_to_f32((uint16_t)(u.y & 0xFFFFu));
        float f3 = bf16_to_f32((uint16_t)(u.y >> 16));
        float f4 = bf16_to_f32((uint16_t)(u.z & 0xFFFFu));
        float f5 = bf16_to_f32((uint16_t)(u.z >> 16));
        float f6 = bf16_to_f32((uint16_t)(u.w & 0xFFFFu));
        float f7 = bf16_to_f32((uint16_t)(u.w >> 16));
        if (f0 >= v2) push(f0, base + 0);
        if (f1 >= v2) push(f1, base + 1);
        if (f2 >= v2) push(f2, base + 2);
        if (f3 >= v2) push(f3, base + 3);
        if (f4 >= v2) push(f4, base + 4);
        if (f5 >= v2) push(f5, base + 5);
        if (f6 >= v2) push(f6, base + 6);
        if (f7 >= v2) push(f7, base + 7);
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, d); int oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, d);
        float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, d); int oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, d);
        float ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, d); int oi2 = __shfl_xor_sync(0xFFFFFFFFu, i2, d);
        if (oi0 >= 0 && ov0 >= v2) push(ov0, oi0);
        if (oi1 >= 0 && ov1 >= v2) push(ov1, oi1);
        if (oi2 >= 0 && ov2 >= v2) push(ov2, oi2);
    }
    if (lane == 0) {
        sv[warp][0] = v0; sv[warp][1] = v1; sv[warp][2] = v2;
        si[warp][0] = i0; si[warp][1] = i1; si[warp][2] = i2;
    }
    __syncthreads();
    // Parallel 32-warp merge in warp 0!
    if (warp == 0) {
        v0 = sv[lane][0]; v1 = sv[lane][1]; v2 = sv[lane][2];
        i0 = si[lane][0]; i1 = si[lane][1]; i2 = si[lane][2];
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, d); int oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, d);
            float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, d); int oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, d);
            float ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, d); int oi2 = __shfl_xor_sync(0xFFFFFFFFu, i2, d);
            if (oi0 >= 0 && ov0 >= v2) push(ov0, oi0);
            if (oi1 >= 0 && ov1 >= v2) push(ov1, oi1);
            if (oi2 >= 0 && ov2 >= v2) push(ov2, oi2);
        }
        if (lane == 0) {
            int r0 = (i0 >= 0) ? i0 : 0;
            int r1 = (i1 >= 0) ? i1 : r0;
            int r2 = (i2 >= 0) ? i2 : r1;
            OUT_TOK3[b * 3 + 0] = (SL_IDS != nullptr) ? SL_IDS[r0] : r0;
            OUT_TOK3[b * 3 + 1] = (SL_IDS != nullptr) ? SL_IDS[r1] : r1;
            OUT_TOK3[b * 3 + 2] = (SL_IDS != nullptr) ? SL_IDS[r2] : r2;
            s_max[0] = v0;
            s_max[1] = v1;
            s_max[2] = v2;
        }
    }
    if (OUT_PROB != nullptr) {
        __syncthreads();
        const float m0 = s_max[0];
        float lsum = 0.0f;
        for (int k = tid; k < V8; k += 1024) {
            uint4 u = row8[k];
            lsum += __expf(bf16_to_f32((uint16_t)(u.x & 0xFFFFu)) - m0);
            lsum += __expf(bf16_to_f32((uint16_t)(u.x >> 16))     - m0);
            lsum += __expf(bf16_to_f32((uint16_t)(u.y & 0xFFFFu)) - m0);
            lsum += __expf(bf16_to_f32((uint16_t)(u.y >> 16))     - m0);
            lsum += __expf(bf16_to_f32((uint16_t)(u.z & 0xFFFFu)) - m0);
            lsum += __expf(bf16_to_f32((uint16_t)(u.z >> 16))     - m0);
            lsum += __expf(bf16_to_f32((uint16_t)(u.w & 0xFFFFu)) - m0);
            lsum += __expf(bf16_to_f32((uint16_t)(u.w >> 16))     - m0);
        }
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, d);
        if (lane == 0) s_sum[warp] = lsum;
        __syncthreads();
        if (warp == 0) {
            float tot = s_sum[lane];
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, d);
            if (lane == 0) {
                float inv = 1.0f / fmaxf(tot, 1e-12f);
                float p1 = fminf(1.0f, inv);
                float p3 = fminf(1.0f, (1.0f + __expf(s_max[1] - m0) + __expf(s_max[2] - m0)) * inv);
                OUT_PROB[b * 2 + 0] = p1;
                OUT_PROB[b * 2 + 1] = p3;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Fused MTP Pre-FC Kernel: embed[tok] + RMSNorm(e) + RMSNorm(h[win]+h_delta) + RHT-128 -> cat[B, 5120] bf16!
//    Grid: (B, 2), Block: (640,) -> y=0 processes embed[tok]; y=1 processes h_in (+ optional h_delta & win gather)!
// ---------------------------------------------------------------------------
extern "C" __global__ void sm90_mtp_embed_norm_cat_rht128(
    const uint16_t* __restrict__ EMBED_W,    // [V, 2560] bf16
    const int*      __restrict__ TOK_IN,     // [B] int32
    const uint16_t* __restrict__ H_IN,       // [M_or_B, 2560] bf16
    const uint16_t* __restrict__ H_DELTA,    // [B, 2560] bf16 (optional 3-layer W_fuse delta, or nullptr)
    const int*      __restrict__ WIN_NODES,  // [B] int32 (optional gather indices into H_IN, or nullptr)
    const uint16_t* __restrict__ W_E,        // [2560] zero-centered (1 + w)
    const uint16_t* __restrict__ W_H,        // [2560] zero-centered (1 + w)
    const float*    __restrict__ SIGNS_5120, // [5120] ±1 fp32
    uint16_t*       __restrict__ CAT_OUT,    // [B, 5120] bf16
    float eps
) {
    __shared__ float s_sum[32];
    const int b = blockIdx.x;
    const int side = blockIdx.y;  // 0 = embed, 1 = hidden
    const int tid = threadIdx.x;  // 0..639
    const int warp = tid >> 5;    // 0..19
    const int lane = tid & 31;
    const int base = (warp * 32 + lane) * 4;

    const int h_row = (WIN_NODES != nullptr) ? WIN_NODES[b] : b;
    const uint16_t* src = (side == 0)
        ? (EMBED_W + (uint64_t)TOK_IN[b] * 2560)
        : (H_IN + (uint64_t)h_row * 2560);
    const uint16_t* nw = (side == 0) ? W_E : W_H;
    const float* sgn = SIGNS_5120 + (side == 0 ? 0 : 2560);

    float v0, v1, v2, v3;
    unpack_bf16x4(*reinterpret_cast<const uint2*>(src + base), v0, v1, v2, v3);
    if (side == 1 && H_DELTA != nullptr) {
        float d0, d1, d2, d3;
        unpack_bf16x4(*reinterpret_cast<const uint2*>(H_DELTA + (uint64_t)b * 2560 + base), d0, d1, d2, d3);
        v0 += d0; v1 += d1; v2 += d2; v3 += d3;
    }
    float sq = v0*v0 + v1*v1 + v2*v2 + v3*v3;
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 20) ? s_sum[lane] : 0.0f;
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 16);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 8);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 4);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1);
        if (lane == 0) s_sum[0] = rsqrtf(tot * 0.000390625f + eps);  // / 2560
    }
    __syncthreads();
    const float rstd = s_sum[0];

    float w0, w1, w2, w3;
    unpack_bf16x4(*reinterpret_cast<const uint2*>(nw + base), w0, w1, w2, w3);
    float4 sg = *reinterpret_cast<const float4*>(sgn + base);
    v0 = v0 * rstd * (1.0f + w0) * sg.x;
    v1 = v1 * rstd * (1.0f + w1) * sg.y;
    v2 = v2 * rstd * (1.0f + w2) * sg.z;
    v3 = v3 * rstd * (1.0f + w3) * sg.w;
    warp_hadamard_128(v0, v1, v2, v3);

    uint16_t* dst = CAT_OUT + (uint64_t)b * 5120 + (side == 0 ? 0 : 2560) + base;
    *reinterpret_cast<uint2*>(dst) = pack_bf16x4(v0, v1, v2, v3);
}

// ---------------------------------------------------------------------------
// 8. Fused EAGLE-3 3-Layer Feature Prep: [RMSUnit(h10[win]), RMSUnit(h20[win])] + RHT-128 -> [B, 5120] bf16!
//    Grid: (B, 2), Block: (640,) (~3 us, 0 index_select copies!)
// ---------------------------------------------------------------------------
extern "C" __global__ void sm90_fuse_h10_h20_rht128(
    const uint16_t* __restrict__ H10,        // [M_or_B, 2560] bf16
    const uint16_t* __restrict__ H20,        // [M_or_B, 2560] bf16
    const int*      __restrict__ WIN_NODES,  // [B] int32 (or nullptr)
    const float*    __restrict__ SIGNS_5120, // [5120] ±1 fp32
    uint16_t*       __restrict__ CAT_OUT,    // [B, 5120] bf16
    float eps
) {
    __shared__ float s_sum[32];
    const int b = blockIdx.x;
    const int side = blockIdx.y;  // 0 = h10, 1 = h20
    const int tid = threadIdx.x;  // 0..639
    const int warp = tid >> 5;    // 0..19
    const int lane = tid & 31;
    const int base = (warp * 32 + lane) * 4;

    const int row = (WIN_NODES != nullptr) ? WIN_NODES[b] : b;
    const uint16_t* src = (side == 0 ? H10 : H20) + (uint64_t)row * 2560;
    const float* sgn = SIGNS_5120 + (side == 0 ? 0 : 2560);

    float v0, v1, v2, v3;
    unpack_bf16x4(*reinterpret_cast<const uint2*>(src + base), v0, v1, v2, v3);
    float sq = v0*v0 + v1*v1 + v2*v2 + v3*v3;
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 20) ? s_sum[lane] : 0.0f;
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 16);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 8);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 4);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1);
        if (lane == 0) s_sum[0] = rsqrtf(tot * 0.000390625f + eps);
    }
    __syncthreads();
    const float rstd = s_sum[0];
    float4 sg = *reinterpret_cast<const float4*>(sgn + base);
    v0 = v0 * rstd * sg.x;
    v1 = v1 * rstd * sg.y;
    v2 = v2 * rstd * sg.z;
    v3 = v3 * rstd * sg.w;
    warp_hadamard_128(v0, v1, v2, v3);

    uint16_t* dst = CAT_OUT + (uint64_t)b * 5120 + (side == 0 ? 0 : 2560) + base;
    *reinterpret_cast<uint2*>(dst) = pack_bf16x4(v0, v1, v2, v3);
}

// ---------------------------------------------------------------------------
// 9. Fast 1-launch Shortlist Argmax (`[B, V]` bf16 -> `[B]` int32 vocab IDs, ~2.5 us on 8K!)
// ---------------------------------------------------------------------------
extern "C" __global__ void sm90_argmax_shortlist_bf16(
    const uint16_t* __restrict__ LOGITS_bf16, // [B, V] (V multiple of 8)
    const int*      __restrict__ SL_IDS,      // [V] int32 vocab IDs
    int*            __restrict__ OUT_TOK,     // [B] int32 vocab IDs
    int V
) {
    __shared__ float s_val[32];
    __shared__ int   s_idx[32];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;   // 0..1023
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* row8 = reinterpret_cast<const uint4*>(LOGITS_bf16 + (uint64_t)m * V);
    const int V8 = V >> 3;
    float best_v = -1e30f;
    int best_i = 0;
    auto chk = [&](float v, int idx) {
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    };
    for (int k = tid; k < V8; k += 1024) {
        uint4 u = row8[k];
        int base = k << 3;
        chk(bf16_to_f32((uint16_t)(u.x & 0xFFFFu)), base + 0);
        chk(bf16_to_f32((uint16_t)(u.x >> 16)),     base + 1);
        chk(bf16_to_f32((uint16_t)(u.y & 0xFFFFu)), base + 2);
        chk(bf16_to_f32((uint16_t)(u.y >> 16)),     base + 3);
        chk(bf16_to_f32((uint16_t)(u.z & 0xFFFFu)), base + 4);
        chk(bf16_to_f32((uint16_t)(u.z >> 16)),     base + 5);
        chk(bf16_to_f32((uint16_t)(u.w & 0xFFFFu)), base + 6);
        chk(bf16_to_f32((uint16_t)(u.w >> 16)),     base + 7);
    }
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
        int oi   = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float bv = s_val[lane];
        int bi   = s_idx[lane];
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, d);
            int oi   = __shfl_xor_sync(0xFFFFFFFFu, bi, d);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) OUT_TOK[m] = (SL_IDS != nullptr) ? SL_IDS[bi] : bi;
    }
}

// ---------------------------------------------------------------------------
// 10. 1-Launch Dual Int32 Scatter (`draft_tok_buf` + `mtp_tb` in ONE 1 us launch!)
//     Eliminates 25-33 tiny per-element `.copy_()` launches inside MTP draft graphs!
// ---------------------------------------------------------------------------
extern "C" __global__ void sm90_scatter_i32_dual(
    const int* __restrict__ SRC,
    int*       __restrict__ DST_A,
    int*       __restrict__ DST_B,
    const int* __restrict__ PLAN, // [N, 3]: (src_idx, dst_a_idx_or_-1, dst_b_idx_or_-1)
    int N
) {
    const int i = threadIdx.x;
    if (i < N) {
        const int v = SRC[PLAN[i * 3 + 0]];
        const int da = PLAN[i * 3 + 1];
        const int db = PLAN[i * 3 + 2];
        if (da >= 0) DST_A[da] = v;
        if (db >= 0) DST_B[db] = v;
    }
}

// ---------------------------------------------------------------------------
// 11. 1-Launch Hidden Broadcast (`[1, 2560]` -> `[B, 2560]` bf16 in 1.5 us!)
// ---------------------------------------------------------------------------
extern "C" __global__ void sm90_broadcast_h_bf16(
    const uint16_t* __restrict__ SRC_1,
    uint16_t*       __restrict__ DST_B
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;  // 0..639
    const uint2 u = reinterpret_cast<const uint2*>(SRC_1)[tid];
    reinterpret_cast<uint2*>(DST_B + (uint64_t)b * 2560)[tid] = u;
}

// ---------------------------------------------------------------------------
// 12. Track #1 GPU Dynamic 32-Node Beam Tree Kernels (ZERO CPU-GPU sync, 100% CUDA-graphed!)
// ---------------------------------------------------------------------------
extern "C" __global__ void sm90_topk4_logp_shortlist_bf16(
    const uint16_t* __restrict__ LOGITS_bf16, // [B, V]
    const int*      __restrict__ SL_IDS,      // [V] int32 vocab IDs
    int*            __restrict__ OUT_TOK4,    // [B, 4] int32
    float*          __restrict__ OUT_LOGP4,   // [B, 4] fp32 (<= -1e-6 -> strict parent closure!)
    int V
) {
    __shared__ float sv[32][4];
    __shared__ int   si[32][4];
    __shared__ float s_top[4];
    __shared__ float s_sum[32];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* row8 = reinterpret_cast<const uint4*>(LOGITS_bf16 + (uint64_t)b * V);
    const int V8 = V >> 3;
    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int   i0 = -1,     i1 = -1,     i2 = -1,     i3 = -1;

    auto better = [](float va, int ia, float vb, int ib) -> bool {
        return (va > vb) || (va == vb && ia < ib);
    };
    auto push = [&](float v, int idx) {
        if (idx < 0 || idx == i0 || idx == i1 || idx == i2 || idx == i3) return;
        if (i0 < 0 || better(v, idx, v0, i0)) {
            v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = idx;
        } else if (i1 < 0 || better(v, idx, v1, i1)) {
            v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = idx;
        } else if (i2 < 0 || better(v, idx, v2, i2)) {
            v3 = v2; i3 = i2; v2 = v; i2 = idx;
        } else if (i3 < 0 || better(v, idx, v3, i3)) {
            v3 = v; i3 = idx;
        }
    };

    for (int k = tid; k < V8; k += 1024) {
        uint4 u = row8[k];
        int base = k << 3;
        float f0 = bf16_to_f32((uint16_t)(u.x & 0xFFFFu));
        float f1 = bf16_to_f32((uint16_t)(u.x >> 16));
        float f2 = bf16_to_f32((uint16_t)(u.y & 0xFFFFu));
        float f3 = bf16_to_f32((uint16_t)(u.y >> 16));
        float f4 = bf16_to_f32((uint16_t)(u.z & 0xFFFFu));
        float f5 = bf16_to_f32((uint16_t)(u.z >> 16));
        float f6 = bf16_to_f32((uint16_t)(u.w & 0xFFFFu));
        float f7 = bf16_to_f32((uint16_t)(u.w >> 16));
        if (f0 >= v3) push(f0, base + 0);
        if (f1 >= v3) push(f1, base + 1);
        if (f2 >= v3) push(f2, base + 2);
        if (f3 >= v3) push(f3, base + 3);
        if (f4 >= v3) push(f4, base + 4);
        if (f5 >= v3) push(f5, base + 5);
        if (f6 >= v3) push(f6, base + 6);
        if (f7 >= v3) push(f7, base + 7);
    }
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, d); int oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, d);
        float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, d); int oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, d);
        float ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, d); int oi2 = __shfl_xor_sync(0xFFFFFFFFu, i2, d);
        float ov3 = __shfl_xor_sync(0xFFFFFFFFu, v3, d); int oi3 = __shfl_xor_sync(0xFFFFFFFFu, i3, d);
        if (oi0 >= 0 && ov0 >= v3) push(ov0, oi0);
        if (oi1 >= 0 && ov1 >= v3) push(ov1, oi1);
        if (oi2 >= 0 && ov2 >= v3) push(ov2, oi2);
        if (oi3 >= 0 && ov3 >= v3) push(ov3, oi3);
    }
    if (lane == 0) {
        sv[warp][0] = v0; sv[warp][1] = v1; sv[warp][2] = v2; sv[warp][3] = v3;
        si[warp][0] = i0; si[warp][1] = i1; si[warp][2] = i2; si[warp][3] = i3;
    }
    __syncthreads();
    if (warp == 0) {
        v0 = sv[lane][0]; v1 = sv[lane][1]; v2 = sv[lane][2]; v3 = sv[lane][3];
        i0 = si[lane][0]; i1 = si[lane][1]; i2 = si[lane][2]; i3 = si[lane][3];
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, d); int oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, d);
            float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, d); int oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, d);
            float ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, d); int oi2 = __shfl_xor_sync(0xFFFFFFFFu, i2, d);
            float ov3 = __shfl_xor_sync(0xFFFFFFFFu, v3, d); int oi3 = __shfl_xor_sync(0xFFFFFFFFu, i3, d);
            if (oi0 >= 0 && ov0 >= v3) push(ov0, oi0);
            if (oi1 >= 0 && ov1 >= v3) push(ov1, oi1);
            if (oi2 >= 0 && ov2 >= v3) push(ov2, oi2);
            if (oi3 >= 0 && ov3 >= v3) push(ov3, oi3);
        }
        if (lane == 0) {
            int r0 = (i0 >= 0) ? i0 : 0;
            int r1 = (i1 >= 0) ? i1 : r0;
            int r2 = (i2 >= 0) ? i2 : r1;
            int r3 = (i3 >= 0) ? i3 : r2;
            OUT_TOK4[b * 4 + 0] = (SL_IDS != nullptr) ? SL_IDS[r0] : r0;
            OUT_TOK4[b * 4 + 1] = (SL_IDS != nullptr) ? SL_IDS[r1] : r1;
            OUT_TOK4[b * 4 + 2] = (SL_IDS != nullptr) ? SL_IDS[r2] : r2;
            OUT_TOK4[b * 4 + 3] = (SL_IDS != nullptr) ? SL_IDS[r3] : r3;
            s_top[0] = v0; s_top[1] = v1; s_top[2] = v2; s_top[3] = v3;
        }
    }
    __syncthreads();
    const float m0 = s_top[0];
    float lsum = 0.0f;
    for (int k = tid; k < V8; k += 1024) {
        uint4 u = row8[k];
        lsum += __expf(bf16_to_f32((uint16_t)(u.x & 0xFFFFu)) - m0);
        lsum += __expf(bf16_to_f32((uint16_t)(u.x >> 16))     - m0);
        lsum += __expf(bf16_to_f32((uint16_t)(u.y & 0xFFFFu)) - m0);
        lsum += __expf(bf16_to_f32((uint16_t)(u.y >> 16))     - m0);
        lsum += __expf(bf16_to_f32((uint16_t)(u.z & 0xFFFFu)) - m0);
        lsum += __expf(bf16_to_f32((uint16_t)(u.z >> 16))     - m0);
        lsum += __expf(bf16_to_f32((uint16_t)(u.w & 0xFFFFu)) - m0);
        lsum += __expf(bf16_to_f32((uint16_t)(u.w >> 16))     - m0);
    }
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, d);
    if (lane == 0) s_sum[warp] = lsum;
    __syncthreads();
    if (warp == 0) {
        float tot = s_sum[lane];
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, d);
        if (lane == 0) {
            float log_z = logf(fmaxf(tot, 1e-12f));
            for (int c = 0; c < 4; ++c) {
                OUT_LOGP4[b * 4 + c] = fminf(-1e-4f, (s_top[c] - m0) - log_z);
            }
        }
    }
}

extern "C" __global__ void sm90_beam_init_step0(
    const int*      __restrict__ STEP0_TOK4,  // [4]
    const float*    __restrict__ STEP0_LP4,   // [4]
    int*            __restrict__ POOL_TOK,
    int*            __restrict__ POOL_PAR,
    float*          __restrict__ POOL_LP,
    int*            __restrict__ BEAM_TOK,
    int*            __restrict__ BEAM_PID,
    float*          __restrict__ BEAM_LP,
    uint32_t*       __restrict__ BEAM_MASK
) {
    const int i = threadIdx.x;
    if (i < 4) {
        POOL_TOK[i] = STEP0_TOK4[i];
        POOL_PAR[i] = 0;  // root node 0!
        POOL_LP[i]  = STEP0_LP4[i];
        BEAM_TOK[i] = STEP0_TOK4[i];
        BEAM_PID[i] = i + 1;  // 1-based pool ID
        BEAM_LP[i]  = STEP0_LP4[i];
        BEAM_MASK[i]= (1u << i);
    }
}

extern "C" __global__ void sm90_beam_expand_step(
    const int*      __restrict__ BEAM_PID,
    const float*    __restrict__ BEAM_LP,
    const uint32_t* __restrict__ BEAM_MASK,
    const int*      __restrict__ CHILD_TOK4,  // [4, 4]
    const float*    __restrict__ CHILD_LP4,   // [4, 4]
    int*            __restrict__ POOL_TOK,
    int*            __restrict__ POOL_PAR,
    float*          __restrict__ POOL_LP,
    int*            __restrict__ NEXT_TOK,    // [4]
    int*            __restrict__ NEXT_H_SRC,  // [4] int32 row in 0..3
    int*            __restrict__ NEXT_PID,    // [4]
    float*          __restrict__ NEXT_LP,     // [4]
    uint32_t*       __restrict__ NEXT_MASK,   // [4]
    int pool_off, int slot_off, int do_select_next
) {
    __shared__ float s_lp[16];
    __shared__ int   s_p[16];
    const int i = threadIdx.x;
    if (i < 16) {
        const int p = i >> 2;
        const float clp = BEAM_LP[p] + CHILD_LP4[i];
        POOL_TOK[pool_off + i] = CHILD_TOK4[i];
        POOL_PAR[pool_off + i] = BEAM_PID[p];
        POOL_LP[pool_off + i]  = clp;
        s_lp[i] = clp;
        s_p[i]  = p;
    }
    __syncthreads();
    if (do_select_next && i == 0) {
        bool used[16];
        for (int j = 0; j < 16; ++j) used[j] = false;
        for (int k = 0; k < 4; ++k) {
            int bi = -1;
            float bv = -1e30f;
            for (int j = 0; j < 16; ++j) {
                if (!used[j] && (bi < 0 || s_lp[j] > bv)) {
                    bv = s_lp[j]; bi = j;
                }
            }
            used[bi] = true;
            const int p = s_p[bi];
            NEXT_TOK[k]   = CHILD_TOK4[bi];
            NEXT_H_SRC[k] = p;
            NEXT_PID[k]   = pool_off + bi + 1;
            NEXT_LP[k]    = bv;
            NEXT_MASK[k]  = BEAM_MASK[p] | (1u << (slot_off + k));
        }
    }
}

extern "C" __global__ void sm90_gather_h_bf16(
    const uint16_t* __restrict__ SRC,  // [B_src, 2560]
    const int*      __restrict__ IDX,  // [B_dst] int32
    uint16_t*       __restrict__ DST   // [B_dst, 2560]
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;  // 0..639
    const int src_row = IDX[b];
    const uint2 u = reinterpret_cast<const uint2*>(SRC + (uint64_t)src_row * 2560)[tid];
    reinterpret_cast<uint2*>(DST + (uint64_t)b * 2560)[tid] = u;
}

extern "C" __global__ void sm90_build_dynamic_tree_32(
    const int*   __restrict__ ROOT_TOK,      // [1]
    const int*   __restrict__ POOL_TOK,      // [N_POOL]
    const int*   __restrict__ POOL_PAR,      // [N_POOL] (0 = root, 1..N_POOL = 1-based pool ID)
    const float* __restrict__ POOL_LP,       // [N_POOL]
    int*         __restrict__ DRAFT_TOK,     // [32]
    int*         __restrict__ PATH_NODES,    // [B_MAX, T_MAX]
    int*         __restrict__ PATH_WR_MASK,  // [B_MAX, T_MAX]
    int*         __restrict__ NODE_ANC3,     // [32, 3]
    int*         __restrict__ NODE_DEPTH,    // [32]
    uint32_t*    __restrict__ ANC_MASK,      // [32]
    int*         __restrict__ TREE_CHILDREN, // [32, MAX_DEG]
    int N_POOL, int B_MAX, int T_MAX, int MAX_DEG
) {
    __shared__ unsigned char s_picked[128];
    __shared__ int     s_pdeg[129];
    __shared__ float   s_rv[4];
    __shared__ int     s_ri[4];
    __shared__ int     s_best_idx;
    __shared__ int     s_cur_leaves;

    const int tid  = threadIdx.x;  // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    s_picked[tid] = 0;
    s_pdeg[tid] = 0;
    if (tid == 0) {
        s_pdeg[128] = 0;
        s_cur_leaves = 1;
    }
    const bool valid = (tid < N_POOL);
    const float my_lp = valid ? POOL_LP[tid] : -1e30f;
    const int my_par  = valid ? POOL_PAR[tid] : 0;
    __syncthreads();

    // 1. 128-thread parallel top-31 selection (~4 us total!) with strict parent closure & leaf budget <= B_MAX!
    for (int r = 0; r < 31; ++r) {
        const bool elig = valid && !s_picked[tid]
            && (my_par == 0 || s_picked[my_par - 1])
            && (s_pdeg[my_par] == 0 || s_cur_leaves < B_MAX);
        float v = elig ? my_lp : -1e30f;
        int idx = elig ? tid : -1;
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, d);
            int oi   = __shfl_xor_sync(0xFFFFFFFFu, idx, d);
            if (oi >= 0 && (idx < 0 || ov > v || (ov == v && oi < idx))) { v = ov; idx = oi; }
        }
        if (lane == 0) { s_rv[warp] = v; s_ri[warp] = idx; }
        __syncthreads();
        if (tid == 0) {
            int bi = -1;
            float bv = -1e30f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                int oi = s_ri[w];
                float ov = s_rv[w];
                if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
            }
            s_best_idx = bi;
            if (bi >= 0) {
                s_picked[bi] = 1;
                const int par = POOL_PAR[bi];
                if (s_pdeg[par] > 0) s_cur_leaves += 1;
                s_pdeg[par] += 1;
            }
        }
        __syncthreads();
        if (s_best_idx < 0) break;
    }

    if (tid != 0) return;

    // 2. Collect picked indices in ascending pool order (guaranteed topological order: parent < node!)
    int sel[31];
    int pool_to_node[129];
    pool_to_node[0] = 0;
    for (int i = 1; i <= N_POOL; ++i) pool_to_node[i] = -1;
    int cnt = 0;
    for (int i = 0; i < N_POOL && cnt < 31; ++i) {
        if (s_picked[i]) {
            sel[cnt] = i;
            pool_to_node[i + 1] = cnt + 1;
            cnt += 1;
        }
    }

    int parent_of[32];
    int deg[32];
    const int n_nodes = 1 + cnt;
    DRAFT_TOK[0] = ROOT_TOK[0];
    parent_of[0] = -1;
    for (int u = 0; u < 32; ++u) {
        deg[u] = 0;
        for (int d = 0; d < MAX_DEG; ++d) TREE_CHILDREN[u * MAX_DEG + d] = -1;
    }
    for (int u = 1; u < n_nodes; ++u) {
        const int pidx = sel[u - 1];
        DRAFT_TOK[u] = POOL_TOK[pidx];
        int p = pool_to_node[POOL_PAR[pidx]];
        if (p < 0 || p >= u) p = 0;
        parent_of[u] = p;
        int dg = deg[p];
        if (dg < MAX_DEG) {
            TREE_CHILDREN[p * MAX_DEG + dg] = u;
            deg[p] = dg + 1;
        }
    }
    for (int u = n_nodes; u < 32; ++u) {
        DRAFT_TOK[u] = ROOT_TOK[0];
        parent_of[u] = -1;
    }

    // 3. Compute NODE_DEPTH, ANC_MASK, NODE_ANC3 for all 32 nodes!
    for (int u = 0; u < 32; ++u) {
        if (u >= n_nodes) {
            NODE_DEPTH[u] = 0;
            ANC_MASK[u] = 1u;
            NODE_ANC3[u * 3 + 0] = -3;
            NODE_ANC3[u * 3 + 1] = -2;
            NODE_ANC3[u * 3 + 2] = -1;
            continue;
        }
        int chain[32];
        int clen = 0;
        int cur = u;
        while (cur >= 0) {
            chain[clen++] = cur;
            cur = parent_of[cur];
        }
        // chain is reversed [u, ..., 0]; reverse in-place to [0, ..., u]
        for (int a = 0; a < clen / 2; ++a) {
            int tmp = chain[a]; chain[a] = chain[clen - 1 - a]; chain[clen - 1 - a] = tmp;
        }
        NODE_DEPTH[u] = clen - 1;
        uint32_t mask = 0u;
        for (int a = 0; a < clen; ++a) mask |= (1u << chain[a]);
        ANC_MASK[u] = mask;
        const int n_anc = clen - 1;
        for (int bi = 0; bi < 3; ++bi) {
            int back = 3 - bi;  // 3, 2, 1
            NODE_ANC3[u * 3 + bi] = (n_anc >= back) ? chain[n_anc - back] : -(back - n_anc);
        }
    }

    // 4. Fill PATH_NODES[B_MAX, T_MAX] and PATH_WR_MASK[B_MAX, T_MAX] for all active leaves!
    for (int b = 0; b < B_MAX; ++b) {
        for (int t = 0; t < T_MAX; ++t) {
            PATH_NODES[b * T_MAX + t] = -1;
            PATH_WR_MASK[b * T_MAX + t] = 0;
        }
    }
    bool seen[32];
    for (int u = 0; u < 32; ++u) seen[u] = false;
    int b_idx = 0;
    for (int lf = 0; lf < n_nodes && b_idx < B_MAX; ++lf) {
        if (deg[lf] != 0) continue;
        int pchain[32];
        int plen = 0;
        int cur = lf;
        while (cur >= 0) {
            pchain[plen++] = cur;
            cur = parent_of[cur];
        }
        for (int a = 0; a < plen / 2; ++a) {
            int tmp = pchain[a]; pchain[a] = pchain[plen - 1 - a]; pchain[plen - 1 - a] = tmp;
        }
        for (int t = 0; t < plen && t < T_MAX; ++t) {
            int u = pchain[t];
            PATH_NODES[b_idx * T_MAX + t] = u;
            if (!seen[u]) {
                seen[u] = true;
                PATH_WR_MASK[b_idx * T_MAX + t] = 1;
            }
        }
        b_idx += 1;
    }
}
"""

_FA_MOD_CACHE: dict[int, Any] = {}


def _get_fa_module(device: torch.device) -> Any:
    dev_idx = device.index if device.index is not None else 0
    if dev_idx not in _FA_MOD_CACHE:
        import cupy as cp

        with cp.cuda.Device(dev_idx):
            major, minor = torch.cuda.get_device_capability(dev_idx)
            mod = cp.RawModule(
                code=_TURBO_FULLATTN_SRC,
                options=(f"-arch=sm_{major}{minor}", "--use_fast_math", "-std=c++17"),
                backend="nvrtc",
            )
            mod.get_function("sm90_fullattn_kv_prep")
            _FA_MOD_CACHE[dev_idx] = mod
    return _FA_MOD_CACHE[dev_idx]


def sm90_fullattn_kv_prep(
    qkv_bf16: torch.Tensor,
    kw_bf16: torch.Tensor,
    cos_tab: torch.Tensor,
    sin_tab: torch.Tensor,
    base_pos_gpu: torch.Tensor,
    node_depth: torch.Tensor,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    *,
    max_seq: int,
    write_to_cache: bool,
    eps: float = 1e-6,
) -> None:
    M = qkv_bf16.shape[0]
    mod = _get_fa_module(qkv_bf16.device)
    fn = mod.get_function("sm90_fullattn_kv_prep")
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(qkv_bf16.device).cuda_stream)
    with stream:
        fn(
            (M, 4, 1),
            (64, 1, 1),
            (
                qkv_bf16.data_ptr(), kw_bf16.data_ptr(), cos_tab.data_ptr(), sin_tab.data_ptr(),
                base_pos_gpu.data_ptr(), node_depth.data_ptr(), k_dst.data_ptr(), v_dst.data_ptr(),
                np.int32(max_seq), np.int32(1 if write_to_cache else 0), np.float32(eps),
            ),
        )


def sm90_fullattn_q_prep(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    cos_tab: torch.Tensor,
    sin_tab: torch.Tensor,
    start_pos: int,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Normalize and rotate the 16 query heads into contiguous [16, C, 256] BF16."""
    import cupy as cp
    import numpy as np

    chunk = qkv.shape[0]
    if start_pos < 0 or start_pos + chunk > min(cos_tab.shape[0], sin_tab.shape[0]):
        raise ValueError("query positions exceed the rotary tables")
    out = qkv.new_empty((16, chunk, 256), dtype=torch.bfloat16)
    if chunk:
        fn = _get_fa_module(qkv.device).get_function("sm90_fullattn_q_prep")
        stream = torch.cuda.current_stream(qkv.device).cuda_stream
        with cp.cuda.Device(qkv.device.index), cp.cuda.ExternalStream(stream):
            fn(
                (chunk, 16), (32,),
                (qkv.data_ptr(), qw.data_ptr(), cos_tab.data_ptr(), sin_tab.data_ptr(),
                 out.data_ptr(), np.int32(chunk), np.int32(start_pos), np.float32(eps)),
            )
    return out


def sm90_fullattn_q_prep_dynamic(
    qkv: torch.Tensor, qw: torch.Tensor, cos_tab: torch.Tensor, sin_tab: torch.Tensor,
    base_pos: torch.Tensor, depths: torch.Tensor, out: torch.Tensor, eps: float = 1e-6,
) -> None:
    """Prepare [KV head, node * 4 + group, channel] in the shared decode workspace."""
    import cupy as cp
    import numpy as np

    fn = _get_fa_module(qkv.device).get_function("sm90_fullattn_q_prep_dynamic")
    stream = torch.cuda.current_stream(qkv.device).cuda_stream
    with cp.cuda.Device(qkv.device.index), cp.cuda.ExternalStream(stream):
        fn((qkv.shape[0], 16), (32,),
           (qkv.data_ptr(), qw.data_ptr(), cos_tab.data_ptr(), sin_tab.data_ptr(),
            base_pos.data_ptr(), depths.data_ptr(), out.data_ptr(), np.int32(out.shape[1]), np.float32(eps)))


@torch.no_grad()
def _torch_fullattn_prefill(q, k_cache, v_cache, start_pos, scale):
    """Online softmax over fixed-size tiles, with the four query heads grouped per KV head."""
    heads, chunk, dim = q.shape
    kv_heads = k_cache.shape[0]
    out = q.new_empty((chunk, heads, dim))
    for m in range(0, chunk, 64):
        rows = min(64, chunk - m)
        query = q[:, m:m + rows].float().reshape(kv_heads, -1, dim)
        q_pos = torch.arange(start_pos + m, start_pos + m + rows, device=q.device)
        prefix_end = start_pos + m + rows
        row_max = query.new_full((*query.shape[:2], 1), -torch.inf)
        row_sum = torch.zeros_like(row_max)
        acc = torch.zeros_like(query)
        for n in range(0, prefix_end, 256):
            end = min(n + 256, prefix_end)
            keys = k_cache[:, n:end].float()
            scores = torch.bmm(query, keys.transpose(1, 2)).mul_(scale)
            if end > start_pos + m + 1:
                k_pos = torch.arange(n, end, device=q.device)
                scores.view(heads, rows, -1).masked_fill_(k_pos > q_pos[:, None], -torch.inf)
            new_max = torch.maximum(row_max, scores.amax(dim=-1, keepdim=True))
            rescale = (row_max - new_max).exp()
            weights = scores.sub_(new_max).exp_()
            row_sum.mul_(rescale).add_(weights.sum(dim=-1, keepdim=True))
            acc.mul_(rescale).baddbmm_(weights, v_cache[:, n:end].float())
            row_max = new_max
        out[m:m + rows].copy_(acc.div_(row_sum).reshape(heads, rows, dim).transpose(0, 1))
    return out


if triton is not None:

    @triton.jit
    def _write_split(MAXIMA, SUMS, ACC, addr, d, active, m, l, acc):
        tl.store(MAXIMA + addr, m, mask=active)
        tl.store(SUMS + addr, l, mask=active)
        tl.store(ACC + addr[:, None] * 256 + d[None, :], acc, mask=active[:, None])

    @triton.jit(do_not_specialize=["max_seq", "nodes", "boundary_mode"])
    def _fullattn_split_kv_kernel(
        Q, K, V, K_TMP, V_TMP, BASE_POS, DEPTH, ANC, MAXIMA, SUMS, ACC,
        max_seq, nodes, boundary_mode, ROWS: tl.constexpr, SPLITS: tl.constexpr, TILE: tl.constexpr,
    ):
        # One binary fixes the MMA layout and row reductions across both passes
        # and all batch sizes. Only the source rows and the work per CTA differ.
        head = tl.program_id(0)
        # Schedule both query tiles for a split together so they can reuse KV in L2.
        # The boundary launch has a single tile in z and maps directly to nodes.
        program = tl.program_id(1) + tl.program_id(2) * tl.num_programs(1)
        query_tiles = tl.num_programs(2)
        group = program // query_tiles  # prefix: split number; boundary: node number
        query_tile = program % query_tiles
        base = tl.load(BASE_POS)
        n_full = base // TILE
        boundary = boundary_mode != 0
        depth = tl.load(DEPTH + group, mask=boundary, other=0)
        bits = tl.load(ANC + group, mask=boundary_mode == 1, other=0)
        last = base + depth
        begin = tl.where(boundary, n_full, group)
        end = tl.where(boundary, last // TILE + 1, n_full)
        step = tl.where(boundary, 1, SPLITS)

        i = tl.arange(0, TILE)
        d = tl.arange(0, 256)
        row = tl.where(boundary, group * 4, query_tile * TILE) + i
        active = tl.where(boundary, i < 4, row < nodes * 4)
        q = tl.load(Q + (head * ROWS + row[:, None]) * 256 + d[None, :],
                    mask=active[:, None], other=0.0)
        row_max = tl.full((TILE,), -float("inf"), tl.float32)
        row_sum = tl.full((TILE,), 0.0, tl.float32)
        acc = tl.full((TILE, 256), 0.0, tl.float32)
        # Hoisting boundary addresses across this loop causes register spills on Hopper.
        for blk in tl.range(begin, end, step, disable_licm=True):
            slot_row = (head * SPLITS + blk % SPLITS) * ROWS + row
            if boundary:
                row_max = tl.load(MAXIMA + slot_row, mask=active, other=-float("inf"))
                row_sum = tl.load(SUMS + slot_row, mask=active, other=0.0)
                acc = tl.load(ACC + slot_row[:, None] * 256 + d[None, :], mask=active[:, None], other=0.0)
            t = blk * TILE + i
            cache_offset = (head.to(tl.int64) * max_seq + t) * 256
            k_row = K + cache_offset
            v_row = V + cache_offset
            if boundary_mode == 1:
                # In topological order the (t - base + 1)-th set bit is the
                # temporary slot, including slots from earlier MTP draft levels.
                ancestor = tl.inline_asm_elementwise(
                    asm="fns.b32 $0, $1, 0, $2;", constraints="=r,r,r",
                    args=[bits, t - base + 1], dtype=tl.int32, is_pure=True, pack=1,
                )
                tmp_offset = (ancestor * 4 + head) * 256
                k_row = tl.where(t >= base, K_TMP + tmp_offset, k_row)
                v_row = tl.where(t >= base, V_TMP + tmp_offset, v_row)
            # Both layouts have aligned 512-byte rows. Keep the loads vectorized
            # after the boundary pass selects a different source for each row.
            k_ptr = tl.max_contiguous(tl.multiple_of(k_row[:, None] + d[None, :], (1, 16)), (1, 8))
            v_ptr = tl.max_contiguous(tl.multiple_of(v_row[:, None] + d[None, :], (1, 16)), (1, 8))
            visible = t <= last
            keys = tl.load(k_ptr, mask=visible[:, None], other=0.0)
            scores = tl.dot(q, tl.trans(keys), out_dtype=tl.float32) * 0.0625
            scores = tl.where(visible[None, :], scores, -float("inf"))
            new_max = tl.maximum(row_max, tl.max(scores, axis=1))
            alpha = tl.where(row_sum > 0.0, tl.exp(row_max - new_max), 0.0)
            p = tl.exp(scores - new_max[:, None])
            row_sum = tl.fma(row_sum, alpha, tl.sum(p, axis=1))
            values = tl.load(v_ptr, mask=visible[:, None], other=0.0)
            acc = tl.dot(p.to(tl.bfloat16), values, acc * alpha[:, None], out_dtype=tl.float32)
            row_max = new_max
            if boundary:
                _write_split(MAXIMA, SUMS, ACC, slot_row, d, active, row_max, row_sum, acc)

        if not boundary:
            slot_row = (head * SPLITS + group) * ROWS + row
            _write_split(MAXIMA, SUMS, ACC, slot_row, d, active, row_max, row_sum, acc)

    @triton.jit(do_not_specialize=["start_pos", "chunk"])
    def _fullattn_prefill_kernel(
        Q, K, V, O, start_pos, chunk, scale,
        q_head_stride, k_head_stride, v_head_stride,
        Q_ROW: tl.constexpr, Q_DIM: tl.constexpr,
        K_ROW: tl.constexpr, K_DIM: tl.constexpr,
        V_ROW: tl.constexpr, V_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
    ):
        block = tl.program_id(0)
        hq = tl.program_id(1).to(tl.int64)
        kv_head = hq // 4
        m = block * BLOCK_M + tl.arange(0, BLOCK_M)
        d = tl.arange(0, D)
        q_ptr = Q + hq * q_head_stride + m.to(tl.int64)[:, None] * Q_ROW + d[None, :] * Q_DIM
        query = tl.load(q_ptr, mask=m[:, None] < chunk, other=0.0)
        k_head = K + kv_head * k_head_stride
        v_head = V + kv_head * v_head_stride
        row_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        row_sum = tl.full((BLOCK_M,), 0.0, tl.float32)
        acc = tl.full((BLOCK_M, D), 0.0, tl.float32)

        end = start_pos + tl.minimum((block + 1) * BLOCK_M, chunk)
        for n in range(0, end, BLOCK_N):
            k_pos = n + tl.arange(0, BLOCK_N)
            row = k_pos.to(tl.int64)[:, None]
            keys = tl.load(k_head + row * K_ROW + d[None, :] * K_DIM, k_pos[:, None] < end, other=0.0)
            scores = tl.dot(query, tl.trans(keys), out_dtype=tl.float32) * scale
            visible = (k_pos[None, :] <= start_pos + m[:, None]) & (k_pos[None, :] < end)
            scores = tl.where(visible, scores, -float("inf"))
            new_max = tl.maximum(row_max, tl.max(scores, axis=1))
            rescale = tl.exp(row_max - new_max)
            weights = tl.exp(scores - new_max[:, None])
            row_sum = row_sum * rescale + tl.sum(weights, axis=1)
            values = tl.load(v_head + row * V_ROW + d[None, :] * V_DIM, k_pos[:, None] < end, other=0.0)
            acc = tl.dot(weights.to(tl.bfloat16), values, acc * rescale[:, None])
            row_max = new_max

        out_ptr = O + (m.to(tl.int64)[:, None] * 16 + hq) * D + d[None, :]
        tl.store(out_ptr, acc / row_sum[:, None], mask=m[:, None] < chunk)


def triton_fullattn_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    start_pos: int,
    scale: float = 0.0625,
) -> torch.Tensor:
    """Attend to the causal cache prefix and return contiguous [C, 16, 256]."""
    chunk = q.shape[1]
    if start_pos < 0 or start_pos + chunk > min(k_cache.shape[1], v_cache.shape[1]):
        raise ValueError("query positions exceed the KV cache")
    if not q.is_cuda or triton is None:
        return _torch_fullattn_prefill(q, k_cache, v_cache, start_pos, scale)
    out = q.new_empty((chunk, 16, 256))
    if chunk:
        block_m = 64
        with torch.cuda.device(q.device):
            _fullattn_prefill_kernel[(triton.cdiv(chunk, block_m), 16)](
                q, k_cache, v_cache, out, start_pos, chunk, scale,
                q.stride(0), k_cache.stride(0), v_cache.stride(0),
                *q.stride()[1:], *k_cache.stride()[1:], *v_cache.stride()[1:],
                BLOCK_M=block_m, BLOCK_N=64, D=256, num_warps=8, num_stages=1,
            )
    return out


def sm90_fullattn_gate_rht128(
    attn: torch.Tensor, qkv: torch.Tensor, signs_o: torch.Tensor | None, out: torch.Tensor,
) -> None:
    """Apply the QKV sigmoid gate and optional signed 128-channel transform into BF16 out."""
    import cupy as cp

    chunk = qkv.shape[0]
    if chunk:
        fn = _get_fa_module(qkv.device).get_function("sm90_fullattn_gate_rht128")
        stream = torch.cuda.current_stream(qkv.device).cuda_stream
        with cp.cuda.Device(qkv.device.index), cp.cuda.ExternalStream(stream):
            fn(
                (chunk, 16), (64,),
                (attn.data_ptr(), qkv.data_ptr(), signs_o.data_ptr() if signs_o is not None else 0,
                 out.data_ptr()),
            )


def sm90_fullattn_split_reduce_rht128(
    split_m: torch.Tensor, split_l: torch.Tensor, split_acc: torch.Tensor,
    qkv: torch.Tensor, signs_o: torch.Tensor | None, out: torch.Tensor,
) -> None:
    """Merge split slots in ascending order and apply the existing gate and output transform."""
    import cupy as cp
    import numpy as np

    fn = _get_fa_module(qkv.device).get_function("sm90_fullattn_split_reduce_rht128")
    stream = torch.cuda.current_stream(qkv.device).cuda_stream
    with cp.cuda.Device(qkv.device.index), cp.cuda.ExternalStream(stream):
        fn((qkv.shape[0], 16), (32,),
           (split_m.data_ptr(), split_l.data_ptr(), split_acc.data_ptr(), qkv.data_ptr(),
            signs_o.data_ptr() if signs_o is not None else 0, out.data_ptr(), np.int32(split_m.shape[1]),
            np.int32(split_m.stride(1)), np.int32(out.dtype == torch.bfloat16)))


def sm90_fullattn_split_kv_rht128(
    qkv_bf16: torch.Tensor, qw_bf16: torch.Tensor, cos_tab: torch.Tensor, sin_tab: torch.Tensor,
    k_cache: torch.Tensor, v_cache: torch.Tensor, k_tmp: torch.Tensor | None, v_tmp: torch.Tensor | None,
    base_pos_gpu: torch.Tensor, node_depth: torch.Tensor, anc_mask: torch.Tensor,
    signs_o: torch.Tensor | None, out_fp16: torch.Tensor, *,
    max_seq: int, tree_mode: bool | int, workspace: tuple[torch.Tensor, ...], eps: float = 1e-6,
) -> None:
    """Grouped decode over a persistent prefix and up to two node-specific boundary tiles."""
    if triton is None:
        raise ImportError("Turbo4 split-KV decode requires Triton")
    q, split_m, split_l, split_acc = workspace
    nodes = qkv_bf16.shape[0]
    rows = q.shape[1]
    if not 1 <= nodes <= rows // 4:
        raise ValueError("decode batch exceeds the split-KV workspace")
    if tree_mode == 1 and (k_tmp is None or v_tmp is None):
        raise ValueError("tree attention requires temporary keys and values")
    sm90_fullattn_q_prep_dynamic(qkv_bf16, qw_bf16, cos_tab, sin_tab, base_pos_gpu, node_depth, q, eps)
    args = (q, k_cache, v_cache, k_tmp if k_tmp is not None else k_cache,
            v_tmp if v_tmp is not None else v_cache, base_pos_gpu, node_depth, anc_mask,
            split_m, split_l, split_acc, max_seq, nodes)
    with torch.cuda.device(q.device):
        for grid, boundary_mode in (
            ((4, NUM_SPLITS, triton.cdiv(nodes * 4, _DECODE_TILE)), 0),
            ((4, nodes), 1 if tree_mode == 1 else 2),
        ):
            _fullattn_split_kv_kernel[grid](
                *args, boundary_mode, rows, NUM_SPLITS, _DECODE_TILE, num_warps=8, num_stages=1,
            )
    sm90_fullattn_split_reduce_rht128(split_m, split_l, split_acc, qkv_bf16, signs_o, out_fp16)


def sm90_fullattn_tree_attn_rht128(
    qkv_bf16: torch.Tensor,
    qw_bf16: torch.Tensor,
    cos_tab: torch.Tensor,
    sin_tab: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_tmp: torch.Tensor | None,
    v_tmp: torch.Tensor | None,
    base_pos_gpu: torch.Tensor,
    node_depth: torch.Tensor,
    anc_mask: torch.Tensor,
    signs_o: torch.Tensor | None,
    out_fp16: torch.Tensor,
    *,
    max_seq: int,
    tree_mode: bool | int,
    eps: float = 1e-6,
) -> None:
    M = qkv_bf16.shape[0]
    mod = _get_fa_module(qkv_bf16.device)
    fn = mod.get_function("sm90_fullattn_tree_attn_rht128")
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(qkv_bf16.device).cuda_stream)
    out_bf16 = 1 if out_fp16.dtype == torch.bfloat16 else 0
    tm_int = int(tree_mode) if not isinstance(tree_mode, bool) else (1 if tree_mode else 0)
    with stream:
        fn(
            (16, M, 1),
            (256, 1, 1),
            (
                qkv_bf16.data_ptr(), qw_bf16.data_ptr(), cos_tab.data_ptr(), sin_tab.data_ptr(),
                k_cache.data_ptr(), v_cache.data_ptr(),
                k_tmp.data_ptr() if k_tmp is not None else 0,
                v_tmp.data_ptr() if v_tmp is not None else 0,
                base_pos_gpu.data_ptr(), node_depth.data_ptr(), anc_mask.data_ptr(),
                signs_o.data_ptr() if signs_o is not None else 0,
                out_fp16.data_ptr(),
                np.int32(M), np.int32(max_seq), np.int32(tm_int),
                np.int32(1 if signs_o is not None else 0), np.int32(out_bf16), np.float32(eps),
            ),
        )


def sm90_fullattn_commit_all8(
    k_cache_all: torch.Tensor,
    v_cache_all: torch.Tensor,
    k_tmp_all: torch.Tensor,
    v_tmp_all: torch.Tensor,
    win_nodes: torch.Tensor,
    k_acc_gpu: torch.Tensor,
    base_pos_gpu: torch.Tensor,
) -> None:
    max_seq = k_cache_all.shape[2]
    m_max = k_tmp_all.shape[1]
    mod = _get_fa_module(k_cache_all.device)
    fn = mod.get_function("sm90_fullattn_commit_all8")
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(k_cache_all.device).cuda_stream)
    with stream:
        fn(
            (4, 8, 1),
            (128, 1, 1),
            (
                k_cache_all.data_ptr(), v_cache_all.data_ptr(),
                k_tmp_all.data_ptr(), v_tmp_all.data_ptr(),
                win_nodes.data_ptr(), k_acc_gpu.data_ptr(), base_pos_gpu.data_ptr(),
                np.int32(max_seq), np.int32(m_max),
            ),
        )


def sm90_argmax_bf16(logits_bf16: torch.Tensor, out_idx: torch.Tensor) -> None:
    M, V = logits_bf16.shape
    mod = _get_fa_module(logits_bf16.device)
    fn = mod.get_function("sm90_argmax_bf16")
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(logits_bf16.device).cuda_stream)
    with stream:
        fn((M, 1, 1), (1024, 1, 1), (logits_bf16.data_ptr(), out_idx.data_ptr(), np.int32(V)))


def sm90_tree_verify_accept(
    argmax_tok: torch.Tensor,
    draft_tok: torch.Tensor,
    tree_children: torch.Tensor,
    win_nodes: torch.Tensor,
    accepted_toks: torch.Tensor,
    k_acc_gpu: torch.Tensor,
    last_node_gpu: torch.Tensor,
) -> None:
    max_deg = tree_children.shape[1]
    max_depth = win_nodes.shape[0]
    mod = _get_fa_module(argmax_tok.device)
    fn = mod.get_function("sm90_tree_verify_accept")
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(argmax_tok.device).cuda_stream)
    with stream:
        fn(
            (1, 1, 1),
            (32, 1, 1),
            (
                argmax_tok.data_ptr(), draft_tok.data_ptr(), tree_children.data_ptr(),
                win_nodes.data_ptr(), accepted_toks.data_ptr(), k_acc_gpu.data_ptr(),
                last_node_gpu.data_ptr(), np.int32(max_deg), np.int32(max_depth),
            ),
        )


def sm90_topk3_shortlist_bf16(
    logits_bf16: torch.Tensor,
    sl_ids: torch.Tensor | None,
    out_tok3: torch.Tensor,
    out_prob: torch.Tensor | None = None,
) -> None:
    """Fast 1-launch GPU Top-3 shortlist extractor (+ optional exact softmax [p1, p3] in <1.5 us)."""
    B, V = logits_bf16.shape
    mod = _get_fa_module(logits_bf16.device)
    fn = mod.get_function("sm90_topk3_shortlist_bf16")
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(logits_bf16.device).cuda_stream)
    with stream:
        fn(
            (B, 1, 1),
            (1024, 1, 1),
            (
                logits_bf16.data_ptr(),
                sl_ids.data_ptr() if sl_ids is not None else 0,
                out_tok3.data_ptr(),
                out_prob.data_ptr() if out_prob is not None else 0,
                np.int32(V),
            ),
        )


def sm90_mtp_embed_norm_cat_rht128(
    embed_w: torch.Tensor,
    tok_in: torch.Tensor,
    h_in: torch.Tensor,
    w_e: torch.Tensor,
    w_h: torch.Tensor,
    signs_5120: torch.Tensor,
    cat_out: torch.Tensor,
    *,
    h_delta: torch.Tensor | None = None,
    win_nodes: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> None:
    """Fused 1-launch MTP pre-FC: embed[tok] + RMSNorm(e) + RMSNorm(h[win]+h_delta) + RHT-128 -> cat[B, 5120] bf16."""
    B = tok_in.shape[0]
    mod = _get_fa_module(embed_w.device)
    fn = mod.get_function("sm90_mtp_embed_norm_cat_rht128")
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(embed_w.device).cuda_stream)
    with stream:
        fn(
            (B, 2, 1),
            (640, 1, 1),
            (
                embed_w.data_ptr(), tok_in.data_ptr(), h_in.data_ptr(),
                h_delta.data_ptr() if h_delta is not None else 0,
                win_nodes.data_ptr() if win_nodes is not None else 0,
                w_e.data_ptr(), w_h.data_ptr(), signs_5120.data_ptr(),
                cat_out.data_ptr(), np.float32(eps),
            ),
        )


def sm90_fuse_h10_h20_rht128(
    h10: torch.Tensor,
    h20: torch.Tensor,
    signs_5120: torch.Tensor,
    cat_out: torch.Tensor,
    *,
    win_nodes: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> None:
    """Fused 1-launch EAGLE-3 3-layer feature prep: [RMSUnit(h10[win]), RMSUnit(h20[win])] + RHT-128 -> [B, 5120]."""
    B = cat_out.shape[0]
    mod = _get_fa_module(h10.device)
    fn = mod.get_function("sm90_fuse_h10_h20_rht128")
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(h10.device).cuda_stream)
    with stream:
        fn(
            (B, 2, 1),
            (640, 1, 1),
            (
                h10.data_ptr(), h20.data_ptr(),
                win_nodes.data_ptr() if win_nodes is not None else 0,
                signs_5120.data_ptr(), cat_out.data_ptr(), np.float32(eps),
            ),
        )


def sm90_argmax_shortlist_bf16(
    logits_bf16: torch.Tensor,
    sl_ids: torch.Tensor | None,
    out_tok: torch.Tensor,
) -> None:
    """Fast 1-launch GPU argmax mapped through shortlist vocab IDs (`[B, V]` bf16 -> `[B]` int32)."""
    B, V = logits_bf16.shape
    mod = _get_fa_module(logits_bf16.device)
    fn = mod.get_function("sm90_argmax_shortlist_bf16")
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(logits_bf16.device).cuda_stream)
    with stream:
        fn(
            (B, 1, 1),
            (1024, 1, 1),
            (logits_bf16.data_ptr(), sl_ids.data_ptr() if sl_ids is not None else 0, out_tok.data_ptr(), np.int32(V)),
        )


def sm90_scatter_i32_dual(
    src: torch.Tensor,
    dst_a: torch.Tensor,
    dst_b: torch.Tensor,
    plan: torch.Tensor,
) -> None:
    """1-launch scatter of N int32 entries from SRC into DST_A and/or DST_B."""
    N = plan.shape[0]
    mod = _get_fa_module(src.device)
    fn = mod.get_function("sm90_scatter_i32_dual")
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(src.device).cuda_stream)
    with stream:
        fn((1, 1, 1), (32, 1, 1), (src.data_ptr(), dst_a.data_ptr(), dst_b.data_ptr(), plan.data_ptr(), np.int32(N)))


def sm90_broadcast_h_bf16(src_1: torch.Tensor, dst_b: torch.Tensor) -> None:
    """1-launch broadcast of `[1, 2560]` bf16 hidden state to `[B, 2560]` bf16."""
    B = dst_b.shape[0]
    mod = _get_fa_module(src_1.device)
    fn = mod.get_function("sm90_broadcast_h_bf16")
    import cupy as cp

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(src_1.device).cuda_stream)
    with stream:
        fn((B, 1, 1), (640, 1, 1), (src_1.data_ptr(), dst_b.data_ptr()))


def sm90_topk4_logp_shortlist_bf16(
    logits_bf16: torch.Tensor,
    sl_ids: torch.Tensor | None,
    out_tok4: torch.Tensor,
    out_logp4: torch.Tensor,
) -> None:
    """1-launch GPU Top-4 shortlist IDs + exact log-softmax log-probs (clamped <= -1e-6 for strict tree closure)."""
    B, V = logits_bf16.shape
    mod = _get_fa_module(logits_bf16.device)
    fn = mod.get_function("sm90_topk4_logp_shortlist_bf16")
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(logits_bf16.device).cuda_stream)
    with stream:
        fn(
            (B, 1, 1),
            (1024, 1, 1),
            (
                logits_bf16.data_ptr(),
                sl_ids.data_ptr() if sl_ids is not None else 0,
                out_tok4.data_ptr(),
                out_logp4.data_ptr(),
                np.int32(V),
            ),
        )


def sm90_beam_init_step0(
    step0_tok4: torch.Tensor,
    step0_lp4: torch.Tensor,
    pool_tok: torch.Tensor,
    pool_par: torch.Tensor,
    pool_lp: torch.Tensor,
    beam_tok: torch.Tensor,
    beam_pid: torch.Tensor,
    beam_lp: torch.Tensor,
    beam_mask: torch.Tensor,
) -> None:
    mod = _get_fa_module(step0_tok4.device)
    fn = mod.get_function("sm90_beam_init_step0")
    import cupy as cp

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(step0_tok4.device).cuda_stream)
    with stream:
        fn(
            (1, 1, 1),
            (32, 1, 1),
            (
                step0_tok4.data_ptr(), step0_lp4.data_ptr(),
                pool_tok.data_ptr(), pool_par.data_ptr(), pool_lp.data_ptr(),
                beam_tok.data_ptr(), beam_pid.data_ptr(), beam_lp.data_ptr(), beam_mask.data_ptr(),
            ),
        )


def sm90_beam_expand_step(
    beam_pid: torch.Tensor,
    beam_lp: torch.Tensor,
    beam_mask: torch.Tensor,
    child_tok4: torch.Tensor,
    child_lp4: torch.Tensor,
    pool_tok: torch.Tensor,
    pool_par: torch.Tensor,
    pool_lp: torch.Tensor,
    next_tok: torch.Tensor,
    next_h_src: torch.Tensor,
    next_pid: torch.Tensor,
    next_lp: torch.Tensor,
    next_mask: torch.Tensor,
    *,
    pool_off: int,
    slot_off: int,
    do_select_next: bool,
) -> None:
    mod = _get_fa_module(beam_pid.device)
    fn = mod.get_function("sm90_beam_expand_step")
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(beam_pid.device).cuda_stream)
    with stream:
        fn(
            (1, 1, 1),
            (32, 1, 1),
            (
                beam_pid.data_ptr(), beam_lp.data_ptr(), beam_mask.data_ptr(),
                child_tok4.data_ptr(), child_lp4.data_ptr(),
                pool_tok.data_ptr(), pool_par.data_ptr(), pool_lp.data_ptr(),
                next_tok.data_ptr(), next_h_src.data_ptr(), next_pid.data_ptr(), next_lp.data_ptr(), next_mask.data_ptr(),
                np.int32(pool_off), np.int32(slot_off), np.int32(1 if do_select_next else 0),
            ),
        )


def sm90_gather_h_bf16(src: torch.Tensor, idx: torch.Tensor, dst: torch.Tensor) -> None:
    B = dst.shape[0]
    mod = _get_fa_module(src.device)
    fn = mod.get_function("sm90_gather_h_bf16")
    import cupy as cp

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(src.device).cuda_stream)
    with stream:
        fn((B, 1, 1), (640, 1, 1), (src.data_ptr(), idx.data_ptr(), dst.data_ptr()))


def sm90_build_dynamic_tree_32(
    root_tok: torch.Tensor,
    pool_tok: torch.Tensor,
    pool_par: torch.Tensor,
    pool_lp: torch.Tensor,
    draft_tok: torch.Tensor,
    path_nodes: torch.Tensor,
    path_wr_mask: torch.Tensor,
    node_anc3: torch.Tensor,
    node_depth: torch.Tensor,
    anc_mask: torch.Tensor,
    tree_children: torch.Tensor,
    *,
    n_pool: int,
) -> None:
    B_max, T_max = path_nodes.shape
    max_deg = tree_children.shape[1]
    mod = _get_fa_module(root_tok.device)
    fn = mod.get_function("sm90_build_dynamic_tree_32")
    import cupy as cp
    import numpy as np

    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(root_tok.device).cuda_stream)
    with stream:
        fn(
            (1, 1, 1),
            (128, 1, 1),
            (
                root_tok.data_ptr(), pool_tok.data_ptr(), pool_par.data_ptr(), pool_lp.data_ptr(),
                draft_tok.data_ptr(), path_nodes.data_ptr(), path_wr_mask.data_ptr(),
                node_anc3.data_ptr(), node_depth.data_ptr(), anc_mask.data_ptr(), tree_children.data_ptr(),
                np.int32(n_pool), np.int32(B_max), np.int32(T_max), np.int32(max_deg),
            ),
        )
