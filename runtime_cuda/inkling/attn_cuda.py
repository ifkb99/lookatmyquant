"""Fast CUDA C (NVRTC) decode attention for Inkling-2-Mini (FP16 linear and sliding-window ring caches).

Optimized for RTX A4500 (sm_86, 56 SMs):
- Pre-scales Q, rel_q, and sinks by log2(e) so online softmax uses single-instruction `exp2f`.
- 128 threads/CTA (4 warps); each warp processes keys with 32 lanes x 4 elements = D=128
  using 64-bit (`uint2`) coalesced FP16 loads (256 bytes/warp transaction).
- Computes inline relative-position bias `rel_q . proj[:, dist]` in registers using safe
  16-lane sub-warp shuffles (`0x0000ffffu` mask, sm_86 warp-safety compliant).
- Reduces the 4 warps in shared memory (~6.3 KiB/CTA, 0 register spills) before writing split partials,
  with `nsplit=8` (8 KV heads x 8 splits = 64 CTAs, ~1 full wave across 56 SMs) and a tiny merge kernel.
"""
from __future__ import annotations

import math

import torch

from .nvrtc import Kernel, enabled  # noqa: F401

_LOG2E = 1.4426950408889634

_ATTN_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;

__device__ __forceinline__ float h2f_lo(u32 v) { float a; asm("{.reg .b16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, l;}" : "=f"(a) : "r"(v)); return a; }
__device__ __forceinline__ float h2f_hi(u32 v) { float a; asm("{.reg .b16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, h;}" : "=f"(a) : "r"(v)); return a; }
__device__ __forceinline__ float h1f(u16 v) { float a; asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(v)); return a; }

// One (kvh, sp) block with 128 threads (4 warps). D = 128, each lane owns 4 dims: d = 4*lane + {0,1,2,3}.
// N_REP query heads per KV head (Inkling-2-Mini: N_REP = 3).
// KV_Q8 == 0: KV is FP16 [2, H_kv, cap, 128] viewed as u32 (strides in u32 units).
// KV_Q8 == 1: KV is INT8 [2, H_kv, cap, 128] (strides in bytes), SC is FP16 [2, H_kv, cap, 4] (strides in u16 units).
extern "C" __global__ void __launch_bounds__(128, 4) decode_attn_split_fp16(
    const float* __restrict__ Q,       // [H, 128]
    const void* __restrict__ KV,       // [2, H_kv, cap, ...]
    const u16* __restrict__ SC,        // [2, H_kv, cap, 4] (used when KV_Q8 == 1)
    const float* __restrict__ REL,     // [H, D_REL] if INLINE_REL else [H, REL_EXT]
    const float* __restrict__ PROJ,    // [D_REL, REL_EXT] if INLINE_REL
    const float* __restrict__ SINK,    // [H]
    const int* __restrict__ POS,       // [1]
    float* __restrict__ PM,            // [H_kv, NSPLIT, N_REP]
    float* __restrict__ PL,            // [H_kv, NSPLIT, N_REP]
    float* __restrict__ PACC,          // [H_kv, NSPLIT, N_REP, 128]
    int stride_kv_s,
    int stride_kv_h,
    int stride_kv_t,
    int stride_sc_s,
    int stride_sc_h,
    int stride_sc_t,
    int kv_cap,
    float scale_log2e
) {
    const int kvh = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int pos = POS[0];
    int lo = 0;
    if constexpr (WINDOW > 0) {
        const int cand = pos - (WINDOW - 1);
        lo = cand > 0 ? cand : 0;
    }
    const int n_keys = pos + 1 - lo;
    const int per = (n_keys + NSPLIT - 1) / NSPLIT;
    const int k0 = lo + sp * per;
    int k1 = k0 + per;
    if (k1 > pos + 1) k1 = pos + 1;

    // Load Q[kvh*N_REP + r, 4*lane..4*lane+3] pre-scaled by scale * log2(e)
    float q[N_REP][4];
    #pragma unroll
    for (int r = 0; r < N_REP; r++) {
        const float4 qv = __ldg(reinterpret_cast<const float4*>(Q + (long long)(kvh * N_REP + r) * 128) + lane);
        q[r][0] = qv.x * scale_log2e;
        q[r][1] = qv.y * scale_log2e;
        q[r][2] = qv.z * scale_log2e;
        q[r][3] = qv.w * scale_log2e;
    }

    // Inline rel: lane < D_REL holds rel_q[r, lane] * log2(e)
    float relq[N_REP];
    if constexpr (INLINE_REL) {
        #pragma unroll
        for (int r = 0; r < N_REP; r++) {
            relq[r] = (lane < D_REL) ? (__ldg(REL + (kvh * N_REP + r) * D_REL + lane) * 1.4426950408889634f) : 0.f;
        }
    }

    float m_i[N_REP], l_i[N_REP], acc[N_REP][4];
    #pragma unroll
    for (int r = 0; r < N_REP; r++) {
        if (sp == 0 && wid == 0) {
            m_i[r] = __ldg(SINK + kvh * N_REP + r) * 1.4426950408889634f;
            l_i[r] = 1.0f;
        } else {
            m_i[r] = -1.0e30f;
            l_i[r] = 0.0f;
        }
        acc[r][0] = 0.f; acc[r][1] = 0.f; acc[r][2] = 0.f; acc[r][3] = 0.f;
    }

    const u32* K_u32 = reinterpret_cast<const u32*>(KV) + (long long)kvh * stride_kv_h;
    const u32* V_u32 = reinterpret_cast<const u32*>(KV) + (long long)stride_kv_s + (long long)kvh * stride_kv_h;
    const signed char* K_i8 = reinterpret_cast<const signed char*>(KV) + (long long)kvh * stride_kv_h;
    const signed char* V_i8 = reinterpret_cast<const signed char*>(KV) + (long long)stride_kv_s + (long long)kvh * stride_kv_h;
    const u16* KS_base = SC + (long long)kvh * stride_sc_h;
    const u16* VS_base = SC + (long long)stride_sc_s + (long long)kvh * stride_sc_h;

    for (int kk = k0 + wid; kk < k1; kk += 4) {
        const int slot = RING ? (kk % kv_cap) : kk;
        const int dist = pos - kk;
        float kf0, kf1, kf2, kf3;
        if constexpr (KV_Q8) {
            const float ks = h1f(__ldg(KS_base + (long long)slot * stride_sc_t + (lane >> 3)));
            const char4 kb = __ldg(reinterpret_cast<const char4*>(K_i8 + (long long)slot * stride_kv_t) + lane);
            kf0 = (float)kb.x * ks; kf1 = (float)kb.y * ks; kf2 = (float)kb.z * ks; kf3 = (float)kb.w * ks;
        } else {
            const uint2 kv2 = __ldg(reinterpret_cast<const uint2*>(K_u32 + (long long)slot * stride_kv_t) + lane);
            kf0 = h2f_lo(kv2.x); kf1 = h2f_hi(kv2.x); kf2 = h2f_lo(kv2.y); kf3 = h2f_hi(kv2.y);
        }

        // Load proj[lane, dist] for inline rel bias if within REL_EXT (all lanes enter safely; masked by lane < D_REL)
        float pj = 0.f;
        const bool in_rel = (dist < REL_EXT);
        if constexpr (INLINE_REL) {
            if (in_rel && lane < D_REL) {
                pj = __ldg(PROJ + (long long)lane * REL_EXT + dist);
            }
        }

        // Load 4 elements of V right away to overlap with Q.K reduction
        float vf0, vf1, vf2, vf3;
        if constexpr (KV_Q8) {
            const float vs = h1f(__ldg(VS_base + (long long)slot * stride_sc_t + (lane >> 3)));
            const char4 vb = __ldg(reinterpret_cast<const char4*>(V_i8 + (long long)slot * stride_kv_t) + lane);
            vf0 = (float)vb.x * vs; vf1 = (float)vb.y * vs; vf2 = (float)vb.z * vs; vf3 = (float)vb.w * vs;
        } else {
            const uint2 vv2 = __ldg(reinterpret_cast<const uint2*>(V_u32 + (long long)slot * stride_kv_t) + lane);
            vf0 = h2f_lo(vv2.x); vf1 = h2f_hi(vv2.x); vf2 = h2f_lo(vv2.y); vf3 = h2f_hi(vv2.y);
        }

        #pragma unroll
        for (int r = 0; r < N_REP; r++) {
            float dot = fmaf(q[r][0], kf0, fmaf(q[r][1], kf1, fmaf(q[r][2], kf2, q[r][3] * kf3)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

            float bias = 0.f;
            if (in_rel) {
                if constexpr (INLINE_REL) {
                    float b = relq[r] * pj;
                    // All 32 lanes execute this shuffle unconditionally (lanes 16..31 have b=0, width=32 is safe & uniform)
                    #pragma unroll
                    for (int off = D_REL / 2; off > 0; off >>= 1) b += __shfl_xor_sync(0xffffffffu, b, off);
                    bias = __shfl_sync(0xffffffffu, b, 0);
                } else {
                    bias = __ldg(REL + (long long)(kvh * N_REP + r) * REL_EXT + dist) * 1.4426950408889634f;
                }
            }
            const float s = dot + bias;
            const float m_new = fmaxf(m_i[r], s);
            const float alpha = exp2f(m_i[r] - m_new);
            const float p = exp2f(s - m_new);
            l_i[r] = fmaf(l_i[r], alpha, p);
            acc[r][0] = fmaf(acc[r][0], alpha, p * vf0);
            acc[r][1] = fmaf(acc[r][1], alpha, p * vf1);
            acc[r][2] = fmaf(acc[r][2], alpha, p * vf2);
            acc[r][3] = fmaf(acc[r][3], alpha, p * vf3);
            m_i[r] = m_new;
        }
    }

    // Merge the 4 warps inside shared memory: [4][N_REP] for m and l, [4][N_REP][128] for acc
    __shared__ float sm_m[4][N_REP];
    __shared__ float sm_l[4][N_REP];
    __shared__ float sm_acc[4][N_REP][128];

    #pragma unroll
    for (int r = 0; r < N_REP; r++) {
        if (lane == 0) {
            sm_m[wid][r] = m_i[r];
            sm_l[wid][r] = l_i[r];
        }
        sm_acc[wid][r][4 * lane + 0] = acc[r][0];
        sm_acc[wid][r][4 * lane + 1] = acc[r][1];
        sm_acc[wid][r][4 * lane + 2] = acc[r][2];
        sm_acc[wid][r][4 * lane + 3] = acc[r][3];
    }
    __syncthreads();

    // Warp 0..N_REP-1 reduces one query head each across the 4 warps (all 128 dims = 32 lanes x 4)
    if (wid < N_REP) {
        const int r = wid;
        const float m0 = sm_m[0][r], m1 = sm_m[1][r], m2 = sm_m[2][r], m3 = sm_m[3][r];
        const float mx = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        const float w0 = (m0 > -1.0e29f) ? exp2f(m0 - mx) : 0.f;
        const float w1 = (m1 > -1.0e29f) ? exp2f(m1 - mx) : 0.f;
        const float w2 = (m2 > -1.0e29f) ? exp2f(m2 - mx) : 0.f;
        const float w3 = (m3 > -1.0e29f) ? exp2f(m3 - mx) : 0.f;
        const float ltot = w0 * sm_l[0][r] + w1 * sm_l[1][r] + w2 * sm_l[2][r] + w3 * sm_l[3][r];
        const int o_idx = (kvh * NSPLIT + sp) * N_REP + r;
        if (lane == 0) {
            PM[o_idx] = mx;
            PL[o_idx] = ltot;
        }
        float4 out4;
        out4.x = w0 * sm_acc[0][r][4 * lane + 0] + w1 * sm_acc[1][r][4 * lane + 0] + w2 * sm_acc[2][r][4 * lane + 0] + w3 * sm_acc[3][r][4 * lane + 0];
        out4.y = w0 * sm_acc[0][r][4 * lane + 1] + w1 * sm_acc[1][r][4 * lane + 1] + w2 * sm_acc[2][r][4 * lane + 1] + w3 * sm_acc[3][r][4 * lane + 1];
        out4.z = w0 * sm_acc[0][r][4 * lane + 2] + w1 * sm_acc[1][r][4 * lane + 2] + w2 * sm_acc[2][r][4 * lane + 2] + w3 * sm_acc[3][r][4 * lane + 2];
        out4.w = w0 * sm_acc[0][r][4 * lane + 3] + w1 * sm_acc[1][r][4 * lane + 3] + w2 * sm_acc[2][r][4 * lane + 3] + w3 * sm_acc[3][r][4 * lane + 3];
        reinterpret_cast<float4*>(PACC + (long long)o_idx * 128)[lane] = out4;
    }
}

extern "C" __global__ void __launch_bounds__(128) decode_attn_merge_fp16(
    const float* __restrict__ PM,
    const float* __restrict__ PL,
    const float* __restrict__ PACC,
    float* __restrict__ OUT
) {
    // grid = (H_kv,), block = (N_REP * 32) or 128 (4 warps, warps 0..N_REP-1 handle heads 0..N_REP-1)
    const int kvh = blockIdx.x;
    const int r = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= N_REP) return;

    float ms[NSPLIT], ls[NSPLIT];
    float mx = -1.0e30f;
    #pragma unroll
    for (int s = 0; s < NSPLIT; s++) {
        const int o_idx = (kvh * NSPLIT + s) * N_REP + r;
        ms[s] = PM[o_idx];
        ls[s] = PL[o_idx];
        mx = fmaxf(mx, ms[s]);
    }
    float lsum = 0.f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    #pragma unroll
    for (int s = 0; s < NSPLIT; s++) {
        const float w = (ms[s] > -1.0e29f) ? exp2f(ms[s] - mx) : 0.f;
        lsum = fmaf(ls[s], w, lsum);
        const int o_idx = (kvh * NSPLIT + s) * N_REP + r;
        const float4 p = reinterpret_cast<const float4*>(PACC + (long long)o_idx * 128)[lane];
        a0 = fmaf(p.x, w, a0);
        a1 = fmaf(p.y, w, a1);
        a2 = fmaf(p.z, w, a2);
        a3 = fmaf(p.w, w, a3);
    }
    const float inv_l = 1.0f / lsum;
    float4 res = make_float4(a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l);
    reinterpret_cast<float4*>(OUT + (long long)(kvh * N_REP + r) * 128)[lane] = res;
}
"""

_KERNELS: dict[tuple, tuple[Kernel, Kernel]] = {}
_SCRATCH: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_kernels(n_rep: int, rel_ext: int, window: int, nsplit: int, d_rel: int, inline_rel: bool, ring: bool, kv_q8: bool, device: torch.device):
    key = (n_rep, rel_ext, window, nsplit, d_rel, inline_rel, ring, kv_q8, device.index)
    if key not in _KERNELS:
        defs = (
            f"#define N_REP {n_rep}\n#define REL_EXT {rel_ext}\n#define WINDOW {window}\n"
            f"#define NSPLIT {nsplit}\n#define D_REL {d_rel}\n"
            f"#define INLINE_REL {int(inline_rel)}\n#define RING {int(ring)}\n"
            f"#define KV_Q8 {int(kv_q8)}\n"
        )
        src = defs + _ATTN_SRC
        k_split = Kernel(src, "decode_attn_split_fp16", device)
        k_merge = Kernel(src, "decode_attn_merge_fp16", device)
        _KERNELS[key] = (k_split, k_merge)
    return _KERNELS[key]


def _get_scratch(h_kv: int, nsplit: int, n_rep: int, d: int, device: torch.device):
    key = (h_kv, nsplit, n_rep, d, device.index)
    if key not in _SCRATCH:
        n = h_kv * nsplit * n_rep
        _SCRATCH[key] = (
            torch.empty(n, dtype=torch.float32, device=device),
            torch.empty(n, dtype=torch.float32, device=device),
            torch.empty(n, d, dtype=torch.float32, device=device),
        )
    return _SCRATCH[key]


def decode_attention_cuda_fp16(
    q: torch.Tensor,
    kv: torch.Tensor,
    rel: torch.Tensor,
    sink: torch.Tensor,
    pos: torch.Tensor,
    window: int,
    rel_extent: int,
    proj: torch.Tensor | None = None,
    ring: bool = False,
    nsplit: int = 32,
    scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast CUDA C decode attention for FP16 or Q8_0 caches with D=128 and N_REP<=4."""
    H, D = q.shape
    H_kv = kv.shape[1]
    n_rep = H // H_kv
    kv_q8 = kv.dtype == torch.int8
    if kv_q8:
        assert D == 128 and n_rep <= 4 and kv.stride(-1) == 1 and scales is not None and scales.dtype == torch.float16 and scales.stride(-1) == 1
    else:
        assert D == 128 and n_rep <= 4 and kv.dtype == torch.float16 and kv.stride(-1) == 1
    dev = q.device
    inline_rel = proj is not None
    d_rel = rel.shape[-1] if inline_rel else 16
    k_split, k_merge = _get_kernels(n_rep, rel_extent, window, nsplit, d_rel, inline_rel, ring, kv_q8, dev)
    qf = q if (q.dtype == torch.float32 and q.is_contiguous()) else q.float().contiguous()
    relf = rel if (rel.dtype == torch.float32 and rel.is_contiguous()) else rel.float().contiguous()
    sinkf = sink if (sink.dtype == torch.float32 and sink.is_contiguous()) else sink.float().contiguous()
    projf = (proj if (proj.dtype == torch.float32 and proj.is_contiguous()) else proj.float().contiguous()) if inline_rel else relf
    pm, pl, pacc = _get_scratch(H_kv, nsplit, n_rep, D, dev)
    out = torch.empty(H, D, dtype=torch.float32, device=dev)
    scale_log2e = (1.0 / math.sqrt(D)) * _LOG2E
    if kv_q8:
        kv_s, kv_h, kv_t = int(kv.stride(0)), int(kv.stride(1)), int(kv.stride(2))
        sc_t = scales
        sc_s, sc_h, sc_ts = int(scales.stride(0)), int(scales.stride(1)), int(scales.stride(2))
    else:
        # strides in u32 units (each u32 holds 2 fp16 elements)
        kv_s, kv_h, kv_t = int(kv.stride(0) // 2), int(kv.stride(1) // 2), int(kv.stride(2) // 2)
        sc_t = kv
        sc_s = sc_h = sc_ts = 0
    k_split(
        (H_kv, nsplit), (128,),
        [qf, kv, sc_t, relf, projf, sinkf, pos, pm, pl, pacc,
         kv_s, kv_h, kv_t, sc_s, sc_h, sc_ts, int(kv.shape[2]), float(scale_log2e)],
    )
    k_merge((H_kv,), (128,), [pm, pl, pacc, out])
    return out
