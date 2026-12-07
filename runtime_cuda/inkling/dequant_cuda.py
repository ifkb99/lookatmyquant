"""Fast CUDA C (NVRTC) dequantization kernels for prefill (trellis, NVFP4, Lloyd-Max).

Stages the 4-8 KiB lookup table in shared memory once per CTA, reads packed codewords coalesced
per chunk (avoiding per-column redundant loads), extracts 12-bit trellis states with single-instruction
funnel shifts (`__funnelshift_r`), and writes contiguous `float16` (bit-exact for trellis LUTs and
NVFP4 `e2m1 * e4m3` products!) or `float32` tiles with 128-bit vectorized stores.

Combined with split-FP16 -> FP32 Tensor Core cuBLAS (`cat([xh, xl]) @ Q.T`, reading `Q` from HBM
only once), this achieves ~3e-6 relative error (matching FP32 IEEE) at 3-5x the speed of Triton's
per-column `_packed_mm_kernel` on RTX A4500 (`sm_86`).
"""
from __future__ import annotations

import torch

from .formats import FMT_PARAMS, nvfp4_tables
from .moe_cuda import _TAB_TYPE, _spec
from .nvrtc import Kernel, enabled  # noqa: F401

THREADS = 256

_TRELLIS_DEQ_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

__device__ __forceinline__ u32 extract12(const u32* w, int bit) {
    const int wi = bit >> 5;
    const int off = bit & 31;
    return (__funnelshift_r(w[wi], w[wi + 1], off)) & 4095u;
}

extern "C" __global__ void __launch_bounds__(256, 4) dequant_trellis_f16(
    const u32* __restrict__ codes,
    const TAB_T* __restrict__ tab,
    const int* __restrict__ eids,
    u16* __restrict__ out,
    int ntab16, int m, int n, int wpr, int n_exp
) {
    extern __shared__ __align__(16) unsigned char smem[];
    TAB_T* s_tab = reinterpret_cast<TAB_T*>(smem);
    for (int i = threadIdx.x; i < ntab16; i += 256) {
        reinterpret_cast<uint4*>(s_tab)[i] = __ldg(reinterpret_cast<const uint4*>(tab) + i);
    }
    __syncthreads();

    const int nch = n / CH;
    const int slot = blockIdx.y;
    const long long e = (eids != nullptr) ? (long long)eids[slot] : (long long)slot;
    // Grid-x covers (rows * nch) chunks; each thread processes 1 chunk of CH weights for 1 row
    const long long total_chunks = (long long)m * nch;
    const long long idx_flat = (long long)blockIdx.x * 256 + threadIdx.x;
    if (idx_flat >= total_chunks) return;

    const int row = (int)(idx_flat / nch);
    const int c = (int)(idx_flat - (long long)row * nch);
    const int wb = (n - CH * (c + 1)) * KBITS / 32;
    const u32* p = codes + (e * m + row) * wpr + wb;
    u32 w[NW + 1];
    #pragma unroll
    for (int i = 0; i < NW; i++) w[i] = (wb + i < wpr) ? __ldg(p + i) : 0u;
    w[NW] = 0u;

    u16* dst = out + ((long long)slot * m + row) * n + c * CH;
    // Write CH fp16 values in 16-byte (8 x fp16 = uint4) vectorized chunks
    if constexpr (G == 4) {
        // CH = 16 -> 4 groups of 4 fp16 (u64) -> 2 x uint4 stores
        u64 vals[CH / 4];
        #pragma unroll
        for (int gi = 0; gi < CH / 4; gi++) {
            const u32 st = extract12(w, (CH - (gi + 1) * 4) * KBITS);
            const u32 idx = HASH_M ? (st * HASH_M) >> (32 - LOGK) : st;
            vals[gi] = s_tab[idx];
        }
        #pragma unroll
        for (int s = 0; s < CH / 8; s++) {
            uint4 v;
            v.x = (u32)vals[2 * s];
            v.y = (u32)(vals[2 * s] >> 32);
            v.z = (u32)vals[2 * s + 1];
            v.w = (u32)(vals[2 * s + 1] >> 32);
            reinterpret_cast<uint4*>(dst)[s] = v;
        }
    } else if constexpr (G == 2) {
        // CH = 32 -> 16 groups of 2 fp16 (u32) -> 4 x uint4 stores
        #pragma unroll
        for (int s = 0; s < CH / 8; s++) {
            u32 g0, g1, g2, g3;
            {
                const int gi = 4 * s;
                const u32 st = extract12(w, (CH - (gi + 1) * 2) * KBITS);
                g0 = s_tab[HASH_M ? (st * HASH_M) >> (32 - LOGK) : st];
            }
            {
                const int gi = 4 * s + 1;
                const u32 st = extract12(w, (CH - (gi + 1) * 2) * KBITS);
                g1 = s_tab[HASH_M ? (st * HASH_M) >> (32 - LOGK) : st];
            }
            {
                const int gi = 4 * s + 2;
                const u32 st = extract12(w, (CH - (gi + 1) * 2) * KBITS);
                g2 = s_tab[HASH_M ? (st * HASH_M) >> (32 - LOGK) : st];
            }
            {
                const int gi = 4 * s + 3;
                const u32 st = extract12(w, (CH - (gi + 1) * 2) * KBITS);
                g3 = s_tab[HASH_M ? (st * HASH_M) >> (32 - LOGK) : st];
            }
            reinterpret_cast<uint4*>(dst)[s] = make_uint4(g0, g1, g2, g3);
        }
    } else {
        // G == 1: CH = 8, 16, or 32 -> CH/8 x uint4 stores
        #pragma unroll
        for (int s = 0; s < CH / 8; s++) {
            u16 v[8];
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                const int gi = 8 * s + q;
                const u32 st = extract12(w, (CH - (gi + 1)) * KBITS);
                const u32 idx = HASH_M ? (st * HASH_M) >> (32 - LOGK) : st;
                v[q] = s_tab[idx];
            }
            uint4 u;
            u.x = (u32)v[0] | ((u32)v[1] << 16);
            u.y = (u32)v[2] | ((u32)v[3] << 16);
            u.z = (u32)v[4] | ((u32)v[5] << 16);
            u.w = (u32)v[6] | ((u32)v[7] << 16);
            reinterpret_cast<uint4*>(dst)[s] = u;
        }
    }
}
"""

_NVFP4_DEQ_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;

__device__ __forceinline__ u16 f2h(float a) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(a));
    return h;
}

extern "C" __global__ void __launch_bounds__(256, 4) dequant_nvfp4_f16(
    const u32* __restrict__ codes,
    const unsigned char* __restrict__ bscale,
    const float* __restrict__ e2m1,
    const float* __restrict__ e4m3,
    const int* __restrict__ eids,
    u16* __restrict__ out,
    int m, int n
) {
    __shared__ float s_e2m1[16];
    __shared__ float s_e4m3[256];
    if (threadIdx.x < 16) s_e2m1[threadIdx.x] = e2m1[threadIdx.x];
    s_e4m3[threadIdx.x] = e4m3[threadIdx.x];
    __syncthreads();

    const int nch = n / 16;
    const int wpr = n / 8;
    const int slot = blockIdx.y;
    const long long e = (eids != nullptr) ? (long long)eids[slot] : (long long)slot;
    const long long total_chunks = (long long)m * nch;
    const long long idx_flat = (long long)blockIdx.x * 256 + threadIdx.x;
    if (idx_flat >= total_chunks) return;

    const int row = (int)(idx_flat / nch);
    const int c = (int)(idx_flat - (long long)row * nch);
    const long long erow = e * m + row;
    const uint2 w = __ldg(reinterpret_cast<const uint2*>(codes + erow * wpr) + c);
    const float bs = s_e4m3[__ldg(bscale + erow * nch + c)];

    u16* dst = out + ((long long)slot * m + row) * n + c * 16;
    u16 h[16];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        h[j] = f2h(s_e2m1[(w.x >> (4 * j)) & 15u] * bs);
        h[8 + j] = f2h(s_e2m1[(w.y >> (4 * j)) & 15u] * bs);
    }
    uint4 u0, u1;
    u0.x = (u32)h[0] | ((u32)h[1] << 16);
    u0.y = (u32)h[2] | ((u32)h[3] << 16);
    u0.z = (u32)h[4] | ((u32)h[5] << 16);
    u0.w = (u32)h[6] | ((u32)h[7] << 16);
    u1.x = (u32)h[8] | ((u32)h[9] << 16);
    u1.y = (u32)h[10] | ((u32)h[11] << 16);
    u1.z = (u32)h[12] | ((u32)h[13] << 16);
    u1.w = (u32)h[14] | ((u32)h[15] << 16);
    reinterpret_cast<uint4*>(dst)[0] = u0;
    reinterpret_cast<uint4*>(dst)[1] = u1;
}
"""

_LM_DEQ_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;

__device__ __forceinline__ float h1f(u16 v) {
    float a;
    asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(v));
    return a;
}

extern "C" __global__ void __launch_bounds__(256, 4) dequant_lm_f32(
    const u32* __restrict__ codes,
    const u16* __restrict__ scales,
    const float* __restrict__ levels,
    float* __restrict__ out,
    int m, int n
) {
    __shared__ float s_lev[1 << KBITS];
    if (threadIdx.x < (1 << KBITS)) s_lev[threadIdx.x] = levels[threadIdx.x];
    __syncthreads();

    const int nch = n / CH;
    const long long total_chunks = (long long)m * nch;
    const long long idx_flat = (long long)blockIdx.x * 256 + threadIdx.x;
    if (idx_flat >= total_chunks) return;

    const int row = (int)(idx_flat / nch);
    const int c = (int)(idx_flat - (long long)row * nch);
    const float sc = h1f(__ldg(scales + row));
    const int wpr = n * KBITS / 32;
    const int wb = c * (CH * KBITS / 32);
    const u32* p = codes + (long long)row * wpr + wb;
    float* dst = out + (long long)row * n + c * CH;

    if constexpr (KBITS == 8) {
        // CH = 4 -> 1 u32 word -> 1 float4 store
        const u32 w = __ldg(p);
        float4 v;
        v.x = s_lev[w & 255u] * sc;
        v.y = s_lev[(w >> 8) & 255u] * sc;
        v.z = s_lev[(w >> 16) & 255u] * sc;
        v.w = s_lev[(w >> 24) & 255u] * sc;
        reinterpret_cast<float4*>(dst)[0] = v;
    } else {
        // KBITS == 6: CH = 16 -> 3 u32 words -> 4 float4 stores
        const u32 w0 = __ldg(p);
        const u32 w1 = __ldg(p + 1);
        const u32 w2 = __ldg(p + 2);
        const u32 ws[4] = {w0, w1, w2, 0u};
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            float f[4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                const int bit = (4 * s + q) * 6;
                const int wi = bit >> 5;
                const int off = bit & 31;
                const u32 idx = (__funnelshift_r(ws[wi], ws[wi + 1], off)) & 63u;
                f[q] = s_lev[idx] * sc;
            }
            reinterpret_cast<float4*>(dst)[s] = make_float4(f[0], f[1], f[2], f[3]);
        }
    }
}

__device__ __forceinline__ u16 f2h_lm(float a) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(a));
    return h;
}

extern "C" __global__ void __launch_bounds__(256, 4) dequant_lm_f16(
    const u32* __restrict__ codes,
    const float* __restrict__ levels,
    u16* __restrict__ out,
    int m, int n
) {
    __shared__ u16 s_lev[1 << KBITS];
    if (threadIdx.x < (1 << KBITS)) s_lev[threadIdx.x] = f2h_lm(levels[threadIdx.x]);
    __syncthreads();

    const int nch = n / CH;
    const long long total_chunks = (long long)m * nch;
    const long long idx_flat = (long long)blockIdx.x * 256 + threadIdx.x;
    if (idx_flat >= total_chunks) return;

    const int row = (int)(idx_flat / nch);
    const int c = (int)(idx_flat - (long long)row * nch);
    const int wpr = n * KBITS / 32;
    const int wb = c * (CH * KBITS / 32);
    const u32* p = codes + (long long)row * wpr + wb;
    u16* dst = out + (long long)row * n + c * CH;

    if constexpr (KBITS == 8) {
        const u32 w = __ldg(p);
        uint2 u;
        u.x = (u32)s_lev[w & 255u] | ((u32)s_lev[(w >> 8) & 255u] << 16);
        u.y = (u32)s_lev[(w >> 16) & 255u] | ((u32)s_lev[(w >> 24) & 255u] << 16);
        reinterpret_cast<uint2*>(dst)[0] = u;
    } else {
        const u32 w0 = __ldg(p);
        const u32 w1 = __ldg(p + 1);
        const u32 w2 = __ldg(p + 2);
        const u32 ws[4] = {w0, w1, w2, 0u};
        #pragma unroll
        for (int s = 0; s < 2; s++) {
            u16 v[8];
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                const int bit = (8 * s + q) * 6;
                const int wi = bit >> 5;
                const int off = bit & 31;
                v[q] = s_lev[(__funnelshift_r(ws[wi], ws[wi + 1], off)) & 63u];
            }
            uint4 u;
            u.x = (u32)v[0] | ((u32)v[1] << 16);
            u.y = (u32)v[2] | ((u32)v[3] << 16);
            u.z = (u32)v[4] | ((u32)v[5] << 16);
            u.w = (u32)v[6] | ((u32)v[7] << 16);
            reinterpret_cast<uint4*>(dst)[s] = u;
        }
    }
}
"""

_GATHER_QUANT_F16_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;

__device__ __forceinline__ u32 f2h2(float a, float b) {
    u16 ha, hb;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(ha) : "f"(a));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hb) : "f"(b));
    return (u32)ha | ((u32)hb << 16);
}

extern "C" __global__ void __launch_bounds__(128, 4) gather_quant_f16(
    const float* __restrict__ xin,
    const int* __restrict__ p_chunk,
    u16* __restrict__ xh_out,
    float* __restrict__ tok_scale_out,
    int n_rows, int n, int x_div, float nv_div
) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int p = __ldg(p_chunk + row);
    const int src_row = (x_div > 1) ? (p / x_div) : p;
    const float4* src4 = reinterpret_cast<const float4*>(xin + (long long)src_row * n);
    const int n4 = n >> 2;

    float mx = 0.0f;
    for (int i = threadIdx.x; i < n4; i += 128) {
        float4 v = __ldg(src4 + i);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }
    __shared__ float smx[4];
    const int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) smx[wid] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m_all = fmaxf(fmaxf(smx[0], smx[1]), fmaxf(smx[2], smx[3]));
        float sc = fmaxf(m_all * nv_div, 1e-12f);
        smx[0] = sc;
        tok_scale_out[row] = sc;
    }
    __syncthreads();
    const float inv_sc = 1.0f / smx[0];

    uint2* dst4 = reinterpret_cast<uint2*>(xh_out + (long long)row * n);
    for (int i = threadIdx.x; i < n4; i += 128) {
        float4 v = __ldg(src4 + i);
        uint2 u;
        u.x = f2h2(v.x * inv_sc, v.y * inv_sc);
        u.y = f2h2(v.z * inv_sc, v.w * inv_sc);
        dst4[i] = u;
    }
}
"""

_SCATTER_SCALE_F16_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;

__device__ __forceinline__ float h2f_lo(u32 v) { float a; asm("{.reg .b16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, l;}" : "=f"(a) : "r"(v)); return a; }
__device__ __forceinline__ float h2f_hi(u32 v) { float a; asm("{.reg .b16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, h;}" : "=f"(a) : "r"(v)); return a; }

extern "C" __global__ void __launch_bounds__(256, 4) scatter_scale_f16_to_f32(
    const u16* __restrict__ y_f16,
    const float* __restrict__ tok_scale,
    const void* __restrict__ scales_ptr,
    const int* __restrict__ loc_c,
    const int* __restrict__ p_chunk,
    float* __restrict__ out,
    int n_rows, int m, int scale_mode
) {
    // scale_mode: 0 = scalar f32 outer[loc], 1 = per-col f16 scales[loc, col], 2 = per-col f32 scales[loc, col]
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const float ts = __ldg(tok_scale + row);
    const int loc = __ldg(loc_c + row);
    const int dst_row = __ldg(p_chunk + row);
    const int m4 = m >> 2;
    const uint2* y4 = reinterpret_cast<const uint2*>(y_f16 + (long long)row * m);
    float4* dst4 = reinterpret_cast<float4*>(out + (long long)dst_row * m);

    if (scale_mode == 0) {
        const float s = ts * __ldg(reinterpret_cast<const float*>(scales_ptr) + loc);
        for (int i = threadIdx.x; i < m4; i += 256) {
            uint2 u = __ldg(y4 + i);
            dst4[i] = make_float4(h2f_lo(u.x) * s, h2f_hi(u.x) * s, h2f_lo(u.y) * s, h2f_hi(u.y) * s);
        }
    } else if (scale_mode == 1) {
        const uint2* sc4 = reinterpret_cast<const uint2*>(
            reinterpret_cast<const u16*>(scales_ptr) + (long long)loc * m
        );
        for (int i = threadIdx.x; i < m4; i += 256) {
            uint2 u = __ldg(y4 + i);
            uint2 su = __ldg(sc4 + i);
            dst4[i] = make_float4(
                h2f_lo(u.x) * ts * h2f_lo(su.x), h2f_hi(u.x) * ts * h2f_hi(su.x),
                h2f_lo(u.y) * ts * h2f_lo(su.y), h2f_hi(u.y) * ts * h2f_hi(su.y)
            );
        }
    } else {
        const float4* sc4 = reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(scales_ptr) + (long long)loc * m
        );
        for (int i = threadIdx.x; i < m4; i += 256) {
            uint2 u = __ldg(y4 + i);
            float4 sv = __ldg(sc4 + i);
            dst4[i] = make_float4(
                h2f_lo(u.x) * ts * sv.x, h2f_hi(u.x) * ts * sv.y,
                h2f_lo(u.y) * ts * sv.z, h2f_hi(u.y) * ts * sv.w
            );
        }
    }
}
"""

_TRELLIS_KERNELS: dict[tuple, tuple[Kernel, int, int]] = {}
_NVFP4_KERNELS: dict[int, Kernel] = {}
_LM_KERNELS: dict[tuple[int, int], Kernel] = {}
_LM_F16_KERNELS: dict[tuple[int, int], Kernel] = {}
_GATHER_QUANT_KERNELS: dict[int, Kernel] = {}
_SCATTER_SCALE_KERNELS: dict[int, Kernel] = {}


def _gather_quant_kernel(device: torch.device) -> Kernel:
    if device.index not in _GATHER_QUANT_KERNELS:
        _GATHER_QUANT_KERNELS[device.index] = Kernel(_GATHER_QUANT_F16_SRC, "gather_quant_f16", device)
    return _GATHER_QUANT_KERNELS[device.index]


def _scatter_scale_kernel(device: torch.device) -> Kernel:
    if device.index not in _SCATTER_SCALE_KERNELS:
        _SCATTER_SCALE_KERNELS[device.index] = Kernel(_SCATTER_SCALE_F16_SRC, "scatter_scale_f16_to_f32", device)
    return _SCATTER_SCALE_KERNELS[device.index]


def _trellis_kernel(fmt: str, device: torch.device, tab_bytes: int):
    key = (fmt, device.index)
    if key not in _TRELLIS_KERNELS:
        k, g, K, hm = FMT_PARAMS[fmt]
        CH = {1: 32, 2: 16, 3: 32, 4: 8}[k]
        span = CH * k - k * g + 12
        nw = (span + 31) // 32
        tt = _TAB_TYPE[g]
        defs = (
            f"#define KBITS {k}\n#define G {g}\n#define LOGK {K.bit_length() - 1}\n"
            f"#define HASH_M {hm}u\n#define CH {CH}\n#define NW {nw}\n#define TAB_T {tt}\n"
        )
        kern = Kernel(defs + _TRELLIS_DEQ_SRC, "dequant_trellis_f16", device, smem=tab_bytes)
        _TRELLIS_KERNELS[key] = (kern, CH, tab_bytes)
    return _TRELLIS_KERNELS[key]


def _nvfp4_kernel(device: torch.device) -> Kernel:
    key = device.index
    if key not in _NVFP4_KERNELS:
        _NVFP4_KERNELS[key] = Kernel(_NVFP4_DEQ_SRC, "dequant_nvfp4_f16", device)
    return _NVFP4_KERNELS[key]


def _lm_kernel(k: int, device: torch.device) -> Kernel:
    key = (k, device.index)
    if key not in _LM_KERNELS:
        CH = 16 if k == 6 else 4
        defs = f"#define KBITS {k}\n#define CH {CH}\n"
        _LM_KERNELS[key] = Kernel(defs + _LM_DEQ_SRC, "dequant_lm_f32", device)
    return _LM_KERNELS[key]


def dequant_trellis_f16(
    codes: torch.Tensor,
    lut: torch.Tensor,
    fmt: str,
    m: int,
    n: int,
    expert_ids: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize unscaled trellis matrices to exact `float16` `[K, m, n]` (or `[m, n]` when `expert_ids is None` and 2D)."""
    k, g, logk, hm, CH, nw, table = _spec(fmt, lut)
    assert n % CH == 0 and (n * k) % 32 == 0, (fmt, n)
    tab_bytes = table.numel() * table.element_size()
    assert tab_bytes % 16 == 0 and table.data_ptr() % 16 == 0
    kern, _, smem = _trellis_kernel(fmt, codes.device, tab_bytes)
    n_exp = int(expert_ids.numel()) if expert_ids is not None else (1 if codes.dim() == 2 else codes.shape[0])
    eids = expert_ids.to(torch.int32).contiguous() if expert_ids is not None else None
    y = out if out is not None else torch.empty(n_exp, m, n, dtype=torch.float16, device=codes.device)
    nch = n // CH
    wpr = (n * k) // 32
    blocks_x = (m * nch + THREADS - 1) // THREADS
    kern((blocks_x, n_exp), (THREADS,), [codes, table, eids, y, tab_bytes // 16, m, n, wpr, n_exp], smem=smem)
    return y


def dequant_nvfp4_f16(
    codes: torch.Tensor,
    block_scales: torch.Tensor,
    m: int,
    n: int,
    expert_ids: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize NVFP4 `e2m1 * e4m3` (without outer scale) to exact `float16` `[K, m, n]`."""
    assert n % 16 == 0, n
    kern = _nvfp4_kernel(codes.device)
    e2m1, e4m3 = nvfp4_tables(codes.device)
    n_exp = int(expert_ids.numel()) if expert_ids is not None else (1 if codes.dim() == 2 else codes.shape[0])
    eids = expert_ids.to(torch.int32).contiguous() if expert_ids is not None else None
    y = out if out is not None else torch.empty(n_exp, m, n, dtype=torch.float16, device=codes.device)
    nch = n // 16
    blocks_x = (m * nch + THREADS - 1) // THREADS
    kern((blocks_x, n_exp), (THREADS,), [codes.contiguous(), block_scales.contiguous(), e2m1, e4m3, eids, y, m, n])
    return y


def dequant_lm_f32(
    codes: torch.Tensor,
    scales: torch.Tensor,
    levels: torch.Tensor,
    m: int,
    n: int,
    k: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize a single Lloyd-Max (`lm6`/`lm8`) matrix with row scales applied to `float32` `[m, n]`."""
    CH = 16 if k == 6 else 4
    assert n % CH == 0, (k, n)
    kern = _lm_kernel(k, codes.device)
    y = out if out is not None else torch.empty(m, n, dtype=torch.float32, device=codes.device)
    nch = n // CH
    blocks_x = (m * nch + THREADS - 1) // THREADS
    cw = codes.view(torch.int32) if codes.dtype == torch.uint8 else codes
    kern((blocks_x,), (THREADS,), [cw, scales.reshape(-1), levels.float().contiguous().reshape(-1), y, m, n])
    return y


def fast_fp16_mm(x: torch.Tensor, w_f16: torch.Tensor, row_scale: torch.Tensor | None = None, out: torch.Tensor | None = None) -> torch.Tensor:
    """Single-pass per-token amax-scaled FP16 -> FP32 Tensor Core cuBLAS matmul (`~2x` fewer FLOPs than split_fp16_mm).

    Per-token `amax` pre-scaling prevents FP16 overflow for arbitrary activations while keeping 11-bit mantissa precision
    and exact FP32 accumulation (`~2e-4` relative error, negligible vs 3-4 bit weight quantization error).
    """
    xf = x if x.dtype == torch.float32 else x.float()
    tok_scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    xh = (xf / tok_scale).half()
    y = torch.mm(xh, w_f16.T, out_dtype=torch.float32)
    y.mul_(tok_scale)
    if row_scale is not None:
        if row_scale.dim() == 0:
            y.mul_(row_scale.float())
        else:
            y.mul_(row_scale.float().reshape(1, -1))
    if out is not None:
        out.copy_(y)
        return out
    return y


def split_fp16_mm(x: torch.Tensor, w_f16: torch.Tensor, row_scale: torch.Tensor | None = None, out: torch.Tensor | None = None) -> torch.Tensor:
    """Exact `x @ w_f16.T * row_scale` via single-read concatenated split-FP16 -> FP32 Tensor Core cuBLAS.

    `x`: `[T, n]` float32, `w_f16`: `[m, n]` float16, `row_scale`: `[m]` (or scalar) float16/float32.
    Reads `w_f16` from HBM once while keeping ~3e-6 relative error (matches FP32 IEEE).
    """
    T = x.shape[0]
    xf = x if x.dtype == torch.float32 else x.float()
    xh = xf.half()
    xl = (xf - xh.float()).half()
    x2 = torch.cat((xh, xl), dim=0)
    y2 = torch.mm(x2, w_f16.T, out_dtype=torch.float32)
    y = y2[:T] + y2[T:]
    if row_scale is not None:
        if row_scale.dim() == 0:
            y.mul_(row_scale.float())
        else:
            y.mul_(row_scale.float().reshape(1, -1))
    if out is not None:
        out.copy_(y)
        return out
    return y


def _lm_f16_kernel(k: int, device: torch.device) -> Kernel:
    key = (k, device.index)
    if key not in _LM_F16_KERNELS:
        CH = 16 if k == 6 else 4
        defs = f"#define KBITS {k}\n#define CH {CH}\n"
        _LM_F16_KERNELS[key] = Kernel(defs + _LM_DEQ_SRC, "dequant_lm_f16", device)
    return _LM_F16_KERNELS[key]


def dequant_lm_f16(
    codes: torch.Tensor,
    levels: torch.Tensor,
    m: int,
    n: int,
    k: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize an unscaled Lloyd-Max (`lm6`/`lm8`) matrix to `float16` `[m, n]` (row scales applied after matmul)."""
    CH = 16 if k == 6 else 4
    assert n % CH == 0, (k, n)
    kern = _lm_f16_kernel(k, codes.device)
    y = out if out is not None else torch.empty(m, n, dtype=torch.float16, device=codes.device)
    nch = n // CH
    blocks_x = (m * nch + THREADS - 1) // THREADS
    cw = codes.view(torch.int32) if codes.dtype == torch.uint8 else codes
    kern((blocks_x,), (THREADS,), [cw, levels.float().contiguous().reshape(-1), y, m, n])
    return y


def moe_grouped_mm_cuda(
    xin: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    fmt: str,
    m: int,
    n: int,
    pairs: torch.Tensor,
    loc_p: torch.Tensor,
    n_local: int,
    x_div: int,
    out: torch.Tensor,
    *,
    lut: torch.Tensor | None = None,
    outer: torch.Tensor | None = None,
    chunk: int = 32,
) -> None:
    """Chunked CUDA C dequant-to-FP16 + fused gather/quant + native `torch._grouped_mm` + fused scatter/scale.

    Dequantizes up to `chunk` active experts at a time at ~550 GB/s (~170 MB transient VRAM for 32 gu experts),
    executes all experts in the chunk in a SINGLE `torch._grouped_mm` launch, and uses fused NVRTC CUDA C
    epilogue/prologue kernels so zero intermediate `[P, m]` FP32 tensors or `[P, m]` scale expansions are
    ever materialized in HBM.
    """
    order = torch.argsort(loc_p)
    sorted_loc = loc_p[order]
    sorted_pairs = pairs[order]
    counts = torch.bincount(sorted_loc, minlength=n_local)
    active = torch.nonzero(counts > 0).squeeze(1)
    n_active = int(active.numel())
    if n_active == 0:
        return
    counts_gpu = counts[active]
    offs_gpu = torch.cumsum(counts_gpu, dim=0, dtype=torch.int32)
    counts_active = counts_gpu.tolist()
    offsets = [0]
    for c in counts_active:
        offsets.append(offsets[-1] + c)

    dev = xin.device
    c_buf = min(chunk, n_active)
    w_buf = torch.empty(c_buf, m, n, dtype=torch.float16, device=dev)
    xf_in = (xin if xin.dtype == torch.float32 else xin.float()).contiguous()
    use_grouped = hasattr(torch, "_grouped_mm")
    use_fused_io = use_grouped and (n % 4 == 0) and (m % 4 == 0) and (out.dtype == torch.float32) and out.is_contiguous()
    # NVFP4 unscaled e2m1*e4m3 reaches up to 2688, so pre-divide activations by 16*amax (max |y| << 65504)
    nv_div = 16.0 if fmt == "nvfp4" else 1.0

    if use_fused_io:
        gq_kern = _gather_quant_kernel(dev)
        ss_kern = _scatter_scale_kernel(dev)
        sorted_pairs_i32 = sorted_pairs.to(torch.int32).contiguous()
        sorted_loc_i32 = sorted_loc.to(torch.int32).contiguous()
        if fmt == "nvfp4":
            scale_arg = outer.float().contiguous()
            scale_mode = 0
        elif scales.dtype == torch.float16:
            scale_arg = scales.contiguous()
            scale_mode = 1
        else:
            scale_arg = scales.float().contiguous()
            scale_mode = 2
        max_rows = max(offsets[min(i0 + chunk, n_active)] - offsets[i0] for i0 in range(0, n_active, chunk))
        xh_buf = torch.empty(max_rows, n, dtype=torch.float16, device=dev)
        ts_buf = torch.empty(max_rows, dtype=torch.float32, device=dev)

    for i0 in range(0, n_active, chunk):
        i1 = min(i0 + chunk, n_active)
        nc = i1 - i0
        e_chunk = active[i0:i1]
        w_view = w_buf[:nc]
        if fmt == "nvfp4":
            dequant_nvfp4_f16(codes, scales, m, n, expert_ids=e_chunk, out=w_view)
        else:
            dequant_trellis_f16(codes, lut, fmt, m, n, expert_ids=e_chunk, out=w_view)

        p0, p1 = offsets[i0], offsets[i1]
        n_rows = p1 - p0

        if use_fused_io:
            p_i32 = sorted_pairs_i32[p0:p1]
            loc_i32 = sorted_loc_i32[p0:p1]
            xh_c = xh_buf[:n_rows]
            ts_c = ts_buf[:n_rows]
            gq_kern((n_rows,), (128,), [xf_in, p_i32, xh_c, ts_c, n_rows, n, x_div, nv_div])
            rel_offs = offs_gpu[i0:i1] if p0 == 0 else (offs_gpu[i0:i1] - p0)
            y_h = torch._grouped_mm(xh_c, w_view.transpose(1, 2), offs=rel_offs)
            ss_kern((n_rows,), (256,), [y_h, ts_c, scale_arg, loc_i32, p_i32, out, n_rows, m, scale_mode])
        elif use_grouped:
            p_chunk = sorted_pairs[p0:p1]
            x_idx = p_chunk // x_div if x_div > 1 else p_chunk
            x_c = xf_in.index_select(0, x_idx)
            tok_scale = (x_c.abs().amax(dim=-1, keepdim=True) * nv_div).clamp(min=1e-12)
            xh_c = (x_c / tok_scale).half()
            rel_offs = offs_gpu[i0:i1] if p0 == 0 else (offs_gpu[i0:i1] - p0)
            y_c = torch._grouped_mm(xh_c, w_view.transpose(1, 2), offs=rel_offs).float()
            loc_c = sorted_loc[p0:p1]
            if fmt == "nvfp4":
                y_c.mul_(tok_scale * outer.index_select(0, loc_c).float().unsqueeze(1))
            else:
                y_c.mul_(tok_scale)
                y_c.mul_(scales.index_select(0, loc_c).float())
            out.index_copy_(0, p_chunk, y_c)
        else:
            p_chunk = sorted_pairs[p0:p1]
            x_idx = p_chunk // x_div if x_div > 1 else p_chunk
            x_c = xf_in.index_select(0, x_idx)
            active_list = active.tolist()
            xh_c = x_c.half()
            xl_c = (x_c - xh_c.float()).half()
            y_c = torch.empty(n_rows, m, dtype=torch.float32, device=dev)
            for ci in range(nc):
                s0 = offsets[i0 + ci] - p0
                s1 = offsets[i0 + ci + 1] - p0
                nt = s1 - s0
                e = active_list[i0 + ci]
                x2 = torch.cat((xh_c[s0:s1], xl_c[s0:s1]), dim=0)
                y2 = torch.mm(x2, w_view[ci].T, out_dtype=torch.float32)
                ye = y2[:nt] + y2[nt:]
                if fmt == "nvfp4":
                    ye.mul_(outer[e].float())
                else:
                    ye.mul_(scales[e].float().reshape(1, -1))
                y_c[s0:s1] = ye
            out.index_copy_(0, p_chunk, y_c)

