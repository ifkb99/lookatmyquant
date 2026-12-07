"""CUDA C decode GEMV for one MoE side (on by default in this fork; `LAMQ_CUDA_C=0` runs Triton).

The same job as `gemv._moe_gemv_kernel` for trellis experts: every (row block, token-expert slot) block decodes
its expert's rows in that expert's format. The difference is where the codebook lives: each block copies its
slab's table (and the activation) into shared memory, which Triton cannot do, so the random table lookups hit
shared memory instead of gathering through L1. A half-warp owns `RPS` rows; its lanes stride over the row's chunks
and reduce with shuffles. The source is generated per side (format constants baked in, like Triton constexprs) and
compiled with NVRTC (`nvrtc.py`). NVFP4 experts (slab 4) read the unrotated activation and keep their two small
tables (E2M1 values, E4M3 block scales) in shared memory the same way.
"""
from __future__ import annotations

import torch

from .formats import FMT_PARAMS
from .nvrtc import Kernel, enabled  # noqa: F401  (enabled: re-exported)

THREADS = 256




def _spec(fmt: str, lut: torch.Tensor):
    """(k, g, logK, hash, CH, NW, table): the plain table (one lookup per group), viewed as one word per entry."""
    k, g, K, hm = FMT_PARAMS[fmt]
    # the kernels read the table as float16 entries; other layouts (Qwen4's float32 tables) take the Triton path
    assert lut.dtype == torch.float16 and lut.numel() == K * g, (fmt, lut.dtype, tuple(lut.shape))
    CH = {1: 32, 2: 16, 3: 32, 4: 8}[k]
    span = CH * k - k * g + 12  # bits a chunk reads
    nw = (span + 31) // 32
    word = {1: torch.int16, 2: torch.int32, 4: torch.int64}[g]
    table = lut.contiguous().view(word).reshape(-1)
    return k, g, K.bit_length() - 1, hm, CH, nw, table


_PRELUDE = r"""
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
__device__ __forceinline__ float h2f_lo(u32 v) { float a; asm("{.reg .b16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, l;}" : "=f"(a) : "r"(v)); return a; }
__device__ __forceinline__ float h2f_hi(u32 v) { float a; asm("{.reg .b16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, h;}" : "=f"(a) : "r"(v)); return a; }
__device__ __forceinline__ float h1f(u16 v) { float a; asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(v)); return a; }

__device__ __forceinline__ float tab1(float v) { return v; }
__device__ __forceinline__ float tab1(u16 v) { return h1f(v); }
__device__ __forceinline__ void cp_async_cg_16(void* dst_smem, const void* src_gmem) {
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src_gmem));
}

// Stage table with sm_86 cp.async.cg.shared.global (bypasses register file and L1) and activation transposed
// (`s_x[j * nch + c]`) with vectorized float4 loads so half-warp lanes read consecutive words bank-conflict free.
template <int CH, typename TAB>
__device__ __forceinline__ void stage_inputs(const TAB* __restrict__ tab, int tab16, const float* __restrict__ xs, int n,
        TAB* s_tab, float* s_x) {
    constexpr int TV = (TAB_BYTES / 16 + NTHREADS - 1) / NTHREADS;
    constexpr int XV = (MAX_N / 4 + NTHREADS - 1) / NTHREADS;
    const int nx4 = n / 4, nch = n / CH;
    #pragma unroll
    for (int j = 0; j < TV; j++) {
        const int i = threadIdx.x + j * NTHREADS;
        if (i < tab16) cp_async_cg_16(reinterpret_cast<uint4*>(s_tab) + i, reinterpret_cast<const uint4*>(tab) + i);
    }
    if (tab16 > 0) asm volatile("cp.async.commit_group;\n" ::);
    float4 xv[XV];
    #pragma unroll
    for (int j = 0; j < XV; j++) { const int i = threadIdx.x + j * NTHREADS; if (i < nx4) xv[j] = __ldg(reinterpret_cast<const float4*>(xs) + i); }
    #pragma unroll
    for (int j = 0; j < XV; j++) {
        const int i = threadIdx.x + j * NTHREADS;
        if (i < nx4) {
            const float v[4] = {xv[j].x, xv[j].y, xv[j].z, xv[j].w};
            #pragma unroll
            for (int q = 0; q < 4; q++) s_x[((4 * i + q) % CH) * nch + (4 * i + q) / CH] = v[q];
        }
    }
    if (tab16 > 0) asm volatile("cp.async.wait_group 0;\n" ::);
}

// One slab's rows [r0, r0 + RPS) of expert e times the activation in shared memory.
// Loop order: prefetch code words for all RPS rows upfront (DRAM MLP), then stream G activation floats
// at a time from s_x across all RPS rows (avoids a 32-float register array, keeping <= 56 regs -> 4 CTAs/SM on sm_86).
template <bool LM, int K, int G, int LOGK, u32 HASH, int CH, int NW, int RPS, int LPR, typename TAB>
__device__ __forceinline__ void slab_rows(const float* __restrict__ xs, const u32* __restrict__ codes,
        const u16* __restrict__ scales, const TAB* __restrict__ tab, int ntab, float* __restrict__ yrow,
        long long e, int r0, int m, int n, unsigned char* smem) {
    TAB* s_tab = reinterpret_cast<TAB*>(smem);
    float* s_x = reinterpret_cast<float*>(smem + TAB_BYTES);
    const int nch = n / CH, wpr = n * K / 32;
    stage_inputs<CH, TAB>(tab, ntab * (int)sizeof(TAB) / 16, xs, n, s_tab, s_x);
    __syncthreads();
    const int hl = threadIdx.x % LPR;
    float acc[RPS];
    #pragma unroll
    for (int r = 0; r < RPS; r++) acc[r] = 0.f;
    const u32* ebase = codes + e * m * wpr;
    for (int c = hl; c < nch; c += LPR) {
        const int wb = LM ? c * (CH * K / 32) : (n - CH * (c + 1)) * K / 32;
        u32 w[RPS][NW + 1];
        #pragma unroll
        for (int r = 0; r < RPS; r++) {
            const u32* p = ebase + (long long)min(r0 + r, m - 1) * wpr + wb;
            #pragma unroll
            for (int i = 0; i < NW; i++) w[r][i] = (wb + i < wpr) ? __ldg(p + i) : 0u;
            w[r][NW] = 0u;
        }
        #pragma unroll
        for (int gi = 0; gi < CH / G; gi++) {
            const int bit = LM ? gi * K : (CH - (gi + 1) * G) * K;
            const int wi = bit >> 5;
            const int sh = bit & 31;
            if constexpr (G == 1) {
                const float x0 = s_x[gi * nch + c];
                #pragma unroll
                for (int r = 0; r < RPS; r++) {
                    const u32 st = __funnelshift_r(w[r][wi], w[r][wi + 1], sh) & (LM ? (1u << K) - 1u : 4095u);
                    const u32 idx = HASH ? (st * HASH) >> (32 - LOGK) : st;
                    acc[r] = fmaf(tab1(s_tab[idx]), x0, acc[r]);
                }
            } else if constexpr (G == 2) {
                const float x0 = s_x[(2 * gi) * nch + c];
                const float x1 = s_x[(2 * gi + 1) * nch + c];
                #pragma unroll
                for (int r = 0; r < RPS; r++) {
                    const u32 st = __funnelshift_r(w[r][wi], w[r][wi + 1], sh) & 4095u;
                    const u32 idx = HASH ? (st * HASH) >> (32 - LOGK) : st;
                    const u32 v = (u32)s_tab[idx];
                    acc[r] = fmaf(h2f_lo(v), x0, acc[r]);
                    acc[r] = fmaf(h2f_hi(v), x1, acc[r]);
                }
            } else {
                const float x0 = s_x[(4 * gi) * nch + c];
                const float x1 = s_x[(4 * gi + 1) * nch + c];
                const float x2 = s_x[(4 * gi + 2) * nch + c];
                const float x3 = s_x[(4 * gi + 3) * nch + c];
                #pragma unroll
                for (int r = 0; r < RPS; r++) {
                    const u32 st = __funnelshift_r(w[r][wi], w[r][wi + 1], sh) & 4095u;
                    const u32 idx = HASH ? (st * HASH) >> (32 - LOGK) : st;
                    const u64 v = (u64)s_tab[idx];
                    const u32 lo = (u32)v, hi = (u32)(v >> 32);
                    acc[r] = fmaf(h2f_lo(lo), x0, acc[r]);
                    acc[r] = fmaf(h2f_hi(lo), x1, acc[r]);
                    acc[r] = fmaf(h2f_lo(hi), x2, acc[r]);
                    acc[r] = fmaf(h2f_hi(hi), x3, acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RPS; r++) {
        float s = acc[r];
        #pragma unroll
        for (int o = LPR / 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o, LPR);
        if (hl == 0 && r0 + r < m) yrow[r0 + r] = s * h1f(scales[e * m + r0 + r]);
    }
}
"""

_NVFP4 = r"""
// NVFP4 expert e: 16-column blocks of two code words (8 E2M1 nibbles each, low nibble first) and one E4M3 scale byte;
// the expert's fp32 outer scale at the end. `xs` is the unrotated activation.
template <int RPS, int LPR>
__device__ __forceinline__ void nvfp4_rows(const float* __restrict__ xs, const u32* __restrict__ codes,
        const unsigned char* __restrict__ bscale, const float* __restrict__ outer, const float* __restrict__ e2m1,
        const float* __restrict__ e4m3, float* __restrict__ yrow, long long e, int r0, int m, int n, unsigned char* smem) {
    float* s_e2m1 = reinterpret_cast<float*>(smem);
    float* s_e4m3 = s_e2m1 + 16;
    float* s_x = reinterpret_cast<float*>(smem + TAB_BYTES);
    const int nch = n / 16, wpr = n / 8;
    for (int i = threadIdx.x; i < 16 + 256; i += blockDim.x) s_e2m1[i] = i < 16 ? e2m1[i] : e4m3[i - 16];
    stage_inputs<16, float>(nullptr, 0, xs, n, nullptr, s_x);
    __syncthreads();
    const int hl = threadIdx.x % LPR;
    float acc[RPS];
    #pragma unroll
    for (int r = 0; r < RPS; r++) acc[r] = 0.f;
    for (int c = hl; c < nch; c += LPR) {
        uint2 w[RPS];
        unsigned char bs_idx[RPS];
        #pragma unroll
        for (int r = 0; r < RPS; r++) {
            const long long row = e * m + min(r0 + r, m - 1);
            w[r] = __ldg(reinterpret_cast<const uint2*>(codes + row * wpr) + c);
            bs_idx[r] = __ldg(bscale + row * nch + c);
        }
        float part[RPS];
        #pragma unroll
        for (int r = 0; r < RPS; r++) part[r] = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const float x0 = s_x[j * nch + c];
            const float x1 = s_x[(8 + j) * nch + c];
            #pragma unroll
            for (int r = 0; r < RPS; r++) {
                part[r] = fmaf(s_e2m1[(w[r].x >> (4 * j)) & 15u], x0, part[r]);
                part[r] = fmaf(s_e2m1[(w[r].y >> (4 * j)) & 15u], x1, part[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < RPS; r++) acc[r] = fmaf(part[r], s_e4m3[bs_idx[r]], acc[r]);
    }
    const float o = outer[e];
    #pragma unroll
    for (int r = 0; r < RPS; r++) {
        float s = acc[r];
        #pragma unroll
        for (int d = LPR / 2; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d, LPR);
        if (hl == 0 && r0 + r < m) yrow[r0 + r] = s * o;
    }
}
"""

_TAB_TYPE = {1: "u16", 2: "u32", 4: "u64"}

NV_SLAB = 4  # as gemv.MoESideGEMV.NV_SLAB


class MoESideCUDA:
    """Decode (one slot per token-expert pair) for the slabs of a `gemv.MoESideGEMV`: trellis `slabs` and optional
    `nvfp4` = (codes [E, m, n/2] uint8, block scales [E, m, n/16] uint8, outer [E] float32)."""

    def __init__(self, slabs, slab_of: torch.Tensor, loc_of: torch.Tensor, m: int, n: int, rps: int = 4, lpr: int | None = None,
                 groups: int = 1, nvfp4=None, minb: int = 4):
        # minb=4 caps registers at 64 -> 4 blocks/SM (67% occupancy, 0 spills) on sm_86.
        # For narrow n<=1152 without rtr4 (nch=36/72), lpr=8 avoids tail-lane underutilization (+10-22% on dn).
        assert len(slabs) <= 4 and (slabs or nvfp4 is not None)
        if lpr is None:
            has_rtr4 = any(fmt == "rtr4" for fmt, *_ in slabs)
            lpr = 8 if (n <= 1152 and not has_rtr4) else 16
        self.m, self.n, self.rps, self.lpr, self._slabs, self._nvfp4 = m, n, rps, lpr, slabs, nvfp4
        assert n % 4 == 0 and n <= 3072, n
        assert m % groups == 0, (m, groups)
        self.groups = groups
        self.slab_of, self.loc_of = slab_of, loc_of
        self.args, cases, tab_bytes = [], [], 0
        for j, (fmt, codes, scales, lut) in enumerate(slabs):
            k, g, logk, hm, CH, nw, table = _spec(fmt, lut)
            assert n % CH == 0 and (n * k) % 32 == 0, (fmt, n)
            tt = _TAB_TYPE[g]
            nbytes = table.numel() * table.element_size()
            assert nbytes % 16 == 0 and table.data_ptr() % 16 == 0, (fmt, nbytes)  # staged with 16-byte loads
            tab_bytes = max(tab_bytes, nbytes)
            self.args += [codes, scales, table, table.numel()]
            cases.append(f"case {j}: slab_rows<false, {k}, {g}, {logk}, {hm}u, {CH}, {nw}, ROWS_PER_HW, LANES_PER_ROW, {tt}>(xs, "
                         f"(const u32*)C{j}, (const u16*)S{j}, (const {tt}*)T{j}, N{j}, yrow, e, r0, m, n, smem); break;")
        params = ", ".join(f"const void* C{j}, const void* S{j}, const void* T{j}, int N{j}" for j in range(len(slabs)))
        self.has_nv = nvfp4 is not None
        if self.has_nv:
            from .formats import nvfp4_tables

            assert n % 16 == 0, n
            nc, nsb, nout = nvfp4
            self.args += [nc.contiguous(), nsb.contiguous(), nout.float().contiguous(), *nvfp4_tables(nc.device)]
            params += (", " if params else "") + "const void* CN, const void* SN, const void* ON, const void* E2, const void* E4"
            tab_bytes = max(tab_bytes, (16 + 256) * 4)
            cases.append(f"case {NV_SLAB}: nvfp4_rows<ROWS_PER_HW, LANES_PER_ROW>(xr, (const u32*)CN, (const unsigned char*)SN, "
                         "(const float*)ON, (const float*)E2, (const float*)E4, yrow, e, r0, m, n, smem); break;")
        self.smem = tab_bytes + n * 4
        bounds = f"{THREADS}, {minb}" if minb else f"{THREADS}"
        src = (f"#define TAB_BYTES {tab_bytes}\n#define ROWS_PER_HW {rps}\n#define LANES_PER_ROW {lpr}\n"
               f"#define NTHREADS {THREADS}\n#define MAX_N 3072\n" + _PRELUDE
               + (_NVFP4 if self.has_nv else "") + f"""
extern "C" __global__ void __launch_bounds__({bounds}) moe_side(const float* __restrict__ x, int x_div, int stride_x,
        const float* __restrict__ x_raw, int stride_xr,
        const void* __restrict__ eids, int eid64, const int* __restrict__ slab_of, const int* __restrict__ loc_of,
        float* __restrict__ y, int stride_y, int m, int n, int groups, {params}) {{
    // `m` rows a row group; with `groups` > 1 (SQYFR v3) each expert's rows come in `groups` groups of `m`, each with
    // its own format slab and slab index at slab_of / loc_of[expert * groups + group].
    extern __shared__ __align__(16) unsigned char smem[];
    const int slot = blockIdx.y;
    const int rpb = ({THREADS} / LANES_PER_ROW) * ROWS_PER_HW;
    const int bpg = (m + rpb - 1) / rpb;
    const int group = blockIdx.x / bpg;
    const int r0 = (blockIdx.x % bpg) * rpb + (threadIdx.x / LANES_PER_ROW) * ROWS_PER_HW;
    const int eid = (eid64 ? (int)((const long long*)eids)[slot] : ((const int*)eids)[slot]) * groups + group;  // the router's are int64
    float* yrow = y + (long long)slot * stride_y + (long long)group * m;
    const float* xs = x + (long long)(slot / x_div) * stride_x;
    const float* xr = x_raw + (long long)(slot / x_div) * stride_xr;  // NVFP4 experts: the unrotated activation
    const long long e = loc_of[eid];
    switch (slab_of[eid]) {{
        {chr(10).join(cases)}
        default: break;
    }}
}}
""")
        self.kernel = Kernel(src, "moe_side", slab_of.device, smem=self.smem)
        self.rows_per_block = (THREADS // lpr) * rps

    def __call__(self, x: torch.Tensor, eids: torch.Tensor, x_div: int, out: torch.Tensor | None = None,
                 x_raw: torch.Tensor | None = None) -> torch.Tensor:
        """`x` the rotated activation (trellis experts), `x_raw` the unrotated one (NVFP4 experts)."""
        S = eids.numel()
        if self.has_nv:
            assert x_raw is not None, "this side has NVFP4 experts: pass x_raw (the unrotated activation)"
        xr = x_raw if x_raw is not None else x
        for t in (x, xr):  # rows are staged with 16-byte loads
            assert t.dtype == torch.float32 and t.stride(-1) == 1 and t.data_ptr() % 16 == 0 and t.stride(0) % 4 == 0, (
                t.dtype, t.stride())
        assert eids.dtype in (torch.int32, torch.int64), eids.dtype
        y = out if out is not None else torch.empty(S, self.m, dtype=torch.float32, device=x.device)
        rows = self.m // self.groups
        grid = (self.groups * ((rows + self.rows_per_block - 1) // self.rows_per_block), S)
        self.kernel(grid, (THREADS,), [x, x_div, x.stride(0), xr, xr.stride(0), eids, int(eids.dtype == torch.int64), self.slab_of, self.loc_of, y, y.stride(0),
                                       rows, self.n, self.groups, *self.args], self.smem)
        return y
