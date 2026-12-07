"""Fast CUDA C (NVRTC) fused 12-bit bitshift Viterbi search for e-means trellis quantization.

Supports both scalar trellis (`rtr1..4`: g=1, k=1..4, L=12) and hashed vector trellis (`ht2`: g=4, k=2; `ht3`: g=2, k=3, L=12).
One CTA (256 threads) processes one row completely in shared memory (<= 24 KiB smem -> 4 CTAs/SM on RTX A4500, 0 spills),
eliminating Python step loops and global memory round-trips for DP costs (~50-200x faster than PyTorch).
"""
from __future__ import annotations

import torch

from runtime_cuda.inkling.nvrtc import Kernel, enabled  # noqa: F401

_VITERBI_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

__device__ __forceinline__ float h1f(u16 v) {
    float a;
    asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(v));
    return a;
}

// One CTA (256 threads) solves one row of length T_STEPS (each step has G floats).
// S = 1 << L_BITS (4096), STEP_BITS = G * K_BITS, NB = 1 << STEP_BITS, R = S >> STEP_BITS.
// When R < 256, TPR = 256 / R threads cooperate via warp shuffles on each r in [0, R).
extern "C" __global__ void __launch_bounds__(256, 4) viterbi_12bit(
    const float* __restrict__ X,       // [B, T_STEPS * G]
    const void* __restrict__ TAB,      // [K_TAB, G] fp16 if TAB_FP16 else fp32
    const int* __restrict__ START,     // [B] optional starting state (or nullptr for free start)
    u8* __restrict__ BACK,             // [B, T_STEPS, R] backpointers
    short* __restrict__ OUT,           // [B, T_STEPS] winning states (0..4095)
    int T_STEPS
) {
    constexpr int S = 1 << L_BITS;
    constexpr int NB = 1 << STEP_BITS;
    constexpr int R = S >> STEP_BITS;
    constexpr int TPR = (R < 256) ? (256 / R) : 1; // threads per r (power of 2, <= 16 for R>=16)

    __shared__ float s_cost[S];
    __shared__ float s_best[R];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = X + (long long)row * T_STEPS * G;
    u8* back_r = BACK + (long long)row * T_STEPS * R;
    short* out_r = OUT + (long long)row * T_STEPS;

    auto emit_dist2 = [&](int s, float x0, float x1, float x2, float x3) -> float {
        const u32 idx = HASH_M ? (((u32)s * (u32)HASH_M) >> (32 - LOGK)) : (u32)s;
        if constexpr (G == 1) {
            float v = TAB_FP16 ? h1f(reinterpret_cast<const u16*>(TAB)[idx]) : reinterpret_cast<const float*>(TAB)[idx];
            float d0 = x0 - v;
            return d0 * d0;
        } else if constexpr (G == 2) {
            float v0, v1;
            if constexpr (TAB_FP16) {
                const u16* p = reinterpret_cast<const u16*>(TAB) + idx * 2;
                v0 = h1f(p[0]); v1 = h1f(p[1]);
            } else {
                const float* p = reinterpret_cast<const float*>(TAB) + idx * 2;
                v0 = p[0]; v1 = p[1];
            }
            float d0 = x0 - v0, d1 = x1 - v1;
            return fmaf(d0, d0, d1 * d1);
        } else {
            float v0, v1, v2, v3;
            if constexpr (TAB_FP16) {
                const u16* p = reinterpret_cast<const u16*>(TAB) + idx * 4;
                v0 = h1f(p[0]); v1 = h1f(p[1]); v2 = h1f(p[2]); v3 = h1f(p[3]);
            } else {
                const float* p = reinterpret_cast<const float*>(TAB) + idx * 4;
                v0 = p[0]; v1 = p[1]; v2 = p[2]; v3 = p[3];
            }
            float d0 = x0 - v0, d1 = x1 - v1, d2 = x2 - v2, d3 = x3 - v3;
            return fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
        }
    };

    // Step 0
    {
        float x0 = xr[0];
        float x1 = (G > 1) ? xr[1] : 0.f;
        float x2 = (G > 2) ? xr[2] : 0.f;
        float x3 = (G > 3) ? xr[3] : 0.f;
        const bool has_start = (START != nullptr);
        const int st_req = has_start ? (START[row] & (R - 1)) : -1;
        #pragma unroll
        for (int s = tid; s < S; s += 256) {
            if (!has_start || ((s >> STEP_BITS) == st_req)) {
                s_cost[s] = emit_dist2(s, x0, x1, x2, x3);
            } else {
                s_cost[s] = 1.0e30f;
            }
        }
    }
    __syncthreads();

    // Steps 1 .. T_STEPS - 1
    for (int t = 1; t < T_STEPS; t++) {
        // Phase 1: for each r in [0, R), min over h in [0, NB) of s_cost[h * R + r]
        if constexpr (TPR == 1) {
            for (int r = tid; r < R; r += 256) {
                float best = s_cost[r];
                int arg = 0;
                #pragma unroll
                for (int h = 1; h < NB; h++) {
                    float c = s_cost[h * R + r];
                    if (c < best) { best = c; arg = h; }
                }
                s_best[r] = best;
                back_r[(long long)t * R + r] = (u8)arg;
            }
        } else {
            const int r = tid / TPR;
            const int sub = tid & (TPR - 1);
            constexpr int PER = NB / TPR;
            int h0 = sub * PER;
            float best = s_cost[h0 * R + r];
            int arg = h0;
            #pragma unroll
            for (int j = 1; j < PER; j++) {
                int h = h0 + j;
                float c = s_cost[h * R + r];
                if (c < best) { best = c; arg = h; }
            }
            // Reduce within TPR lanes (TPR <= 16, stays inside a single warp)
            #pragma unroll
            for (int off = TPR / 2; off > 0; off >>= 1) {
                float ob = __shfl_xor_sync(0xffffffffu, best, off, TPR);
                int oa = __shfl_xor_sync(0xffffffffu, arg, off, TPR);
                if (ob < best || (ob == best && oa < arg)) {
                    best = ob;
                    arg = oa;
                }
            }
            if (sub == 0) {
                s_best[r] = best;
                back_r[(long long)t * R + r] = (u8)arg;
            }
        }
        __syncthreads();

        // Phase 2: update s_cost[s] = s_best[s >> STEP_BITS] + emit_dist2(s, x[t])
        const float* xt = xr + (long long)t * G;
        float x0 = xt[0];
        float x1 = (G > 1) ? xt[1] : 0.f;
        float x2 = (G > 2) ? xt[2] : 0.f;
        float x3 = (G > 3) ? xt[3] : 0.f;
        #pragma unroll
        for (int s = tid; s < S; s += 256) {
            s_cost[s] = s_best[s >> STEP_BITS] + emit_dist2(s, x0, x1, x2, x3);
        }
        __syncthreads();
    }

    // Phase 3: argmin across S = 4096 states using all 256 threads -> warp/smem reduce
    float best = s_cost[tid];
    int arg = tid;
    #pragma unroll
    for (int s = tid + 256; s < S; s += 256) {
        float c = s_cost[s];
        if (c < best) { best = c; arg = s; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ob = __shfl_xor_sync(0xffffffffu, best, off);
        int oa = __shfl_xor_sync(0xffffffffu, arg, off);
        if (ob < best || (ob == best && oa < arg)) { best = ob; arg = oa; }
    }
    __shared__ float sm_b[8];
    __shared__ int sm_a[8];
    if ((tid & 31) == 0) {
        sm_b[tid >> 5] = best;
        sm_a[tid >> 5] = arg;
    }
    __syncthreads();

    if (tid == 0) {
        float fb = sm_b[0];
        int s = sm_a[0];
        for (int w = 1; w < 8; w++) {
            if (sm_b[w] < fb || (sm_b[w] == fb && sm_a[w] < s)) {
                fb = sm_b[w];
                s = sm_a[w];
            }
        }
        out_r[T_STEPS - 1] = (short)s;
        for (int t = T_STEPS - 1; t > 0; t--) {
            int r = s >> STEP_BITS;
            int h = (int)back_r[(long long)t * R + r];
            s = r + h * R;
            out_r[t - 1] = (short)s;
        }
    }
}
"""

_KERNELS: dict[tuple, Kernel] = {}


def _get_kernel(L: int, k: int, g: int, logk: int, hash_m: int, tab_fp16: bool, device: torch.device) -> Kernel:
    key = (L, k, g, logk, hash_m, tab_fp16, device.index)
    if key not in _KERNELS:
        defs = (
            f"#define L_BITS {L}\n#define K_BITS {k}\n#define G {g}\n"
            f"#define STEP_BITS {g * k}\n#define LOGK {logk}\n"
            f"#define HASH_M {hash_m}u\n#define TAB_FP16 {int(tab_fp16)}\n"
        )
        _KERNELS[key] = Kernel(defs + _VITERBI_SRC, "viterbi_12bit", device)
    return _KERNELS[key]


@torch.no_grad()
def viterbi_cuda(
    X: torch.Tensor,
    table: torch.Tensor,
    L: int,
    k: int,
    g: int = 1,
    hash_mult: int = 0,
    start: torch.Tensor | None = None,
    chunk: int = 4096,
) -> torch.Tensor:
    """Fast CUDA C Viterbi returning winning state indices `[B, T_steps]` (`int64` on `X.device`).

    `X`: `[B, n]` (with `n = T_steps * g`), `table`: `[K_tab]` (g=1) or `[K_tab, g]` (g>1), fp16 or fp32.
    """
    assert L == 12 and g in (1, 2, 4) and 1 <= g * k <= 8, (L, k, g)
    B, n = X.shape
    assert n % g == 0
    T_steps = n // g
    K_tab = table.shape[0]
    logk = K_tab.bit_length() - 1
    assert (1 << logk) == K_tab
    dev = table.device if table.is_cuda else (X.device if X.is_cuda else torch.device("cuda"))
    tab_fp16 = table.dtype == torch.float16
    tab_dev = table.contiguous().to(dev)
    if not tab_fp16 and tab_dev.dtype != torch.float32:
        tab_dev = tab_dev.float()
    kern = _get_kernel(L, k, g, logk, hash_mult, tab_fp16, dev)
    R = 1 << (L - g * k)
    out = torch.empty(B, T_steps, dtype=torch.long, device=X.device)
    c_rows = min(chunk, B)
    back_buf = torch.empty(c_rows, T_steps, R, dtype=torch.uint8, device=dev)
    out_buf = torch.empty(c_rows, T_steps, dtype=torch.int16, device=dev)
    for b0 in range(0, B, chunk):
        b1 = min(b0 + chunk, B)
        nb_rows = b1 - b0
        xb = X[b0:b1].to(dev, torch.float32).contiguous()
        st_b = start[b0:b1].to(dev, torch.int32).contiguous() if start is not None else None
        kern((nb_rows,), (256,), [xb, tab_dev, st_b, back_buf, out_buf, T_steps])
        out[b0:b1] = out_buf[:nb_rows].to(out.device, torch.long)
    return out


def pack_trellis_states(states: torch.Tensor, k: int, g: int) -> torch.Tensor:
    """Pack `[..., T_steps]` 12-bit Viterbi states (from `start=0`) into `[..., n * k // 32]` uint32 words.

    Matches `runtime_cuda/inkling/moe_cuda.py` and `dequant_cuda.py`:
    step `t` (columns `t*g .. (t+1)*g - 1`) stores its `step_bits = g * k` low bits at bit offset
    `(T_steps - 1 - t) * step_bits`.
    """
    step_bits = g * k
    mask = (1 << step_bits) - 1
    shape = states.shape[:-1]
    T_steps = states.shape[-1]
    n = T_steps * g
    wpr = (n * k) // 32
    assert (n * k) % 32 == 0
    dev = states.device
    flat = (states.reshape(-1, T_steps) & mask).to(torch.int64)
    # Reverse step order so position 0 is t = T_steps - 1 (bit 0)
    rev = torch.flip(flat, dims=[-1])  # [M, T_steps], item j sits at bit j * step_bits
    M = flat.shape[0]
    words = torch.zeros(M, wpr, dtype=torch.int64, device=dev)
    # Vectorized scatter into 32-bit words (each step_bits <= 8 spans at most 2 words)
    bit_pos = torch.arange(T_steps, device=dev, dtype=torch.int64) * step_bits
    w_idx = bit_pos >> 5
    shift = bit_pos & 31
    # Group by (j % period) where bit_pos % 32 repeats cleanly, or scatter_add since bit positions are disjoint!
    lo = (rev << shift[None, :]) & 0xFFFFFFFF
    words.scatter_add_(1, w_idx[None, :].expand(M, -1), lo)
    spill = (shift + step_bits) > 32
    if spill.any():
        sp_j = torch.nonzero(spill).squeeze(1)
        hi = rev[:, sp_j] >> (32 - shift[sp_j][None, :])
        words.scatter_add_(1, (w_idx[sp_j] + 1)[None, :].expand(M, -1), hi)
    return words.to(torch.uint32).reshape(*shape, wpr)
