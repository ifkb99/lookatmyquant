"""Randomized Hadamard transforms in one launch, at float32 accuracy.

Three exact paths:
1. Power-of-2 Sylvester sizes (`n = 2^p`, `256 <= n <= 8192`) on CUDA with `nvcc`: single-barrier warp-shuffle
   CUDA FWHT (`_cuda_fwht`, 0 smem for intra-thread + intra-warp stages, 1 `__syncthreads()` + register 8-pt
   FWHT across warps -> ~2 us/launch, `rel_err ~ 1e-7`).
2. Power-of-2 fallback without `nvcc`: Stockham Triton FWHT (`_fwht_pow2_kernel`).
3. General Hadamard sizes (`H = A ⊗ B`, e.g. `1152, 2304, 3072` with Paley factors): Kronecker tensor-core
   Triton kernel (`_rht_kernel`) with `tf32x3` precision (`rel_err ~ 1e-7`).
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from .formats import _rht_in, _rht_out, hadamard_factors_np

_CUDA_FWHT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

template <int K, bool OUT>
__global__ void fwht_pow2_kernel(
    const float* __restrict__ X,
    const float* __restrict__ S,
    float* __restrict__ Y,
    int T_div, int64_t stride_x, int64_t stride_y, int64_t stride_s,
    float inv_sqrt_n
) {
    constexpr int N = 256 * K;
    constexpr int M = 32 * K;
    __shared__ float sm[N];

    const int64_t r = blockIdx.x;
    const int64_t s_row = r / T_div;
    const float* xrow = X + r * stride_x;
    const float* srow = S + s_row * stride_s;
    float* yrow = Y + r * stride_y;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int base = tid * K;

    float reg[K];
    #pragma unroll
    for (int j = 0; j < K; ++j) {
        float v = xrow[base + j];
        if constexpr (!OUT) {
            v *= srow[base + j];
        }
        reg[j] = v;
    }

    // 1. Intra-thread register butterflies (strides 1 .. K/2)
    #pragma unroll
    for (int st = 1; st < K; st <<= 1) {
        #pragma unroll
        for (int j = 0; j < K; j += 2 * st) {
            #pragma unroll
            for (int t = 0; t < st; ++t) {
                float a = reg[j + t];
                float b = reg[j + t + st];
                reg[j + t] = a + b;
                reg[j + t + st] = a - b;
            }
        }
    }

    // 2. Intra-warp shuffle butterflies (strides K .. 16K)
    #pragma unroll
    for (int lx = 1; lx < 32; lx <<= 1) {
        bool hi = (lane & lx) != 0;
        #pragma unroll
        for (int j = 0; j < K; ++j) {
            float p = __shfl_xor_sync(0xffffffffu, reg[j], lx);
            reg[j] = hi ? (p - reg[j]) : (reg[j] + p);
        }
    }

    #pragma unroll
    for (int j = 0; j < K; ++j) {
        sm[base + j] = reg[j];
    }
    __syncthreads();

    // 3. Inter-warp 8-point register FWHT (strides 32K, 64K, 128K) + output scale & store
    for (int col = tid; col < M; col += 256) {
        float v0 = sm[0 * M + col], v1 = sm[1 * M + col];
        float v2 = sm[2 * M + col], v3 = sm[3 * M + col];
        float v4 = sm[4 * M + col], v5 = sm[5 * M + col];
        float v6 = sm[6 * M + col], v7 = sm[7 * M + col];

        float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        float a4 = v4 + v5, a5 = v4 - v5, a6 = v6 + v7, a7 = v6 - v7;

        float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
        float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;

        float c[8] = {
            (b0 + b4) * inv_sqrt_n, (b1 + b5) * inv_sqrt_n,
            (b2 + b6) * inv_sqrt_n, (b3 + b7) * inv_sqrt_n,
            (b0 - b4) * inv_sqrt_n, (b1 - b5) * inv_sqrt_n,
            (b2 - b6) * inv_sqrt_n, (b3 - b7) * inv_sqrt_n,
        };
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            int idx = w * M + col;
            float val = c[w];
            if constexpr (OUT) {
                val *= srow[idx];
            }
            yrow[idx] = val;
        }
    }
}

void launch_fwht_pow2(
    torch::Tensor x, torch::Tensor signs, torch::Tensor y,
    int T_div, float inv_sqrt_n, bool is_out
) {
    int rows = x.size(0);
    int n = x.size(1);
    int64_t sx = x.stride(0), sy = y.stride(0), ss = signs.stride(0);
    const float* xp = x.data_ptr<float>();
    const float* sp = signs.data_ptr<float>();
    float* yp = y.data_ptr<float>();
    dim3 grid(rows), block(256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    #define DISPATCH_K(KVAL) \
        if (is_out) fwht_pow2_kernel<KVAL, true><<<grid, block, 0, stream>>>(xp, sp, yp, T_div, sx, sy, ss, inv_sqrt_n); \
        else fwht_pow2_kernel<KVAL, false><<<grid, block, 0, stream>>>(xp, sp, yp, T_div, sx, sy, ss, inv_sqrt_n);

    if (n == 256) { DISPATCH_K(1); }
    else if (n == 512) { DISPATCH_K(2); }
    else if (n == 1024) { DISPATCH_K(4); }
    else if (n == 2048) { DISPATCH_K(8); }
    else if (n == 4096) { DISPATCH_K(16); }
    else if (n == 8192) { DISPATCH_K(32); }
    #undef DISPATCH_K
}
"""

_CUDA_FWHT_MOD = None
_CUDA_FWHT_TRIED = False


def _get_cuda_fwht():
    global _CUDA_FWHT_MOD, _CUDA_FWHT_TRIED
    if _CUDA_FWHT_TRIED:
        return _CUDA_FWHT_MOD
    _CUDA_FWHT_TRIED = True
    try:
        from torch.utils.cpp_extension import load_inline
        _CUDA_FWHT_MOD = load_inline(
            name="lamq_cuda_fwht_v1",
            cpp_sources="void launch_fwht_pow2(torch::Tensor x, torch::Tensor signs, torch::Tensor y, int T_div, float inv_sqrt_n, bool is_out);",
            cuda_sources=_CUDA_FWHT_SRC,
            functions=["launch_fwht_pow2"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    except Exception as exc:
        print(f"[rht] CUDA FWHT unavailable ({exc!r}), falling back to Triton", flush=True)
        _CUDA_FWHT_MOD = None
    return _CUDA_FWHT_MOD


@triton.jit
def _fwht_pow2_kernel(
    X, S, Y, T, stride_x, stride_y, stride_s, inv_sqrt_n,
    N: tl.constexpr, HALF: tl.constexpr, LOGN: tl.constexpr, OUT: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    s_row = r // T
    offs = tl.arange(0, N)
    v = tl.load(X + r * stride_x + offs).to(tl.float32)
    if not OUT:
        v = v * tl.load(S + s_row * stride_s + offs).to(tl.float32)
    for _ in tl.static_range(LOGN):
        v2 = tl.permute(tl.reshape(v, (2, HALF)), (1, 0))
        a, b = tl.split(v2)
        v = tl.reshape(tl.join(a + b, a - b), (N,))
    v = v * inv_sqrt_n.to(tl.float32)
    if OUT:
        v = v * tl.load(S + s_row * stride_s + offs).to(tl.float32)
    tl.store(Y + r * stride_y + offs, v)


@triton.jit
def _rht_kernel(
    X, S, A, B, Y, T, stride_x, stride_y, stride_s, inv_sqrt_n,
    a: tl.constexpr, b: tl.constexpr, BP: tl.constexpr, IB: tl.constexpr, KC: tl.constexpr, OUT: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    jb = tl.program_id(1)
    ib = tl.program_id(2)
    s_row = r // T
    inv_sqrt_n = inv_sqrt_n.to(tl.float32)
    j = jb * 16 + tl.arange(0, 16)
    j_ok = j < b
    kb = tl.arange(0, BP)
    kb_ok = kb < b
    i = ib * IB + tl.arange(0, IB)
    if OUT:
        Bp = tl.load(B + kb[:, None] * b + j[None, :], mask=kb_ok[:, None] & j_ok[None, :], other=0.0)
    else:
        Bp = tl.load(B + j[None, :] * b + kb[:, None], mask=kb_ok[:, None] & j_ok[None, :], other=0.0)
    acc = tl.zeros((IB, 16), tl.float32)
    for k0 in tl.static_range(0, a, KC):
        kr = k0 + tl.arange(0, KC)
        vidx = kr[:, None] * b + kb[None, :]
        V = tl.load(X + r * stride_x + vidx, mask=kb_ok[None, :], other=0.0).to(tl.float32)
        if not OUT:
            V = V * tl.load(S + s_row * stride_s + vidx, mask=kb_ok[None, :], other=0.0)
        W = tl.dot(V, Bp, input_precision="tf32x3")
        if OUT:
            Ap = tl.load(A + kr[None, :] * a + i[:, None])
        else:
            Ap = tl.load(A + i[:, None] * a + kr[None, :])
        acc = tl.dot(Ap, W, acc, input_precision="tf32x3")
    oidx = i[:, None] * b + j[None, :]
    z = acc * inv_sqrt_n
    if OUT:
        z = z * tl.load(S + s_row * stride_s + oidx, mask=j_ok[None, :], other=0.0)
    tl.store(Y + r * stride_y + oidx, z, mask=j_ok[None, :])


_FACT: dict = {}
# rows up to which the CUDA C kernel (rot_cuda.py) runs: all of them. It is ~1.4-2.5x faster than this kernel in a
# decode CUDA graph and 2-2.7x at 1024-token prefill on an RTX A4500 (ties at n = 1024)
CUDA_C_MAX_ROWS = 1 << 30


def _factors(n: int, device):
    key = (n, str(device))
    if key not in _FACT:
        A, B = hadamard_factors_np(n)
        _FACT[key] = (torch.tensor(A, dtype=torch.float32, device=device).contiguous(),
                      torch.tensor(B, dtype=torch.float32, device=device).contiguous())
    return _FACT[key]


_ROT_OK: dict[int, bool] = {}


def _cuda_c_rotation_ok(n: int, x2: torch.Tensor, signs: torch.Tensor) -> bool:
    """The sizes and layouts the CUDA C rotation handles: the Inkling sizes (a = 16..256 with a | 256) and 16-byte
    aligned rows. Others (Qwen4's a < 16 sizes, unaligned slices) take the Triton / FWHT paths below."""
    if n not in _ROT_OK:
        A, B = hadamard_factors_np(n)
        a, b = A.shape[0], B.shape[0]
        _ROT_OK[n] = a >= 16 and a & (a - 1) == 0 and 256 % a == 0 and a * b == n and n % 4 == 0
    return (_ROT_OK[n] and x2.is_cuda and x2.data_ptr() % 16 == 0 and x2.stride(0) % 4 == 0
            and signs.data_ptr() % 16 == 0 and signs.stride(0) % 4 == 0)


def rht(x: torch.Tensor, signs: torch.Tensor, out: bool) -> torch.Tensor:
    """x `[S, T, n]` (or `[T, n]`), signs `[S, n]` (or `[n]`): `x[s] @ R_in(signs[s]).T` (out=False) or
    `x[s] @ R_out(signs[s])` (out=True). Returns float32 of x's shape."""
    shape = x.shape
    n = shape[-1]
    if x.dim() == 2:
        x = x[None]
    S, T = x.shape[0], x.shape[1]
    signs = signs.reshape(-1, n)
    assert signs.shape[0] in (1, S)
    x2 = x.reshape(S * T, n)
    if x2.dtype != torch.float32 or x2.stride(-1) != 1:
        x2 = x2.float().contiguous()
    if signs.dtype != torch.float32 or signs.stride(-1) != 1:
        signs = signs.float().contiguous()
    t_div = T if signs.shape[0] > 1 else S * T
    if S * T <= CUDA_C_MAX_ROWS and _cuda_c_rotation_ok(n, x2, signs):  # the CUDA C rotation (rot_cuda.py)
        from . import nvrtc

        if nvrtc.enabled():
            from .rot_cuda import rotation

            return rotation(n, out, x.device)(x2, signs, t_div).reshape(shape)
    y = torch.empty(S * T, n, dtype=torch.float32, device=x.device)

    if n in (256, 512, 1024, 2048, 4096, 8192):
        mod = _get_cuda_fwht()
        if mod is not None:
            with torch.cuda.device(x.device):
                mod.launch_fwht_pow2(x2, signs, y, int(t_div), float(1.0 / math.sqrt(n)), bool(out))
            return y.reshape(shape)
        if n <= 2048:
            logn = n.bit_length() - 1
            nwarps = 2 if n <= 512 else 4
            with torch.cuda.device(x.device):
                _fwht_pow2_kernel[(S * T,)](
                    x2, signs, y, t_div, x2.stride(0), y.stride(0), signs.stride(0),
                    1.0 / math.sqrt(n), N=n, HALF=n // 2, LOGN=logn, OUT=out,
                    num_warps=nwarps,
                )
            return y.reshape(shape)

    A, B = _factors(n, x.device)
    a, b = A.shape[0], B.shape[0]
    if a < 16:
        # Smaller factorizations do not fill a tensor-core tile.
        transform = _rht_out if out else _rht_in
        return transform(x2.reshape(S, T, n), signs[:, None, :], A, B).reshape(shape)
    assert a & (a - 1) == 0, a
    # 16 output rows a program and a contraction chunk of up to 64 rows: same speed as (32, 32) for a <= 32, and
    # 9.2 -> 6.3 us for n = 3072 (a = 256) inside a CUDA graph on an RTX A4500
    IB = 16
    with torch.cuda.device(x.device):
        _rht_kernel[(S * T, triton.cdiv(b, 16), a // IB)](
            x2, signs, A, B, y, t_div, x2.stride(0), y.stride(0), signs.stride(0),
            1.0 / math.sqrt(n), a=a, b=b, BP=max(16, triton.next_power_of_2(b)), IB=IB, KC=min(a, 64), OUT=out,
            num_warps=4,
        )
    return y.reshape(shape)
