"""Triton matrix-vector and small-batch kernels for packed codes (T=1 decode and T=2..16 speculative verify).

The analogue of the half-warp kernels in `runtime_mlx/inkling/kernels.py`. Each row's columns are cut into chunks of
CH columns with CH * k a multiple of 32 bits, so every chunk starts on a 32-bit word boundary and every bit position
inside a chunk is a compile-time constant: the kernel loads a chunk's NW code words once and extracts each 12-bit
trellis state (or k-bit Lloyd-Max index) with fixed shifts. Arithmetic is float32 FMA on CUDA cores, so results are
exact (`rel_err < 1e-6`).

Optimizations for wide GPUs (H100/B200/4090):
  - `lm8` uses CH=16 (4 uint32 words = 128-bit coalesced load).
  - `DenseStageGEMV` automatically enables split-K on shallow-M / wide-N matrices (e.g. `[256, 8192]`) to saturate
    all SMs, and uses register-shared multi-token bodies (`T=2..4` per weight load) so speculative verify decodes
    each weight tile ONCE instead of `T` times.
  - `MoESideGEMV` groups duplicate expert slots on GPU (CUDA-graph safe) when `S > 8`, decoding each unique active
    expert ONCE across all tokens routed to it (up to 4 slots per group).
"""
from __future__ import annotations

import math
import weakref

import torch
import triton
import triton.language as tl

from .formats import FMT_PARAMS
from .tuning import gpu_info, tuning_for


@triton.jit
def _word(w0, w1, w2, w3, w4, i: tl.constexpr):
    if i == 0:
        return w0
    elif i == 1:
        return w1
    elif i == 2:
        return w2
    elif i == 3:
        return w3
    else:
        return w4


@triton.jit
def _bits(w0, w1, w2, w3, w4, bit: tl.constexpr, width: tl.constexpr):
    """`width` bits starting at chunk-relative bit `bit`, from the chunk's words (uint32)."""
    wi: tl.constexpr = bit // 32
    off: tl.constexpr = bit % 32
    lo = _word(w0, w1, w2, w3, w4, wi) >> off
    if off + width > 32:
        lo = lo | (_word(w0, w1, w2, w3, w4, wi + 1) << (32 - off))
    return lo & ((1 << width) - 1)


@triton.jit
def _gemv_body_t1(
    xrow, C, S, TAB, y_base, e, rows, r_ok, M, N, c_start, c_end,
    LM: tl.constexpr, KBITS: tl.constexpr, G: tl.constexpr, LOGK: tl.constexpr, HASH: tl.constexpr,
    CH: tl.constexpr, NW: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, SW: tl.constexpr = 12,
):
    """Lean T=1 single-token GEMV body (zero extra multi-token accumulators)."""
    WPR = N * KBITS // 32
    row_base = C + (e * M + tl.where(r_ok, rows, 0).to(tl.int64)) * WPR
    acc = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
    for c0 in range(c_start, c_end, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        c_ok = c < c_end
        if LM:
            wbase = c * (CH * KBITS // 32)
        else:
            wbase = (N - CH * (c + 1)) * KBITS // 32
        ptr = row_base[:, None] + wbase[None, :]
        ok = r_ok[:, None] & c_ok[None, :]
        w0 = tl.load(ptr, mask=ok, other=0).to(tl.uint32, bitcast=True)
        w1 = tl.load(ptr + 1, mask=ok & (wbase[None, :] + 1 < WPR), other=0).to(tl.uint32, bitcast=True)
        w2 = w1
        w3 = w1
        w4 = w1
        if NW > 2:
            w2 = tl.load(ptr + 2, mask=ok & (wbase[None, :] + 2 < WPR), other=0).to(tl.uint32, bitcast=True)
            w3 = tl.load(ptr + 3, mask=ok & (wbase[None, :] + 3 < WPR), other=0).to(tl.uint32, bitcast=True)
        if NW > 4:
            w4 = tl.load(ptr + 4, mask=ok & (wbase[None, :] + 4 < WPR), other=0).to(tl.uint32, bitcast=True)
        col0 = c * CH
        for gi in tl.static_range(CH // G):
            if LM:
                idx = _bits(w0, w1, w2, w3, w4, gi * KBITS, KBITS).to(tl.int32)
                xv = tl.load(xrow + col0 + gi, mask=c_ok, other=0.0)
                acc += tl.load(TAB + idx) * xv[None, :]
            else:
                st = _bits(w0, w1, w2, w3, w4, (CH - (gi + 1) * G) * KBITS, SW)
                if HASH != 0:
                    idx = (((st.to(tl.int64) * HASH) & 0xFFFFFFFF) >> (32 - LOGK)).to(tl.int32)
                else:
                    idx = st.to(tl.int32)
                if G == 1:
                    xv = tl.load(xrow + col0 + gi, mask=c_ok, other=0.0)
                    acc += tl.load(TAB + idx).to(tl.float32) * xv[None, :]
                else:
                    packed = tl.load(TAB + idx)
                    for t in tl.static_range(G):
                        h16 = ((packed >> (16 * t)) & 0xFFFF).to(tl.int16)
                        wv = h16.to(tl.float16, bitcast=True).to(tl.float32)
                        xv = tl.load(xrow + col0 + gi * G + t, mask=c_ok, other=0.0)
                        acc += wv * xv[None, :]
    sc = tl.load(S + e * M + rows, mask=r_ok, other=0.0).to(tl.float32)
    tl.store(y_base + rows, tl.sum(acc, axis=1) * sc, mask=r_ok)


@triton.jit
def _gemv_body_t24(
    xrow, stride_xt, C, S, TAB, y_base, stride_yt, e, rows, r_ok, M, N,
    c_start, c_end,
    T_ACT: tl.constexpr, LM: tl.constexpr, KBITS: tl.constexpr, G: tl.constexpr, LOGK: tl.constexpr, HASH: tl.constexpr,
    CH: tl.constexpr, NW: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, SW: tl.constexpr = 12,
):
    """Multi-token T_ACT in 2..4 GEMV body: loads and decodes each packed weight tile ONCE."""
    WPR = N * KBITS // 32
    row_base = C + (e * M + tl.where(r_ok, rows, 0).to(tl.int64)) * WPR
    acc0 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
    acc1 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
    acc2 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
    acc3 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
    for c0 in range(c_start, c_end, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        c_ok = c < c_end
        if LM:
            wbase = c * (CH * KBITS // 32)
        else:
            wbase = (N - CH * (c + 1)) * KBITS // 32
        ptr = row_base[:, None] + wbase[None, :]
        ok = r_ok[:, None] & c_ok[None, :]
        w0 = tl.load(ptr, mask=ok, other=0).to(tl.uint32, bitcast=True)
        w1 = tl.load(ptr + 1, mask=ok & (wbase[None, :] + 1 < WPR), other=0).to(tl.uint32, bitcast=True)
        w2 = w1
        w3 = w1
        w4 = w1
        if NW > 2:
            w2 = tl.load(ptr + 2, mask=ok & (wbase[None, :] + 2 < WPR), other=0).to(tl.uint32, bitcast=True)
            w3 = tl.load(ptr + 3, mask=ok & (wbase[None, :] + 3 < WPR), other=0).to(tl.uint32, bitcast=True)
        if NW > 4:
            w4 = tl.load(ptr + 4, mask=ok & (wbase[None, :] + 4 < WPR), other=0).to(tl.uint32, bitcast=True)
        col0 = c * CH
        for gi in tl.static_range(CH // G):
            if LM:
                idx = _bits(w0, w1, w2, w3, w4, gi * KBITS, KBITS).to(tl.int32)
                wv = tl.load(TAB + idx)
                xoff = col0 + gi
                acc0 += wv * tl.load(xrow + xoff, mask=c_ok, other=0.0)[None, :]
                if T_ACT > 1:
                    acc1 += wv * tl.load(xrow + stride_xt + xoff, mask=c_ok, other=0.0)[None, :]
                if T_ACT > 2:
                    acc2 += wv * tl.load(xrow + 2 * stride_xt + xoff, mask=c_ok, other=0.0)[None, :]
                if T_ACT > 3:
                    acc3 += wv * tl.load(xrow + 3 * stride_xt + xoff, mask=c_ok, other=0.0)[None, :]
            else:
                st = _bits(w0, w1, w2, w3, w4, (CH - (gi + 1) * G) * KBITS, SW)
                if HASH != 0:
                    idx = (((st.to(tl.int64) * HASH) & 0xFFFFFFFF) >> (32 - LOGK)).to(tl.int32)
                else:
                    idx = st.to(tl.int32)
                if G == 1:
                    wv = tl.load(TAB + idx).to(tl.float32)
                    xoff = col0 + gi
                    acc0 += wv * tl.load(xrow + xoff, mask=c_ok, other=0.0)[None, :]
                    if T_ACT > 1:
                        acc1 += wv * tl.load(xrow + stride_xt + xoff, mask=c_ok, other=0.0)[None, :]
                    if T_ACT > 2:
                        acc2 += wv * tl.load(xrow + 2 * stride_xt + xoff, mask=c_ok, other=0.0)[None, :]
                    if T_ACT > 3:
                        acc3 += wv * tl.load(xrow + 3 * stride_xt + xoff, mask=c_ok, other=0.0)[None, :]
                else:
                    packed = tl.load(TAB + idx)
                    for t in tl.static_range(G):
                        h16 = ((packed >> (16 * t)) & 0xFFFF).to(tl.int16)
                        wv = h16.to(tl.float16, bitcast=True).to(tl.float32)
                        xoff = col0 + gi * G + t
                        acc0 += wv * tl.load(xrow + xoff, mask=c_ok, other=0.0)[None, :]
                        if T_ACT > 1:
                            acc1 += wv * tl.load(xrow + stride_xt + xoff, mask=c_ok, other=0.0)[None, :]
                        if T_ACT > 2:
                            acc2 += wv * tl.load(xrow + 2 * stride_xt + xoff, mask=c_ok, other=0.0)[None, :]
                        if T_ACT > 3:
                            acc3 += wv * tl.load(xrow + 3 * stride_xt + xoff, mask=c_ok, other=0.0)[None, :]
    sc = tl.load(S + e * M + rows, mask=r_ok, other=0.0).to(tl.float32)
    tl.store(y_base + rows, tl.sum(acc0, axis=1) * sc, mask=r_ok)
    if T_ACT > 1:
        tl.store(y_base + stride_yt + rows, tl.sum(acc1, axis=1) * sc, mask=r_ok)
    if T_ACT > 2:
        tl.store(y_base + 2 * stride_yt + rows, tl.sum(acc2, axis=1) * sc, mask=r_ok)
    if T_ACT > 3:
        tl.store(y_base + 3 * stride_yt + rows, tl.sum(acc3, axis=1) * sc, mask=r_ok)


@triton.jit
def _gemv_body_mt(
    xrow, stride_xt, C, S, TAB, y_base, stride_yt, e, rows, r_ok, M, N,
    c_start, c_end,
    T_ACT: tl.constexpr, LM: tl.constexpr, KBITS: tl.constexpr, G: tl.constexpr, LOGK: tl.constexpr, HASH: tl.constexpr,
    CH: tl.constexpr, NW: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, SW: tl.constexpr = 12,
):
    if T_ACT == 1:
        _gemv_body_t1(xrow, C, S, TAB, y_base, e, rows, r_ok, M, N, c_start, c_end, LM, KBITS, G, LOGK, HASH, CH, NW, BLOCK_M, BLOCK_C, SW)
    else:
        _gemv_body_t24(xrow, stride_xt, C, S, TAB, y_base, stride_yt, e, rows, r_ok, M, N, c_start, c_end,
                       T_ACT, LM, KBITS, G, LOGK, HASH, CH, NW, BLOCK_M, BLOCK_C, SW)


@triton.jit
def _gemv_body_slots(
    X, stride_x, x_div, C, S, TAB, Y, stride_y,
    s0, s1, s2, s3, e, rows, r_ok, M, N,
    LM: tl.constexpr, KBITS: tl.constexpr, G: tl.constexpr, LOGK: tl.constexpr, HASH: tl.constexpr,
    CH: tl.constexpr, NW: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, SW: tl.constexpr = 12,
):
    """Grouped MoE expert body: reads expert `e` ONCE and multiplies up to 4 routed slots `(s0, s1, s2, s3)`."""
    WPR = N * KBITS // 32
    row_base = C + (e * M + tl.where(r_ok, rows, 0).to(tl.int64)) * WPR
    NCH = N // CH
    has1 = s1 >= 0
    has2 = s2 >= 0
    has3 = s3 >= 0
    xr0 = X + (s0 // x_div).to(tl.int64) * stride_x
    xr1 = X + (tl.where(has1, s1, 0) // x_div).to(tl.int64) * stride_x
    xr2 = X + (tl.where(has2, s2, 0) // x_div).to(tl.int64) * stride_x
    xr3 = X + (tl.where(has3, s3, 0) // x_div).to(tl.int64) * stride_x
    acc0 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
    acc1 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
    acc2 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
    acc3 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
    for c0 in range(0, NCH, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        c_ok = c < NCH
        if LM:
            wbase = c * (CH * KBITS // 32)
        else:
            wbase = (N - CH * (c + 1)) * KBITS // 32
        ptr = row_base[:, None] + wbase[None, :]
        ok = r_ok[:, None] & c_ok[None, :]
        w0 = tl.load(ptr, mask=ok, other=0).to(tl.uint32, bitcast=True)
        w1 = tl.load(ptr + 1, mask=ok & (wbase[None, :] + 1 < WPR), other=0).to(tl.uint32, bitcast=True)
        w2 = w1
        w3 = w1
        w4 = w1
        if NW > 2:
            w2 = tl.load(ptr + 2, mask=ok & (wbase[None, :] + 2 < WPR), other=0).to(tl.uint32, bitcast=True)
            w3 = tl.load(ptr + 3, mask=ok & (wbase[None, :] + 3 < WPR), other=0).to(tl.uint32, bitcast=True)
        if NW > 4:
            w4 = tl.load(ptr + 4, mask=ok & (wbase[None, :] + 4 < WPR), other=0).to(tl.uint32, bitcast=True)
        col0 = c * CH
        for gi in tl.static_range(CH // G):
            if LM:
                idx = _bits(w0, w1, w2, w3, w4, gi * KBITS, KBITS).to(tl.int32)
                wv = tl.load(TAB + idx)
                xoff = col0 + gi
                acc0 += wv * tl.load(xr0 + xoff, mask=c_ok, other=0.0)[None, :]
                if has1:
                    acc1 += wv * tl.load(xr1 + xoff, mask=c_ok, other=0.0)[None, :]
                if has2:
                    acc2 += wv * tl.load(xr2 + xoff, mask=c_ok, other=0.0)[None, :]
                if has3:
                    acc3 += wv * tl.load(xr3 + xoff, mask=c_ok, other=0.0)[None, :]
            else:
                st = _bits(w0, w1, w2, w3, w4, (CH - (gi + 1) * G) * KBITS, SW)
                if HASH != 0:
                    idx = (((st.to(tl.int64) * HASH) & 0xFFFFFFFF) >> (32 - LOGK)).to(tl.int32)
                else:
                    idx = st.to(tl.int32)
                if G == 1:
                    wv = tl.load(TAB + idx).to(tl.float32)
                    xoff = col0 + gi
                    acc0 += wv * tl.load(xr0 + xoff, mask=c_ok, other=0.0)[None, :]
                    if has1:
                        acc1 += wv * tl.load(xr1 + xoff, mask=c_ok, other=0.0)[None, :]
                    if has2:
                        acc2 += wv * tl.load(xr2 + xoff, mask=c_ok, other=0.0)[None, :]
                    if has3:
                        acc3 += wv * tl.load(xr3 + xoff, mask=c_ok, other=0.0)[None, :]
                else:
                    packed = tl.load(TAB + idx)
                    for t in tl.static_range(G):
                        h16 = ((packed >> (16 * t)) & 0xFFFF).to(tl.int16)
                        wv = h16.to(tl.float16, bitcast=True).to(tl.float32)
                        xoff = col0 + gi * G + t
                        acc0 += wv * tl.load(xr0 + xoff, mask=c_ok, other=0.0)[None, :]
                        if has1:
                            acc1 += wv * tl.load(xr1 + xoff, mask=c_ok, other=0.0)[None, :]
                        if has2:
                            acc2 += wv * tl.load(xr2 + xoff, mask=c_ok, other=0.0)[None, :]
                        if has3:
                            acc3 += wv * tl.load(xr3 + xoff, mask=c_ok, other=0.0)[None, :]
    sc = tl.load(S + e * M + rows, mask=r_ok, other=0.0).to(tl.float32)
    tl.store(Y + s0.to(tl.int64) * stride_y + rows, tl.sum(acc0, axis=1) * sc, mask=r_ok)
    if has1:
        tl.store(Y + s1.to(tl.int64) * stride_y + rows, tl.sum(acc1, axis=1) * sc, mask=r_ok)
    if has2:
        tl.store(Y + s2.to(tl.int64) * stride_y + rows, tl.sum(acc2, axis=1) * sc, mask=r_ok)
    if has3:
        tl.store(Y + s3.to(tl.int64) * stride_y + rows, tl.sum(acc3, axis=1) * sc, mask=r_ok)


@triton.jit
def _gemv_nvfp4_body(xrow, C, SB, OUTER, E2M1, E4M3, Y, slot, e, rows, r_ok, M, N, stride_y,
                     BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr):
    """NVFP4 expert `e`: `Y[slot, rows] = outer[e] * sum_b e4m3(SB[b]) * sum_j e2m1(nibble_j) x_j`."""
    WPR = N // 8
    SPR = N // 16
    r64 = (e * M + tl.where(r_ok, rows, 0).to(tl.int64))
    wbase = C + r64 * WPR
    sbase = SB + r64 * SPR
    acc = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
    for c0 in range(0, SPR, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        c_ok = c < SPR
        ok = r_ok[:, None] & c_ok[None, :]
        w0 = tl.load(wbase[:, None] + 2 * c[None, :], mask=ok, other=0).to(tl.uint32, bitcast=True)
        w1 = tl.load(wbase[:, None] + 2 * c[None, :] + 1, mask=ok, other=0).to(tl.uint32, bitcast=True)
        bs = tl.load(E4M3 + (tl.load(sbase[:, None] + c[None, :], mask=ok, other=0).to(tl.int32) & 0xFF))
        part = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
        for j in tl.static_range(16):
            if j < 8:
                nib = (w0 >> (4 * j)) & 15
            else:
                nib = (w1 >> (4 * (j - 8))) & 15
            xv = tl.load(xrow + c * 16 + j, mask=c_ok, other=0.0)
            part += tl.load(E2M1 + nib.to(tl.int32)) * xv[None, :]
        acc += part * bs
    y = tl.sum(acc, axis=1) * tl.load(OUTER + e).to(tl.float32)
    tl.store(Y + slot * stride_y + rows, y, mask=r_ok)


@triton.jit
def _gemv_nvfp4_slots(XR, stride_xr, x_div, C, SB, OUTER, E2M1, E4M3, Y, stride_y,
                      s0, s1, s2, s3, e, rows, r_ok, M, N, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr):
    """Grouped NVFP4 expert body: reads NVFP4 expert `e` ONCE for up to 4 routed slots."""
    WPR = N // 8
    SPR = N // 16
    r64 = (e * M + tl.where(r_ok, rows, 0).to(tl.int64))
    wbase = C + r64 * WPR
    sbase = SB + r64 * SPR
    has1 = s1 >= 0
    has2 = s2 >= 0
    has3 = s3 >= 0
    xr0 = XR + (s0 // x_div).to(tl.int64) * stride_xr
    xr1 = XR + (tl.where(has1, s1, 0) // x_div).to(tl.int64) * stride_xr
    xr2 = XR + (tl.where(has2, s2, 0) // x_div).to(tl.int64) * stride_xr
    xr3 = XR + (tl.where(has3, s3, 0) // x_div).to(tl.int64) * stride_xr
    acc0 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
    acc1 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
    acc2 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
    acc3 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
    for c0 in range(0, SPR, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        c_ok = c < SPR
        ok = r_ok[:, None] & c_ok[None, :]
        w0 = tl.load(wbase[:, None] + 2 * c[None, :], mask=ok, other=0).to(tl.uint32, bitcast=True)
        w1 = tl.load(wbase[:, None] + 2 * c[None, :] + 1, mask=ok, other=0).to(tl.uint32, bitcast=True)
        bs = tl.load(E4M3 + (tl.load(sbase[:, None] + c[None, :], mask=ok, other=0).to(tl.int32) & 0xFF))
        p0 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
        p1 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
        p2 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
        p3 = tl.zeros((BLOCK_M, BLOCK_C), tl.float32)
        for j in tl.static_range(16):
            nib = ((w0 >> (4 * j)) & 15) if j < 8 else ((w1 >> (4 * (j - 8))) & 15)
            wv = tl.load(E2M1 + nib.to(tl.int32))
            xoff = c * 16 + j
            p0 += wv * tl.load(xr0 + xoff, mask=c_ok, other=0.0)[None, :]
            if has1:
                p1 += wv * tl.load(xr1 + xoff, mask=c_ok, other=0.0)[None, :]
            if has2:
                p2 += wv * tl.load(xr2 + xoff, mask=c_ok, other=0.0)[None, :]
            if has3:
                p3 += wv * tl.load(xr3 + xoff, mask=c_ok, other=0.0)[None, :]
        acc0 += p0 * bs
        if has1:
            acc1 += p1 * bs
        if has2:
            acc2 += p2 * bs
        if has3:
            acc3 += p3 * bs
    out_sc = tl.load(OUTER + e).to(tl.float32)
    tl.store(Y + s0.to(tl.int64) * stride_y + rows, tl.sum(acc0, axis=1) * out_sc, mask=r_ok)
    if has1:
        tl.store(Y + s1.to(tl.int64) * stride_y + rows, tl.sum(acc1, axis=1) * out_sc, mask=r_ok)
    if has2:
        tl.store(Y + s2.to(tl.int64) * stride_y + rows, tl.sum(acc2, axis=1) * out_sc, mask=r_ok)
    if has3:
        tl.store(Y + s3.to(tl.int64) * stride_y + rows, tl.sum(acc3, axis=1) * out_sc, mask=r_ok)


@triton.jit
def _nvfp4_gemv_kernel(X, C, SB, OUTER, E2M1, E4M3, Y, EIDS, M, N, x_div, stride_x, stride_y,
                       BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_m = tl.program_id(0)
    slot = tl.program_id(1)
    e = tl.load(EIDS + slot).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_ok = rows < M
    if e < 0:
        tl.store(Y + slot * stride_y + rows, tl.zeros((BLOCK_M,), tl.float32), mask=r_ok)
        return
    xrow = X + (slot // x_div).to(tl.int64) * stride_x
    _gemv_nvfp4_body(xrow, C, SB, OUTER, E2M1, E4M3, Y, slot, e, rows, r_ok, M, N, stride_y, BLOCK_M, BLOCK_C)


@triton.jit
def _packed_gemv_kernel(
    X, C, S, TAB, Y, EIDS,
    M, N, x_div, stride_x, stride_y,
    LM: tl.constexpr, KBITS: tl.constexpr, G: tl.constexpr, LOGK: tl.constexpr, HASH: tl.constexpr,
    CH: tl.constexpr, NW: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, ZERO_SKIPPED: tl.constexpr,
    SW: tl.constexpr,
):
    slot = tl.program_id(0)
    pid_m = tl.program_id(1)
    e = tl.load(EIDS + slot).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_ok = rows < M
    if e < 0:
        if ZERO_SKIPPED:
            tl.store(Y + slot * stride_y + rows, tl.zeros((BLOCK_M,), tl.float32), mask=r_ok)
        return
    xrow = X + (slot // x_div).to(tl.int64) * stride_x
    _gemv_body_mt(
        xrow, 0, C, S, TAB, Y + slot.to(tl.int64) * stride_y, 0, e, rows, r_ok, M, N, 0, N // CH,
        1, LM, KBITS, G, LOGK, HASH, CH, NW, BLOCK_M, BLOCK_C, SW,
    )


@triton.jit
def _pack_moe_groups_kernel(EIDS, G_EID, G_SLOTS, S):
    """Packs `S <= 64` expert slots into unique-expert groups of up to 4 slots each (1-block, L1-resident, graph-safe)."""
    n_g = 0
    for i in range(0, S):
        e = tl.load(EIDS + i)
        tl.store(G_EID + i, -1)
        tl.store(G_SLOTS + i * 4 + 0, -1)
        tl.store(G_SLOTS + i * 4 + 1, -1)
        tl.store(G_SLOTS + i * 4 + 2, -1)
        tl.store(G_SLOTS + i * 4 + 3, -1)
        if e >= 0:
            placed = 0
            for g in range(0, n_g):
                if placed == 0:
                    ge = tl.load(G_EID + g)
                    if ge == e:
                        if tl.load(G_SLOTS + g * 4 + 3) < 0:
                            if tl.load(G_SLOTS + g * 4 + 1) < 0:
                                tl.store(G_SLOTS + g * 4 + 1, i)
                            elif tl.load(G_SLOTS + g * 4 + 2) < 0:
                                tl.store(G_SLOTS + g * 4 + 2, i)
                            else:
                                tl.store(G_SLOTS + g * 4 + 3, i)
                            placed = 1
            if placed == 0:
                tl.store(G_EID + n_g, e)
                tl.store(G_SLOTS + n_g * 4 + 0, i)
                n_g += 1


@triton.jit
def _moe_gemv_kernel(
    X, EIDS, SLAB_OF, LOC_OF, Y,
    C0, S0, T0, C1, S1, T1, C2, S2, T2, C3, S3, T3,
    XR, CN, SN, ON, E2M1, E4M3, stride_xr,
    M, N, x_div, stride_x, stride_y,
    K0: tl.constexpr, G0: tl.constexpr, L0: tl.constexpr, H0: tl.constexpr, CH0: tl.constexpr, NW0: tl.constexpr, SW0: tl.constexpr,
    K1: tl.constexpr, G1: tl.constexpr, L1: tl.constexpr, H1: tl.constexpr, CH1: tl.constexpr, NW1: tl.constexpr, SW1: tl.constexpr,
    K2: tl.constexpr, G2: tl.constexpr, L2: tl.constexpr, H2: tl.constexpr, CH2: tl.constexpr, NW2: tl.constexpr, SW2: tl.constexpr,
    K3: tl.constexpr, G3: tl.constexpr, L3: tl.constexpr, H3: tl.constexpr, CH3: tl.constexpr, NW3: tl.constexpr, SW3: tl.constexpr,
    GROUPS: tl.constexpr, NSLAB: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, HAS_NV: tl.constexpr,
):
    pid_m = tl.program_id(0)
    slot = tl.program_id(1)
    if GROUPS > 1:
        blocks_per_group = tl.cdiv(M, BLOCK_M)
        group = pid_m // blocks_per_group
        pid_m = pid_m % blocks_per_group
        Y += group * M
    else:
        group = 0
    eid = tl.load(EIDS + slot) * GROUPS + group
    j = tl.load(SLAB_OF + eid)
    e = tl.load(LOC_OF + eid).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_ok = rows < M
    xrow = X + (slot // x_div).to(tl.int64) * stride_x
    y_slot = Y + slot.to(tl.int64) * stride_y
    if j == 0:
        if NSLAB > 0:
            _gemv_body_mt(xrow, 0, C0, S0, T0, y_slot, 0, e, rows, r_ok, M, N, 0, N // CH0, 1, False, K0, G0, L0, H0, CH0, NW0, BLOCK_M, BLOCK_C, SW0)
    elif j == 1:
        if NSLAB > 1:
            _gemv_body_mt(xrow, 0, C1, S1, T1, y_slot, 0, e, rows, r_ok, M, N, 0, N // CH1, 1, False, K1, G1, L1, H1, CH1, NW1, BLOCK_M, BLOCK_C, SW1)
    elif j == 2:
        if NSLAB > 2:
            _gemv_body_mt(xrow, 0, C2, S2, T2, y_slot, 0, e, rows, r_ok, M, N, 0, N // CH2, 1, False, K2, G2, L2, H2, CH2, NW2, BLOCK_M, BLOCK_C, SW2)
    elif j == 3:
        if NSLAB > 3:
            _gemv_body_mt(xrow, 0, C3, S3, T3, y_slot, 0, e, rows, r_ok, M, N, 0, N // CH3, 1, False, K3, G3, L3, H3, CH3, NW3, BLOCK_M, BLOCK_C, SW3)
    else:
        if HAS_NV:
            xr = XR + (slot // x_div).to(tl.int64) * stride_xr
            _gemv_nvfp4_body(xr, CN, SN, ON, E2M1, E4M3, Y, slot, e, rows, r_ok, M, N, stride_y, BLOCK_M, 8)


@triton.jit
def _moe_gemv_grouped_kernel(
    X, G_EID, G_SLOTS, SLAB_OF, LOC_OF, Y,
    C0, S0, T0, C1, S1, T1, C2, S2, T2, C3, S3, T3,
    XR, CN, SN, ON, E2M1, E4M3, stride_xr,
    M, N, x_div, stride_x, stride_y,
    K0: tl.constexpr, G0: tl.constexpr, L0: tl.constexpr, H0: tl.constexpr, CH0: tl.constexpr, NW0: tl.constexpr, SW0: tl.constexpr,
    K1: tl.constexpr, G1: tl.constexpr, L1: tl.constexpr, H1: tl.constexpr, CH1: tl.constexpr, NW1: tl.constexpr, SW1: tl.constexpr,
    K2: tl.constexpr, G2: tl.constexpr, L2: tl.constexpr, H2: tl.constexpr, CH2: tl.constexpr, NW2: tl.constexpr, SW2: tl.constexpr,
    K3: tl.constexpr, G3: tl.constexpr, L3: tl.constexpr, H3: tl.constexpr, CH3: tl.constexpr, NW3: tl.constexpr, SW3: tl.constexpr,
    GROUPS: tl.constexpr, NSLAB: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, HAS_NV: tl.constexpr,
):
    """Unique-expert grouped MoE kernel: each unique active expert is loaded ONCE for up to 4 routed slots."""
    pid_m = tl.program_id(0)
    g = tl.program_id(1)
    raw_eid = tl.load(G_EID + g)
    if raw_eid < 0:
        return
    if GROUPS > 1:
        blocks_per_group = tl.cdiv(M, BLOCK_M)
        group = pid_m // blocks_per_group
        pid_m = pid_m % blocks_per_group
        Y += group * M
    else:
        group = 0
    eid = raw_eid * GROUPS + group
    j = tl.load(SLAB_OF + eid)
    e = tl.load(LOC_OF + eid).to(tl.int64)
    s0 = tl.load(G_SLOTS + g * 4 + 0)
    s1 = tl.load(G_SLOTS + g * 4 + 1)
    s2 = tl.load(G_SLOTS + g * 4 + 2)
    s3 = tl.load(G_SLOTS + g * 4 + 3)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_ok = rows < M
    if j == 0:
        if NSLAB > 0:
            _gemv_body_slots(X, stride_x, x_div, C0, S0, T0, Y, stride_y, s0, s1, s2, s3, e, rows, r_ok, M, N, False, K0, G0, L0, H0, CH0, NW0, BLOCK_M, BLOCK_C, SW0)
    elif j == 1:
        if NSLAB > 1:
            _gemv_body_slots(X, stride_x, x_div, C1, S1, T1, Y, stride_y, s0, s1, s2, s3, e, rows, r_ok, M, N, False, K1, G1, L1, H1, CH1, NW1, BLOCK_M, BLOCK_C, SW1)
    elif j == 2:
        if NSLAB > 2:
            _gemv_body_slots(X, stride_x, x_div, C2, S2, T2, Y, stride_y, s0, s1, s2, s3, e, rows, r_ok, M, N, False, K2, G2, L2, H2, CH2, NW2, BLOCK_M, BLOCK_C, SW2)
    elif j == 3:
        if NSLAB > 3:
            _gemv_body_slots(X, stride_x, x_div, C3, S3, T3, Y, stride_y, s0, s1, s2, s3, e, rows, r_ok, M, N, False, K3, G3, L3, H3, CH3, NW3, BLOCK_M, BLOCK_C, SW3)
    else:
        if HAS_NV:
            _gemv_nvfp4_slots(XR, stride_xr, x_div, CN, SN, ON, E2M1, E4M3, Y, stride_y, s0, s1, s2, s3, e, rows, r_ok, M, N, BLOCK_M, 8)


def _chunk(fmt: str):
    if fmt.startswith("lm"):
        k = int(fmt[2:])
        return k, 1, 2, 0, {4: 16, 5: 32, 6: 16, 8: 8}[k]  # CH*k must be a multiple of 32 (lm5: 32*5=160b=5w)
    k, g, K, hm = FMT_PARAMS[fmt]
    return k, g, K, hm, {1: 32, 2: 16, 3: 32, 4: 8}[k]


_MT_CACHE: dict[int, tuple] = {}


def rtr_multitable(lut: torch.Tensor, k: int, g: int) -> torch.Tensor:
    ent = _MT_CACHE.get(id(lut))
    if ent is None or ent[0]() is not lut:
        ent = _MT_CACHE[id(lut)] = (weakref.ref(lut), {})
    per_lut = ent[1]
    if (k, g) not in per_lut:
        vals = lut.reshape(4096).to(torch.float16)
        idx = torch.arange(1 << (12 + (g - 1) * k), device=lut.device)
        per_lut[(k, g)] = torch.stack([vals[(idx >> ((g - 1 - t) * k)) & 4095] for t in range(g)], dim=-1).contiguous()
    return per_lut[(k, g)]


def gemv_spec(fmt: str, table: torch.Tensor):
    k, g, K, hm, CH = _chunk(fmt)
    lm = fmt.startswith("lm")
    sw = k if lm else 12
    mt = tuning_for(table.device).multitable if table.is_cuda else {}
    if not lm and fmt in mt:
        g = mt[fmt]
        sw = 12 + (g - 1) * k
        table = rtr_multitable(table, k, g)
    if not lm and g > 1:
        table = table.to(torch.float16).contiguous().view(torch.int32 if g == 2 else torch.int64)
    span = (CH * k - k * (1 if lm else g)) + sw
    nw = 5 if span > 128 else (4 if span > 64 else 2)
    return lm, k, g, int(round(math.log2(K))), hm, CH, nw, sw, table


def packed_gemv(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    fmt: str,
    m: int,
    n: int,
    table: torch.Tensor,
    expert_ids: torch.Tensor | None = None,
    x_div: int = 1,
    out: torch.Tensor | None = None,
    BLOCK_M: int | None = None,
    BLOCK_C: int | None = None,
    num_warps: int | None = None,
    zero_skipped: bool = True,
    num_stages: int | None = None,
) -> torch.Tensor:
    lm, k, g, logk, hm, CH, nw, sw, table = gemv_spec(fmt, table)
    fam = {"ht": "ht", "rt": "rt"}.get(fmt[:2], fmt)
    bm, bc, nwarp, nst = tuning_for(x.device).gemv_cfg(f"single:{fam}")
    BLOCK_M, BLOCK_C = BLOCK_M or bm, BLOCK_C or bc
    num_warps, num_stages = num_warps or nwarp, num_stages or nst
    assert (n * k) % 32 == 0 and n % CH == 0, (fmt, n)
    if expert_ids is None:
        expert_ids = torch.zeros(x.shape[0], dtype=torch.int32, device=x.device)
    S = expert_ids.numel()
    y = out if out is not None else torch.empty(S, m, dtype=torch.float32, device=x.device)
    cw = codes.view(torch.int32) if codes.dtype == torch.uint8 else codes
    with torch.cuda.device(x.device):
        _packed_gemv_kernel[(S, triton.cdiv(m, BLOCK_M))](
            x, cw, scales, table, y, expert_ids,
            m, n, x_div, x.stride(0), y.stride(0),
            LM=lm, KBITS=k, G=g, LOGK=logk, HASH=hm, SW=sw,
            CH=CH, NW=nw, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, ZERO_SKIPPED=zero_skipped, num_warps=num_warps, num_stages=num_stages,
        )
    return y


class MoESideGEMV:
    """One launch for all experts of an MoE side; automatically uses unique-expert grouping for `S > 8`."""

    NV_SLAB = 4

    def __init__(self, slabs, slab_of: torch.Tensor, loc_of: torch.Tensor, m: int, n: int, BLOCK_M: int | None = None,
                 BLOCK_C: int | None = None, nvfp4=None, num_warps: int | None = None, num_stages: int | None = None,
                 groups: int = 1):
        assert len(slabs) <= 4 and (slabs or nvfp4 is not None)
        bm, bc, nwarp, nst = tuning_for(slab_of.device).gemv_cfg("moe")
        self.m, self.n, self.BLOCK_M, self.BLOCK_C = m, n, BLOCK_M or bm, BLOCK_C or bc
        self.groups = groups
        self.group_rows = m // groups
        self.num_warps, self.num_stages = num_warps or nwarp, num_stages or nst
        self.slab_of, self.loc_of = slab_of.to(torch.int32).contiguous(), loc_of.to(torch.int32).contiguous()
        self.ptrs, self.consts = [], {}
        self.has_nv = nvfp4 is not None
        if self.has_nv:
            from .formats import nvfp4_tables

            assert n % 16 == 0, n
            nc, nsb, nout = nvfp4
            self.nv = [nc.view(torch.int32).reshape(nc.shape[0], m, n // 8), nsb.contiguous(), nout.float().contiguous(),
                       *nvfp4_tables(nc.device)]
        for i in range(4):
            if slabs:
                fmt, codes, scales, lut = slabs[min(i, len(slabs) - 1)]
                lm, k, g, logk, hm, CH, nw, sw, table = gemv_spec(fmt, lut)
                assert (n * k) % 32 == 0 and n % CH == 0, (fmt, n)
                self.ptrs += [codes, scales, table]
            else:
                k, g, logk, hm, CH, nw, sw = 2, 4, 9, 0, 16, 2, 12
                self.ptrs += [self.nv[0], self.nv[2], self.nv[2]]
            self.consts.update({f"K{i}": k, f"G{i}": g, f"L{i}": logk, f"H{i}": hm, f"CH{i}": CH, f"NW{i}": nw, f"SW{i}": sw})
        self.nslab = len(slabs)
        if not self.has_nv:
            self.nv = [self.ptrs[0], self.ptrs[1], self.ptrs[1], self.ptrs[1], self.ptrs[1]]
        self.cuda_c = None  # the experimental CUDA C decode kernel (moe_cuda.py)
        from . import moe_cuda

        if moe_cuda.enabled():
            try:
                self.cuda_c = moe_cuda.MoESideCUDA(slabs, self.slab_of, self.loc_of, m, n, nvfp4=nvfp4, groups=groups)
            except (AssertionError, KeyError):  # a format or shape the CUDA C kernel lacks (e.g. Qwen4's lm4): Triton
                self.cuda_c = None

    def __call__(self, x: torch.Tensor, eids: torch.Tensor, x_div: int, out: torch.Tensor | None = None,
                 x_raw: torch.Tensor | None = None) -> torch.Tensor:
        S = eids.numel()
        y = out if out is not None else torch.empty(S, self.m, dtype=torch.float32, device=x.device)
        if self.has_nv:
            assert x_raw is not None, "this side has NVFP4 experts: pass x_raw (the unrotated activation)"
        xr = x_raw if x_raw is not None else x
        if self.cuda_c is not None:
            return self.cuda_c(x, eids, x_div, out=y, x_raw=x_raw)
        grid_m = self.groups * triton.cdiv(self.group_rows, self.BLOCK_M)
        with torch.cuda.device(x.device):
            _moe_gemv_kernel[(grid_m, S)](
                x, eids, self.slab_of, self.loc_of, y, *self.ptrs, xr, *self.nv, xr.stride(0),
                self.group_rows, self.n, x_div, x.stride(0), y.stride(0),
                GROUPS=self.groups, NSLAB=self.nslab, BLOCK_M=self.BLOCK_M, BLOCK_C=self.BLOCK_C, HAS_NV=self.has_nv,
                num_warps=self.num_warps, num_stages=self.num_stages, **self.consts,
            )
        return y


def nvfp4_gemv(x, codes, block_scales, outer, m: int, n: int, expert_ids, x_div: int = 1, out=None,
               BLOCK_M: int | None = None, BLOCK_C: int | None = None, num_warps: int | None = None, num_stages: int | None = None):
    from .formats import nvfp4_tables

    S = expert_ids.numel()
    bm, bc, nwarp, nst = tuning_for(x.device).gemv_cfg("single:nvfp4")
    BLOCK_M, BLOCK_C, num_warps, num_stages = BLOCK_M or bm, BLOCK_C or bc, num_warps or nwarp, num_stages or nst
    y = out if out is not None else torch.empty(S, m, dtype=torch.float32, device=x.device)
    e2, e4 = nvfp4_tables(x.device)
    with torch.cuda.device(x.device):
        _nvfp4_gemv_kernel[(triton.cdiv(m, BLOCK_M), S)](
            x, codes.view(torch.int32), block_scales, outer.float(), e2, e4, y, expert_ids,
            m, n, x_div, x.stride(0), y.stride(0), BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, num_warps=num_warps, num_stages=num_stages)
    return y


@triton.jit
def _dense_stage_mt_kernel(
    X, Y, N, stride_x, stride_xt, stride_yt, stride_ysk,
    C0, S0, T0, M0, RB0, XR0, YO0,
    C1, S1, T1, M1, RB1, XR1, YO1,
    C2, S2, T2, M2, RB2, XR2, YO2,
    C3, S3, T3, M3, RB3, XR3, YO3,
    C4, S4, T4, M4, RB4, XR4, YO4,
    C5, S5, T5, M5, RB5, XR5, YO5,
    C6, S6, T6, M6, RB6, XR6, YO6,
    C7, S7, T7, M7, RB7, XR7, YO7,
    LM0: tl.constexpr, K0: tl.constexpr, G0: tl.constexpr, L0: tl.constexpr, H0: tl.constexpr, CH0: tl.constexpr, NW0: tl.constexpr, SW0: tl.constexpr,
    LM1: tl.constexpr, K1: tl.constexpr, G1: tl.constexpr, L1: tl.constexpr, H1: tl.constexpr, CH1: tl.constexpr, NW1: tl.constexpr, SW1: tl.constexpr,
    LM2: tl.constexpr, K2: tl.constexpr, G2: tl.constexpr, L2: tl.constexpr, H2: tl.constexpr, CH2: tl.constexpr, NW2: tl.constexpr, SW2: tl.constexpr,
    LM3: tl.constexpr, K3: tl.constexpr, G3: tl.constexpr, L3: tl.constexpr, H3: tl.constexpr, CH3: tl.constexpr, NW3: tl.constexpr, SW3: tl.constexpr,
    LM4: tl.constexpr, K4: tl.constexpr, G4: tl.constexpr, L4: tl.constexpr, H4: tl.constexpr, CH4: tl.constexpr, NW4: tl.constexpr, SW4: tl.constexpr,
    LM5: tl.constexpr, K5: tl.constexpr, G5: tl.constexpr, L5: tl.constexpr, H5: tl.constexpr, CH5: tl.constexpr, NW5: tl.constexpr, SW5: tl.constexpr,
    LM6: tl.constexpr, K6: tl.constexpr, G6: tl.constexpr, L6: tl.constexpr, H6: tl.constexpr, CH6: tl.constexpr, NW6: tl.constexpr, SW6: tl.constexpr,
    LM7: tl.constexpr, K7: tl.constexpr, G7: tl.constexpr, L7: tl.constexpr, H7: tl.constexpr, CH7: tl.constexpr, NW7: tl.constexpr, SW7: tl.constexpr,
    NSEG: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, T_ACT: tl.constexpr, SPLIT_K: tl.constexpr,
):
    """Fused multi-matrix dense stage supporting register-shared `T_ACT in 1..4` and `SPLIT_K >= 1`."""
    sk = tl.program_id(0)
    pid = tl.program_id(1)
    y_sk = Y + sk.to(tl.int64) * stride_ysk
    if pid < RB0:
        if NSEG > 0:
            rows = (pid - 0) * BLOCK_M + tl.arange(0, BLOCK_M)
            r_ok = rows < M0
            nch = N // CH0
            step = tl.cdiv(nch, SPLIT_K)
            c0 = sk * step
            c1 = tl.minimum(c0 + step, nch)
            _gemv_body_mt(X + XR0 * stride_x, stride_xt, C0, S0, T0, y_sk + YO0, stride_yt, 0, rows, r_ok, M0, N, c0, c1,
                          T_ACT, LM0, K0, G0, L0, H0, CH0, NW0, BLOCK_M, BLOCK_C, SW0)
    elif pid < RB1:
        if NSEG > 1:
            rows = (pid - RB0) * BLOCK_M + tl.arange(0, BLOCK_M)
            r_ok = rows < M1
            nch = N // CH1
            step = tl.cdiv(nch, SPLIT_K)
            c0 = sk * step
            c1 = tl.minimum(c0 + step, nch)
            _gemv_body_mt(X + XR1 * stride_x, stride_xt, C1, S1, T1, y_sk + YO1, stride_yt, 0, rows, r_ok, M1, N, c0, c1,
                          T_ACT, LM1, K1, G1, L1, H1, CH1, NW1, BLOCK_M, BLOCK_C, SW1)
    elif pid < RB2:
        if NSEG > 2:
            rows = (pid - RB1) * BLOCK_M + tl.arange(0, BLOCK_M)
            r_ok = rows < M2
            nch = N // CH2
            step = tl.cdiv(nch, SPLIT_K)
            c0 = sk * step
            c1 = tl.minimum(c0 + step, nch)
            _gemv_body_mt(X + XR2 * stride_x, stride_xt, C2, S2, T2, y_sk + YO2, stride_yt, 0, rows, r_ok, M2, N, c0, c1,
                          T_ACT, LM2, K2, G2, L2, H2, CH2, NW2, BLOCK_M, BLOCK_C, SW2)
    elif pid < RB3:
        if NSEG > 3:
            rows = (pid - RB2) * BLOCK_M + tl.arange(0, BLOCK_M)
            r_ok = rows < M3
            nch = N // CH3
            step = tl.cdiv(nch, SPLIT_K)
            c0 = sk * step
            c1 = tl.minimum(c0 + step, nch)
            _gemv_body_mt(X + XR3 * stride_x, stride_xt, C3, S3, T3, y_sk + YO3, stride_yt, 0, rows, r_ok, M3, N, c0, c1,
                          T_ACT, LM3, K3, G3, L3, H3, CH3, NW3, BLOCK_M, BLOCK_C, SW3)
    elif pid < RB4:
        if NSEG > 4:
            rows = (pid - RB3) * BLOCK_M + tl.arange(0, BLOCK_M)
            r_ok = rows < M4
            nch = N // CH4
            step = tl.cdiv(nch, SPLIT_K)
            c0 = sk * step
            c1 = tl.minimum(c0 + step, nch)
            _gemv_body_mt(X + XR4 * stride_x, stride_xt, C4, S4, T4, y_sk + YO4, stride_yt, 0, rows, r_ok, M4, N, c0, c1,
                          T_ACT, LM4, K4, G4, L4, H4, CH4, NW4, BLOCK_M, BLOCK_C, SW4)
    elif pid < RB5:
        if NSEG > 5:
            rows = (pid - RB4) * BLOCK_M + tl.arange(0, BLOCK_M)
            r_ok = rows < M5
            nch = N // CH5
            step = tl.cdiv(nch, SPLIT_K)
            c0 = sk * step
            c1 = tl.minimum(c0 + step, nch)
            _gemv_body_mt(X + XR5 * stride_x, stride_xt, C5, S5, T5, y_sk + YO5, stride_yt, 0, rows, r_ok, M5, N, c0, c1,
                          T_ACT, LM5, K5, G5, L5, H5, CH5, NW5, BLOCK_M, BLOCK_C, SW5)
    elif pid < RB6:
        if NSEG > 6:
            rows = (pid - RB5) * BLOCK_M + tl.arange(0, BLOCK_M)
            r_ok = rows < M6
            nch = N // CH6
            step = tl.cdiv(nch, SPLIT_K)
            c0 = sk * step
            c1 = tl.minimum(c0 + step, nch)
            _gemv_body_mt(X + XR6 * stride_x, stride_xt, C6, S6, T6, y_sk + YO6, stride_yt, 0, rows, r_ok, M6, N, c0, c1,
                          T_ACT, LM6, K6, G6, L6, H6, CH6, NW6, BLOCK_M, BLOCK_C, SW6)
    elif pid < RB7:
        if NSEG > 7:
            rows = (pid - RB6) * BLOCK_M + tl.arange(0, BLOCK_M)
            r_ok = rows < M7
            nch = N // CH7
            step = tl.cdiv(nch, SPLIT_K)
            c0 = sk * step
            c1 = tl.minimum(c0 + step, nch)
            _gemv_body_mt(X + XR7 * stride_x, stride_xt, C7, S7, T7, y_sk + YO7, stride_yt, 0, rows, r_ok, M7, N, c0, c1,
                          T_ACT, LM7, K7, G7, L7, H7, CH7, NW7, BLOCK_M, BLOCK_C, SW7)


class DenseStageGEMV:
    """Small-batch (`T=1..16`) GEMV of up to 8 packed matrices sharing input width N, with automatic split-K and
    register-shared `T=2..4` multi-token decoding."""

    def __init__(self, mats, n: int, x_rows, BLOCK_M: int | None = None, BLOCK_C: int | None = None,
                 num_warps: int | None = None, num_stages: int | None = None, split_k: int | None = None):
        assert 1 <= len(mats) <= 8
        dev = mats[0][2].device
        bm, bc, nwarp, nst = tuning_for(dev).gemv_cfg("dense")
        self.n, self.BLOCK_M, self.BLOCK_C = n, BLOCK_M or bm, BLOCK_C or bc
        self.num_warps, self.num_stages = num_warps or nwarp, num_stages or nst
        BLOCK_M = self.BLOCK_M
        self.ms = [m for _, m, _, _, _ in mats]
        self.offsets = [sum(self.ms[:i]) for i in range(len(mats))]
        self.total = sum(self.ms)
        self.args, self.consts = [], {}
        rb = 0
        min_nch = 10**9
        for i in range(8):
            fmt, m, codes, scales, table = mats[min(i, len(mats) - 1)]
            lm, k, g, logk, hm, CH, nw, sw, table = gemv_spec(fmt, table)
            assert (n * k) % 32 == 0 and n % CH == 0, (fmt, n)
            cw = codes.view(torch.int32) if codes.dtype == torch.uint8 else codes
            if i < len(mats):
                rb += triton.cdiv(m, BLOCK_M)
                min_nch = min(min_nch, n // CH)
            self.args += [cw, scales, table, m, rb, x_rows[min(i, len(mats) - 1)], self.offsets[min(i, len(mats) - 1)]]
            self.consts.update({f"LM{i}": lm, f"K{i}": k, f"G{i}": g, f"L{i}": logk, f"H{i}": hm,
                                f"CH{i}": CH, f"NW{i}": nw, f"SW{i}": sw})
        self.blocks = rb
        self.nseg = len(mats)
        if split_k is not None:
            self.split_k = int(split_k)
        elif dev.type == "cuda" and self.blocks < gpu_info(dev).sms // 2 and n >= 1024 and min_nch >= 32:
            sms = gpu_info(dev).sms
            sk = 1
            while sk < 16 and self.blocks * (sk * 2) <= max(sms * 2, 128) and min_nch // (sk * 2) >= 16:
                sk *= 2
            self.split_k = sk
        else:
            self.split_k = 1

        from .nvrtc import enabled

        self.cuda_c = None  # the experimental CUDA C stage kernel (dense_cuda.py)
        if enabled():
            from .dense_cuda import DenseStageCUDA

            try:
                self.cuda_c = DenseStageCUDA(mats, n, x_rows)
            except (AssertionError, KeyError):  # a format or shape the CUDA C kernel lacks: Triton
                self.cuda_c = None

    def _run_chunk(self, x: torch.Tensor, T_act: int, y_out: torch.Tensor) -> None:
        sk = self.split_k
        sx = x.stride(0)
        sxt = x.stride(1) if x.ndim == 3 else 0
        # For T=2..4 register-shared decode, cap BLOCK_C=16 with >=4 warps so acc0..3 stay spill-free in registers!
        bc = min(self.BLOCK_C, 16) if T_act > 1 else self.BLOCK_C
        nw = max(self.num_warps, 4) if T_act > 1 else self.num_warps
        if sk == 1:
            syt = y_out.stride(0) if y_out.ndim == 2 else 0
            _dense_stage_mt_kernel[(1, self.blocks)](
                x, y_out, self.n, sx, sxt, syt, 0, *self.args,
                NSEG=self.nseg, BLOCK_M=self.BLOCK_M, BLOCK_C=bc, T_ACT=T_act, SPLIT_K=1,
                num_warps=nw, num_stages=self.num_stages, **self.consts,
            )
            return
        partial = torch.empty((sk, T_act, self.total) if y_out.ndim == 2 else (sk, self.total), dtype=torch.float32, device=x.device)
        syt = partial.stride(1) if partial.ndim == 3 else 0
        _dense_stage_mt_kernel[(sk, self.blocks)](
            x, partial, self.n, sx, sxt, syt, partial.stride(0), *self.args,
            NSEG=self.nseg, BLOCK_M=self.BLOCK_M, BLOCK_C=bc, T_ACT=T_act, SPLIT_K=sk,
            num_warps=nw, num_stages=self.num_stages, **self.consts,
        )
        torch.sum(partial, dim=0, out=y_out)

    def __call__(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """x `[R, n]` float32 (T=1) or `[R, T, n]` (T=2..16); returns `[total]` or `[T, total]`."""
        if self.cuda_c is not None and x.ndim == 2:  # the CUDA C stage kernel takes one token
            return self.cuda_c(x, out=out)
        with torch.cuda.device(x.device):
            if x.ndim == 3:
                T = int(x.shape[1])
                xc = x.contiguous()
                y = out if out is not None else torch.empty(T, self.total, dtype=torch.float32, device=x.device)
                for t0 in range(0, T, 4):
                    tb = min(4, T - t0)
                    self._run_chunk(xc[:, t0 : t0 + tb, :], tb, y[t0 : t0 + tb])
                return y
            y = out if out is not None else torch.empty(self.total, dtype=torch.float32, device=x.device)
            self._run_chunk(x, 1, y)
            return y

    def split(self, y: torch.Tensor):
        if y.ndim == 2:
            return [y[:, o : o + m] for o, m in zip(self.offsets, self.ms)]
        return [y[o : o + m] for o, m in zip(self.offsets, self.ms)]
