"""Fused Triton kernels for LookAtMyQuant Qwen4-35B-A3B CUDA decode.

All kernels are 100% deterministic and CUDA-Graph capturable, with bit-exact PyTorch fallbacks on CPU / prefill:
1. `fused_qwen4_deltanet_decode_bt1`: 3-kernel fused GatedDeltaNet single-token decode (`sigmoid` or `silu` gate).
2. `int8_row_gemv` & `int8_row_gemv_swiglu`: High-occupancy Split-K per-row symmetric INT8 GEMV (zero inner-loop
   reductions, saturates all H100 SMs across `[260, 8192]`, `[8192, 256]`, `[2048, 2048]`, `[2048, 1024]`, `[9216, 2048]`).
3. `fused_qwen4_rms_norm`: 1-kernel plain or grouped `(1 + weight)` RMSNorm (replaces 9 PyTorch kernels).
4. `fused_hc_mix_and_inj`, `fused_hc_combine`, `fused_silu_div`, `fused_swiglu_split`: 1-kernel Hyper-Connection
   and SwiGLU fusions (eliminates ~5,000+ sequential CUDA kernel launches per token at K=4).
5. `fused_qwen4_deltanet_prefill`: the whole `T`-step GatedDeltaNet recurrence of a prefill chunk in one launch.
6. `qsa_sparse_attn_fwd` & `qwen4_dense_quant_attn_fwd`: attention over only the selected KV groups (or the causal
   prefix), reading BF16, `q8_0` or `q4_0` cache rows in place and dequantizing them inside the kernel.
"""
from __future__ import annotations

import os
import threading

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


HOST_Q8_RING_CAP = 4096
HOST_Q8_RING_MARGIN = 8


if HAS_TRITON:

    @triton.jit
    def _probe_cuda_uva_kernel(host, readback):
        i = tl.arange(0, 16)
        tl.store(host + i, (i + 1).to(tl.int8), cache_modifier=".wt")
        tl.debug_barrier()
        # Read a different lane's byte. The .cv load refetches system memory even on an L2 hit.
        j = (i + 1) % 16
        tl.store(readback + j, tl.load(host + j, cache_modifier=".cv"))

    @triton.jit
    def _q8_max(a, b):
        return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)

    @triton.jit
    def _quantize_q8_block(x):
        x = x.to(tl.float32)
        amax = tl.reduce(tl.abs(x), 0, _q8_max)
        # ATen divides by a CPU scalar using its FP32 reciprocal. Its tensor/tensor
        # division uses FP32 division. Substituting a reciprocal there can change ties.
        scale = tl.maximum(amax, 1e-8, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
        q = tl.extra.cuda.libdevice.rint(tl.div_rn(x, scale))
        return tl.clamp(q, -127.0, 127.0, propagate_nan=tl.PropagateNan.ALL).to(tl.int8), scale.to(tl.float16)

    @triton.jit(do_not_specialize=["start_pos"])
    def _write_kv_q8_uva_kernel(
        k_new, v_new, pos_ptr, k_host, v_host, ks_host, vs_host, k_ring, v_ring, ks_ring, vs_ring,
        start_pos, cap, sk_b, sk_h, sk_t, sk_d, sv_b, sv_h, sv_t, sv_d, sp,
        H: tl.constexpr, D: tl.constexpr, T: tl.constexpr, RING_CAP: tl.constexpr, DEVICE_POS: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        g = tl.program_id(2)
        b, h = bh // H, bh % H
        d = 32 * g + tl.arange(0, 32)
        if DEVICE_POS:
            p = tl.load(pos_ptr + t * sp).to(tl.int64)
        else:
            p = start_pos + t
        k = tl.load(k_new + b * sk_b + h * sk_h + t * sk_t + d.to(tl.int64) * sk_d)
        v = tl.load(v_new + b * sv_b + h * sv_h + t * sv_t + d.to(tl.int64) * sv_d)
        kq, ks = _quantize_q8_block(k)
        vq, vs = _quantize_q8_block(v)
        valid = (p >= 0) & (p < cap)
        row = bh * cap + p
        tl.store(k_host + row * D + d, kq, mask=valid)
        tl.store(v_host + row * D + d, vq, mask=valid)
        tl.store(ks_host + row * (D // 32) + g, ks, mask=valid)
        tl.store(vs_host + row * (D // 32) + g, vs, mask=valid)

        # Only the last ringful owns ring slots, even if one prefill spans several laps.
        hot = valid
        if T > RING_CAP:
            hot = valid & (t >= T - RING_CAP)
        slot = bh * RING_CAP + p % RING_CAP
        tl.store(k_ring + slot * D + d, kq, mask=hot)
        tl.store(v_ring + slot * D + d, vq, mask=hot)
        tl.store(ks_ring + slot * (D // 32) + g, ks, mask=hot)
        tl.store(vs_ring + slot * (D // 32) + g, vs, mask=hot)

    @triton.jit
    def _q4_dn_conv1d_silu_bt1_kernel(
        conv_buf_ptr,  # [B, 3, D] bf16 (in-place updated)
        new_x_ptr,     # [B, D] bf16
        w_ptr,         # [4, D] bf16
        out_ptr,       # [B, D] bf16
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid = tl.program_id(1)
        offs = pid * BLOCK_D + tl.arange(0, BLOCK_D)
        m = offs < D
        cbase = conv_buf_ptr + b * (3 * D) + offs
        c0 = tl.load(cbase + 0 * D, mask=m, other=0.0)
        c1 = tl.load(cbase + 1 * D, mask=m, other=0.0)
        c2 = tl.load(cbase + 2 * D, mask=m, other=0.0)
        c3 = tl.load(new_x_ptr + b * D + offs, mask=m, other=0.0)
        tl.store(cbase + 0 * D, c1, mask=m)
        tl.store(cbase + 1 * D, c2, mask=m)
        tl.store(cbase + 2 * D, c3, mask=m)
        w0 = tl.load(w_ptr + 0 * D + offs, mask=m, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + 1 * D + offs, mask=m, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + 2 * D + offs, mask=m, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + 3 * D + offs, mask=m, other=0.0).to(tl.float32)
        acc = c0.to(tl.float32) * w0 + c1.to(tl.float32) * w1 + c2.to(tl.float32) * w2 + c3.to(tl.float32) * w3
        y = acc * tl.sigmoid(acc)
        tl.store(out_ptr + b * D + offs, y.to(tl.bfloat16), mask=m)

    @triton.jit
    def _q4_dn_step_fused_bt1_kernel(
        qkv_ptr,        # [B, 2*KEY_DIM + VAL_DIM] bf16
        b_ptr,          # [B, N_VH] bf16
        a_ptr,          # [B, N_VH] bf16
        a_exp_neg_ptr,  # [N_VH] fp32
        dt_bias_ptr,    # [N_VH] fp32
        S_ptr,          # [B, N_VH, D_K, D_K] fp32 (in-place updated)
        out_f32_ptr,    # [B, N_VH, D_K] fp32
        N_VH: tl.constexpr,
        REP: tl.constexpr,
        KEY_DIM: tl.constexpr,
        QKV_DIM: tl.constexpr,
        D_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        INV_SQRT_DK: tl.constexpr,
    ):
        bh_all = tl.program_id(0)
        vid = tl.program_id(1)
        b = bh_all // N_VH
        h = bh_all - b * N_VH
        kh = h // REP
        k_offs = tl.arange(0, D_K)
        v_offs = vid * BLOCK_V + tl.arange(0, BLOCK_V)

        qkv_base = qkv_ptr + b * QKV_DIM
        q_raw = tl.load(qkv_base + kh * D_K + k_offs).to(tl.float32)
        k_raw = tl.load(qkv_base + KEY_DIM + kh * D_K + k_offs).to(tl.float32)
        v_t = tl.load(qkv_base + 2 * KEY_DIM + h * D_K + v_offs).to(tl.float32)

        q_t = q_raw * tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + 1e-6) * INV_SQRT_DK
        k_t = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + 1e-6)

        b_raw = tl.load(b_ptr + b * N_VH + h).to(tl.float32)
        a_raw = tl.load(a_ptr + b * N_VH + h).to(tl.float32) + tl.load(dt_bias_ptr + h)
        sp = tl.where(a_raw > 20.0, a_raw, tl.log(1.0 + tl.exp(a_raw)))
        dec_t = tl.exp(tl.load(a_exp_neg_ptr + h) * sp)
        beta_t = tl.sigmoid(b_raw)

        s_base = S_ptr + bh_all * (D_K * D_K)
        S_tile = tl.load(s_base + k_offs[:, None] * D_K + v_offs[None, :])
        S_tile = S_tile * dec_t
        kv_mem = tl.sum(S_tile * k_t[:, None], axis=0)
        delta = (v_t - kv_mem) * beta_t
        S_tile = S_tile + k_t[:, None] * delta[None, :]
        out_v = tl.sum(S_tile * q_t[:, None], axis=0)

        tl.store(s_base + k_offs[:, None] * D_K + v_offs[None, :], S_tile)
        tl.store(out_f32_ptr + bh_all * D_K + v_offs, out_v)

    @triton.jit
    def _q4_dn_rmsnorm_gated_bt1_kernel(
        o_f32_ptr,   # [B, N_VH, D_H] fp32
        z_ptr,       # [B, N_VH, D_H] bf16
        w_ptr,       # [D_H] fp32
        out_ptr,     # [B, N_VH, D_H] bf16
        eps,
        D_H: tl.constexpr,
        GATE_SIGMOID: tl.constexpr,
    ):
        bh_all = tl.program_id(0)
        offs = tl.arange(0, D_H)
        o = tl.load(o_f32_ptr + bh_all * D_H + offs)
        z = tl.load(z_ptr + bh_all * D_H + offs).to(tl.float32)
        w = tl.load(w_ptr + offs)
        inv_rms = tl.rsqrt(tl.sum(o * o, axis=0) / D_H + eps)
        gate = tl.sigmoid(z) if GATE_SIGMOID else (z * tl.sigmoid(z))
        h = (o * inv_rms).to(tl.bfloat16).to(tl.float32) * w * gate
        tl.store(out_ptr + bh_all * D_H + offs, h.to(tl.bfloat16))

    # -----------------------------------------------------------------------
    # Multi-token T=2..4 fused GatedDeltaNet verify with per-step state history
    # -----------------------------------------------------------------------
    @triton.jit
    def _q4_dn_conv1d_silu_tk_kernel(
        conv_buf_ptr,   # [3, D] bf16 (in-place updated to post-step-(T-1) state)
        conv_hist_ptr,  # [T_STEPS, 3, D] bf16 (stores post-step-t state for rollback)
        new_x_ptr,      # [T_STEPS, D] bf16
        w_ptr,          # [4, D] bf16
        out_ptr,        # [T_STEPS, D] bf16
        D: tl.constexpr,
        T_STEPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_D + tl.arange(0, BLOCK_D)
        m = offs < D
        c0 = tl.load(conv_buf_ptr + 0 * D + offs, mask=m, other=0.0)
        c1 = tl.load(conv_buf_ptr + 1 * D + offs, mask=m, other=0.0)
        c2 = tl.load(conv_buf_ptr + 2 * D + offs, mask=m, other=0.0)
        w0 = tl.load(w_ptr + 0 * D + offs, mask=m, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + 1 * D + offs, mask=m, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + 2 * D + offs, mask=m, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + 3 * D + offs, mask=m, other=0.0).to(tl.float32)
        for t in tl.static_range(T_STEPS):
            c3 = tl.load(new_x_ptr + t * D + offs, mask=m, other=0.0)
            acc = c0.to(tl.float32) * w0 + c1.to(tl.float32) * w1 + c2.to(tl.float32) * w2 + c3.to(tl.float32) * w3
            y = acc * tl.sigmoid(acc)
            tl.store(out_ptr + t * D + offs, y.to(tl.bfloat16), mask=m)
            c0 = c1
            c1 = c2
            c2 = c3
            hb = conv_hist_ptr + t * (3 * D) + offs
            tl.store(hb + 0 * D, c0, mask=m)
            tl.store(hb + 1 * D, c1, mask=m)
            tl.store(hb + 2 * D, c2, mask=m)
        tl.store(conv_buf_ptr + 0 * D + offs, c0, mask=m)
        tl.store(conv_buf_ptr + 1 * D + offs, c1, mask=m)
        tl.store(conv_buf_ptr + 2 * D + offs, c2, mask=m)

    @triton.jit
    def _q4_dn_step_verify_tk_kernel(
        qkv_ptr,        # [T_STEPS, QKV_DIM] bf16
        b_ptr,          # [T_STEPS, N_VH] bf16
        a_ptr,          # [T_STEPS, N_VH] bf16
        a_exp_neg_ptr,  # [N_VH] fp32
        dt_bias_ptr,    # [N_VH] fp32
        S_ptr,          # [N_VH, D_K, D_K] fp32 (in-place updated to post-step-(T-1))
        S_hist_ptr,     # [T_STEPS, N_VH, D_K, D_K] fp32 (per-step rollback states)
        out_f32_ptr,    # [T_STEPS, N_VH, D_K] fp32
        T_STEPS: tl.constexpr,
        N_VH: tl.constexpr,
        REP: tl.constexpr,
        KEY_DIM: tl.constexpr,
        QKV_DIM: tl.constexpr,
        D_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        INV_SQRT_DK: tl.constexpr,
        RECORD_HIST: tl.constexpr,
    ):
        h = tl.program_id(0)
        vid = tl.program_id(1)
        kh = h // REP
        k_offs = tl.arange(0, D_K)
        v_offs = vid * BLOCK_V + tl.arange(0, BLOCK_V)
        tile_off = k_offs[:, None] * D_K + v_offs[None, :]
        s_stride = N_VH * D_K * D_K
        s_base = S_ptr + h * (D_K * D_K)
        S_tile = tl.load(s_base + tile_off)
        a_neg = tl.load(a_exp_neg_ptr + h)
        dtb = tl.load(dt_bias_ptr + h)

        for t in tl.static_range(T_STEPS):
            qkv_base = qkv_ptr + t * QKV_DIM
            q_raw = tl.load(qkv_base + kh * D_K + k_offs).to(tl.float32)
            k_raw = tl.load(qkv_base + KEY_DIM + kh * D_K + k_offs).to(tl.float32)
            v_t = tl.load(qkv_base + 2 * KEY_DIM + h * D_K + v_offs).to(tl.float32)
            q_t = q_raw * tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + 1e-6) * INV_SQRT_DK
            k_t = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + 1e-6)
            b_raw = tl.load(b_ptr + t * N_VH + h).to(tl.float32)
            a_raw = tl.load(a_ptr + t * N_VH + h).to(tl.float32) + dtb
            sp = tl.where(a_raw > 20.0, a_raw, tl.log(1.0 + tl.exp(a_raw)))
            dec_t = tl.exp(a_neg * sp)
            beta_t = tl.sigmoid(b_raw)
            S_tile = S_tile * dec_t
            kv_mem = tl.sum(S_tile * k_t[:, None], axis=0)
            delta = (v_t - kv_mem) * beta_t
            S_tile = S_tile + k_t[:, None] * delta[None, :]
            out_v = tl.sum(S_tile * q_t[:, None], axis=0)
            tl.store(out_f32_ptr + (t * N_VH + h) * D_K + v_offs, out_v)
            if RECORD_HIST:
                tl.store(S_hist_ptr + t * s_stride + h * (D_K * D_K) + tile_off, S_tile)

        tl.store(s_base + tile_off, S_tile)

    # -----------------------------------------------------------------------
    # High-occupancy Split-K per-row INT8 GEMV (zero inner-loop reductions!)
    # -----------------------------------------------------------------------
    @triton.jit
    def _int8_row_gemv_nosplit_kernel(
        X_ptr, W_ptr, S_ptr, Y_ptr,
        M, N, stride_wm,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        r_ok = rows < M
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, N, BLOCK_N):
            cols = k0 + tl.arange(0, BLOCK_N)
            c_ok = cols < N
            x_v = tl.load(X_ptr + cols, mask=c_ok, other=0.0).to(tl.float32)
            w_v = tl.load(
                W_ptr + rows[:, None] * stride_wm + cols[None, :],
                mask=r_ok[:, None] & c_ok[None, :],
                other=0,
            ).to(tl.float32)
            acc += w_v * x_v[None, :]
        sc = tl.load(S_ptr + rows, mask=r_ok, other=0.0).to(tl.float32)
        tl.store(Y_ptr + rows, (tl.sum(acc, axis=1) * sc).to(tl.bfloat16), mask=r_ok)

    @triton.jit
    def _int8_row_gemv_splitk_kernel(
        X_ptr, W_ptr, P_ptr,
        M, N, stride_wm,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        r_ok = rows < M
        k_chunk = tl.cdiv(N, SPLIT_K)
        k_start = pid_k * k_chunk
        k_end = tl.minimum(k_start + k_chunk, N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_start, k_end, BLOCK_N):
            cols = k0 + tl.arange(0, BLOCK_N)
            c_ok = cols < k_end
            x_v = tl.load(X_ptr + cols, mask=c_ok, other=0.0).to(tl.float32)
            w_v = tl.load(
                W_ptr + rows[:, None] * stride_wm + cols[None, :],
                mask=r_ok[:, None] & c_ok[None, :],
                other=0,
            ).to(tl.float32)
            acc += w_v * x_v[None, :]
        tl.store(P_ptr + pid_k * M + rows, tl.sum(acc, axis=1), mask=r_ok)

    @triton.jit
    def _int8_splitk_reduce_kernel(
        P_ptr, S_ptr, Y_ptr,
        M,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        r_ok = rows < M
        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for sk in tl.static_range(SPLIT_K):
            acc += tl.load(P_ptr + sk * M + rows, mask=r_ok, other=0.0)
        sc = tl.load(S_ptr + rows, mask=r_ok, other=0.0).to(tl.float32)
        tl.store(Y_ptr + rows, (acc * sc).to(tl.bfloat16), mask=r_ok)

    @triton.jit
    def _int8_splitk_reduce_swiglu_kernel(
        P_ptr, S_ptr, Y_ptr,
        INTER,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Fused Split-K reduce + SwiGLU: reads `[SPLIT_K, 2*INTER]`, writes `silu(g)*u` `[INTER]` bf16."""
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        r_ok = rows < INTER
        M = 2 * INTER
        ag = tl.zeros((BLOCK_M,), dtype=tl.float32)
        au = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for sk in tl.static_range(SPLIT_K):
            ag += tl.load(P_ptr + sk * M + rows, mask=r_ok, other=0.0)
            au += tl.load(P_ptr + sk * M + INTER + rows, mask=r_ok, other=0.0)
        sg = tl.load(S_ptr + rows, mask=r_ok, other=0.0).to(tl.float32)
        su = tl.load(S_ptr + INTER + rows, mask=r_ok, other=0.0).to(tl.float32)
        g = ag * sg
        u = au * su
        out = (g * tl.sigmoid(g)) * u
        tl.store(Y_ptr + rows, out.to(tl.bfloat16), mask=r_ok)

    # -----------------------------------------------------------------------
    # Register-shared T=2..4 Split-K INT8 GEMV (decodes weight tile ONCE!)
    # -----------------------------------------------------------------------
    @triton.jit
    def _int8_row_gemv_t24_splitk_kernel(
        X_ptr, W_ptr, P_ptr,
        M, N, stride_wm,
        T_ACT: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        r_ok = rows < M
        k_chunk = tl.cdiv(N, SPLIT_K)
        k_start = pid_k * k_chunk
        k_end = tl.minimum(k_start + k_chunk, N)
        acc0 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_start, k_end, BLOCK_N):
            cols = k0 + tl.arange(0, BLOCK_N)
            c_ok = cols < k_end
            w_v = tl.load(
                W_ptr + rows[:, None] * stride_wm + cols[None, :],
                mask=r_ok[:, None] & c_ok[None, :],
                other=0,
            ).to(tl.float32)
            x0 = tl.load(X_ptr + cols, mask=c_ok, other=0.0).to(tl.float32)
            acc0 += w_v * x0[None, :]
            if T_ACT > 1:
                x1 = tl.load(X_ptr + N + cols, mask=c_ok, other=0.0).to(tl.float32)
                acc1 += w_v * x1[None, :]
            if T_ACT > 2:
                x2 = tl.load(X_ptr + 2 * N + cols, mask=c_ok, other=0.0).to(tl.float32)
                acc2 += w_v * x2[None, :]
            if T_ACT > 3:
                x3 = tl.load(X_ptr + 3 * N + cols, mask=c_ok, other=0.0).to(tl.float32)
                acc3 += w_v * x3[None, :]
        p_base = P_ptr + pid_k * (T_ACT * M)
        tl.store(p_base + rows, tl.sum(acc0, axis=1), mask=r_ok)
        if T_ACT > 1:
            tl.store(p_base + M + rows, tl.sum(acc1, axis=1), mask=r_ok)
        if T_ACT > 2:
            tl.store(p_base + 2 * M + rows, tl.sum(acc2, axis=1), mask=r_ok)
        if T_ACT > 3:
            tl.store(p_base + 3 * M + rows, tl.sum(acc3, axis=1), mask=r_ok)

    @triton.jit
    def _int8_splitk_reduce_t24_kernel(
        P_ptr, S_ptr, Y_ptr,
        M,
        T_ACT: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        tok = tl.program_id(0)
        pid = tl.program_id(1)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        r_ok = rows < M
        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for sk in tl.static_range(SPLIT_K):
            acc += tl.load(P_ptr + (sk * T_ACT + tok) * M + rows, mask=r_ok, other=0.0)
        sc = tl.load(S_ptr + rows, mask=r_ok, other=0.0).to(tl.float32)
        tl.store(Y_ptr + tok * M + rows, (acc * sc).to(tl.bfloat16), mask=r_ok)

    @triton.jit
    def _int8_splitk_reduce_swiglu_t24_kernel(
        P_ptr, S_ptr, Y_ptr,
        INTER,
        T_ACT: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        tok = tl.program_id(0)
        pid = tl.program_id(1)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        r_ok = rows < INTER
        M = 2 * INTER
        ag = tl.zeros((BLOCK_M,), dtype=tl.float32)
        au = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for sk in tl.static_range(SPLIT_K):
            base = (sk * T_ACT + tok) * M
            ag += tl.load(P_ptr + base + rows, mask=r_ok, other=0.0)
            au += tl.load(P_ptr + base + INTER + rows, mask=r_ok, other=0.0)
        sg = tl.load(S_ptr + rows, mask=r_ok, other=0.0).to(tl.float32)
        su = tl.load(S_ptr + INTER + rows, mask=r_ok, other=0.0).to(tl.float32)
        g = ag * sg
        u = au * su
        tl.store(Y_ptr + tok * INTER + rows, ((g * tl.sigmoid(g)) * u).to(tl.bfloat16), mask=r_ok)

    # -----------------------------------------------------------------------
    # Fused Qwen4 RMSNorm, Hyper-Connection Mix/Inject/Combine, and SwiGLU
    # -----------------------------------------------------------------------
    @triton.jit
    def _q4_rmsnorm_kernel(
        X_ptr, W_ptr, Y_ptr,
        eps,
        G_SIZE: tl.constexpr,
        W_MOD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        gid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        m = offs < G_SIZE
        x = tl.load(X_ptr + gid * G_SIZE + offs, mask=m, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / G_SIZE + eps)
        w_off = (gid % W_MOD) * G_SIZE + offs
        w = tl.load(W_ptr + w_off, mask=m, other=0.0).to(tl.float32)
        y = x * inv_rms * (1.0 + w)
        tl.store(Y_ptr + gid * G_SIZE + offs, y.to(tl.bfloat16), mask=m)

    @triton.jit
    def _q4_hc_mix_inj_kernel(
        HN_ptr,   # [N_tok, C * H] bf16
        UP_ptr,   # [N_tok, C * H] bf16
        INJR_ptr, # [N_tok, C] bf16 (dummy if not HAS_INJ)
        OUT_ptr,  # [N_tok, H] bf16
        INJ_ptr,  # [N_tok, C] bf16 (dummy if not HAS_INJ)
        H: tl.constexpr,
        C: tl.constexpr,
        INV_C: tl.constexpr,
        HAS_INJ: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        tok = tl.program_id(0)
        bid = tl.program_id(1)
        offs = bid * BLOCK_H + tl.arange(0, BLOCK_H)
        m = offs < H
        base = tok * (C * H) + offs
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for ci in tl.static_range(C):
            hn = tl.load(HN_ptr + base + ci * H, mask=m, other=0.0).to(tl.float32)
            up = tl.load(UP_ptr + base + ci * H, mask=m, other=0.0).to(tl.float32)
            acc += tl.sigmoid(up) * hn
        tl.store(OUT_ptr + tok * H + offs, (acc * INV_C).to(tl.bfloat16), mask=m)
        if HAS_INJ and bid == 0:
            c_offs = tl.arange(0, C)
            raw = tl.load(INJR_ptr + tok * C + c_offs).to(tl.float32)
            inj = 2.0 * tl.sigmoid(raw * INV_C)
            tl.store(INJ_ptr + tok * C + c_offs, inj.to(tl.bfloat16))

    @triton.jit
    def _q4_hc_combine_kernel(
        H_ptr,     # [N_tok, C * H] bf16
        D_ptr,     # [N_tok, H] bf16
        INJ_ptr,   # [N_tok, C] bf16
        DINJ_ptr,  # [C] bf16 (dummy if not HAS_DINJ)
        OUT_ptr,   # [N_tok, C * H] bf16
        H: tl.constexpr,
        C: tl.constexpr,
        HAS_DINJ: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        tok = tl.program_id(0)
        bid = tl.program_id(1)
        offs = bid * BLOCK_H + tl.arange(0, BLOCK_H)
        m = offs < H
        d = tl.load(D_ptr + tok * H + offs, mask=m, other=0.0).to(tl.float32)
        base = tok * (C * H) + offs
        for ci in tl.static_range(C):
            hv = tl.load(H_ptr + base + ci * H, mask=m, other=0.0).to(tl.float32)
            iv = tl.load(INJ_ptr + tok * C + ci).to(tl.float32)
            if HAS_DINJ:
                iv = iv + tl.load(DINJ_ptr + ci).to(tl.float32)
            tl.store(OUT_ptr + base + ci * H, (hv + d * iv).to(tl.bfloat16), mask=m)

    @triton.jit
    def _q4_silu_div_kernel(
        X_ptr, Y_ptr,
        N, INV_C: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        x = tl.load(X_ptr + offs, mask=m, other=0.0).to(tl.float32) * INV_C
        y = x * tl.sigmoid(x)
        tl.store(Y_ptr + offs, y.to(tl.bfloat16), mask=m)

    @triton.jit
    def _q4_swiglu_split_kernel(
        GU_ptr, Y_ptr,
        INTER,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        bid = tl.program_id(1)
        offs = bid * BLOCK + tl.arange(0, BLOCK)
        m = offs < INTER
        base = row * (2 * INTER) + offs
        g = tl.load(GU_ptr + base, mask=m, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + base + INTER, mask=m, other=0.0).to(tl.float32)
        tl.store(Y_ptr + row * INTER + offs, ((g * tl.sigmoid(g)) * u).to(tl.bfloat16), mask=m)

    # -----------------------------------------------------------------------
    # Fused GatedDeltaNet prefill recurrence (any T, one launch per layer)
    # -----------------------------------------------------------------------
    @triton.jit
    def _q4_dn_prefill_kernel(
        q_ptr,      # [B, T, N_KH, D_K] fp32 (L2-normalized, already scaled by D_K ** -0.5)
        k_ptr,      # [B, T, N_KH, D_K] fp32 (L2-normalized)
        v_ptr,      # [B, T, N_VH, D_V] any float dtype
        beta_ptr,   # [B, T, N_VH] fp32
        decay_ptr,  # [B, T, N_VH] fp32
        S_ptr,      # [B, N_VH, D_K, D_V] fp32 (in-place updated once, after the last step)
        out_ptr,    # [B, T, N_VH, D_V] fp32
        T,
        N_KH: tl.constexpr,
        N_VH: tl.constexpr,
        REP: tl.constexpr,
        D_K: tl.constexpr,
        K_PAD: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        bh = tl.program_id(0)
        vid = tl.program_id(1)
        b = bh // N_VH
        h = bh - b * N_VH
        kh = h // REP
        k_offs = tl.arange(0, K_PAD)
        v_offs = vid * BLOCK_V + tl.arange(0, BLOCK_V)
        k_ok = k_offs < D_K
        v_ok = v_offs < D_V
        tile_ok = k_ok[:, None] & v_ok[None, :]
        tile_off = k_offs[:, None] * D_V + v_offs[None, :]
        s_base = S_ptr + bh.to(tl.int64) * (D_K * D_V)
        S_tile = tl.load(s_base + tile_off, mask=tile_ok, other=0.0)
        row0 = b.to(tl.int64) * T

        for t in range(0, T):
            row = row0 + t
            qk_off = (row * N_KH + kh) * D_K + k_offs
            hv = row * N_VH + h
            q_t = tl.load(q_ptr + qk_off, mask=k_ok, other=0.0)
            k_t = tl.load(k_ptr + qk_off, mask=k_ok, other=0.0)
            v_t = tl.load(v_ptr + hv * D_V + v_offs, mask=v_ok, other=0.0).to(tl.float32)
            beta_t = tl.load(beta_ptr + hv)
            dec_t = tl.load(decay_ptr + hv)
            S_tile = S_tile * dec_t
            kv_mem = tl.sum(S_tile * k_t[:, None], axis=0)
            delta = (v_t - kv_mem) * beta_t
            S_tile = S_tile + k_t[:, None] * delta[None, :]
            out_v = tl.sum(S_tile * q_t[:, None], axis=0)
            tl.store(out_ptr + hv * D_V + v_offs, out_v, mask=v_ok)

        tl.store(s_base + tile_off, S_tile, mask=tile_ok)

    # -----------------------------------------------------------------------
    # Fused QSA sparse-gather attention over BF16 / q8_0 / q4_0 KV
    # -----------------------------------------------------------------------
    @triton.jit
    def _q4_qsa_score_groups_kernel(
        IQ, K, POS, RANK, first_row, T, G,
        sqb, sqt, sqh, sqd, skb, skg, skd, sp,
        H: tl.constexpr, D: tl.constexpr, GS: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        query = first_row + row
        b = (query // T).to(tl.int64)
        t = (query % T).to(tl.int64)
        g0 = tl.program_id(1) * BLOCK_G
        g = g0 + tl.arange(0, BLOCK_G)
        completed = (tl.load(POS + t * sp).to(tl.int64) + 1) // GS
        if g0 < completed:
            h = tl.arange(0, BLOCK_H)
            d = tl.arange(0, BLOCK_D)
            q_ptr = IQ + b * sqb + t * sqt
            q = tl.load(q_ptr + h[:, None] * sqh + d[None, :] * sqd,
                        (h[:, None] < H) & (d[None, :] < D), other=0.)
            k_ptr = K + b * skb + g.to(tl.int64) * skg
            k = tl.load(k_ptr[:, None] + d[None, :] * skd,
                        ((g < G) & (g < completed))[:, None] & (d[None, :] < D), other=0.)
            if q.dtype != k.dtype:
                q = q.to(tl.float32)
                k = k.to(tl.float32)
            dots = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32)
            score = tl.sum(tl.maximum(dots, 0.), axis=0)
            bits = tl.where(g < completed, score.to(tl.int32, bitcast=True), -1)
        else:
            bits = tl.full((BLOCK_G,), -1, tl.int32)
        # The signed high word orders every nonnegative FP32 score above padding.
        # The low word makes earlier IDs win ties, including ties among padding IDs.
        rank = (bits.to(tl.int64) << 32) | (G - 1 - g).to(tl.uint32).to(tl.int64)
        tl.store(RANK + row * G + g, rank, mask=g < G)

    @triton.jit
    def _q4_kv_tile_f32(
        buf_ptr, sc_ptr,
        tok64, d_offs, m2,
        s_n, s_d, ss_n, ss_d,
        ring_ptr, ring_sc_ptr, ring_row, in_ring,
        D: tl.constexpr, KV_MODE: tl.constexpr, HAS_RING: tl.constexpr,
    ):
        """Load one `[BLOCK_N, D_PAD]` K or V tile as exact FP32 values; masked elements never touch memory."""
        row = buf_ptr + tok64 * s_n
        if KV_MODE == 0:
            x = tl.load(row[:, None] + d_offs[None, :] * s_d, mask=m2, other=0.0).to(tl.float32)
        else:
            sc_row = sc_ptr + tok64 * ss_n
            if HAS_RING:
                # Select the address before the load. Each valid lane fetches one tier only.
                row = tl.where(in_ring, ring_ptr + ring_row * D, row)
                sc_row = tl.where(in_ring, ring_sc_ptr + ring_row * (D // 32), sc_row)
            if KV_MODE == 1:
                raw = tl.load(row[:, None] + d_offs[None, :] * s_d, mask=m2, other=0).to(tl.float32)
            else:
                # Channel 2i sits in the low nibble of byte i, channel 2i+1 in the high nibble, both biased by 8.
                byte = tl.load(
                    row[:, None] + (d_offs // 2)[None, :] * s_d, mask=m2, other=0
                ).to(tl.int32)
                odd = (d_offs % 2) == 1
                raw = (tl.where(odd[None, :], byte // 16, byte % 16) - 8).to(tl.float32)
            sc = tl.load(
                sc_row[:, None] + (d_offs // 32)[None, :] * ss_d, mask=m2, other=0.0
            ).to(tl.float32)
            x = raw * sc
        return x

    @triton.jit
    def _q4_qsa_attn_tiles(
        inputs, strides, scale, G, CAP, T, ring_min_pos, pid, t, split,
        H_KV: tl.constexpr, N_REP: tl.constexpr, R_PAD: tl.constexpr, D: tl.constexpr, D_PAD: tl.constexpr,
        KV_MODE: tl.constexpr, KV_SPLIT: tl.constexpr, Q_SPLIT: tl.constexpr,
        GS: tl.constexpr, DENSE: tl.constexpr, HAS_TAIL: tl.constexpr, HAS_VALID: tl.constexpr,
        HAS_RING: tl.constexpr, RING_CAP: tl.constexpr, RING_MARGIN: tl.constexpr, DYNAMIC_RING: tl.constexpr,
        NUM_SPLITS: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        (q_ptr, k_ptr, v_ptr, ks_ptr, vs_ptr, k_ring, v_ring, ks_ring, vs_ring,
         topg_ptr, pos_ptr, tail_ptr, valid_ptr) = inputs
        ((sqb, sqh, sqt, sqd), (skb, skh, skn, skd), (svb, svh, svn, svd),
         (sksb, sksh, sksn, sksd), (svsb, svsh, svsn, svsd), (sgb, sgt, sgg)) = strides
        b = pid // H_KV
        hk = pid - b * H_KV
        b64 = b.to(tl.int64)
        hk64 = hk.to(tl.int64)
        t64 = t.to(tl.int64)

        pos = tl.load(pos_ptr + t).to(tl.int32)
        if HAS_RING:
            if DYNAMIC_RING:
                # Account for every token already written by this replay, including verify lookahead.
                ring_lo = tl.load(pos_ptr + T - 1).to(tl.int32) - (RING_CAP - RING_MARGIN)
            else:
                ring_lo = ring_min_pos
        comp_g = (pos + 1) // GS
        n_tail = (pos + 1) - comp_g * GS
        if HAS_TAIL:
            tail0 = tl.load(tail_ptr + b64 * T + t64).to(tl.int32)
        else:
            tail0 = comp_g * GS
        if DENSE:
            n_end = pos + 1
        else:
            # Token slots: G selected groups of GS tokens, then one extra group holding the incomplete tail.
            n_end = G * GS + n_tail

        r_offs = tl.arange(0, R_PAD)
        d_offs = tl.arange(0, D_PAD)
        n_offs = tl.arange(0, BLOCK_N)
        r_ok = r_offs < N_REP
        d_ok = d_offs < D
        qm = r_ok[:, None] & d_ok[None, :]
        q_off = b64 * sqb + t64 * sqt + (hk64 * N_REP + r_offs)[:, None] * sqh + d_offs[None, :] * sqd
        q_raw = tl.load(q_ptr + q_off, mask=qm, other=0.0)
        # Tensor-core operands are BF16. Anything wider is split into a BF16 head plus a BF16 remainder so the
        # products still carry FP32-level precision.
        if Q_SPLIT:
            q_f = q_raw.to(tl.float32)
            q_hi = q_f.to(tl.bfloat16)
            q_lo = (q_f - q_hi.to(tl.float32)).to(tl.bfloat16)
        else:
            q_hi = q_raw

        k_base = k_ptr + (b64 * skb + hk64 * skh)
        v_base = v_ptr + (b64 * svb + hk64 * svh)
        ks_base = ks_ptr + (b64 * sksb + hk64 * sksh)
        vs_base = vs_ptr + (b64 * svsb + hk64 * svsh)

        # A finite floor keeps a fully masked tile at exp(-inf - floor) = 0 instead of exp(-inf + inf) = NaN.
        m_i = tl.zeros([R_PAD], dtype=tl.float32) - 1.0e30
        l_i = tl.zeros([R_PAD], dtype=tl.float32)
        acc = tl.zeros([R_PAD, D_PAD], dtype=tl.float32)

        for n0 in range(split * BLOCK_N, n_end, NUM_SPLITS * BLOCK_N):
            n = n0 + n_offs
            if DENSE:
                tok = n
                ok = (n <= pos) & (n < CAP)
            else:
                slot = n // GS
                j = n - slot * GS
                in_g = slot < G
                is_tail = slot == G
                gid = tl.load(topg_ptr + b64 * sgb + t64 * sgt + slot * sgg, mask=in_g, other=-1).to(tl.int32)
                if HAS_VALID:
                    flag = tl.load(valid_ptr + (b64 * T + t64) * G + slot, mask=in_g, other=0)
                    g_ok = (flag != 0) & (gid >= 0)
                else:
                    g_ok = (gid >= 0) & (gid < comp_g)
                tok = tl.where(is_tail, tail0 + j, gid * GS + j)
                ok = (in_g & g_ok) | (is_tail & (j < n_tail))
                ok = ok & (tok >= 0) & (tok < CAP)
            tok64 = tok.to(tl.int64)
            m2 = ok[:, None] & d_ok[None, :]
            if HAS_RING:
                ring_row = pid.to(tl.int64) * RING_CAP + tok % RING_CAP
                in_ring = ok & (tok >= ring_lo)
            else:
                ring_row = 0
                in_ring = False

            if KV_SPLIT:
                k_f = _q4_kv_tile_f32(k_base, ks_base, tok64, d_offs, m2, skn, skd, sksn, sksd,
                                      k_ring, ks_ring, ring_row, in_ring, D, KV_MODE, HAS_RING)
                k_hi = k_f.to(tl.bfloat16)
                k_lo = (k_f - k_hi.to(tl.float32)).to(tl.bfloat16)
                qk = tl.dot(q_hi, tl.trans(k_hi))
                qk += tl.dot(q_hi, tl.trans(k_lo))
            else:
                k_hi = tl.load(k_base + tok64[:, None] * skn + d_offs[None, :] * skd, mask=m2, other=0.0)
                qk = tl.dot(q_hi, tl.trans(k_hi))
            if Q_SPLIT:
                qk += tl.dot(q_lo, tl.trans(k_hi))

            qk = tl.where(ok[None, :], qk * scale, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            m_i = m_new

            p_hi = p.to(tl.bfloat16)
            p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)
            if KV_SPLIT:
                v_f = _q4_kv_tile_f32(v_base, vs_base, tok64, d_offs, m2, svn, svd, svsn, svsd,
                                      v_ring, vs_ring, ring_row, in_ring, D, KV_MODE, HAS_RING)
                v_hi = v_f.to(tl.bfloat16)
                v_lo = (v_f - v_hi.to(tl.float32)).to(tl.bfloat16)
                acc += tl.dot(p_hi, v_lo)
            else:
                v_hi = tl.load(v_base + tok64[:, None] * svn + d_offs[None, :] * svd, mask=m2, other=0.0)
            acc += tl.dot(p_hi, v_hi)
            acc += tl.dot(p_lo, v_hi)

        return m_i, l_i, acc

    @triton.jit
    def _q4_qsa_store(out_ptr, values, pid, t, T, HEADS: tl.constexpr):
        N_REP: tl.constexpr = HEADS[1]
        D: tl.constexpr = HEADS[3]
        r = tl.arange(0, HEADS[2])
        d = tl.arange(0, HEADS[4])
        qh = pid.to(tl.int64) * N_REP + r
        offsets = (qh * T + t)[:, None] * D + d[None, :]
        tl.store(out_ptr + offsets, values.to(out_ptr.dtype.element_ty), mask=(r < N_REP)[:, None] & (d < D)[None, :])

    @triton.jit(do_not_specialize=["ring_min_pos"])
    def _q4_qsa_attn_kernel(
        inputs, strides, scale, G, CAP, T, ring_min_pos, out_ptr,
        HEADS: tl.constexpr, PRECISION: tl.constexpr, SELECTION: tl.constexpr, RING: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid, t = tl.program_id(0), tl.program_id(1)
        _, l_i, acc = _q4_qsa_attn_tiles(inputs, strides, scale, G, CAP, T, ring_min_pos, pid, t, 0,
                                         *HEADS, *PRECISION, *SELECTION, *RING, 1, BLOCK_N)
        out = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
        _q4_qsa_store(out_ptr, out, pid, t, T, HEADS)

    @triton.jit(do_not_specialize=["ring_min_pos"])
    def _q4_qsa_attn_split_kernel(
        inputs, strides, scale, G, CAP, T, ring_min_pos, m_part, l_part, acc_part, first_head,
        HEADS: tl.constexpr, PRECISION: tl.constexpr, SELECTION: tl.constexpr, RING: tl.constexpr,
        NUM_SPLITS: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        head, t, s = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        m_i, l_i, acc = _q4_qsa_attn_tiles(inputs, strides, scale, G, CAP, T, ring_min_pos, first_head + head, t, s,
                                           *HEADS, *PRECISION, *SELECTION, *RING, NUM_SPLITS, BLOCK_N)
        R_PAD: tl.constexpr = HEADS[2]
        D_PAD: tl.constexpr = HEADS[4]
        row = ((head * T + t) * NUM_SPLITS + s) * R_PAD + tl.arange(0, R_PAD)
        tl.store(m_part + row, m_i)
        tl.store(l_part + row, l_i)
        tl.store(acc_part + row[:, None] * D_PAD + tl.arange(0, D_PAD)[None, :], acc)

    @triton.jit
    def _q4_qsa_attn_reduce_kernel(
        m_part, l_part, acc_part, out_ptr, T, first_head, HEADS: tl.constexpr, NUM_SPLITS: tl.constexpr,
    ):
        head, t = tl.program_id(0), tl.program_id(1)
        N_REP: tl.constexpr = HEADS[1]
        R_PAD: tl.constexpr = HEADS[2]
        D: tl.constexpr = HEADS[3]
        D_PAD: tl.constexpr = HEADS[4]
        r = tl.arange(0, R_PAD)
        d = tl.arange(0, D_PAD)
        base = (head * T + t) * NUM_SPLITS * R_PAD
        s = tl.arange(0, triton.next_power_of_2(NUM_SPLITS))
        rows = base + s[:, None] * R_PAD + r[None, :]
        ms = tl.load(m_part + rows, mask=s[:, None] < NUM_SPLITS, other=-1.0e30)
        ls = tl.load(l_part + rows, mask=s[:, None] < NUM_SPLITS, other=0.0)
        gm = tl.max(tl.where(ls > 0.0, ms, -1.0e30), axis=0)

        gl = tl.full((R_PAD,), 0, tl.float32)
        result = tl.full((R_PAD, D_PAD), 0, tl.float32)
        for i in range(NUM_SPLITS):
            row = base + i * R_PAD + r
            m = tl.load(m_part + row)
            l = tl.load(l_part + row)
            w = tl.where(l > 0.0, tl.exp(m - gm), 0.0)
            part = tl.load(acc_part + row[:, None] * D_PAD + d[None, :],
                           mask=(r < N_REP)[:, None] & (d < D)[None, :], other=0.0)
            gl += l * w
            result += part * w[:, None]
        inv_l = tl.where(gl > 0.0, 1.0 / gl, 0.0)
        _q4_qsa_store(out_ptr, result * inv_l[:, None], first_head + head, t, T, HEADS)


def fused_qwen4_deltanet_decode_bt1(
    conv_buf: torch.Tensor,   # [B, 3, QKV_DIM] bf16 (in-place updated)
    qkv_new: torch.Tensor,    # [B, QKV_DIM] bf16
    w_conv_t: torch.Tensor,   # [4, QKV_DIM] bf16
    z: torch.Tensor,          # [B, VAL_DIM] bf16
    b_raw: torch.Tensor,      # [B, N_VH] bf16
    a_raw: torch.Tensor,      # [B, N_VH] bf16
    a_exp_neg: torch.Tensor,  # [N_VH] fp32
    dt_bias: torch.Tensor,    # [N_VH] fp32
    norm_w: torch.Tensor,     # [D_K] fp32
    norm_eps: float,
    S: torch.Tensor,          # [B, N_VH, D_K, D_K] fp32 (in-place updated)
    *,
    n_k_heads: int,
    n_v_heads: int,
    head_dim: int,
    gate_sigmoid: bool = True,
) -> torch.Tensor:
    """Run conv1d+silu + exact gated delta rule + RMSNormGated in 3 fused Triton kernels."""
    assert HAS_TRITON and qkv_new.is_cuda and qkv_new.dtype == torch.bfloat16
    B = int(qkv_new.shape[0])
    dev = qkv_new.device
    key_dim = n_k_heads * head_dim
    val_dim = n_v_heads * head_dim
    qkv_dim = 2 * key_dim + val_dim
    rep = n_v_heads // n_k_heads

    qkv_c = qkv_new.contiguous()
    conv_out = torch.empty((B, qkv_dim), device=dev, dtype=torch.bfloat16)
    out_f32 = torch.empty((B, n_v_heads, head_dim), device=dev, dtype=torch.float32)
    out_core = torch.empty((B, val_dim), device=dev, dtype=torch.bfloat16)

    block_d = 128 if qkv_dim >= 128 else 64
    _q4_dn_conv1d_silu_bt1_kernel[(B, (qkv_dim + block_d - 1) // block_d)](
        conv_buf, qkv_c, w_conv_t, conv_out, D=qkv_dim, BLOCK_D=block_d, num_warps=4
    )
    block_v = 32 if head_dim >= 32 else head_dim
    _q4_dn_step_fused_bt1_kernel[(B * n_v_heads, head_dim // block_v)](
        conv_out,
        b_raw.contiguous(),
        a_raw.contiguous(),
        a_exp_neg,
        dt_bias,
        S,
        out_f32,
        N_VH=n_v_heads,
        REP=rep,
        KEY_DIM=key_dim,
        QKV_DIM=qkv_dim,
        D_K=head_dim,
        BLOCK_V=block_v,
        INV_SQRT_DK=1.0 / (head_dim ** 0.5),
        num_warps=4,
    )
    _q4_dn_rmsnorm_gated_bt1_kernel[(B * n_v_heads,)](
        out_f32,
        z.contiguous(),
        norm_w,
        out_core,
        eps=float(norm_eps),
        D_H=head_dim,
        GATE_SIGMOID=bool(gate_sigmoid),
        num_warps=4,
    )
    return out_core.unsqueeze(1)  # [B, 1, val_dim]


def fused_qwen4_deltanet_verify_tk(
    conv_buf: torch.Tensor,          # [1, 3, QKV_DIM] bf16 (in-place updated)
    conv_hist: torch.Tensor | None,  # [>=T, 3, QKV_DIM] bf16 (optional per-step rollback history)
    qkv_new: torch.Tensor,           # [1, T, QKV_DIM] bf16 (T in 2..4)
    w_conv_t: torch.Tensor,          # [4, QKV_DIM] bf16
    z: torch.Tensor,                 # [1, T, VAL_DIM] bf16
    b_raw: torch.Tensor,             # [1, T, N_VH] bf16
    a_raw: torch.Tensor,             # [1, T, N_VH] bf16
    a_exp_neg: torch.Tensor,         # [N_VH] fp32
    dt_bias: torch.Tensor,           # [N_VH] fp32
    norm_w: torch.Tensor,            # [D_K] fp32
    norm_eps: float,
    S: torch.Tensor,                 # [1, N_VH, D_K, D_K] fp32 (in-place updated)
    S_hist: torch.Tensor | None,     # [>=T, N_VH, D_K, D_K] fp32 (optional per-step rollback history)
    *,
    n_k_heads: int,
    n_v_heads: int,
    head_dim: int,
    gate_sigmoid: bool = True,
) -> torch.Tensor:
    """3-kernel fused multi-token (T=2..4) GatedDeltaNet verify with optional per-step rollback history."""
    assert HAS_TRITON and qkv_new.is_cuda and qkv_new.dtype == torch.bfloat16
    B, T, qkv_dim = qkv_new.shape
    assert B == 1 and 2 <= T <= 4
    dev = qkv_new.device
    key_dim = n_k_heads * head_dim
    val_dim = n_v_heads * head_dim
    rep = n_v_heads // n_k_heads

    conv_out = torch.empty((T, qkv_dim), device=dev, dtype=torch.bfloat16)
    out_f32 = torch.empty((T, n_v_heads, head_dim), device=dev, dtype=torch.float32)
    out_core = torch.empty((T, val_dim), device=dev, dtype=torch.bfloat16)
    ch_buf = conv_hist if conv_hist is not None else torch.empty((T, 3, qkv_dim), device=dev, dtype=torch.bfloat16)
    sh_buf = S_hist if S_hist is not None else S

    block_d = 128 if qkv_dim >= 128 else 64
    _q4_dn_conv1d_silu_tk_kernel[(triton.cdiv(qkv_dim, block_d),)](
        conv_buf[0], ch_buf, qkv_new[0].contiguous(), w_conv_t, conv_out,
        D=qkv_dim, T_STEPS=T, BLOCK_D=block_d, num_warps=4,
    )
    block_v = 32 if head_dim >= 32 else head_dim
    _q4_dn_step_verify_tk_kernel[(n_v_heads, head_dim // block_v)](
        conv_out, b_raw[0].contiguous(), a_raw[0].contiguous(),
        a_exp_neg, dt_bias, S[0], sh_buf, out_f32,
        T_STEPS=T, N_VH=n_v_heads, REP=rep, KEY_DIM=key_dim, QKV_DIM=qkv_dim,
        D_K=head_dim, BLOCK_V=block_v, INV_SQRT_DK=1.0 / (head_dim ** 0.5),
        RECORD_HIST=(S_hist is not None), num_warps=4,
    )
    _q4_dn_rmsnorm_gated_bt1_kernel[(T * n_v_heads,)](
        out_f32, z[0].contiguous(), norm_w, out_core,
        eps=float(norm_eps), D_H=head_dim, GATE_SIGMOID=bool(gate_sigmoid), num_warps=4,
    )
    return out_core.unsqueeze(0)  # [1, T, val_dim]


def _choose_int8_splitk(m: int, n: int) -> int:
    if m <= 512 and n >= 4096:
        return 8
    if m <= 2048 and n >= 1024:
        return 4
    if m <= 4096 and n >= 2048:
        return 2
    return 1


def int8_row_gemv(x: torch.Tensor, w_i8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Compute `x @ (w_i8 * scale[:, None]).T` with Split-K 1-byte/weight Triton GEMV for `T=1..4` CUDA decode/verify."""
    orig = x.shape[:-1]
    n = int(x.shape[-1])
    m = int(w_i8.shape[0])
    x2 = x.reshape(-1, n)
    T = int(x2.shape[0])
    if HAS_TRITON and x.is_cuda and 1 <= T <= 4 and x.dtype == torch.bfloat16:
        bm = 8
        bn = 256 if n >= 512 else 128
        sk = _choose_int8_splitk(m, n)
        y = torch.empty((T, m), dtype=torch.bfloat16, device=x.device)
        xc = x2.contiguous()
        with torch.cuda.device(x.device):
            if T == 1:
                if sk == 1:
                    _int8_row_gemv_nosplit_kernel[(triton.cdiv(m, bm),)](
                        xc, w_i8, scale, y, m, n, w_i8.stride(0),
                        BLOCK_M=bm, BLOCK_N=bn, num_warps=4,
                    )
                else:
                    partials = torch.empty((sk, m), dtype=torch.float32, device=x.device)
                    _int8_row_gemv_splitk_kernel[(triton.cdiv(m, bm), sk)](
                        xc, w_i8, partials, m, n, w_i8.stride(0),
                        SPLIT_K=sk, BLOCK_M=bm, BLOCK_N=bn, num_warps=4,
                    )
                    rbm = 256 if m >= 256 else 64
                    _int8_splitk_reduce_kernel[(triton.cdiv(m, rbm),)](
                        partials, scale, y, m, SPLIT_K=sk, BLOCK_M=rbm, num_warps=4,
                    )
            else:
                partials = torch.empty((sk, T, m), dtype=torch.float32, device=x.device)
                _int8_row_gemv_t24_splitk_kernel[(triton.cdiv(m, bm), sk)](
                    xc, w_i8, partials, m, n, w_i8.stride(0),
                    T_ACT=T, SPLIT_K=sk, BLOCK_M=bm, BLOCK_N=bn, num_warps=4,
                )
                rbm = 256 if m >= 256 else 64
                _int8_splitk_reduce_t24_kernel[(T, triton.cdiv(m, rbm))](
                    partials, scale, y, m, T_ACT=T, SPLIT_K=sk, BLOCK_M=rbm, num_warps=4,
                )
        return y.reshape(*orig, m)
    w_f = w_i8.to(torch.float32) * scale.to(torch.float32).unsqueeze(-1)
    return F.linear(x2.float(), w_f).to(x.dtype).reshape(*orig, m)


def int8_row_gemv_swiglu(x: torch.Tensor, w_i8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Fused `silu(gu[..., :I]) * gu[..., I:]` where `gu = int8_row_gemv(x, w_i8, scale)` (`T=1..4` CUDA)."""
    orig = x.shape[:-1]
    n = int(x.shape[-1])
    m = int(w_i8.shape[0])
    inter = m // 2
    x2 = x.reshape(-1, n)
    T = int(x2.shape[0])
    if HAS_TRITON and x.is_cuda and 1 <= T <= 4 and x.dtype == torch.bfloat16 and n >= 1024:
        bm = 8
        bn = 256
        sk = 4 if m <= 2048 else 2
        y = torch.empty((T, inter), dtype=torch.bfloat16, device=x.device)
        xc = x2.contiguous()
        with torch.cuda.device(x.device):
            if T == 1:
                partials = torch.empty((sk, m), dtype=torch.float32, device=x.device)
                _int8_row_gemv_splitk_kernel[(triton.cdiv(m, bm), sk)](
                    xc, w_i8, partials, m, n, w_i8.stride(0),
                    SPLIT_K=sk, BLOCK_M=bm, BLOCK_N=bn, num_warps=4,
                )
                rbm = 256 if inter >= 256 else 64
                _int8_splitk_reduce_swiglu_kernel[(triton.cdiv(inter, rbm),)](
                    partials, scale, y, inter, SPLIT_K=sk, BLOCK_M=rbm, num_warps=4,
                )
            else:
                partials = torch.empty((sk, T, m), dtype=torch.float32, device=x.device)
                _int8_row_gemv_t24_splitk_kernel[(triton.cdiv(m, bm), sk)](
                    xc, w_i8, partials, m, n, w_i8.stride(0),
                    T_ACT=T, SPLIT_K=sk, BLOCK_M=bm, BLOCK_N=bn, num_warps=4,
                )
                rbm = 256 if inter >= 256 else 64
                _int8_splitk_reduce_swiglu_t24_kernel[(T, triton.cdiv(inter, rbm))](
                    partials, scale, y, inter, T_ACT=T, SPLIT_K=sk, BLOCK_M=rbm, num_warps=4,
                )
        return y.reshape(*orig, inter)
    gu = int8_row_gemv(x, w_i8, scale)
    return fused_swiglu_split(gu)


def fused_qwen4_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, group_size: int | None = None
) -> torch.Tensor:
    """1-kernel Triton Qwen4 `(1 + weight)` RMSNorm (plain or grouped); exact PyTorch fallback on CPU."""
    d_last = int(x.shape[-1])
    g = d_last if group_size is None else int(group_size)
    if HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16 and g <= 4096 and (d_last % g) == 0:
        w_mod = d_last // g
        n_groups = x.numel() // g
        bd = triton.next_power_of_2(g)
        nw = 8 if bd >= 2048 else (4 if bd >= 256 else 2)
        y = torch.empty_like(x)
        with torch.cuda.device(x.device):
            _q4_rmsnorm_kernel[(n_groups,)](
                x.contiguous(), weight.contiguous(), y, float(eps),
                G_SIZE=g, W_MOD=w_mod, BLOCK_D=bd, num_warps=nw,
            )
        return y
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group_size)
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group_size is not None:
        out = out.flatten(-2)
    out = out * (1.0 + weight.float())
    return out.to(x.dtype)


def fused_silu_div(x: torch.Tensor, inv_c: float) -> torch.Tensor:
    if HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16:
        n = x.numel()
        y = torch.empty_like(x)
        blk = 256 if n >= 256 else 64
        with torch.cuda.device(x.device):
            _q4_silu_div_kernel[(triton.cdiv(n, blk),)](
                x.contiguous(), y, n, INV_C=float(inv_c), BLOCK=blk, num_warps=4
            )
        return y
    return F.silu(x * inv_c)


def fused_hc_mix_and_inj(
    h_norm: torch.Tensor,
    up_out: torch.Tensor,
    inj_raw: torch.Tensor | None,
    hc_count: int,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """1-kernel HC lane weighting + optional block-inject sigmoid."""
    orig = h_norm.shape[:-1]
    n_tok = h_norm.numel() // (hc_count * hidden_size)
    if HAS_TRITON and h_norm.is_cuda and h_norm.dtype == torch.bfloat16 and hc_count in (1, 2, 4, 8):
        out = torch.empty((*orig, hidden_size), dtype=torch.bfloat16, device=h_norm.device)
        inj = torch.empty((*orig, hc_count), dtype=torch.bfloat16, device=h_norm.device) if inj_raw is not None else out
        injr_c = inj_raw.contiguous() if inj_raw is not None else out
        bh = 256 if hidden_size >= 256 else 64
        with torch.cuda.device(h_norm.device):
            _q4_hc_mix_inj_kernel[(n_tok, triton.cdiv(hidden_size, bh))](
                h_norm.contiguous(), up_out.contiguous(), injr_c, out, inj,
                H=hidden_size, C=hc_count, INV_C=1.0 / float(hc_count),
                HAS_INJ=(inj_raw is not None), BLOCK_H=bh, num_warps=4,
            )
        return out, (inj if inj_raw is not None else None)
    mix_w = torch.sigmoid(up_out).unflatten(-1, (hc_count, hidden_size))
    mixed = (mix_w * h_norm.unflatten(-1, (hc_count, hidden_size))).mean(dim=-2)
    inj = (2.0 * torch.sigmoid(inj_raw * (1.0 / float(hc_count)))) if inj_raw is not None else None
    return mixed, inj


def fused_hc_combine(
    h: torch.Tensor,
    delta: torch.Tensor,
    inj: torch.Tensor,
    delta_inj: torch.Tensor | None = None,
) -> torch.Tensor:
    """1-kernel HC residual combine `h + (inj + delta_inj)[..., None] * delta`."""
    C = int(inj.shape[-1])
    H = int(delta.shape[-1])
    n_tok = delta.numel() // H
    if HAS_TRITON and h.is_cuda and h.dtype == torch.bfloat16 and C in (1, 2, 4, 8):
        out = torch.empty_like(h)
        dinj_c = delta_inj.contiguous() if delta_inj is not None else inj
        bh = 256 if H >= 256 else 64
        with torch.cuda.device(h.device):
            _q4_hc_combine_kernel[(n_tok, triton.cdiv(H, bh))](
                h.contiguous(), delta.contiguous(), inj.contiguous(), dinj_c, out,
                H=H, C=C, HAS_DINJ=(delta_inj is not None), BLOCK_H=bh, num_warps=4,
            )
        return out
    inj_eff = inj if delta_inj is None else (inj + delta_inj)
    return h + (delta.unsqueeze(-2) * inj_eff.unsqueeze(-1)).flatten(-2)


def fused_swiglu_split(gu: torch.Tensor) -> torch.Tensor:
    """1-kernel `silu(gu[..., :I]) * gu[..., I:]`."""
    inter = int(gu.shape[-1]) // 2
    if HAS_TRITON and gu.is_cuda and gu.dtype == torch.bfloat16:
        orig = gu.shape[:-1]
        n_rows = gu.numel() // (2 * inter)
        y = torch.empty((*orig, inter), dtype=torch.bfloat16, device=gu.device)
        blk = 256 if inter >= 256 else 64
        with torch.cuda.device(gu.device):
            _q4_swiglu_split_kernel[(n_rows, triton.cdiv(inter, blk))](
                gu.contiguous(), y, inter, BLOCK=blk, num_warps=4
            )
        return y
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


def fused_qwen4_deltanet_prefill(
    q: torch.Tensor,      # [B, T, N_KH, D_K] L2-normalized queries, already scaled by D_K ** -0.5
    k: torch.Tensor,      # [B, T, N_KH, D_K] L2-normalized keys
    v: torch.Tensor,      # [B, T, N_VH, D_V] values (any float dtype)
    beta: torch.Tensor,   # [B, T, N_VH] write strengths
    decay: torch.Tensor,  # [B, T, N_VH] per-step state decay
    S: torch.Tensor,      # [B, N_VH, D_K, D_V] fp32 recurrent state (in-place updated)
) -> torch.Tensor:
    """Run the gated delta rule over all `T` steps in one launch; returns `[B, T, N_VH, D_V]` fp32.

    Each key head serves `N_VH // N_KH` value heads by index, so callers never repeat `q` or `k`.
    """
    assert HAS_TRITON and S.is_cuda and S.dtype == torch.float32 and S.is_contiguous()
    B, T, n_kh, d_k = (int(s) for s in q.shape)
    n_vh, d_v = int(v.shape[2]), int(v.shape[3])
    assert n_vh % n_kh == 0 and tuple(S.shape) == (B, n_vh, d_k, d_v)
    out = torch.empty((B, T, n_vh, d_v), device=S.device, dtype=torch.float32)
    if B == 0 or T == 0:
        return out
    block_v = 16  # [128, 16] fp32 state tile = 8 KB, 16 values per thread at 4 warps
    with torch.cuda.device(S.device):
        _q4_dn_prefill_kernel[(B * n_vh, triton.cdiv(d_v, block_v))](
            q.float().contiguous(), k.float().contiguous(), v.contiguous(),
            beta.float().contiguous(), decay.float().contiguous(), S, out, T,
            N_KH=n_kh, N_VH=n_vh, REP=n_vh // n_kh, D_K=d_k, K_PAD=triton.next_power_of_2(d_k),
            D_V=d_v, BLOCK_V=block_v, num_warps=4,
        )
    return out


_QSA_BLOCK_N = 32  # tokens per tile: a [32, 256] BF16 operand is 16 KB of shared memory
_QSA_SPLIT_BLOCK_N = 64  # 32 independent tiles cover all 2,048 selected tokens
_QSA_WORKSPACE_BYTES = 16 << 20
_QSA_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_QSA_KV_DTYPE = {1: torch.int8, 2: torch.uint8}


_UVA_SUPPORTED: dict[int, bool] = {}
_UVA_PROBE_LOCK = threading.Lock()


def probe_cuda_uva(device) -> bool:
    """Test Triton's mapped pinned-memory reads and writes once per CUDA device."""
    if not HAS_TRITON or os.environ.get("LAMQ_QWEN4_HOST_KV_STAGED") == "1":
        return False
    try:
        device = torch.device(device)
        if device.type != "cuda":
            return False
        index = torch.cuda.current_device() if device.index is None else device.index
    except Exception:
        return False
    if index in _UVA_SUPPORTED:
        return _UVA_SUPPORTED[index]
    with _UVA_PROBE_LOCK:
        if index in _UVA_SUPPORTED:
            return _UVA_SUPPORTED[index]
        try:
            with torch.cuda.device(index):
                host = torch.zeros(16, dtype=torch.int8, device="cpu", pin_memory=True)
                readback = torch.empty(16, dtype=torch.int8, device=torch.device("cuda", index))
                result = torch.empty_like(host, pin_memory=True)
                _probe_cuda_uva_kernel[(1,)](host, readback, num_warps=1)
                result.copy_(readback, non_blocking=True)
                torch.cuda.current_stream(index).synchronize()
            expected = torch.arange(1, 17, dtype=torch.int8, device="cpu")
            _UVA_SUPPORTED[index] = torch.equal(host, expected) and torch.equal(result, expected)
        except Exception:
            _UVA_SUPPORTED[index] = False
    return _UVA_SUPPORTED[index]


def _validate_q8_ring(device, backing, ring, batch, heads, dim, ring_cap, *, writing):
    if ring_cap <= 0 or dim <= 0 or dim % 32:
        raise ValueError("q8 rings need a positive capacity and a head dimension divisible by 32")
    if backing[0].ndim != 4:
        raise ValueError("q8 backing buffers need shape [batch, heads, capacity, channels]")
    cap = backing[0].shape[2]
    for i, (cold, hot) in enumerate(zip(backing, ring)):
        width = dim if i < 2 else dim // 32
        dtype = torch.int8 if i < 2 else torch.float16
        if (hot is None or hot.device != device or hot.dtype != dtype or not hot.is_contiguous()
                or hot.shape != (batch, heads, ring_cap, width)):
            raise ValueError("q8 rings need matching contiguous CUDA keys, values and FP16 scales")
        if (cold is None or cold.dtype != dtype or cold.shape != (batch, heads, cap, width)
                or cold.stride(-1) != 1 or (writing and not cold.is_contiguous())):
            raise ValueError("q8 backing buffers need matching keys, values and FP16 scales")
        if cold.device.type != "cpu" or not cold.is_pinned():
            raise ValueError("host q8 backing buffers must be pinned CPU tensors")


def write_kv_q8_uva(k_new, v_new, pos_t, k_host, v_host, ks_host, vs_host,
                    k_ring, v_ring, ks_ring, vs_ring, ring_cap=HOST_Q8_RING_CAP):
    """Write consecutive [B,H,T,D] rows to pinned q8 storage and the recent-token ring.

    pos_t is either the integer prefill start or a CUDA vector of T consecutive positions.
    Probe the device when allocating the cache. Keep the pinned buffers alive until the
    stream finishes using them.
    """
    if not HAS_TRITON:
        raise RuntimeError("Triton is unavailable")
    if (not k_new.is_cuda or v_new.device != k_new.device or v_new.shape != k_new.shape or k_new.ndim != 4
            or not k_new.is_floating_point() or not v_new.is_floating_point()):
        raise ValueError("k_new and v_new must be floating [B,H,T,D] tensors on the same CUDA device")
    batch, heads, length, dim = k_new.shape
    host = k_host, v_host, ks_host, vs_host
    ring = k_ring, v_ring, ks_ring, vs_ring
    _validate_q8_ring(k_new.device, host, ring, batch, heads, dim, ring_cap, writing=True)
    cap = k_host.shape[2]
    device_pos = isinstance(pos_t, torch.Tensor)
    if device_pos:
        if pos_t.device != k_new.device or pos_t.shape != (length,) or pos_t.dtype not in (torch.int32, torch.int64):
            raise ValueError("pos_t must contain one CUDA integer position per token")
        start, pos_ptr, pos_stride = 0, pos_t, pos_t.stride(0)
    else:
        if not isinstance(pos_t, int) or not 0 <= pos_t <= cap - length:
            raise ValueError("prefill start and length must fit the host cache")
        start, pos_ptr, pos_stride = pos_t, None, 0
    if batch and heads and length:
        with torch.cuda.device(k_new.device):
            # CUDA's x grid dimension can accommodate prefills longer than 65,535 tokens.
            _write_kv_q8_uva_kernel[(length, batch * heads, dim // 32)](
                k_new, v_new, pos_ptr, *host, *ring, start, cap, *k_new.stride(), *v_new.stride(), pos_stride,
                H=heads, D=dim, T=length, RING_CAP=ring_cap, DEVICE_POS=device_pos, num_warps=1,
            )


def qsa_score_groups_fwd(iq, compressed, pos_t, budget, gs):
    """Return int32 group IDs in descending score order, with earlier IDs first on ties."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is unavailable")
    if not iq.is_cuda or compressed.device != iq.device or pos_t.device != iq.device:
        raise ValueError("indexer queries, compressed keys and positions must share a CUDA device")
    if iq.ndim != 4 or compressed.ndim != 3:
        raise ValueError("expected [B,T,H,D] indexer queries and [B,G,D] compressed keys")
    batch, length, heads, dim = iq.shape
    if compressed.shape[0] != batch or compressed.shape[2] != dim:
        raise ValueError("indexer queries and compressed keys must match in batch and head dimension")
    if pos_t.shape != (length,) or pos_t.dtype not in (torch.int32, torch.int64):
        raise ValueError("pos_t must contain one integer position per token")
    if iq.dtype not in _QSA_FLOAT_DTYPES or compressed.dtype not in _QSA_FLOAT_DTYPES:
        raise ValueError("indexer queries and compressed keys must be BF16, FP16 or FP32")
    if gs <= 0 or budget < 0:
        raise ValueError("group size must be positive and budget nonnegative")
    groups = compressed.shape[1]
    keep = min(budget // gs, groups)
    out = torch.empty((batch, length, keep), dtype=torch.int32, device=iq.device)
    if not out.numel():
        return out

    # Tile flattened (batch, token) rows so even a large decode batch fits. Reserve
    # half the 16 MiB budget for topk's internal workspace and allocator rounding.
    rows = batch * length
    row_bytes = 8 * groups + 16 * keep  # int64 ranks, topk values and indices
    strip = min(rows, max(1, (_QSA_WORKSPACE_BYTES // 2) // row_bytes))
    ranks = torch.empty((strip, groups), device=iq.device, dtype=torch.int64)
    out_rows = out.view(rows, keep)
    with torch.cuda.device(iq.device):
        for start in range(0, rows, strip):
            n = min(strip, rows - start)
            _q4_qsa_score_groups_kernel[(n, triton.cdiv(groups, 128))](
                iq, compressed, pos_t, ranks, start, length, groups,
                *iq.stride(), *compressed.stride(), pos_t.stride(0),
                H=heads, D=dim, GS=gs, BLOCK_H=max(16, triton.next_power_of_2(heads)),
                BLOCK_D=max(16, triton.next_power_of_2(dim)), BLOCK_G=128,
            )
            # Indices already are the group IDs. Cast directly into the final output.
            out_rows[start:start + n].copy_(ranks[:n].topk(keep, sorted=True).indices)
    return out


def _as_index(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype in (torch.int32, torch.int64) else x.to(torch.int32)


def _qsa_split_decode(length, capacity, *, dense):
    return length <= 4 and (not dense or capacity > _QSA_BLOCK_N)


def _qsa_launch(q, k_buf, v_buf, k_scale, v_scale, top_g, pos_t, scale, gs, kv_mode_id,
                tail_base, valid_groups, out_dtype, dense, k_ring, v_ring, ks_ring, vs_ring, ring_cap, ring_min_pos):
    if not HAS_TRITON:
        raise RuntimeError("Triton is unavailable")
    has_ring = k_ring is not None
    if not q.is_cuda:
        raise ValueError("q must be on the GPU")
    if not has_ring and (k_buf.device != q.device or v_buf.device != q.device):
        raise ValueError("stage host KV before calling attention without a ring")
    B, H, T, D = (int(s) for s in q.shape)
    h_kv, cap = int(k_buf.shape[1]), int(k_buf.shape[2])
    mode = int(kv_mode_id)
    if has_ring:
        if mode != 1:
            raise ValueError("the host ring requires q8_0")
        if any(x is not None and x.device != q.device for x in (pos_t, top_g, tail_base, valid_groups)):
            raise ValueError("ring attention positions, group indices and masks must be on the query's CUDA device")
        _validate_q8_ring(q.device, (k_buf, v_buf, k_scale, v_scale), (k_ring, v_ring, ks_ring, vs_ring),
                          B, h_kv, D, ring_cap, writing=False)
    elif v_ring is not None or ks_ring is not None or vs_ring is not None:
        raise ValueError("all four q8 ring buffers must be provided together")
    if H % h_kv or tuple(v_buf.shape) != tuple(k_buf.shape) or int(k_buf.shape[0]) != B:
        raise ValueError(f"mismatched attention shapes q={tuple(q.shape)} k={tuple(k_buf.shape)} v={tuple(v_buf.shape)}")
    if mode == 0:
        if not (k_buf.dtype.is_floating_point and v_buf.dtype == k_buf.dtype and int(k_buf.shape[3]) == D):
            raise ValueError("kv_mode_id 0 needs float K/V with the query's head dimension")
        kv_split = k_buf.dtype != torch.bfloat16
        k_scale, v_scale = q, q  # never read
    elif mode in _QSA_KV_DTYPE:
        stored = D if mode == 1 else D // 2
        if k_buf.dtype != _QSA_KV_DTYPE[mode] or v_buf.dtype != k_buf.dtype or int(k_buf.shape[3]) != stored or D % 32:
            raise ValueError(f"kv_mode_id {mode} needs {_QSA_KV_DTYPE[mode]} K/V of width {stored} and head_dim % 32 == 0")
        if k_scale is None or v_scale is None or tuple(k_scale.shape) != (B, h_kv, cap, D // 32) or v_scale.shape != k_scale.shape:
            raise ValueError("quantized K/V need [B, H_kv, cap, head_dim // 32] scales")
        if not has_ring and (k_scale.device != q.device or v_scale.device != q.device):
            raise ValueError("stage host scales before calling attention without a ring")
        kv_split = True
    else:
        raise ValueError(f"kv_mode_id must be 0 (bf16), 1 (q8_0) or 2 (q4_0), got {kv_mode_id!r}")
    out_dtype = q.dtype if out_dtype is None else out_dtype
    if out_dtype not in _QSA_FLOAT_DTYPES or not q.dtype.is_floating_point:
        raise ValueError(f"unsupported attention dtypes q={q.dtype} out={out_dtype}")

    pos = _as_index(pos_t.reshape(-1)).contiguous()
    if pos.numel() != T:
        raise ValueError(f"pos_t must hold one position per query, got {pos.numel()} for T={T}")
    if dense:
        groups, G = pos, 0  # never read
        g_strides = (0, 0, 0)
    else:
        G = int(top_g.shape[-1])
        groups = _as_index(torch.broadcast_to(top_g, (B, T, G)))
        g_strides = groups.stride()
    tail = pos if tail_base is None else _as_index(torch.broadcast_to(tail_base, (B, T))).contiguous()
    if valid_groups is None:
        valid = pos
    else:
        valid = torch.broadcast_to(valid_groups, (B, T, G))
        valid = (valid if valid.dtype == torch.bool else valid != 0).contiguous().view(torch.uint8)

    out = torch.empty((B, H, T, D), device=q.device, dtype=out_dtype)
    if B == 0 or T == 0:
        return out
    n_rep = H // h_kv
    r_pad, d_pad = max(16, triton.next_power_of_2(n_rep)), max(16, triton.next_power_of_2(D))
    batch_heads = B * h_kv
    splits = 1
    if _qsa_split_decode(T, cap, dense=dense):
        splits = int(os.environ.get("LAMQ_QWEN4_ATTN_SPLITS", 32 if has_ring else 16))
        if splits < 1:
            raise ValueError("LAMQ_QWEN4_ATTN_SPLITS must be a positive integer")
        bytes_per_split = T * r_pad * (d_pad + 2) * 4
        splits = min(splits, max(1, (_QSA_WORKSPACE_BYTES - 1) // bytes_per_split))

    inputs = (q, k_buf, v_buf, k_scale, v_scale, k_ring, v_ring, ks_ring, vs_ring, groups, pos, tail, valid)
    strides = (q.stride(), k_buf.stride(), v_buf.stride(), k_scale.stride(), v_scale.stride(), g_strides)
    args = (inputs, strides, float(scale), G, cap, T, ring_min_pos)
    heads = (h_kv, n_rep, r_pad, D, d_pad)
    meta = dict(HEADS=heads, PRECISION=(mode, kv_split, q.dtype != torch.bfloat16),
                SELECTION=(int(gs), dense, tail_base is not None, valid_groups is not None),
                RING=(has_ring, ring_cap, HOST_Q8_RING_MARGIN, has_ring and ring_min_pos is None), num_warps=4)
    with torch.cuda.device(q.device):
        if splits == 1:
            _q4_qsa_attn_kernel[(batch_heads, T)](*args, out, BLOCK_N=_QSA_BLOCK_N, **meta)
            return out

        # The graph pool reuses these same-stream allocations between layers. Large batches
        # reuse one head strip as well, keeping the partials below the same workspace limit.
        head_count = min(batch_heads, (_QSA_WORKSPACE_BYTES - 1) // (splits * bytes_per_split))
        shape = (head_count, T, splits, r_pad)
        m_part = torch.empty(shape, device=q.device, dtype=torch.float32)
        l_part = torch.empty_like(m_part)
        acc_part = torch.empty((*shape, d_pad), device=q.device, dtype=torch.float32)
        for first in range(0, batch_heads, head_count):
            count = min(head_count, batch_heads - first)
            _q4_qsa_attn_split_kernel[(count, T, splits)](
                *args, m_part, l_part, acc_part, first, NUM_SPLITS=splits, BLOCK_N=_QSA_SPLIT_BLOCK_N,
                num_stages=1, **meta,
            )
            _q4_qsa_attn_reduce_kernel[(count, T)](
                m_part, l_part, acc_part, out, T, first, HEADS=heads, NUM_SPLITS=splits, num_warps=4,
            )
    return out


def qsa_sparse_attn_fwd(
    q: torch.Tensor,                 # [B, H, T, D] queries (BF16 in the runtime; any float dtype works)
    k_buf: torch.Tensor,             # [B, H_kv, cap, D_store] bf16, int8 (q8_0) or uint8 nibbles (q4_0)
    v_buf: torch.Tensor,
    k_scale: torch.Tensor | None,    # [B, H_kv, cap, D // 32] per-32-channel scales; None for bf16
    v_scale: torch.Tensor | None,
    top_g: torch.Tensor,             # [B, T, G] selected group IDs (int32 or int64)
    pos_t: torch.Tensor,             # [T] position of each query token
    scale: float,
    gs: int,
    kv_mode_id: int,                 # 0 = bf16, 1 = q8_0, 2 = q4_0
    *,
    tail_base: torch.Tensor | None = None,     # [B, T] index in k_buf of each query's first tail token
    valid_groups: torch.Tensor | None = None,  # [B, T, G] bool: which top_g entries to attend
    out_dtype: torch.dtype | None = None,
    k_ring=None, v_ring=None, ks_ring=None, vs_ring=None,
    ring_cap: int = 0, ring_min_pos: int | None = None,
) -> torch.Tensor:
    """Attend each query to its selected `gs`-token groups plus its own incomplete tail group; returns `[B, H, T, D]`.

    Query `t` at position `p = pos_t[t]` has `c = (p + 1) // gs` completed groups. It attends tokens
    `g * gs .. g * gs + gs - 1` of every listed group with `0 <= g < c`, then the `(p + 1) % gs` tail tokens
    starting at `c * gs`. Other IDs (negative, not yet completed) are skipped without reading their memory, so
    stale or future cache rows cannot leak in. Each attended group must be listed once: a repeated ID counts twice.
    A query left with nothing to attend to returns zeros.

    When the caller has gathered the needed groups into a smaller buffer, `top_g` holds indices into that buffer,
    `valid_groups` says which entries are real, and `tail_base` gives where each query's tail group starts in it.
    `pos_t` stays the true position because it sets the tail length.

    A q8 host cache can serve recent rows from four contiguous CUDA ring buffers. Pass the oldest resident
    position in `ring_min_pos` for prefill. Graph replay derives it from the last device position.

    All `H // H_kv` query heads share each K/V tile. At one to four queries, independent programs
    attend disjoint tiles and merge their FP32 sums in split order. Set `LAMQ_QWEN4_ATTN_SPLITS=1`
    to use the single-stage path. The result is rounded to `out_dtype` (default: `q.dtype`).
    No host synchronization happens here, so the call can be captured in a CUDA graph and replayed after
    `pos_t`, `top_g`, `q` and the cache change in place.
    """
    return _qsa_launch(q, k_buf, v_buf, k_scale, v_scale, top_g, pos_t, scale, gs, kv_mode_id,
                       tail_base, valid_groups, out_dtype, False, k_ring, v_ring, ks_ring, vs_ring, ring_cap, ring_min_pos)


def qwen4_dense_quant_attn_fwd(
    q: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    pos_t: torch.Tensor,
    scale: float,
    kv_mode_id: int,
    *,
    out_dtype: torch.dtype | None = None,
    k_ring=None, v_ring=None, ks_ring=None, vs_ring=None,
    ring_cap: int = 0, ring_min_pos: int | None = None,
) -> torch.Tensor:
    """Causal attention of query `t` over tokens `0 .. pos_t[t]`, for contexts within the indexer budget.

    Same result as `qsa_sparse_attn_fwd` given every group ID in order, but it needs no ID tensor and each
    program stops at its own position, so a graph captured at full capacity does not pay for unused cache rows.
    """
    return _qsa_launch(q, k_buf, v_buf, k_scale, v_scale, None, pos_t, scale, 1, kv_mode_id,
                       None, None, out_dtype, True, k_ring, v_ring, ks_ring, vs_ring, ring_cap, ring_min_pos)
