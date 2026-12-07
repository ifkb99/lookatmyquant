"""High-efficiency Apple Silicon MLX / Metal 4 inference engine for LookAtMyQuant
`qwen4-packed-1` and `qwen4-packed-1-split` models.

Performance architecture (zero accuracy compromise, exact parity with `runtime_cuda.qwen4`):
  - Tiled sparse attention and chunked prompt evaluation with bounded intermediate storage
  - Fused Metal 4 `DenseStage` across `QKV+Z`, `Q+K+V`, `shared gate+up`, `PLE key+value`, `hc_dn/up`,
    and the entire 248K-row bucketed `lm_head` (1 Metal 4 launch instead of 11!)
  - Single-launch multi-format `UnifiedMoESide` + batched Metal RHT across all 8 active experts (E=256)
    on whole-RAM builds, plus 4096B-aligned `os.pread` + 256 MB LRU cold-expert cache for Stage 5/6 splits
  - Pre-allocated static KV + QSA compressed-group + GDN + PLE caches
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from runtime_cuda.format_metadata import e4m3_table_np
from runtime_cuda.qwen4.codec import (
    ColdExpertBlobStore,
    E2M1_NP,
    ID_TO_FMT,
    PLETableReader,
    Qwen4Config,
    compute_qwen4_ngram_ids_np,
    decode_trellis_np,
    fwht_pow2_np,
    h16_matrix_np,
    normalize_qwen4_kv,
    unpack_lm_codes_np,
    unpack_signs_np,
)

from .. import lamq as L
from ..prompt_cache_disk import CudaPromptCache
from ..inkling.fast_kernels import (
    DenseStage,
    FMT_ID as FK_FMT_ID,
    UnifiedMoESide,
    build_fast_luts,
)

_FAST_DENSE_FMTS = {"rtr1", "rtr2", "rtr3", "rtr4", "lm6", "lm8"}
_FAST_MOE_FMTS = {"rtr1", "rtr2", "rtr3", "rtr4", "nvfp4r"}

_E2M1_MX: mx.array | None = None
_E4M3_MX: mx.array | None = None
_H16_MX: mx.array | None = None


def _nvfp4_luts_mx() -> tuple[mx.array, mx.array, mx.array]:
    global _E2M1_MX, _E4M3_MX, _H16_MX
    if _E2M1_MX is None:
        _E2M1_MX = mx.array(E2M1_NP, dtype=mx.float32)
        _E4M3_MX = mx.array(e4m3_table_np(), dtype=mx.float32)
        _H16_MX = mx.array(h16_matrix_np(), dtype=mx.float32)
    return _E2M1_MX, _E4M3_MX, _H16_MX


def _u32_view(arr: mx.array, m: int) -> mx.array:
    return arr.view(mx.uint32).reshape(m, -1)


_ROT_P_CACHE: dict[tuple[int, bool], tuple[int, int, mx.array]] = {}


def _rot_apply_vec(x: mx.array, signs: mx.array, transpose: bool = False) -> mx.array:
    """Single-launch Metal normalized randomized Hadamard (`x`: `[..., n]`, `signs`: `[n]` or `[S, n]`)."""
    n = x.shape[-1]
    key = (n, transpose)
    ent = _ROT_P_CACHE.get(key)
    if ent is None:
        A, p = L._factor(n)
        P = np.ones((1, 1), dtype=np.float32) if p == 1 else (
            np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float32) if p == 2 else L._paley(p - 1).astype(np.float32)
        )
        Pm = mx.array((P.T if transpose else P).reshape(-1))
        ent = _ROT_P_CACHE[key] = (A, p, Pm)
    A, p, Pm = ent
    return L.rot_apply(x.astype(mx.float32), signs.astype(mx.float32), Pm, A, p, transpose)


def _block16_rht_in_mx(x: mx.array, s_blk: mx.array) -> mx.array:
    _, _, H16 = _nvfp4_luts_mx()
    orig = x.shape
    n = orig[-1]
    if s_blk.ndim == 2:
        xb = x.astype(mx.float32).reshape(orig[0], n // 16, 16) * s_blk.astype(mx.float32)[:, None, :]
    else:
        xb = x.astype(mx.float32).reshape(-1, n // 16, 16) * s_blk.astype(mx.float32)[None, None, :]
    return (xb @ H16.T).reshape(orig)


@mx.compile
def _rms_norm_plain_c(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    dt = x.dtype
    xf = x.astype(mx.float32)
    out = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (out * (1.0 + weight.astype(mx.float32))).astype(dt)


@mx.compile
def _rms_norm_group_c(x: mx.array, weight: mx.array, eps: float, group_size: int) -> mx.array:
    dt = x.dtype
    xf = x.astype(mx.float32)
    orig = xf.shape
    xg = xf.reshape(*orig[:-1], -1, group_size)
    out = (xg * mx.rsqrt(mx.mean(xg * xg, axis=-1, keepdims=True) + eps)).reshape(orig)
    return (out * (1.0 + weight.astype(mx.float32))).astype(dt)


def qwen4_rms_norm_mx(x: mx.array, weight: mx.array, eps: float = 1e-6, group_size: int | None = None) -> mx.array:
    if group_size is not None:
        return _rms_norm_group_c(x, weight, eps, group_size)
    return _rms_norm_plain_c(x, weight, eps)


@mx.compile
def _rms_norm_gated_sig_c(x: mx.array, gate: mx.array, weight: mx.array, eps: float) -> mx.array:
    dt = x.dtype
    xf = x.astype(mx.float32)
    out = (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(dt) * weight
    return (out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(dt)


@mx.compile
def _rms_norm_gated_silu_c(x: mx.array, gate: mx.array, weight: mx.array, eps: float) -> mx.array:
    dt = x.dtype
    xf = x.astype(mx.float32)
    out = (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(dt) * weight
    return (out.astype(mx.float32) * nn.silu(gate.astype(mx.float32))).astype(dt)


def qwen4_rms_norm_gated_mx(
    x: mx.array, gate: mx.array, weight: mx.array, eps: float = 1e-6, activation: str = "sigmoid"
) -> mx.array:
    if activation == "sigmoid":
        return _rms_norm_gated_sig_c(x, gate, weight, eps)
    return _rms_norm_gated_silu_c(x, gate, weight, eps)


@mx.compile
def _hc_silu_div_c(x: mx.array, inv_c: float) -> mx.array:
    return nn.silu(x * inv_c)


@mx.compile
def _hc_mix_c(up_out: mx.array, h_norm: mx.array, hc_count: int, hidden_size: int) -> mx.array:
    w = mx.sigmoid(up_out).reshape(*h_norm.shape[:-1], hc_count, hidden_size)
    return mx.mean(w * h_norm.reshape(*h_norm.shape[:-1], hc_count, hidden_size), axis=-2)


@mx.compile
def _hc_inj_c(raw: mx.array, inv_c: float) -> mx.array:
    return 2.0 * mx.sigmoid(raw * inv_c)


@mx.compile
def _hc_combine_c(hyper_in: mx.array, delta: mx.array, inj: mx.array) -> mx.array:
    return hyper_in + (mx.expand_dims(delta, axis=-2) * mx.expand_dims(inj, axis=-1)).reshape(hyper_in.shape)


@mx.compile
def _pc_swiglu_c(gu: mx.array, inter: int) -> mx.array:
    return nn.silu(gu[..., :inter]) * gu[..., inter:]


@mx.compile
def _fa_gate_c(attn_out: mx.array, gate: mx.array) -> mx.array:
    return attn_out * mx.sigmoid(gate)


@mx.compile
def _moe_reduce_c(dn_out: mx.array, top_w: mx.array, sh: mx.array, N: int, k: int, H: int) -> mx.array:
    routed = mx.sum(dn_out.reshape(N, k, H) * mx.expand_dims(top_w, axis=-1), axis=1).astype(sh.dtype)
    return routed + sh


@mx.compile
def _rope_single_c(q: mx.array, cos: mx.array, sin: mx.array, axis: int) -> mx.array:
    c = mx.expand_dims(cos, axis=axis)
    s = mx.expand_dims(sin, axis=axis)
    rd = c.shape[-1]
    h = rd // 2
    qr, qn = q[..., :rd], q[..., rd:]
    qr_rot = mx.concatenate([-qr[..., h:], qr[..., :h]], axis=-1)
    return mx.concatenate([(qr * c) + (qr_rot * s), qn], axis=-1)


@mx.compile
def _rope_pair_c(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array, axis: int):
    c = mx.expand_dims(cos, axis=axis)
    s = mx.expand_dims(sin, axis=axis)
    rd = c.shape[-1]
    h = rd // 2
    qr, qn = q[..., :rd], q[..., rd:]
    qr_rot = mx.concatenate([-qr[..., h:], qr[..., :h]], axis=-1)
    kr, kn = k[..., :rd], k[..., rd:]
    kr_rot = mx.concatenate([-kr[..., h:], kr[..., :h]], axis=-1)
    return (
        mx.concatenate([(qr * c) + (qr_rot * s), qn], axis=-1),
        mx.concatenate([(kr * c) + (kr_rot * s), kn], axis=-1),
    )


def _apply_partial_rope_mx(q: mx.array, k: mx.array | None, cos: mx.array, sin: mx.array, axis: int = 1):
    if k is None:
        return _rope_single_c(q, cos, sin, axis)
    return _rope_pair_c(q, k, cos, sin, axis)


# ---------------------------------------------------------------------------
# 3-kernel fused Metal GatedDeltaNet for T=1 decode (supports sigmoid & silu)
# ---------------------------------------------------------------------------
_QWEN4_GDN_PRE_SRC = """
    // Fused conv1d(k=4) + SiLU + Q/K L2-norm + conv-state shift for 1 token.
    // Threadgroup = one head (DK channels). Layout: [Q (HK*DK) | K (HK*DK) | V (HV*DV)].
    const uint c = thread_position_in_grid.x;
    const uint head = c / DK;
    float s0 = cs[c], s1 = cs[CD + c], s2 = cs[2 * CD + c], s3 = qkv[c];
    float v = s0 * w[c] + s1 * w[CD + c] + s2 * w[2 * CD + c] + s3 * w[3 * CD + c];
    v = float(ACT(v / (1.0f + metal::precise::exp(-v))));
    cs_out[c] = s1;
    cs_out[CD + c] = s2;
    cs_out[2 * CD + c] = s3;
    threadgroup float red[DK / 32];
    float ss = simd_sum(v * v);
    if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint i = 0; i < DK / 32; i++) ss += red[i];
    if (head < 2 * HK) {
        v *= metal::precise::rsqrt(ss + 1e-6f) * (head < HK ? metal::precise::rsqrt((float)DK) : 1.0f);
    }
    out[c] = v;
"""

_QWEN4_GDN_STEP_SRC = """
    // Fused GDN recurrence for 1 token in registers (zero intermediate state writes).
    // Grid: (32, DV, HV), Threadgroup: (32, 1, 1). state layout: [HV, DV, DK].
    const uint hv = thread_position_in_grid.z;
    const uint hk = hv / (HV / HK);
    constexpr int n_per_t = DK / 32;
    const device float* q_ = x + hk * DK;
    const device float* k_ = x + HK * DK + hk * DK;
    const uint dk_idx = thread_position_in_threadgroup.x;
    const uint dv_idx = thread_position_in_grid.y;
    const device float* i_state = state_in + (hv * DV + dv_idx) * DK;
    device float* o_state = state_out + (hv * DV + dv_idx) * DK;
    const float sp = a_p[hv] + dt_bias[hv];
    const float softp = sp > 20.0f ? sp : metal::precise::log(1.0f + metal::precise::exp(sp));
    const float g = metal::precise::exp(A_exp_neg[hv] * softp);
    const float beta = 1.0f / (1.0f + metal::precise::exp(-b_p[hv]));
    float st[n_per_t];
    float kv_mem = 0.0f;
    for (int i = 0; i < n_per_t; ++i) {
        const uint s_idx = n_per_t * dk_idx + i;
        st[i] = i_state[s_idx] * g;
        kv_mem += st[i] * k_[s_idx];
    }
    kv_mem = simd_sum(kv_mem);
    const float delta = (x[2 * HK * DK + hv * DV + dv_idx] - kv_mem) * beta;
    float o = 0.0f;
    for (int i = 0; i < n_per_t; ++i) {
        const uint s_idx = n_per_t * dk_idx + i;
        st[i] = st[i] + k_[s_idx] * delta;
        o += st[i] * q_[s_idx];
        o_state[s_idx] = st[i];
    }
    o = simd_sum(o);
    if (thread_index_in_simdgroup == 0) y[hv * DV + dv_idx] = o;
"""

_QWEN4_GDN_POST_SRC = """
    // Fused per-head RMSNorm + sigmoid/silu(z) gate for 1 token. Threadgroup = one head (DV).
    const uint i = thread_position_in_grid.x;
    const float v = float(ACT(y[i]));
    threadgroup float red[DV / 32];
    float ss = simd_sum(v * v);
    if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint j = 0; j < DV / 32; j++) ss += red[j];
    const float zz = z[i];
    const float g = GATE_SIGMOID ? (1.0f / (1.0f + metal::precise::exp(-zz))) : (zz / (1.0f + metal::precise::exp(-zz)));
    const ACT norm = ACT(v * metal::precise::rsqrt(ss / (float)DV + EPS));
    out[i] = float(ACT(float(norm) * w[i % DV])) * g;
"""

_q4_gdn_pre_k = mx.fast.metal_kernel(
    name="qwen4_gdn_pre", input_names=["qkv", "cs", "w"], output_names=["out", "cs_out"], source=_QWEN4_GDN_PRE_SRC
)
_q4_gdn_step_k = mx.fast.metal_kernel(
    name="qwen4_gdn_step",
    input_names=["x", "a_p", "b_p", "A_exp_neg", "dt_bias", "state_in"],
    output_names=["y", "state_out"],
    source=_QWEN4_GDN_STEP_SRC,
)
_q4_gdn_post_ks: dict[tuple[float, bool], Any] = {}


def _get_q4_gdn_post_k(eps: float, gate_sigmoid: bool):
    key = (eps, gate_sigmoid)
    k = _q4_gdn_post_ks.get(key)
    if k is None:
        src = _QWEN4_GDN_POST_SRC.replace("EPS", f"{eps!r}f").replace("GATE_SIGMOID", "1" if gate_sigmoid else "0")
        k = mx.fast.metal_kernel(
            name=f"qwen4_gdn_post_{int(gate_sigmoid)}_{len(_q4_gdn_post_ks)}",
            input_names=["y", "z", "w"],
            output_names=["out"],
            source=src,
        )
        _q4_gdn_post_ks[key] = k
    return k


def _can_use_dense_stage_mx(fmt: str, n: int) -> bool:
    return (fmt in _FAST_DENSE_FMTS) and (n >= 256) and ((n % 256) == 0)


class _Qwen4DenseStage(DenseStage):
    def matmul_rotated_f16(self, x_rot_f16, T, W_cached=None):
        # The 2..8-row and prefill kernels decode weights at different precision.
        # Keep chunk tails on the tiled prefill kernel.
        if 1 < T <= 8:
            pad = [(0, 0)] * x_rot_f16.ndim
            pad[-2] = (0, 16 - T)
            return super().matmul_rotated_f16(mx.pad(x_rot_f16, pad), 16, W_cached)[:T]
        return super().matmul_rotated_f16(x_rot_f16, T, W_cached)


def _dense_linear(x: mx.array, w: mx.array) -> mx.array:
    # Use the same matrix-tile accumulation for short tails and full prefill
    # chunks. Metal's single-vector kernel can round a BF16 result differently.
    rows = x.reshape(-1, x.shape[-1])
    n = rows.shape[0]
    if n < 16:
        rows = mx.pad(rows, [(0, 16 - n), (0, 0)])
    return (rows @ w.T)[:n].reshape(*x.shape[:-1], w.shape[0])


def _packed_matvec_mx(
    x: mx.array,
    fmt: str,
    codes: mx.array,
    scales: mx.array | None,
    lut: mx.array | None,
    m: int,
    n: int,
    s_in: mx.array | None = None,
    s_out: mx.array | None = None,
    block_scales: mx.array | None = None,
    outer: mx.array | None = None,
    s_blk: mx.array | None = None,
    pre_rotated: bool = False,
    dense_stage: DenseStage | None = None,
) -> mx.array:
    """Compute `x @ W.T` on Apple Silicon Metal using `DenseStage` or `lamq` kernels."""
    orig = x.shape[:-1]
    x2 = x.reshape(-1, n)
    T = x2.shape[0]
    dt = x.dtype

    if fmt == "fp16":
        return _dense_linear(x2, codes.astype(dt)).reshape(*orig, m)

    if fmt == "nvfp4r":
        e2m1, e4m3, _ = _nvfp4_luts_mx()
        xr = _block16_rht_in_mx(x2, s_blk)
        c = codes.astype(mx.uint32)
        lo = e2m1[c & 0xF]
        hi = e2m1[c >> 4]
        vals = mx.stack([lo, hi], axis=-1).reshape(m, n // 16, 16)
        bs = e4m3[block_scales.astype(mx.uint32)]
        W = (vals * bs[..., None]).reshape(m, n) * outer.astype(mx.float32).reshape(1, 1)
        return _dense_linear(xr, W).astype(dt).reshape(*orig, m)

    xr = x2 if pre_rotated else _rot_apply_vec(x2, s_in, transpose=False)
    if dense_stage is not None:
        y = dense_stage.matmul_rotated_f16(xr.astype(mx.float16), T)
    else:
        cw = _u32_view(codes, m)
        sc = scales.astype(mx.float16)
        # Keep the decoded weights and dot-product precision identical when
        # routing sends different numbers of tokens to an expert in each chunk.
        trellis = fmt.startswith("rtr")
        bits = int(fmt[3:] if trellis else fmt[2:])
        gemm = L.tr_gemm_few if trellis else L.lm_gemm_few
        xr = xr.astype(mx.float16)
        tiles = [gemm(xr[i:i + L.GEMM_MAX_T], cw, lut, sc, m, n, bits)
                 for i in range(0, T, L.GEMM_MAX_T)]
        y = tiles[0] if len(tiles) == 1 else mx.concatenate(tiles)

    if s_out is not None:
        y = _rot_apply_vec(y, s_out, transpose=True)
    return y.astype(dt).reshape(*orig, m)


class PackedQwen4LinearMLX:
    def __init__(
        self,
        fmt: str,
        shape: tuple[int, int],
        tensors: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array] | None = None,
        lora_A: mx.array | None = None,
        lora_B: mx.array | None = None,
        row_scale: mx.array | None = None,
    ):
        self.fmt = fmt
        self.m, self.n = int(shape[0]), int(shape[1])
        self.lut = luts.get(fmt)
        self.codes = tensors["dense" if fmt == "fp16" else "codes"]
        self.scales = tensors.get("scales")
        self.s_in = tensors.get("s_in")
        self.s_out = tensors.get("s_out")
        self.block_scales = tensors.get("block_scales")
        self.outer = tensors.get("outer")
        self.s_blk = tensors.get("s_blk")
        self.lora_A = lora_A
        self.lora_B = lora_B
        self.row_scale = row_scale

        self._stage: DenseStage | None = None
        if fast_luts is not None and _can_use_dense_stage_mx(fmt, self.n):
            item: dict[str, Any] = {"fmt": fmt, "m": self.m, "codes": self.codes, "scales": self.scales}
            if fmt in ("lm6", "lm8"):
                item["levels"] = self.lut
            self._stage = _Qwen4DenseStage([item], self.n, fast_luts)

    def _post(self, y: mx.array, x: mx.array) -> mx.array:
        if self.row_scale is not None:
            y = (y.astype(mx.float32) * self.row_scale.astype(mx.float32)).astype(x.dtype)
        if self.lora_A is not None and self.lora_B is not None:
            dx = _dense_linear(x.astype(mx.float32), self.lora_A.astype(mx.float32))
            y = y + _dense_linear(dx, self.lora_B.astype(mx.float32)).astype(x.dtype)
        return y

    def __call__(self, x: mx.array) -> mx.array:
        y = _packed_matvec_mx(
            x, self.fmt, self.codes, self.scales, self.lut, self.m, self.n,
            s_in=self.s_in, s_out=self.s_out,
            block_scales=self.block_scales, outer=self.outer, s_blk=self.s_blk,
            dense_stage=self._stage,
        )
        return self._post(y, x)


class FusedDenseStageMLX:
    """Fuses 2+ `PackedQwen4LinearMLX` modules sharing identical input width `n` into ONE Metal 4 `DenseStage` launch."""

    def __init__(self, linears: list[PackedQwen4LinearMLX], fast_luts: dict[str, mx.array]):
        self.linears = linears
        self.n = linears[0].n
        self.can_fuse = (
            len(linears) >= 2
            and all(_can_use_dense_stage_mx(lin.fmt, lin.n) and lin.n == self.n for lin in linears)
        )
        if self.can_fuse:
            items = []
            for lin in linears:
                it: dict[str, Any] = {"fmt": lin.fmt, "m": lin.m, "codes": lin.codes, "scales": lin.scales}
                if lin.fmt in ("lm6", "lm8"):
                    it["levels"] = lin.lut
                items.append(it)
            self.stage = _Qwen4DenseStage(items, self.n, fast_luts)
            self.s_in_stack = mx.stack([lin.s_in.astype(mx.float32) for lin in linears], axis=0)  # [n_mats, n]
            self.all_same_m_rot = (len({lin.m for lin in linears}) == 1) and all(lin.s_out is not None for lin in linears)
            self.s_out_stack = mx.stack([lin.s_out.astype(mx.float32) for lin in linears], axis=0) if self.all_same_m_rot else None
            mx.eval(self.s_in_stack)
            if self.s_out_stack is not None:
                mx.eval(self.s_out_stack)
        else:
            self.stage = None
            self.s_in_stack = None
            self.all_same_m_rot = False
            self.s_out_stack = None

    def __call__(self, x: mx.array) -> list[mx.array]:
        if not self.can_fuse:
            return [lin(x) for lin in self.linears]
        orig = x.shape[:-1]
        x2 = x.reshape(-1, self.n)
        T = x2.shape[0]
        nm = len(self.linears)
        # Note: L.rot_apply indexes signs by (v % srows), so tile [T, nm, n] -> rot -> transpose [nm, T, n]
        x_tnm = mx.broadcast_to(mx.expand_dims(x2, axis=1), (T, nm, self.n))
        xr = _rot_apply_vec(x_tnm, self.s_in_stack, transpose=False).transpose(1, 0, 2).astype(mx.float16)
        if self.all_same_m_rot:
            m0 = self.linears[0].m
            y_all = self.stage.matmul_rotated_f16(xr, T)  # [T, nm * m0]
            yr = _rot_apply_vec(y_all.reshape(T, nm, m0), self.s_out_stack, transpose=True)
            return [lin._post(yr[:, idx, :].astype(x.dtype).reshape(*orig, m0), x) for idx, lin in enumerate(self.linears)]
        parts = self.stage.matmul_rotated_f16_parts(xr, T, out_dtype=mx.float32)
        outs = []
        for p, lin in zip(parts, self.linears):
            if lin.s_out is not None:
                p = _rot_apply_vec(p, lin.s_out, transpose=True)
            outs.append(lin._post(p.astype(x.dtype).reshape(*orig, lin.m), x))
        return outs


class PackedQwen4EmbedMLX:
    """CPU-side zero-Metal-RAM packed embedding lookup (pure NumPy decode, <0.1 ms/token)."""

    def __init__(self, packed_dir: Path, luts_np: dict[str, np.ndarray]):
        self.meta = json.loads((packed_dir / "embed_meta.json").read_text())
        self.V, self.D = int(self.meta["shape"][0]), int(self.meta["shape"][1])
        self.luts_np = luts_np
        st = mx.load(str(packed_dir / "embed_packed.safetensors"))
        self.row_to_bucket = np.array(st["row_to_bucket"], dtype=np.uint8)
        self.row_to_local = np.array(st["row_to_local"], dtype=np.int32)
        self.buckets: list[dict[str, Any]] = []
        for bm in self.meta["buckets"]:
            kb = int(bm["bucket"])
            fmt = bm["fmt"]
            d: dict[str, Any] = {"fmt": fmt}
            if fmt == "fp16":
                d["dense"] = np.array(st[f"b{kb}.dense"].astype(mx.float32), dtype=np.float32)
            else:
                d["codes"] = np.array(st[f"b{kb}.codes"])
                d["scales"] = np.array(st[f"b{kb}.scales"].astype(mx.float16), dtype=np.float16)
                d["s_in"] = np.array(st[f"b{kb}.s_in"], dtype=np.float32)
            self.buckets.append(d)

    def lookup_np(self, ids_np: np.ndarray) -> mx.array:
        flat = ids_np.reshape(-1)
        out_np = np.empty((len(flat), self.D), dtype=np.float32)
        b_ids = self.row_to_bucket[flat]
        locs = self.row_to_local[flat]
        for kb in np.unique(b_ids):
            mask = b_ids == kb
            pos = np.flatnonzero(mask)
            loc = locs[mask]
            bk = self.buckets[int(kb)]
            fmt = bk["fmt"]
            if fmt == "fp16":
                rows = bk["dense"][loc]
            else:
                c = bk["codes"][loc]
                s = bk["scales"][loc]
                if fmt.startswith("rtr"):
                    Q = decode_trellis_np(c, s, self.luts_np[fmt], self.D, int(fmt[-1]))
                else:
                    idx = unpack_lm_codes_np(c, self.D, int(fmt[2:]))
                    Q = self.luts_np[fmt][idx] * s.astype(np.float32)[:, None]
                rows = fwht_pow2_np(Q) * bk["s_in"][None, :]
            out_np[pos] = rows
        return mx.array(out_np, dtype=mx.bfloat16).reshape(*ids_np.shape, self.D)

    def __call__(self, input_ids: mx.array) -> mx.array:
        return self.lookup_np(np.array(input_ids, dtype=np.int64))


class PackedQwen4LMHeadMLX:
    """Bucketed 248K `lm_head` fused into ONE Metal 4 `DenseStage` launch (+ tiny FP16 special-token slice)."""

    def __init__(self, packed_dir: Path, luts: dict[str, mx.array], fast_luts: dict[str, mx.array]):
        self.meta = json.loads((packed_dir / "head_meta.json").read_text())
        self.V, self.D = int(self.meta["shape"][0]), int(self.meta["shape"][1])
        self.luts = luts
        st = mx.load(str(packed_dir / "head_packed.safetensors"))
        self.buckets: list[dict[str, Any]] = []
        order_parts = []
        for bm in self.meta["buckets"]:
            kb = int(bm["bucket"])
            fmt = bm["fmt"]
            order_parts.append(np.array(st[f"b{kb}.rows"], dtype=np.int64))
            d: dict[str, Any] = {"fmt": fmt, "m": int(bm["rows"])}
            if fmt == "fp16":
                d["dense"] = st[f"b{kb}.dense"]
            else:
                d["codes"] = st[f"b{kb}.codes"]
                d["scales"] = st[f"b{kb}.scales"]
                d["s_in"] = st[f"b{kb}.s_in"]
            self.buckets.append(d)

        full_order = np.concatenate(order_parts, axis=0)
        inv = np.empty(self.V, dtype=np.int32)
        inv[full_order] = np.arange(self.V, dtype=np.int32)
        self.inv_perm = mx.array(inv, dtype=mx.int32)

        # Fuse ALL contiguous eligible quantized buckets into ONE Metal 4 DenseStage launch!
        self._fast_groups: list[dict[str, Any]] = []
        cur_q: list[dict[str, Any]] = []

        def _flush() -> None:
            if not cur_q:
                return
            items = []
            for b in cur_q:
                it: dict[str, Any] = {"fmt": b["fmt"], "m": b["m"], "codes": b["codes"], "scales": b["scales"]}
                if b["fmt"] in ("lm6", "lm8"):
                    it["levels"] = luts[b["fmt"]]
                items.append(it)
            st_g = _Qwen4DenseStage(items, self.D, fast_luts)
            s_in_g = mx.stack([b["s_in"].astype(mx.float32) for b in cur_q], axis=0)
            mx.eval(s_in_g)
            self._fast_groups.append({"kind": "stage", "stage": st_g, "s_in": s_in_g, "n_mats": len(cur_q)})
            cur_q.clear()

        for b in self.buckets:
            if _can_use_dense_stage_mx(b["fmt"], self.D):
                cur_q.append(b)
            else:
                _flush()
                self._fast_groups.append({"kind": "single", "bucket": b})
        _flush()
        mx.eval(self.inv_perm)

    def __call__(self, x: mx.array) -> mx.array:
        orig = x.shape[:-1]
        x2 = x.reshape(-1, self.D)
        T = x2.shape[0]
        parts = []
        for g in self._fast_groups:
            if g["kind"] == "stage":
                nm = g["n_mats"]
                x_tnm = mx.broadcast_to(mx.expand_dims(x2, axis=1), (T, nm, self.D))
                xr = _rot_apply_vec(x_tnm, g["s_in"], transpose=False).transpose(1, 0, 2).astype(mx.float16)
                parts.append(g["stage"].matmul_rotated_f16(xr, T))
            else:
                bk = g["bucket"]
                fmt = bk["fmt"]
                y_b = _packed_matvec_mx(
                    x2, fmt,
                    bk["dense"] if fmt == "fp16" else bk["codes"],
                    bk.get("scales"),
                    self.luts.get(fmt),
                    bk["m"], self.D,
                    s_in=bk.get("s_in"),
                ).astype(mx.float32)
                parts.append(y_b)
        packed_logits = mx.concatenate(parts, axis=-1)
        return packed_logits[:, self.inv_perm].reshape(*orig, self.V)


class PackedQwen4MoEMLX:
    """256-expert MoE + gated shared expert with zero-eval-stall single-launch `UnifiedMoESide` on Metal 4."""

    def __init__(
        self,
        layer_idx: int,
        layer_tensors: dict[str, mx.array],
        layer_meta: dict[str, Any],
        steering: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array],
        cfg: Qwen4Config,
        cold_store: ColdExpertBlobStore | None = None,
    ):
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.luts = luts
        self.cold_store = cold_store
        self.is_split = bool(layer_meta.get("is_split", False))
        pref = f"model.language_model.layers.{layer_idx}"

        self.router_w = steering[f"{pref}.mlp.gate.weight"].astype(mx.bfloat16)
        self.shared_gate_w = steering[f"{pref}.mlp.shared_expert_gate.weight"].astype(mx.bfloat16)

        def _mk(sub: str) -> PackedQwen4LinearMLX:
            info = layer_meta["linears"][sub]
            td = {k[len(f"lin.{sub}."):]: v for k, v in layer_tensors.items() if k.startswith(f"lin.{sub}.")}
            return PackedQwen4LinearMLX(
                info["fmt"], tuple(info["shape"]), td, luts, fast_luts=fast_luts,
                lora_A=steering.get(f"lora.{layer_idx}.{sub}.A"),
                lora_B=steering.get(f"lora.{layer_idx}.{sub}.B"),
                row_scale=steering.get(f"stage4_row_scale.{layer_idx}.{sub}"),
            )

        self.shared_gate = _mk("mlp.shared_expert.gate_proj")
        self.shared_up = _mk("mlp.shared_expert.up_proj")
        self.shared_down = _mk("mlp.shared_expert.down_proj")
        self.shared_gu_fused = FusedDenseStageMLX([self.shared_gate, self.shared_up], fast_luts)

        self.gu_s_in = layer_tensors["exp.gu.s_in"].astype(mx.float32)
        self.gu_fmt = np.array(layer_tensors["exp.gu.fmt"], dtype=np.uint8)
        self.dn_fmt = np.array(layer_tensors["exp.dn.fmt"], dtype=np.uint8)
        self.gu_slot = np.array(layer_tensors["exp.gu.hot_slot" if self.is_split else "exp.gu.slot"], dtype=np.int32)
        self.dn_slot = np.array(layer_tensors["exp.dn.hot_slot" if self.is_split else "exp.dn.slot"], dtype=np.int32)

        em = layer_meta["experts"]
        self.H = int(em["hidden_size"])
        self.I = int(em["intermediate_size"])
        self.E = int(len(self.gu_fmt))
        self.gu_slabs: dict[str, dict[str, mx.array]] = {}
        self.dn_slabs: dict[str, dict[str, mx.array]] = {}

        for fmt in em["gu_formats"]:
            d = {"codes": layer_tensors[f"exp.gu.{fmt}.codes"]}
            if fmt == "nvfp4r":
                d["block_scales"] = layer_tensors[f"exp.gu.{fmt}.block_scales"]
                d["outer"] = layer_tensors[f"exp.gu.{fmt}.outer"]
                d["s_blk"] = layer_tensors[f"exp.gu.{fmt}.s_blk"].astype(mx.float32)
            else:
                d["scales"] = layer_tensors[f"exp.gu.{fmt}.scales"]
                d["s_out"] = mx.array(unpack_signs_np(np.array(layer_tensors[f"exp.gu.{fmt}.s_out_bits"]), 2 * self.I), dtype=mx.float32)
            self.gu_slabs[fmt] = d

        for fmt in em["dn_formats"]:
            d = {"codes": layer_tensors[f"exp.dn.{fmt}.codes"]}
            if fmt == "nvfp4r":
                d["block_scales"] = layer_tensors[f"exp.dn.{fmt}.block_scales"]
                d["outer"] = layer_tensors[f"exp.dn.{fmt}.outer"]
                d["s_blk"] = layer_tensors[f"exp.dn.{fmt}.s_blk"].astype(mx.float32)
            else:
                d["scales"] = layer_tensors[f"exp.dn.{fmt}.scales"]
                d["s_in"] = mx.array(unpack_signs_np(np.array(layer_tensors[f"exp.dn.{fmt}.s_in_bits"]), self.I), dtype=mx.float32)
                d["s_out"] = mx.array(unpack_signs_np(np.array(layer_tensors[f"exp.dn.{fmt}.s_out_bits"]), self.H), dtype=mx.float32)
            self.dn_slabs[fmt] = d

        # Build zero-sync single-launch Metal 4 UnifiedMoESide for whole-RAM models (H%256==0, I%256==0)
        self._fast_moe = False
        if (
            not self.is_split
            and self.H >= 256 and (self.H % 256) == 0
            and self.I >= 256 and (self.I % 256) == 0
            and all(f in _FAST_MOE_FMTS for f in em["gu_formats"])
            and all(f in _FAST_MOE_FMTS for f in em["dn_formats"])
        ):
            self._init_fast_mlx_moe(em, fast_luts)

    def _init_fast_mlx_moe(self, em: dict[str, Any], fast_luts: dict[str, mx.array]) -> None:
        def _build_side(slabs_dict, fmts, fmt_arr, slot_arr, m_dim, n_dim, has_s_in: bool):
            slabs_list = []
            nv_tup = None
            has_nv = "nvfp4r" in slabs_dict
            for f in fmts:
                sd = slabs_dict[f]
                if f == "nvfp4r":
                    nv_tup = (sd["codes"].view(mx.uint32), sd["block_scales"], sd["outer"])
                else:
                    fid = FK_FMT_ID[f]
                    slabs_list.append((fid, sd["codes"].view(mx.uint32), sd["scales"].astype(mx.float16), None, None))

            map_fid = np.zeros(self.E, dtype=np.int32)
            map_loc = np.zeros(self.E, dtype=np.uint32)
            is_nv = np.zeros(self.E, dtype=bool)
            s_out_np = np.ones((self.E, m_dim), dtype=np.float32)
            s_in_np = np.ones((self.E, n_dim), dtype=np.float32) if has_s_in else None
            s_blk_np = np.ones((self.E, 16), dtype=np.float32) if has_nv else None

            # Pre-extract numpy sign tables once during load
            s_out_cache = {f: np.array(sd["s_out"], dtype=np.float32) for f, sd in slabs_dict.items() if f != "nvfp4r"}
            s_in_cache = {f: np.array(sd["s_in"], dtype=np.float32) for f, sd in slabs_dict.items() if f != "nvfp4r"} if has_s_in else {}
            s_blk_cache = np.array(slabs_dict["nvfp4r"]["s_blk"], dtype=np.float32) if has_nv else None

            for e in range(self.E):
                f = ID_TO_FMT[int(fmt_arr[e])]
                loc = int(slot_arr[e])
                map_loc[e] = loc
                if f == "nvfp4r":
                    map_fid[e] = 7
                    is_nv[e] = True
                    s_blk_np[e] = s_blk_cache[loc]
                else:
                    map_fid[e] = FK_FMT_ID[f]
                    s_out_np[e] = s_out_cache[f][loc]
                    if has_s_in:
                        s_in_np[e] = s_in_cache[f][loc]

            side = UnifiedMoESide(
                slabs_list,
                mx.array(map_fid),
                mx.array(map_loc),
                m_dim, n_dim,
                fast_luts,
                nvfp4_slab=nv_tup,
            )
            s_out_mx = mx.array(s_out_np)
            s_in_mx = mx.array(s_in_np) if has_s_in else None
            s_blk_mx = mx.array(s_blk_np) if has_nv else None
            is_nv_mx = mx.array(is_nv)
            mx.eval(s_out_mx, is_nv_mx)
            if s_in_mx is not None:
                mx.eval(s_in_mx)
            if s_blk_mx is not None:
                mx.eval(s_blk_mx)
            return side, s_out_mx, s_in_mx, s_blk_mx, is_nv_mx, has_nv

        (
            self._gu_side, self._gu_s_out_all, _, self._gu_s_blk_all, self._gu_is_nv, self._gu_has_nv,
        ) = _build_side(self.gu_slabs, em["gu_formats"], self.gu_fmt, self.gu_slot, 2 * self.I, self.H, has_s_in=False)
        (
            self._dn_side, self._dn_s_out_all, self._dn_s_in_all, self._dn_s_blk_all, self._dn_is_nv, self._dn_has_nv,
        ) = _build_side(self.dn_slabs, em["dn_formats"], self.dn_fmt, self.dn_slot, self.H, self.I, has_s_in=True)
        self._fast_moe = True

    def _run_one_expert(self, e: int, x_e: mx.array, xr_gu: mx.array) -> mx.array:
        gf = ID_TO_FMT[int(self.gu_fmt[e])]
        df = ID_TO_FMT[int(self.dn_fmt[e])]
        g_sl = int(self.gu_slot[e])
        d_sl = int(self.dn_slot[e])

        if g_sl >= 0:
            gs = self.gu_slabs[gf]
            ds = self.dn_slabs[df]
            if gf == "nvfp4r":
                gu_out = _packed_matvec_mx(
                    x_e, "nvfp4r", gs["codes"][g_sl], None, None, 2 * self.I, self.H,
                    block_scales=gs["block_scales"][g_sl], outer=gs["outer"][g_sl : g_sl + 1], s_blk=gs["s_blk"][g_sl],
                )
            else:
                gu_out = _packed_matvec_mx(
                    xr_gu, gf, gs["codes"][g_sl], gs["scales"][g_sl], self.luts[gf], 2 * self.I, self.H,
                    s_out=gs["s_out"][g_sl], pre_rotated=True,
                ).astype(x_e.dtype)
            gate, up = gu_out[..., : self.I], gu_out[..., self.I :]
            mid = nn.silu(gate) * up
            if df == "nvfp4r":
                return _packed_matvec_mx(
                    mid, "nvfp4r", ds["codes"][d_sl], None, None, self.H, self.I,
                    block_scales=ds["block_scales"][d_sl], outer=ds["outer"][d_sl : d_sl + 1], s_blk=ds["s_blk"][d_sl],
                )
            return _packed_matvec_mx(
                mid, df, ds["codes"][d_sl], ds["scales"][d_sl], self.luts[df], self.H, self.I,
                s_in=ds["s_in"][d_sl], s_out=ds["s_out"][d_sl],
            )

        assert self.cold_store is not None
        raw = self.cold_store.get_expert_raw(self.layer_idx, e)
        gu_d, dn_d = raw["gu"], raw["dn"]
        if gf == "nvfp4r":
            gu_out = _packed_matvec_mx(
                x_e, "nvfp4r", mx.array(gu_d["codes"]), None, None, 2 * self.I, self.H,
                block_scales=mx.array(gu_d["block_scales"]), outer=mx.array(gu_d["outer"]), s_blk=mx.array(gu_d["s_blk"]),
            )
        else:
            gu_out = _packed_matvec_mx(
                xr_gu, gf, mx.array(gu_d["codes"]), mx.array(gu_d["scales"]), self.luts[gf], 2 * self.I, self.H,
                s_out=mx.array(unpack_signs_np(gu_d["s_out_bits"], 2 * self.I), dtype=mx.float32), pre_rotated=True,
            ).astype(x_e.dtype)
        gate, up = gu_out[..., : self.I], gu_out[..., self.I :]
        mid = nn.silu(gate) * up
        if df == "nvfp4r":
            return _packed_matvec_mx(
                mid, "nvfp4r", mx.array(dn_d["codes"]), None, None, self.H, self.I,
                block_scales=mx.array(dn_d["block_scales"]), outer=mx.array(dn_d["outer"]), s_blk=mx.array(dn_d["s_blk"]),
            )
        return _packed_matvec_mx(
            mid, df, mx.array(dn_d["codes"]), mx.array(dn_d["scales"]), self.luts[df], self.H, self.I,
            s_in=mx.array(unpack_signs_np(dn_d["s_in_bits"], self.I), dtype=mx.float32),
            s_out=mx.array(unpack_signs_np(dn_d["s_out_bits"], self.H), dtype=mx.float32),
        )

    def __call__(self, hidden_states: mx.array) -> mx.array:
        B, T, H = hidden_states.shape
        x = hidden_states.reshape(-1, H)
        N = x.shape[0]
        k = self.cfg.num_experts_per_tok

        sh_g, sh_u = self.shared_gu_fused(x)
        sh = self.shared_down(nn.silu(sh_g) * sh_u)
        sh = mx.sigmoid(x @ self.shared_gate_w.T) * sh

        logits = x @ self.router_w.T
        probs = mx.softmax(logits.astype(mx.float32), axis=-1)

        # Zero-eval-stall Metal 4 GPU UnifiedMoESide path (T=1..32, whole-RAM!)
        if self._fast_moe and (N * k) <= 256:
            part = mx.argpartition(-probs, k, axis=-1)[:, :k]  # [N, k] uint32/int32
            top_v = mx.take_along_axis(probs, part, axis=-1)
            if self.cfg.norm_topk_prob:
                top_w = top_v / mx.sum(top_v, axis=-1, keepdims=True)
            else:
                top_w = top_v
            eids = part.reshape(-1).astype(mx.uint32)  # [N*k]
            xr_gu = _rot_apply_vec(x, self.gu_s_in, transpose=False).astype(mx.float16)

            if self._gu_has_nv:
                x_rep = mx.repeat(x, k, axis=0)
                xr_rep = mx.repeat(xr_gu, k, axis=0)
                x_nv = _block16_rht_in_mx(x_rep, self._gu_s_blk_all[eids]).astype(mx.float16)
                gu_y = self._gu_side(xr_rep, eids, x_div=1, x_raw_f16=x_nv)
                gu_rot = _rot_apply_vec(gu_y, self._gu_s_out_all[eids], transpose=True)
                gu_out = mx.where(mx.expand_dims(self._gu_is_nv[eids], axis=-1), gu_y, gu_rot).astype(x.dtype)
            else:
                gu_y = self._gu_side(xr_gu, eids, x_div=k)
                gu_out = _rot_apply_vec(gu_y, self._gu_s_out_all[eids], transpose=True).astype(x.dtype)

            mid = _pc_swiglu_c(gu_out, self.I)  # [N*k, I]
            xr_dn = _rot_apply_vec(mid, self._dn_s_in_all[eids], transpose=False).astype(mx.float16)

            if self._dn_has_nv:
                mid_nv = _block16_rht_in_mx(mid, self._dn_s_blk_all[eids]).astype(mx.float16)
                dn_y = self._dn_side(xr_dn, eids, x_div=1, x_raw_f16=mid_nv)
                dn_rot = _rot_apply_vec(dn_y, self._dn_s_out_all[eids], transpose=True)
                dn_out = mx.where(mx.expand_dims(self._dn_is_nv[eids], axis=-1), dn_y, dn_rot)
            else:
                dn_y = self._dn_side(xr_dn, eids, x_div=1)
                dn_out = _rot_apply_vec(dn_y, self._dn_s_out_all[eids], transpose=True)

            return _moe_reduce_c(dn_out, top_w, sh, N, k, H).reshape(B, T, H)

        # Prefill / split-Flash / tiny-test fallback
        mx.eval(probs)
        probs_np = np.array(probs, dtype=np.float32)
        part = np.argpartition(-probs_np, k, axis=-1)[:, :k]
        top_v = np.take_along_axis(probs_np, part, axis=-1)
        ord_k = np.argsort(-top_v, axis=-1)
        idx_np = np.take_along_axis(part, ord_k, axis=-1)
        w_np = np.take_along_axis(top_v, ord_k, axis=-1)
        if self.cfg.norm_topk_prob:
            w_np = w_np / np.sum(w_np, axis=-1, keepdims=True)

        xr_all = _rot_apply_vec(x, self.gu_s_in, transpose=False)
        acc = [mx.zeros((1, H), dtype=mx.float32) for _ in range(N)]
        for e in np.unique(idx_np).tolist():
            tok_pos, k_pos = np.where(idx_np == e)
            tok_mx = mx.array(tok_pos, dtype=mx.int32)
            y_e = self._run_one_expert(e, x[tok_mx], xr_all[tok_mx]).astype(mx.float32)
            for j, (tp, kp) in enumerate(zip(tok_pos.tolist(), k_pos.tolist())):
                acc[tp] = acc[tp] + y_e[j : j + 1] * float(w_np[tp, kp])

        routed_out = mx.concatenate(acc, axis=0).astype(x.dtype)
        return (routed_out + sh).reshape(B, T, H)


def _repack_packed_linear_to_mlx_q8(lin: PackedQwen4LinearMLX, extra_rows_bf16: mx.array | None = None) -> tuple[mx.array, mx.array, mx.array]:
    """Decode an `lm6`/`lm8` rotated linear once at load time and repack to native Metal 4 bf16 8-bit (`group_size=64`)."""
    cw = _u32_view(lin.codes, lin.m)
    W = L.lm_dequant(cw, lin.lut, lin.scales.astype(mx.float16), lin.m, lin.n, int(lin.fmt[2:]), dtype=mx.float16).astype(mx.float32)
    if lin.s_in is not None:
        W = _rot_apply_vec(W, lin.s_in, transpose=True)
    if lin.s_out is not None:
        W = _rot_apply_vec(W.T, lin.s_out, transpose=True).T
    if lin.row_scale is not None:
        W = W * lin.row_scale.astype(mx.float32)[:, None]
    W_bf = W.astype(mx.bfloat16)
    if extra_rows_bf16 is not None:
        W_bf = mx.concatenate([W_bf, extra_rows_bf16.astype(mx.bfloat16)], axis=0)
    wq, sc, bi = mx.quantize(W_bf, group_size=64, bits=8)
    mx.eval(wq, sc, bi)
    return wq, sc, bi


class Qwen4GatedResidualMLX:
    def __init__(self, prefix: str, layer_idx: int | None, layer_tensors, layer_meta, steering, luts, fast_luts, cfg: Qwen4Config, use_combine: bool = True):
        self.hc_count = cfg.hc_count
        self.inv_hc = 1.0 / float(cfg.hc_count)
        self.hidden_size = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        self.hc_norm = steering[f"{prefix}.hc_norm.weight"].astype(mx.bfloat16)
        self.use_combine = use_combine
        self.block_inject = steering[f"{prefix}.block_inject_weight.weight"].astype(mx.bfloat16) if use_combine else None
        self._fast_q8 = False
        self._down_m = 0
        self._dn_q8: tuple[mx.array, mx.array, mx.array] | None = None
        self._up_q8: tuple[mx.array, mx.array, mx.array] | None = None

        if layer_idx is None:
            self._down_w = steering[f"{prefix}.input_mix_weight_down.weight"].astype(mx.bfloat16)
            self._up_w = steering[f"{prefix}.input_mix_weight_up.weight"].astype(mx.bfloat16)
            self.down = lambda x: x @ self._down_w.T
            self.up = lambda x: x @ self._up_w.T
        else:
            sub_base = prefix.split(f"layers.{layer_idx}.")[-1]
            def _mk(s: str):
                sub = f"{sub_base}.{s}"
                info = layer_meta["linears"][sub]
                td = {k[len(f"lin.{sub}."):]: v for k, v in layer_tensors.items() if k.startswith(f"lin.{sub}.")}
                return PackedQwen4LinearMLX(
                    info["fmt"], tuple(info["shape"]), td, luts, fast_luts=fast_luts,
                    lora_A=steering.get(f"lora.{layer_idx}.{sub}.A"),
                    lora_B=steering.get(f"lora.{layer_idx}.{sub}.B"),
                    row_scale=steering.get(f"stage4_row_scale.{layer_idx}.{sub}"),
                )
            dn = _mk("input_mix_weight_down")
            up = _mk("input_mix_weight_up")
            # Repack real-size (>=256) lm6/lm8 HC down+inject & up into native Metal 4 bf16 8-bit (zero RHT overhead, +0.06% RAM)
            if (
                dn.fmt in ("lm6", "lm8") and up.fmt in ("lm6", "lm8")
                and dn.m >= 256 and dn.n >= 256 and (dn.n % 64) == 0
                and up.m >= 256 and up.n >= 256 and (up.n % 64) == 0
                and dn.lora_A is None and up.lora_A is None
            ):
                self._down_m = dn.m
                self._dn_q8 = _repack_packed_linear_to_mlx_q8(dn, extra_rows_bf16=self.block_inject)
                self._up_q8 = _repack_packed_linear_to_mlx_q8(up)
                self._fast_q8 = True
                self.down = None
                self.up = None
            else:
                self.down = dn
                self.up = up

    def __call__(self, hyper_input: mx.array):
        h_norm = qwen4_rms_norm_mx(hyper_input, self.hc_norm, self.eps, group_size=self.hidden_size)
        if self._fast_q8:
            wq_d, sc_d, bi_d = self._dn_q8
            wq_u, sc_u, bi_u = self._up_q8
            dn_all = mx.quantized_matmul(h_norm, wq_d, sc_d, bi_d, transpose=True, group_size=64, bits=8)
            mix_w = _hc_silu_div_c(dn_all[..., : self._down_m], self.inv_hc)
            up_out = mx.quantized_matmul(mix_w, wq_u, sc_u, bi_u, transpose=True, group_size=64, bits=8)
            mixed = _hc_mix_c(up_out, h_norm, self.hc_count, self.hidden_size)
            if not self.use_combine:
                return mixed
            inj = _hc_inj_c(dn_all[..., self._down_m :], self.inv_hc)
            return mixed, hyper_input, inj
        mix_w = _hc_silu_div_c(self.down(h_norm), self.inv_hc)
        mixed = _hc_mix_c(self.up(mix_w), h_norm, self.hc_count, self.hidden_size)
        if not self.use_combine:
            return mixed
        inj = _hc_inj_c(h_norm @ self.block_inject.T, self.inv_hc)
        return mixed, hyper_input, inj


def _grown_capacity(cap: int, needed: int, alignment: int = 1) -> int:
    n = max(needed, cap + min(cap, 4096))
    return ((n + alignment - 1) // alignment) * alignment


def _pad_capacity(a: mx.array, axis: int, capacity: int) -> mx.array:
    pad = [(0, 0)] * a.ndim
    pad[axis] = (0, capacity - a.shape[axis])
    grown = mx.pad(a, pad)
    # Release the previous allocation before growing the next buffer.
    mx.eval(grown)
    return grown


def _write_ring(ring: mx.array, raw: mx.array, start: int) -> mx.array:
    size = ring.shape[1]
    count = min(size, raw.shape[1])
    offset = (start + raw.shape[1] - count) % size
    first = min(count, size - offset)
    ring = mx.array(ring)
    tail = raw[:, -count:]
    ring[:, offset:offset + first] = tail[:, :first]
    if first < count:
        ring[:, :count - first] = tail[:, first:]
    return ring


class Qwen4CacheMLX:
    """Mutable pre-allocated inference cache for Qwen4-35B-A3B on MLX."""

    _kv_names = ("k_cache", "k_scale", "k_bias", "v_cache", "v_scale", "v_bias")

    def __init__(
        self,
        cfg: Qwen4Config,
        max_seq: int = 2048,
        kv_mode: str | None = None,
    ):
        self.cfg = cfg
        self.kv_mode = normalize_qwen4_kv(kv_mode, cuda=False)
        self.bits = {"bf16": 0, "q8_0": 8, "q4_0": 4}[self.kv_mode]
        self.raw_ring = max(8, 2 * cfg.indexer_compress_ratio)
        self.seen_tokens = 0
        gs = cfg.indexer_compress_ratio
        self.cap = ((max(64, int(max_seq)) + gs - 1) // gs) * gs

        self.gdn_conv: dict[int, mx.array | None] = {}
        self.gdn_rec: dict[int, mx.array | None] = {}
        self.k_cache: dict[int, mx.array] = {}
        self.v_cache: dict[int, mx.array] = {}
        self.k_scale: dict[int, mx.array] = {}
        self.v_scale: dict[int, mx.array] = {}
        self.k_bias: dict[int, mx.array] = {}
        self.v_bias: dict[int, mx.array] = {}
        self.qsa_k_raw: dict[int, mx.array | None] = {}
        self.qsa_k_cmp: dict[int, mx.array | None] = {}
        self.ple_ctx: dict[int, np.ndarray | None] = {}
        self.ple_conv: dict[int, mx.array | None] = {}

        # Zero-replay per-step history lists for T=2..4 speculative verify
        self.gdn_conv_hist: dict[int, list[mx.array]] = {}
        self.gdn_rec_hist: dict[int, list[mx.array]] = {}
        self.ple_conv_hist: dict[int, list[mx.array]] = {}
        self.qsa_raw_hist: dict[int, tuple[mx.array, mx.array]] = {}
        self.ple_ctx_hist: dict[int, np.ndarray] = {}

    def clear_verify_history(self) -> None:
        self.gdn_conv_hist.clear()
        self.gdn_rec_hist.clear()
        self.ple_conv_hist.clear()
        self.qsa_raw_hist.clear()
        self.ple_ctx_hist.clear()

    def rollback_verify(
        self,
        n_keep: int,
        start_pos: int,
        prev_ple_ctx: dict[int, np.ndarray] | None = None,
        kept_ids: list[int] | None = None,
    ) -> None:
        """Zero-replay O(1) rollback after speculative verify of T<=4 tokens."""
        idx = n_keep - 1
        for li, hl in self.gdn_conv_hist.items():
            self.gdn_conv[li] = hl[idx]
        for li, hl in self.gdn_rec_hist.items():
            self.gdn_rec[li] = hl[idx]
        for li, hl in self.ple_conv_hist.items():
            self.ple_conv[li] = hl[idx]
        for li, (old_ring, incoming) in self.qsa_raw_hist.items():
            self.qsa_k_raw[li] = _write_ring(old_ring, incoming[:, :n_keep], start_pos)
        if self.ple_ctx_hist:
            for li, hist in self.ple_ctx_hist.items():
                self.ple_ctx[li] = hist[:, n_keep:n_keep + self.cfg.ngram_size - 1].copy()
        elif prev_ple_ctx is not None and kept_ids is not None:
            ctx_len = self.cfg.ngram_size - 1
            for li, prev in prev_ple_ctx.items():
                seq = np.concatenate([prev[0], np.asarray(kept_ids, dtype=np.int64)])
                self.ple_ctx[li] = seq[-ctx_len:].reshape(1, ctx_len).copy()
        self.seen_tokens = start_pos + n_keep
        self.clear_verify_history()

    def ensure_capacity(self, needed: int, batch_size: int = 1) -> None:
        if needed <= self.cap:
            return
        gs = self.cfg.indexer_compress_ratio
        new_cap = _grown_capacity(self.cap, needed, gs)
        for name in self._kv_names:
            buffers = getattr(self, name)
            for li in buffers:
                buffers[li] = _pad_capacity(buffers[li], 2, new_cap)
        for li in self.qsa_k_cmp:
            self.qsa_k_cmp[li] = _pad_capacity(self.qsa_k_cmp[li], 1, new_cap // gs)
        self.cap = new_cap

    def append_kv(self, li: int, start: int, k: mx.array, v: mx.array):
        """Append a chunk and return packed K/V components, still at cache capacity."""
        stored = []
        for x, names in ((k, self._kv_names[:3]), (v, self._kv_names[3:])):
            parts = mx.quantize(x, group_size=32, bits=self.bits) if self.bits else (x,)
            group = []
            for part, name in zip(parts, names):
                buffers = getattr(self, name)
                if li not in buffers:
                    b, h, _, d = part.shape
                    buffers[li] = mx.zeros((b, h, self.cap, d), dtype=part.dtype)
                buffers[li][:, :, start:start + x.shape[2]] = part
                group.append(buffers[li])
            stored.append(group)
        return stored

    def materialize(self, *outputs) -> None:
        mx.eval(*outputs, self.gdn_rec, self.gdn_conv, self.ple_conv, self.qsa_k_raw,
                self.qsa_k_cmp, *(getattr(self, name) for name in self._kv_names))

    def clone_state(self) -> dict[str, Any]:
        return {
            "seen": self.seen_tokens,
            "qsa_k_raw": {li: mx.array(r) for li, r in self.qsa_k_raw.items()},
            "gdn_conv": dict(self.gdn_conv),
            "gdn_rec": dict(self.gdn_rec),
            "ple_ctx": {k: None if v is None else v.copy() for k, v in self.ple_ctx.items()},
            "ple_conv": dict(self.ple_conv),
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        self.seen_tokens = snap["seen"]
        self.qsa_k_raw = {li: mx.array(r) for li, r in snap["qsa_k_raw"].items()}
        self.gdn_conv = dict(snap["gdn_conv"])
        self.gdn_rec = dict(snap["gdn_rec"])
        self.ple_ctx = {k: None if v is None else v.copy() for k, v in snap["ple_ctx"].items()}
        self.ple_conv = dict(snap["ple_conv"])

    def snapshot_cpu(self, n_tokens: int | None = None) -> dict[str, Any]:
        """Compact snapshot in unified memory. Recurrent state is exact at the current boundary."""
        seen = self.seen_tokens
        if n_tokens is not None and n_tokens != seen:
            raise ValueError("Qwen4 snapshots must be taken at the current token boundary")
        snap = self.clone_state()
        snap.update(seen_tokens=seen, kv_mode=self.kv_mode)
        for name in self._kv_names:
            snap[name] = {li: mx.array(a[:, :, :seen]) for li, a in getattr(self, name).items()}
        groups = seen // self.cfg.indexer_compress_ratio
        snap["qsa_k_cmp"] = {li: mx.array(a[:, :groups]) for li, a in self.qsa_k_cmp.items()}
        # Convolution tails may be small views of whole prefill chunks.
        for name in ("gdn_conv", "ple_conv"):
            snap[name] = {li: mx.array(a) for li, a in snap[name].items()}
        mx.eval(snap)
        return snap

    def restore_from_snapshot(self, snap: dict[str, Any]) -> None:
        if snap["kv_mode"] != self.kv_mode:
            raise ValueError("Qwen4 snapshot KV mode differs from the active cache")
        gs = self.cfg.indexer_compress_ratio
        self.cap = max(self.cap, ((snap["seen_tokens"] + gs - 1) // gs) * gs)
        for name in self._kv_names:
            setattr(self, name, {li: _pad_capacity(a, 2, self.cap) for li, a in snap[name].items()})
        self.qsa_k_cmp = {li: _pad_capacity(a, 1, self.cap // gs) for li, a in snap["qsa_k_cmp"].items()}
        self.restore_state(snap)
        self.clear_verify_history()


def _unpack_kv(parts: list[mx.array] | tuple, bits: int) -> mx.array:
    return mx.dequantize(*parts, group_size=32, bits=bits) if bits else parts[0]


def _gather_kv(parts, indices: mx.array, bits: int) -> mx.array:
    # [B, queries, selected] -> [B * queries, KV heads, selected, D]
    b, n, count = indices.shape
    heads = parts[0].shape[1]
    batches = mx.arange(b)[:, None, None, None]
    kv_heads = mx.arange(heads)[None, None, :, None]
    rows = [a[batches, kv_heads, indices[:, :, None, :]].reshape(b * n, heads, count, -1)
            for a in parts]
    return _unpack_kv(rows, bits)


def _qsa_attention(q, iq, groups, k_parts, v_parts, *, start: int, gs: int, budget: int, bits: int):
    b, heads, length, dim = q.shape
    end = start + length
    scale = dim ** -0.5
    if end <= budget:
        k, v = (_unpack_kv([a[:, :, :end] for a in parts], bits) for parts in (k_parts, v_parts))
        # Metal's vector SDPA (up to eight queries) accumulates at the same
        # precision as the gathered decode path. "causal" aligns to the right.
        tiles = []
        for t in range(0, length, 8):
            hi = min(t + 8, length)
            tiles.append(mx.fast.scaled_dot_product_attention(q[:, :, t:hi], k[:, :, :start + hi],
                                                              v[:, :, :start + hi], scale=scale,
                                                              mask="causal" if hi - t > 1 else None))
        return tiles[0] if len(tiles) == 1 else mx.concatenate(tiles, axis=2)

    offsets = mx.arange(gs)
    outputs = []
    # At production head dimensions, gathering 16 queries' K and V together
    # would use 64 MiB. Rank 16 at once, then materialize only what fits.
    row_bytes = sum(a.shape[-1] * a.itemsize for parts in (k_parts, v_parts) for a in parts)
    if bits:
        row_bytes += 2 * dim * q.itemsize
    gather_bytes = b * k_parts[0].shape[1] * (budget + gs) * row_bytes
    gather_tile = max(1, min(16, (16 << 20) // gather_bytes))
    keys = (groups[:, :end // gs].astype(mx.float32).transpose(0, 2, 1)
            if end // gs > budget // gs else None)
    # Each query has a different gather. Fold the query tile into the SDPA batch.
    for t in range(0, length, 16):
        n = min(16, length - t)
        counts = mx.arange(start + t + 1, start + t + n + 1)[None, :, None]
        complete = counts // gs
        n_groups = (start + t + n) // gs
        keep = min(budget // gs, n_groups)
        candidates = mx.arange(n_groups)
        if keep == n_groups:
            selected = mx.broadcast_to(candidates, (b, n, keep))
        else:
            # [B, tile * indexer heads, D] avoids broadcasting all keys across queries.
            iq_tile = iq[:, t:t + n].reshape(b, n * iq.shape[2], -1).astype(mx.float32)
            scores = mx.maximum(iq_tile @ keys[:, :, :n_groups], 0).reshape(b, n, iq.shape[2], n_groups).sum(axis=2)
            scores = mx.where(candidates < complete, scores, -mx.inf)
            # Stable ties select the same groups regardless of prefill chunk boundaries.
            selected = mx.argsort(-scores, axis=-1)[..., :keep].astype(mx.int32)
        tokens = (selected[..., None] * gs + offsets).reshape(b, n, keep * gs)
        tails = mx.broadcast_to(complete * gs + offsets, (b, n, gs))
        indices = mx.concatenate([tokens, tails], axis=-1)
        valid = mx.concatenate([tokens < complete * gs, tails < counts], axis=-1)
        indices = mx.minimum(indices, end - 1)
        for lo in range(0, n, gather_tile):
            hi = min(lo + gather_tile, n)
            batch = b * (hi - lo)
            qt = q[:, :, t + lo:t + hi].transpose(0, 2, 1, 3).reshape(batch, heads, 1, dim)
            kt, vt = (_gather_kv(parts, indices[:, lo:hi], bits) for parts in (k_parts, v_parts))
            out = mx.fast.scaled_dot_product_attention(qt, kt, vt, scale=scale,
                                                       mask=valid[:, lo:hi].reshape(batch, 1, 1, -1))
            if length > gather_tile:
                mx.eval(out)
            outputs.append(out.reshape(b, hi - lo, heads, dim).transpose(0, 2, 1, 3))
            del kt, vt
    return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)


class Qwen4DecoderLayerMLX:
    def __init__(
        self,
        layer_idx: int,
        layer_tensors: dict[str, mx.array],
        layer_meta: dict[str, Any],
        steering: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array],
        cfg: Qwen4Config,
        ple_reader: PLETableReader | None = None,
        cold_store: ColdExpertBlobStore | None = None,
    ):
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.layer_type = cfg.layer_types[layer_idx]
        pref = f"model.language_model.layers.{layer_idx}"

        def _mk(sub: str) -> PackedQwen4LinearMLX:
            info = layer_meta["linears"][sub]
            td = {k[len(f"lin.{sub}."):]: v for k, v in layer_tensors.items() if k.startswith(f"lin.{sub}.")}
            return PackedQwen4LinearMLX(
                info["fmt"], tuple(info["shape"]), td, luts, fast_luts=fast_luts,
                lora_A=steering.get(f"lora.{layer_idx}.{sub}.A"),
                lora_B=steering.get(f"lora.{layer_idx}.{sub}.B"),
                row_scale=steering.get(f"stage4_row_scale.{layer_idx}.{sub}"),
            )

        self.attn_hc = Qwen4GatedResidualMLX(f"{pref}.attn_hyper_connection", layer_idx, layer_tensors, layer_meta, steering, luts, fast_luts, cfg, use_combine=True)
        self.mlp_hc = Qwen4GatedResidualMLX(f"{pref}.mlp_hyper_connection", layer_idx, layer_tensors, layer_meta, steering, luts, fast_luts, cfg, use_combine=True)
        self.mlp = PackedQwen4MoEMLX(layer_idx, layer_tensors, layer_meta, steering, luts, fast_luts, cfg, cold_store=cold_store)

        self.has_ple = (layer_idx + 1) in cfg.ple_layer_ids
        if self.has_ple:
            assert ple_reader is not None
            self.ple_reader = ple_reader
            self.ple_key_proj = _mk("ple.key_proj")
            self.ple_value_proj = _mk("ple.value_proj")
            self.ple_kv_fused = FusedDenseStageMLX([self.ple_key_proj, self.ple_value_proj], fast_luts)
            self.ple_norm_key = steering[f"{pref}.ple.norm_key.weight"].astype(mx.bfloat16)
            self.ple_norm_query = steering[f"{pref}.ple.norm_query.weight"].astype(mx.bfloat16)
            self.ple_norm_conv = steering[f"{pref}.ple.norm_conv.weight"].astype(mx.bfloat16)
            self.ple_conv_w = steering[f"{pref}.ple.conv1d.weight"].squeeze(1).T.astype(mx.float32)  # [4, 8192]
            self.ple_mult = np.array(steering[f"{pref}.ple.ple_embedding.layer_multipliers"], dtype=np.int64)
            self.ple_vsizes = np.array(steering[f"{pref}.ple.ple_embedding.ngram_heads_vocab_sizes"], dtype=np.int64)
            self.ple_offsets = np.array(steering[f"{pref}.ple.ple_embedding.ngram_heads_offsets"], dtype=np.int64)
            self.ple_dilation = cfg.ngram_size
            self.ple_state_len = (cfg.ple_conv_kernel_size - 1) * self.ple_dilation

        if self.layer_type == "linear_attention":
            self.in_proj_qkv = _mk("linear_attn.in_proj_qkv")
            self.in_proj_z = _mk("linear_attn.in_proj_z")
            self.qkvz_fused = FusedDenseStageMLX([self.in_proj_qkv, self.in_proj_z], fast_luts)
            self.out_proj = _mk("linear_attn.out_proj")
            self.in_proj_a = steering[f"{pref}.linear_attn.in_proj_a.weight"].astype(mx.bfloat16)
            self.in_proj_b = steering[f"{pref}.linear_attn.in_proj_b.weight"].astype(mx.bfloat16)
            self.conv_w = steering[f"{pref}.linear_attn.conv1d.weight"].squeeze(1).T.astype(mx.float32)
            self.A_log = steering[f"{pref}.linear_attn.A_log"].astype(mx.float32)
            self.A_exp_neg = -mx.exp(self.A_log)
            self.dt_bias = steering[f"{pref}.linear_attn.dt_bias"].astype(mx.float32)
            self.gdn_norm_w = steering[f"{pref}.linear_attn.norm.weight"].astype(mx.bfloat16)
            self.key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
            self.val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        else:
            self.q_proj = _mk("self_attn.q_proj")
            self.k_proj = _mk("self_attn.k_proj")
            self.v_proj = _mk("self_attn.v_proj")
            self.qkv_fused = FusedDenseStageMLX([self.q_proj, self.k_proj, self.v_proj], fast_luts)
            self.o_proj = _mk("self_attn.o_proj")
            self.q_norm = steering[f"{pref}.self_attn.q_norm.weight"].astype(mx.bfloat16)
            self.k_norm = steering[f"{pref}.self_attn.k_norm.weight"].astype(mx.bfloat16)
            self.idx_qk_w = steering[f"{pref}.self_attn.indexer.index_qk_proj.weight"].astype(mx.bfloat16)
            self.idx_q_norm = steering[f"{pref}.self_attn.indexer.q_layernorm.weight"].astype(mx.bfloat16)
            self.idx_k_norm = steering[f"{pref}.self_attn.indexer.k_layernorm.weight"].astype(mx.bfloat16)

    @staticmethod
    def _depthwise_causal_conv1d(x_btc: mx.array, w_kc: mx.array, state: mx.array | None, dilation: int) -> tuple[mx.array, mx.array]:
        B, T, C = x_btc.shape
        K = w_kc.shape[0]
        st_len = (K - 1) * dilation
        if state is None:
            state = mx.zeros((B, st_len, C), dtype=x_btc.dtype)
        cat = mx.concatenate([state, x_btc], axis=1)
        new_state = mx.array(cat[:, -st_len:, :])
        cat_f = cat.astype(mx.float32)
        out = mx.zeros((B, T, C), dtype=mx.float32)
        for ki in range(K):
            off = ki * dilation
            out = out + cat_f[:, off : off + T, :] * w_kc[ki][None, None, :]
        return nn.silu(out).astype(x_btc.dtype), new_state

    def _run_ple(self, hidden_states: mx.array, input_ids_np: np.ndarray, cache: Qwen4CacheMLX | None, *, record_hist: bool = False) -> mx.array:
        B, T, _ = hidden_states.shape
        ctx_len = self.cfg.ngram_size - 1
        prev_ctx = cache.ple_ctx.get(self.layer_idx) if cache is not None else None
        if prev_ctx is None:
            prev_ctx = np.full((B, ctx_len), self.cfg.eos_token_id, dtype=np.int64)
        ng_ids, new_ctx = compute_qwen4_ngram_ids_np(
            input_ids_np, prev_ctx, self.ple_mult, self.ple_vsizes, self.ple_offsets,
            eos_token_id=self.cfg.eos_token_id, ngram_size=self.cfg.ngram_size, heads_per_ngram=self.cfg.heads_per_ngram,
        )
        if cache is not None:
            cache.ple_ctx[self.layer_idx] = new_ctx
            if record_hist:
                cache.ple_ctx_hist[self.layer_idx] = np.concatenate([prev_ctx, input_ids_np], axis=1)

        emb_np = self.ple_reader.lookup_rows(ng_ids).reshape(B, T, self.cfg.ple_embed_dim)
        emb = mx.array(emb_np, dtype=hidden_states.dtype)

        k_raw, val = self.ple_kv_fused(emb)
        key_n = qwen4_rms_norm_mx(k_raw, self.ple_norm_key, self.cfg.rms_norm_eps, group_size=self.cfg.hidden_size)
        key_n = key_n.reshape(B, T, self.cfg.hc_count, self.cfg.hidden_size)
        q_n = qwen4_rms_norm_mx(hidden_states, self.ple_norm_query, self.cfg.rms_norm_eps, group_size=self.cfg.hidden_size)
        q_n = q_n.reshape(B, T, self.cfg.hc_count, self.cfg.hidden_size)
        gate = mx.sum(key_n.astype(mx.float32) * q_n.astype(mx.float32), axis=-1, keepdims=True) / math.sqrt(self.cfg.hidden_size)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gv = (mx.sigmoid(gate) * mx.expand_dims(val.astype(mx.float32), axis=-2)).astype(hidden_states.dtype).reshape(B, T, -1)
        gv_norm = qwen4_rms_norm_mx(gv, self.ple_norm_conv, self.cfg.rms_norm_eps, group_size=self.cfg.hidden_size)

        st = cache.ple_conv.get(self.layer_idx) if cache is not None else None
        if record_hist and cache is not None and B == 1:
            st_len = self.ple_state_len
            st_init = st if st is not None else mx.zeros((B, st_len, gv_norm.shape[-1]), dtype=gv_norm.dtype)
            cat_full = mx.concatenate([st_init, gv_norm], axis=1)
            cache.ple_conv_hist[self.layer_idx] = [cat_full[:, t + 1 : t + 1 + st_len, :] for t in range(T)]
        conv_out, new_st = self._depthwise_causal_conv1d(gv_norm, self.ple_conv_w, st, dilation=self.ple_dilation)
        if cache is not None:
            cache.ple_conv[self.layer_idx] = new_st
        return gv + conv_out

    def _run_gdn(self, x: mx.array, cache: Qwen4CacheMLX | None, *, record_hist: bool = False) -> mx.array:
        B, T, _ = x.shape
        mixed_qkv, z_raw = self.qkvz_fused(x)
        b_p = x @ self.in_proj_b.T
        a_p = x @ self.in_proj_a.T

        HK = self.cfg.linear_num_key_heads
        HV = self.cfg.linear_num_value_heads
        DK = self.cfg.linear_key_head_dim
        DV = self.cfg.linear_value_head_dim

        # 3-kernel fused Metal GatedDeltaNet for B=1, T=1..4 decode/verify (zero intermediate state writes!)
        if (
            B == 1
            and 1 <= T <= 4
            and mx.default_device() == mx.gpu
            and cache is not None
            and self.cfg.linear_conv_kernel_dim == 4
            and DK == DV
            and (DK % 32) == 0
            and (HV % HK) == 0
        ):
            CD = mixed_qkv.shape[-1]
            c_st = cache.gdn_conv.get(self.layer_idx)
            c_st_f = mx.zeros((3, CD), dtype=mx.float32) if c_st is None else c_st[0].astype(mx.float32)
            S = cache.gdn_rec.get(self.layer_idx)
            S_in = mx.zeros((HV, DV, DK), dtype=mx.float32) if S is None else S[0]
            post_k = _get_q4_gdn_post_k(self.cfg.rms_norm_eps, self.cfg.output_gate_type == "sigmoid")
            nw_f = self.gdn_norm_w.astype(mx.float32)

            c_hist: list[mx.array] = []
            s_hist: list[mx.array] = []
            cores: list[mx.array] = []
            for t in range(T):
                x_gdn, c_st_f = _q4_gdn_pre_k(
                    inputs=[mixed_qkv[0, t].astype(mx.float32), c_st_f, self.conv_w],
                    template=[("CD", CD), ("HK", HK), ("DK", DK), ("ACT", mixed_qkv.dtype)],
                    grid=(CD, 1, 1),
                    threadgroup=(DK, 1, 1),
                    output_shapes=[(CD,), (3, CD)],
                    output_dtypes=[mx.float32, mx.float32],
                )
                y_gdn, S_in = _q4_gdn_step_k(
                    inputs=[x_gdn, a_p[0, t].astype(mx.float32), b_p[0, t].astype(mx.float32), self.A_exp_neg, self.dt_bias, S_in],
                    template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
                    grid=(32, DV, HV),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(HV * DV,), (HV, DV, DK)],
                    output_dtypes=[mx.float32, mx.float32],
                )
                (core_f,) = post_k(
                    inputs=[y_gdn, z_raw[0, t].astype(mx.float32), nw_f],
                    template=[("DV", DV), ("ACT", x.dtype)],
                    grid=(HV * DV, 1, 1),
                    threadgroup=(DV, 1, 1),
                    output_shapes=[(HV * DV,)],
                    output_dtypes=[mx.float32],
                )
                cores.append(core_f.astype(x.dtype))
                if record_hist:
                    c_hist.append(mx.expand_dims(c_st_f, axis=0).astype(mixed_qkv.dtype))
                    s_hist.append(mx.expand_dims(S_in, axis=0))
            cache.gdn_conv[self.layer_idx] = mx.expand_dims(c_st_f, axis=0).astype(mixed_qkv.dtype)
            cache.gdn_rec[self.layer_idx] = mx.expand_dims(S_in, axis=0)
            if record_hist:
                cache.gdn_conv_hist[self.layer_idx] = c_hist
                cache.gdn_rec_hist[self.layer_idx] = s_hist
            core_all = cores[0].reshape(1, 1, HV * DV) if T == 1 else mx.stack(cores, axis=0).reshape(1, T, HV * DV)
            return self.out_proj(core_all)

        z = z_raw.reshape(B, T, HV, DV)
        c_st = cache.gdn_conv.get(self.layer_idx) if cache is not None else None
        if record_hist and cache is not None and B == 1:
            st_len = self.cfg.linear_conv_kernel_dim - 1
            st_init = c_st if c_st is not None else mx.zeros((B, st_len, mixed_qkv.shape[-1]), dtype=mixed_qkv.dtype)
            cat_c = mx.concatenate([st_init, mixed_qkv], axis=1)
            cache.gdn_conv_hist[self.layer_idx] = [cat_c[:, t + 1 : t + 1 + st_len, :] for t in range(T)]
        conv_y, new_c_st = self._depthwise_causal_conv1d(mixed_qkv, self.conv_w, c_st, dilation=1)
        if cache is not None:
            cache.gdn_conv[self.layer_idx] = new_c_st

        q = conv_y[..., : self.key_dim].reshape(B, T, HK, DK)
        k = conv_y[..., self.key_dim : 2 * self.key_dim].reshape(B, T, HK, DK)
        v = conv_y[..., 2 * self.key_dim :].reshape(B, T, HV, DV)

        rep = HV // HK
        if rep > 1:
            q = mx.repeat(q, rep, axis=2)
            k = mx.repeat(k, rep, axis=2)

        qf = q.astype(mx.float32)
        kf = k.astype(mx.float32)
        vf = v.astype(mx.float32)
        qf = qf * mx.rsqrt(mx.sum(qf * qf, axis=-1, keepdims=True) + 1e-6) * (DK ** -0.5)
        kf = kf * mx.rsqrt(mx.sum(kf * kf, axis=-1, keepdims=True) + 1e-6)

        beta = mx.sigmoid(b_p.astype(mx.float32))
        g = self.A_exp_neg * nn.softplus(a_p.astype(mx.float32) + self.dt_bias)

        # Shared [B, HV, DV, DK] layout matches Metal _q4_gdn_step_k with zero transpose!
        S = cache.gdn_rec.get(self.layer_idx) if cache is not None else None
        if S is None:
            S = mx.zeros((B, HV, DV, DK), dtype=mx.float32)

        if T == 1:
            qt, kt, vt = qf[:, 0], kf[:, 0], vf[:, 0]
            bt, gt = beta[:, 0], mx.exp(g[:, 0])
            S = S * gt[:, :, None, None]
            v_pred = mx.matmul(S, mx.expand_dims(kt, axis=-1)).squeeze(-1)  # [B, HV, DV]
            delta = (vt - v_pred) * bt[:, :, None]
            S = S + delta[:, :, :, None] * kt[:, :, None, :]
            ot = mx.matmul(S, mx.expand_dims(qt, axis=-1)).squeeze(-1)
            core = mx.expand_dims(ot, axis=1).astype(x.dtype)
            if record_hist and cache is not None and B == 1:
                cache.gdn_rec_hist[self.layer_idx] = [S]
        else:
            outs = []
            s_hist_fb = []
            for t in range(T):
                qt, kt, vt = qf[:, t], kf[:, t], vf[:, t]
                bt, gt = beta[:, t], mx.exp(g[:, t])
                S = S * gt[:, :, None, None]
                v_pred = mx.matmul(S, mx.expand_dims(kt, axis=-1)).squeeze(-1)
                delta = (vt - v_pred) * bt[:, :, None]
                S = S + delta[:, :, :, None] * kt[:, :, None, :]
                if record_hist and cache is not None and B == 1:
                    s_hist_fb.append(S)
                outs.append(mx.matmul(S, mx.expand_dims(qt, axis=-1)).squeeze(-1))
            core = mx.stack(outs, axis=1).astype(x.dtype)
            if record_hist and cache is not None and B == 1:
                cache.gdn_rec_hist[self.layer_idx] = s_hist_fb

        if cache is not None:
            cache.gdn_rec[self.layer_idx] = S

        core = qwen4_rms_norm_gated_mx(
            core.reshape(-1, DV),
            z.reshape(-1, DV),
            self.gdn_norm_w,
            eps=self.cfg.rms_norm_eps,
            activation=self.cfg.output_gate_type,
        ).reshape(B, T, -1)
        return self.out_proj(core)

    def _run_full_attn_common(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        cos_table: mx.array,
        sin_table: mx.array,
        *,
        cache: Qwen4CacheMLX | None,
        start_pos: int,
        record_hist: bool = False,
    ) -> mx.array:
        B, T, _ = x.shape
        q_raw, k_raw, v_raw = self.qkv_fused(x)

        q_raw = q_raw.reshape(B, T, self.cfg.num_attention_heads, self.cfg.head_dim * 2)
        q, gate = q_raw[..., : self.cfg.head_dim], q_raw[..., self.cfg.head_dim :].reshape(B, T, -1)
        q = qwen4_rms_norm_mx(q, self.q_norm, self.cfg.rms_norm_eps).transpose(0, 2, 1, 3)
        k_new = qwen4_rms_norm_mx(k_raw.reshape(B, T, self.cfg.num_key_value_heads, self.cfg.head_dim), self.k_norm, self.cfg.rms_norm_eps).transpose(0, 2, 1, 3)
        v_new = v_raw.reshape(B, T, self.cfg.num_key_value_heads, self.cfg.head_dim).transpose(0, 2, 1, 3)
        q, k_new = _apply_partial_rope_mx(q, k_new, cos, sin, axis=1)

        gs = self.cfg.indexer_compress_ratio
        end_pos = start_pos + T
        iqk = x @ self.idx_qk_w.T
        iq_dim = self.cfg.indexer_n_heads * self.cfg.indexer_head_dim
        iq = qwen4_rms_norm_mx(iqk[..., :iq_dim].reshape(B, T, self.cfg.indexer_n_heads, self.cfg.indexer_head_dim), self.idx_q_norm, self.cfg.rms_norm_eps)
        iq = _apply_partial_rope_mx(iq, None, cos, sin, axis=2)
        ik = iqk[..., iq_dim:].reshape(B, T, self.cfg.indexer_head_dim)

        li = self.layer_idx
        g_lo, g_hi = start_pos // gs, end_pos // gs
        ik_ext = ik
        if cache is not None:
            k_parts, v_parts = cache.append_kv(li, start_pos, k_new, v_new)
            if li not in cache.qsa_k_raw:
                cache.qsa_k_raw[li] = mx.zeros((B, cache.raw_ring, ik.shape[-1]), dtype=ik.dtype)
                cache.qsa_k_cmp[li] = mx.zeros((B, cache.cap // gs, ik.shape[-1]), dtype=ik.dtype)
            ring = cache.qsa_k_raw[li]
            if start_pos % gs:
                prev = mx.arange(g_lo * gs, start_pos) % cache.raw_ring
                ik_ext = mx.concatenate([mx.take(ring, prev, axis=1), ik], axis=1)
            if record_hist:
                cache.qsa_raw_hist[li] = (ring, ik)
            cache.qsa_k_raw[li] = _write_ring(ring, ik, start_pos)
        else:
            k_parts, v_parts = (k_new,), (v_new,)

        groups = None
        if g_hi > g_lo:
            n = g_hi - g_lo
            gk = ik_ext[:, :n * gs].reshape(B, n, gs, ik.shape[-1])
            pooled = mx.mean(gk.astype(mx.float32), axis=2).astype(ik.dtype)
            pooled = qwen4_rms_norm_mx(pooled, self.idx_k_norm, self.cfg.rms_norm_eps)
            starts = mx.arange(g_lo * gs, g_hi * gs, gs)
            groups = _apply_partial_rope_mx(pooled[:, :, None], None,
                                             cos_table[starts][None], sin_table[starts][None], axis=2).squeeze(2)
            if cache is not None:
                cache.qsa_k_cmp[li][:, g_lo:g_hi] = groups
        if cache is not None:
            groups = cache.qsa_k_cmp[li]

        attn_out = _qsa_attention(q, iq, groups, k_parts, v_parts, start=start_pos, gs=gs,
                                  budget=self.cfg.indexer_budget, bits=cache.bits if cache is not None else 0)
        attn_out = _fa_gate_c(attn_out.transpose(0, 2, 1, 3).reshape(B, T, -1), gate)
        return self.o_proj(attn_out)

    def forward_pass1(
        self,
        hidden_states: mx.array,
        input_ids_np: np.ndarray,
        cos: mx.array,
        sin: mx.array,
        cos_table: mx.array,
        sin_table: mx.array,
        cache: Qwen4CacheMLX | None,
        *,
        start_pos: int,
        record_hist: bool = False,
    ) -> mx.array:
        if self.has_ple:
            hidden_states = hidden_states + self._run_ple(hidden_states, input_ids_np, cache, record_hist=record_hist)

        h_in, hyper_in, inj = self.attn_hc(hidden_states)
        if self.layer_type == "linear_attention":
            a_out = self._run_gdn(h_in, cache, record_hist=record_hist)
        else:
            a_out = self._run_full_attn_common(
                h_in, cos, sin, cos_table, sin_table, cache=cache, start_pos=start_pos, record_hist=record_hist,
            )
        hidden_states = _hc_combine_c(hyper_in, a_out, inj)

        h_in, hyper_in, inj = self.mlp_hc(hidden_states)
        m_out = self.mlp(h_in)
        return _hc_combine_c(hyper_in, m_out, inj)


class Qwen4MLXModel:
    """Complete Apple Silicon MLX `qwen4-packed-1` and `qwen4-packed-1-split` engine."""

    def __init__(
        self,
        packed_dir: str | Path,
        router_mode: str | None = None,
        cold_cache_mb: int = 256,
        ple_ram_mb: float = 0.0,
        kv_mode: str | None = None,
    ):
        self.kv_mode = normalize_qwen4_kv(kv_mode, cuda=False)
        self.packed_dir = Path(packed_dir)
        self._prefix_identity = uuid4().hex
        self.manifest = json.loads((self.packed_dir / "manifest.json").read_text())
        self.config = Qwen4Config.from_dict(json.loads((self.packed_dir / "config.json").read_text()))
        self.is_split = str(self.manifest.get("format", "")).endswith("-split")
        self.router_modes: list[str] = list(self.manifest.get("router_modes", []))
        self.active_router_mode: str | None = self.manifest.get("default_router_mode")

        self.luts = mx.load(str(self.packed_dir / "luts.safetensors"))
        luts_np = {k: np.array(v, dtype=np.float32) for k, v in self.luts.items()}
        rtr_luts = {k: v.astype(mx.float16) for k, v in self.luts.items() if k.startswith("rtr")}
        self.fast_luts = build_fast_luts(rtr_luts)

        self.steering = mx.load(str(self.packed_dir / "steering.safetensors"))
        self.embed = PackedQwen4EmbedMLX(self.packed_dir, luts_np)
        self.lm_head = PackedQwen4LMHeadMLX(self.packed_dir, self.luts, self.fast_luts)
        self.ple_reader = (
            PLETableReader(self.packed_dir, luts_np, ple_ram_mb=ple_ram_mb)
            if (self.packed_dir / "ple_ngram.bin").exists()
            else None
        )

        layer_metas = [json.loads((self.packed_dir / f"layer_{i:02d}_meta.json").read_text()) for i in range(self.config.num_hidden_layers)]
        self.cold_store = ColdExpertBlobStore(self.packed_dir, layer_metas, max_cache_bytes=cold_cache_mb * 1024 * 1024) if self.is_split else None

        self.layers: list[Qwen4DecoderLayerMLX] = []
        for i in range(self.config.num_hidden_layers):
            lt = mx.load(str(self.packed_dir / f"layer_{i:02d}_packed.safetensors"))
            self.layers.append(Qwen4DecoderLayerMLX(
                i, lt, layer_metas[i], self.steering, self.luts, self.fast_luts, self.config,
                ple_reader=self.ple_reader, cold_store=self.cold_store,
            ))

        self.final_mixer = Qwen4GatedResidualMLX(
            "model.language_model.hyper_connection_mixer", None, None, None, self.steering, self.luts, self.fast_luts, self.config, use_combine=False
        )

        rot_dim = int(self.config.head_dim * self.config.partial_rotary_factor)
        self.inv_freq = 1.0 / (self.config.rope_theta ** (mx.arange(0, rot_dim, 2, dtype=mx.float32) / rot_dim))
        self._rope_len = 0
        self.cos_table = mx.zeros((0, rot_dim), dtype=mx.bfloat16)
        self.sin_table = mx.zeros((0, rot_dim), dtype=mx.bfloat16)
        self._ensure_rope(max(8192, min(self.config.max_position_embeddings, 32768)))

        if router_mode is not None:
            self.set_router_mode(router_mode)

    def _ensure_rope(self, needed: int) -> None:
        if needed <= self._rope_len:
            return
        new_len = max(needed, self._rope_len * 2, 8192)
        pos = mx.arange(0, new_len, dtype=mx.float32)
        freqs = pos[:, None] * self.inv_freq[None, :]
        emb = mx.concatenate([freqs, freqs], axis=-1)
        self.cos_table = mx.cos(emb).astype(mx.bfloat16)
        self.sin_table = mx.sin(emb).astype(mx.bfloat16)
        mx.eval(self.cos_table, self.sin_table)
        self._rope_len = new_len

    def set_router_mode(self, mode: str) -> None:
        if not self.is_split:
            return
        if mode not in self.router_modes:
            raise ValueError(f"Unknown router mode {mode!r}; available: {self.router_modes}")
        for i, layer in enumerate(self.layers):
            layer.mlp.router_w = self.steering[f"split.routers.{mode}.layer_{i:02d}"].astype(mx.bfloat16)
        self.active_router_mode = mode

    def close(self) -> None:
        if self.ple_reader is not None:
            self.ple_reader.close()
        if self.cold_store is not None:
            self.cold_store.close()

    def make_cache(self, max_seq: int = 2048) -> Qwen4CacheMLX:
        return Qwen4CacheMLX(self.config, max_seq=max_seq, kv_mode=self.kv_mode)

    def __call__(
        self,
        input_ids: mx.array,
        cache: Qwen4CacheMLX | None = None,
        return_hidden: bool = False,
        *,
        ids_np: np.ndarray | None = None,
        record_hist: bool = False,
        logits_mode: str = "all",
    ):
        if logits_mode not in ("all", "last", "none"):
            raise ValueError("logits_mode must be 'all', 'last', or 'none'")
        B, T = input_ids.shape
        if ids_np is None:
            ids_np = np.array(input_ids, dtype=np.int64)
        start_pos = cache.seen_tokens if cache is not None else 0
        end_pos = start_pos + T
        self._ensure_rope(end_pos + self.config.indexer_compress_ratio + 16)
        if cache is not None:
            cache.ensure_capacity(end_pos, batch_size=B)

        x = self.embed.lookup_np(ids_np)
        cos = mx.expand_dims(self.cos_table[start_pos:end_pos], axis=0)
        sin = mx.expand_dims(self.sin_table[start_pos:end_pos], axis=0)
        h = mx.tile(x, (1, 1, self.config.hc_count))

        for layer in self.layers:
            h = layer.forward_pass1(h, ids_np, cos, sin, self.cos_table, self.sin_table, cache, start_pos=start_pos, record_hist=record_hist)
        h_final = self.final_mixer(h)
        if cache is not None:
            cache.seen_tokens += T
        logits = None if logits_mode == "none" else self.lm_head(h_final[:, -1:] if logits_mode == "last" else h_final)
        return (logits, h_final) if return_hidden else logits

    def prefill(
        self, prompt_ids, cache: Qwen4CacheMLX, *, chunk: int = 512,
        drafter: Qwen4DrafterMLX | None = None, d_kv: Qwen4DrafterCacheMLX | None = None,
        output_head: bool = True,
    ):
        """Append a prompt or suffix, returning its last-token logits and hidden state."""
        ids = np.asarray(prompt_ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None]
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("Qwen4 prefill requires a nonempty prompt")
        if (drafter is None) != (d_kv is None):
            raise ValueError("Pass both drafter and d_kv for incremental drafter prefill")
        if d_kv is not None and (d_kv.seen != max(0, cache.seen_tokens - 1)
                                 or (cache.seen_tokens and d_kv.last_hidden is None)):
            raise ValueError("Target and drafter prefill must resume at the same prefix")
        step = chunk if chunk and chunk > 0 else 512
        logits = h_cur = None
        for i in range(0, ids.shape[1], step):
            part = ids[:, i:i + step]
            last = i + part.shape[1] == ids.shape[1]
            need_hidden = drafter is not None or (last and output_head)
            result = self(mx.array(part, dtype=mx.int32), cache, return_hidden=need_hidden, ids_np=part,
                          logits_mode="last" if last and output_head else "none")
            if need_hidden:
                logits, h = result
                h_cur = mx.array(h[:, -1:])
                if d_kv is not None:
                    if d_kv.last_hidden is None:
                        tokens, previous = part[:, 1:], h[:, :-1]
                    else:
                        tokens = part
                        previous = mx.concatenate([d_kv.last_hidden, h[:, :-1]], axis=1)
                    if tokens.shape[1]:
                        drafter.step(self.embed.lookup_np(tokens), previous, kv_cache=d_kv)
                    d_kv.last_hidden = h_cur
            pending = (d_kv.k, d_kv.v) if d_kv is not None else ()
            cache.materialize(logits, h_cur, *pending)
        return logits, h_cur


class Qwen4DrafterCacheMLX:
    """Tiny pre-allocated 2-layer causal KV cache for `Qwen4DrafterMLX` (~4 KB/token)."""

    def __init__(self, n_layers: int, n_kv_heads: int, head_dim: int, max_seq: int = 2048):
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.cap = max(1, int(max_seq))
        self.seen = 0
        self.last_hidden: mx.array | None = None
        self.k = [mx.zeros((1, n_kv_heads, self.cap, head_dim), dtype=mx.bfloat16) for _ in range(n_layers)]
        self.v = [mx.zeros((1, n_kv_heads, self.cap, head_dim), dtype=mx.bfloat16) for _ in range(n_layers)]

    def ensure_capacity(self, needed: int, batch_size: int | None = None) -> None:
        if batch_size is not None and self.k[0].shape[0] != batch_size:
            if self.seen:
                raise ValueError("Qwen4 drafter cache batch size changed during inference")
            self.cap = max(self.cap, needed)
            shape = (batch_size, self.n_kv_heads, self.cap, self.head_dim)
            self.k = [mx.zeros(shape, mx.bfloat16) for _ in range(self.n_layers)]
            self.v = [mx.zeros(shape, mx.bfloat16) for _ in range(self.n_layers)]
        if needed <= self.cap:
            return
        new_cap = _grown_capacity(self.cap, needed)
        for buffers in (self.k, self.v):
            for li in range(self.n_layers):
                buffers[li] = _pad_capacity(buffers[li], 2, new_cap)
        self.cap = new_cap

    def snapshot_cpu(self) -> dict[str, Any]:
        snap = {"seen": self.seen, "last_hidden": self.last_hidden,
                "k": [mx.array(a[:, :, :self.seen]) for a in self.k],
                "v": [mx.array(a[:, :, :self.seen]) for a in self.v]}
        mx.eval(snap)
        return snap

    def restore_from_snapshot(self, snap: dict[str, Any]) -> None:
        self.seen = snap["seen"]
        self.cap = max(self.cap, self.seen)
        self.k = [_pad_capacity(a, 2, self.cap) for a in snap["k"]]
        self.v = [_pad_capacity(a, 2, self.cap) for a in snap["v"]]
        self.last_hidden = snap["last_hidden"]


def _repack_nvfp4r_to_mlx_q4(lin: PackedQwen4LinearMLX) -> tuple[mx.array, mx.array, mx.array]:
    """Decode `nvfp4r` drafter weight once at load time into native Metal 4 `bfloat16` 4-bit (`group_size=64`)."""
    e2m1, e4m3, H16 = _nvfp4_luts_mx()
    m, n = lin.m, lin.n
    c = lin.codes.astype(mx.uint32)
    lo = e2m1[c & 0xF]
    hi = e2m1[c >> 4]
    vals = mx.stack([lo, hi], axis=-1).reshape(m, n // 16, 16)
    bs = e4m3[lin.block_scales.astype(mx.uint32)]
    W_rot = (vals * bs[..., None]) * lin.outer.astype(mx.float32).reshape(1, 1, 1)
    # Undo block-16 Hadamard input rotation: x @ (H16 diag(s_blk))^T @ W_rot^T = x @ (W_rot @ H16 * s_blk)^T
    W_eff = ((W_rot @ H16) * lin.s_blk.astype(mx.float32)[None, None, :]).reshape(m, n).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(W_eff, group_size=64, bits=4)
    mx.eval(wq, sc, bi)
    return wq, sc, bi


def _drafter_attention(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array:
    """Lower-right causal attention for a chunk appended after any length of prefix."""
    b, heads, length, dim = q.shape
    end = k.shape[2]
    if length == 1 or end <= 2048:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal" if length > 1 else None)
    if mx.default_device() == mx.gpu:
        try:
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal", force_fused=True)
        except ValueError as exc:
            if "no fused kernel" not in str(exc):
                raise

    # CPU and head sizes without a Metal flash-attention kernel. Merge key tiles
    # with online softmax so even the fallback has bounded score storage.
    kv_heads = k.shape[1]
    reps = heads // kv_heads
    outputs = []
    for i in range(0, length, 64):
        n = min(64, length - i)
        qt = q[:, :, i:i + n].astype(mx.float32).reshape(b, kv_heads, reps * n, dim)
        positions = mx.arange(end - length + i, end - length + i + n)[:, None]
        stop = end - length + i + n
        maximum = mx.full((b, kv_heads, reps * n, 1), -mx.inf)
        denom = mx.zeros_like(maximum)
        total = mx.zeros_like(qt)
        for j in range(0, stop, 2048):
            hi = min(j + 2048, stop)
            kt, vt = k[:, :, j:hi].astype(mx.float32), v[:, :, j:hi].astype(mx.float32)
            scores = (qt @ kt.swapaxes(-1, -2) * scale).reshape(b, kv_heads, reps, n, hi - j)
            scores = mx.where(mx.arange(j, hi) <= positions, scores, -mx.inf).reshape(b, kv_heads, reps * n, hi - j)
            m = mx.maximum(maximum, mx.max(scores, axis=-1, keepdims=True))
            rescale = mx.exp(maximum - m)
            weights = mx.exp(scores - m)
            total = total * rescale + weights @ vt
            denom = denom * rescale + mx.sum(weights, axis=-1, keepdims=True)
            maximum = m
            mx.eval(total, denom, maximum)
        outputs.append((total / denom).reshape(b, heads, n, dim).astype(q.dtype))
    return mx.concatenate(outputs, axis=2)


class Qwen4DrafterMLX:
    """51.9 MB 4-bit `nvfp4r` 2-layer Eagle-3 speculative drafter on Apple Silicon MLX."""

    def __init__(self, drafter_dir: str | Path):
        p = Path(drafter_dir)
        self._prefix_identity = uuid4().hex
        self.cfg = json.loads((p / "config.json").read_text())
        self.d_model = int(self.cfg["d_model"])
        self.n_heads = int(self.cfg["n_heads"])
        self.n_kv_heads = int(self.cfg["n_kv_heads"])
        self.head_dim = self.d_model // self.n_heads
        self.n_layers = int(self.cfg["n_layers"])
        st = mx.load(str(p / "drafter_4bit.safetensors"))
        use_fast_q4 = self.d_model >= 512 and (self.d_model % 64) == 0

        def _mk(nm: str):
            info = self.cfg["linears"][nm]
            td = {k[len(nm) + 1 :]: v for k, v in st.items() if k.startswith(nm + ".")}
            lin = PackedQwen4LinearMLX("nvfp4r", tuple(info["shape"]), td, {})
            if use_fast_q4 and (lin.n % 64) == 0:
                wq, sc, bi = _repack_nvfp4r_to_mlx_q4(lin)
                return lambda x, _wq=wq, _sc=sc, _bi=bi: mx.quantized_matmul(x, _wq, _sc, _bi, transpose=True, group_size=64, bits=4)
            return lin

        self.fc_fuse = _mk("fc_fuse")
        self.norm_out = st["norm_out.weight"].astype(mx.bfloat16)
        self.blocks = []
        for i in range(self.n_layers):
            bp = f"blocks.{i}"
            self.blocks.append({
                "norm1": st[f"{bp}.norm1.weight"].astype(mx.bfloat16),
                "q_proj": _mk(f"{bp}.q_proj"),
                "k_proj": _mk(f"{bp}.k_proj"),
                "v_proj": _mk(f"{bp}.v_proj"),
                "o_proj": _mk(f"{bp}.o_proj"),
                "norm2": st[f"{bp}.norm2.weight"].astype(mx.bfloat16),
                "gate_proj": _mk(f"{bp}.gate_proj"),
                "up_proj": _mk(f"{bp}.up_proj"),
                "down_proj": _mk(f"{bp}.down_proj"),
            })

    def make_cache(self, max_seq: int = 2048) -> Qwen4DrafterCacheMLX:
        return Qwen4DrafterCacheMLX(self.n_layers, self.n_kv_heads, self.head_dim, max_seq=max_seq)

    @staticmethod
    @mx.compile
    def _rms(x: mx.array, w: mx.array, eps: float = 1e-6) -> mx.array:
        xf = x.astype(mx.float32)
        return (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(x.dtype) * w

    def step(
        self,
        tok_emb: mx.array,
        h_prev: mx.array,
        kv_cache: Qwen4DrafterCacheMLX | None = None,
    ) -> mx.array:
        x = self.fc_fuse(mx.concatenate([tok_emb, h_prev], axis=-1))
        B, T, D = x.shape
        scale = self.head_dim ** -0.5
        if kv_cache is not None:
            pos = kv_cache.seen
            end = pos + T
            kv_cache.ensure_capacity(end, batch_size=B)
        for bi, blk in enumerate(self.blocks):
            u = self._rms(x, blk["norm1"])
            q = blk["q_proj"](u).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = blk["k_proj"](u).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = blk["v_proj"](u).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            if kv_cache is not None:
                kv_cache.k[bi][:, :, pos:end, :] = k
                kv_cache.v[bi][:, :, pos:end, :] = v
                k_all = kv_cache.k[bi][:, :, :end, :]
                v_all = kv_cache.v[bi][:, :, :end, :]
            else:
                k_all, v_all = k, v
            att = _drafter_attention(q, k_all, v_all, scale)
            att = att.transpose(0, 2, 1, 3).reshape(B, T, D)
            x = x + blk["o_proj"](att)
            m = self._rms(x, blk["norm2"])
            x = x + blk["down_proj"](nn.silu(blk["gate_proj"](m)) * blk["up_proj"](m))
        if kv_cache is not None:
            kv_cache.seen = end
        return self._rms(x, self.norm_out)


def _sample_next_mx(logits: mx.array, temp: float = 0.0, top_p: float = 1.0, top_k: int = 0) -> int:
    lg = logits.astype(mx.float32).reshape(-1)
    if temp <= 0.0:
        tok = mx.argmax(lg)
        mx.eval(tok)
        return int(tok.item())
    if top_k > 0 and top_k < lg.shape[0]:
        kth = mx.sort(mx.partition(-lg, top_k)[:top_k])[-1]
        lg = mx.where(lg >= -kth, lg, mx.array(-1e9, dtype=mx.float32))
    probs = mx.softmax(lg / temp, axis=-1)
    mx.eval(probs)
    p = np.array(probs, dtype=np.float64)
    p = p / p.sum()
    if 0.0 < top_p < 1.0:
        order = np.argsort(-p)
        cs = np.cumsum(p[order])
        keep = (cs - p[order]) <= top_p
        p_k = p[order[keep]]
        p_k /= p_k.sum()
        return int(np.random.choice(order[keep], p=p_k))
    return int(np.random.choice(len(p), p=p))


def load_qwen4(
    path_or_dir: str | Path,
    router_mode: str | None = None,
    ple_ram_mb: float = 0.0,
    kv_mode: str | None = None,
):
    from transformers import AutoTokenizer

    p = Path(path_or_dir)
    model = Qwen4MLXModel(
        p,
        router_mode=router_mode,
        ple_ram_mb=ple_ram_mb,
        kv_mode=kv_mode,
    )
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    return model, tok


class Qwen4PromptCache(CudaPromptCache):
    """In-memory exact-prefix snapshots using the shared match/store LRU."""

    def __init__(self, max_entries: int = 2, min_tokens: int = 256):
        super().__init__(max_entries=max_entries, min_tokens=min_tokens)


def stream_qwen4(
    model: Qwen4MLXModel,
    prompt_ids: list[int],
    *,
    max_tokens: int = 256,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    eos_ids: set[int] | None = None,
    drafter: Qwen4DrafterMLX | None = None,
    draft_steps: int = 3,
    prefill_chunk: int = 512,
    prompt_cache: Qwen4PromptCache | None = None,
    stats_out: dict[str, Any] | None = None,
) -> Iterator[list[int]]:
    eos = eos_ids or {model.config.eos_token_id}
    t0 = time.perf_counter()
    n = len(prompt_ids)
    max_seq = min(n + max_tokens + 64, max(2048, n + 1024))
    cache = model.make_cache(max_seq=max_seq)
    drafter = drafter if temp <= 0.0 and draft_steps > 0 else None
    d_kv = drafter.make_cache(max_seq=max_seq) if drafter is not None else None
    reused = 0
    if prompt_cache is not None and prompt_cache.max_entries > 0 and n - 1 >= max(1, prompt_cache.min_tokens):
        key = json.dumps((str(model.packed_dir), model._prefix_identity, model.active_router_mode,
                          model.kv_mode, drafter._prefix_identity if drafter is not None else None))
        hit = prompt_cache.match(prompt_ids, model_key=key)
        if hit is not None:
            tokens, snap = hit
            cache.restore_from_snapshot(snap["target"])
            if d_kv is not None:
                d_kv.restore_from_snapshot(snap["drafter"])
            reused = len(tokens)
        if reused < n - 1:
            model.prefill(prompt_ids[reused:-1], cache, chunk=prefill_chunk, drafter=drafter, d_kv=d_kv,
                          output_head=False)
            snap = {"target": cache.snapshot_cpu(), "drafter": d_kv.snapshot_cpu() if d_kv is not None else None}
            prompt_cache.store(prompt_ids[:-1], snap, model_key=key)
    logits, h_cur = model.prefill(prompt_ids[cache.seen_tokens:], cache, chunk=prefill_chunk,
                                  drafter=drafter, d_kv=d_kv)
    prompt_s = time.perf_counter() - t0
    if stats_out is not None:
        stats_out["prompt_cached_tokens"] = reused
    next_id = _sample_next_mx(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k)

    generated = 1
    yield [next_id]
    if next_id in eos or generated >= max_tokens:
        if stats_out is not None:
            stats_out.update({"prompt_s": prompt_s, "rounds_s": 0.0, "decode_tokens": 0})
        return

    t_dec = time.perf_counter()
    decode_tokens = 0
    verify_calls = 0

    while generated < max_tokens:
        k_d = min(draft_steps, max_tokens - generated) if drafter is not None else 0
        if k_d <= 0:
            step_np = np.array([[next_id]], dtype=np.int64)
            step_in = mx.array(step_np, dtype=mx.int32)
            logits, h_last = model(step_in, cache=cache, return_hidden=True, ids_np=step_np)
            if temp <= 0.0:
                tok_mx = mx.argmax(logits[0, -1])
                mx.eval(tok_mx, h_last)
                next_id = int(tok_mx.item())
            else:
                mx.eval(logits, h_last)
                next_id = _sample_next_mx(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k)
            h_cur = h_last[:, -1:, :]
            generated += 1
            decode_tokens += 1
            yield [next_id]
            if next_id in eos:
                break
        else:
            assert drafter is not None and d_kv is not None
            d_base = d_kv.seen
            draft_ids: list[int] = []
            h_d = h_cur
            t_d = next_id
            for _ in range(k_d):
                emb_d = model.embed.lookup_np(np.array([[t_d]], dtype=np.int64))
                h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
                lg_d = model.lm_head(h_d)
                tok_d = mx.argmax(lg_d[0, 0])
                mx.eval(tok_d, h_d)
                t_d = int(tok_d.item())
                draft_ids.append(t_d)

            start_pos = cache.seen_tokens
            verify_ids = [next_id] + draft_ids
            v_np = np.array([verify_ids], dtype=np.int64)
            v_in = mx.array(v_np, dtype=mx.int32)
            v_logits, v_h = model(v_in, cache=cache, return_hidden=True, ids_np=v_np, record_hist=True)
            v_toks = mx.argmax(v_logits[0], axis=-1)
            mx.eval(v_toks, v_h)
            v_tok_list = [int(x) for x in v_toks.tolist()]
            verify_calls += 1

            accepted: list[int] = []
            n_match = 0
            for j in range(k_d):
                tgt = v_tok_list[j]
                if tgt == draft_ids[j]:
                    accepted.append(tgt)
                    n_match += 1
                else:
                    accepted.append(tgt)
                    break
            else:
                if generated + len(accepted) < max_tokens:
                    accepted.append(v_tok_list[k_d])

            n_keep = n_match + 1
            if n_keep < len(verify_ids):
                cache.rollback_verify(n_keep, start_pos)
            else:
                cache.clear_verify_history()
            h_cur = v_h[:, n_keep - 1 : n_keep, :]

            d_kv.seen = d_base + 1
            if n_keep > 1:
                acc_emb = model.embed.lookup_np(np.array([verify_ids[1:n_keep]], dtype=np.int64))
                _ = drafter.step(acc_emb, v_h[:, : n_keep - 1, :], kv_cache=d_kv)

            emit = []
            hit_eos = False
            for tid in accepted:
                emit.append(tid)
                generated += 1
                decode_tokens += 1
                next_id = tid
                if tid in eos or generated >= max_tokens:
                    hit_eos = True
                    break
            yield emit
            if hit_eos:
                break

    rounds_s = time.perf_counter() - t_dec
    if stats_out is not None:
        stats_out.update({
            "prompt_s": prompt_s,
            "rounds_s": rounds_s,
            "decode_tokens": decode_tokens,
            "tokens_per_check": (decode_tokens / verify_calls) if verify_calls > 0 else 1.0,
        })
