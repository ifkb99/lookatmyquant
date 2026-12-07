"""Grouped KV storage and bounded Qwen4 sparse attention."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import triton_kernels

# Tuple positions are persisted as integer mode IDs in safetensors snapshots.
KV_MODES = ("bf16", "q8_0", "q4_0", "host_q8")


def quantize_kv(x: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode independent 32-channel blocks; q4 stores the even channel in the low nibble."""
    if mode not in ("q8_0", "q4_0", "host_q8"):
        raise ValueError(f"expected a quantized KV mode, got {mode!r}")
    blocks = x.float().unflatten(-1, (-1, 32))
    limit = 7 if mode == "q4_0" else 127
    scale = blocks.abs().amax(dim=-1).clamp_min_(1e-8).div_(limit)
    q = (blocks / scale.unsqueeze(-1)).round_().clamp_(-limit, limit).flatten(-2)
    if mode == "q4_0":
        q = q.add_(8).to(torch.uint8)
        q = q[..., ::2] | (q[..., 1::2] << 4)
    else:
        q = q.to(torch.int8)
    return q, scale.half()


def _dequantize(x, scales, mode_id):
    if mode_id == 2:
        x = torch.stack((x & 15, x >> 4), dim=-1).flatten(-2).to(torch.int8) - 8
    return (x.float().unflatten(-1, (-1, 32)) * scales.unsqueeze(-1)).flatten(-2)


def select_qsa_groups(iq, compressed, pos_t, budget, gs):
    """Return [B,T,min(budget//gs,G)] int32 IDs, ranking only each query's completed groups.

    Ties select the earlier group, independent of the chunk length or unused graph capacity.
    Ineligible padding IDs are always outside the query's completed prefix.
    """
    if (iq.is_cuda and triton_kernels.HAS_TRITON and iq.dtype in triton_kernels._QSA_FLOAT_DTYPES
            and compressed.dtype in triton_kernels._QSA_FLOAT_DTYPES):
        return triton_kernels.qsa_score_groups_fwd(iq, compressed, pos_t, budget, gs)
    batch, length, heads, dim = iq.shape
    groups = compressed.shape[1]
    keep = min(budget // gs, groups)
    result = torch.empty((batch, length, keep), device=iq.device, dtype=torch.int32)
    if not keep:
        return result
    # Bound both the projected indexer keys and per-head logits. In particular, avoid
    # broadcasting a [T,H,G] matmul or converting the entire compressed cache to FP32.
    tile_elements = 1 << 20
    for b in range(batch):
        for t in range(0, length, 64):
            query = iq[b, t:t + 64]
            completed = (pos_t[t:t + 64, None] + 1) // gs
            tq = query.shape[0]
            group_tile = min(groups, max(1, tile_elements // max(dim, tq)))
            head_tile = min(heads, max(1, tile_elements // (tq * max(group_tile, dim))))
            best = None
            for g in range(0, groups, group_tile):
                keys = compressed[b, g:g + group_tile].float().T
                ids = torch.arange(g, g + keys.shape[1], device=iq.device)
                scores = torch.zeros((tq, keys.shape[1]), device=iq.device, dtype=torch.float32)
                for h in range(0, heads, head_tile):
                    part = query[:, h:h + head_tile].float()
                    dots = (part.flatten(0, 1) @ keys).view(tq, part.shape[1], -1)
                    scores.add_(dots.relu_().sum(dim=1))
                scores.masked_fill_(ids >= completed, -torch.inf)
                # Lexicographic (nonnegative float score, -group ID). Packing the exact
                # FP32 bits preserves even a one-ULP difference and gives topk unique keys.
                rank = scores.view(torch.int32).long().mul_(groups).add_(groups - 1 - ids)
                if best is not None:
                    rank = torch.cat((best, rank), dim=-1)
                best = rank.topk(min(keep, rank.shape[-1]), dim=-1).values
            result[b, t:t + tq] = groups - 1 - best.remainder(groups)
    return result


def _gather_kv(buf, scales, batch_ids, tokens, mode_id):
    values = buf.transpose(1, 2)[batch_ids, tokens]
    if mode_id:
        values = _dequantize(values, scales.transpose(1, 2)[batch_ids, tokens], mode_id)
    return values.float().transpose(2, 3)


def qsa_attention_torch(q, k_buf, v_buf, k_scale, v_scale, top_g, pos_t, scale, gs,
                        kv_mode_id, *, tail_base=None, valid_groups=None):
    """Gather at most eight queries' selected groups at once; return [B,H,T,D]."""
    batch, heads, length, dim = q.shape
    kv_heads = k_buf.shape[1]
    b = torch.arange(batch, device=q.device)[:, None, None]
    offsets = torch.arange(gs, device=q.device)
    out = torch.empty_like(q)
    for t in range(0, length, 8):
        tile = slice(t, t + 8)
        positions = pos_t[tile]
        completed = (positions + 1) // gs
        groups = top_g[:, tile].long()
        valid = (groups >= 0) & (groups < completed[:, None]) if valid_groups is None else valid_groups[:, tile]
        base = (completed * gs).expand(batch, -1) if tail_base is None else tail_base[:, tile]
        tokens = torch.cat(((groups[..., None] * gs + offsets).flatten(-2), base[..., None] + offsets), dim=-1)
        tail_valid = offsets < ((positions + 1) % gs)[:, None]
        mask = torch.cat((valid.repeat_interleave(gs, -1), tail_valid.expand(batch, -1, -1)), dim=-1)
        # Padding must not even read stale/future KV: zero times a stale NaN is still NaN.
        first_valid = tokens.gather(-1, mask.int().argmax(dim=-1, keepdim=True))
        tokens = torch.where(mask, tokens, first_valid)
        queries = q[:, :, tile].transpose(1, 2).reshape(batch, -1, kv_heads, heads // kv_heads, dim)
        scores = queries.float() @ _gather_kv(k_buf, k_scale, b, tokens, kv_mode_id).transpose(-1, -2)
        scores.mul_(scale)
        probs = scores.masked_fill_(~mask[:, :, None, None], -torch.inf).softmax(dim=-1)
        attended = probs @ _gather_kv(v_buf, v_scale, b, tokens, kv_mode_id)
        out[:, :, tile] = attended.flatten(2, 3).transpose(1, 2)
    return out


def _attention_kernel(q, k, v, ks, vs, groups, pos, scale, gs, mode_id, **kwargs):
    if q.is_cuda and triton_kernels.HAS_TRITON:
        return triton_kernels.qsa_sparse_attn_fwd(
            q, k, v, k if ks is None else ks, v if vs is None else vs,
            groups, pos, scale, gs, mode_id, **kwargs,
        )
    return qsa_attention_torch(q, k, v, ks, vs, groups, pos, scale, gs, mode_id, **kwargs)


def _dense_attention(q, k, v, ks, vs, pos, gs, mode_id, *, dynamic=False, **ring):
    """Causal dense attention over the small, eligible prefix."""
    batch, heads, length, dim = q.shape
    scale = dim ** -0.5
    key_count = k.shape[2]
    split_decode = q.dtype in triton_kernels._QSA_FLOAT_DTYPES and triton_kernels._qsa_split_decode(length, key_count, dense=True)
    if q.is_cuda and triton_kernels.HAS_TRITON and (mode_id or split_decode):
        return triton_kernels.qwen4_dense_quant_attn_fwd(q, k, v, ks, vs, pos, scale, mode_id, **ring)
    output_dtype = q.dtype
    if mode_id:
        q = q.float()
        k = _dequantize(k, ks, mode_id)
        v = _dequantize(v, vs, mode_id)
    elif not q.is_cuda:
        q, k, v = q.float(), k.float(), v.float()
    causal = not dynamic and length == key_count and length > 1
    mask = None
    if dynamic or (length > 1 and not causal):
        mask = torch.arange(key_count, device=q.device) <= pos[:, None]
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, is_causal=causal, scale=scale, enable_gqa=(heads != k.shape[1]),
    ).to(output_dtype)


def _host_group_tiles(groups, positions, gs, limit, start=0):
    """Split disjoint selections before staging any KV; overlapping selections share one copy."""
    completed, tail = np.divmod(positions + 1, gs)
    valid = (groups >= 0) & (groups < completed[:, None])
    union = np.unique(np.concatenate((groups[valid], completed[tail > 0])))
    if len(union) > limit:
        mid = len(groups) // 2
        yield from _host_group_tiles(groups[:mid], positions[:mid], gs, limit, start)
        yield from _host_group_tiles(groups[mid:], positions[mid:], gs, limit, start + mid)
        return
    remapped = np.where(valid, np.searchsorted(union, groups), 0).astype(np.int32)
    tail_base = np.where(tail > 0, np.searchsorted(union, completed) * gs, 0).astype(np.int32)
    tokens = torch.from_numpy((union[:, None] * gs + np.arange(gs)).ravel())
    yield slice(start, start + len(groups)), tokens, remapped, tail_base, valid


class HostKVStaging:
    """One reusable device byte buffer for all host-KV layers, plus a pinned gather workspace."""

    max_bytes = 8 << 20

    def __init__(self, device):
        self.device = device
        self.buffer = self.host = self.copied = None

    def _stage(self, buffers, b, n, tokens=None):
        _, heads, _, dim = buffers[0].shape
        count = heads * n * dim
        sizes = (count, count, count // 16, count // 16)
        size = sum(sizes)
        if self.buffer is None or self.buffer.numel() < size:
            self.buffer = torch.empty(size, dtype=torch.uint8, device=self.device)
        workspace = self.buffer
        if self.device.type == "cuda":
            # H2D is asynchronous. Wait for the last transfer before overwriting its pinned source.
            if self.copied is not None:
                self.copied.synchronize()
            if self.host is None or self.host.numel() < size:
                self.host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
            workspace = self.host

        def views(storage):
            parts = storage[:size].split(sizes)
            return tuple(part.view(buf.dtype).view(1, heads, n, buf.shape[-1])
                         for part, buf in zip(parts, buffers))

        staged = views(workspace)
        for dest, buf in zip(staged, buffers):
            if tokens is None:
                dest.copy_(buf[b:b + 1, :, :n])
            else:
                torch.index_select(buf[b:b + 1], 2, tokens, out=dest)
        if self.device.type == "cuda":
            self.buffer[:size].copy_(workspace[:size], non_blocking=True)
            if self.copied is None:
                self.copied = torch.cuda.Event()
            self.copied.record(torch.cuda.current_stream(self.device))
            staged = views(self.buffer)
        return staged

    def dense(self, q, buffers, pos, gs, end):
        out = torch.empty_like(q)
        for b in range(q.shape[0]):
            stage = self._stage(buffers, b, end)
            out[b:b + 1] = _dense_attention(q[b:b + 1], *stage, pos, gs, 1)
        return out

    def sparse(self, q, buffers, top_g, pos, gs):
        batch, _, length, dim = q.shape
        heads = buffers[0].shape[1]
        bytes_per_group = 2 * heads * (dim + dim // 16) * gs
        limit = max(top_g.shape[-1] + 1, self.max_bytes // bytes_per_group)
        out = torch.empty_like(q)
        positions = pos.cpu().numpy()
        for b in range(batch):
            for t in range(0, length, 32):
                groups = top_g[b, t:t + 32].cpu().numpy()
                for tile, tokens, remapped, tail, valid in _host_group_tiles(
                    groups, positions[t:t + 32], gs, limit, start=t,
                ):
                    stage = self._stage(buffers, b, tokens.numel(), tokens)
                    mapped, base, mask = (torch.from_numpy(a).unsqueeze(0).to(self.device)
                                          for a in (remapped, tail, valid))
                    out[b:b + 1, :, tile] = _attention_kernel(
                        q[b:b + 1, :, tile], *stage, mapped, pos[tile], dim ** -0.5, gs, 1,
                        tail_base=base, valid_groups=mask,
                    )
        return out


def attend(q, iq, compressed, buffers, pos, budget, gs, mode_id, host, *, end, dynamic, sparse,
           ring=None, ring_min_pos=None):
    """Dispatch by actual context length in eager mode, or by the captured graph's budget class."""
    k, v, ks, vs = buffers
    ring_args = {}
    if ring is not None:
        rk, rv, rks, rvs = ring
        # A static chunk has already written all its tokens, including any sparse suffix.
        # Both parts of a split must use the same lower bound.
        ring_args = dict(k_ring=rk, v_ring=rv, ks_ring=rks, vs_ring=rvs,
                         ring_cap=rk.shape[2], ring_min_pos=ring_min_pos)
    length = q.shape[2]
    if dynamic:
        dense_len = 0 if sparse else length
        dense_end = min(k.shape[2], budget)
    else:
        dense_len = max(0, min(length, budget - (end - length)))
        dense_end = end - length + dense_len
    pieces = []
    if dense_len:
        dense_q, dense_pos = q[:, :, :dense_len], pos[:dense_len]
        if host is not None:
            pieces.append(host.dense(dense_q, buffers, dense_pos, gs, dense_end))
        else:
            prefix = tuple(buf[:, :, :dense_end] if buf is not None else None for buf in buffers)
            pieces.append(_dense_attention(dense_q, *prefix, dense_pos, gs, mode_id,
                                           dynamic=dynamic, **ring_args))
    if dense_len < length:
        sparse_q, sparse_pos = q[:, :, dense_len:], pos[dense_len:]
        groups = select_qsa_groups(iq[:, dense_len:], compressed, sparse_pos, budget, gs)
        if host is not None:
            pieces.append(host.sparse(sparse_q, buffers, groups, sparse_pos, gs))
        else:
            pieces.append(_attention_kernel(sparse_q, k, v, ks, vs, groups, sparse_pos,
                                            q.shape[-1] ** -0.5, gs, mode_id, **ring_args))
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=2)
