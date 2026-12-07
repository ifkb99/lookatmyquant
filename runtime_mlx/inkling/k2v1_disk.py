"""NVMe-backed token-major Q8_0 store + 4,096-slot RAM LRU cache for 16-24 GB Macs (`k2v1_disk`).

Each global attention visit owns one unlinked POSIX `TemporaryFile` (auto-reclaimed by the OS even on crash)
storing token-major `q8_0` records (`2,176` bytes/token = `[2, 8, 128]` int8 + `[2, 8, 4]` fp16 scales).
Token-major packing turns every random LRU miss into ONE single `os.pread` (fits in a single 4 KB NVMe page)
and every prefill chunk/slab into ONE sequential `os.pwrite` / `os.pread`.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import os
import tempfile
from typing import Sequence

import mlx.core as mx
import numpy as np

N_KV_HEADS = 8
HEAD_DIM = 128
N_GROUPS = HEAD_DIM // 32  # 4
KV_I8_BYTES = 2 * N_KV_HEADS * HEAD_DIM          # 2,048 bytes/token
KV_SC_BYTES = 2 * N_KV_HEADS * N_GROUPS * 2      #   128 bytes/token
TOKEN_RECORD_BYTES = KV_I8_BYTES + KV_SC_BYTES   # 2,176 bytes/token

_SHARED_IO_POOL: ThreadPoolExecutor | None = None


def _io_pool() -> ThreadPoolExecutor:
    global _SHARED_IO_POOL
    if _SHARED_IO_POOL is None:
        _SHARED_IO_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="lamq_kv_nvme")
    return _SHARED_IO_POOL


def _pack_token_records(q8_i8_np: np.ndarray, q8_sc_np: np.ndarray) -> bytes:
    """Pack `[2, 8, T, 128]` int8 + `[2, 8, T, 4]` fp16 into contiguous `[T, 2176]` token-major bytes."""
    T = int(q8_i8_np.shape[2])
    i8_t = np.ascontiguousarray(q8_i8_np.transpose(2, 0, 1, 3), dtype=np.int8).reshape(T, KV_I8_BYTES)
    sc_t = np.ascontiguousarray(q8_sc_np.transpose(2, 0, 1, 3), dtype=np.float16).view(np.int8).reshape(T, KV_SC_BYTES)
    rec = np.empty((T, TOKEN_RECORD_BYTES), dtype=np.int8)
    rec[:, :KV_I8_BYTES] = i8_t
    rec[:, KV_I8_BYTES:] = sc_t
    return rec.tobytes()


def _unpack_token_records(raw: bytes, T: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack `[T * 2176]` bytes into contiguous `[2, 8, T, 128]` int8 and `[2, 8, T, 4]` fp16."""
    rec = np.frombuffer(raw, dtype=np.int8).reshape(T, TOKEN_RECORD_BYTES)
    i8 = np.ascontiguousarray(rec[:, :KV_I8_BYTES].reshape(T, 2, N_KV_HEADS, HEAD_DIM).transpose(1, 2, 0, 3))
    sc = np.ascontiguousarray(
        rec[:, KV_I8_BYTES:].view(np.float16).reshape(T, 2, N_KV_HEADS, N_GROUPS).transpose(1, 2, 0, 3)
    )
    return i8, sc


def _pread_all(fd: int, nbytes: int, offset: int) -> bytes:
    out = bytearray(nbytes)
    mv = memoryview(out)
    got = 0
    while got < nbytes:
        chunk = os.pread(fd, nbytes - got, offset + got)
        if not chunk:
            raise EOFError(f"short pread at offset {offset + got} (wanted {nbytes}, got {got})")
        mv[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(out)


def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    mv = memoryview(data)
    written = 0
    total = len(data)
    while written < total:
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise OSError(f"short pwrite at offset {offset + written}")
        written += n


def _pread_positions(fd: int, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read `M` scattered token positions from token-major NVMe file into `[2, 8, M, 128]` + `[2, 8, M, 4]`."""
    m = int(positions.shape[0])
    rec = np.empty((m, TOKEN_RECORD_BYTES), dtype=np.uint8)
    # Coalesce adjacent runs into single pread calls for extra NVMe speed
    order = np.argsort(positions, kind="mergesort")
    sorted_pos = positions[order]
    i = 0
    while i < m:
        run_start = int(sorted_pos[i])
        j = i + 1
        while j < m and int(sorted_pos[j]) == int(sorted_pos[j - 1]) + 1 and (j - i) < 64:
            j += 1
        run_len = j - i
        raw = _pread_all(fd, run_len * TOKEN_RECORD_BYTES, run_start * TOKEN_RECORD_BYTES)
        block = np.frombuffer(raw, dtype=np.uint8).reshape(run_len, TOKEN_RECORD_BYTES)
        rec[order[i:j]] = block
        i = j
    i8 = np.ascontiguousarray(
        rec[:, :KV_I8_BYTES].view(np.int8).reshape(m, 2, N_KV_HEADS, HEAD_DIM).transpose(1, 2, 0, 3)
    )
    sc = np.ascontiguousarray(
        rec[:, KV_I8_BYTES:].view(np.float16).reshape(m, 2, N_KV_HEADS, N_GROUPS).transpose(1, 2, 0, 3)
    )
    return i8, sc


class DiskQ8LRUSlot:
    """One global visit's NVMe `Q8_0` store + resident RAM `Q8_0` LRU cache (4,096 slots, 4 pinned sinks)."""

    def __init__(
        self,
        *,
        lru_slots: int = 4096,
        n_sinks: int = 4,
        recent_protect: int = 64,
        temp_dir: str | None = None,
    ):
        self.lru_slots = max(int(lru_slots), n_sinks + recent_protect + 16)
        self.n_sinks = int(n_sinks)
        self.recent_protect = int(recent_protect)
        self.temp_dir = temp_dir
        self._file = tempfile.TemporaryFile(dir=temp_dir)
        self._fd = self._file.fileno()
        self.disk_len: int = 0

        # Resident RAM LRU cache (`float16` scales + `int8` values, ~8.5 MiB per visit for 4,096 slots)
        self.lru_kv_np = np.zeros((2, N_KV_HEADS, self.lru_slots, HEAD_DIM), dtype=np.int8)
        self.lru_sc_np = np.zeros((2, N_KV_HEADS, self.lru_slots, N_GROUPS), dtype=np.float16)
        self.lru_pos_np = np.full((self.lru_slots,), -1, dtype=np.int32)
        self.lru_tick_np = np.zeros((self.lru_slots,), dtype=np.int64)
        self.pos_to_lru_np = np.full((256,), -1, dtype=np.int16)
        self.n_lru_used: int = 0
        self._tick: int = 1

        # MLX mirrors (materialized lazily when dirty)
        self._dirty: bool = True
        self._lru_kv_mx: mx.array | None = None
        self._lru_sc_mx: mx.array | None = None
        self._lru_pos_mx: mx.array | None = None
        self._pos_to_lru_mx: mx.array | None = None

        # Pending 2-layer-ahead async prefetch state
        self._pending_future: Future | None = None
        self._pending_slots: np.ndarray | None = None
        self._pending_positions: np.ndarray | None = None
        self.prefetch_hits: int = 0
        self.prefetch_misses: int = 0

    def close(self) -> None:
        self.cancel_pending()
        f = getattr(self, "_file", None)
        if f is not None:
            try:
                f.close()
            except Exception:
                pass
            self._file = None
            self._fd = -1

    def __del__(self) -> None:
        self.close()

    def disk_bytes(self) -> int:
        return int(self.disk_len) * TOKEN_RECORD_BYTES

    def ram_bytes(self) -> int:
        return (
            int(self.lru_kv_np.nbytes)
            + int(self.lru_sc_np.nbytes)
            + int(self.lru_pos_np.nbytes)
            + int(self.pos_to_lru_np.nbytes)
        )

    def _ensure_pos_map(self, need_len: int) -> None:
        if need_len <= self.pos_to_lru_np.shape[0]:
            return
        new_cap = max(need_len, self.pos_to_lru_np.shape[0] * 2)
        new_cap = ((new_cap + 255) // 256) * 256
        new_map = np.full((new_cap,), -1, dtype=np.int16)
        new_map[: self.pos_to_lru_np.shape[0]] = self.pos_to_lru_np
        self.pos_to_lru_np = new_map
        self._dirty = True

    def _alloc_slots(self, count: int, *, cur_len: int) -> np.ndarray:
        """Allocate `count` unpinned LRU slots (`>= n_sinks`), preferring free slots then oldest ticks."""
        if count <= 0:
            return np.empty((0,), dtype=np.int32)
        # First take any unused slots
        free_slots = np.nonzero(self.lru_pos_np < 0)[0]
        free_slots = free_slots[free_slots >= self.n_sinks]
        chosen: list[np.ndarray] = []
        if free_slots.size > 0:
            take = min(count, free_slots.size)
            chosen.append(free_slots[:take].astype(np.int32))
            count -= take
        if count > 0:
            # Evict oldest unpinned slots (protecting sinks 0..n_sinks-1 and recent window when possible)
            recent_lo = max(self.n_sinks, cur_len - self.recent_protect)
            cand_mask = np.ones((self.lru_slots,), dtype=bool)
            cand_mask[: self.n_sinks] = False
            if chosen:
                cand_mask[chosen[0]] = False
            # Prefer not evicting recent tokens
            pref_mask = cand_mask & ((self.lru_pos_np < recent_lo) | (self.lru_pos_np < 0))
            cands = np.nonzero(pref_mask)[0]
            if cands.size < count:
                cands = np.nonzero(cand_mask)[0]
            ticks = self.lru_tick_np[cands]
            if cands.size > count:
                part = np.argpartition(ticks, count - 1)[:count]
                ev = cands[part].astype(np.int32)
            else:
                ev = cands[:count].astype(np.int32)
            # Clear old mappings for evicted slots
            old_pos = self.lru_pos_np[ev]
            valid_old = old_pos >= 0
            if np.any(valid_old):
                self.pos_to_lru_np[old_pos[valid_old]] = -1
            chosen.append(ev)
        return np.concatenate(chosen) if len(chosen) > 1 else chosen[0]

    def append_chunk(self, cur: int, q8_i8: mx.array, q8_sc: mx.array, *, commit: bool = True) -> None:
        """Persist `[2, 8, T, 128]` int8 + `[2, 8, T, 4]` fp16 to NVMe and insert sinks/tail into RAM LRU."""
        self.finish_prefetch()
        i8_np = np.asarray(q8_i8, dtype=np.int8)
        sc_np = np.asarray(q8_sc, dtype=np.float16)
        T = int(i8_np.shape[2])
        need = cur + T
        self._ensure_pos_map(need)

        # Write full chunk sequentially to NVMe
        raw = _pack_token_records(i8_np, sc_np)
        _pwrite_all(self._fd, raw, cur * TOKEN_RECORD_BYTES)
        if commit:
            self.disk_len = max(self.disk_len, need)

        # Insert into RAM LRU:
        # 1) Always pin sinks [0, n_sinks) into slots [0, n_sinks)
        # 2) For remaining tokens in this chunk, keep the newest min(T, lru_slots - n_sinks) in LRU
        self._tick += 1
        sink_end = min(self.n_sinks, need)
        for p in range(cur, sink_end):
            off = p - cur
            self.lru_kv_np[:, :, p, :] = i8_np[:, :, off, :]
            self.lru_sc_np[:, :, p, :] = sc_np[:, :, off, :]
            self.lru_pos_np[p] = p
            self.lru_tick_np[p] = self._tick
            self.pos_to_lru_np[p] = p
            self.n_lru_used = max(self.n_lru_used, p + 1)

        rem_start = max(cur, self.n_sinks)
        rem_n = need - rem_start
        if rem_n > 0:
            max_keep = self.lru_slots - self.n_sinks
            if rem_n > max_keep:
                rem_start = need - max_keep
                rem_n = max_keep
            positions = np.arange(rem_start, need, dtype=np.int32)
            # Reuse existing slot if position is already resident (e.g. shared_loop_kv / spec rewrite)
            existing = self.pos_to_lru_np[positions]
            hit_m = existing >= 0
            if np.any(hit_m):
                hit_pos = positions[hit_m]
                hit_slots = existing[hit_m].astype(np.int32)
                offs = hit_pos - cur
                self.lru_kv_np[:, :, hit_slots, :] = i8_np[:, :, offs, :]
                self.lru_sc_np[:, :, hit_slots, :] = sc_np[:, :, offs, :]
                self.lru_tick_np[hit_slots] = self._tick
            miss_pos = positions[~hit_m]
            if miss_pos.size > 0:
                new_slots = self._alloc_slots(int(miss_pos.size), cur_len=need)
                offs = miss_pos - cur
                self.lru_kv_np[:, :, new_slots, :] = i8_np[:, :, offs, :]
                self.lru_sc_np[:, :, new_slots, :] = sc_np[:, :, offs, :]
                self.lru_pos_np[new_slots] = miss_pos
                self.lru_tick_np[new_slots] = self._tick
                self.pos_to_lru_np[miss_pos] = new_slots.astype(np.int16)
                self.n_lru_used = max(self.n_lru_used, int(np.max(new_slots)) + 1)
        self._dirty = True

    def read_slab_mx(self, start: int, length: int) -> tuple[mx.array, mx.array]:
        """Sequentially stream `[start, start + length)` from NVMe into MLX `q8_0` arrays for exact prefill."""
        raw = _pread_all(self._fd, length * TOKEN_RECORD_BYTES, start * TOKEN_RECORD_BYTES)
        i8, sc = _unpack_token_records(raw, length)
        return mx.array(i8), mx.array(sc)

    def start_prefetch(self, cand_positions: np.ndarray, *, cur_len: int) -> None:
        """Schedule async NVMe `pread` for any candidate positions missing from the RAM LRU cache."""
        self.finish_prefetch()
        if cand_positions.size == 0 or cur_len <= self.lru_slots:
            return
        pos = np.asarray(cand_positions, dtype=np.int32).reshape(-1)
        pos = pos[(pos >= 0) & (pos < cur_len)]
        if pos.size == 0:
            return
        self._tick += 1
        existing = self.pos_to_lru_np[pos]
        hits = existing >= 0
        if np.any(hits):
            self.lru_tick_np[existing[hits]] = self._tick
            self.prefetch_hits += int(np.sum(hits))
        misses = np.unique(pos[~hits])
        if misses.size == 0:
            return
        max_fetch = self.lru_slots - self.n_sinks - self.recent_protect
        if misses.size > max_fetch:
            misses = misses[: max(1, max_fetch)]
        self.prefetch_misses += int(misses.size)
        dst_slots = self._alloc_slots(int(misses.size), cur_len=cur_len)
        self._pending_slots = dst_slots
        self._pending_positions = misses
        self._pending_future = _io_pool().submit(_pread_positions, self._fd, misses)

    def finish_prefetch(self) -> None:
        """Wait for any in-flight NVMe prefetch and commit fetched rows into the RAM LRU cache."""
        fut = self._pending_future
        if fut is None:
            return
        slots = self._pending_slots
        positions = self._pending_positions
        self._pending_future = None
        self._pending_slots = None
        self._pending_positions = None
        i8, sc = fut.result()
        assert slots is not None and positions is not None
        self.lru_kv_np[:, :, slots, :] = i8
        self.lru_sc_np[:, :, slots, :] = sc
        self.lru_pos_np[slots] = positions
        self.lru_tick_np[slots] = self._tick
        self.pos_to_lru_np[positions] = slots.astype(np.int16)
        self.n_lru_used = max(self.n_lru_used, int(np.max(slots)) + 1)
        self._dirty = True

    def cancel_pending(self) -> None:
        fut = self._pending_future
        if fut is not None:
            try:
                fut.result()
            except Exception:
                pass
            self._pending_future = None
            self._pending_slots = None
            self._pending_positions = None

    def get_mlx_lru(self) -> tuple[mx.array, mx.array, mx.array, mx.array, int]:
        """Ensure pending prefetch has landed and return MLX views `(lru_kv, lru_sc, lru_pos, pos_to_lru, n_lru)`."""
        self.finish_prefetch()
        if self._dirty or self._lru_kv_mx is None:
            self._lru_kv_mx = mx.array(self.lru_kv_np)
            self._lru_sc_mx = mx.array(self.lru_sc_np)
            self._lru_pos_mx = mx.array(self.lru_pos_np)
            self._pos_to_lru_mx = mx.array(self.pos_to_lru_np)
            self._dirty = False
        assert self._lru_kv_mx is not None and self._lru_sc_mx is not None
        assert self._lru_pos_mx is not None and self._pos_to_lru_mx is not None
        return self._lru_kv_mx, self._lru_sc_mx, self._lru_pos_mx, self._pos_to_lru_mx, self.n_lru_used

    def rollback(self, new_len: int) -> None:
        """Invalidate any positions `>= new_len` after linear speculative rollback."""
        self.cancel_pending()
        self.disk_len = min(self.disk_len, new_len)
        stale = self.lru_pos_np >= new_len
        if np.any(stale):
            old_pos = self.lru_pos_np[stale]
            self.pos_to_lru_np[old_pos] = -1
            self.lru_pos_np[stale] = -1
            self.lru_tick_np[stale] = 0
            self._dirty = True

    def commit_tree(self, base: int, accepted_path: Sequence[int], block_len: int) -> None:
        """Compact accepted speculative tree nodes `[base + accepted_path]` into `[base : base + k]`."""
        self.cancel_pending()
        k_accept = len(accepted_path)
        if list(accepted_path) == list(range(k_accept)):
            self.rollback(base + k_accept)
            return
        src_pos = np.array([base + int(p) for p in accepted_path], dtype=np.int32)
        i8, sc = _pread_positions(self._fd, src_pos)
        self.rollback(base)
        self.append_chunk(base, mx.array(i8), mx.array(sc), commit=True)

    def clone(self) -> "DiskQ8LRUSlot":
        """Independent copy of this NVMe store + RAM LRU state (for prompt cache snapshots)."""
        self.finish_prefetch()
        new = DiskQ8LRUSlot(
            lru_slots=self.lru_slots,
            n_sinks=self.n_sinks,
            recent_protect=self.recent_protect,
            temp_dir=self.temp_dir,
        )
        # Copy NVMe file in 16 MiB chunks
        total = self.disk_len * TOKEN_RECORD_BYTES
        off = 0
        chunk_bytes = 16 * 1024 * 1024
        while off < total:
            n = min(chunk_bytes, total - off)
            _pwrite_all(new._fd, _pread_all(self._fd, n, off), off)
            off += n
        new.disk_len = self.disk_len
        new.lru_kv_np = self.lru_kv_np.copy()
        new.lru_sc_np = self.lru_sc_np.copy()
        new.lru_pos_np = self.lru_pos_np.copy()
        new.lru_tick_np = self.lru_tick_np.copy()
        new.pos_to_lru_np = self.pos_to_lru_np.copy()
        new.n_lru_used = self.n_lru_used
        new._tick = self._tick
        new._dirty = True
        return new
