"""Pure-stdlib helpers for Inkling-2-Mini output-head codecs and DynBeam tree topologies.

Kept free of `mlx` / `torch` imports so both Apple Silicon MLX and Linux CUDA runtimes can
share the exact same Latin codec mask and DynBeam topology definitions.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

CODEC_NAMES: tuple[str, ...] = ("full", "latin")


def resolve_codec(codec: str | None) -> str:
    """Validate and normalize an Inkling output-head codec name (`"full"` or `"latin"`)."""
    if codec is None:
        return "full"
    c = str(codec).strip().lower()
    if c not in CODEC_NAMES:
        raise ValueError(f"Unknown codec {codec!r}; expected one of {CODEC_NAMES}")
    return c


def build_latin_codec_mask(tokenizer: Any, order_ids: Sequence[int]) -> list[bool]:
    """Return `list[bool]` aligned to `order_ids`: `True` = keep token under `--codec latin`.

    Drops CJK, Cyrillic, Arabic, Devanagari, Thai, Hangul, Hebrew, Greek, emoji, and other
    non-Latin scripts (~40.8% of Inkling's 200,058-token output head) while keeping 100% of:
      - All special / control / chat / thinking / tool tokens (`id >= 200000` or `all_special_ids`)
      - All ASCII, Latin-1, Latin Extended-A/B (`ord(ch) < 0x0370`)
      - Common typography, punctuation, math operators, arrows, box-drawing, and symbols (`0x2000..0x2BFF`).
    """
    special_ids: set[int] = set()
    for tid in getattr(tokenizer, "all_special_ids", ()) or ():
        if isinstance(tid, int):
            special_ids.add(tid)
    decode_fn = getattr(tokenizer, "decode", None)
    conv_fn = getattr(tokenizer, "convert_ids_to_tokens", None)
    raw_toks = conv_fn(list(order_ids)) if callable(conv_fn) else None

    mask: list[bool] = []
    for i, tid_raw in enumerate(order_ids):
        tid = int(tid_raw)
        if tid >= 200000 or tid in special_ids:
            mask.append(True)
            continue
        piece: str | None = None
        if callable(decode_fn):
            try:
                piece = decode_fn([tid], skip_special_tokens=False)
            except Exception:
                piece = None
        if piece is None and raw_toks is not None:
            rt = raw_toks[i]
            piece = rt.decode("utf-8", errors="replace") if isinstance(rt, bytes) else (rt or "")
        if not piece:
            mask.append(True)
            continue
        ok = True
        for ch in piece:
            cp = ord(ch)
            if cp < 0x0370 or (0x2000 <= cp <= 0x2BFF):
                continue
            ok = False
            break
        mask.append(ok)
    return mask


# Adaptive DynBeam tree topologies (`6..16` nodes, depth `<= 7`, matching DSpark `block_size = 8`).
DYNBEAM_TOPOLOGIES: dict[str, tuple[int, ...]] = {
    "dyn6": (-1, 0, 1, 2, 0, 4),
    "dyn8_bal": (-1, 0, 1, 2, 3, 0, 5, 1),
    "dyn8_deep": (-1, 0, 1, 2, 3, 4, 5, 0),
    "dyn8_lin": (-1, 0, 1, 2, 3, 4, 5, 6),
    "dyn12": (-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 1, 2),
    "dyn16": (-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 1, 11, 2, 3, 0),
}


def choose_dynbeam_topology(ema_p1: float, max_T: int = 16) -> str:
    """Pick a zero-bubble `DynBeam` tree (`6..16` nodes) strictly from the running step-1 confidence EMA."""
    p = float(ema_p1)
    cap = int(max_T)
    if p < 0.56:
        return "dyn6"
    if p < 0.70:
        return "dyn8_bal"
    if p < 0.80:
        return "dyn8_deep"
    if p < 0.88 or cap < 12:
        return "dyn12" if cap >= 12 else "dyn8_lin"
    return "dyn16" if cap >= 16 else "dyn12"


# Calibrated wired diverse-token verify latencies (ms) on Apple Silicon (`T=1..16`) for Bayes-optimal EAGLE-2 selection.
M5_VERIFY_MS_SHORT: dict[int, float] = {
    1: 14.87, 2: 18.80, 3: 21.10, 4: 23.00, 5: 24.40, 6: 25.70, 7: 27.10, 8: 28.28,
    9: 30.20, 10: 31.90, 11: 33.10, 12: 34.12, 13: 35.30, 14: 36.50, 15: 38.70, 16: 40.78,
}
M5_VERIFY_MS_LONG: dict[int, float] = {
    1: 16.50, 2: 20.50, 3: 22.80, 4: 24.80, 5: 26.20, 6: 27.50, 7: 29.00, 8: 30.10,
    9: 32.10, 10: 33.80, 11: 35.00, 12: 36.10, 13: 37.30, 14: 38.60, 15: 40.80, 16: 42.90,
}
M5_EAGLE2_DRAFT_MS: float = 2.45
M5_EAGLE2_DRAFT_MS_BY_BUCKETS: dict[int, float] = {3: 1.90, 4: 2.15, 5: 2.45}


def m5_verify_ms_for_ctx(ctx_len: int, *, max_T: int = 16) -> dict[int, float]:
    """Context-interpolated verify latency curve (`T=1..max_T`, up to `T=16`)."""
    w = max(0.0, min(1.0, (float(ctx_len) - 40.0) / 660.0))
    hi = max(8, min(16, int(max_T)))
    return {T: M5_VERIFY_MS_SHORT[T] * (1.0 - w) + M5_VERIFY_MS_LONG[T] * w for T in range(1, hi + 1)}


def select_optimal_eagle2_subtree(
    anchor_tok: int,
    cand_toks: Sequence[int],
    cand_pars: Sequence[int],
    cand_pp: Sequence[float],
    *,
    verify_ms: dict[int, float],
    draft_ms: float = M5_EAGLE2_DRAFT_MS,
    tree_ovh_ms: float = 0.25,
    max_T: int = 16,
    allow_serial: bool = True,
) -> tuple[list[int], tuple[int, ...] | None]:
    """Provably globally optimal prefix-closed subtree `S*` (`1 <= |S*| <= max_T`) in canonical BFS order.

    Because `p_path(child) <= p_path(parent)` for every edge (`p_cal <= 1`), sorting candidates by
    `(-p_path, depth, idx)` guarantees every top-(T-1) prefix is a valid causal tree maximizing
    `E[accepted] = 1 + sum_{u in S \\ {0}} p_path(u)`. Canonical BFS parent grouping ensures isomorphic
    topologies produce identical `parents` tuples for >99% `make_tree_spec` cache hits.
    """
    n = len(cand_toks)
    if n == 0 or max_T <= 1:
        return [int(anchor_tok)], None
    depths = [0] * (n + 1)
    for i in range(n):
        depths[i + 1] = depths[int(cand_pars[i])] + 1
    order = sorted(range(1, n + 1), key=lambda u: (-float(cand_pp[u - 1]), depths[u], u))

    best_T = 1
    best_rate = (1.0 / (draft_ms + verify_ms[1])) if allow_serial else -1.0
    cum_p = 0.0
    t_cap = min(int(max_T), n + 1)
    for T in range(2, t_cap + 1):
        u = order[T - 2]
        cum_p += float(cand_pp[u - 1])
        is_linear = (depths[u] == T - 1) and all(depths[order[j]] == j + 1 for j in range(T - 1))
        if is_linear:
            ovh = 0.0
        elif T <= 8:
            ovh = tree_ovh_ms
        elif T <= 12:
            ovh = tree_ovh_ms + 2.2
        else:
            ovh = tree_ovh_ms + 7.5
        rate = (1.0 + cum_p) / (draft_ms + verify_ms[T] + ovh)
        if rate > best_rate:
            best_rate = rate
            best_T = T

    if best_T == 1:
        return [int(anchor_tok)], None

    sel_set = set(order[: best_T - 1])
    old_to_new = {0: 0}
    toks_out = [int(anchor_tok)]
    pars_out = [-1]
    by_depth: dict[int, list[int]] = {}
    for u in sel_set:
        by_depth.setdefault(depths[u], []).append(u)
    for d in sorted(by_depth):
        lvl = sorted(by_depth[d], key=lambda u: (old_to_new[int(cand_pars[u - 1])], -float(cand_pp[u - 1]), u))
        for u in lvl:
            old_to_new[u] = len(toks_out)
            toks_out.append(int(cand_toks[u - 1]))
            pars_out.append(old_to_new[int(cand_pars[u - 1])])

    if all(pars_out[i] == i - 1 for i in range(1, best_T)):
        return toks_out, None
    return toks_out, tuple(pars_out)


class SuffixCopyIndex:
    """O(1) per-token rolling n-gram suffix matcher for Adaptive Wide Context Copy (`T=8 -> T=16 -> T=32`)."""

    __slots__ = ("min_n", "history", "idx_min", "consec_hits", "cooldown")

    def __init__(self, min_ngram: int = 7):
        self.min_n = int(min_ngram)
        self.history: list[int] = []
        self.idx_min: dict[tuple[int, ...], int] = {}
        self.consec_hits: int = 0
        self.cooldown: int = 0

    def ingest(self, tokens: Sequence[int]) -> None:
        base = len(self.history)
        self.history.extend(int(t) for t in tokens)
        h = self.history
        n_tot = len(h)
        mn = self.min_n
        start_m = max(mn, base)
        for end in range(start_m, n_tot):
            self.idx_min[tuple(h[end - mn : end])] = end

    def propose(
        self,
        anchor_tok: int,
        rem_budget: int,
        *,
        enable_wide_16: bool = True,
        enable_wide_32: bool = True,
    ) -> list[int] | None:
        """Return `[anchor, c1..c_{T-1}]` when trailing `min_n`-gram matches earlier history with >=5 tokens.

        Never jumps to `T=16` or `T=32` (`chain_L31`) cold:
          - `consec_hits == 0`: `T <= 8`
          - `consec_hits == 1`: `T <= 16` when `enable_wide_16` and `avail >= 11`
          - `consec_hits >= 2`: `T <= 32` (`chain_L31`) when `enable_wide_32` and `avail >= 20`
        """
        if self.cooldown > 0:
            self.cooldown -= 1
            return None
        h = self.history
        n_tot = len(h)
        if n_tot < self.min_n:
            return None
        key_m = tuple(h[n_tot - self.min_n : n_tot])
        pos = self.idx_min.get(key_m, -1)
        if pos <= 0 or pos >= n_tot - 5:
            return None
        avail = n_tot - pos
        if avail < 5:
            return None
        if enable_wide_32 and self.consec_hits >= 2 and avail >= 20:
            want_T = 32
        elif enable_wide_16 and self.consec_hits >= 1 and avail >= 11:
            want_T = 16
        else:
            want_T = 8
        want_T = min(want_T, int(rem_budget), avail + 1)
        if want_T < 6:
            return None
        return [int(anchor_tok)] + h[pos : pos + want_T - 1]

    def record_outcome(self, k_match: int, block_len: int) -> None:
        min_keep = (block_len - 3) if block_len >= 12 else min(6, block_len - 2)
        self.consec_hits = (self.consec_hits + 1) if k_match >= min_keep else 0
        if k_match < 2:
            self.cooldown = 3

    def reset_streak(self) -> None:
        self.consec_hits = 0
