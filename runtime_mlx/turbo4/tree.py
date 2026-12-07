"""Static Speculative Tree Topology Compiler for 4-Bit Hybrid GatedDeltaNet + FullAttn Engine.

Given any tree defined by `parent_of[node]` (`parent_of[0] = -1`), precomputes all GPU-ready static tensors:
  - `path_nodes [B, T]`: root-to-leaf paths (for tree GatedDeltaNet)
  - `path_write_mask [B, T]`: 1 only on the FIRST branch visiting each unique node (0 write races)
  - `node_anc3 [M, 3]`: exact `[t-3, t-2, t-1]` ancestor node indices for `conv1d` (`-3,-2,-1` -> `conv_state`)
  - `node_depth [M]`: distance from root `0` (`0, 1, ..., D-1`)
  - `anc_mask [M]`: uint32 bitmask of tree nodes visible to `m` (including `m` itself, for `FullAttn`)
  - `tree_children [M, MAX_DEG]`: child indices per node (`-1` padded, for tree verify accept)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class StaticTreeTopology:
    name: str
    M: int
    B: int
    T: int
    max_deg: int
    parent_of: list[int]
    path_nodes: list[list[int]]
    path_write_mask: list[list[int]]
    node_anc3: list[list[int]]
    node_depth: list[int]
    anc_mask: list[int]
    tree_children: list[list[int]]

    def to_tensors(self, device: Any) -> dict[str, Any]:
        import torch

        return {
            "path_nodes": torch.tensor(self.path_nodes, dtype=torch.int32, device=device).contiguous(),
            "path_write_mask": torch.tensor(self.path_write_mask, dtype=torch.int32, device=device).contiguous(),
            "node_anc3": torch.tensor(self.node_anc3, dtype=torch.int32, device=device).contiguous(),
            "node_depth": torch.tensor(self.node_depth, dtype=torch.int32, device=device).contiguous(),
            "anc_mask": torch.tensor(self.anc_mask, dtype=torch.uint32, device=device).contiguous(),
            "tree_children": torch.tensor(self.tree_children, dtype=torch.int32, device=device).contiguous(),
        }


def compile_tree_topology(name: str, parent_of: list[int]) -> StaticTreeTopology:
    M = len(parent_of)
    assert 1 <= M <= 32 and parent_of[0] == -1
    children: list[list[int]] = [[] for _ in range(M)]
    for u in range(1, M):
        p = parent_of[u]
        assert 0 <= p < u, f"Tree must be topologically ordered: node {u} has parent {p}"
        children[p].append(u)

    node_depth: list[int] = [0] * M
    anc_mask: list[int] = [0] * M
    node_anc3: list[list[int]] = []
    for u in range(M):
        chain: list[int] = []
        cur = u
        while cur >= 0:
            chain.append(cur)
            cur = parent_of[cur]
        chain.reverse()
        node_depth[u] = len(chain) - 1
        mask = 0
        for a in chain:
            mask |= 1 << a
        anc_mask[u] = mask
        strict_anc = chain[:-1]
        a3: list[int] = []
        for back in (3, 2, 1):
            if len(strict_anc) >= back:
                a3.append(strict_anc[-back])
            else:
                a3.append(-(back - len(strict_anc)))
        node_anc3.append(a3)

    leaves = [u for u in range(M) if len(children[u]) == 0]
    raw_paths: list[list[int]] = []
    for lf in leaves:
        p: list[int] = []
        cur = lf
        while cur >= 0:
            p.append(cur)
            cur = parent_of[cur]
        p.reverse()
        raw_paths.append(p)

    B = len(raw_paths)
    T = max(len(p) for p in raw_paths)
    seen: set[int] = set()
    path_nodes: list[list[int]] = []
    path_write_mask: list[list[int]] = []
    for p in raw_paths:
        pn = p + [-1] * (T - len(p))
        pm = []
        for u in pn:
            if u >= 0 and u not in seen:
                seen.add(u)
                pm.append(1)
            else:
                pm.append(0)
        path_nodes.append(pn)
        path_write_mask.append(pm)
    assert len(seen) == M, "Every tree node must be owned by exactly one path"

    max_deg = max(1, max(len(c) for c in children))
    tree_children = [c + [-1] * (max_deg - len(c)) for c in children]

    return StaticTreeTopology(
        name=name,
        M=M,
        B=B,
        T=T,
        max_deg=max_deg,
        parent_of=parent_of,
        path_nodes=path_nodes,
        path_write_mask=path_write_mask,
        node_anc3=node_anc3,
        node_depth=node_depth,
        anc_mask=anc_mask,
        tree_children=tree_children,
    )


def preset_trees() -> dict[str, StaticTreeTopology]:
    """Static speculative tree presets for Turbo4 verification."""
    return {
        "chain_L4": compile_tree_topology("chain_L4", [-1, 0, 1, 2, 3]),
        "chain_L6": compile_tree_topology("chain_L6", [-1, 0, 1, 2, 3, 4, 5]),
        "chain_L8": compile_tree_topology("chain_L8", [-1, 0, 1, 2, 3, 4, 5, 6, 7]),
        "chain_L10": compile_tree_topology("chain_L10", [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        "chain_L12": compile_tree_topology("chain_L12", [-1] + list(range(12))),
        "chain_L15": compile_tree_topology("chain_L15", [-1] + list(range(15))),
        "chain_L31": compile_tree_topology("chain_L31", [-1] + list(range(31))),
        "tree_12_4br_d3": compile_tree_topology(
            "tree_12_4br_d3",
            [-1, 0, 1, 2, 1, 4, 0, 6, 7, 0, 9, 10],
        ),
        "tree_12_3br": compile_tree_topology(
            "tree_12_3br",
            [-1, 0, 1, 2, 3, 0, 5, 6, 0, 8, 9, 10],
        ),
        "tree_16_4br": compile_tree_topology(
            "tree_16_4br",
            [-1, 0, 1, 2, 3, 4, 1, 6, 7, 0, 9, 10, 11, 0, 13, 14],
        ),
        "tree_16_d6": compile_tree_topology(
            "tree_16_d6",
            [-1, 0, 1, 2, 3, 4, 5, 1, 7, 8, 0, 10, 11, 0, 13, 14],
        ),
        "tree_16_d7": compile_tree_topology(
            "tree_16_d7",
            [-1, 0, 1, 2, 3, 4, 5, 6, 1, 8, 9, 0, 11, 12, 0, 14],
        ),
        "tree_16_d9": compile_tree_topology(
            "tree_16_d9",
            [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 1, 10, 0, 12, 0, 14],
        ),
    }
