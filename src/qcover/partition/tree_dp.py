"""Exact minimum-cut-weight partition of a tree under a load capacity.

The problem CERT actually needs on a tree (and the one Kundu-Misra does NOT
solve -- see kundu_misra.py):

    cut a set of tree edges; every resulting block S must satisfy
        load(S) = sum of the weights of the edges KEPT inside S
                + sum of the node charges h(v), v in S          <= B
    minimise the total weight of the cut edges.

A cut edge belongs to no block and is charged to no block. Node charges are
the (clamped) hub charges; an edge heavier than B can never be kept, so it is
always cut -- which is also why the "an edge heavier than B is half-counted as
covered" quirk of the legacy clamp cannot arise here.

Tree knapsack DP (Lukes 1974 style). For a vertex v and a load L,
    f_v[L] = min weight cut inside v's subtree, given that the block holding v,
             restricted to v's subtree, has load exactly L.
Children are merged one at a time: cut the edge (pay w + min f_c, load
unchanged) or keep it (loads add up, plus w). O(n B^2) in the worst case, much
less in practice because a small subtree only has small loads.

Ties: among optimal solutions the root block with the SMALLEST load wins (it is
the residual CERT passes into the core), and at equal cost keeping an edge wins
over cutting it (fewer regions). Fully deterministic.

Weights must be integers (they are triple counts under 口径 A).
"""
from __future__ import annotations

import numpy as np

INF = np.inf


def _as_int(x, what):
    xi = int(round(float(x)))
    if abs(float(x) - xi) > 1e-9:
        raise ValueError("%s must be an integer, got %r" % (what, x))
    return xi


def optimal_tree_partition(children, edge_w, node_h, root, B):
    """Solve the problem above on the tree rooted at `root`.

    children[v]  v's children;  edge_w[v]  weight of the edge v -- parent(v)
    (ignored for the root);  node_h[v]  node charge, 0 <= node_h[v] <= B.

    Returns (cut_weight, n_cuts, root_load, blocks): `blocks` lists the vertex
    lists of every block EXCEPT the root's, whose load is `root_load`.
    """
    B = _as_int(B, "B")
    order, stack = [], [root]
    while stack:                                  # pre-order; reversed = children first
        v = stack.pop()
        order.append(v)
        stack.extend(children[v])

    f, best_L, steps = {}, {}, {}
    for v in reversed(order):
        hv = _as_int(node_h[v], "node charge")
        if not 0 <= hv <= B:
            raise ValueError("node charge %d outside [0, B=%d] -- clamp it first" % (hv, B))
        cur = np.full(hv + 1, INF)
        cur[hv] = 0.0
        vsteps = []
        for c in children[v]:
            fc = f.pop(c)
            w = _as_int(edge_w[c], "edge weight")
            n_new = min(B, len(cur) - 1 + len(fc) - 1 + w) + 1
            new = np.full(n_new, INF)
            src1 = np.full(n_new, -1, dtype=np.int64)       # load of v's part
            src2 = np.full(n_new, -1, dtype=np.int64)       # load of c's part; -1 = cut
            # keep the edge: loads add, plus w
            for L2 in np.flatnonzero(np.isfinite(fc)):
                shift = int(L2) + w
                if shift >= n_new:
                    break
                m = min(len(cur), n_new - shift)
                cand = cur[:m] + fc[L2]
                tgt = new[shift:shift + m]
                better = cand < tgt
                if better.any():
                    idx = np.flatnonzero(better)
                    tgt[idx] = cand[idx]
                    src1[shift + idx] = idx
                    src2[shift + idx] = L2
            # cut the edge: pay w plus the child's best, load unchanged
            cut_cost = cur + (w + fc.min())
            m = len(cur)
            better = cut_cost < new[:m]
            idx = np.flatnonzero(better)
            new[idx] = cut_cost[idx]
            src1[idx] = idx
            src2[idx] = -1
            vsteps.append((c, src1, src2))
            cur = new
        f[v] = cur
        best_L[v] = int(np.argmin(cur))                       # first minimum = smallest load
        steps[v] = vsteps

    root_L = best_L[root]
    cut_weight = float(f[root][root_L])

    # backtrack: (vertex, required load of its block part within its subtree, block)
    blocks, n_cuts = [[]], 0
    todo = [(root, root_L, 0)]
    while todo:
        v, L, b = todo.pop()
        blocks[b].append(v)
        for c, src1, src2 in reversed(steps[v]):
            l1, l2 = int(src1[L]), int(src2[L])
            if l2 < 0:
                n_cuts += 1
                blocks.append([])
                todo.append((c, best_L[c], len(blocks) - 1))
            else:
                todo.append((c, l2, b))
            L = l1
    return cut_weight, n_cuts, root_L, blocks[1:]
