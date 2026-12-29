"""Kundu & Misra (1977): the optimal partition of a rooted tree into blocks of
node-weight sum <= B, minimising the number of blocks.

Optimal for THAT problem -- node weights, fewest blocks. CERT feeds it node
weight = (weight of the edge to the parent) + hub charge, which is conservative
for the real objective: a detached block is charged for its own parent edge,
although that edge is cut and belongs to no region. So on the periphery it is
feasible but not optimal, and 1 - KM_tot/m' is NOT an upper bound on coverage
(counterexample: tests/unit/test_partition.py). qcover's CERT uses the exact
tree_dp instead; this is kept only as tree_solver="legacy_km", to reproduce the
reported REAfiner numbers.
"""
from __future__ import annotations


def kundu_misra(children, weight, root, B):
    """Bottom-up: keep a running weight per vertex; when it exceeds B, detach
    whole child subtrees in decreasing weight order until it fits. Each
    detachment is one cut edge and a finished block.

    Returns (n_cuts, root_residual, blocks) -- `blocks` excludes the root's own
    block, whose weight is returned as root_residual.
    """
    order, stack = [], [root]
    parent = {root: None}
    while stack:
        v = stack.pop()
        order.append(v)
        for c in children[v]:
            parent[c] = v
            stack.append(c)

    acc = {v: 0.0 for v in order}          # weight of v's retained subtree
    kept = {v: [] for v in order}          # retained children of v
    detached = []                          # roots of the blocks cut off
    for v in reversed(order):              # children before parents
        total = weight[v] + sum(acc[c] for c in kept[v])
        if total > B:
            for c in sorted(kept[v], key=lambda c: -acc[c]):
                if total <= B:
                    break
                kept[v].remove(c)
                detached.append(c)
                total -= acc[c]
            # still > B only if v alone outweighs B: indivisible, carried upward
        acc[v] = total
        p = parent[v]
        if p is not None:
            kept[p].append(v)

    def subtree(v):
        out, st = [], [v]
        while st:
            x = st.pop()
            out.append(x)
            st.extend(kept[x])
        return out

    blocks = [subtree(c) for c in detached]
    return len(detached), acc[root], blocks
