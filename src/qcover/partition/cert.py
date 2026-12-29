"""CERT: whole-graph partition = exact tree partition on the periphery +
spectral bisection of the 2-core.

Component by component:
  * a tree component goes entirely through the tree solver (arbitrary root;
    the root block is a region of its own);
  * a component with a 2-core: its periphery is grouped by core attachment
    vertex (one rooted tree per attachment vertex), each tree goes through the
    tree solver, and the root block's load rides into the core as that
    vertex's residual (pendant charge) for the spectral split of the core.

Tree solvers (`tree_solver`):
  dp          DEFAULT. qcover.partition.tree_dp: node charge = h(v) only, a tree
              edge adds its weight to a block's load only when it is kept, and
              the total cut weight is minimised exactly. Periphery optimal.
  legacy_km   REAfiner's formulation, kept only so the reported exp1d/exp3
              numbers reproduce (regression tests). Kundu-Misra with node
              weight = parent-edge weight + h(v): a detached block is charged
              for its own parent edge although that edge is cut and belongs to
              no region, so the periphery cut is feasible but not minimal. It
              also clamps (edge + h) at B, so a single pair heavier than B stays
              inside a region with only the excess booked as uncovered -- the
              pair is then half-counted as covered. Impossible in the reported
              configs (max pair weight 2, B >= 20); impossible under dp.

Hub charge h(x) (triples from x into the removed hub set H) rides in the
capacity everywhere.

dp requires premise P2' (algorithms and theorems v0.4 §2): h(x) <= B for every
non-hub vertex x. It is checked up front; a violation raises P2PrimeViolation
listing the vertices, and nothing is clamped -- the theorem has no U term.
legacy_km keeps REAfiner's behaviour: it clamps (parent edge + h) at B and
books the excess as `uncovered_hub`.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from qcover.io.graph import cut_on, internal_weight, labels_of
from qcover.partition.kcore import k_core
from qcover.partition.kundu_misra import kundu_misra
from qcover.partition.spectral import run_method
from qcover.partition.tree_dp import optimal_tree_partition

TREE_SOLVERS = ("dp", "legacy_km")


class P2PrimeViolation(ValueError):
    """Premise P2' fails: some non-hub vertex carries more than B hub triples.
    `.nodes` lists (vertex, h) for every such vertex, in vertex order."""

    def __init__(self, nodes, B, names=None):
        self.nodes, self.B = nodes, B
        shown = ["%s%d (h=%g)" % ("%s / " % names[v] if names is not None else "", v, hv)
                 for v, hv in nodes[:20]]
        more = " ... and %d more" % (len(nodes) - 20) if len(nodes) > 20 else ""
        super().__init__("P2' violated: %d non-hub vertices have h(x) > B=%d: %s%s"
                         % (len(nodes), B, ", ".join(shown), more))


def check_p2prime(h, verts, B, names=None):
    """Raise P2PrimeViolation unless h(x) <= B for every x in `verts`."""
    bad = [(int(v), float(h[int(v)])) for v in verts if h[int(v)] > B]
    if bad:
        raise P2PrimeViolation(bad, B, names)


def rooted_tree(A, verts, root, h, B):
    """BFS-orient `verts` as a tree rooted at `root`.

    Returns (children, weight, edge_w, excess): `weight` is what the capacity
    sees (parent edge + hub charge, clamped at B), `edge_w` the parent edge
    alone (what a cut actually severs), `excess` the clamped-off total.
    """
    verts = np.asarray(verts, dtype=np.int64)
    pos = {int(x): i for i, x in enumerate(verts)}
    sub = A[verts][:, verts].tocsr()
    children = {int(x): [] for x in verts}
    weight = {int(x): 0.0 for x in verts}
    edge_w = {int(x): 0.0 for x in verts}

    weight[int(root)] = float(h[int(root)])
    seen = {pos[int(root)]}
    queue = [pos[int(root)]]
    while queue:
        i = queue.pop(0)
        lo, hi = sub.indptr[i], sub.indptr[i + 1]
        for j, wj in zip(sub.indices[lo:hi], sub.data[lo:hi]):
            if j in seen:
                continue
            seen.add(j)
            u, v = int(verts[i]), int(verts[j])
            children[u].append(v)
            edge_w[v] = float(wj)
            weight[v] = float(wj) + float(h[v])
            queue.append(j)
    if len(seen) != len(verts):
        raise RuntimeError("rooted tree is not connected through its root")

    excess = 0.0
    for v in weight:
        if weight[v] > B:
            excess += weight[v] - B
            weight[v] = float(B)
    return children, weight, edge_w, excess


def tree_arrays(A, verts, root, h):
    """BFS-orient `verts` as a tree rooted at `root`, for the dp solver.

    Returns (children, edge_w, node_h): the parent-edge weight of every
    non-root vertex, and node charge = h (P2' is checked by the caller).
    """
    verts = np.asarray(verts, dtype=np.int64)
    pos = {int(x): i for i, x in enumerate(verts)}
    sub = A[verts][:, verts].tocsr()
    children = {int(x): [] for x in verts}
    edge_w = {int(x): 0.0 for x in verts}
    seen = {pos[int(root)]}
    queue = [pos[int(root)]]
    while queue:
        i = queue.pop(0)
        lo, hi = sub.indptr[i], sub.indptr[i + 1]
        for j, wj in zip(sub.indices[lo:hi], sub.data[lo:hi]):
            if j in seen:
                continue
            seen.add(j)
            children[int(verts[i])].append(int(verts[j]))
            edge_w[int(verts[j])] = float(wj)
            queue.append(j)
    if len(seen) != len(verts):
        raise RuntimeError("rooted tree is not connected through its root")
    node_h = {int(x): float(h[int(x)]) for x in verts}
    return children, edge_w, node_h


def _solve_tree(A, verts, root, h, B, tree_solver):
    """-> (n_cuts, cut_weight, root_residual, blocks, excess)"""
    if tree_solver == "legacy_km":
        children, weight, edge_w, exc = rooted_tree(A, verts, root, h, B)
        cuts, resid, blocks = kundu_misra(children, weight, root, B)
        return cuts, sum(edge_w[blk[0]] for blk in blocks), resid, blocks, exc
    children, edge_w, node_h = tree_arrays(A, verts, root, h)
    cut_w, cuts, resid, blocks = optimal_tree_partition(children, edge_w, node_h, root, B)
    return cuts, cut_w, float(resid), blocks, 0.0


def hybrid_partition(A, verts, B, h=None, tree_solver="dp"):
    """CERT on the vertex set `verts`. Returns a dict with `regions` and the
    bookkeeping the coverage bounds need (see qcover.partition.bounds)."""
    if tree_solver not in TREE_SOLVERS:
        raise ValueError("tree_solver must be one of %s, got %r" % (TREE_SOLVERS, tree_solver))
    verts = np.asarray(verts, dtype=np.int32)
    if h is None:
        h = np.zeros(A.shape[0])
    if tree_solver == "dp":
        check_p2prime(h, verts, B)

    ncomp, clabel = sp.csgraph.connected_components(A[verts][:, verts], directed=False)
    order = np.argsort(clabel, kind="stable")
    bounds = np.searchsorted(clabel[order], np.arange(ncomp + 1))

    regions, tree_regions = [], 0
    peri_cut_edges, peri_cut_weight, core_cut = 0, 0.0, 0.0
    excess_total, n_overweight = 0.0, 0
    core_nodes_total, core_triples_total = 0, 0.0

    for c in range(ncomp):
        comp = verts[order[bounds[c]:bounds[c + 1]]]
        if len(comp) == 1:
            v = int(comp[0])
            if h[v] > B:
                excess_total += h[v] - B
                n_overweight += 1
            regions.append(comp)
            continue

        alive = k_core(A, comp, 2)
        core, peri = comp[alive], comp[~alive]
        n_overweight += int((h[comp] > B).sum())

        if len(core) == 0:                       # the component is a tree
            root = int(comp[0])
            cuts, cut_w, _resid, blocks, exc = _solve_tree(A, comp, root, h, B, tree_solver)
            excess_total += exc
            peri_cut_edges += cuts
            peri_cut_weight += cut_w
            in_block = set()
            for blk in blocks:
                regions.append(np.asarray(blk, dtype=np.int32))
                in_block.update(blk)
            regions.append(np.asarray([int(x) for x in comp if int(x) not in in_block],
                                      dtype=np.int32))
            tree_regions += len(blocks) + 1
            continue

        core_nodes_total += len(core)
        core_triples_total += internal_weight(A, core)

        # one rooted tree per core attachment vertex
        by_core = {}
        if len(peri):
            psub = A[peri][:, peri]
            _np, plab = sp.csgraph.connected_components(psub, directed=False)
            core_set = np.zeros(A.shape[0], dtype=bool)
            core_set[core] = True
            coo = sp.triu(A, k=1).tocoo()
            uu, vv = coo.row, coo.col
            inc = np.zeros(A.shape[0], dtype=bool)
            inc[comp] = True
            sel = inc[uu] & inc[vv] & (core_set[uu] ^ core_set[vv])
            pin = np.full(A.shape[0], -1, dtype=np.int64)
            pin[peri] = np.arange(len(peri))
            for a, b in zip(uu[sel], vv[sel]):
                cn, pn = (a, b) if core_set[a] else (b, a)
                by_core.setdefault(int(cn), []).append(int(plab[pin[pn]]))

        residual = np.zeros(A.shape[0])
        root_block = {}
        for cn, comps in by_core.items():
            members = np.concatenate([peri[plab == x] for x in set(comps)])
            tverts = np.concatenate([[cn], members])
            cuts, cut_w, resid, blocks, exc = _solve_tree(A, tverts, cn, h, B, tree_solver)
            excess_total += exc
            peri_cut_edges += cuts
            peri_cut_weight += cut_w
            detached = set()
            for blk in blocks:
                regions.append(np.asarray(blk, dtype=np.int32))
                detached.update(blk)
            # the root block is not a region of its own: it rides along with
            # whichever core region ends up holding cn
            root_block[cn] = [int(x) for x in members if int(x) not in detached]
            residual[cn] = resid
        for v in core:
            v = int(v)
            if v not in by_core:
                residual[v] = min(float(h[v]), float(B))
                if h[v] > B:
                    excess_total += h[v] - B
        if residual.max() > B + 1e-9:
            raise RuntimeError("core residual %.1f > B=%d" % (residual.max(), B))

        cregions, _, _, _ = run_method(A, "spectral", B, idx=core, pendant=residual)
        lab = labels_of(A, cregions)
        cmask = np.zeros(A.shape[0], dtype=bool)
        cmask[core] = True
        cc, _ = cut_on(A, lab, cmask)
        core_cut += cc
        for r in cregions:
            extra = []
            for x in r:
                extra.extend(root_block.get(int(x), []))
            regions.append(np.concatenate([r, np.asarray(extra, dtype=np.int32)])
                           if extra else r)

    covered = sum(len(r) for r in regions)
    if covered != len(verts):
        raise RuntimeError("hybrid labelled %d of %d vertices -- some edges would "
                           "count as neither cut nor covered" % (covered, len(verts)))
    return dict(regions=regions, peri_cut_edges=peri_cut_edges,
                peri_cut_weight=peri_cut_weight, core_cut=core_cut,
                uncovered_hub=excess_total, n_overweight_nodes=n_overweight,
                tree_regions=tree_regions, n_components=ncomp,
                core_nodes=core_nodes_total, core_triples=core_triples_total)


def k_in_scope(regions, scope_mask):
    """Regions that intersect `scope_mask` (e.g. the LCC)."""
    return sum(1 for r in regions if scope_mask[r].any())
