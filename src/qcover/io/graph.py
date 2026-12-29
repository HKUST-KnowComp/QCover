"""The analysis view of a KG: a symmetric weighted adjacency over entities.

`to_graph(store, mode="legacy_digraph")` is REAfiner's 口径 A (exp1_partition.
load_graph), reproduced exactly -- it is the root of every reported number:

  * entities only (nodes of type "entity"; passage nodes and the "Source" edges
    that point at them are ignored);
  * relation edges only; self-loops dropped (counted in meta);
  * undirected: (u, v) and (v, u) merge, and parallel DiGraph edges between one
    pair merge too, into one edge whose weight is how many were merged.

So |E[S]| (the triples a region holds) is the weighted internal edge count, and
m = total weight (38,600 on 2wiki).
"""
from __future__ import annotations

from collections import Counter
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp

from qcover.io import store as _store


class Graph(NamedTuple):
    A: sp.csr_matrix          # symmetric, float64 weights, zero diagonal
    node_ids: list            # entity node ids, source order
    names: list               # entity display names (the KG "id" attribute)
    meta: dict                # n, directed_relation_edges, self_loops, unique_pairs,
                              # m_weighted, max_pair_weight


def to_graph(store: _store.TripleStore, mode="legacy_digraph") -> Graph:
    _store._check_mode(mode)
    node_ids = list(store.entity_ids)
    index = {n: i for i, n in enumerate(node_ids)}
    n = len(node_ids)

    pair_w = Counter()
    self_loops = 0
    directed = 0
    for u, _rel, v in store.relations:
        directed += 1
        if u == v:
            self_loops += 1
            continue
        try:
            iu, iv = index[u], index[v]
        except KeyError as exc:
            raise ValueError("relation edge %r -> %r touches a non-entity node" % (u, v)) from exc
        pair_w[(iu, iv) if iu < iv else (iv, iu)] += 1

    rows = np.fromiter((p[0] for p in pair_w), dtype=np.int32, count=len(pair_w))
    cols = np.fromiter((p[1] for p in pair_w), dtype=np.int32, count=len(pair_w))
    vals = np.fromiter(pair_w.values(), dtype=np.float64, count=len(pair_w))
    A = sp.coo_matrix((np.concatenate([vals, vals]),
                       (np.concatenate([rows, cols]), np.concatenate([cols, rows]))),
                      shape=(n, n)).tocsr()
    meta = dict(n=n, directed_relation_edges=directed, self_loops=self_loops,
                unique_pairs=len(pair_w), m_weighted=float(vals.sum()),
                max_pair_weight=int(vals.max()) if len(vals) else 0)
    return Graph(A, node_ids, list(store.entity_names), meta)


def load_graph(path, fmt="auto", mode="legacy_digraph", **kw) -> Graph:
    return to_graph(_store.load(path, fmt=fmt, mode=mode, **kw), mode=mode)


# ---------------------------------------------------------------------------
# small graph utilities shared by every later module
# ---------------------------------------------------------------------------
def components(A, idx):
    """Connected components of the subgraph induced on `idx`, as index arrays
    (stable order: by component label, then by position in `idx`)."""
    sub = A[idx][:, idx]
    ncomp, labels = sp.csgraph.connected_components(sub, directed=False)
    if ncomp == 1:
        return [idx]
    order = np.argsort(labels, kind="stable")
    bounds = np.searchsorted(labels[order], np.arange(ncomp + 1))
    return [idx[order[bounds[c]:bounds[c + 1]]] for c in range(ncomp)]


def internal_weight(A, idx):
    """|E[S]| -- the weighted internal edge count, i.e. the triples of region S."""
    if len(idx) < 2:
        return 0.0
    return float(A[idx][:, idx].sum()) / 2.0


def labels_of(A, regions):
    """Region list -> label per vertex (-1 = in no region, e.g. a hub)."""
    label = np.full(A.shape[0], -1, dtype=np.int32)
    for r, idx in enumerate(regions):
        label[idx] = r
    return label


def cut_on(A, label, node_mask=None):
    """(cut weight, total weight) over edges with both ends labelled and, if
    given, both ends inside `node_mask`. Edges touching label -1 are excluded;
    hub edges are the caller's business."""
    coo = sp.triu(A, k=1).tocoo()
    u, v, w = coo.row, coo.col, coo.data
    keep = (label[u] >= 0) & (label[v] >= 0)
    if node_mask is not None:
        keep &= node_mask[u] & node_mask[v]
    u, v, w = u[keep], v[keep], w[keep]
    is_cut = label[u] != label[v]
    return float(w[is_cut].sum()), float(w.sum())
