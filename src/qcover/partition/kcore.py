"""k-core peeling and the core / periphery split.

Coring is structural: it counts NEIGHBOURS, not weighted degree -- under 口径 A
a pair can carry weight 2 and such a vertex is still a pendant.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from qcover.io.graph import components


def k_core(A, idx, k=2):
    """Boolean mask over `idx` positions: which vertices survive k-core peeling
    of the subgraph induced on `idx`."""
    sub = (A[idx][:, idx] > 0).astype(np.int8).tocsr()
    n = sub.shape[0]
    deg = np.asarray(sub.sum(axis=1)).ravel().astype(np.int64)
    alive = np.ones(n, dtype=bool)
    stack = list(np.flatnonzero(deg < k))
    indptr, indices = sub.indptr, sub.indices
    while stack:
        v = stack.pop()
        if not alive[v]:
            continue
        alive[v] = False
        for nb in indices[indptr[v]:indptr[v + 1]]:
            if alive[nb]:
                deg[nb] -= 1
                if deg[nb] < k:
                    stack.append(nb)
    return alive


def two_core_split(A, lcc):
    """Split a connected vertex set into its 2-core and the periphery forest,
    recording where each periphery component attaches.

    Precondition: `lcc` is a WHOLE connected component of A (every neighbour of
    an `lcc` vertex is in `lcc`). Otherwise edges leaving the set are misread as
    extra attachments and the check below fires -- which is why the LCC of
    G - H must use `core_mask` instead (tests/unit/test_partition.py, T6).
    """
    lcc = np.asarray(lcc, dtype=np.int32)
    alive = k_core(A, lcc, 2)
    core = lcc[alive]
    peri = lcc[~alive]

    core_set = np.zeros(A.shape[0], dtype=bool)
    core_set[core] = True

    if len(peri):
        psub = A[peri][:, peri]
        ncomp, plabel = sp.csgraph.connected_components(psub, directed=False)
    else:
        ncomp, plabel = 0, np.zeros(0, dtype=np.int32)

    # each periphery component attaches to the core by exactly one edge (two
    # would put a path between core vertices through it, and every vertex on
    # that path would have survived peeling) -- verified, not assumed
    coo = sp.triu(A, k=1).tocoo()
    u, v, w = coo.row, coo.col, coo.data
    pos_in_peri = np.full(A.shape[0], -1, dtype=np.int64)
    pos_in_peri[peri] = np.arange(len(peri))

    cross = core_set[u] ^ core_set[v]
    cu, cv, cw = u[cross], v[cross], w[cross]
    p_side = np.where(core_set[cu], cv, cu)
    c_side = np.where(core_set[cu], cu, cv)
    comp_of = plabel[pos_in_peri[p_side]]

    attach = {}
    for comp, cnode, pnode, ww in zip(comp_of, c_side, p_side, cw):
        comp = int(comp)
        if comp in attach:
            raise RuntimeError("periphery component %d attaches to the core more "
                               "than once -- the 2-core peeling is wrong" % comp)
        attach[comp] = (int(cnode), int(pnode), float(ww))

    return dict(lcc=lcc, core=core, peri=peri, core_mask=core_set,
                peri_label=plabel, n_peri_comp=ncomp, attach=attach)


def core_mask(A, keep):
    """Vertices in the 2-core of the largest component of the subgraph on `keep`.

    This is the "core vs periphery" label regions are reported by: a region is
    "core" if it holds at least one of these vertices.
    """
    keep = np.asarray(keep, dtype=np.int32)
    lcc = max(components(A, keep), key=len)
    mask = np.zeros(A.shape[0], dtype=bool)
    mask[lcc[k_core(A, lcc, 2)]] = True
    return mask
