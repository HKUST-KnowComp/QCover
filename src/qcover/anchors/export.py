"""One region, exported as generation input.

The record holds the region's triples (induced, in KG direction) and hub
triples, the six best anchor sets (k = 1..3, r = 0..1, anchors restricted to
S \\ N), what each set leaves uncovered, and the region radius.

Triples carry exactly one identifier, `edge_list_idx` (qcover.io.edge_ids).
The legacy export (REAfiner exp3b_run.region_record) wrote networkx KG.edges()
positions as `edge_id` and exp4 added `edge_list_idx` afterwards; `edge_id` is
gone here.
"""
from __future__ import annotations

import numpy as np

from qcover.anchors.coverage import RegionCoverage


def out_edges(store):
    """head id -> [(tail id, stripped relation)], in the store's (KG) order."""
    out = {}
    for h, rel, t in store.relations:
        out.setdefault(h, []).append((t, (rel or "").strip()))
    return out


def region_record(graph, edge_table, table, verts, h, N, mask_H, source, rid, size, position):
    """`graph` is a qcover Graph (A, node_ids, names, meta), `table` is
    out_edges(store) of the same KG, `edge_table` its EdgeTable."""
    A, node_ids, names = graph[0], graph[1], graph[2]
    rc = RegionCoverage(A, verts, h, max_r=1)
    allowed = [i for i, v in enumerate(rc.verts) if not N[int(v)]]
    pair_idx = edge_table.by_pair

    # both directions matter: the partition works on the symmetrised graph, but
    # an exported triple has to read the way the KG stores it
    triples, hub_triples = [], []
    pos = {nid: i for i, nid in enumerate(node_ids)}
    vset = {int(v) for v in verts}
    for a in verts:
        src = node_ids[int(a)]
        for tgt, rel in table.get(src, ()):
            j = pos.get(tgt)
            if j is None or j == int(a):
                continue
            if j in vset:
                triples.append(dict(head=names[int(a)], relation=rel, tail=names[j],
                                    edge_list_idx=pair_idx.get((src, tgt))))
            elif mask_H[j]:
                hub_triples.append(dict(head=names[int(a)], relation=rel, tail=names[j],
                                        hub_end="tail", edge_list_idx=pair_idx.get((src, tgt))))
    for hb in np.flatnonzero(mask_H):
        src = node_ids[int(hb)]
        for tgt, rel in table.get(src, ()):
            j = pos.get(tgt)
            if j is not None and j in vset:
                hub_triples.append(dict(head=names[int(hb)], relation=rel, tail=names[j],
                                        hub_end="head", edge_list_idx=pair_idx.get((src, tgt))))

    def uncovered(anchor_globals, r):
        masks, m = rc.masks[r], 0
        loc = {int(v): i for i, v in enumerate(rc.verts)}
        for a in anchor_globals:
            m |= masks[loc[int(a)]]
        out = []
        for bit, ep in enumerate(rc.endpoints):
            if m >> bit & 1:
                continue
            if len(ep) == 2:
                out.append("%s -- %s" % (names[int(rc.verts[ep[0]])],
                                         names[int(rc.verts[ep[1]])]))
            else:
                out.append("%s -- (hub triples)" % names[int(rc.verts[ep[0]])])
        return out

    best = {}
    for r in (0, 1):
        for k in (1, 2, 3):
            rho, anch, _ = rc.best(k, r, allowed=allowed) if allowed else (0.0, [], False)
            best["k%d_r%d" % (k, r)] = dict(
                rho=rho, anchors=[names[a] for a in anch],
                anchor_node_ids=[node_ids[a] for a in anch],
                uncovered=uncovered(anch, r))
    return dict(region=int(rid), source=source, size_bin=size, position=position,
                n_entities=int(rc.n), n_triples=float(rc.total),
                n_non_anchorable=int(rc.n - len(allowed)),
                entities=[names[int(v)] for v in rc.verts],
                triples=triples, hub_triples=hub_triples,
                radius=rc.radius(), best_anchor_sets=best)
