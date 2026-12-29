"""The anchor set a region is generated from, split into groups.

Pick the smallest k (1..3) whose best r=0 anchor set reaches rho_target, then
union anchors whose distance inside G[S] is <= group_dist; each group becomes
one generation call.

The region's vertices come from an explicitly passed label array -- the legacy
region_members(source) read exp3/*.npy and exp1/*.json.gz from disk.

Anchors are resolved by NODE ID inside the region (the record's
`anchor_node_ids`). The legacy version looked names up in a global
name -> first index map; when an anchor's name resolved to a vertex outside
the region it was dropped silently, and because group labels were then taken
by position (anchors[i]) the remaining labels shifted -- a wrong name appeared
and a real anchor was lost. It never happened in the 110 exported regions.

Legacy source: REAfiner cheap_probes/exp4_gen.py.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from qcover import config


def _setting(name):
    return config.default()["anchors"][name]


def anchor_groups(row, A, labels, node_ids, rho_target=None, group_dist=None):
    """`row` is one exported region record (qcover.anchors.export), `labels` the
    partition it came from, `node_ids` the graph's vertex ids (Graph.node_ids)."""
    rho_target = _setting("rho_target") if rho_target is None else rho_target
    group_dist = _setting("group_dist") if group_dist is None else group_dist

    best = row["best_anchor_sets"]
    chosen_k, rho = 3, best["k3_r0"]["rho"]
    for k in (1, 2, 3):
        if best["k%d_r0" % k]["rho"] >= rho_target - 1e-9:
            chosen_k, rho = k, best["k%d_r0" % k]["rho"]
            break
    anchors = best["k%d_r0" % chosen_k]["anchors"]
    anchor_ids = best["k%d_r0" % chosen_k]["anchor_node_ids"]

    verts = np.flatnonzero(labels == row["region"]).astype(np.int64)
    loc = {node_ids[int(v)]: i for i, v in enumerate(verts)}
    missing = [a for a, nid in zip(anchors, anchor_ids) if nid not in loc]
    if missing:
        raise ValueError("region %s (%s): anchors %s are not in the region -- wrong labels?"
                         % (row["region"], row["source"], missing))
    sub = (A[verts][:, verts] > 0).astype(np.int8)
    a_loc = [loc[nid] for nid in anchor_ids]
    d = sp.csgraph.shortest_path(sub, method="D", unweighted=True, directed=False,
                                 indices=a_loc) if a_loc else np.zeros((0, 0))

    # union-find over "distance <= group_dist"
    parent = list(range(len(a_loc)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = []
    for i in range(len(a_loc)):
        for j in range(i + 1, len(a_loc)):
            dist = d[i][a_loc[j]]
            pairs.append(dict(a=anchors[i], b=anchors[j],
                              distance=None if not np.isfinite(dist) else int(dist)))
            if np.isfinite(dist) and dist <= group_dist:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(a_loc)):
        groups.setdefault(find(i), []).append(anchors[i])

    return dict(region=row["region"], source=row["source"], size_bin=row["size_bin"],
                position=row["position"], n_triples=row["n_triples"],
                chosen_k=chosen_k, rho_planned=rho,
                anchors=anchors, anchor_distances=pairs,
                groups=[sorted(g) for g in groups.values()])
