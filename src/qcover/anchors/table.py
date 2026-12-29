"""Per-region anchor-coverage table (rho, k*, best anchors) and its summary.

Pure functions of (A, labels, h, core mask): the legacy region_rows re-read its
labels and hub mask from exp3/*.npy; here the caller passes them in.

Legacy source: REAfiner cheap_probes/exp3_task2.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qcover.anchors.coverage import RegionCoverage, k_star

TAUS = (0.8, 0.9, 1.0)
SIZE_BINS = (("<=10", 0, 10), ("11-20", 10, 20), ("21-30", 20, 30), (">30", 30, 1e18))


def size_bin(load):
    for name, lo, hi in SIZE_BINS:
        if lo < load <= hi:
            return name
    return ">30"


def members_of(labels):
    """region id -> global vertex indices (ascending), skipping unlabelled (-1)."""
    members = {}
    for i, r in enumerate(labels):
        if r < 0:
            continue
        members.setdefault(int(r), []).append(i)
    return members


def region_rows(A, labels, h, core, names, dataset, hub, B):
    """One row per region with triples. `core` is the vertex mask a region is
    called "core" by (qcover.partition.core_mask of G - H).

    Returns (rows, bb_hits) -- bb_hits counts branch-and-bound calls, which is 0
    in every reported configuration.
    """
    rows, bb_hits = [], 0
    for rid, verts in sorted(members_of(labels).items()):
        verts = np.asarray(verts, dtype=np.int64)
        rc = RegionCoverage(A, verts, h, max_r=1)
        if rc.total <= 0:
            continue
        deg = rc.degrees()
        row = dict(dataset=dataset, hub=hub, B=B, region=rid,
                   n_entities=rc.n, triples=rc.total,
                   size_bin=size_bin(rc.total),
                   position="core" if core[verts].any() else "periphery",
                   n_edge_items=rc.n_edge_items, n_hub_items=len(rc.hub_items))
        for r in (0, 1):
            for k in (1, 2, 3):
                rho, anchors, bb = rc.best(k, r)
                bb_hits += int(bb)
                row["rho_k%d_r%d" % (k, r)] = rho
                if k == 1:
                    row["best1_r%d" % r] = names[anchors[0]] if anchors else None
                    row["best1_is_max_degree_r%d" % r] = (
                        bool(anchors) and deg[int(np.where(verts == anchors[0])[0][0])] >= deg.max())
                if k == 3:
                    row["best3_r%d" % r] = "|".join(names[a] for a in anchors)
                    if anchors:
                        loc = [int(np.where(verts == a)[0][0]) for a in anchors]
                        row["best3_mean_degree_r%d" % r] = float(np.mean(deg[loc]))
            ks, _ = k_star(rc, TAUS, r)
            for tau in TAUS:
                row["kstar_%.1f_r%d" % (tau, r)] = ks[tau][0]
                row["kstar_%.1f_r%d_greedy" % (tau, r)] = ks[tau][1]
        rows.append(row)
    return rows, bb_hits


def _stats(v, w, denom):
    return dict(
        mean=v.mean(), median=np.median(v),
        p10=np.percentile(v, 10), p25=np.percentile(v, 25),
        frac_regions_ge08=float((v >= 0.8).mean()),
        frac_regions_ge09=float((v >= 0.9).mean()),
        frac_regions_eq1=float((v >= 1 - 1e-9).mean()),
        frac_triples_ge08=float(w[v >= 0.8].sum() / w.sum()),
        frac_triples_ge09=float(w[v >= 0.9].sum() / w.sum()),
        frac_triples_eq1=float(w[v >= 1 - 1e-9].sum() / w.sum()),
        expected_covered_share=float((v * w).sum() / denom),
    )


def summarise(df):
    """Distribution tables per (dataset, hub, B, k, r): over all regions, and by
    position and by size bin. `expected_covered_share` of a group is divided by
    the triples of ALL regions, so the groups' shares add up."""
    out = []
    for (ds, hub, B), g in df.groupby(["dataset", "hub", "B"]):
        m_regions = g["triples"].sum()
        for r in (0, 1):
            for k in (1, 2, 3):
                col = "rho_k%d_r%d" % (k, r)
                v, w = g[col].to_numpy(), g["triples"].to_numpy()
                out.append(dict(dataset=ds, hub=hub, B=B, k=k, r=r, group="all",
                                n_regions=len(g), triples=m_regions, **_stats(v, w, m_regions)))
                for gname, sub in list(g.groupby("position")) + list(g.groupby("size_bin")):
                    vv, ww = sub[col].to_numpy(), sub["triples"].to_numpy()
                    out.append(dict(dataset=ds, hub=hub, B=B, k=k, r=r, group=gname,
                                    n_regions=len(sub), triples=ww.sum(),
                                    **_stats(vv, ww, m_regions)))
    return pd.DataFrame(out)
