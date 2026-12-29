"""Anchor coverage of generated questions: cov(A) for planned and for mentioned
anchors, under the decided mention rule (OQ-1) with the exact rule alongside.

    cov_planned_r{0,1}         rho of the group's planned anchors
    cov_mentioned_r{0,1}       rho of the planned anchors the question MENTIONS --
                               question_mentions_anchor exact or partial, the
                               planned anchors being the candidate set (this is
                               THE definition for new results, qcover.mentions)
    cov_mentioned_exact_r{0,1} the same with text_mentions_entity (exact,
                               word-bounded) -- the sensitivity analysis
    anchors_mentioned / anchors_mentioned_exact  the two mentioned lists

rho is RegionCoverage.coverage_of over the region's items (induced edges plus
the hub-triple bundle of each vertex when the partition removed hubs).

Anchor names are resolved to vertices INSIDE the region (first occurrence in
vertex order), never through a global name -> index map: REAfiner exp4 used a
global first-name lookup, which silently dropped an anchor whose name also
belongs to a vertex outside the region (it never happened in exp4 -- the
regression reproduces every stored value).

Legacy source: REAfiner cheap_probes/exp4_retrieve.RegionCtx.coverage_of and
exp4_followup.Coverage.
"""
from __future__ import annotations

import networkx as nx
import numpy as np

from qcover.anchors.coverage import RegionCoverage
from qcover.mentions import anchors_mentioned


class RegionAnchors:
    """One region's coverage items and the name -> vertex map inside it."""

    def __init__(self, A, names, labels, region, h=None):
        self.region = region
        verts = np.flatnonzero(np.asarray(labels) == region).astype(np.int64)
        self.rc = RegionCoverage(A, verts, h, max_r=1)
        self.loc = {}
        for i, v in enumerate(self.rc.verts):
            self.loc.setdefault(str(names[int(v)]), i)
        self._G = None

    def resolve(self, anchor_names):
        missing = [a for a in anchor_names if a not in self.loc]
        if missing:
            raise KeyError("region %s has no vertex named %s" % (self.region, missing))
        return [self.loc[a] for a in anchor_names]

    def cov(self, anchor_names, r):
        idx = self.resolve(anchor_names)
        return self.rc.coverage_of(idx, r) if idx else 0.0

    def distances(self, anchor_names):
        """Hops inside the region from the nearest of the anchors: {local: d}."""
        if self._G is None:
            G = nx.Graph()
            G.add_nodes_from(range(self.rc.n))
            for u, v, _w in self.rc.edges:
                G.add_edge(int(u), int(v))
            self._G = G
        src = self.resolve(anchor_names)
        return nx.multi_source_dijkstra_path_length(self._G, src, weight=None) if src else {}

    def local_of(self, name):
        return self.loc.get(str(name))


def question_coverage(ra, question, planned, rule=None):
    """Coverage fields of one question whose group planned `planned` anchors.
    `rule` sets which mention rule fills cov_mentioned (default: config,
    "fuzzy"); the exact rule is always reported alongside."""
    mentioned = anchors_mentioned(question, planned, rule=rule)
    exact = anchors_mentioned(question, planned, rule="exact")
    out = dict(anchors_mentioned=mentioned, anchors_mentioned_exact=exact)
    for r in (0, 1):
        out["cov_planned_r%d" % r] = ra.cov(planned, r)
        out["cov_mentioned_r%d" % r] = ra.cov(mentioned, r)
        out["cov_mentioned_exact_r%d" % r] = ra.cov(exact, r)
    return out
