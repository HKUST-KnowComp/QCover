"""Random-walk question generation: the baseline to region-based generation.

Instead of a CERT region, each call gets a subgraph sampled by a random walk,
of a size drawn from the regions' own size distribution:

  start     an entity drawn uniformly (seeded) among those that are neither in
            the hub set H (H_rel + literals, as the partition uses) nor in N
            (type / nationality objects, which may not be anchors), and that
            have at least one relation edge
  target    a triple count drawn from the non-empty regions' sizes (the
            region capacity B = 30 caps both)
  walk      each step takes an unused relation edge at the current entity,
            outgoing or incoming, uniformly. The edge joins the subgraph; the
            walk moves to its other end unless that end is a hub (hub triples
            belong to a subgraph as they belong to a region, but the walk does
            not travel through hubs). At a dead end the walk restarts from a
            visited entity that still has unused edges (random walk with
            restart); it stops at the target size or when nothing is left.
  prompt    exactly the region pipeline's: the subgraph as the region's triples,
            the start entity as the one anchor, prompt anchor-v2, the
            configured model / extra_body / user_suffix / max_tokens, and
            n_questions() of the subgraph (5 if >= 10 triples, else 3)

walk_jobs() returns jobs in the shape qcover.generate.run.generate_one takes,
so the calls, the cache, the checks (check_generations_v2) and the
main-question choice are the same code as for region-based questions.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

SOURCE = "random_walk"


class WalkSampler:
    def __init__(self, data, hubs, non_anchor):
        """`data`: the retrieval data dict (KG, edge_list); `hubs`: entity keys
        of H (no travel through them, no start); `non_anchor`: keys of N (no start)."""
        kg = data["KG"]
        self.edge_list = [tuple(e) for e in data["edge_list"]]
        self.name = {n: kg.nodes[n].get("id", n) for n in kg.nodes}
        self.rel = {(u, v): kg.edges[u, v].get("relation") for u, v in self.edge_list}
        self.hubs = set(hubs)
        self.inc = defaultdict(list)
        for i, (u, v) in enumerate(self.edge_list):
            if u == v:
                continue
            self.inc[u].append(i)
            self.inc[v].append(i)
        self.starts = sorted(n for n in self.inc if n not in self.hubs and n not in set(non_anchor))

    def walk(self, rng, target, max_triples=30):
        target = int(min(target, max_triples))
        start = self.starts[int(rng.integers(len(self.starts)))]
        node, used, order, visited = start, set(), [], [start]
        while len(order) < target:
            cand = [i for i in self.inc[node] if i not in used]
            if not cand:                                   # dead end: restart from a visited entity
                live = [n for n in visited if any(i not in used for i in self.inc[n])]
                if not live:
                    break
                node = live[int(rng.integers(len(live)))]
                continue
            i = cand[int(rng.integers(len(cand)))]
            used.add(i)
            order.append(i)
            u, v = self.edge_list[i]
            other = v if u == node else u
            if other not in self.hubs:
                node = other
                if other not in visited:
                    visited.append(other)
        return start, visited, order[:max_triples]

    def row(self, k, start, ids):
        triples = [dict(head=self.name[self.edge_list[i][0]], relation=(self.rel[self.edge_list[i]] or "").strip(),
                        tail=self.name[self.edge_list[i][1]], edge_list_idx=i) for i in ids]
        return dict(source=SOURCE, region=int(k), size_bin=None, position=None, n_triples=float(len(ids)),
                    triples=triples, hub_triples=[],
                    entities=sorted({t["head"] for t in triples} | {t["tail"] for t in triples}))


def walk_jobs(data, hubs, non_anchor, sizes, n, seed, max_triples=30):
    """n walks, target sizes drawn from `sizes` (the regions' triple counts)
    -> [(row, g, group_index, anchors, n_q, mode)] for generate_one."""
    from qcover.generate.prompts import n_questions
    rng = np.random.default_rng(seed)
    s = WalkSampler(data, hubs, non_anchor)
    sizes = np.asarray(sizes, dtype=int)
    jobs = []
    for k in range(n):
        target = int(sizes[int(rng.integers(len(sizes)))])
        start, visited, ids = s.walk(rng, target, max_triples=max_triples)
        row = s.row(k, start, ids)
        g = dict(source=SOURCE, region=k, chosen_k=1, rho_planned=None, groups=[[s.name[start]]],
                 walk=dict(start=start, target=target, visited=visited, edges=ids))
        jobs.append((row, g, 0, [s.name[start]], n_questions(row), "walk"))
    return jobs


def hub_and_non_anchor_keys(dataset="2wiki"):
    """(H keys, N keys) of a dataset: H = H_rel + literals, N = type / nationality objects."""
    from qcover import hubs
    from qcover.io import datasets
    g, st = datasets.load(dataset), datasets.load_store(dataset)
    H = hubs.hub_mask(g, st, datasets.spec(dataset)["hub_degree"], "H_rel+lit")
    N = hubs.build_N(g, st)[0]
    return ({g.node_ids[i] for i in np.flatnonzero(H)}, {g.node_ids[i] for i in np.flatnonzero(N)})
