"""The non-anchorable set N.

N = objects of the four type families (no degree threshold) plus objects of the
nationality family. N-entities stay in the partition and in their region; they
only may not be chosen as an anchor (they are the answer to "what kind of thing
is X", not something a question is about).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from qcover.hubs.relations import families, normalise_relation


def build_N(graph, store):
    """Returns (mask over graph.node_ids, per-family stats, matched spellings).

    Only relation edges with BOTH ends entities count here (unlike
    type_relation_objects, which H_rel uses); a missing relation reads "?".
    """
    A, node_ids = graph[0], graph[1]
    ent = set(node_ids)
    pos = {nid: i for i, nid in enumerate(node_ids)}

    rel_count = Counter()
    edges = []
    for u, rel, v in store.relations:
        if u not in ent or v not in ent:
            continue
        r = normalise_relation(rel, missing="?")
        rel_count[r] += 1
        edges.append((u, v, r))

    fam = families()
    matched = {name: [r for r in rel_count if rx.search(r)] for name, rx in fam["type"]}
    nat = fam["nationality"]
    matched[nat["name"]] = [r for r in rel_count
                            if nat["pattern"].search(r) and len(r) <= nat["max_len"]
                            and r not in nat["block"]]

    mask = np.zeros(A.shape[0], dtype=bool)
    per_family = {}
    for name, rels in matched.items():
        rs = set(rels)
        objs = {v for _u, v, r in edges if r in rs}
        idx = [pos[o] for o in objs if o in pos]
        per_family[name] = dict(
            n_spellings=len(rels), n_edges=sum(rel_count[r] for r in rels),
            n_objects=len(idx),
            spellings=", ".join("%s(%d)" % (r, rel_count[r])
                                for r in sorted(rels, key=lambda x: -rel_count[x])[:12]))
        mask[idx] = True
    return mask, per_family, matched
