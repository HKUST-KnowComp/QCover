"""The single triple identifier: `edge_list_idx`, the position in atlas_rag's
`edge_list` (the order the edge faiss index was built in).

There used to be a second id -- networkx `KG.edges()` enumeration order, written
by REAfiner exp3b -- and the two are not interchangeable. qcover uses only this one.
"""
from __future__ import annotations

from collections import Counter

from qcover.io import data as _data
from qcover.io import datasets


class EdgeTable:
    """(head, relation, tail) -> edge_list_idx, (head id, tail id) -> edge_list_idx,
    plus the reverse per-edge columns."""

    def __init__(self, edge_list, store):
        name = dict(zip(store.entity_ids, store.entity_names))
        rel = store.relation_of()
        self.edge_list = edge_list
        self.e_head, self.e_rel, self.e_tail = [], [], []
        self.by_triple = {}
        self.by_pair = {}                       # unique in legacy_digraph mode
        self.dupes = Counter()                  # triple texts seen more than once
        for i, (u, v) in enumerate(edge_list):
            self.by_pair.setdefault((u, v), i)
            h, r, t = name[u], rel[(u, v)], name[v]
            self.e_head.append(h)
            self.e_rel.append(r)
            self.e_tail.append(t)
            key = (h, r, t)
            if key in self.by_triple:
                self.dupes[key] += 1
            else:
                self.by_triple[key] = i

    @classmethod
    def for_dataset(cls, name, verify=True):
        return cls(_data.load_edge_list(name), datasets.load_store(name, verify=verify))

    def lookup(self, triple):
        """`triple` is a dict with head / relation / tail. None when absent."""
        return self.by_triple.get((triple["head"], triple["relation"], triple["tail"]))
