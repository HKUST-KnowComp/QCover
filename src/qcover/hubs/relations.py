"""Relation families and the hub sets built from them.

    H_deg  weighted degree >= hub_degree
    H_rel  objects of a type-family relation AND weighted degree >= hub_degree
           (the literal reading -- every such object -- pulls in thousands of
           free-text objects of degree 1; the threshold keeps the real type hubs)

The families live in resources/relation_families.yaml; hub_degree is per
dataset (configs/datasets/<name>.yaml).
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from qcover import config


@lru_cache(maxsize=None)
def families():
    """{"type": [(name, compiled)], "nationality": {...}} from resources."""
    raw = config.load_yaml(str(config.resources_dir() / "relation_families.yaml"))
    nat = raw["nationality"]
    return {
        "type": [(f["name"], re.compile(f["pattern"])) for f in raw["type_families"]],
        "nationality": dict(name=nat["name"], pattern=re.compile(nat["pattern"]),
                            max_len=int(nat["max_len"]), block=frozenset(nat["block"])),
    }


def normalise_relation(rel, missing=""):
    """The string every family pattern is matched against."""
    return (rel or missing).strip().lower()


def type_relation_objects(store):
    """Node ids that are the object of any type-family relation (any node type)."""
    rxs = [rx for _, rx in families()["type"]]
    objs = set()
    for _h, rel, t in store.relations:
        r = normalise_relation(rel)
        if any(rx.search(r) for rx in rxs):
            objs.add(t)
    return objs


def hub_sets(graph, store, hub_degree):
    """{"H_deg", "H_rel", "H_deg_minus_rel"} as boolean masks over graph.node_ids."""
    A, node_ids = graph[0], graph[1]
    deg = np.asarray(A.sum(axis=1)).ravel()
    pos = {nid: i for i, nid in enumerate(node_ids)}

    h_deg = deg >= hub_degree
    h_rel = np.zeros(A.shape[0], dtype=bool)
    for nid in type_relation_objects(store):
        i = pos.get(nid)
        if i is not None and deg[i] >= hub_degree:
            h_rel[i] = True
    return {"H_deg": h_deg, "H_rel": h_rel, "H_deg_minus_rel": h_deg & ~h_rel}
