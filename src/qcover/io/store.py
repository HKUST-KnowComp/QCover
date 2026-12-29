"""The internal KG format and the loaders that produce it.

Every loader ends in a `TripleStore`: the entities (in source order) and the
relation triples (in source order). What a store becomes as a graph is decided
by the mode in `qcover.io.graph.to_graph`, not here.

Loaders
    atlas_pickle   a pickled networkx graph as written by atlas_rag / REAfiner
    graphml        the atlas_rag graphml the pickle is parsed from
    csv            one triple per row (head, relation, tail columns)
    jsonl          one triple per line (head, relation, tail keys)

Modes
    legacy_digraph   REAfiner's 口径 A, reproduced exactly: the KG is a networkx
                     DiGraph, so one (head, tail) pair holds ONE relation (the
                     last one written wins, the first one's position is kept).
                     CSV / JSONL sources are pushed through a DiGraph to get
                     exactly these semantics. Every regression test runs here.
    multigraph       keeps parallel relations between one pair. Interface only:
                     loaders accept the mode and raise NotImplementedError.
"""
from __future__ import annotations

import csv
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

MODES = ("legacy_digraph", "multigraph")
ENTITY = "entity"
RELATION = "Relation"


@dataclass
class TripleStore:
    """Entities and relation triples, both in source order.

    `relations` holds every edge of type Relation, self-loops included, as
    (head_id, relation, tail_id); `relation` is the raw attribute (may be None).
    """

    entity_ids: list
    entity_names: list
    relations: list
    source: dict = field(default_factory=dict)

    def relation_of(self):
        """(head_id, tail_id) -> relation. Unique in legacy_digraph mode."""
        return {(h, t): r for h, r, t in self.relations}


def _check_mode(mode):
    if mode not in MODES:
        raise ValueError("unknown mode %r (expected one of %s)" % (mode, MODES))
    if mode == "multigraph":
        raise NotImplementedError("multigraph mode: interface reserved, not implemented")


def from_networkx(G, source=None, mode="legacy_digraph") -> TripleStore:
    """Read a networkx graph the way REAfiner's load_graph reads it."""
    _check_mode(mode)
    if G.is_multigraph():
        raise NotImplementedError("a multigraph source needs mode='multigraph'")
    entity_ids = [n for n, a in G.nodes(data=True) if a.get("type") == ENTITY]
    entity_names = [G.nodes[n].get("id", n) for n in entity_ids]
    relations = [(u, d.get("relation"), v) for u, v, d in G.edges(data=True)
                 if d.get("type") == RELATION]
    return TripleStore(entity_ids, entity_names, relations, dict(source or {}))


def _digraph_from_triples(triples) -> nx.DiGraph:
    """Triples -> the DiGraph a legacy_digraph source would have been."""
    G = nx.DiGraph()
    for h, r, t in triples:
        for n in (h, t):
            if n not in G:
                G.add_node(n, type=ENTITY, id=n)
        G.add_edge(h, t, relation=r, type=RELATION)
    return G


def load_pickle(path, mode="legacy_digraph") -> TripleStore:
    with open(path, "rb") as fh:
        G = pickle.load(fh)
    return from_networkx(G, dict(path=str(path), format="atlas_pickle"), mode)


def load_graphml(path, mode="legacy_digraph") -> TripleStore:
    G = nx.read_graphml(path)
    return from_networkx(G, dict(path=str(path), format="graphml"), mode)


def load_csv(path, head="head", relation="relation", tail="tail", delimiter=",",
             mode="legacy_digraph") -> TripleStore:
    _check_mode(mode)
    with open(path, encoding="utf-8", newline="") as fh:
        rows = [(r[head], r[relation], r[tail]) for r in csv.DictReader(fh, delimiter=delimiter)]
    return from_networkx(_digraph_from_triples(rows), dict(path=str(path), format="csv"), mode)


def load_jsonl(path, head="head", relation="relation", tail="tail",
               mode="legacy_digraph") -> TripleStore:
    _check_mode(mode)
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                rows.append((d[head], d[relation], d[tail]))
    return from_networkx(_digraph_from_triples(rows), dict(path=str(path), format="jsonl"), mode)


LOADERS = {"atlas_pickle": load_pickle, "graphml": load_graphml,
           "csv": load_csv, "jsonl": load_jsonl}
_BY_SUFFIX = {".pkl": "atlas_pickle", ".pickle": "atlas_pickle", ".graphml": "graphml",
              ".csv": "csv", ".tsv": "csv", ".jsonl": "jsonl"}


def load(path, fmt="auto", mode="legacy_digraph", **kw) -> TripleStore:
    """Dispatch on `fmt` (or the file suffix when fmt='auto')."""
    if fmt == "auto":
        fmt = _BY_SUFFIX.get(Path(path).suffix.lower())
        if fmt is None:
            raise ValueError("cannot infer the format of %s; pass fmt=" % path)
    if fmt not in LOADERS:
        raise ValueError("unknown format %r (expected one of %s)" % (fmt, sorted(LOADERS)))
    if fmt == "csv" and Path(path).suffix.lower() == ".tsv":
        kw.setdefault("delimiter", "\t")
    return LOADERS[fmt](path, mode=mode, **kw)
