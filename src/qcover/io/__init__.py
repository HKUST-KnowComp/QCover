"""Graph loading.

Pluggable loaders (atlas_rag pickle / graphml, CSV triples, JSONL) all produce a
`TripleStore` (store.py); `to_graph(store, mode)` turns it into the analysis
`Graph` (graph.py). `legacy_digraph` reproduces REAfiner's 口径 A exactly and is
the mode every regression test runs in; `multigraph` is an interface only.

    from qcover.io import datasets
    A, node_ids, names, meta = datasets.load("2wiki")
"""
from qcover.io.graph import (Graph, components, cut_on, internal_weight, labels_of,  # noqa: F401
                             load_graph, to_graph)
from qcover.io.store import TripleStore, load  # noqa: F401
