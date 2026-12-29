"""Snapshots of a refined KG: save, verify, restore, diff.

A snapshot is a directory holding everything a DeepRefine instance changes
and everything needed to rebuild one from it:

    kg.pkl              the entity graph DeepRefine works on (passage nodes removed)
    lists.pkl           node_list, edge_list
    node_emb.npy, edge_emb.npy    the embedding rows, aligned with the lists
    node.index, edge.index        the faiss indexes (IndexIDMap: ids are not positions)
    maps.pkl            edge / node faiss id -> list position, node name -> key
                        (node_id_to_attr_id), node key -> passage id
                        (node_id_to_file_id), passage id -> passage text
                        (text_id_to_node_name), name -> hash (entity_to_id)
    text.pkl, text_emb.npy, text.index   the passages and their index (never changed)
    passages.pkl        the original passage nodes and Source edges, for export
    meta.json           counts and free-form metadata
    MANIFEST.json       sha256 and size of every file above

restore() builds the DeepRefine data dict from a snapshot and, after the
DeepRefine constructor ran, puts back the bookkeeping the constructor would
otherwise recompute differently (DeepRefine never cleans node_id_to_attr_id
after a delete, so a rebuilt one would differ from an uninterrupted run).

diff() compares two snapshots by the KG itself: added / removed nodes and
edges, and edges whose relation changed; check() reports inconsistencies
between the KG, edge_list, the embeddings and the faiss indexes.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import time
from pathlib import Path

import numpy as np

FILES = ("kg.pkl", "lists.pkl", "node_emb.npy", "edge_emb.npy", "node.index", "edge.index",
         "maps.pkl", "text.pkl", "text_emb.npy", "text.index", "passages.pkl", "meta.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(directory, files=None):
    directory = Path(directory)
    files = files or sorted(p.name for p in directory.iterdir()
                            if p.is_file() and p.name != "MANIFEST.json")
    man = {f: {"sha256": sha256(directory / f), "bytes": (directory / f).stat().st_size} for f in files}
    (directory / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man


def verify_manifest(directory):
    """Raise unless every file listed in MANIFEST.json has its recorded sha256."""
    directory = Path(directory)
    man = json.loads((directory / "MANIFEST.json").read_text(encoding="utf-8"))
    bad = [f for f, m in man.items() if not (directory / f).is_file() or sha256(directory / f) != m["sha256"]]
    if bad:
        raise RuntimeError("%s: files do not match MANIFEST.json: %s" % (directory, bad))
    return man


def _rows(emb, dim):
    if len(emb) == 0:
        return np.zeros((0, dim), dtype=np.float32)
    return np.stack([np.asarray(e).reshape(-1) for e in emb])


def save(dr, directory, passages, meta=None):
    """Snapshot a DeepRefine instance `dr` into `directory` (atomic: written
    into a temporary sibling, then renamed). `passages` = passage_info() of the
    source data. Returns the manifest."""
    import faiss
    directory = Path(directory)
    tmp = directory.with_name(directory.name + ".tmp%d" % os.getpid())
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    d = dr.data
    dim = dr.edge_faiss_index.d
    with open(tmp / "kg.pkl", "wb") as fh:
        pickle.dump(dr.kg, fh, protocol=pickle.HIGHEST_PROTOCOL)
    with open(tmp / "lists.pkl", "wb") as fh:
        pickle.dump(dict(node_list=list(dr.node_list), edge_list=list(dr.edge_list)), fh,
                    protocol=pickle.HIGHEST_PROTOCOL)
    np.save(tmp / "node_emb.npy", _rows(dr.node_embeddings, dim))
    np.save(tmp / "edge_emb.npy", _rows(dr.edge_embeddings, dim))
    faiss.write_index(dr.node_faiss_index, str(tmp / "node.index"))
    faiss.write_index(dr.edge_faiss_index, str(tmp / "edge.index"))
    maps = dict(edge_faiss_id_to_list_idx=dict(d["edge_faiss_id_to_list_idx"]),
                node_faiss_id_to_list_idx=dict(d["node_faiss_id_to_list_idx"]),
                text_faiss_id_to_list_idx=dict(d.get("text_faiss_id_to_list_idx") or {}),
                node_id_to_attr_id=dict(dr.node_id_to_attr_id),
                node_id_to_file_id=dict(dr.node_id_to_file_id),
                text_id_to_node_name=dict(dr.text_id_to_node_name),
                entity_to_id=dict(dr.entity_to_id))
    with open(tmp / "maps.pkl", "wb") as fh:
        pickle.dump(maps, fh, protocol=pickle.HIGHEST_PROTOCOL)
    with open(tmp / "text.pkl", "wb") as fh:
        pickle.dump(d["text_dict"], fh, protocol=pickle.HIGHEST_PROTOCOL)
    np.save(tmp / "text_emb.npy", _rows(d["text_embeddings"], d["text_faiss_index"].d))
    faiss.write_index(d["text_faiss_index"], str(tmp / "text.index"))
    with open(tmp / "passages.pkl", "wb") as fh:
        pickle.dump(passages, fh, protocol=pickle.HIGHEST_PROTOCOL)
    info = dict(meta or {}, time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                nodes=dr.kg.number_of_nodes(), edges=dr.kg.number_of_edges(),
                node_list=len(dr.node_list), edge_list=len(dr.edge_list),
                node_index=int(dr.node_faiss_index.ntotal), edge_index=int(dr.edge_faiss_index.ntotal))
    (tmp / "meta.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    man = write_manifest(tmp, list(FILES))
    if directory.exists():
        shutil.rmtree(directory)
    tmp.rename(directory)
    return man


def load(directory, verify=True):
    """-> (data dict for the DeepRefine constructor, maps, passages, meta)."""
    import faiss
    directory = Path(directory)
    if verify:
        verify_manifest(directory)
    with open(directory / "kg.pkl", "rb") as fh:
        kg = pickle.load(fh)
    with open(directory / "lists.pkl", "rb") as fh:
        lists = pickle.load(fh)
    with open(directory / "maps.pkl", "rb") as fh:
        maps = pickle.load(fh)
    with open(directory / "text.pkl", "rb") as fh:
        text_dict = pickle.load(fh)
    with open(directory / "passages.pkl", "rb") as fh:
        passages = pickle.load(fh)
    node_emb = np.load(directory / "node_emb.npy")
    edge_emb = np.load(directory / "edge_emb.npy")
    text_emb = np.load(directory / "text_emb.npy")
    data = dict(KG=kg, node_list=list(lists["node_list"]), edge_list=list(lists["edge_list"]),
                node_embeddings=[r for r in node_emb], edge_embeddings=[r for r in edge_emb],
                text_dict=text_dict, text_embeddings=[r for r in text_emb],
                node_faiss_index=faiss.read_index(str(directory / "node.index")),
                edge_faiss_index=faiss.read_index(str(directory / "edge.index")),
                text_faiss_index=faiss.read_index(str(directory / "text.index")),
                edge_faiss_id_to_list_idx=dict(maps["edge_faiss_id_to_list_idx"]),
                node_faiss_id_to_list_idx=dict(maps["node_faiss_id_to_list_idx"]))
    if maps.get("text_faiss_id_to_list_idx"):
        data["text_faiss_id_to_list_idx"] = dict(maps["text_faiss_id_to_list_idx"])
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    return data, maps, passages, meta


def restore_bookkeeping(dr, maps):
    """After DeepRefine(data=...) ran on a snapshot: put back what its
    constructor recomputes from the (passage-free) KG."""
    dr.node_id_to_attr_id = dict(maps["node_id_to_attr_id"])
    dr.node_id_to_file_id = dict(maps["node_id_to_file_id"])
    dr.text_id_to_node_name = dict(maps["text_id_to_node_name"])
    dr.entity_to_id = dict(maps["entity_to_id"])


# ---------------------------------------------------------------- source data
def ensure_idmap(index, vectors):
    """DeepRefine adds and removes by id, which needs an IndexIDMap. A plain
    index (as in small test data) is rebuilt as IndexIDMap(flat, same metric)
    with ids = positions; an IndexIDMap is returned unchanged."""
    import faiss
    if isinstance(index, (faiss.IndexIDMap, faiss.IndexIDMap2)):
        return index
    flat = (faiss.IndexFlatIP(index.d) if index.metric_type == faiss.METRIC_INNER_PRODUCT
            else faiss.IndexFlatL2(index.d))
    ix = faiss.IndexIDMap(flat)
    vec = np.ascontiguousarray(_rows(vectors, index.d), dtype=np.float32)
    if len(vec):
        ix.add_with_ids(vec, np.arange(len(vec), dtype=np.int64))
    return ix


def prepare_source(data):
    """The atlas_rag / REAfiner retrieval data dict, shaped for DeepRefine:
    embeddings as lists of rows (DeepRefine appends to them), indexes as
    IndexIDMap. The input dict is not modified; the KG is copied."""
    out = dict(data)
    out["KG"] = data["KG"].copy()
    out["node_list"] = list(data["node_list"])
    out["edge_list"] = list(data["edge_list"])
    for key in ("node_embeddings", "edge_embeddings", "text_embeddings"):
        out[key] = [np.asarray(r) for r in data[key]]
    out["node_faiss_index"] = ensure_idmap(data["node_faiss_index"], data["node_embeddings"])
    out["edge_faiss_index"] = ensure_idmap(data["edge_faiss_index"], data["edge_embeddings"])
    out["text_faiss_index"] = ensure_idmap(data["text_faiss_index"], data["text_embeddings"])
    return out


def passage_info(kg):
    """Passage nodes and Source edges of a source KG (DeepRefine drops them;
    the export puts them back)."""
    nodes = {n: dict(a) for n, a in kg.nodes(data=True) if a.get("type") == "passage"}
    source_edges = [(u, v, dict(a)) for u, v, a in kg.edges(data=True) if a.get("type") == "Source"]
    template = dict(source_edges[0][2]) if source_edges else {"relation": "mention in", "type": "Source"}
    return dict(nodes=nodes, source_edges=source_edges, source_edge_template=template)


# ---------------------------------------------------------------- diff / check
def _triples(kg):
    out = {}
    for u, v, a in kg.edges(data=True):
        out[(u, v)] = a.get("relation")
    return out


def diff(before_dir, after_dir):
    """Changes from snapshot `before_dir` to `after_dir`, by name:
    -> dict(added_nodes, removed_nodes, added_edges, removed_edges, relation_changed)."""
    with open(Path(before_dir) / "kg.pkl", "rb") as fh:
        a = pickle.load(fh)
    with open(Path(after_dir) / "kg.pkl", "rb") as fh:
        b = pickle.load(fh)

    def name(g, n):
        return g.nodes[n].get("id", n) if n in g else n

    ta, tb = _triples(a), _triples(b)
    added = sorted(set(tb) - set(ta))
    removed = sorted(set(ta) - set(tb))
    changed = sorted(k for k in set(ta) & set(tb) if ta[k] != tb[k])
    return dict(
        added_nodes=[dict(key=n, name=name(b, n)) for n in sorted(set(b.nodes) - set(a.nodes))],
        removed_nodes=[dict(key=n, name=name(a, n)) for n in sorted(set(a.nodes) - set(b.nodes))],
        added_edges=[dict(head=name(b, u), relation=tb[(u, v)], tail=name(b, v), head_key=u, tail_key=v)
                     for u, v in added],
        removed_edges=[dict(head=name(a, u), relation=ta[(u, v)], tail=name(a, v), head_key=u, tail_key=v)
                       for u, v in removed],
        relation_changed=[dict(head=name(b, u), tail=name(b, v), before=ta[(u, v)], after=tb[(u, v)],
                               head_key=u, tail_key=v) for u, v in changed])


def check(directory):
    """Consistency of one snapshot: KG edges vs edge_list, list lengths vs
    embeddings vs faiss ntotal, the faiss id maps. -> dict of findings."""
    data, maps, _p, _m = load(directory, verify=False)
    kg = data["KG"]
    el = data["edge_list"]
    kg_edges = set(kg.edges())
    out = dict(
        edge_list=len(el), kg_edges=len(kg_edges),
        edge_list_not_in_kg=sum(1 for e in el if tuple(e) not in kg_edges),
        kg_edges_not_in_edge_list=len(kg_edges - {tuple(e) for e in el}),
        edge_list_duplicates=len(el) - len(set(map(tuple, el))),
        edge_rows_vs_list=len(data["edge_embeddings"]) - len(el),
        edge_index_vs_list=int(data["edge_faiss_index"].ntotal) - len(el),
        edge_map_vs_list=len(maps["edge_faiss_id_to_list_idx"]) - len(el),
        edge_map_positions_ok=sorted(maps["edge_faiss_id_to_list_idx"].values()) == list(range(len(el))),
        node_list=len(data["node_list"]), kg_nodes=kg.number_of_nodes(),
        node_list_not_in_kg=sum(1 for n in data["node_list"] if n not in kg),
        node_index_vs_list=int(data["node_faiss_index"].ntotal) - len(data["node_list"]),
        node_map_positions_ok=sorted(maps["node_faiss_id_to_list_idx"].values())
        == list(range(len(data["node_list"]))),
    )
    out["consistent"] = (out["edge_list_not_in_kg"] == 0 and out["kg_edges_not_in_edge_list"] == 0
                         and out["edge_list_duplicates"] == 0 and out["edge_rows_vs_list"] == 0
                         and out["edge_index_vs_list"] == 0 and out["edge_map_vs_list"] == 0
                         and out["edge_map_positions_ok"] and out["node_list_not_in_kg"] == 0
                         and out["node_index_vs_list"] == 0 and out["node_map_positions_ok"])
    return out
