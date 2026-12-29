"""Export a refined KG snapshot as ordinary retrieval data (contiguous ids).

DeepRefine keeps its faiss indexes as IndexIDMap with ids that stop being
positions once an edge is deleted (it carries an id -> position map instead).
Retrievers outside DeepRefine (atlas_rag's SimpleGraphRetriever /
SubgraphRetriever / TogV3, qcover.retrievers) read faiss ids as edge_list
positions. export() therefore rebuilds every index from the snapshot's rows
in list order -- ids 0..n-1 = positions -- and puts the passage nodes and their
Source edges back into the KG (as DeepRefine's benchmark script does after
refining). No embedding is recomputed: the rows DeepRefine maintained are
written as they are.

Layout of an export directory (the names atlas_rag's create_embeddings_and_index
uses, with keyword `kg_name`):

    kg.pkl                                              the full DiGraph
    precompute/<kg>_eventFalse_conceptFalse_edge_list.pkl, _node_list.pkl,
               <kg>_original_text_dict_with_node_id.pkl,
               <kg>_eventFalse_conceptFalse_<enc>_{edge,node}_embeddings.pkl,
               <kg>_<enc>_text_embeddings.pkl,
               <kg>_eventFalse_conceptFalse_<enc>_{edge,node}_faiss.index,
               <kg>_text_faiss.index
    MANIFEST.json, export.json

load_export() reads it back into the data dict qcover / atlas_rag retrievers take.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from qcover.io.data import precompute_paths
from qcover.refine import state as S
from qcover.refine.node_source import split_ids


def _index(vectors, metric_ip=True):
    import faiss
    d = vectors.shape[1]
    ix = faiss.IndexIDMap(faiss.IndexFlatIP(d) if metric_ip else faiss.IndexFlatL2(d))
    if len(vectors):
        ix.add_with_ids(np.ascontiguousarray(vectors, dtype=np.float32), np.arange(len(vectors), dtype=np.int64))
    return ix


def _write(data, kg, out_dir, kg_name, encoder_model, info):
    """The files of an export directory: `data`'s lists and rows, indexes rebuilt from the rows in list order."""
    import faiss
    out_dir = Path(out_dir)
    (out_dir / "precompute").mkdir(parents=True, exist_ok=True)
    paths = precompute_paths(out_dir / "precompute", kg_name, encoder_model)
    # rows in list order: a snapshot keeps them aligned with node_list / edge_list
    edge_rows = np.stack(data["edge_embeddings"]) if len(data["edge_embeddings"]) else np.zeros((0, 1))
    node_rows = np.stack(data["node_embeddings"]) if len(data["node_embeddings"]) else np.zeros((0, 1))
    text_rows = np.stack(data["text_embeddings"])
    metric_ip = data["edge_faiss_index"].metric_type == faiss.METRIC_INNER_PRODUCT
    with open(out_dir / "kg.pkl", "wb") as fh:
        pickle.dump(kg, fh, protocol=pickle.HIGHEST_PROTOCOL)
    for key, obj in (("edge_list", list(data["edge_list"])), ("node_list", list(data["node_list"])),
                     ("text_dict", data["text_dict"]),
                     # lists of rows, the type the source pickles have
                     ("edge_embeddings", [r for r in edge_rows]), ("node_embeddings", [r for r in node_rows]),
                     ("text_embeddings", [r for r in text_rows])):
        with open(paths[key], "wb") as fh:
            pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    faiss.write_index(_index(edge_rows, metric_ip), str(paths["edge_faiss_index"]))
    faiss.write_index(_index(node_rows, metric_ip), str(paths["node_faiss_index"]))
    faiss.write_index(_index(text_rows, metric_ip), str(paths["text_faiss_index"]))
    (out_dir / "export.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    S.write_manifest(out_dir, ["kg.pkl", "export.json"] + ["precompute/" + Path(p).name for p in paths.values()])
    return info


def export(snapshot_dir, out_dir, kg_name="2wikimultihopqa", encoder_model="Qwen/Qwen3-Embedding-0.6B"):
    """Write the retrieval data of snapshot `snapshot_dir` to `out_dir`. Returns export.json's dict."""
    data, maps, passages, meta = S.load(snapshot_dir)

    kg = data["KG"].copy()
    for n, attrs in passages["nodes"].items():
        kg.add_node(n, **attrs)
    tmpl = passages["source_edge_template"]
    n_source = 0
    for n in data["node_list"]:
        for fid in split_ids(maps["node_id_to_file_id"].get(n)):
            if fid in passages["nodes"] and n in kg:
                kg.add_edge(n, fid, **tmpl)
                n_source += 1

    info = dict(snapshot=str(snapshot_dir), snapshot_meta=meta, kg_name=kg_name, encoder_model=encoder_model,
                entity_nodes=data["KG"].number_of_nodes(), passage_nodes=len(passages["nodes"]),
                relation_edges=data["KG"].number_of_edges(), source_edges=n_source,
                edge_list=len(data["edge_list"]), node_list=len(data["node_list"]),
                ids="contiguous: faiss id = list position")
    return _write(data, kg, out_dir, kg_name, encoder_model, info)


def load_export(out_dir, kg_name="2wikimultihopqa", encoder_model="Qwen/Qwen3-Embedding-0.6B",
                verify=True):
    """The data dict of an export directory (keys as qcover.io.data.load_retrieval_data)."""
    import faiss
    out_dir = Path(out_dir)
    if verify:
        S.verify_manifest(out_dir)
    paths = precompute_paths(out_dir / "precompute", kg_name, encoder_model)
    with open(out_dir / "kg.pkl", "rb") as fh:
        data = {"KG": pickle.load(fh)}
    for key in ("node_list", "edge_list", "text_dict", "node_embeddings", "edge_embeddings", "text_embeddings"):
        with open(paths[key], "rb") as fh:
            data[key] = pickle.load(fh)
    for key in ("node_faiss_index", "edge_faiss_index", "text_faiss_index"):
        data[key] = faiss.read_index(str(paths[key]))
    return data


def changed_edges(original, data):
    """Positions in data's edge_list of the edges that are new against `original` or whose relation differs."""
    kg0, kg = original["KG"], data["KG"]
    return [i for i, e in enumerate(data["edge_list"])
            if not kg0.has_edge(*e) or kg0.edges[e].get("relation") != kg.edges[e].get("relation")]


def reencode_edges(src_dir, out_dir, original, encoder, kg_name="2wikimultihopqa", encoder_model="Qwen/Qwen3-Embedding-0.6B", batch=256):
    """A copy of export `src_dir` in `out_dir` whose new and relation-changed edges have the vectors of the precompute's
    encoding (see qcover.refine.single_edge): for exports written with query-side edge vectors. The KG, the lists and
    every other row are unchanged. Returns export.json's dict."""
    data = load_export(src_dir, kg_name=kg_name, encoder_model=encoder_model)
    kg = data["KG"]
    pos = changed_edges(original, data)
    texts = ["%s %s %s" % (kg.nodes[u]["id"], kg.edges[u, v]["relation"], kg.nodes[v]["id"]) for u, v in (data["edge_list"][i] for i in pos)]
    rows = list(data["edge_embeddings"])
    for at in range(0, len(pos), batch):
        vecs = np.asarray(encoder.encode(texts[at:at + batch], normalize_embeddings=False))
        for i, v in zip(pos[at:at + batch], vecs):
            rows[i] = v
    data["edge_embeddings"] = rows
    info = dict(json.loads((Path(src_dir) / "export.json").read_text(encoding="utf-8")), source_export=str(src_dir), reencoded_edges=len(pos))
    return _write(data, kg, out_dir, kg_name, encoder_model, info)


def validate(data):
    """Contiguity and alignment of an exported data dict -> list of problems ([] = fine)."""
    probs = []
    kg_edges = set(data["KG"].edges())
    for key, lst, emb, ix in (("edge", data["edge_list"], data["edge_embeddings"], data["edge_faiss_index"]),
                              ("node", data["node_list"], data["node_embeddings"], data["node_faiss_index"])):
        if ix.ntotal != len(lst):
            probs.append("%s index ntotal %d != list %d" % (key, ix.ntotal, len(lst)))
        if len(emb) != len(lst):
            probs.append("%s embeddings %d != list %d" % (key, len(emb), len(lst)))
    missing = [e for e in data["edge_list"] if tuple(e) not in kg_edges]
    if missing:
        probs.append("%d edge_list entries are not KG edges" % len(missing))
    if "edge_faiss_id_to_list_idx" in data:
        probs.append("an id map is present: ids are not contiguous")
    return probs
