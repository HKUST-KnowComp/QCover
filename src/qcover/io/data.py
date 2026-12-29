"""The retrieval-side data dict (what atlas_rag retrievers and DeepRefine take).

Same keys and same file layout as REAfiner's query_gen_exp/kg_data.py cache path
(`_build_from_cache`): the networkx KG from the cache pickle, the pickled
lists / embeddings from precompute/, and the three faiss indexes. Loading never
calls an API; rebuilding the precompute files (atlas_rag's
create_embeddings_and_index) is out of scope here.
"""
from __future__ import annotations

import pickle
from pathlib import Path

from qcover.io import datasets

DATA_KEYS = ("KG", "node_faiss_index", "edge_faiss_index", "text_faiss_index",
             "node_embeddings", "edge_embeddings", "text_embeddings",
             "node_list", "edge_list", "text_dict")
PICKLE_KEYS = ("node_list", "edge_list", "text_dict",
               "node_embeddings", "edge_embeddings", "text_embeddings")
FAISS_KEYS = ("node_faiss_index", "edge_faiss_index", "text_faiss_index")


def precompute_paths(precompute_dir, kg_name, encoder_model) -> dict:
    """The file naming create_graph_index.py uses (events/concepts off)."""
    enc = encoder_model.split("/")[-1]
    pre = Path(precompute_dir)
    stem = kg_name + "_eventFalse_conceptFalse"
    return {
        "node_faiss_index": pre / (stem + "_" + enc + "_node_faiss.index"),
        "edge_faiss_index": pre / (stem + "_" + enc + "_edge_faiss.index"),
        "text_faiss_index": pre / (kg_name + "_text_faiss.index"),
        "node_embeddings": pre / (stem + "_" + enc + "_node_embeddings.pkl"),
        "edge_embeddings": pre / (stem + "_" + enc + "_edge_embeddings.pkl"),
        "text_embeddings": pre / (kg_name + "_" + enc + "_text_embeddings.pkl"),
        "node_list": pre / (stem + "_node_list.pkl"),
        "edge_list": pre / (stem + "_edge_list.pkl"),
        "text_dict": pre / (kg_name + "_original_text_dict_with_node_id.pkl"),
    }


def _pickle(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def dataset_paths(name) -> dict:
    s = datasets.spec(name)
    return precompute_paths(datasets.precompute_dir(name), s["kg_name"], s["encoder_model"])


def load_edge_list(name):
    return _pickle(dataset_paths(name)["edge_list"])


def load_retrieval_data(name, verify=True) -> dict:
    import faiss

    paths = dataset_paths(name)
    missing = [k for k, p in paths.items() if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("retrieval data for %r incomplete, missing %s" % (name, missing))
    kg = datasets.kg_path(name)
    if verify:
        datasets._verified(str(kg), datasets.digests(datasets.spec(name)["sha256"]))
    data = {"KG": _pickle(kg)}
    for key in PICKLE_KEYS:
        data[key] = _pickle(paths[key])
    for key in FAISS_KEYS:
        data[key] = faiss.read_index(str(paths[key]))
    return data
