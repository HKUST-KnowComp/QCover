"""HotpotQA data for the step-2 run: deduplicated benchmark, extended set, retrieval precompute.

    PYTHONPATH=src:third_party python experiments/hotpot_data.py bench        # offline: hotpotqa_944 + hotpotqa_ext_536
    PYTHONPATH=src:third_party python experiments/hotpot_data.py estimate     # offline: tokens the precompute embeds
    PYTHONPATH=src:third_party python experiments/hotpot_data.py precompute   # embedding API (through the call cache)
    PYTHONPATH=src:third_party python experiments/hotpot_data.py verify       # offline: load_retrieval_data("hotpotqa")

bench       data/benchmarks/hotpotqa_944.json: the 1000 rows of the benchmark (REAfiner / AutoGraph-R1 hotpotqa.json,
            identical to DeepRefine's copy up to whitespace) with repeated _ids dropped (first occurrence kept: 944).
            data/benchmarks/hotpotqa_ext_536.json: HotpotQA train v1.1 + dev distractor questions outside the benchmark
            whose supporting_facts paragraphs all are corpus passages up to whitespace (ext_1447's rule), with a
            `split` field. Ids next to each (*_ids.txt).
precompute  DeepRefine's benchmark call (benchmark/autograph/benchmarking_graph_refiner.py line 237): DeepRefine's
            atlas_rag create_embeddings_and_index over data/kg/hotpotqa_output (kg_graphml/hotpotqa_graph.graphml
            linked to data/kg/graphml/), Qwen/Qwen3-Embedding-0.6B (qcover's cached encoder), events / concepts off,
            normalize_embeddings False, batch 256, flat indexes -- as the 2wiki precompute (IndexIDMap(IndexFlatIP)).
"""
from __future__ import annotations

import json
import os
import pickle
import re
import sys
import time
from collections import Counter
from pathlib import Path

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import hotpot_check as HC  # noqa: E402

DATA = config.data_root()
BENCH_OUT = DATA / "benchmarks" / "hotpotqa_944.json"
EXT_OUT = DATA / "benchmarks" / "hotpotqa_ext_536.json"
WORK = DATA / "kg" / "hotpotqa_output"
GRAPHML = DATA / "kg" / "graphml" / "hotpotqa_graph.graphml"
ENCODER = "Qwen/Qwen3-Embedding-0.6B"
OUT = REPO / "runs" / "hotpot" / "data"


def _write(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)
    p.with_name(p.stem + "_ids.txt").write_text("".join(q["_id"] + "\n" for q in rows), encoding="utf-8")


def bench():
    rows = json.load(open(HC.BENCH["REAfiner"], encoding="utf-8"))
    seen, out = set(), []
    for q in rows:
        if q["_id"] not in seen:
            seen.add(q["_id"])
            out.append(q)
    corpus = json.load(open(HC.CORPUS["REAfiner"], encoding="utf-8"))
    cpar = {(t, HC.para(s)) for t, s in corpus.items()}
    ext, ids = [], set()
    for split, p in HC.HQA.items():
        for q in json.load(open(p, encoding="utf-8")):
            if q["_id"] in seen or q["_id"] in ids:
                continue
            gold = list(dict.fromkeys(t for t, _i in q["supporting_facts"]))
            ctx = {t: s for t, s in q["context"]}
            if gold and all(t in corpus for t in gold) and all((t, HC.para(ctx.get(t, []))) in cpar for t in gold):
                ids.add(q["_id"])
                ext.append(dict(q, split=split))
    _write(BENCH_OUT, out)
    _write(EXT_OUT, ext)
    info = dict(bench=len(out), bench_rows=len(rows), bench_type=Counter(q["type"] for q in out),
                ext=len(ext), ext_split_type=Counter("%s|%s" % (q["split"], q["type"]) for q in ext),
                sha256={p.name: HC.sha(p) for p in (BENCH_OUT, BENCH_OUT.with_name(BENCH_OUT.stem + "_ids.txt"), EXT_OUT,
                                                     EXT_OUT.with_name(EXT_OUT.stem + "_ids.txt"))})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bench.json").write_text(json.dumps(info, indent=1, default=dict), encoding="utf-8")
    print(json.dumps(info, indent=1, default=dict))


def strings():
    """The node / edge / passage strings create_embeddings_and_index embeds (same lists, same order)."""
    d = HC.offline_data()
    KG = d["KG"]
    nodes = [KG.nodes[n]["id"] for n in d["node_list"]]
    edges = ["%s %s %s" % (KG.nodes[u]["id"], KG.edges[u, v]["relation"], KG.nodes[v]["id"]) for u, v in d["edge_list"]]
    return nodes, edges, list(d["text_dict"].values())


def estimate():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(HC.CKPT / "tokenizer.json"))       # Qwen2 vocabulary, as Qwen3-Embedding
    out = {}
    for name, xs in zip(("nodes", "edges", "texts"), strings()):
        n = sum(len(e.ids) for e in tok.encode_batch(xs))
        out[name] = dict(strings=len(xs), distinct=len(set(xs)), tokens=n, requests=-(-len(xs) // 256))
    out["tokens"] = sum(v["tokens"] for v in out.values())
    print(json.dumps(out, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "estimate.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def precompute():
    from qcover.refine.rag_eval import AUTOSCHEMAKG
    from qcover.retrievers.encoders import cached_sentence_encoder
    sys.path.insert(0, str(AUTOSCHEMAKG))
    from atlas_rag.vectorstore.create_graph_index import create_embeddings_and_index
    link = WORK / "kg_graphml" / "hotpotqa_graph.graphml"
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(os.path.relpath(GRAPHML, link.parent))
    enc = cached_sentence_encoder()
    t0 = time.time()
    create_embeddings_and_index(sentence_encoder=enc, model_name=ENCODER, working_directory=str(WORK), keyword="hotpotqa",
                                include_concept=False, include_events=False, normalize_embeddings=False,
                                text_batch_size=256, node_and_edge_batch_size=256, use_flat_index=True)
    info = dict(seconds=time.time() - t0, retried=len(enc.retried))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "precompute.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info))
    verify()


def verify():
    import numpy as np

    from qcover.io import data as qdata
    d = qdata.load_retrieval_data("hotpotqa")
    nodes, edges, texts = strings()
    off = HC.offline_data()
    out = dict(node_list=d["node_list"] == off["node_list"], edge_list=d["edge_list"] == off["edge_list"],
               text_dict=d["text_dict"] == off["text_dict"])
    for k, n in (("node", len(nodes)), ("edge", len(edges)), ("text", len(texts))):
        e = np.asarray(d[k + "_embeddings"])
        ix = d[k + "_faiss_index"]
        out[k] = dict(n=n, emb=list(e.shape), index=type(ix).__name__, ntotal=int(ix.ntotal), dim=int(ix.d),
                      norm_min=float(np.linalg.norm(e, axis=1).min()), norm_max=float(np.linalg.norm(e, axis=1).max()))
    files = {p.name: HC.sha(p) for p in sorted((WORK / "precompute").iterdir())}
    out["sha256"] = files
    (OUT / "verify.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"bench": bench, "estimate": estimate, "precompute": precompute, "verify": verify}[sys.argv[1]]()
