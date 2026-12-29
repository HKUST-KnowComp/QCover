"""HippoRAG2 under (F): pipeline checks and attribution, offline (cached reader calls and query embeddings, the local
embedding model for re-encoding; no API call).

    PYTHONPATH=src:third_party python experiments/hipporag2_diag.py check            # part 1, runs/hipporag2/check.json
    PYTHONPATH=src:third_party python experiments/hipporag2_diag.py rows             # corrected EM / F1 per question
    PYTHONPATH=src:third_party python experiments/hipporag2_diag.py replay <ds> <kg> # one KG's questions, resumable
    PYTHONPATH=src:third_party python experiments/hipporag2_diag.py cross <ds>       # original / (F) seeds x graphs

check: for each refined KG of the downstream tables (2wiki (b), (F), (Q); HotpotQA (F), (Q)): list / embedding / index
counts, index rows vs embedding rows, the rows of new and relation-changed edges vs a re-encoding of the current text
(with and without the query prefix), eval directories vs exports, passage links of new nodes, merged relations.
replay: HippoRAG2Retriever exactly as rag_eval builds it, QCOVER_OFFLINE, with the calls recorded: the top-10 must equal
the evaluation's. Report: experiments/hipporag2_report.py.
"""
from __future__ import annotations

import os

if __name__ == "__main__":                       # not on import: partition labels depend on the thread count
    os.environ.setdefault("OMP_NUM_THREADS", "1")   # one thread per forked replay worker
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

from qcover import config  # noqa: E402

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
OUT = REPO / "runs" / "hipporag2"
SEED = config.seed()
EDGE_PREFIX = "Instruct: Given a question, retrieve relevant triplet facts that matches this question.\nQuery: "  # Qwen3Emb.encode
EXPORTS = {("2wiki", "b"): "runs/refine/two_level/step2/runs/b_deeprefine/export",
           ("2wiki", "F"): "runs/batch_full/runs/F/export",
           ("2wiki", "Q"): "runs/bench_driven/runs/bench_deeprefine/export",
           ("hotpotqa", "F"): "runs/hotpot/full/runs/F/export",
           ("hotpotqa", "Q"): "runs/hotpot/full/q/runs/bench_deeprefine/export"}
READER_ENV = "QCOVER_PAPER_READER"


def _jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def spec(ds):
    from qcover.io import datasets
    return datasets.spec(ds)


def load(ds, kg):
    from qcover.io import data as qdata
    from qcover.refine.export import load_export
    if kg == "original":
        return qdata.load_retrieval_data(ds, verify=False)
    s = spec(ds)
    return load_export(REPO / EXPORTS[(ds, kg)], kg_name=s["kg_name"], encoder_model=s["encoder_model"])


class LocalEncoder:
    """The embedding model from the local Hugging Face cache (no API): last-token pooling, left padding, L2-normalised;
    agrees with the stored API vectors to cosine > 0.999."""

    def __init__(self, name="Qwen/Qwen3-Embedding-0.6B"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModel.from_pretrained(name, dtype=torch.float32).to(self.dev).eval()

    def encode(self, texts, batch=32):
        out = []
        for i in range(0, len(texts), batch):
            b = self.tok(texts[i:i + batch], padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.dev)
            with self.torch.no_grad():
                v = self.model(**b).last_hidden_state[:, -1]
            out.append(self.torch.nn.functional.normalize(v, p=2, dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1024), dtype=np.float32)


def unit(a):
    a = np.asarray(a, dtype=np.float32)
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def edge_text(kg, e):
    return "%s %s %s" % (kg.nodes[e[0]]["id"], kg.edges[e]["relation"], kg.nodes[e[1]]["id"])


def changes(orig, data):
    """(positions of new edges, positions of edges whose relation changed) in data's edge_list."""
    kg0, kg = orig["KG"], data["KG"]
    new, chg = [], []
    for i, e in enumerate(data["edge_list"]):
        if not kg0.has_edge(*e):
            new.append(i)
        elif kg0.edges[e]["relation"] != kg.edges[e]["relation"]:
            chg.append(i)
    return new, chg


def index_rows(ix):
    import faiss
    inner = faiss.downcast_index(ix.index) if hasattr(ix, "index") else ix
    if hasattr(inner, "reconstruct_n") and type(inner).__name__.startswith("IndexFlat"):
        return inner.reconstruct_n(0, inner.ntotal)
    return None


def fixed_rows(ds, kg, data=None, orig=None, enc=None):
    """Document-side vectors (no query prefix, as the original precompute) of the new and changed edges' current text;
    cached in runs/hipporag2/fixed."""
    p = OUT / "fixed" / ("%s_%s.npz" % (ds, kg))
    if p.exists():
        z = np.load(p)
        return z["pos"], z["vec"]
    new, chg = changes(orig, data)
    pos = np.array(sorted(new + chg), dtype=np.int64)
    texts = [edge_text(data["KG"], data["edge_list"][i]) for i in pos]
    vec = enc.encode(texts).astype(np.float32)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, pos=pos, vec=vec)
    return pos, vec


# ---------------------------------------------------------------- part 1
def check_counts(orig, data):
    import faiss

    from qcover.refine.export import validate
    out = dict(problems=validate(data))
    for key, lst, emb, ix in (("node", data["node_list"], data["node_embeddings"], data["node_faiss_index"]),
                              ("edge", data["edge_list"], data["edge_embeddings"], data["edge_faiss_index"]),
                              ("text", list(data["text_dict"]), data["text_embeddings"], data["text_faiss_index"])):
        rows = np.stack([np.asarray(r) for r in emb])
        ir = index_rows(ix)
        norms = np.linalg.norm(rows, axis=1)
        out[key] = dict(list=len(lst), emb=len(emb), index=int(ix.ntotal), index_type=type(ix).__name__,
                        ids_contiguous=bool(np.array_equal(faiss.vector_to_array(ix.id_map), np.arange(len(lst)))),
                        row_norm_min=float(norms.min()), row_norm_max=float(norms.max()),
                        index_vs_row_max_diff=None if ir is None else float(np.abs(ir - unit(rows)).max()))
    return out


def check_vectors(ds, kg, orig, data, enc):
    from qcover.cache import CachedEncoder, CallCache, MissingRecording
    new, chg = changes(orig, data)
    rng = np.random.default_rng(SEED)
    pick = lambda xs: [int(x) for x in rng.choice(xs, min(20, len(xs)), replace=False)] if xs else []  # noqa: E731
    sn, sc = pick(new), pick(chg)
    k1, e1 = data["KG"], data["edge_list"]
    rows = unit(np.stack([np.asarray(r) for r in data["edge_embeddings"]]))
    pos0 = {tuple(e): i for i, e in enumerate(orig["edge_list"])}
    rows0 = orig["edge_embeddings"]

    def row(i):
        return rows[i]
    cached = CachedEncoder(None, spec(ds)["encoder_model"], CallCache())
    out = dict(new_edges=len(new), changed_edges=len(chg), samples={})
    for lab, s in (("new", sn), ("changed", sc)):
        texts = [edge_text(k1, e1[i]) for i in s]
        doc, pre = enc.encode(texts), enc.encode([EDGE_PREFIX + t for t in texts])
        r = np.stack([row(i) for i in s])
        d = dict(n=len(s), cos_vs_current_no_prefix=_stats((r * doc).sum(1)), cos_vs_current_with_prefix=_stats((r * pre).sum(1)))
        hits, diffs = 0, []
        for i, t in zip(s, texts):
            try:
                v = unit(cached.encode([t], query_type="edge")[0])
            except MissingRecording:
                continue
            hits += 1
            diffs.append(float((row(i) * v).sum()))
        d["cached_query_type_edge"] = dict(hits=hits, cos_vs_row_min=min(diffs) if diffs else None)
        if lab == "changed":
            old = ["%s %s %s" % (k1.nodes[e1[i][0]]["id"], orig["KG"].edges[e1[i]]["relation"], k1.nodes[e1[i][1]]["id"]) for i in s]
            d["cos_vs_old_text_no_prefix"] = _stats((r * enc.encode(old)).sum(1))
            d["cos_vs_old_text_with_prefix"] = _stats((r * enc.encode([EDGE_PREFIX + t for t in old])).sum(1))
            r0 = unit(np.stack([np.asarray(rows0[pos0[tuple(e1[i])]]) for i in s]))
            d["cos_vs_original_row"] = _stats((r * r0).sum(1))
        out["samples"][lab] = d
    # unchanged edges: the row must be the original's; control of the local encoder on 200 of them
    same = [i for i in range(len(e1)) if tuple(e1[i]) in pos0 and i not in set(chg)]
    diff = max(float(np.abs(rows[i] - unit(np.asarray(rows0[pos0[tuple(e1[i])]]))).max()) for i in same)
    ctl = [int(x) for x in rng.choice(same, 200, replace=False)]
    texts = [edge_text(k1, e1[i]) for i in ctl]
    c = np.stack([row(i) for i in ctl])
    out["unchanged"] = dict(n=len(same), row_vs_original_max_diff=diff,
                            cos_vs_current_no_prefix=_stats((c * enc.encode(texts)).sum(1)),
                            cos_vs_current_with_prefix=_stats((c * enc.encode([EDGE_PREFIX + t for t in texts])).sum(1)))
    # new nodes: _insert_edge encodes names with query_type="node", which has no prefix
    kg0 = orig["KG"]
    nn = [i for i, n in enumerate(data["node_list"]) if n not in kg0]
    sn2 = [int(x) for x in rng.choice(nn, min(20, len(nn)), replace=False)]
    nr = unit(np.stack([np.asarray(data["node_embeddings"][i]) for i in sn2]))
    names = [str(k1.nodes[data["node_list"][i]]["id"]) for i in sn2]
    out["new_nodes"] = dict(n=len(nn), sample_cos_vs_current_no_prefix=_stats((nr * enc.encode(names)).sum(1)))
    # every new / changed edge
    pos, vec = fixed_rows(ds, kg, data, orig, enc)
    all_cos = (rows[pos] * vec).sum(1)
    out["all_changed_rows_vs_no_prefix"] = _stats(all_cos)
    return out


def _stats(x):
    x = np.asarray(x, dtype=float)
    return dict(n=int(len(x)), min=float(x.min()), mean=float(x.mean()), max=float(x.max())) if len(x) else dict(n=0)


def check_links(ds, orig, data):
    """Passage links of the new nodes; HippoRAG2's graph (entity + passage nodes), original vs refined."""
    kg0, kg = orig["KG"], data["KG"]
    text_ids = list(data["text_dict"])
    tset = set(text_ids)

    def shape(k, d):
        g = k.subgraph(list(d["node_list"]) + list(d["text_dict"]))
        types = Counter(a.get("type") for _u, _v, a in g.edges(data=True))
        ptype = Counter(a.get("type") for _n, a in g.nodes(data=True))
        dangling = sum(1 for n in g if g.out_degree(n) == 0 and n not in tset)
        out_d = [g.out_degree(n) for n in g if n not in tset]
        return dict(entity_nodes=ptype["entity"], passage_nodes=ptype["passage"], other_nodes=sum(v for t, v in ptype.items() if t not in ("entity", "passage")),
                    edges=g.number_of_edges(), relation_edges=types["Relation"], source_edges=types["Source"],
                    entity_nodes_without_out_edge=dangling, entity_out_degree_mean=float(np.mean(out_d)))
    new_nodes = [n for n in data["node_list"] if n not in kg0]
    has_src = [n for n in new_nodes if any(v in tset for v in kg.successors(n))]
    no_fid = [n for n in new_nodes if kg.nodes[n].get("file_id") is None]
    name_in = wrong_type = 0
    for n in has_src:
        fid = kg.nodes[n].get("file_id")
        if fid not in data["text_dict"]:
            wrong_type += 1
        elif str(kg.nodes[n]["id"]).lower() in str(data["text_dict"][fid]).lower():
            name_in += 1
    mismatch = sum(1 for n in data["node_list"] if kg.nodes[n].get("file_id") is not None and
                   kg.nodes[n]["file_id"] in tset and not kg.has_edge(n, kg.nodes[n]["file_id"]))
    weights = sum(1 for _u, _v, a in kg.edges(data=True) if "weight" in a)
    return dict(original=shape(kg0, orig), refined=shape(kg, data), new_nodes=len(new_nodes), new_nodes_with_passage=len(has_src),
                new_nodes_without_passage=len(new_nodes) - len(has_src), new_nodes_without_passage_share=(len(new_nodes) - len(has_src)) / max(1, len(new_nodes)),
                new_nodes_file_id_none=len(no_fid), new_nodes_name_in_inherited_passage=name_in, file_id_not_a_passage=wrong_type,
                nodes_with_file_id_but_no_source_edge=mismatch, edges_with_weight_attribute=weights)


def check_merge(orig, data):
    """Merged relations ("old; new"): DiGraph, so no parallel edges; repeated facts by text or by reversed pair."""
    kg0, kg = orig["KG"], data["KG"]
    el = [tuple(e) for e in data["edge_list"]]

    def dup(k, lst):
        texts = Counter(edge_text(k, e) for e in lst)
        names = Counter((k.nodes[u]["id"], k.nodes[v]["id"]) for u, v in lst)
        s = set(lst)
        return dict(edges=len(lst), distinct_pairs=len(s), repeated_fact_text=sum(v - 1 for v in texts.values()),
                    repeated_name_pair=sum(v - 1 for v in names.values()), reversed_pairs=sum(1 for u, v in s if (v, u) in s) // 2,
                    node_names_repeated=sum(v - 1 for v in Counter(k.nodes[n]["id"] for n in k if k.nodes[n].get("type") != "passage").values()))
    merged = [e for e in el if kg0.has_edge(*e) and kg0.edges[e]["relation"] != kg.edges[e]["relation"] and ";" in str(kg.edges[e]["relation"])]
    return dict(original=dup(kg0, [tuple(e) for e in orig["edge_list"]]), refined=dup(kg, el), merged_edges=len(merged),
                merged_max_parts=max([str(kg.edges[e]["relation"]).count(";") + 1 for e in merged], default=0),
                graph_class=type(kg).__name__)


def eval_dirs():
    """{(ds, kg): [(label, dir)]} of the downstream evaluations."""
    import bench_driven as BD
    S3 = BD.patch_s3()
    out = {}
    for kg in ("original", "b", "F", "Q"):
        ds = []
        for split in ("dev", "ext", "test", "dev@20", "ext@20", "test@20"):
            d = S3.base_dir(kg, split)
            ds.append((split, d))
        out[("2wiki", kg)] = ds
    root = REPO / "runs" / "hotpot" / "full" / "eval"
    for kg in ("original", "F", "Q"):
        out[("hotpotqa", kg)] = [("%s@%d" % (s, t), root / ("topn%d" % t) / s / kg) for t in (10, 20) for s in ("bench", "ext")]
    return out


def check_eval():
    from qcover.refine import state as S
    out = []
    sha = {}
    for (ds, kg), p in EXPORTS.items():
        S.verify_manifest(REPO / p)
        m = json.loads((REPO / p / "MANIFEST.json").read_text())
        files = m.get("files", m)
        sha[(ds, kg)] = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:12]
    for (ds, kg), ds_dirs in eval_dirs().items():
        for lab, d in ds_dirs:
            sf = d / "summary.json"
            if not sf.exists():
                out.append(dict(ds=ds, kg=kg, split=lab, dir=str(d.relative_to(REPO)), exists=False))
                continue
            s = json.loads(sf.read_text())
            want = "original" if kg == "original" else EXPORTS[(ds, kg)]
            got = str(s.get("data"))
            out.append(dict(ds=ds, kg=kg, split=lab, dir=str(d.relative_to(REPO)), exists=True, data=got, ok=got.endswith(want),
                            dataset=s.get("dataset"), questions=s.get("questions"), reader_env=s.get("reader_env"), reader_model=s.get("reader_model"),
                            retrievers=s.get("retrievers"), topN=s.get("topN"), errors=s.get("questions_with_errors")))
    return dict(evals=out, manifest_sha={"%s/%s" % k: v for k, v in sha.items()}, distinct_exports=len(set(sha.values())) == len(sha))


def cmd_check():
    enc = LocalEncoder()
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(eval=check_eval(), kgs={})
    originals = {}
    for (ds, kg) in EXPORTS:
        print("check", ds, kg, flush=True)
        orig = originals.setdefault(ds, load(ds, "original"))
        data = load(ds, kg)
        res["kgs"]["%s/%s" % (ds, kg)] = dict(counts=check_counts(orig, data), vectors=check_vectors(ds, kg, orig, data, enc),
                                              links=check_links(ds, orig, data), merge=check_merge(orig, data))
        (OUT / "check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("wrote", OUT / "check.json")


# ---------------------------------------------------------------- part 2: rows
def cmd_rows():
    """Corrected HippoRAG2 EM / F1 per question and KG, under the reports' protocol."""
    OUT.mkdir(parents=True, exist_ok=True)
    R = "HippoRAG2Retriever"

    def pack(rows, kgs, qset, ds, fh):
        qs = set().union(*[set(r) for r in rows.values()])
        for q in sorted(qs):
            rec = dict(ds=ds, qset=qset, qid=q)
            for kg in kgs:
                r = rows[kg].get(q)
                if r:
                    rec[kg] = dict(em=r.get(R + "_em"), f1=r.get(R + "_f1"), ids=r.get(R + "_id"), question=r.get("question"))
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(OUT / "rows.jsonl", "w", encoding="utf-8") as fh:
        import hotpot_full as HF
        c = HF.corrected(10)
        for s in ("bench", "ext"):
            pack({kg: c[(kg, s)] for kg in ("original", "F", "Q")}, ("original", "F", "Q"), s, "hotpotqa", fh)
        import bench_driven as BD
        S3 = BD.patch_s3()
        c, _ = S3.corrected3(splits=("dev", "ext", "test"))
        for s in ("dev", "ext", "test"):
            pack({kg: c[(kg, s)] for kg in ("original", "F", "Q")}, ("original", "F", "Q"), s, "2wiki", fh)
    print("rows", sum(1 for _ in open(OUT / "rows.jsonl", encoding="utf-8")))


# ---------------------------------------------------------------- part 2: replay
class FastPR:
    """networkx 3.4 pagerank's power iteration (same formula, same stop rule) with the graph matrix built once."""

    def __init__(self, g):
        import networkx as nx
        import scipy as sp
        self.nodes = list(g)
        self.pos = {n: i for i, n in enumerate(self.nodes)}
        a = nx.to_scipy_sparse_array(g, nodelist=self.nodes, weight="weight", dtype=float)
        s = a.sum(axis=1)
        s[s != 0] = 1.0 / s[s != 0]
        self.a = sp.sparse.csr_array(sp.sparse.spdiags(s.T, 0, *a.shape)) @ a
        self.dangling = np.where(s == 0)[0]

    def vector(self, personalization, alpha=0.99, max_iter=2000, tol=1e-7):
        n = len(self.nodes)
        p = np.zeros(n)
        for k, v in personalization.items():
            i = self.pos.get(k)
            if i is not None:
                p[i] = v
        p /= p.sum()
        x = np.repeat(1.0 / n, n)
        for _ in range(max_iter):
            last = x
            x = alpha * (x @ self.a + x[self.dangling].sum() * p) + (1 - alpha) * p
            if np.abs(x - last).sum() < n * tol:
                return x
        raise RuntimeError("no convergence")

    def __call__(self, g, personalization=None, alpha=0.99, max_iter=2000, tol=1e-7):
        return dict(zip(self.nodes, map(float, self.vector(personalization, alpha, max_iter, tol))))


class ProxyIndex:
    def __init__(self, ix, log):
        self.ix, self.log = ix, log

    def search(self, x, k):
        d, i = self.ix.search(x, k)
        self.log.append(int(i[0][0]))
        return d, i


class ProxyLLM:
    def __init__(self, inner, log):
        self.inner, self.log = inner, log

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def filter_triples_with_entity_event(self, q, facts):
        o = self.inner.filter_triples_with_entity_event(q, facts)
        self.log["raw"] = o
        return o


def make_retriever(ds, data):
    """HippoRAG2Retriever as rag_eval builds it (offline: every call is a cache replay); filter / search recorded."""
    from qcover.refine.rag_eval import AUTOSCHEMAKG, qcover_openai_client, reader_endpoint
    sys.path.insert(0, str(AUTOSCHEMAKG))
    from atlas_rag.llm_generator import LLMGenerator
    from atlas_rag.llm_generator.generation_config import GenerationConfig
    from atlas_rag.retriever import hipporag2 as H2
    from atlas_rag.retriever.inference_config import InferenceConfig

    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient
    from qcover.retrievers.encoders import cached_sentence_encoder
    model, _b, _k, extra = reader_endpoint(READER_ENV)
    stats = Counter()
    client = LLMClient(None, CallCache(), open(os.devnull, "w", encoding="utf-8"))
    cfg = GenerationConfig()
    cfg.chat_template_kwargs = {"enable_thinking": False}
    reader = LLMGenerator(client=qcover_openai_client(client, extra, stats, threading.local(), 0), model_name=model, default_config=cfg)
    r = H2.HippoRAG2Retriever(reader, cached_sentence_encoder(), data, inference_config=InferenceConfig(keyword=spec(ds)["label"]))
    fp = FastPR(r.KG)
    H2.nx = SimpleNamespace(pagerank=fp)
    return r, fp, stats, H2


def gold_keys(q_titles, text_dict):
    tn = lambda t: " ".join(str(t).replace(",", " ").lower().split())  # noqa: E731
    by = {}
    for k, v in text_dict.items():
        by.setdefault(tn(str(v).split(":", 1)[0]), k)
    return [by.get(tn(t)) for t in q_titles]


def question_index(ds):
    if ds == "hotpotqa":
        out = {}
        for s in ("bench", "ext"):
            out.update({q["_id"]: q for q in _jsonl(REPO / "runs" / "hotpot" / "full" / ("questions_%s.jsonl" % s))})
        return out
    import bench_driven as BD
    return BD.patch_s3().questions3()


def replay_one(st, q):
    r, fp = st["r"], st["fp"]
    query = q["question"]
    st["flog"].clear()
    st["ilog"].clear()
    ids_text, _ids = r.retrieve(query, topN=10)
    # what retrieve() used, recomputed from the same cached vectors
    qv = unit(r.sentence_encoder.encode([query], query_type="edge"))
    scores = r.edge_embeddings @ qv[0]
    top = np.argsort(scores)[-50:][::-1]
    node_dict, text_dict = r.retrieve_personalization_dict(query, topN=r.inference_config.topk_edges, weight_adjust=r.inference_config.weight_adjust)
    raw = st["flog"].get("raw")
    try:
        import json_repair
        facts = json_repair.loads(raw)["fact"]
    except Exception:  # noqa: BLE001
        facts = None
    n_top = len(top)
    mapped = list(st["ilog"])[:len(facts or [])]
    x = fp.vector({**node_dict, **text_dict})
    pass_mass = float(x[st["text_pos"]].sum())
    new_pass = float(x[st["new_pass_pos"]].sum()) if len(st["new_pass_pos"]) else 0.0
    new_nop = float(x[st["new_nop_pos"]].sum()) if len(st["new_nop_pos"]) else 0.0
    rank = {}
    px = x[st["text_pos"]]
    order = np.argsort(-px)
    for i, j in enumerate(order):
        rank[st["text_ids"][j]] = i
    golds = [k for k in gold_keys(sorted({t for t, _ in q["supporting_facts"]}), r.passage_dict) if k]
    tv = np.array([text_dict[k] for k in st["text_ids"]])
    dpr = {st["text_ids"][j]: i for i, j in enumerate(np.argsort(-tv))}
    fix = st.get("fixed")
    rec = dict(qid=q["_id"], top10=[st["by_text"][t] for t in ids_text],
               top50_new=int(st["is_new"][top].sum()), top50_chg=int(st["is_chg"][top].sum()), top50=n_top,
               facts=None if facts is None else len(facts), mapped=mapped,
               mapped_new=int(sum(st["is_new"][i] for i in mapped)), mapped_chg=int(sum(st["is_chg"][i] for i in mapped)),
               seeds=len(node_dict), seed_sum=float(sum(node_dict.values())), text_sum=float(tv.sum()),
               seeds_new=int(sum(1 for n in node_dict if n in st["new_nodes"])),
               seed_scores={k: float(v) for k, v in node_dict.items()}, pass_mass=pass_mass, new_pass_mass=new_pass, new_nop_mass=new_nop,
               gold=golds, gold_rank=[rank.get(k) for k in golds], gold_dpr=[dpr.get(k) for k in golds])
    if facts:
        texts = {st["etext"](int(i)): int(i) for i in top}
        cand = [texts.get("%s %s %s" % tuple(f[:3])) if isinstance(f, (list, tuple)) and len(f) >= 3 else None for f in facts]
        rec["cand"] = cand
        rec["map_exact"] = sum(1 for c, m in zip(cand, mapped) if c is not None and c == m)
        rec["map_cand_new"] = sum(1 for c in cand if c is not None and st["is_new_or_chg"][c])
        rec["map_cand_new_exact"] = sum(1 for c, m in zip(cand, mapped) if c is not None and c == m and st["is_new_or_chg"][c])
    if fix is not None:
        fs = fix["rows"] @ qv[0]
        ft = np.argsort(fs)[-50:][::-1]
        rec.update(fix_top50_new=int(st["is_new"][ft].sum()), fix_top50_chg=int(st["is_chg"][ft].sum()), fix_top50_overlap=len(set(top.tolist()) & set(ft.tolist())))
        if facts:
            ms = []
            for f in facts:
                ms.append(int(fix["index"].search(r.sentence_encoder.encode(["%s %s %s" % tuple(f[:3])], query_type="search").astype(np.float32), 1)[1][0][0])
                          if isinstance(f, (list, tuple)) and len(f) >= 3 else -1)
            rec["fix_mapped"] = ms
    return rec


_ST = {}


def _work(q):
    try:
        return replay_one(_ST, q)
    except Exception as exc:  # noqa: BLE001
        return dict(qid=q["_id"], error=type(exc).__name__ + ": " + str(exc)[:300])


def cmd_replay(ds, kg, workers=4):
    import multiprocessing as mp

    import faiss
    os.environ["QCOVER_OFFLINE"] = "1"
    OUT.joinpath("replay").mkdir(parents=True, exist_ok=True)
    p = OUT / "replay" / ("%s_%s.jsonl" % (ds, kg))
    done = {r["qid"] for r in _jsonl(p) if not r.get("error")} if p.exists() else set()
    rows = _jsonl(OUT / "rows.jsonl")
    index = question_index(ds)
    want = sorted({r["qid"] for r in rows if r["ds"] == ds} - done)
    print(ds, kg, "questions", len(want), flush=True)
    orig = load(ds, "original")
    data = orig if kg == "original" else load(ds, kg)
    for key in ("node_embeddings", "text_embeddings"):
        data[key] = np.stack([np.asarray(v) for v in data[key]])
    r, fp, stats, _h = make_retriever(ds, data)
    flog, ilog = {}, []
    r.llm_generator = ProxyLLM(r.llm_generator, flog)
    r.edge_faiss_index = ProxyIndex(r.edge_faiss_index, ilog)
    n_e = len(r.edge_list)
    new, chg = changes(orig, data) if kg != "original" else ([], [])
    is_new, is_chg = np.zeros(n_e, bool), np.zeros(n_e, bool)
    is_new[new], is_chg[chg] = True, True
    kg0, g = orig["KG"], r.KG
    tids = r.text_id_list
    tset = set(tids)
    new_nodes = {n for n in r.node_list if n not in kg0}
    new_pass = [fp.pos[n] for n in new_nodes if any(v in tset for v in g.successors(n))]
    new_nop = [fp.pos[n] for n in new_nodes if not any(v in tset for v in g.successors(n))]
    etexts = {}

    def etext(i):
        if i not in etexts:
            etexts[i] = edge_text(g, r.edge_list[i])
        return etexts[i]
    _ST.update(r=r, fp=fp, flog=flog, ilog=ilog, is_new=is_new, is_chg=is_chg, is_new_or_chg=is_new | is_chg, new_nodes=new_nodes,
               text_ids=tids, text_pos=np.array([fp.pos[t] for t in tids]), new_pass_pos=np.array(new_pass, dtype=int), new_nop_pos=np.array(new_nop, dtype=int),
               by_text={v: k for k, v in r.text_id_to_node_name.items()}, etext=etext)
    if kg != "original":
        pos, vec = fixed_rows(ds, kg)
        rows_f = np.array(r.edge_embeddings, dtype=np.float32)
        rows_f[pos] = vec
        ixf = faiss.IndexFlatIP(rows_f.shape[1])
        ixf.add(unit(rows_f))
        _ST["fixed"] = dict(rows=unit(rows_f), index=ixf)
    qs = [index[q] for q in want]
    with open(p, "a", encoding="utf-8") as fh, mp.get_context("fork").Pool(workers) as pool:
        for i, rec in enumerate(pool.imap_unordered(_work, qs, chunksize=8)):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 100 == 0:
                fh.flush()
                print(ds, kg, i, "/", len(qs), flush=True)
    print("done", ds, kg, flush=True)


def _cross_one(q):
    st = _ST
    a, b, tv = q["orig"], q["ref"], q["text"]
    out = dict(qid=q["qid"])
    for lab, seeds, fp in (("o_o", a, st["fp0"]), ("o_r", a, st["fp1"]), ("r_o", b, st["fp0"]), ("r_r", b, st["fp1"])):
        if not seeds:                       # retrieve(): the filter kept nothing -> passages by similarity, no PageRank
            order = sorted(range(len(tv)), key=lambda i: -tv[i])[:10]
        else:
            x = fp.vector({**seeds, **dict(zip(st["tids"], tv))})
            pos = st["tpos0"] if fp is st["fp0"] else st["tpos1"]
            order = sorted(range(len(pos)), key=lambda i: -x[pos[i]])[:10]
        out[lab] = [st["tids"][i] for i in order]
    return out


def cmd_cross(ds, kg="F", workers=4):
    """Seeds x graph (no reader): PPR with original / refined seeds on the original / refined graph, passage personalization
    as replayed; top-10 of each. o_o and r_r must equal the replays."""
    import multiprocessing as mp

    os.environ["QCOVER_OFFLINE"] = "1"
    from qcover.refine.rag_eval import AUTOSCHEMAKG
    sys.path.insert(0, str(AUTOSCHEMAKG))
    from atlas_rag.retriever import hipporag2 as H2

    from qcover.retrievers.encoders import cached_sentence_encoder
    r0 = {r["qid"]: r for r in _jsonl(OUT / "replay" / ("%s_original.jsonl" % ds)) if not r.get("error")}
    r1 = {r["qid"]: r for r in _jsonl(OUT / "replay" / ("%s_%s.jsonl" % (ds, kg))) if not r.get("error")}
    orig, data = load(ds, "original"), load(ds, kg)
    ty = list(orig["text_dict"])
    assert ty == list(data["text_dict"])
    g0 = orig["KG"].subgraph(list(orig["node_list"]) + ty)
    g1 = data["KG"].subgraph(list(data["node_list"]) + ty)
    fp0, fp1 = FastPR(g0), FastPR(g1)
    emb = np.stack([np.asarray(v) for v in orig["text_embeddings"]])
    enc = cached_sentence_encoder()
    index = question_index(ds)
    _ST.update(fp0=fp0, fp1=fp1, tids=ty, tpos0=np.array([fp0.pos[t] for t in ty]), tpos1=np.array([fp1.pos[t] for t in ty]))
    jobs = []
    for q in sorted(set(r0) & set(r1)):
        s = emb @ enc.encode([index[q]["question"]], query_type="passage")[0]
        jobs.append(dict(qid=q, orig=r0[q]["seed_scores"], ref=r1[q]["seed_scores"], text=H2.min_max_normalize(s)))
    (OUT / "cross").mkdir(exist_ok=True)
    print(ds, kg, "cross", len(jobs), flush=True)
    with open(OUT / "cross" / ("%s_%s.jsonl" % (ds, kg)), "w", encoding="utf-8") as fh, mp.get_context("fork").Pool(workers) as pool:
        for rec in pool.imap_unordered(_cross_one, jobs, chunksize=8):
            fh.write(json.dumps(rec) + "\n")
    print("done", ds, kg, flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        cmd_check()
    elif cmd == "rows":
        cmd_rows()
    elif cmd == "replay":
        cmd_replay(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    elif cmd == "cross":
        cmd_cross(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "F", int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
