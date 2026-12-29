"""HotpotQA step 1: data check before any HotpotQA run (offline, no API call).

    PYTHONPATH=src:third_party python experiments/hotpot_check.py     # -> reports/hotpot/step1_check.md

1. Files: the KG (data/kg/kg_hotpotqa.pkl, from AutoGraph-R1's checkpoint graphml), its AutoSchemaKG extraction
   record, the benchmark / corpus copies in REAfiner, AutoGraph-R1 and DeepRefine (sha256), the extractor model.
2. KG size next to 2wiki: entities, passages, relation edges, weighted pairs, components, weighted degree.
3. TripleSources over the extraction record (edges with a source passage); corpus titles that name a KG entity.
4. Benchmark: questions, type / level, the copy DeepRefine's benchmark script reads (benchmark/hotpotqa.json,
   first 1000), whether the corpus is exactly the questions' context paragraphs.
5. Hubs: H_rel+lit with 2wiki's hub degree 15 (and the dataset yaml's 10), weighted-degree quantiles.
6. Extended set: HotpotQA train v1.1 + dev distractor questions outside the benchmark whose supporting_facts
   paragraphs all are corpus passages up to whitespace (ext_1447's rule, cross_eval.covered).
7. Smoke test: paper_eval's five retrievers (DeepRefine's atlas_rag) on retrieval data built offline from the KG with
   a hashed bag-of-words stub encoder and a stub reader (network blocked); 3 benchmark questions each.
Numbers only.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
OUT = REPO / "runs" / "hotpot" / "check"
REP = config.reports_dir() / "hotpot"
REAF = Path(config.env("QCOVER_REAFINER_ROOT", required=True))
AR1 = Path(config.env("QCOVER_AUTOGRAPH_R1_ROOT", required=True))
DR = REPO / "third_party" / "DeepRefine"
CKPT = AR1 / "data/autograph/checkpoints/20260301_010653_qwen2.5-3B-autograph-easy-docsize15-textlinkingFalse-loose/global_step_50/actor/huggingface"
KGDIR = CKPT / "constructed_kg" / "hotpotqa_output"
RECORD = next((KGDIR / "kg_extraction").glob("*.json"), None)
REC_7B = DR / "benchmark/autograph/hotpotqa/kg_extraction/Qwen_Qwen2.5-7B-Instruct_hotpotqa_output_20250810151537_1_in_1.json"
BENCH = {"REAfiner": REAF / "code/benchmark/hotpotqa.json", "AutoGraph-R1": AR1 / "benchmark/hotpotqa.json",
         "DeepRefine": DR / "benchmark/hotpotqa.json"}
CORPUS = {"REAfiner": REAF / "code/benchmark/hotpotqa_corpus.json", "AutoGraph-R1": AR1 / "benchmark/hotpotqa_corpus.json",
          "DeepRefine": DR / "benchmark/hotpotqa_corpus.json"}
KG_INPUT = REAF / "code/benchmark/hotpotqa_corpus_kg_input.json"
HQA = {"train": REAF / "data/train/hotpotqa/hotpot_train_v1.1.json", "dev_distractor": REAF / "data/train/hotpotqa/hotpot_dev_distractor_v1.json"}
HUB_DEGREE_2WIKI = 15
SMOKE_N = 3
DIM = 64


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pkey(text):
    return re.sub(r"\s+", "", text or "")


def para(sents):
    return pkey("".join(sents))


def jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


# ---------------------------------------------------------------- 1. files
def show_path(p):
    """A path as data/MANIFEST.md writes it: under the repo relative, else under its source-checkout variable."""
    p = str(p)
    for root, var in ((AR1 / "data/autograph/checkpoints", "$QCOVER_AUTOGRAPH_R1_ROOT/data/autograph/checkpoints"), (REAF, "$QCOVER_REAFINER_ROOT"),
                      (AR1, "$QCOVER_AUTOGRAPH_R1_ROOT"), (REPO, "")):
        if p.startswith(str(root) + "/"):
            return (var + "/" if var else "") + p[len(str(root)) + 1:]
    return p


def files():
    rows = [("KG（qcover）", REPO / "data/kg/kg_hotpotqa.pkl"), ("KG graphml（AutoGraph-R1 检查点）", KGDIR / "kg_graphml/hotpotqa_graph.graphml"),
            ("抽取记录（该 KG）", RECORD), ("抽取记录（Qwen2.5-7B-Instruct，DeepRefine / AutoGraph benchmark 自带，无 graphml）", REC_7B),
            ("KG 输入语料", KG_INPUT)]
    rows += [("benchmark（%s）" % k, p) for k, p in BENCH.items()] + [("语料（%s）" % k, p) for k, p in CORPUS.items()]
    out = []
    for name, p in rows:
        ok = p is not None and Path(p).exists()
        out.append(dict(name=name, path=show_path(p), exists=ok, sha=sha(p)[:12] if ok else None, size=Path(p).stat().st_size if ok else None))
    cfg = json.loads((CKPT / "config.json").read_text(encoding="utf-8"))
    return out, dict(architectures=cfg.get("architectures"), name_or_path=cfg.get("_name_or_path"), hidden=cfg.get("hidden_size"),
                     layers=cfg.get("num_hidden_layers"), inter=cfg.get("intermediate_size"), heads=cfg.get("num_attention_heads"),
                     weights=(CKPT / "model.safetensors").stat().st_size)


# ---------------------------------------------------------------- 2. / 5. graph, hubs
def graph_stats(name):
    import scipy.sparse as sp

    from qcover import hubs
    from qcover.io import datasets
    g, st = datasets.load(name), datasets.load_store(name)
    A = g.A
    deg = np.asarray(A.sum(axis=1)).ravel()
    ncomp, lab = sp.csgraph.connected_components(A, directed=False)
    sizes = np.bincount(lab)
    q = [50, 75, 90, 95, 99, 99.5, 99.9]
    H = {}
    for hd in sorted({HUB_DEGREE_2WIKI, int(datasets.spec(name)["hub_degree"]), 10, 20}):
        hs = hubs.hub_sets(g, st, hd)
        lit = hubs.literal_mask(g[2])[0]
        H[hd] = dict(H_rel=int(hs["H_rel"].sum()), H_deg=int(hs["H_deg"].sum()), lit=int(lit.sum()),
                     H_rel_lit=int((hs["H_rel"] | lit).sum()))
    tro = hubs.type_relation_objects(st)
    rel = Counter(r for _u, r, _v in st.relations)
    return dict(n=g.meta["n"], relation_edges=g.meta["directed_relation_edges"], self_loops=g.meta["self_loops"],
                pairs=g.meta["unique_pairs"], m=g.meta["m_weighted"], comps=int(ncomp), largest=int(sizes.max()),
                comp_ge2=int((sizes >= 2).sum()), isolated=int((deg == 0).sum()), deg_mean=float(deg.mean()),
                deg_q={str(x): float(np.percentile(deg, x)) for x in q}, deg_max=float(deg.max()),
                top1=float(np.sort(deg)[::-1][max(int(np.ceil(0.01 * len(deg))) - 1, 0)]),
                share_ge={str(t): float((deg >= t).mean()) for t in (10, 15, 20)}, hubs={str(k): v for k, v in H.items()},
                type_rel_objects=len(tro), relations=len(rel), top_rel=rel.most_common(12),
                hub_degree_yaml=int(datasets.spec(name)["hub_degree"]))


# ---------------------------------------------------------------- 3. sources, titles
def offline_data():
    """atlas_rag create_embeddings_and_index's lists (events / concepts off) without the embeddings."""
    from qcover.io import datasets
    KG = pickle.load(open(datasets.kg_path("hotpotqa"), "rb"))
    nodes = list(KG.nodes)
    text_nodes = [n for n in nodes if "passage" in KG.nodes[n]["type"]]
    node_list = [n for n in nodes if "entity" in KG.nodes[n]["type"]]
    ns = set(node_list)
    edge_list = [e for e in KG.edges if e[0] in ns and e[1] in ns]
    text_dict = {t: KG.nodes[t]["id"].strip() for t in text_nodes}
    return dict(KG=KG, node_list=node_list, edge_list=edge_list, text_dict=text_dict)


def name_index(names):
    exact, lower = {}, {}
    for i, n in enumerate(names):
        exact.setdefault(n, i)
        lower.setdefault(str(n).strip().lower(), i)
    return exact, lower


def match(ix, t):
    i = ix[0].get(t)
    return i if i is not None else ix[1].get(str(t).strip().lower())


def sources_stats(data, corpus):
    from qcover.io import datasets
    from qcover.refine.passages import TripleSources
    ts = TripleSources(data, path=RECORD)
    n_src = sum(1 for s in ts.sources if s)
    multi = sum(1 for s in ts.sources if len(s) > 1)
    rec = jsonl(RECORD)
    tvals = set(data["text_dict"].values())
    rec_in = sum(1 for r in rec if r["original_text"] in tvals)
    kg_in = jsonl(KG_INPUT)
    kg_in_text = sum(1 for r in kg_in if r["text"].strip() in tvals)
    tws = {pkey(v) for v in tvals}
    kg_in_ws = sum(1 for r in kg_in if pkey(r["text"]) in tws)
    tn = lambda t: " ".join(t.replace(",", " ").split())  # noqa: E731 -- the KG passages drop the title's commas
    ctn = {tn(t) for t in corpus}
    g = datasets.load("hotpotqa")
    ix = name_index(g.names)
    titles = list(corpus)
    t_node = sum(1 for t in titles if match(ix, t) is not None)
    t_exact = sum(1 for t in titles if t in ix[0])
    # passage text "Title: text" -> its corpus title
    starts = sum(1 for v in data["text_dict"].values() if any(v[:m.start()] in corpus for m in re.finditer(":", v)))
    starts_n = sum(1 for v in data["text_dict"].values() if any(tn(v[:m.start()]) in ctn for m in re.finditer(":", v)))
    return dict(edges=len(data["edge_list"]), with_source=n_src, multi=multi, record_lines=len(rec), record_matched=rec_in,
                passages=len(data["text_dict"]), kg_input=len(kg_in), kg_input_matched=kg_in_text, kg_input_ws=kg_in_ws, title_prefix_norm=starts_n, titles=len(titles), title_node=t_node,
                title_exact=t_exact, passage_title_prefix=starts)


def sources_2wiki():
    from qcover.io import data as qdata
    from qcover.io import datasets
    from qcover.refine.passages import TripleSources
    d = qdata.load_retrieval_data("2wiki")
    ts = TripleSources(d)
    g = datasets.load("2wiki")
    ix = name_index(g.names)
    cps = json.load(open(REAF / "code/benchmark/2wikimultihopqa_corpus.json", encoding="utf-8"))
    titles = [c["title"] for c in cps]
    return dict(edges=len(d["edge_list"]), with_source=sum(1 for s in ts.sources if s), passages=len(d["text_dict"]), titles=len(titles),
                title_node=sum(1 for t in titles if match(ix, t) is not None), title_exact=sum(1 for t in titles if t in ix[0]))


# ---------------------------------------------------------------- 4. benchmark
def bench_stats(corpus):
    B = {k: json.load(open(p, encoding="utf-8")) for k, p in BENCH.items()}
    base, dr = B["REAfiner"], B["DeepRefine"]
    same_ids = [a["_id"] for a in base] == [b["_id"] for b in dr]
    dr_by = {q["_id"]: q for q in dr}
    diff = Counter()
    for q in base:
        o = dr_by.get(q["_id"])
        if o is None:
            diff["missing"] += 1
            continue
        for k in ("question", "answer", "supporting_facts", "type", "level"):
            diff[k] += q[k] != o[k]
        diff["context_exact"] += q["context"] != o["context"]
        diff["context_ws"] += [(t, para(s)) for t, s in q["context"]] != [(t, para(s)) for t, s in o["context"]]
    cpar = {(t, para(s)) for t, s in corpus.items()}
    ctx = {(t, para(s)) for q in base for t, s in q["context"]}
    gold = {(t, para(dict(q["context"]).get(t, []))) for q in base for t, _i in q["supporting_facts"]}
    gold_titles = {t for q in base for t, _i in q["supporting_facts"]}
    dev = {q["_id"]: q for q in json.load(open(HQA["dev_distractor"], encoding="utf-8"))}
    in_dev = sum(1 for q in base if q["_id"] in dev)
    dev_same = sum(1 for q in base if q["_id"] in dev and (q["question"], q["answer"]) == (dev[q["_id"]]["question"], dev[q["_id"]]["answer"])
                   and [(t, para(s)) for t, s in q["context"]] == [(t, para(s)) for t, s in dev[q["_id"]]["context"]])
    C = {k: json.load(open(p, encoding="utf-8")) for k, p in CORPUS.items()}
    cdiff = sum(1 for t in C["REAfiner"] if t not in C["DeepRefine"] or para(C["REAfiner"][t]) != para(C["DeepRefine"][t]))
    idc = Counter(q["_id"] for q in base)
    first = {}
    for q in base:
        first.setdefault(q["_id"], q)
    return dict(n=len(base), n_dr=len(dr), same_ids=same_ids, unique_ids=len(idc), dup_ids=sum(1 for v in idc.values() if v > 1),
                dup_rows_identical=all(q == first[q["_id"]] for q in base), dup_max=max(idc.values()),
                unique_types=Counter(q["type"] for q in first.values()), diff=dict(diff), type=Counter(q["type"] for q in base),
                level=Counter(q["level"] for q in base), type_level=Counter("%s|%s" % (q["type"], q["level"]) for q in base),
                ctx_per_q=Counter(len(q["context"]) for q in base), ctx_paras=len(ctx), corpus=len(cpar), ctx_in_corpus=len(ctx & cpar),
                corpus_in_ctx=len(cpar & ctx), corpus_titles_unique=len(corpus), gold_paras=len(gold), gold_in_corpus=len(gold & cpar),
                gold_titles=len(gold_titles), in_dev=in_dev, dev_same=dev_same, corpus_diff_dr=cdiff,
                sf_per_q=Counter(len({t for t, _i in q["supporting_facts"]}) for q in base))


# ---------------------------------------------------------------- 6. extended set
def ext_stats(corpus):
    cpar = {(t, para(s)) for t, s in corpus.items()}
    bench_ids = {q["_id"] for q in json.load(open(BENCH["REAfiner"], encoding="utf-8"))}
    out, ids = {}, []
    for split, p in HQA.items():
        qs = json.load(open(p, encoding="utf-8"))
        c = Counter()
        for q in qs:
            c["all"] += 1
            if q["_id"] in bench_ids:
                c["bench"] += 1
                continue
            gold = list(dict.fromkeys(t for t, _i in q["supporting_facts"]))
            ctx = {t: s for t, s in q["context"]}
            t_ok = bool(gold) and all(t in corpus for t in gold)
            p_ok = t_ok and all((t, para(ctx.get(t, []))) in cpar for t in gold)
            c["titles_ok"] += t_ok
            if p_ok:
                c["ok"] += 1
                c["ok|%s" % q["type"]] += 1
                c["ok|%s" % q["level"]] += 1
                ids.append(q["_id"])
        out[split] = dict(c)
    out["unique_ids"] = len(set(ids))
    return out


# ---------------------------------------------------------------- 7. smoke test
class HashEncoder:
    """Hashed bag of words, L2-normalised; deterministic, offline."""

    def encode(self, texts, query_type=None, **kw):
        single = isinstance(texts, str)
        texts = [texts] if single else list(texts)
        out = np.zeros((len(texts), DIM), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", str(t).lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        return out[0] if single else out


def stub_reply(messages):
    """A reply every retriever's parser accepts: the question's capitalised words as entities / keywords."""
    text = " ".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
    words = list(dict.fromkeys(re.findall(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)*", text)))[:3] or ["Unknown"]
    low = text.lower()
    if '"fact"' in low or "fact" in low and "json" in low:
        return json.dumps({"fact": []})
    if "keyword" in low or "entities" in low or "named entit" in low:
        return json.dumps({"keywords": words, "entities": words})
    if "score" in low:
        return "0.5"
    return "Answer: %s" % words[0]


def smoke(bench):
    import faiss
    sys.path.insert(0, str(REPO / "tests"))
    import netguard
    netguard.install()
    from qcover.refine.rag_eval import AUTOSCHEMAKG, hipporag_empty_fallback
    sys.path.insert(0, str(AUTOSCHEMAKG))
    import atlas_rag
    from atlas_rag.llm_generator import LLMGenerator
    from atlas_rag.retriever import SimpleGraphRetriever, SubgraphRetriever, TogV3Retriever
    from atlas_rag.retriever.hipporag import HippoRAGRetriever
    from atlas_rag.retriever.hipporag2 import HippoRAG2Retriever
    from atlas_rag.retriever.inference_config import InferenceConfig
    from openai import OpenAI
    from types import SimpleNamespace
    t0 = time.time()
    data = offline_data()
    enc = HashEncoder()
    KG = data["KG"]
    node_str = [KG.nodes[n]["id"] for n in data["node_list"]]
    edge_str = ["%s %s %s" % (KG.nodes[u]["id"], KG.edges[u, v]["relation"], KG.nodes[v]["id"]) for u, v in data["edge_list"]]
    text_str = list(data["text_dict"].values())
    for key, strs in (("node", node_str), ("edge", edge_str), ("text", text_str)):
        emb = enc.encode(strs)
        idx = faiss.IndexFlatIP(DIM)
        idx.add(emb)
        data[key + "_embeddings"] = emb
        data[key + "_faiss_index"] = idx
    build_s = time.time() - t0
    calls = Counter()

    def create(model=None, messages=None, **kw):
        calls["n"] += 1
        msg = SimpleNamespace(content=stub_reply(messages or []), reasoning_content=None)
        usage = SimpleNamespace(model_dump=lambda: dict(prompt_tokens=0, completion_tokens=0, total_tokens=0))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage)
    oa = OpenAI(api_key="unused", base_url="http://127.0.0.1:9/unused")
    oa.chat.completions.create = create
    reader = LLMGenerator(client=oa, model_name="stub")
    make = {"SimpleGraphRetriever": lambda: SimpleGraphRetriever(reader, enc, data),
            "SubgraphRetriever": lambda: SubgraphRetriever(reader, enc, data),
            "TogV3Retriever": lambda: TogV3Retriever(reader, enc, data, inference_config=InferenceConfig(keyword="hotpotqa")),
            "HippoRAGRetriever": lambda: HippoRAGRetriever(reader, enc, data, inference_config=InferenceConfig(keyword="hotpotqa")),
            "HippoRAG2Retriever": lambda: HippoRAG2Retriever(reader, enc, data, inference_config=InferenceConfig(keyword="hotpotqa"))}
    res, hippo_hits = {}, set()
    for name, mk in make.items():
        r = dict(build="ok", runs=[], error=None)
        t1 = time.time()
        try:
            ret = mk()
            if name == "HippoRAGRetriever":
                if not hasattr(ret, "edge_faiss_index"):
                    ret.edge_faiss_index = data["edge_faiss_index"]
                hipporag_empty_fallback(ret, hippo_hits)        # as step 3 (rag_eval --hipporag-empty-fallback)
        except Exception as exc:  # noqa: BLE001 -- the smoke test records it
            r.update(build="error", error="%s: %s" % (type(exc).__name__, str(exc)[:200]), tb=traceback.format_exc()[-1500:])
            res[name] = r
            continue
        r["build_s"] = time.time() - t1
        for q in bench[:SMOKE_N]:
            c0 = calls["n"]
            try:
                out = ret.retrieve(q["question"], topN=10)
                ctxs = out[0] if isinstance(out, tuple) else out
                r["runs"].append(dict(ok=True, n=len(ctxs) if hasattr(ctxs, "__len__") else None, llm_calls=calls["n"] - c0,
                                      first=str(ctxs[0])[:120] if hasattr(ctxs, "__len__") and len(ctxs) else ""))
            except Exception as exc:  # noqa: BLE001
                r["runs"].append(dict(ok=False, error="%s: %s" % (type(exc).__name__, str(exc)[:200]), tb=traceback.format_exc()[-1500:],
                                      llm_calls=calls["n"] - c0))
        res[name] = r
    return dict(atlas_rag=str(Path(atlas_rag.__file__).relative_to(REPO)), build_s=build_s, retrievers=res, hippo_fallback=len(hippo_hits),
                nodes=len(node_str), edges=len(edge_str), texts=len(text_str))


# ---------------------------------------------------------------- report
def report(R):
    f, ck = R["files"]
    h, w = R["graph"]["hotpotqa"], R["graph"]["2wiki"]
    s, s2 = R["sources"], R["sources_2wiki"]
    b, x, sm = R["bench"], R["ext"], R["smoke"]
    L = ["# HotpotQA 第 1 步：数据检查", "",
         "代码：`experiments/hotpot_check.py`（离线，无 API 调用）；中间结果 `runs/hotpot/check/check.json`（git 忽略）。只列数字，不作结论。", "",
         "## 1. 文件与来源", "",
         "| 文件 | 路径 | 存在 | sha256（前 12 位） | 字节 |", "|---|---|---|---|---|"]
    for r in f:
        L.append("| %s | `%s` | %s | %s | %s |" % (r["name"], r["path"], "是" if r["exists"] else "否", r["sha"] or "", r["size"] or ""))
    L += ["",
          "- 该 KG 的抽取模型：AutoGraph-R1 RL 检查点 `20260301_010653_qwen2.5-3B-autograph-easy-docsize15-textlinkingFalse-loose/global_step_50`"
          "（目录名为 qwen2.5-3B；config.json：%s，hidden_size %s，%s 层，intermediate_size %s，%s 个注意力头；model.safetensors %.2f GB。"
          "Qwen2.5-3B 的配置为 hidden 2048 / 36 层 / intermediate 11008 / 16 头，Qwen2.5-0.5B 为 896 / 24 / 4864 / 14）。" % (
              ck["architectures"], ck["hidden"], ck["layers"], ck["inter"], ck["heads"], ck["weights"] / 1e9),
          "- 2wiki KG 的抽取模型：Qwen/Qwen2.5-3B-Instruct（REAfiner，2026-01-06，`data/MANIFEST.md`）。两者都是 AutoSchemaKG 抽取格式"
          "（记录字段 id / original_text / triple_extraction_output，graphml 的 entity / passage 节点、Relation / Source 边），抽取模型不同。",
          "- 本机没有与 2wiki 同模型（Qwen2.5-3B-Instruct）抽取的 HotpotQA KG；另有一份 Qwen2.5-7B-Instruct 的抽取记录（无 graphml、无 precompute）。",
          "- 同一检查点目录下也有 2wiki KG（RL 抽取），与 qcover 使用的 2wiki KG（REAfiner，Instruct 抽取）不是同一份。",
          "- HotpotQA KG 没有 precompute（向量、faiss 索引）；DeepRefine 论文评测用的 KG（`constructed_kg_{naive,ar1,graphify}`）不在本机。", "",
          "## 2. KG 规模（与 2wiki 对照；口径同 `qcover.io.graph.to_graph`：只计实体节点与 Relation 边，无向合并，权重 = 合并条数）", "",
          "| 项 | HotpotQA | 2wiki |", "|---|---|---|"]
    rows = [("实体节点", "n"), ("Relation 边（有向，含自环）", "relation_edges"), ("自环", "self_loops"), ("无向实体对", "pairs"),
            ("三元组（加权边数 m）", "m"), ("连通分量", "comps"), ("最大分量节点数", "largest"), ("≥ 2 个节点的分量", "comp_ge2"),
            ("孤立实体（度 0）", "isolated"), ("关系种类", "relations")]
    for lab, k in rows:
        L.append("| %s | %s | %s |" % (lab, _n(h[k]), _n(w[k])))
    L.append("| 平均加权度 | %.2f | %.2f |" % (h["deg_mean"], w["deg_mean"]))
    for q in h["deg_q"]:
        L.append("| 加权度 %s 分位 | %g | %g |" % (q, h["deg_q"][q], w["deg_q"][q]))
    L += ["| 加权度最大 | %g | %g |" % (h["deg_max"], w["deg_max"]), "| 前 1%% 加权度阈值 | %g | %g |" % (h["top1"], w["top1"]),
          "| passage 节点 | %d | %d |" % (s["passages"], s2["passages"]), "",
          "最常见关系（HotpotQA）：" + "，".join("%s %d" % (r, c) for r, c in h["top_rel"]), "",
          "最常见关系（2wiki）：" + "，".join("%s %d" % (r, c) for r, c in w["top_rel"]), "",
          "## 3. 三元组出处与段落标题", "",
          "| 项 | HotpotQA | 2wiki |", "|---|---|---|",
          "| edge_list（实体间边，atlas_rag 口径） | %d | %d |" % (s["edges"], s2["edges"]),
          "| 有出处段落的边（TripleSources） | %d（%.1f%%） | %d（%.1f%%） |" % (s["with_source"], 100 * s["with_source"] / s["edges"], s2["with_source"],
                                                              100 * s2["with_source"] / s2["edges"]),
          "| 语料标题 | %d | %d |" % (s["titles"], s2["titles"]),
          "| 标题对应到 KG 实体节点（精确 / 含忽略大小写） | %d / %d | %d / %d |" % (s["title_exact"], s["title_node"], s2["title_exact"], s2["title_node"]), "",
          "- HotpotQA 抽取记录 %d 行，其中 original_text 与 KG passage 节点文本一致的 %d 行；出处多于一个段落的边 %d 条。" % (
              s["record_lines"], s["record_matched"], s["multi"]),
          "- KG 输入语料 `hotpotqa_corpus_kg_input.json` %d 条，文本与 KG passage 节点完全一致的 %d 条、去空白后一致的 %d 条；"
          "passage 文本为「标题: 正文」，以语料标题开头的 %d / %d，标题去逗号后 %d / %d（同 2wiki：KG 段落的标题去掉了逗号）。" % (
              s["kg_input"], s["kg_input_matched"], s["kg_input_ws"], s["passage_title_prefix"], s["passages"], s["title_prefix_norm"], s["passages"]), "",
          "## 4. benchmark", "",
          "- `hotpotqa.json`：REAfiner 与 AutoGraph-R1 两份 sha256 相同；DeepRefine 的一份不同（DeepRefine 评测脚本读 `benchmark/hotpotqa.json` 的前 1000 题）。",
          "- 题数 %d（DeepRefine 版 %d）；两版 _id 及顺序相同：%s；逐题不同的题数：%s。" % (
              b["n"], b["n_dr"], "是" if b["same_ids"] else "否", "，".join("%s %d" % kv for kv in sorted(b["diff"].items()))),
          "- 1000 行中不同 _id %d 个：%d 个 _id 重复出现（最多 %d 次），重复行内容完全相同：%s。去重后题型：%s。" % (
              b["unique_ids"], b["dup_ids"], b["dup_max"], "是" if b["dup_rows_identical"] else "否",
              "，".join("%s %d" % kv for kv in sorted(b["unique_types"].items()))),
          "  （context_exact = 句子原文不同；context_ws = 去掉空白后仍不同。）",
          "- 题型：" + "，".join("%s %d" % kv for kv in sorted(b["type"].items())) + "；难度：" + "，".join("%s %d" % kv for kv in sorted(b["level"].items())) +
          "；题型 × 难度：" + "，".join("%s %d" % kv for kv in sorted(b["type_level"].items())) + "（按行计）。",
          "- 每题 context 段数：" + "，".join("%s 段 %d 题" % kv for kv in sorted(b["ctx_per_q"].items())) + "；每题金标段落数：" +
          "，".join("%s 个 %d 题" % kv for kv in sorted(b["sf_per_q"].items())) + "。",
          "- 来源：%d 行的 _id 在 HotpotQA dev distractor 中，其中 %d 题问题、答案与 context（去空白）都相同。" % (b["in_dev"], b["dev_same"]),
          "- 语料 `hotpotqa_corpus.json` %d 个标题（REAfiner 版与 DeepRefine 版去空白后不同的 %d 个）。benchmark 的 context 段落（标题 + 去空白正文，去重）%d 个，"
          "在语料中 %d 个；语料段落在 context 中 %d 个；金标段落 %d 个（%d 个标题），在语料中 %d 个。" % (
              b["corpus_titles_unique"], b["corpus_diff_dr"], b["ctx_paras"], b["ctx_in_corpus"], b["corpus_in_ctx"], b["gold_paras"],
              b["gold_titles"], b["gold_in_corpus"]), "",
          "## 5. 中枢节点（H_rel+lit = 类型关系宾语且加权度 ≥ 阈值，加上全部字面量节点）", "",
          "| 阈值 | 图 | H_rel | 字面量 | H_rel+lit | 占实体 | H_deg（只按度） |", "|---|---|---|---|---|---|---|"]
    for g_name, g in (("HotpotQA", h), ("2wiki", w)):
        for t, v in g["hubs"].items():
            L.append("| %s | %s | %d | %d | %d | %.2f%% | %d |" % (t, g_name, v["H_rel"], v["lit"], v["H_rel_lit"], 100 * v["H_rel_lit"] / g["n"], v["H_deg"]))
    L += ["",
          "- 类型关系宾语（任意度）：HotpotQA %d，2wiki %d（类型关系族来自 `resources/relation_families.yaml`，按 2wiki 的关系词定）。" % (
              h["type_rel_objects"], w["type_rel_objects"]),
          "- 加权度 ≥ 10 / 15 / 20 的实体占比：HotpotQA %s；2wiki %s。数据集配置 `configs/datasets/hotpotqa.yaml` 的 hub_degree = %d"
          "（注释：本图前 1%% 加权度），2wiki = %d。" % (
              " / ".join("%.2f%%" % (100 * h["share_ge"][k]) for k in ("10", "15", "20")),
              " / ".join("%.2f%%" % (100 * w["share_ge"][k]) for k in ("10", "15", "20")), h["hub_degree_yaml"], w["hub_degree_yaml"]), "",
          "## 6. 可构造的扩展评测集（同 ext_1447 规则：不在 benchmark 中，金标段落标题全部是语料标题，且该题 context 中的这些段落与语料段落去空白后相同）", "",
          "| 来源 | 题数 | 其中 benchmark 题 | 金标标题全在语料 | 金标段落全在语料（可用） | 题型 | 难度 |", "|---|---|---|---|---|---|---|"]
    for split in HQA:
        c = x[split]
        L.append("| %s | %d | %d | %d | %d | %s | %s |" % (
            split, c.get("all", 0), c.get("bench", 0), c.get("titles_ok", 0), c.get("ok", 0),
            " / ".join("%s %d" % (t, c.get("ok|%s" % t, 0)) for t in ("bridge", "comparison")),
            " / ".join("%s %d" % (t, c.get("ok|%s" % t, 0)) for t in ("easy", "medium", "hard"))))
    L += ["", "去重后 %d 题。" % x["unique_ids"], "",
          "## 7. paper_eval 五检索器冒烟测试（离线）", "",
          "检索数据：按 atlas_rag `create_embeddings_and_index` 的口径（只含实体节点，实体间边，passage 节点文本）从 `kg_hotpotqa.pkl` 现场构造，"
          "向量用 %d 维哈希词袋桩编码器（不调用嵌入 API），faiss IndexFlatIP；阅读 / 抽取 LLM 为桩（固定格式回复，不联网，`tests/netguard`）。"
          "atlas_rag：`%s`。构造用时 %.1f s（%d 节点、%d 边、%d 段落）。每个检索器跑 benchmark 前 %d 题，topN = 10。" % (
              DIM, sm["atlas_rag"], sm["build_s"], sm["nodes"], sm["edges"], sm["texts"], SMOKE_N), "",
          "| 检索器 | 构造 | 成功 / 题数 | 每题返回段数 | 每题桩 LLM 调用 | 报错 |", "|---|---|---|---|---|---|"]
    for name, r in sm["retrievers"].items():
        ok = [u for u in r["runs"] if u["ok"]]
        errs = sorted({u["error"] for u in r["runs"] if not u["ok"]} | ({r["error"]} if r["error"] else set()))
        L.append("| %s | %s | %d / %d | %s | %s | %s |" % (
            name, r["build"], len(ok), len(r["runs"]), " / ".join(str(u["n"]) for u in ok), " / ".join(str(u["llm_calls"]) for u in r["runs"]),
            "；".join(e.replace("|", "\\|") for e in errs)))
    L += ["", "- HippoRAG 按 step3 协议加空过滤回退（`rag_eval.hipporag_empty_fallback`）；回退 %d / %d 题（桩 LLM 的过滤输出为空）。" % (
              sm["hippo_fallback"], SMOKE_N),
          "- 冒烟测试只验证代码路径能在该 KG 的数据结构上跑通，桩编码器与桩 LLM 下的检索结果没有意义。",
          "- 正式评测还需：嵌入 API 计算节点 / 边 / 段落向量（%d + %d + %d 条，Qwen3-Embedding-0.6B，与 2wiki 相同）；"
          "`qcover.refine.rag_eval` 的 `load_data(\"original\")` 与 benchmark 路径目前写死为 2wiki，需要按数据集参数化。" % (
              sm["nodes"], sm["edges"], sm["texts"]), ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "step1_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def _n(v):
    return "%d" % v if float(v).is_integer() else "%.2f" % v


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = json.load(open(CORPUS["REAfiner"], encoding="utf-8"))
    data = offline_data()
    R = dict(files=files(), graph={"hotpotqa": graph_stats("hotpotqa"), "2wiki": graph_stats("2wiki")},
             sources=sources_stats(data, corpus), sources_2wiki=sources_2wiki(), bench=bench_stats(corpus), ext=ext_stats(corpus))
    del data
    R["smoke"] = smoke(json.load(open(BENCH["REAfiner"], encoding="utf-8")))
    (OUT / "check.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    report(R)


if __name__ == "__main__":
    main()
