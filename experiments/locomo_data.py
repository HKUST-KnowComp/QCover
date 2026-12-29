"""LoCoMo stage 1: data ingestion and checks. No API call; the source files are only read. Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/locomo_data.py ingest   # copy into data/, md5, KG pickle
    PYTHONPATH=src:third_party:experiments python experiments/locomo_data.py check    # offline checks -> runs/locomo/check.json
    PYTHONPATH=src:third_party:experiments python experiments/locomo_data.py report   # reports/locomo/stage1.md

Sources (read only):
  AutoGraph-R1-dev   $QCOVER_AUTOGRAPH_R1_DEV_ROOT (default ~/projects/AutoGraph-R1-dev): the KG built on 2026-03-10 by
                     benchmark/autograph/custom_kg_extraction.py (AutoSchemaKG, custom triple schema, concepts off) with
                     qwen2.5-3b-instruct, its precompute (Qwen3-Embedding-0.6B), the corpus it was built from
                     (benchmark/autograph/locomo/locomo_corpus_kg_input.jsonl) and the QA file (benchmark/locomo.json).
  LoCoMo checkout    $QCOVER_LOCOMO_ROOT (default ../locomo; snap-research/locomo): data/locomo10.json, the
                     original data, and the two conversion scripts that made the corpus (data/import_json.py) and the QA
                     file (data/generate_qa.py; its output data/locomo_qa_hotpot.json is byte-identical to locomo.json).
ingest: every file copied (shutil.copy2) into the data root with the layout of 2wiki / HotpotQA
  (kg/graphml/locomo_graph.graphml, kg/locomo_output/{kg_graphml,precompute,triples_csv,kg_extraction}/, benchmarks/);
  of kg_extraction only the full run (6426 records), not the incomplete run (576 records) nor the empty file; md5 and
  sha256 of source and copy; kg/kg_locomo.pkl = qcover.io.convert of the graphml (as HotpotQA's cache). Written:
  <data>/kg/locomo_output/SOURCES.json, runs/locomo/ingest.json.
check (all offline, a NetGuard counts connections):
  1. triples_csv / graph vs the extraction runs: AutoSchemaKG's json -> csv (custom_schema_json_2_csv) and csv -> graphml
     (csvs_to_graphml), loaded from AutoGraph-R1-dev by file, re-run on (a) the three extraction files (must reproduce the
     shipped csv / graphml) and (b) the full run only (runs/locomo/rebuild/full); precompute vs the graphml.
  2. unique ids: data/import_json.py's corpus rule replayed on locomo10.json gives each record its conversation; uid =
     <conversation>:<dia_id> (turns) or <conversation>:<rest of the id> (observation / session summary records).
     σ(e) = qcover.refine.passages.TripleSources with the full extraction record, text id -> uid(s).
     QA: data/generate_qa.py replayed on locomo10.json (must reproduce locomo.json item by item) gives every question its
     conversation and category; supporting facts -> uid; also how many would be unique from (dia_id, context text) alone.
  3. categories of the 1533 questions and of the first 1000 (the original evaluation: benchmark.py data[:1000]).
  4. the first 1000 split A 500 / B 500: numpy default_rng(2026).permutation(1000)[:500] -> A, file order kept (as
     heldout_hotpot.split). runs/locomo/split.json, A.txt, B.txt.
  5. §3 statistics (qcover.io.graph, 口径 A): w(E), entities, self-loops; hub threshold = the 99th percentile of the
     weighted degree (np.percentile, as configs/datasets: 2wiki 15, HotpotQA 10); H_rel+lit; B for N = 500 by
     heldout_half.b_search's rule (from the largest non-hub hub charge up, closest to 500 regions with load, ties the
     smaller B); Cov, loads, b = 5 groups (partition_ablation_cov.measure). For the shipped KG and the full-run rebuild.
  6. passages by provenance (analysis only): a region's candidates = σ of its triples (induced + hub triples), ordered
     by the number of the region's triples they support (descending; ties corpus order), the 1500-word cap of
     multihop_pilot.cap; per-region counts and words. 2wiki / HotpotQA: overlap of the current rule's passages
     (runs/heldout/2wiki/V4-500/sample.json, runs/heldout/hotpotqa/V4-472/sample.json) with the provenance rule's.
  7. estimates for N = 500 from the measured unit costs of the 2wiki / HotpotQA runs (constants below, with sources).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))

DEV = Path(config.env("QCOVER_AUTOGRAPH_R1_DEV_ROOT") or REPO.parent / "AutoGraph-R1-dev")
LOCOMO = Path(config.env("QCOVER_LOCOMO_ROOT") or REPO.parent / "locomo")
SRC_KG = DEV / "data" / "checkpoints" / "qwen2.5-3b-instruct" / "constructed_kg" / "locomo_output"
FULL_REC = "qwen2.5-3b-instruct_locomo_output_20260310150235_1_in_1.json"
PART_REC = "qwen2.5-3b-instruct_locomo_output_20260310144207_1_in_1.json"
EMPTY_REC = "Qwen_Qwen2.5-3B-Instruct_locomo_output_20260310143901_1_in_1.json"
DATA = config.data_root()
TGT = DATA / "kg" / "locomo_output"
OUT = REPO / "runs" / "locomo"
REP = config.reports_dir() / "locomo" / "stage1.md"
SEED = config.seed()
N_EVAL, TARGET, B_GROUP, MAX_WORDS, DOC_CHARS = 1000, 500, 5, 1500, 8000
PRECOMPUTE = ("locomo_Qwen3-Embedding-0.6B_text_embeddings.pkl", "locomo_eventFalse_conceptFalse_Qwen3-Embedding-0.6B_edge_embeddings.pkl",
              "locomo_eventFalse_conceptFalse_Qwen3-Embedding-0.6B_edge_faiss.index", "locomo_eventFalse_conceptFalse_Qwen3-Embedding-0.6B_node_embeddings.pkl",
              "locomo_eventFalse_conceptFalse_Qwen3-Embedding-0.6B_node_faiss.index", "locomo_eventFalse_conceptFalse_edge_list.pkl",
              "locomo_eventFalse_conceptFalse_node_list.pkl", "locomo_original_text_dict_with_node_id.pkl", "locomo_text_faiss.index",
              "locomo_text_list.pkl")
CSVS = ("missing_concepts_locomo_from_json.csv", "text_edges_locomo_from_json.csv", "text_nodes_locomo_from_json.csv",
        "triple_edges_locomo_from_json_without_emb.csv", "triple_nodes_locomo_from_json_without_emb.csv")
SPLITS = {"2wiki": REPO / "runs" / "heldout" / "2wiki" / "V4-500" / "sample.json",
          "hotpotqa": REPO / "runs" / "heldout" / "hotpotqa" / "V4-472" / "sample.json"}


def copies():
    """[(label, source, target)]: what ingest copies."""
    L = [("graphml", SRC_KG / "kg_graphml" / "locomo_graph.graphml", DATA / "kg" / "graphml" / "locomo_graph.graphml"),
         ("graphml", SRC_KG / "kg_graphml" / "locomo_graph.graphml", TGT / "kg_graphml" / "locomo_graph.graphml"),
         ("graph pickle (AutoSchemaKG, without passages)", SRC_KG / "kg_graphml" / "locomo_without_concept.pkl", TGT / "kg_graphml" / "locomo_without_concept.pkl")]
    L += [("precompute", SRC_KG / "precompute" / f, TGT / "precompute" / f) for f in PRECOMPUTE]
    L += [("triples_csv", SRC_KG / "triples_csv" / f, TGT / "triples_csv" / f) for f in CSVS]
    L += [("extraction record (full run)", SRC_KG / "kg_extraction" / FULL_REC, TGT / "kg_extraction" / FULL_REC),
          ("QA (benchmark.py's question file)", DEV / "benchmark" / "locomo.json", DATA / "benchmarks" / "locomo.json"),
          ("corpus the KG was extracted from", DEV / "benchmark" / "autograph" / "locomo" / "locomo_corpus_kg_input.jsonl",
           DATA / "benchmarks" / "locomo_corpus_kg_input.jsonl"),
          ("LoCoMo original (categories, conversations)", LOCOMO / "data" / "locomo10.json", DATA / "benchmarks" / "locomo10.json")]
    return L


def show(p):
    """A path for the report: relative to a source root or to the repo, never the home directory."""
    p = Path(p)
    for root, lab in ((DEV, "AutoGraph-R1-dev"), (LOCOMO, "locomo"),
                      (REPO, ""), (REPO.parent, "")):
        try:
            rel = p.relative_to(root)
        except ValueError:
            continue
        if lab.startswith("D:"):
            return lab + "\\" + str(rel).replace("/", "\\")
        return (lab + "/" if lab else "") + str(rel)
    return p.name


def digest(p, algo):
    h = hashlib.new(algo)
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _iso(t):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


# ---------------------------------------------------------------- ingest
def ingest():
    from qcover.io.convert import convert
    rows = []
    for lab, src, tgt in copies():
        if not src.is_file():
            raise SystemExit("missing source %s" % src)
        st = src.stat()
        md5 = digest(src, "md5")
        if tgt.exists() and digest(tgt, "md5") == md5:
            done = "present"
        else:
            if tgt.exists():
                raise SystemExit("%s exists with other content; not overwritten" % tgt)
            tgt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, tgt)
            done = "copied"
        assert digest(tgt, "md5") == md5, tgt
        assert digest(src, "md5") == md5 and src.stat().st_mtime == st.st_mtime, "source changed: %s" % src
        rows.append(dict(what=lab, source=show(src), target=str(tgt.relative_to(DATA)), size=st.st_size, mtime=_iso(st.st_mtime),
                         md5=md5, sha256=digest(tgt, "sha256"), action=done))
    pkl = DATA / "kg" / "kg_locomo.pkl"
    if not pkl.exists():
        info = convert(DATA / "kg" / "graphml" / "locomo_graph.graphml", pkl)
    else:
        info = dict(sha256=digest(pkl, "sha256"))
    rows.append(dict(what="KG cache (qcover.io.convert of the graphml: networkx.read_graphml + pickle)", source="kg/graphml/locomo_graph.graphml",
                     target=str(pkl.relative_to(DATA)), size=pkl.stat().st_size, mtime=_iso(pkl.stat().st_mtime), md5=digest(pkl, "md5"),
                     sha256=info["sha256"], action="converted"))
    excluded = []
    for f in (PART_REC, EMPTY_REC):
        p = SRC_KG / "kg_extraction" / f
        excluded.append(dict(source=show(p), size=p.stat().st_size, mtime=_iso(p.stat().st_mtime), md5=digest(p, "md5"),
                             records=sum(1 for _ in open(p, encoding="utf-8"))))
    out = dict(files=rows, excluded=excluded, when=_iso(time.time()))
    TGT.mkdir(parents=True, exist_ok=True)
    (TGT / "SOURCES.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ingest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        print("%-8s %s -> %s (%d bytes, md5 %s)" % (r["action"], r["source"], r["target"], r["size"], r["md5"]))
    return out


# ---------------------------------------------------------------- AutoSchemaKG conversion (loaded by file)
def asg():
    """AutoSchemaKG's json_to_csv and csv_to_graphml modules from AutoGraph-R1-dev, without importing atlas_rag."""
    import importlib.util
    import types
    base = DEV / "AutoSchemaKG" / "atlas_rag" / "kg_construction" / "utils"
    fake = ("atlas_rag", "atlas_rag.kg_construction", "atlas_rag.kg_construction.triple_config")
    saved = {k: sys.modules.get(k) for k in fake}
    for k in fake:
        sys.modules[k] = types.ModuleType(k)
    sys.modules["atlas_rag.kg_construction.triple_config"].ProcessingConfig = object

    def load(p, name):
        spec = importlib.util.spec_from_file_location(name, p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    try:
        j = load(base / "json_processing" / "json_to_csv.py", "_asg_json_to_csv")
        c = load(base / "csv_processing" / "csv_to_graphml.py", "_asg_csv_to_graphml")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return j, c


def rebuild(files, out_dir):
    """The shipped pipeline's json -> csv -> graphml on the given extraction files (copied into out_dir/kg_extraction)."""
    import contextlib
    import io
    j, c = asg()
    schema = json.loads((DEV / "benchmark" / "autograph" / "custom_schema.json").read_text(encoding="utf-8"))
    ex = out_dir / "kg_extraction"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    ex.mkdir(parents=True)
    for f in files:
        shutil.copy2(SRC_KG / "kg_extraction" / f, ex / f)
    csv_dir = out_dir / "triples_csv"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        j.custom_schema_json_2_csv("locomo", str(ex), str(csv_dir), schema)
        c.csvs_to_graphml(triple_node_file=str(csv_dir / CSVS[4]), text_node_file=str(csv_dir / CSVS[2]), triple_edge_file=str(csv_dir / CSVS[3]),
                          text_edge_file=str(csv_dir / CSVS[1]), output_file=str(out_dir / "kg_graphml" / "locomo_graph.graphml"), include_concept=False)
    return out_dir / "kg_graphml" / "locomo_graph.graphml", buf.getvalue().count("Warning")


def graph_signature(G):
    nodes = [(n, tuple(sorted(a.items()))) for n, a in G.nodes(data=True)]
    edges = [(u, v, tuple(sorted(a.items()))) for u, v, a in G.edges(data=True)]
    return nodes, edges


def valid_triples(p):
    """AutoSchemaKG's custom-schema filter (None / blank / empty parts dropped) -> [(h, r, t)] in record order."""
    out = []
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        for x in r["triple_extraction_dict"]:
            h, rel, t = x.get("subject"), x.get("relation"), x.get("object")
            if h is None or t is None or rel is None or h.isspace() or t.isspace() or rel.isspace() or not (h and t and rel):
                continue
            out.append((h, rel, t))
    return out


def extraction_check():
    import csv
    import networkx as nx
    csv.field_size_limit(sys.maxsize)
    res = {}
    full, part = valid_triples(SRC_KG / "kg_extraction" / FULL_REC), valid_triples(SRC_KG / "kg_extraction" / PART_REC)
    raw = {}
    for f in (FULL_REC, PART_REC):
        recs = _jsonl(SRC_KG / "kg_extraction" / f)
        raw[f] = dict(records=len(recs), ids=len({r["id"] for r in recs}), triples=sum(len(r["triple_extraction_dict"]) for r in recs),
                      usage=sum(1 for r in recs if r.get("triple_extraction_usage")))
    rows = list(csv.DictReader(open(SRC_KG / "triples_csv" / CSVS[3], encoding="utf-8")))
    shipped = [(r[":START_ID"], r["relation"], r[":END_ID"]) for r in rows]
    res["runs"] = dict(full=dict(raw[FULL_REC], valid=len(full)), partial=dict(raw[PART_REC], valid=len(part)), empty_bytes=(SRC_KG / "kg_extraction" / EMPTY_REC).stat().st_size)
    res["csv"] = dict(rows=len(shipped), equals_partial_then_full=shipped == part + full, equals_full=shipped == full,
                      partial_rows=len(part), full_rows=len(full))
    # (a) re-run on the three files: must reproduce the shipped csv / graphml
    ga, wa = rebuild([EMPTY_REC, PART_REC, FULL_REC], OUT / "rebuild" / "all")
    same_csv = {f: digest(OUT / "rebuild" / "all" / "triples_csv" / f, "md5") == digest(SRC_KG / "triples_csv" / f, "md5") for f in CSVS}
    # missing_concepts is written from Python sets (order depends on the hash seed): compare its rows as a set
    rows_of = lambda p: sorted(open(p, encoding="utf-8").read().splitlines()[1:])  # noqa: E731
    same_csv["missing_concepts rows (as a set)"] = rows_of(OUT / "rebuild" / "all" / "triples_csv" / CSVS[0]) == rows_of(SRC_KG / "triples_csv" / CSVS[0])
    Gs, Ga = nx.read_graphml(SRC_KG / "kg_graphml" / "locomo_graph.graphml"), nx.read_graphml(ga)
    res["reproduce"] = dict(csv_identical=same_csv, graph_identical=graph_signature(Gs) == graph_signature(Ga), warnings=wa)
    # (b) the full run only
    gf, wf = rebuild([FULL_REC], OUT / "rebuild" / "full")
    Gf = nx.read_graphml(gf)
    from qcover.io.convert import convert
    convert(gf, OUT / "rebuild" / "full" / "kg_locomo_full.pkl")

    def rel_edges(G):
        name = {n: a.get("id") for n, a in G.nodes(data=True)}
        return {(u, v): (name[u], a.get("relation"), name[v]) for u, v, a in G.edges(data=True) if a.get("type") == "Relation"}

    def ents(G):
        return {n: a for n, a in G.nodes(data=True) if a.get("type") == "entity"}
    es, ef = rel_edges(Gs), rel_edges(Gf)
    sf, sp = set(full), set(part)
    kind = Counter("full only" if t in sf and t not in sp else "both" if t in sf else "partial only" if t in sp else "neither" for t in es.values())
    ns, nf = ents(Gs), ents(Gf)
    res["shipped_graph"] = dict(entities=len(ns), relation_edges=len(es), passages=sum(1 for _n, a in Gs.nodes(data=True) if a.get("type") == "passage"),
                                edge_triple_in=dict(kind))
    res["full_rebuild"] = dict(entities=len(nf), relation_edges=len(ef), passages=sum(1 for _n, a in Gf.nodes(data=True) if a.get("type") == "passage"),
                               edges_removed=sum(1 for k in es if k not in ef), edges_added=sum(1 for k in ef if k not in es),
                               relation_changed=sum(1 for k in es if k in ef and es[k][1] != ef[k][1]),
                               entities_removed=sum(1 for n in ns if n not in nf), entities_added=sum(1 for n in nf if n not in ns),
                               file_id_changed=sum(1 for n in ns if n in nf and ns[n].get("file_id") != nf[n].get("file_id")),
                               warnings=wf)
    # what a full-run KG would have to encode anew (edge text = head relation tail, node text = name)
    old_e, old_n = set(es.values()), {a.get("id") for a in ns.values()}
    res["full_rebuild"]["new_edge_texts"] = sum(1 for t in ef.values() if t not in old_e)
    res["full_rebuild"]["new_node_names"] = sum(1 for a in nf.values() if a.get("id") not in old_n)
    return res


def precompute_check():
    import pickle

    import faiss
    import networkx as nx
    pre = TGT / "precompute"
    G = nx.read_graphml(DATA / "kg" / "graphml" / "locomo_graph.graphml")
    el = pickle.load(open(pre / PRECOMPUTE[5], "rb"))
    nl = pickle.load(open(pre / PRECOMPUTE[6], "rb"))
    td = pickle.load(open(pre / PRECOMPUTE[7], "rb"))
    tl = pickle.load(open(pre / PRECOMPUTE[9], "rb"))
    rel = [(u, v) for u, v, a in G.edges(data=True) if a.get("type") == "Relation"]
    ent = [n for n, a in G.nodes(data=True) if a.get("type") == "entity"]
    pas = {n: a.get("id") for n, a in G.nodes(data=True) if a.get("type") == "passage"}

    def rows(f):
        x = pickle.load(open(pre / f, "rb"))
        return int(np.asarray(x).shape[0]), int(np.asarray(x).shape[1]) if np.asarray(x).ndim > 1 else None
    out = dict(edge_list=len(el), edge_list_is_graph_relation_order=list(map(tuple, el)) == rel, node_list=len(nl), node_list_is_entities=list(nl) == ent,
               text_dict=len(td), text_dict_is_passages=set(td) == set(pas) and all(td[k] == pas[k] for k in td), text_list=len(tl),
               text_list_is_text_dict=list(tl) == list(td.values()),
               edge_emb=rows(PRECOMPUTE[1]), node_emb=rows(PRECOMPUTE[3]), text_emb=rows(PRECOMPUTE[0]),
               edge_faiss=faiss.read_index(str(pre / PRECOMPUTE[2])).ntotal, node_faiss=faiss.read_index(str(pre / PRECOMPUTE[4])).ntotal,
               text_faiss=faiss.read_index(str(pre / PRECOMPUTE[8])).ntotal,
               mtimes={f: _iso((SRC_KG / "precompute" / f).stat().st_mtime) for f in PRECOMPUTE})
    return out


# ---------------------------------------------------------------- 2. unique ids, corpus
def text_hash(t):
    """AutoSchemaKG's passage id (json_to_csv.compute_hash_id after its text clean-up)."""
    t = t.replace("\x00", "")
    if "Here is the passage." in t:
        t = t.split("Here is the passage.")[-1]
    t = t.split("<|eot_id|>")[0]
    return hashlib.sha256((t + "_text").encode("utf-8")).hexdigest()


def replay_corpus(raw):
    """data/import_json.py's record order (per conversation: its dialogue turns, then its observation and its session
    summary records), with its (id, text) de-duplication of the turns. The observation values in locomo10.json are
    dicts (facts by speaker) and the corpus holds them as formatted text, so for those records only the id is
    replayed (text None)."""
    corpus, seen = [], set()
    for k, sample in enumerate(raw):
        sid = sample.get("sample_id", "sample_%d" % k)
        for key, value in sample.get("conversation", {}).items():
            if key.startswith("session_") and isinstance(value, list):
                for turn in value:
                    if "text" in turn and "speaker" in turn and "dia_id" in turn:
                        r = (sid, "turn", turn["dia_id"], "%s: %s" % (turn["speaker"], turn["text"]))
                        if (r[2], r[3]) not in seen:
                            seen.add((r[2], r[3]))
                            corpus.append(r)
        for okey in sample.get("observation", {}):
            corpus.append((sid, "observation", "%s_obs_%s" % (sid, okey), None))
        for skey, stext in sample.get("session_summary", {}).items():
            corpus.append((sid, "session_summary", "%s_summ_%s" % (sid, skey), stext if isinstance(stext, str) else None))
    return corpus


def corpus_uid():
    raw = json.loads((DATA / "benchmarks" / "locomo10.json").read_text(encoding="utf-8"))
    inp = _jsonl(DATA / "benchmarks" / "locomo_corpus_kg_input.jsonl")
    rep = replay_corpus(raw)
    same_ids = len(rep) == len(inp) and all(r[2] == x["id"] for r, x in zip(rep, inp))
    same = same_ids and all(r[3] == x["text"] for r, x in zip(rep, inp) if r[1] == "turn")
    summ_text = sum(1 for r, x in zip(rep, inp) if r[1] == "session_summary" and r[3] is not None and r[3] == x["text"])
    recs = _jsonl(TGT / "kg_extraction" / FULL_REC)
    rec_order = len(recs) == len(inp) and all(r["id"] == x["id"] and " ".join(r["original_text"].split()) == " ".join(x["text"].split())
                                              for r, x in zip(recs, inp))
    import pickle
    td = pickle.load(open(TGT / "precompute" / PRECOMPUTE[7], "rb"))
    rows, by_text = [], defaultdict(list)
    for i, ((sid, kind, rid, _t), x, rec) in enumerate(zip(rep, inp, recs)):
        uid = "%s:%s" % (sid, rid if kind == "turn" else rid[len(sid) + 1:])
        tid = text_hash(rec["original_text"])
        by_text[tid].append(i)
        rows.append(dict(uid=uid, id=rid, conversation=sid, kind=kind, pos=i, text_id=tid, text=x["text"]))
    uids = [r["uid"] for r in rows]
    ids_per_conv = defaultdict(Counter)
    for r in rows:
        ids_per_conv[r["conversation"]][r["id"]] += 1
    multi = {t: v for t, v in by_text.items() if len(v) > 1}
    out = dict(records=len(inp), replay_ids_equal=same_ids, replay_equal=same, summary_text_equal=summ_text, extraction_order_equal=rec_order, uids_unique=len(set(uids)) == len(uids),
               ids_distinct=len({r["id"] for r in rows}), repeated_id_within_conversation=sum(1 for c in ids_per_conv.values() for v in c.values() if v > 1),
               kinds=dict(Counter(r["kind"] for r in rows)), conversations=list(dict.fromkeys(r["conversation"] for r in rows)),
               per_conversation={c: dict(Counter(r["kind"] for r in rows if r["conversation"] == c)) for c in dict.fromkeys(r["conversation"] for r in rows)},
               text_ids=len(by_text), text_ids_in_text_dict=sum(1 for t in by_text if t in td), text_dict=len(td),
               shared_text_ids=len(multi), shared_text_records=sum(len(v) for v in multi.values()),
               shared_text_cross_conversation=sum(1 for v in multi.values() if len({rows[i]["conversation"] for i in v}) > 1),
               shared_examples=[[rows[i]["uid"] for i in v] for v in list(multi.values())[:4]],
               words=dict((k, dict(median=float(np.median([len(r["text"].split()) for r in rows if r["kind"] == k])),
                                   mean=float(np.mean([len(r["text"].split()) for r in rows if r["kind"] == k]))))
                          for k in ("turn", "observation", "session_summary")),
               examples={k: next(r["uid"] for r in rows if r["kind"] == k) for k in ("turn", "observation", "session_summary")},
               sessions=dict(Counter(r["conversation"] for r in rows if r["kind"] == "observation")))
    p = DATA / "benchmarks" / "locomo_corpus_uid.jsonl"
    with open(p, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({k: r[k] for k in ("uid", "id", "conversation", "kind", "text_id", "text")}, ensure_ascii=False) + "\n")
    out["file"] = str(p.relative_to(DATA))
    return out, rows


# ---------------------------------------------------------------- 2./3. QA
CAT = {1: "multi-hop", 2: "temporal", 3: "代码未命名", 4: "代码未命名", 5: "adversarial"}


def replay_qa(raw):
    """data/generate_qa.py, each kept item with its sample_id, category and qa index; the dropped ones counted."""
    kept, dropped = [], Counter()
    for sample in raw:
        sid = sample.get("sample_id")
        dia = {}
        for key, value in sample.get("conversation", {}).items():
            if key.startswith("session_") and isinstance(value, list):
                for turn in value:
                    if "dia_id" in turn and "text" in turn and "speaker" in turn:
                        dia[turn["dia_id"]] = "%s: %s" % (turn["speaker"], turn["text"])
        for k, qa in enumerate(sample.get("qa", [])):
            cat = qa.get("category")
            if "question" not in qa or "answer" not in qa:
                dropped[("no answer field", cat)] += 1
                continue
            ev = qa.get("evidence", [])
            if not isinstance(ev, list):
                ev = [ev] if ev else []
            valid = [e for e in ev if e in dia]
            if not valid:
                dropped[("no evidence in the conversation", cat)] += 1
                continue
            kept.append(dict(conversation=sid, qa_index=k, category=cat, question=qa["question"], answer=str(qa["answer"]),
                             supporting_facts=[[d, 0] for d in valid], context=[[d, [dia[d]]] for d in sorted(set(valid))],
                             evidence_given=len(ev), evidence_valid=len(valid)))
    return kept, dropped


def qa_check(rows):
    raw = json.loads((DATA / "benchmarks" / "locomo10.json").read_text(encoding="utf-8"))
    qa = json.loads((DATA / "benchmarks" / "locomo.json").read_text(encoding="utf-8"))
    kept, dropped = replay_qa(raw)
    same = len(kept) == len(qa) and all(k[f] == q[f] for k, q in zip(kept, qa) for f in ("question", "answer", "supporting_facts", "context"))
    total = Counter(x.get("category") for s in raw for x in s.get("qa", []))
    uid_text = {r["uid"]: r["text"] for r in rows}
    by_id_text = defaultdict(list)
    for r in rows:
        by_id_text[(r["id"], " ".join(r["text"].split()))].append(r["uid"])
    out_items, sf_found, sf_missing, q_all = [], 0, 0, 0
    alone = Counter()
    for i, (k, q) in enumerate(zip(kept, qa)):
        ctx = {d: " ".join(t[0].split()) for d, t in q["context"]}
        sfu, ok = [], True
        for d, _s in q["supporting_facts"]:
            u = "%s:%s" % (k["conversation"], d)
            if u in uid_text and " ".join(uid_text[u].split()) == ctx[d]:
                sf_found += 1
            else:
                sf_missing += 1
                ok = False
            sfu.append([u, 0])
            n = len(by_id_text.get((d, ctx[d]), []))
            alone["unique" if n == 1 else "none" if n == 0 else "ambiguous"] += 1
        q_all += ok
        qid = "locomo-%04d" % i
        out_items.append(dict(qid=qid, question=q["question"], answer=q["answer"], category=k["category"], conversation=k["conversation"],
                              qa_index=k["qa_index"], supporting_facts=sfu, context=[["%s:%s" % (k["conversation"], d), t] for d, t in q["context"]],
                              first_1000=i < N_EVAL))
    p = DATA / "benchmarks" / "locomo_qa_uid.json"
    p.write_text(json.dumps(out_items, ensure_ascii=False, indent=1), encoding="utf-8")
    (DATA / "benchmarks" / "locomo_1000_ids.txt").write_text("\n".join(x["qid"] for x in out_items[:N_EVAL]) + "\n", encoding="utf-8")
    first, rest = kept[:N_EVAL], kept[N_EVAL:]
    convs = list(dict.fromkeys(s["sample_id"] for s in raw))

    def cats(xs):
        return {str(c): sum(1 for x in xs if x["category"] == c) for c in sorted({x["category"] for x in kept})}
    out = dict(raw_total=sum(total.values()), raw_by_category={str(c): n for c, n in sorted(total.items())},
               dropped={"%s|%s" % k: v for k, v in sorted(dropped.items(), key=lambda t: (t[0][0], t[0][1]))},
               kept=len(kept), replay_equal=same, by_category=cats(kept), first_1000=cats(first), rest=cats(rest),
               first_conversations={c: sum(1 for x in first if x["conversation"] == c) for c in convs},
               rest_conversations={c: sum(1 for x in rest if x["conversation"] == c) for c in convs},
               all_conversations={c: sum(1 for x in kept if x["conversation"] == c) for c in convs},
               adversarial_kept=sum(1 for x in kept if x["category"] == 5),
               cat3_with_semicolon=sum(1 for x in kept if x["category"] == 3 and ";" in x["answer"]),
               cat3_with_semicolon_first=sum(1 for x in first if x["category"] == 3 and ";" in x["answer"]),
               evidence_partly_invalid=sum(1 for x in kept if x["evidence_valid"] < x["evidence_given"]),
               sf=dict(found=sf_found, missing=sf_missing, questions_all_found=q_all, by_id_and_text_alone=dict(alone)),
               sf_per_question=dict(Counter(min(len(x["supporting_facts"]), 4) for x in kept)),
               file=str(p.relative_to(DATA)))
    return out, out_items


def make_split(items):
    ids = [x["qid"] for x in items[:N_EVAL]]
    perm = np.random.default_rng(SEED).permutation(len(ids))
    a = set(perm[:len(ids) // 2].tolist())
    A = [q for k, q in enumerate(ids) if k in a]
    B = [q for k, q in enumerate(ids) if k not in a]
    s = dict(seed=SEED, n=len(ids), rule="numpy default_rng(seed).permutation(n)[:n // 2] -> A, file order kept (heldout_hotpot.split)", A=A, B=B)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    (OUT / "A.txt").write_text("\n".join(A) + "\n", encoding="utf-8")
    (OUT / "B.txt").write_text("\n".join(B) + "\n", encoding="utf-8")
    by = {x["qid"]: x for x in items}
    cat_of = {h: dict(Counter(str(by[q]["category"]) for q in s[h])) for h in ("A", "B")}
    conv_of = {h: dict(Counter(by[q]["conversation"] for q in s[h])) for h in ("A", "B")}
    return dict(A=len(A), B=len(B), categories=cat_of, conversations=conv_of, sha256_A=hashlib.sha256("\n".join(A).encode()).hexdigest(),
                sha256_B=hashlib.sha256("\n".join(B).encode()).hexdigest(), file="runs/locomo/split.json")


# ---------------------------------------------------------------- σ(e)
def data_of(kg_pkl, pre, name):
    import pickle
    return dict(KG=pickle.load(open(kg_pkl, "rb")), edge_list=pickle.load(open(pre / ("%s_eventFalse_conceptFalse_edge_list.pkl" % name), "rb")),
                text_dict=pickle.load(open(pre / ("%s_original_text_dict_with_node_id.pkl" % name), "rb")))


def triple_sources(rows):
    from qcover.refine.passages import TripleSources
    data = data_of(DATA / "kg" / "kg_locomo.pkl", TGT / "precompute", "locomo")
    ts = TripleSources(data, path=TGT / "kg_extraction" / FULL_REC)
    tp = TripleSources(data, path=SRC_KG / "kg_extraction" / PART_REC)
    uids = defaultdict(list)
    for r in rows:
        uids[r["text_id"]].append(r)
    el = data["edge_list"]
    per, st = [], Counter()
    for e, (u, v) in enumerate(el):
        texts = ts.sources[e]
        us = [r for t in texts for r in uids.get(t, [])]
        per.append([r["uid"] for r in us])
        loop = "self_loop" if u == v else "edge"
        st[(loop, "no source" if not texts else "1 text" if len(texts) == 1 else ">1 texts")] += 1
        if texts:
            st[(loop, "text shared by >1 record")] += any(len(uids.get(t, [])) > 1 for t in texts)
            convs = {r["conversation"] for r in us}
            st[(loop, "1 conversation" if len(convs) == 1 else ">1 conversations")] += 1
            kinds = {r["kind"] for r in us}
            st[(loop, "only turns" if kinds == {"turn"} else "only observation / summary" if "turn" not in kinds else "turns and observation / summary")] += 1
            st[(loop, "unique record")] += len(us) == 1
        else:
            st[(loop, "no source; found in the partial run")] += bool(tp.sources[e])
    (OUT / "triple_sources.json").write_text(json.dumps(dict(record=FULL_REC, edges=[list(x) for x in el], sources=per), ensure_ascii=False), encoding="utf-8")
    nsrc = [len(ts.sources[e]) for e, (u, v) in enumerate(el) if u != v and ts.sources[e]]
    return dict(edges=len(el), counts={"%s|%s" % k: v for k, v in sorted(st.items())},
                texts_per_edge=dict(median=float(np.median(nsrc)), mean=float(np.mean(nsrc)), max=int(max(nsrc))), file="runs/locomo/triple_sources.json"), ts


# ---------------------------------------------------------------- 5. §3 statistics
EXTRA = {}


def patch_specs():
    from qcover.io import datasets as DS
    if getattr(DS, "_locomo_patched", False):
        return
    orig = DS.spec

    def spec(name):
        return dict(EXTRA[name]) if name in EXTRA else orig(name)
    DS.spec = spec
    DS._locomo_patched = True
    base = dict(format="atlas_pickle", sha256=None, encoder_model="Qwen/Qwen3-Embedding-0.6B", kg_name="locomo", benchmark="benchmarks/locomo.json")
    EXTRA["locomo"] = dict(base, name="locomo", label="locomo", kg="kg/kg_locomo.pkl", precompute="kg/locomo_output/precompute", hub_degree=None)
    EXTRA["locomo_full"] = dict(base, name="locomo_full", label="locomo (full run only)", kg=str(OUT / "rebuild" / "full" / "kg_locomo_full.pkl"),
                                precompute=None, hub_degree=None)


def b_search(G, target):
    """heldout_half.b_search's rule on G: from the largest non-hub hub charge up, until the regions with load fall below
    70% of target; the B closest to target (ties: the smaller B)."""
    import batch_refine as BR
    hmax = int(np.ceil(G["h"][~G["H"]].max())) if (~G["H"]).any() else 1
    grid, B = [], max(hmax, 1)
    while True:
        lo = BR.region_loads(G, BR.packed_regions(G, B))
        grid.append(dict(B=B, regions=len(lo), with_load=int((lo > 0).sum())))
        if grid[-1]["with_load"] < 0.7 * target or B > 2000:
            break
        B += 1
    best = min(grid, key=lambda r: (abs(r["with_load"] - target), r["B"]))
    return dict(best, h_max=hmax, grid=grid)


def kg_stats(name):
    import batch_refine as BR
    import partition_ablation_cov as PAC
    from qcover import hubs
    from qcover.io import datasets
    patch_specs()
    g, st = datasets.load(name), datasets.load_store(name)
    deg = np.asarray(g.A.sum(axis=1)).ravel()
    p99 = float(np.percentile(deg, 99))
    top1 = float(np.sort(deg)[::-1][max(int(np.ceil(0.01 * len(deg))) - 1, 0)])
    EXTRA[name]["hub_degree"] = p99
    BR.DATASET = name
    G = BR.graph()
    A, H, h, m = G["g"].A, G["H"], G["h"], float(G["g"].meta["m_weighted"])
    hs = hubs.hub_sets(g, st, p99)
    lit = hubs.literal_mask(g.names)[0]
    bs = b_search(G, TARGET)
    regs = BR.packed_regions(G, bs["B"])
    meas = PAC.measure(A, H, h, m, regs)
    meta = g.meta
    top = np.argsort(-deg)[:10]
    out = dict(meta={k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in meta.items() if k in
                     ("n", "directed_relation_edges", "self_loops", "unique_pairs", "m_weighted")},
               isolated=int((deg == 0).sum()), deg_q={str(q): float(np.percentile(deg, q)) for q in (50, 90, 95, 99, 99.9)}, deg_max=float(deg.max()),
               hub_degree_p99=p99, top1=top1, share_ge_p99=float((deg >= p99).mean()),
               H_rel=int(hs["H_rel"].sum()), H_deg=int(hs["H_deg"].sum()), literals=int(lit.sum()), H=int(H.sum()),
               top_degree=[[str(g.names[i]), float(deg[i]), bool(H[i])] for i in top],
               components=len(G["comps"]), large_components=int(sum(w > bs["B"] for w in G["loads"])),
               b_search={k: v for k, v in bs.items() if k != "grid"}, grid=bs["grid"], partition=meas,
               mean_load=float((meas["m_prime"] - meas["cut"]) / meas["nonempty"]))
    return out, dict(G=G, regs=regs, B=bs["B"])


def region_edges(G, regs, edge_list):
    """batch_refine.setup's region triples: edge_list indices of induced edges and hub triples (self-loops skipped)."""
    g = G["g"]
    lab = np.full(g.A.shape[0], -1, dtype=np.int64)
    for k, r in enumerate(regs):
        lab[r] = k
    pos = {nid: i for i, nid in enumerate(g.node_ids)}
    tri = defaultdict(list)
    for e, (s, o) in enumerate(edge_list):
        if s == o or s not in pos or o not in pos:
            continue
        a, b = pos[s], pos[o]
        if lab[a] >= 0 and lab[a] == lab[b]:
            tri[int(lab[a])].append(e)
        elif lab[a] >= 0 and G["H"][b]:
            tri[int(lab[a])].append(e)
        elif lab[b] >= 0 and G["H"][a]:
            tri[int(lab[b])].append(e)
    return tri


# ---------------------------------------------------------------- 6. passages by provenance
def prov_passages(edges, sources, order, text, cap=MAX_WORDS, by_support=True):
    """-> (candidates in rule order, kept under the word cap, left out)."""
    import multihop_pilot as MP
    cnt = Counter(t for e in edges for t in dict.fromkeys(sources[e]) if t in text)
    cand = sorted(cnt, key=(lambda t: (-cnt[t], order.get(t, 1 << 30))) if by_support else (lambda t: order.get(t, 1 << 30)))
    kept, left = MP.cap(cand, text, cap)
    return cand, kept, left


def dist(xs):
    xs = np.asarray(xs, dtype=float)
    if len(xs) == 0:
        return dict(n=0)
    return dict(n=int(len(xs)), min=float(xs.min()), median=float(np.median(xs)), mean=float(xs.mean()), p90=float(np.percentile(xs, 90)), max=float(xs.max()),
                total=float(xs.sum()))


def locomo_passages(ctx, ts, rows):
    text = ts.text
    order = {}
    for r in rows:
        order.setdefault(r["text_id"], r["pos"])
    tri = region_edges(ctx["G"], ctx["regs"], ts.edge_list)
    out = {}
    for lab, by in (("support", True), ("corpus", False)):
        ncand, wcand, nkept, wkept, capped, cov_e, nsrc = [], [], [], [], 0, [], []
        for r, es in tri.items():
            cand, kept, left = prov_passages(es, ts.sources, order, text, by_support=by)
            ncand.append(len(cand))
            wcand.append(sum(len(text[t].split()) for t in cand))
            nkept.append(len(kept))
            wkept.append(sum(len(text[t].split()) for t in kept))
            capped += bool(left)
            ks = set(kept)
            src = [e for e in es if ts.sources[e]]
            nsrc.append(len(es) - len(src))
            cov_e.append(sum(1 for e in src if ks & set(ts.sources[e])) / len(src) if src else 1.0)
        out[lab] = dict(regions=len(tri), candidates=dist(ncand), candidate_words=dist(wcand), kept=dist(nkept), kept_words=dist(wkept),
                        regions_capped=capped, triple_coverage=dist(cov_e), triples_without_source=int(sum(nsrc)))
    conv = [len({r["conversation"] for t in prov_passages(es, ts.sources, order, text)[0] for r in [rows[order[t]]]}) for es in tri.values()]
    out["conversations_per_region"] = dist(conv)
    out["region_triples"] = dist([len(es) for es in tri.values()])
    return out


def ref_overlap(ds):
    """Current rule (sample.json) vs the provenance rule on the same regions."""
    from qcover.io import datasets
    from qcover.refine.passages import TripleSources
    pre = config.data_root() / datasets.spec(ds)["precompute"]
    name = datasets.spec(ds)["kg_name"]
    data = data_of(datasets.kg_path(ds), pre, name)
    ts = TripleSources(data, dataset=ds)
    s = json.loads(SPLITS[ds].read_text(encoding="utf-8"))
    idx = {}
    for e, (u, v) in enumerate(data["edge_list"]):
        idx.setdefault((u, v), e)
    order = {t: k for k, t in enumerate(data["text_dict"])}
    text = data["text_dict"]
    rec = dict(kept_in_prov=[], prov_in_kept=[], jac_kept=[], all_in_prov=[], prov_in_all=[], jac_all=[], provcap_in_kept=[], jac_cap=[],
               cur_words=[], cur_n=[], prov_n=[], prov_words=[], provcap_n=[], provcap_words=[], no_source=0, edges=0)
    tot = Counter()
    for r in s["regions"]:
        x = s["reg"][str(r)]
        es = [idx[tuple(p)] for p in x["edges"] if tuple(p) in idx]
        rec["edges"] += len(es)
        rec["no_source"] += sum(1 for e in es if not ts.sources[e])
        cand, kept_p, _l = prov_passages(es, ts.sources, order, text)
        P, K, Aall, PC = set(cand), set(x["passages"]), set(x["passages"]) | set(x["left_out"]), set(kept_p)

        def fr(a, b):
            return len(a & b) / len(b) if b else float("nan")

        def jac(a, b):
            return len(a & b) / len(a | b) if a | b else float("nan")
        rec["kept_in_prov"].append(fr(K, P))          # share of the provenance passages the current rule keeps
        rec["prov_in_kept"].append(fr(P, K))          # share of the current rule's passages that are provenance passages
        rec["jac_kept"].append(jac(K, P))
        rec["all_in_prov"].append(fr(Aall, P))
        rec["prov_in_all"].append(fr(P, Aall))
        rec["jac_all"].append(jac(Aall, P))
        rec["provcap_in_kept"].append(fr(K, PC))
        rec["jac_cap"].append(jac(K, PC))
        rec["cur_n"].append(len(K))
        rec["cur_words"].append(sum(len(text[t].split()) for t in x["passages"] if t in text))
        rec["prov_n"].append(len(P))
        rec["prov_words"].append(sum(len(text[t].split()) for t in cand))
        rec["provcap_n"].append(len(PC))
        rec["provcap_words"].append(sum(len(text[t].split()) for t in kept_p))
        tot["K"] += len(K)
        tot["P"] += len(P)
        tot["KP"] += len(K & P)
        tot["A"] += len(Aall)
        tot["AP"] += len(Aall & P)
        tot["PC"] += len(PC)
        tot["KPC"] += len(K & PC)
    out = {k: dist([v for v in vs if v == v]) for k, vs in rec.items() if isinstance(vs, list)}
    out.update(regions=len(s["regions"]), edges=rec["edges"], edges_no_source=rec["no_source"], micro=dict(tot))
    # GraphRefine-style σ document length per triple (all non-self-loop edges), for the estimate
    lens = []
    for e, (u, v) in enumerate(data["edge_list"]):
        if u == v:
            continue
        ts_ = sorted(ts.sources[e], key=lambda t: order.get(t, 0))
        lens.append(min(len("\n\n".join(text[t] for t in ts_)), DOC_CHARS))
    out["sigma_doc_chars"] = dist(lens)
    return out


# ---------------------------------------------------------------- 7. estimates
# measured unit costs (reports/heldout/2wiki.md, 2wiki_n1.md, hotpotqa.md, reports/graphrefine/graphrefine.md)
REF = dict(
    v4_gen={"2wiki": dict(groups=6371, calls=5496, tin=23861258, tout=3519263, usd=4.8187, hours=0.88),
            "hotpotqa": dict(groups=16924, calls=16405, tin=72385000, tout=7050960, usd=13.0953, hours=1.11)},
    v4_refine={"2wiki": dict(batches=500, groups=6371, usd=1.2830, oldfact=0.8110, hours=2.50),
               "hotpotqa": dict(batches=473, groups=16924, usd=4.1331, oldfact=2.6945, hours=473 * 188.0 / 8 / 3600)},
    n1={"2wiki": dict(batches=500, usd=0.9575, oldfact=0.8800, hours=None), "hotpotqa": dict(batches=473, usd=1.9621, oldfact=3.5281, hours=473 * 97.1 / 8 / 3600)},
    q={"2wiki": dict(questions=500, usd=0.3555, judge=0.0090, hours=0.49)},
    gr={"2wiki": dict(calls=38400, tin=16407738, tout=957823, wall=2005.0, n=38600), "hotpotqa": dict(calls=42048, tin=16609948, tout=899173, wall=2255.4, n=42248)},
    # evaluation wall time (runs/graphrefine/run.log): 2wiki 18:20:57 -> 19:11:51; HotpotQA 24 min before the pause + 46 min after
    ev={"2wiki": dict(questions=1000, usd=0.2514 + 0.0206 + 0.1288, hours=51.0 / 60), "hotpotqa": dict(questions=944, usd=0.2477 + 0.0297 + 0.3341, hours=70.0 / 60)},
    price=dict(tin=0.14, tout=0.42))


def estimate(kg, pas, refs):
    P = REF["price"]
    usd = lambda tin, tout: (tin * P["tin"] + tout * P["tout"]) / 1e6  # noqa: E731
    groups, regions = kg["partition"]["groups"], kg["partition"]["nonempty"]
    triples = kg["partition"]["m_prime"] - kg["partition"]["cut"]
    out = {}
    # V4 generation: per-call input tokens linear in the region passage words (two-point fit 2wiki / HotpotQA), output per call
    w = {ds: refs[ds]["cur_words"]["mean"] for ds in refs}
    tin = {ds: REF["v4_gen"][ds]["tin"] / REF["v4_gen"][ds]["calls"] for ds in refs}
    tout = {ds: REF["v4_gen"][ds]["tout"] / REF["v4_gen"][ds]["calls"] for ds in refs}
    b = (tin["hotpotqa"] - tin["2wiki"]) / (w["hotpotqa"] - w["2wiki"]) if w["hotpotqa"] != w["2wiki"] else 0.0
    a = tin["2wiki"] - b * w["2wiki"]
    wl = pas["support"]["kept_words"]["mean"]
    tin_l = max(a + b * wl, 0.0)
    gen = [groups * usd(tin_l, tout[ds]) for ds in ("2wiki", "hotpotqa")]
    gen_h = [groups * REF["v4_gen"][ds]["hours"] / REF["v4_gen"][ds]["calls"] for ds in ("2wiki", "hotpotqa")]
    out["v4_gen"] = dict(groups=groups, words=wl, fit=dict(a=a, b=b, words=w, tin=tin), tin_per_call=tin_l, usd=gen, hours=gen_h)
    # V4 refine + old_fact: per group (the batch's questions scale with its groups)
    rf = [groups * (REF["v4_refine"][ds]["usd"] + REF["v4_refine"][ds]["oldfact"]) / REF["v4_refine"][ds]["groups"] for ds in ("2wiki", "hotpotqa")]
    rh = [groups * REF["v4_refine"][ds]["hours"] / REF["v4_refine"][ds]["groups"] for ds in ("2wiki", "hotpotqa")]
    out["v4_refine"] = dict(usd=rf, hours=rh)
    # N1: per region triple (no questions); the reference partitions' region triples = m' - w(Cut) of V4-500 / V4-472
    tri_ref = {}
    for ds in ("2wiki", "hotpotqa"):
        o = json.loads((REPO / "runs" / "paper" / "partition_ablation_cov" / ("%s.json" % ds)).read_text(encoding="utf-8"))["ours"]
        tri_ref[ds] = o["m_prime"] - o["cut"]
    n1 = [triples * (REF["n1"][ds]["usd"] + REF["n1"][ds]["oldfact"]) / tri_ref[ds] for ds in ("2wiki", "hotpotqa")]
    n1h = triples * REF["n1"]["hotpotqa"]["hours"] / tri_ref["hotpotqa"]
    out["n1"] = dict(triples=triples, usd=n1, hours=n1h, ref_triples=tri_ref)
    # Q-Refine on A 500: (Q-dev)'s estimate per question
    out["q"] = dict(usd=500 * (REF["q"]["2wiki"]["usd"] + REF["q"]["2wiki"]["judge"]) / 500, hours=REF["q"]["2wiki"]["hours"])
    # GraphRefine: one call per non-self-loop triple; input tokens linear in the σ document chars (two-point fit)
    dc = {ds: refs[ds]["sigma_doc_chars"]["mean"] for ds in refs}
    gin = {ds: REF["gr"][ds]["tin"] / REF["gr"][ds]["calls"] for ds in refs}
    gb = (gin["hotpotqa"] - gin["2wiki"]) / (dc["hotpotqa"] - dc["2wiki"]) if dc["hotpotqa"] != dc["2wiki"] else 0.0
    ga = gin["2wiki"] - gb * dc["2wiki"]
    gl = max(ga + gb * pas["sigma_doc_chars"]["mean"], 0.0)
    gout = np.mean([REF["gr"][ds]["tout"] / REF["gr"][ds]["calls"] for ds in refs])
    n = kg["meta"]["m_weighted"]                                     # w(E): the non-self-loop relation edges
    out["gr"] = dict(calls=n, tin_per_call=gl, fit=dict(a=ga, b=gb, chars=dc, tin=gin), usd=n * usd(gl, gout),
                     hours=n * np.mean([REF["gr"][ds]["wall"] / REF["gr"][ds]["n"] for ds in refs]) / 3600)
    # evaluation, main-table protocol, per KG (1000 questions): GraphRefine's evaluation + reader correction + equiv-v1
    out["eval"] = dict(per_kg_usd=[REF["ev"][ds]["usd"] * 1000 / REF["ev"][ds]["questions"] for ds in ("2wiki", "hotpotqa")],
                       per_kg_hours=[REF["ev"][ds]["hours"] * 1000 / REF["ev"][ds]["questions"] for ds in ("2wiki", "hotpotqa")],
                       kgs=["original", "(Q-A)", "V4", "N1", "GraphRefine"])
    return out


# ---------------------------------------------------------------- check / report
def check():
    import chain_check as C
    os.environ["QCOVER_OFFLINE"] = "1"
    t0 = time.time()
    res = {}
    with C.NetGuard() as g:
        res["extraction"] = extraction_check()
        print("extraction", json.dumps(res["extraction"])[:600], flush=True)
        res["precompute"] = precompute_check()
        res["corpus"], rows = corpus_uid()
        print("corpus", json.dumps({k: v for k, v in res["corpus"].items() if k != "per_conversation"})[:600], flush=True)
        res["qa"], items = qa_check(rows)
        res["split"] = make_split(items)
        res["sources"], ts = triple_sources(rows)
        print("sources", res["sources"]["counts"], flush=True)
        res["kg"], ctx = {}, None
        for name in ("locomo", "locomo_full"):
            res["kg"][name], c = kg_stats(name)
            ctx = ctx or c
            print(name, res["kg"][name]["b_search"], res["kg"][name]["partition"]["cov"], flush=True)
        res["passages"] = dict(locomo=locomo_passages(ctx, ts, rows))
        order = {}
        for r in rows:
            order.setdefault(r["text_id"], r["pos"])
        lens = [min(len("\n\n".join(ts.text[t] for t in sorted(ts.sources[e], key=lambda t: order.get(t, 0)))), DOC_CHARS)
                for e, (u, v) in enumerate(ts.edge_list) if u != v]
        res["passages"]["locomo"]["sigma_doc_chars"] = dist(lens)
        res["passages"]["ref"] = {ds: ref_overlap(ds) for ds in SPLITS}
        res["estimate"] = estimate(res["kg"]["locomo"], res["passages"]["locomo"], res["passages"]["ref"])
        res["net"] = g.calls
    res["seconds"] = time.time() - t0
    (OUT / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("done in %.0f s, net %d" % (res["seconds"], res["net"]))


def report():
    R = json.loads((OUT / "check.json").read_text(encoding="utf-8"))
    I = json.loads((OUT / "ingest.json").read_text(encoding="utf-8"))
    L = ["# LoCoMo 第一阶段：数据接入与检查", "",
         "代码：`experiments/locomo_data.py`（不调用 API；源文件只读）；数据在 data 根目录（不提交），中间结果在 `runs/locomo/`（git 忽略）。只列数字，不作结论。", ""]
    # 1
    L += ["## 1. 接入", "",
          "来源：AutoGraph-R1-dev 的 LoCoMo 建图（2026-03-10，`benchmark/autograph/custom_kg_extraction.py`：AutoSchemaKG，自定义三元组 schema，"
          "concept / event 关闭，抽取模型 qwen2.5-3b-instruct 经 OpenAI 兼容接口（该脚本第 19 行有硬编码 key，未使用、未复制），temperature 0.7；"
          "向量 Qwen3-Embedding-0.6B）；原始数据与两份转换脚本在 LoCoMo 官方仓库（snap-research/locomo）："
          "`data/generate_qa.py` 的输出 `data/locomo_qa_hotpot.json` 与 `benchmark/locomo.json` 逐字节相同（md5 相同）。", "",
          "| 内容 | 来源 | 复制到（data 根目录下） | 大小 | 源文件修改时间 | md5 |", "|---|---|---|---|---|---|"]
    for r in I["files"]:
        L.append("| %s | `%s` | `%s` | %d | %s | `%s` |" % (r["what"], r["source"], r["target"], r["size"], r["mtime"], r["md5"]))
    L += ["", "未复制（不完整的运行）：" + "；".join("`%s`（%d 字节，%d 条记录，%s）" % (x["source"].split("/")[-1], x["size"], x["records"], x["mtime"]) for x in I["excluded"]) + "。",
          "复制前后源文件的 md5 与修改时间不变；sha256 与全部记录在 `data/kg/locomo_output/SOURCES.json`、`runs/locomo/ingest.json`。未新增 `configs/datasets/locomo.yaml`（本次只提交脚本和报告），脚本在进程内补 dataset spec。"]
    other = []
    for rel in ("DeepRefine/benchmark/locomo.json", "DeepRefine/benchmark/autograph/locomo/locomo_corpus_kg_input.jsonl"):
        p = REPO.parent / rel
        if p.is_file():
            same = digest(p, "md5") == digest(DATA / "benchmarks" / p.name, "md5")
            other.append("`%s`（%d 字节，与所用文件%s）" % (rel, p.stat().st_size, "相同" if same else "不同"))
    if other:
        L.append("另有一版 LoCoMo 文件未使用（与本 KG 的建图语料 / 题目文件不是同一版本）：" + "；".join(other) + "。")
    L.append("")
    E = R["extraction"]
    L += ["### triple_edges.csv 与图是否混入不完整运行", "",
          "AutoSchemaKG 的 json → csv（`custom_schema_json_2_csv`）读取 kg_extraction 目录中文件名含 `locomo` 的全部文件，按文件名排序（0 字节文件、不完整运行 144207、全量运行 150235），"
          "丢弃头 / 关系 / 尾为空的三元组；csv → graphml（`csvs_to_graphml`）对同一 (头, 尾) 只保留第一次出现的边。", "",
          "| 项 | 数值 |", "|---|---|",
          "| 全量运行：记录 / 不同 id / 三元组 / 有效三元组 | %d / %d / %d / %d |" % (E["runs"]["full"]["records"], E["runs"]["full"]["ids"], E["runs"]["full"]["triples"], E["runs"]["full"]["valid"]),
          "| 不完整运行：记录 / 不同 id / 三元组 / 有效三元组 | %d / %d / %d / %d |" % (E["runs"]["partial"]["records"], E["runs"]["partial"]["ids"], E["runs"]["partial"]["triples"], E["runs"]["partial"]["valid"]),
          "| triple_edges.csv 行数 | %d |" % E["csv"]["rows"],
          "| csv = 不完整运行的有效三元组 + 全量运行的有效三元组（按此顺序逐行相同） | %s |" % ("是" if E["csv"]["equals_partial_then_full"] else "否"),
          "| csv = 全量运行的有效三元组 | %s |" % ("是" if E["csv"]["equals_full"] else "否"),
          "| 用同一代码对三个文件重跑：triple_edges / triple_nodes / text_nodes / text_edges 与原文件逐字节相同；missing_concepts（由集合写出，行序随哈希种子）行集合相同；graphml 节点、边与属性（含顺序）相同 | %s；%s；%s |" % (
              "是" if all(E["reproduce"]["csv_identical"][f] for f in CSVS[1:]) else "否（%s）" % E["reproduce"]["csv_identical"],
              "是" if E["reproduce"]["csv_identical"]["missing_concepts rows (as a set)"] else "否", "是" if E["reproduce"]["graph_identical"] else "否"),
          "| 原图：实体 / 关系边 / 段落节点 | %d / %d / %d |" % (E["shipped_graph"]["entities"], E["shipped_graph"]["relation_edges"], E["shipped_graph"]["passages"]),
          "| 原图关系边的 (头, 关系, 尾) 出现在：只全量 / 两次都有 / 只不完整运行 | %s |" % " / ".join(str(E["shipped_graph"]["edge_triple_in"].get(k, 0)) for k in ("full only", "both", "partial only")),
          "| 只用全量运行重建（同一代码，`runs/locomo/rebuild/full`）：实体 / 关系边 / 段落节点 | %d / %d / %d |" % (E["full_rebuild"]["entities"], E["full_rebuild"]["relation_edges"], E["full_rebuild"]["passages"]),
          "| 与原图相比：去掉的边 / 新增的边 / 关系不同的边（同一 (头, 尾)） | %d / %d / %d |" % (E["full_rebuild"]["edges_removed"], E["full_rebuild"]["edges_added"], E["full_rebuild"]["relation_changed"]),
          "| 与原图相比：去掉的实体 / 新增的实体 / file_id 不同的实体 | %d / %d / %d |" % (E["full_rebuild"]["entities_removed"], E["full_rebuild"]["entities_added"], E["full_rebuild"]["file_id_changed"]),
          "| 重建图需要新编码的边文本 / 节点名（原 precompute 中没有） | %d / %d |" % (E["full_rebuild"]["new_edge_texts"], E["full_rebuild"]["new_node_names"]), ""]
    Pc = R["precompute"]
    L += ["### precompute 与 graphml", "",
          "| 项 | 数值 |", "|---|---|",
          "| edge_list / 与 graphml 关系边（顺序）一致 | %d / %s |" % (Pc["edge_list"], "是" if Pc["edge_list_is_graph_relation_order"] else "否"),
          "| node_list / 与 graphml 实体节点（顺序）一致 | %d / %s |" % (Pc["node_list"], "是" if Pc["node_list_is_entities"] else "否"),
          "| text_dict / 与 graphml 段落节点一致；text_list = text_dict 的值 | %d / %s；%s |" % (Pc["text_dict"], "是" if Pc["text_dict_is_passages"] else "否", "是" if Pc["text_list_is_text_dict"] else "否"),
          "| 向量行数（边 / 节点 / 文本，维度） | %d / %d / %d（%s） |" % (Pc["edge_emb"][0], Pc["node_emb"][0], Pc["text_emb"][0], Pc["edge_emb"][1]),
          "| faiss ntotal（边 / 节点 / 文本） | %d / %d / %d |" % (Pc["edge_faiss"], Pc["node_faiss"], Pc["text_faiss"]),
          "| 源文件修改时间 | 向量与索引 %s；edge_list / node_list / text_list / text_dict %s |" % (
              Pc["mtimes"][PRECOMPUTE[1]], Pc["mtimes"][PRECOMPUTE[5]]), ""]
    # 2
    C = R["corpus"]
    L += ["## 2. 唯一 id、provenance 与 supporting facts", "",
          "按 `data/import_json.py` 的记录顺序（每个对话：对话轮，再接该对话的 observation、session summary；对话轮按 (id, text) 去重）在 `locomo10.json` 上重放："
          "id 序列与 `locomo_corpus_kg_input.jsonl`（%d 条）逐条相同：%s；对话轮文本逐条相同：%s；session summary 文本相同 %d 条。`locomo10.json` 的 observation 是按说话人分组的事实列表（字典），"
          "语料中为格式化后的文本（每行「说话人: 事实」），该格式化脚本不在本机（import_json.py 直接写入字典），故 observation 只核对 id。每条记录由此得到所属对话；"
          "全量抽取记录与语料逐条对应（id 相同，文本空白归一后相同）：%s。" % (C["records"], "是" if C["replay_ids_equal"] else "否", "是" if C["replay_equal"] else "否",
                                                           C["summary_text_equal"], "是" if C["extraction_order_equal"] else "否"), "",
          "- 唯一 id：对话轮 `<对话>:<dia_id>`（例 `%s`）；observation / session summary 记录 `<对话>:<id 去掉对话前缀>`（例 `%s`、`%s`）。全部 %d 个 uid 互不相同：%s。"
          "原 id 不同值 %d 个；同一对话内重复的 dia_id：%d。" % (C["examples"]["turn"], C["examples"]["observation"], C["examples"]["session_summary"], C["records"],
                                                    "是" if C["uids_unique"] else "否", C["ids_distinct"], C["repeated_id_within_conversation"]),
          "- 记录类别：对话轮 %d；observation %d；session summary %d。以 `conv-N` 开头的 %d 条 = 官方数据每个 session 的 `observation`（按说话人列出的事实句）与 `session_summary`（session 摘要），"
          "由 LoCoMo 作者生成（README：observations / session summaries），不是对话原文；每个对话每个 session 各一条（10 个对话 session 数：%s）。词数中位数：对话轮 %.0f，observation %.0f，session summary %.0f。" % (
              C["kinds"].get("turn", 0), C["kinds"].get("observation", 0), C["kinds"].get("session_summary", 0),
              C["kinds"].get("observation", 0) + C["kinds"].get("session_summary", 0), "、".join("%s %d" % kv for kv in C["sessions"].items()),
              C["words"]["turn"]["median"], C["words"]["observation"]["median"], C["words"]["session_summary"]["median"]),
          "- 处理：这 %d 条在建图语料中（原 KG 从它们抽取了三元组，见下表），本阶段保留为独立记录（uid 如上），supporting facts 只指向对话轮；是否在 refine 段落中使用留待后续规格。" % (
              C["kinds"].get("observation", 0) + C["kinds"].get("session_summary", 0)),
          "- 文本相同的记录：段落 id 为文本哈希，%d 条记录对应 %d 个段落 id（text_dict %d，全部在其中：%s）；%d 个段落 id 被多条记录共用（%d 条记录，其中跨对话 %d 个），例：%s。" % (
              C["records"], C["text_ids"], C["text_dict"], "是" if C["text_ids_in_text_dict"] == C["text_ids"] else "否", C["shared_text_ids"], C["shared_text_records"],
              C["shared_text_cross_conversation"], "；".join(" = ".join(x) for x in C["shared_examples"])),
          "- 写出：`data/%s`（uid、原 id、对话、类别、段落 id、文本）。" % C["file"], ""]
    S = R["sources"]
    cnt = S["counts"]

    def c(k, loop="edge"):
        return cnt.get("%s|%s" % (loop, k), 0)
    n_edge = c("no source") + c("1 text") + c(">1 texts")
    L += ["σ(e) = `TripleSources`（全量抽取记录；按 (头名, 关系, 尾名) 与记录中的三元组匹配），段落 id → uid。`runs/locomo/triple_sources.json`。", "",
          "| 项 | 非自环边 | 自环 |", "|---|---|---|",
          "| 边 | %d | %d |" % (n_edge, c("no source", "self_loop") + c("1 text", "self_loop") + c(">1 texts", "self_loop")),
          "| 无来源（全量记录中没有该三元组） | %d | %d |" % (c("no source"), c("no source", "self_loop")),
          "| 其中在不完整运行中有 | %d | %d |" % (c("no source; found in the partial run"), c("no source; found in the partial run", "self_loop")),
          "| 来源 1 个段落 / 多个段落 | %d / %d | %d / %d |" % (c("1 text"), c(">1 texts"), c("1 text", "self_loop"), c(">1 texts", "self_loop")),
          "| 来源唯一对应一条记录（uid） | %d | %d |" % (c("unique record"), c("unique record", "self_loop")),
          "| 来源含被多条记录共用的段落 | %d | %d |" % (c("text shared by >1 record"), c("text shared by >1 record", "self_loop")),
          "| 来源都在 1 个对话 / 跨多个对话 | %d / %d | %d / %d |" % (c("1 conversation"), c(">1 conversations"), c("1 conversation", "self_loop"), c(">1 conversations", "self_loop")),
          "| 来源只有对话轮 / 只有 observation、summary / 两者都有 | %d / %d / %d | %d / %d / %d |" % (
              c("only turns"), c("only observation / summary"), c("turns and observation / summary"),
              c("only turns", "self_loop"), c("only observation / summary", "self_loop"), c("turns and observation / summary", "self_loop")),
          "", "有来源的非自环边每条的来源段落数：中位数 %.0f，均值 %.2f，最大 %d。" % (S["texts_per_edge"]["median"], S["texts_per_edge"]["mean"], S["texts_per_edge"]["max"]), ""]
    Q = R["qa"]
    L += ["supporting facts：官方 `data/generate_qa.py` 在 `locomo10.json` 上重放，%d 题与 `locomo.json` 逐题相同（question、answer、supporting_facts、context）：%s；每题由此得到对话与类别，"
          "supporting fact `<对话>:<dia_id>`。" % (Q["kept"], "是" if Q["replay_equal"] else "否"), "",
          "| 项 | 数值 |", "|---|---|",
          "| supporting fact 条目：定位到 uid 且文本与 context 相同 / 未定位 | %d / %d |" % (Q["sf"]["found"], Q["sf"]["missing"]),
          "| 全部 supporting facts 都定位到的题 | %d / %d |" % (Q["sf"]["questions_all_found"], Q["kept"]),
          "| 只凭 (dia_id, context 文本) 在语料中查找（不用对话信息）：唯一 / 多条 / 无 | %d / %d / %d |" % tuple(Q["sf"]["by_id_and_text_alone"].get(k, 0) for k in ("unique", "ambiguous", "none")),
          "| 每题 supporting facts 数（1 / 2 / 3 / ≥4） | %s |" % " / ".join(str(Q["sf_per_question"].get(str(k), Q["sf_per_question"].get(k, 0))) for k in (1, 2, 3, 4)),
          "| evidence 中有不在对话里的 dia_id（被 generate_qa 丢掉）的题 | %d |" % Q["evidence_partly_invalid"],
          "", "写出：`data/%s`（qid = `locomo-<序号>`，locomo.json 顺序；类别、对话、uid 形式的 supporting_facts / context、是否在前 1000 题）、`data/benchmarks/locomo_1000_ids.txt`。" % Q["file"], ""]
    # 3
    cats = sorted(Q["raw_by_category"], key=int)
    L += ["## 3. 题集", "",
          "类别编号来自 `locomo10.json` 的 `category`。官方评测代码（`task_eval/evaluation.py`、`gpt_utils.py`）中：1 按子答案拆分算 F1（multi-hop），2 提示「用对话日期回答」（temporal），"
          "5 为二选一「Not mentioned in the conversation」（adversarial），3 的答案按「;」取第一个；3 与 4 在代码中没有写名称（注释只写 [2, 3, 4] 为 single-hop、temporal、open-domain）。", "",
          "| 类别 | locomo10.json | 无 answer 字段被丢弃 | 无有效 evidence 被丢弃 | locomo.json（1533） | 前 1000 | 第 1001–1533 |", "|---|---|---|---|---|---|---|"]
    for k in cats:
        L.append("| %s（%s） | %d | %d | %d | %d | %d | %d |" % (k, CAT[int(k)], Q["raw_by_category"][k], Q["dropped"].get("no answer field|%s" % k, 0),
                                                         Q["dropped"].get("no evidence in the conversation|%s" % k, 0), Q["by_category"].get(k, 0), Q["first_1000"].get(k, 0), Q["rest"].get(k, 0)))
    L.append("| 合计 | %d | %d | %d | %d | %d | %d |" % (Q["raw_total"], sum(v for kk, v in Q["dropped"].items() if kk.startswith("no answer")),
                                                      sum(v for kk, v in Q["dropped"].items() if kk.startswith("no evidence")), Q["kept"], sum(Q["first_1000"].values()), sum(Q["rest"].values())))
    convs = list(Q["all_conversations"])
    L += ["", "| 对话 | " + " | ".join(convs) + " |", "|---|" + "---|" * len(convs),
          "| locomo.json 题数 | " + " | ".join(str(Q["all_conversations"][c_]) for c_ in convs) + " |",
          "| 前 1000 | " + " | ".join(str(Q["first_conversations"][c_]) for c_ in convs) + " |",
          "| 第 1001–1533 | " + " | ".join(str(Q["rest_conversations"][c_]) for c_ in convs) + " |", "",
          "- 不可回答题：adversarial（类别 5）在 `locomo10.json` 中没有 `answer` 字段（只有 `adversarial_answer`），被 `generate_qa.py` 全部丢弃；locomo.json 中类别 5：%d 题。" % Q["adversarial_kept"],
          "- 原评测（`atlas_rag/evaluation/benchmark.py`，2026-03-11 / 12）：`data[:1000]` 取文件前 1000 题（不随机），EM / F1 对 `answer` 字符串，不分类别，没有类别 2 的日期提示，"
          "类别 3 的多个答案（含「;」的 %d 题，前 1000 中 %d 题）不拆分；gold 段落写成 `dia_id: 文本`，与语料文本格式（`说话人: 文本`）不同。" % (Q["cat3_with_semicolon"], Q["cat3_with_semicolon_first"]), ""]
    # 4
    Sp = R["split"]
    L += ["## 4. 切分", "",
          "前 1000 题（qid locomo-0000 … locomo-0999），`numpy.random.default_rng(%d).permutation(1000)` 的前 500 个位置 → A，其余 → B，各保持文件顺序（同 heldout_hotpot.split）。"
          "`runs/locomo/split.json`、`A.txt`、`B.txt`；A 列表 sha256 `%s…`，B `%s…`。" % (SEED, Sp["sha256_A"][:16], Sp["sha256_B"][:16]), "",
          "| 半区 | 题数 | 类别 %s | 对话 %s |" % (" / ".join(cats), " / ".join(convs)), "|---|---|---|---|"]
    for h in ("A", "B"):
        L.append("| %s | %d | %s | %s |" % (h, Sp[h], " / ".join(str(Sp["categories"][h].get(k, 0)) for k in cats), " / ".join(str(Sp["conversations"][h].get(c_, 0)) for c_ in convs)))
    L.append("")
    # 5
    L += ["## 5. KG 统计（§3 口径）", "",
          "qcover.io.graph（口径 A：有向关系边，同一 (头, 尾) 合并计权，不含自环）；中枢阈值 = 实体加权度的第 99 百分位（`np.percentile`，同 2wiki 15、HotpotQA 10 的规则）；中枢 H_rel+lit；"
          "B 的搜索同 heldout_half.b_search（从非中枢节点的最大中枢负载起逐个往上，取有负载区域数最接近 500 者，同距取较小 B，有负载区域数低于 350 停止）；"
          "Cov、负载、b = 5 小组同 partition_ablation_cov.measure。", "",
          "| 项 | 原 KG（复制的 graphml） | 只用全量运行重建 |", "|---|---|---|"]
    K0, K1 = R["kg"]["locomo"], R["kg"]["locomo_full"]

    def both(f):
        return "| %s | %s | %s |" % (f[0], f[1](K0), f[1](K1))
    for f in (("实体（图中节点）/ 孤立节点", lambda k: "%d / %d" % (k["meta"]["n"], k["isolated"])),
              ("有向关系边（含自环）/ 自环", lambda k: "%d / %d" % (k["meta"]["directed_relation_edges"], k["meta"]["self_loops"])),
              ("**w(E)**（非自环有向关系边）/ 不同 (头, 尾) 对", lambda k: "%d / %d" % (k["meta"]["m_weighted"], k["meta"]["unique_pairs"])),
              ("加权度 p50 / p90 / p95 / p99 / p99.9 / 最大", lambda k: " / ".join("%.1f" % k["deg_q"][q] for q in ("50", "90", "95", "99", "99.9")) + " / %.0f" % k["deg_max"]),
              ("**中枢阈值**（第 99 百分位）；前 1% 的加权度；度 ≥ 阈值的实体占比", lambda k: "%.2f；%.0f；%.2f%%" % (k["hub_degree_p99"], k["top1"], 100 * k["share_ge_p99"])),
              ("H_deg / H_rel / 字面量节点 / **中枢 H_rel+lit**", lambda k: "%d / %d / %d / %d" % (k["H_deg"], k["H_rel"], k["literals"], k["H"])),
              ("加权度最高的实体（度；是否中枢）", lambda k: "；".join("%s（%.0f；%s）" % (n, d, "是" if h else "否") for n, d, h in k["top_degree"][:5])),
              ("G′ 连通分量 / 负载超过 B* 的分量", lambda k: "%d / %d" % (k["components"], k["large_components"])),
              ("非中枢最大中枢负载 max h(x)（B 搜索起点）", lambda k: "%d" % k["b_search"]["h_max"]),
              ("**B\\***（N = 500）", lambda k: "%d" % k["b_search"]["B"]),
              ("区域 / **非空区域**", lambda k: "%d / %d" % (k["partition"]["regions"], k["partition"]["nonempty"])),
              ("m′ / w(Cut) / **Cov**", lambda k: "%.0f / %.0f / %.4f" % (k["partition"]["m_prime"], k["partition"]["cut"], k["partition"]["cov"])),
              ("负载（最小 / 中位数 / 最大，非空区域）；**每区域平均三元组**", lambda k: "%.0f / %.1f / %.0f；%.2f" % (k["partition"]["load_min"], k["partition"]["load_median"], k["partition"]["load_max"], k["mean_load"])),
              ("**b = 5 小组**（有三元组）", lambda k: "%d" % k["partition"]["groups"])):
        L.append(both(f))
    L += ["", "B 搜索网格（B：有负载区域数）：原 KG %s；重建 %s。" % (
        "，".join("%d：%d" % (x["B"], x["with_load"]) for x in K0["grid"]), "，".join("%d：%d" % (x["B"], x["with_load"]) for x in K1["grid"])), ""]
    # 6
    Pl = R["passages"]["locomo"]
    L += ["## 6. 段落选取（只分析，不实现）", "",
          "现有规则（dense_v4.region_passages，V4-500 / V4-472 所用）：各小组锚点的焦点段落（以锚点为标题的段落，否则区域上下文的第一段）按小组顺序在前，再接按标题实体分配给该区域的段落（语料顺序），1500 词截断"
          "（multihop_pilot.cap：按顺序放入，放不下的跳过）。LoCoMo 的记录没有标题（对话轮为「说话人: 文本」），这两步都无从对应。", "",
          "provenance 方案（候选）：区域的候选段落 = 该区域全部三元组（诱导边 + 中枢三元组，同 batch_refine.setup）的 σ(e) 的并集；"
          "排序 (a) 按支持该区域三元组的条数降序，同数按语料顺序；(b) 只按语料顺序（对话时间顺序）；上限同现有 1500 词（同一截断函数）。"
          "下表为原 KG、B\\* 划分的 %d 个有三元组的区域。" % Pl["support"]["regions"], "",
          "| 项 | 最小 | 中位数 | 均值 | p90 | 最大 |", "|---|---|---|---|---|---|"]

    def drow(name, d, f="%.0f"):
        return "| %s | %s |" % (name, " | ".join(f % d[k] for k in ("min", "median", "mean", "p90", "max")))
    L += [drow("区域三元组", Pl["region_triples"]), drow("候选段落数（不截断）", Pl["support"]["candidates"]), drow("候选词数（不截断）", Pl["support"]["candidate_words"]),
          drow("(a) 截断后段落数", Pl["support"]["kept"]), drow("(a) 截断后词数", Pl["support"]["kept_words"]),
          drow("(a) 截断后有来源段落在内的三元组占比", Pl["support"]["triple_coverage"], "%.3f"),
          drow("(b) 截断后段落数", Pl["corpus"]["kept"]), drow("(b) 截断后有来源段落在内的三元组占比", Pl["corpus"]["triple_coverage"], "%.3f"),
          drow("候选段落涉及的对话数", Pl["conversations_per_region"]), "",
          "被 1500 词截断的区域：%d / %d；区域三元组中无来源（σ 为空）的：%d。σ 文档（GraphRefine 口径：来源段落按语料顺序以空行拼接）每条三元组字符数：中位数 %.0f，均值 %.1f。" % (
              Pl["support"]["regions_capped"], Pl["support"]["regions"], Pl["support"]["triples_without_source"],
              Pl["sigma_doc_chars"]["median"], Pl["sigma_doc_chars"]["mean"]), "",
          "2wiki / HotpotQA 上现有规则与 provenance 规则的段落集合重合度（同一区域：2wiki V4-500 的 500 个区域、HotpotQA V4-472 的 473 个区域；现有 = sample.json 的 passages（截断后），"
          "现有全部 = passages + left_out（截断前）；provenance = 上面的候选（不截断）与 (a)（截断）；逐区域比例取均值 / 中位数，合计为全部区域相加后的比例）：", "",
          "| 量 | 2wiki 均值 | 2wiki 中位数 | HotpotQA 均值 | HotpotQA 中位数 |", "|---|---|---|---|---|"]
    Rf = R["passages"]["ref"]
    for k, lab in (("kept_in_prov", "provenance 候选中被现有规则（截断后）选中的比例"), ("prov_in_kept", "现有规则（截断后）选中的段落中属于 provenance 候选的比例"),
                   ("jac_kept", "Jaccard（现有截断后，provenance 候选）"), ("all_in_prov", "provenance 候选中在现有全部（截断前）中的比例"),
                   ("prov_in_all", "现有全部（截断前）中属于 provenance 候选的比例"), ("jac_all", "Jaccard（现有截断前，provenance 候选）"),
                   ("provcap_in_kept", "provenance (a) 截断后的段落中被现有规则（截断后）选中的比例"), ("jac_cap", "Jaccard（现有截断后，provenance (a) 截断后）")):
        L.append("| %s | %.3f | %.3f | %.3f | %.3f |" % (lab, Rf["2wiki"][k]["mean"], Rf["2wiki"][k]["median"], Rf["hotpotqa"][k]["mean"], Rf["hotpotqa"][k]["median"]))
    for k, lab in (("cur_n", "现有规则（截断后）段落数"), ("cur_words", "现有规则（截断后）词数"), ("prov_n", "provenance 候选段落数"), ("prov_words", "provenance 候选词数"),
                   ("provcap_n", "provenance (a) 截断后段落数")):
        L.append("| %s | %.1f | %.0f | %.1f | %.0f |" % (lab, Rf["2wiki"][k]["mean"], Rf["2wiki"][k]["median"], Rf["hotpotqa"][k]["mean"], Rf["hotpotqa"][k]["median"]))
    L += ["", "合计：2wiki 现有截断后 %d 段、provenance 候选 %d 段、交集 %d；HotpotQA 现有 %d、provenance %d、交集 %d。区域三元组中无来源：2wiki %d / %d，HotpotQA %d / %d。" % (
        Rf["2wiki"]["micro"]["K"], Rf["2wiki"]["micro"]["P"], Rf["2wiki"]["micro"]["KP"], Rf["hotpotqa"]["micro"]["K"], Rf["hotpotqa"]["micro"]["P"], Rf["hotpotqa"]["micro"]["KP"],
        Rf["2wiki"]["edges_no_source"], Rf["2wiki"]["edges"], Rf["hotpotqa"]["edges_no_source"], Rf["hotpotqa"]["edges"]), ""]
    # 7
    Es = R["estimate"]
    ev_kgs = len(Es["eval"]["kgs"])
    L += ["## 7. 估算（N = 500，原 KG）", "",
          "按已有运行的实测单位费用外推（模型与价格同现有：DeepSeek-V4.1-Flash $0.14 / $0.42 每百万 token；评测读者同主表）；两个数字分别按 2wiki、HotpotQA 的单位费用。只算新调用，不计缓存。", "",
          "| 步骤 | 依据 | 费用（按 2wiki / HotpotQA） | 耗时（小时） |", "|---|---|---|---|",
          "| V4 出题 | %d 个小组；每次输入 token 按区域段落词数线性外推（2wiki %.0f 词 → %.0f token，HotpotQA %.0f 词 → %.0f token；LoCoMo (a) 截断后均值 %.0f 词 → %.0f token），输出 token 同各自每次均值 | $%.2f / $%.2f | %.2f / %.2f |" % (
              Es["v4_gen"]["groups"], Es["v4_gen"]["fit"]["words"]["2wiki"], Es["v4_gen"]["fit"]["tin"]["2wiki"], Es["v4_gen"]["fit"]["words"]["hotpotqa"], Es["v4_gen"]["fit"]["tin"]["hotpotqa"],
              Es["v4_gen"]["words"], Es["v4_gen"]["tin_per_call"], Es["v4_gen"]["usd"][0], Es["v4_gen"]["usd"][1], Es["v4_gen"]["hours"][0], Es["v4_gen"]["hours"][1]),
          "| V4 refine + old_fact | 500 批；按每小组的 refine + old_fact 费用与耗时 | $%.2f / $%.2f | %.2f / %.2f |" % (Es["v4_refine"]["usd"][0], Es["v4_refine"]["usd"][1], Es["v4_refine"]["hours"][0], Es["v4_refine"]["hours"][1]),
          "| N1 refine + old_fact | 500 批；按每条区域三元组的费用（%.0f 条） | $%.2f / $%.2f | %.2f（HotpotQA 单位耗时） |" % (Es["n1"]["triples"], Es["n1"]["usd"][0], Es["n1"]["usd"][1], Es["n1"]["hours"]),
          "| Q-Refine（A 500） | (Q-dev) 的运行前估计（500 题，含编辑判定） | $%.2f | %.2f |" % (Es["q"]["usd"], Es["q"]["hours"]),
          "| GraphRefine | %d 次调用（非自环三元组）；每次输入 token 按 σ 文档字符数线性外推（LoCoMo %.0f token），输出 token 取两数据集均值 | $%.2f | %.2f（并发 16） |" % (
              Es["gr"]["calls"], Es["gr"]["tin_per_call"], Es["gr"]["usd"], Es["gr"]["hours"]),
          "| 主表口径评测（每个 KG） | 1000 题：topN 10 五检索器、topN 20 SimpleGraph + ToG、Subgraph 2 跳，读者修正 + equiv-v1；按 GraphRefine 评测的每题费用与耗时 | $%.2f / $%.2f | %.2f / %.2f |" % (
              Es["eval"]["per_kg_usd"][0], Es["eval"]["per_kg_usd"][1], Es["eval"]["per_kg_hours"][0], Es["eval"]["per_kg_hours"][1]),
          "| 评测合计（%s，%d 个 KG） | 同上 × %d | $%.2f / $%.2f | %.1f / %.1f |" % ("、".join(Es["eval"]["kgs"]), ev_kgs, ev_kgs, ev_kgs * Es["eval"]["per_kg_usd"][0], ev_kgs * Es["eval"]["per_kg_usd"][1],
                                                                      ev_kgs * Es["eval"]["per_kg_hours"][0], ev_kgs * Es["eval"]["per_kg_hours"][1])]
    lo = Es["v4_gen"]["usd"][0] + Es["v4_refine"]["usd"][0] + Es["n1"]["usd"][0] + Es["q"]["usd"] + Es["gr"]["usd"] + ev_kgs * Es["eval"]["per_kg_usd"][0]
    hi = Es["v4_gen"]["usd"][1] + Es["v4_refine"]["usd"][1] + Es["n1"]["usd"][1] + Es["q"]["usd"] + Es["gr"]["usd"] + ev_kgs * Es["eval"]["per_kg_usd"][1]
    hl = Es["v4_gen"]["hours"][0] + Es["v4_refine"]["hours"][0] + Es["n1"]["hours"] + Es["q"]["hours"] + Es["gr"]["hours"] + ev_kgs * Es["eval"]["per_kg_hours"][0]
    hh = Es["v4_gen"]["hours"][1] + Es["v4_refine"]["hours"][1] + Es["n1"]["hours"] + Es["q"]["hours"] + Es["gr"]["hours"] + ev_kgs * Es["eval"]["per_kg_hours"][1]
    L += ["| **合计** | | **$%.2f / $%.2f** | **%.1f / %.1f**（串行） |" % (lo, hi, hl, hh), "",
          "单位费用来源：V4 出题与 refine（2wiki V4-500：`reports/heldout/2wiki.md` §2、§6；HotpotQA V4-472：`reports/heldout/hotpotqa.md` §2、§7，refine 耗时取流式设置后的平均批耗时 188 秒 × 473 批 / 8 并发）；"
          "N1（`reports/heldout/2wiki_n1.md` §4、`reports/heldout/hotpotqa.md` §7，区域三元组 m′ − w(Cut)：2wiki %.0f、HotpotQA %.0f，`runs/paper/partition_ablation_cov/`）；"
          "Q-Refine（`reports/heldout/2wiki.md` §0 的 (Q-dev) 运行前估计）；"
          "GraphRefine 与评测（`reports/graphrefine/graphrefine.md` §1、§5，评测耗时取 run.log：2wiki 51 分钟，HotpotQA 暂停前 24 分钟 + 恢复后 46 分钟）。LoCoMo 的段落比 2wiki / HotpotQA 短，按段落词数外推出题输入时截距项（指令与三元组）不变。"
          "V4 小组数用 b = 5 有三元组的小组（未扣除无可选锚点的小组）。" % (Es["n1"]["ref_triples"]["2wiki"], Es["n1"]["ref_triples"]["hotpotqa"]), "",
          "本次检查用时 %.0f 秒；联网连接尝试：%d 次。" % (R["seconds"], R["net"])]
    REP.parent.mkdir(parents=True, exist_ok=True)
    REP.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "ingest":
        ingest()
    elif cmd == "check":
        check()
    elif cmd == "report":
        report()
    else:
        raise SystemExit("usage: locomo_data.py ingest | check | report")


if __name__ == "__main__":
    main()
