"""MuSiQue stage 1: data ingestion and checks. No API call; the source files are only read. Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/musique_data.py ingest   # copy into data/, md5 / sha256, KG pickle
    PYTHONPATH=src:third_party:experiments python experiments/musique_data.py check    # offline checks -> runs/musique/check.json
    PYTHONPATH=src:third_party:experiments python experiments/musique_data.py report   # reports/musique/stage1.md

Source (read only): AutoGraph-R1 ($QCOVER_AUTOGRAPH_R1_ROOT, default ~/projects/AutoGraph-R1), the checkpoint
data/autograph/checkpoints/20260301_010653_qwen2.5-3B-autograph-easy-docsize15-textlinkingFalse-loose/global_step_50 (the
same checkpoint whose HotpotQA KG is ours, configs/data_sources.yaml): constructed_kg/musique_output (AutoSchemaKG, custom
triple schema, events / concepts off; Qwen3-Embedding-0.6B precompute), the corpus it was built from
(benchmark/musique_corpus_kg_input.json, benchmark/musique_corpus.json) and the QA file (benchmark/musique.json, 1000).
ingest: shutil.copy2 into the data root with the 2wiki / HotpotQA / LoCoMo layout (kg/graphml/musique_graph.graphml,
  kg/musique_output/{kg_graphml,precompute,triples_csv,kg_extraction}/, benchmarks/); of kg_extraction only the full run
  (11656 records), not the two incomplete runs (512, 128 records); md5 / sha256; kg/kg_musique.pkl = qcover.io.convert of
  the graphml. <data>/kg/musique_output/SOURCES.json, runs/musique/ingest.json.
check (offline; a NetGuard counts connections):
  1. triples_csv / graph vs the extraction runs (AutoSchemaKG json -> csv -> graphml, locomo_data.asg; the AutoGraph-R1
     copies of these two files differ from AutoGraph-R1-dev's only in the open() encoding arguments): re-run on the three
     files (must reproduce the shipped csv / graphml) and on the full run only (runs/musique/rebuild/full); precompute vs graphml.
  2. corpus: kg_input vs musique_corpus.json ("title: text"), ids (= titles) and paragraphs per title, the extraction
     record vs the corpus, passage ids (locomo_data.text_hash) vs text_dict. data/benchmarks/musique_corpus_pid.jsonl.
  3. QA: hop types; every question's 20 paragraphs matched to corpus passages by "title: text" (whitespace normalised);
     supporting paragraphs; titles repeated inside a question. data/benchmarks/musique_1000.json in the HotpotQA format
     (_id, question, answer, answer_aliases, type, context [[title, [text]]], supporting_facts [[title, 0]], plus
     gold_text_ids / paragraph_text_ids), the ids next to it.
  4. split A 500 / B 500: numpy default_rng(2026).permutation(1000)[:500] -> A, file order kept. runs/musique/split.json.
  5. σ(e) = TripleSources (full record); the edges without a source looked up in the incomplete runs.
  6. §3 statistics as LoCoMo stage 1 (locomo_data.kg_stats: hub threshold = 99th percentile of the weighted degree,
     H_rel+lit, B for N = 500 by heldout_half.b_search's rule, Cov, b = 5 groups), shipped KG and full-run rebuild.
  7. passages by provenance (analysis only; region candidates = σ of the region's triples, by support, 1500-word cap).
  8. estimates for N = 500 (locomo_data.estimate: measured 2wiki / HotpotQA unit costs).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import locomo_data as LD  # noqa: E402

R1 = Path(config.env("QCOVER_AUTOGRAPH_R1_ROOT") or REPO.parent / "AutoGraph-R1")
CKPT = "20260301_010653_qwen2.5-3B-autograph-easy-docsize15-textlinkingFalse-loose"
CK = R1 / "data" / "autograph" / "checkpoints" / CKPT / "global_step_50" / "actor" / "huggingface"
SRC_KG = CK / "constructed_kg" / "musique_output"
_REC = "_workspace_data_autograph_checkpoints_%s_global_step_50_actor_huggingface_musique_output_%s_1_in_1.json"
FULL_REC = _REC % (CKPT, "20260301020520")
PART_RECS = (_REC % (CKPT, "20260301020129"), _REC % (CKPT, "20260301020313"))
DATA = config.data_root()
TGT = DATA / "kg" / "musique_output"
OUT = REPO / "runs" / "musique"
REP = config.reports_dir() / "musique" / "stage1.md"
SEED = config.seed()
N_Q = 1000
PRECOMPUTE = ("musique_Qwen3-Embedding-0.6B_text_embeddings.pkl", "musique_eventFalse_conceptFalse_Qwen3-Embedding-0.6B_edge_embeddings.pkl",
              "musique_eventFalse_conceptFalse_Qwen3-Embedding-0.6B_edge_faiss.index", "musique_eventFalse_conceptFalse_Qwen3-Embedding-0.6B_node_embeddings.pkl",
              "musique_eventFalse_conceptFalse_Qwen3-Embedding-0.6B_node_faiss.index", "musique_eventFalse_conceptFalse_edge_list.pkl",
              "musique_eventFalse_conceptFalse_node_list.pkl", "musique_original_text_dict_with_node_id.pkl", "musique_text_faiss.index",
              "musique_text_list.pkl")
CSVS = ("missing_concepts_musique_from_json.csv", "text_edges_musique_from_json.csv", "text_nodes_musique_from_json.csv",
        "triple_edges_musique_from_json_without_emb.csv", "triple_nodes_musique_from_json_without_emb.csv")
BENCH_COPIES = (REPO / "third_party" / "DeepRefine" / "benchmark" / "musique.json", REPO.parent / "DeepRefine" / "benchmark" / "musique.json",
                REPO.parent / "REAfiner" / "code" / "benchmark" / "musique.json",
                REPO.parent / "AutoGraph-R1-dev" / "benchmark" / "musique.json")


def ws(s):
    return " ".join(str(s).split())


def show(p):
    p = Path(p)
    for root, lab in ((R1, "AutoGraph-R1"), (REPO, ""), (REPO.parent, "")):
        try:
            rel = p.relative_to(root)
        except ValueError:
            continue
        return (lab + "/" if lab else "") + str(rel)
    return p.name


def copies():
    L = [("graphml", SRC_KG / "kg_graphml" / "musique_graph.graphml", DATA / "kg" / "graphml" / "musique_graph.graphml"),
         ("graphml", SRC_KG / "kg_graphml" / "musique_graph.graphml", TGT / "kg_graphml" / "musique_graph.graphml"),
         ("graph pickle (AutoSchemaKG, without passages)", SRC_KG / "kg_graphml" / "musique_without_concept.pkl", TGT / "kg_graphml" / "musique_without_concept.pkl")]
    L += [("precompute", SRC_KG / "precompute" / f, TGT / "precompute" / f) for f in PRECOMPUTE]
    L += [("triples_csv", SRC_KG / "triples_csv" / f, TGT / "triples_csv" / f) for f in CSVS]
    L += [("extraction record (full run)", SRC_KG / "kg_extraction" / FULL_REC, TGT / "kg_extraction" / FULL_REC),
          ("QA (benchmark file, 1000)", R1 / "benchmark" / "musique.json", DATA / "benchmarks" / "musique.json"),
          ("corpus the KG was extracted from", R1 / "benchmark" / "musique_corpus_kg_input.json", DATA / "benchmarks" / "musique_corpus_kg_input.json"),
          ("corpus (title, text)", R1 / "benchmark" / "musique_corpus.json", DATA / "benchmarks" / "musique_corpus.json")]
    return L


# ---------------------------------------------------------------- ingest
def ingest():
    from qcover.io.convert import convert
    rows = []
    for lab, src, tgt in copies():
        if not src.is_file():
            raise SystemExit("missing source %s" % show(src))
        st = src.stat()
        md5 = LD.digest(src, "md5")
        if tgt.exists() and LD.digest(tgt, "md5") == md5:
            done = "present"
        else:
            if tgt.exists():
                raise SystemExit("%s exists with other content; not overwritten" % tgt)
            tgt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, tgt)
            done = "copied"
        assert LD.digest(tgt, "md5") == md5, tgt
        assert LD.digest(src, "md5") == md5 and src.stat().st_mtime == st.st_mtime, "source changed: %s" % show(src)
        rows.append(dict(what=lab, source=show(src), target=str(tgt.relative_to(DATA)), size=st.st_size, mtime=LD._iso(st.st_mtime),
                         md5=md5, sha256=LD.digest(tgt, "sha256"), action=done))
    pkl = DATA / "kg" / "kg_musique.pkl"
    info = convert(DATA / "kg" / "graphml" / "musique_graph.graphml", pkl) if not pkl.exists() else dict(sha256=LD.digest(pkl, "sha256"))
    rows.append(dict(what="KG cache (qcover.io.convert of the graphml: networkx.read_graphml + pickle)", source="kg/graphml/musique_graph.graphml",
                     target=str(pkl.relative_to(DATA)), size=pkl.stat().st_size, mtime=LD._iso(pkl.stat().st_mtime), md5=LD.digest(pkl, "md5"),
                     sha256=info["sha256"], action="converted"))
    excluded = []
    for f in PART_RECS:
        p = SRC_KG / "kg_extraction" / f
        excluded.append(dict(source=show(p), size=p.stat().st_size, mtime=LD._iso(p.stat().st_mtime), md5=LD.digest(p, "md5"),
                             records=sum(1 for _ in open(p, encoding="utf-8"))))
    bench_md5 = LD.digest(R1 / "benchmark" / "musique.json", "md5")
    others = [dict(path=show(p), exists=p.exists(), same_md5=p.exists() and LD.digest(p, "md5") == bench_md5,
                   same_json=p.exists() and json.loads(p.read_text(encoding="utf-8")) == json.loads((R1 / "benchmark" / "musique.json").read_text(encoding="utf-8")))
              for p in BENCH_COPIES]
    out = dict(files=rows, excluded=excluded, bench_copies=others, when=LD._iso(time.time()))
    TGT.mkdir(parents=True, exist_ok=True)
    (TGT / "SOURCES.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ingest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        print("%-8s %s -> %s (%d bytes)" % (r["action"], r["source"], r["target"], r["size"]))
    return out


# ---------------------------------------------------------------- 1. extraction runs, csv, graph, precompute
def rebuild(files, out_dir):
    import contextlib
    import io
    j, c = LD.asg()
    schema = json.loads((LD.DEV / "benchmark" / "autograph" / "custom_schema.json").read_text(encoding="utf-8"))
    ex = out_dir / "kg_extraction"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    ex.mkdir(parents=True)
    for f in files:
        shutil.copy2(SRC_KG / "kg_extraction" / f, ex / f)
    csv_dir = out_dir / "triples_csv"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        j.custom_schema_json_2_csv("musique", str(ex), str(csv_dir), schema)
        c.csvs_to_graphml(triple_node_file=str(csv_dir / CSVS[4]), text_node_file=str(csv_dir / CSVS[2]), triple_edge_file=str(csv_dir / CSVS[3]),
                          text_edge_file=str(csv_dir / CSVS[1]), output_file=str(out_dir / "kg_graphml" / "musique_graph.graphml"), include_concept=False)
    return out_dir / "kg_graphml" / "musique_graph.graphml", buf.getvalue().count("Warning")


def extraction_check():
    import csv
    import networkx as nx
    csv.field_size_limit(sys.maxsize)
    res = {}
    files = sorted([FULL_REC, *PART_RECS])                 # AutoSchemaKG reads the directory in sorted order
    valid = {f: LD.valid_triples(SRC_KG / "kg_extraction" / f) for f in files}
    runs = {}
    for f in files:
        recs = LD._jsonl(SRC_KG / "kg_extraction" / f)
        runs[f] = dict(records=len(recs), ids=len({r["id"] for r in recs}), triples=sum(len(r["triple_extraction_dict"]) for r in recs), valid=len(valid[f]))
    rows = list(csv.DictReader(open(SRC_KG / "triples_csv" / CSVS[3], encoding="utf-8")))
    shipped = [(r[":START_ID"], r["relation"], r[":END_ID"]) for r in rows]
    allv = [t for f in files for t in valid[f]]
    res["runs"] = {("full" if f == FULL_REC else "partial %s" % f.split("_")[-4]): v for f, v in runs.items()}
    res["csv"] = dict(rows=len(shipped), equals_all_in_order=shipped == allv, equals_full=shipped == valid[FULL_REC])
    ga, wa = rebuild(files, OUT / "rebuild" / "all")
    same_csv = {f: LD.digest(OUT / "rebuild" / "all" / "triples_csv" / f, "md5") == LD.digest(SRC_KG / "triples_csv" / f, "md5") for f in CSVS}
    rows_of = lambda p: sorted(open(p, encoding="utf-8").read().splitlines()[1:])  # noqa: E731
    same_csv["missing_concepts rows (as a set)"] = rows_of(OUT / "rebuild" / "all" / "triples_csv" / CSVS[0]) == rows_of(SRC_KG / "triples_csv" / CSVS[0])
    Gs, Ga = nx.read_graphml(SRC_KG / "kg_graphml" / "musique_graph.graphml"), nx.read_graphml(ga)
    res["reproduce"] = dict(csv_identical=same_csv, graph_identical=LD.graph_signature(Gs) == LD.graph_signature(Ga), warnings=wa)
    del Ga
    gf, wf = rebuild([FULL_REC], OUT / "rebuild" / "full")
    Gf = nx.read_graphml(gf)
    from qcover.io.convert import convert
    convert(gf, OUT / "rebuild" / "full" / "kg_musique_full.pkl")

    def rel_edges(G):
        name = {n: a.get("id") for n, a in G.nodes(data=True)}
        return {(u, v): (name[u], a.get("relation"), name[v]) for u, v, a in G.edges(data=True) if a.get("type") == "Relation"}

    def ents(G):
        return {n: a for n, a in G.nodes(data=True) if a.get("type") == "entity"}
    es, ef = rel_edges(Gs), rel_edges(Gf)
    sf, sp = set(valid[FULL_REC]), {t for f in PART_RECS for t in valid[f]}
    kind = Counter("full only" if t in sf and t not in sp else "both" if t in sf else "partial only" if t in sp else "neither" for t in es.values())
    ns, nf = ents(Gs), ents(Gf)
    res["shipped_graph"] = dict(entities=len(ns), relation_edges=len(es), passages=sum(1 for _n, a in Gs.nodes(data=True) if a.get("type") == "passage"),
                                edge_triple_in=dict(kind))
    old_e, old_n = set(es.values()), {a.get("id") for a in ns.values()}
    res["full_rebuild"] = dict(entities=len(nf), relation_edges=len(ef), passages=sum(1 for _n, a in Gf.nodes(data=True) if a.get("type") == "passage"),
                               edges_removed=sum(1 for k in es if k not in ef), edges_added=sum(1 for k in ef if k not in es),
                               relation_changed=sum(1 for k in es if k in ef and es[k][1] != ef[k][1]),
                               entities_removed=sum(1 for n in ns if n not in nf), entities_added=sum(1 for n in nf if n not in ns),
                               file_id_changed=sum(1 for n in ns if n in nf and ns[n].get("file_id") != nf[n].get("file_id")), warnings=wf,
                               new_edge_texts=sum(1 for t in ef.values() if t not in old_e), new_node_names=sum(1 for a in nf.values() if a.get("id") not in old_n))
    return res


def precompute_check():
    import pickle

    import faiss
    import networkx as nx
    pre = TGT / "precompute"
    G = nx.read_graphml(DATA / "kg" / "graphml" / "musique_graph.graphml")
    el = pickle.load(open(pre / PRECOMPUTE[5], "rb"))
    nl = pickle.load(open(pre / PRECOMPUTE[6], "rb"))
    td = pickle.load(open(pre / PRECOMPUTE[7], "rb"))
    tl = pickle.load(open(pre / PRECOMPUTE[9], "rb"))
    rel = [(u, v) for u, v, a in G.edges(data=True) if a.get("type") == "Relation"]
    ent = [n for n, a in G.nodes(data=True) if a.get("type") == "entity"]
    pas = {n: a.get("id") for n, a in G.nodes(data=True) if a.get("type") == "passage"}

    def rows(f):
        x = np.asarray(pickle.load(open(pre / f, "rb")))
        return int(x.shape[0]), int(x.shape[1]) if x.ndim > 1 else None
    return dict(edge_list=len(el), edge_list_is_graph_relation_order=list(map(tuple, el)) == rel, node_list=len(nl), node_list_is_entities=list(nl) == ent,
                text_dict=len(td), text_dict_is_passages=set(td) == set(pas) and all(td[k] == pas[k] for k in td), text_list=len(tl),
                text_list_is_text_dict=list(tl) == list(td.values()), edge_emb=rows(PRECOMPUTE[1]), node_emb=rows(PRECOMPUTE[3]), text_emb=rows(PRECOMPUTE[0]),
                edge_faiss=faiss.read_index(str(pre / PRECOMPUTE[2])).ntotal, node_faiss=faiss.read_index(str(pre / PRECOMPUTE[4])).ntotal,
                text_faiss=faiss.read_index(str(pre / PRECOMPUTE[8])).ntotal, mtimes={f: LD._iso((SRC_KG / "precompute" / f).stat().st_mtime) for f in PRECOMPUTE})


# ---------------------------------------------------------------- 2. corpus
def corpus_check():
    import pickle
    inp = LD._jsonl(DATA / "benchmarks" / "musique_corpus_kg_input.json")
    cor = json.loads((DATA / "benchmarks" / "musique_corpus.json").read_text(encoding="utf-8"))
    recs = LD._jsonl(TGT / "kg_extraction" / FULL_REC)
    td = pickle.load(open(TGT / "precompute" / PRECOMPUTE[7], "rb"))
    same_corpus = len(inp) == len(cor) and all(x["text"] == "%s: %s" % (c["title"], c["text"]) and x["id"] == c["title"] for x, c in zip(inp, cor))
    comma = len(inp) == len(cor) and all(x["text"] == "%s: %s" % (c["title"].replace(",", " "), c["text"]) and x["id"] == c["title"].replace(",", " ")
                                         for x, c in zip(inp, cor))
    n_comma = sum(1 for c in cor if "," in c["title"])
    rec_order = len(recs) == len(inp) and all(r["id"] == x["id"] and ws(r["original_text"]) == ws(x["text"]) for r, x in zip(recs, inp))
    rec_exact = sum(1 for r, x in zip(recs, inp) if r["original_text"] == x["text"])
    rows, by_tid = [], defaultdict(list)
    for i, (x, c, rec) in enumerate(zip(inp, cor, recs)):
        tid = LD.text_hash(rec["original_text"])            # the passage id is the hash of the record's text (text_dict's value)
        by_tid[tid].append(i)
        rows.append(dict(pos=i, title=c["title"], text_id=tid, text=rec["original_text"], body=c["text"]))
    per_title = Counter(r["title"] for r in rows)
    missing = [r for r in rows if r["text_id"] not in td]
    texts = Counter(x["text"] for x in inp)
    p = DATA / "benchmarks" / "musique_corpus_pid.jsonl"
    with open(p, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    words = [len(r["text"].split()) for r in rows]
    return dict(records=len(inp), corpus_json=len(cor), kg_input_is_title_colon_text=same_corpus, kg_input_is_title_comma_space=comma,
                titles_with_comma=n_comma, extraction_order_equal=rec_order, extraction_text_exact=rec_exact,
                distinct_texts=len(texts), titles=len(per_title), paragraphs_per_title=LD.dist(list(per_title.values())),
                titles_with_more_than_one=sum(1 for v in per_title.values() if v > 1), top_titles=per_title.most_common(8),
                text_ids=len(by_tid), text_dict=len(td), text_ids_in_text_dict=sum(1 for t in by_tid if t in td),
                shared_text_ids=sum(1 for v in by_tid.values() if len(v) > 1),
                records_not_in_text_dict=[dict(pos=r["pos"], title=r["title"], chars=len(r["text"]), head=r["text"][:80]) for r in missing],
                words=LD.dist(words), file=str(p.relative_to(DATA))), rows


# ---------------------------------------------------------------- 3. QA
def qa_check(rows):
    qa = json.loads((DATA / "benchmarks" / "musique.json").read_text(encoding="utf-8"))
    by_text, by_body = defaultdict(list), defaultdict(list)
    for r in rows:
        by_text[ws("%s: %s" % (r["title"], r["body"]))].append(r["text_id"])     # musique_corpus.json's title and text
        by_body[ws(r["body"])].append(r["text_id"])
    out_items, st = [], Counter()
    hop = Counter()
    dup_title_q = dup_title_sup_q = 0
    for q in qa:
        hop[q["id"].split("__")[0]] += 1
        ctx, sf, pids, gids = [], [], [], []
        titles = Counter(p["title"] for p in q["paragraphs"])
        dup_title_q += any(v > 1 for v in titles.values())
        dup_title_sup_q += any(titles[p["title"]] > 1 for p in q["paragraphs"] if p["is_supporting"])
        for p in q["paragraphs"]:
            m = by_text.get(ws("%s: %s" % (p["title"], p["paragraph_text"])), [])
            st["paragraphs"] += 1
            st["paragraph_title_text" if m else "paragraph_not_title_text"] += 1
            if not m:                                       # the same body under another title in the corpus
                m = by_body.get(ws(p["paragraph_text"]), [])
                st["paragraph_body_only" if m else "paragraph_missing"] += 1
                if p["is_supporting"]:
                    st["supporting_body_only" if m else "supporting_missing"] += 1
            st["paragraph_ambiguous"] += len(set(m)) > 1
            pid = m[0] if m else None
            ctx.append([p["title"], [p["paragraph_text"]]])
            pids.append(pid)
            if p["is_supporting"]:
                st["supporting"] += 1
                st["supporting_found"] += bool(m)
                sf.append([p["title"], 0])
                gids.append(pid)
        st["questions_all_supporting_found"] += all(g is not None for g in gids)
        st["questions_all_paragraphs_found"] += all(x is not None for x in pids)
        out_items.append(dict(_id=q["id"], question=q["question"], answer=q["answer"], answer_aliases=q.get("answer_aliases", []), type=q["id"].split("__")[0],
                              context=ctx, supporting_facts=sf, gold_text_ids=gids, paragraph_text_ids=pids,
                              question_decomposition=q.get("question_decomposition", [])))
    p = DATA / "benchmarks" / "musique_1000.json"
    p.write_text(json.dumps(out_items, ensure_ascii=False), encoding="utf-8")
    p.with_name("musique_1000_ids.txt").write_text("".join(x["_id"] + "\n" for x in out_items), encoding="utf-8")
    gold = {g for x in out_items for g in x["gold_text_ids"] if g}
    return dict(questions=len(qa), ids_unique=len({q["id"] for q in qa}) == len(qa), answerable=dict(Counter(str(q.get("answerable")) for q in qa)),
                hop_types=dict(hop), paragraphs_per_question=dict(Counter(len(q["paragraphs"]) for q in qa)),
                supporting_per_question=dict(Counter(sum(p["is_supporting"] for p in q["paragraphs"]) for q in qa)),
                aliases=dict(questions_with_aliases=sum(1 for q in qa if q.get("answer_aliases")), mean=float(np.mean([len(q.get("answer_aliases", [])) for q in qa]))),
                match=dict(st), questions_with_repeated_title=dup_title_q, questions_supporting_title_repeated=dup_title_sup_q,
                gold_passages=len(gold), gold_share=len(gold) / len(rows), file=str(p.relative_to(DATA))), out_items


def make_split(items):
    ids = [x["_id"] for x in items]
    perm = np.random.default_rng(SEED).permutation(len(ids))
    a = set(perm[:len(ids) // 2].tolist())
    A = [q for k, q in enumerate(ids) if k in a]
    B = [q for k, q in enumerate(ids) if k not in a]
    s = dict(seed=SEED, n=len(ids), rule="numpy default_rng(seed).permutation(n)[:n // 2] -> A, file order kept (heldout_hotpot.split)", A=A, B=B)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    (OUT / "A.txt").write_text("\n".join(A) + "\n", encoding="utf-8")
    (OUT / "B.txt").write_text("\n".join(B) + "\n", encoding="utf-8")
    by = {x["_id"]: x for x in items}
    import hashlib
    return dict(A=len(A), B=len(B), hop_types={h: dict(Counter(by[q]["type"] for q in s[h])) for h in ("A", "B")},
                sha256_A=hashlib.sha256("\n".join(A).encode()).hexdigest(), sha256_B=hashlib.sha256("\n".join(B).encode()).hexdigest(), file="runs/musique/split.json")


# ---------------------------------------------------------------- 5. σ(e)
def triple_sources():
    from qcover.refine.passages import TripleSources
    data = LD.data_of(DATA / "kg" / "kg_musique.pkl", TGT / "precompute", "musique")
    ts = TripleSources(data, path=TGT / "kg_extraction" / FULL_REC)
    tps = [TripleSources(data, path=SRC_KG / "kg_extraction" / f) for f in PART_RECS]
    st = Counter()
    for e, (u, v) in enumerate(data["edge_list"]):
        loop = "self_loop" if u == v else "edge"
        n = len(ts.sources[e])
        st[(loop, "no source" if not n else "1 text" if n == 1 else ">1 texts")] += 1
        if not n:
            st[(loop, "no source; found in a partial run")] += any(tp.sources[e] for tp in tps)
    nsrc = [len(ts.sources[e]) for e, (u, v) in enumerate(data["edge_list"]) if u != v and ts.sources[e]]
    (OUT / "triple_sources.json").write_text(json.dumps(dict(record=FULL_REC, sources=ts.sources), ensure_ascii=False), encoding="utf-8")
    return dict(edges=len(data["edge_list"]), counts={"%s|%s" % k: v for k, v in sorted(st.items())},
                texts_per_edge=dict(median=float(np.median(nsrc)), mean=float(np.mean(nsrc)), max=int(max(nsrc)))), ts


# ---------------------------------------------------------------- 6. / 7. statistics, passages
def patch_specs():
    LD.patch_specs()
    base = dict(format="atlas_pickle", sha256=None, encoder_model="Qwen/Qwen3-Embedding-0.6B", kg_name="musique", benchmark="benchmarks/musique_1000.json")
    LD.EXTRA["musique"] = dict(base, name="musique", label="musique", kg="kg/kg_musique.pkl", precompute="kg/musique_output/precompute", hub_degree=None)
    LD.EXTRA["musique_full"] = dict(base, name="musique_full", label="musique (full run only)", kg=str(OUT / "rebuild" / "full" / "kg_musique_full.pkl"),
                                    precompute=None, hub_degree=None)


def passages(ctx, ts, rows):
    text = ts.text
    order = {}
    for r in rows:
        order.setdefault(r["text_id"], r["pos"])
    tri = LD.region_edges(ctx["G"], ctx["regs"], ts.edge_list)
    ncand, wcand, nkept, wkept, capped, cov_e, nsrc, ntitles = [], [], [], [], 0, [], 0, []
    title_of = {r["text_id"]: r["title"] for r in rows}
    for _r, es in tri.items():
        cand, kept, left = LD.prov_passages(es, ts.sources, order, text)
        ncand.append(len(cand))
        wcand.append(sum(len(text[t].split()) for t in cand))
        nkept.append(len(kept))
        wkept.append(sum(len(text[t].split()) for t in kept))
        capped += bool(left)
        ks = set(kept)
        src = [e for e in es if ts.sources[e]]
        nsrc += len(es) - len(src)
        cov_e.append(sum(1 for e in src if ks & set(ts.sources[e])) / len(src) if src else 1.0)
        ntitles.append(len({title_of.get(t) for t in cand}))
    lens = [min(len("\n\n".join(text[t] for t in sorted(ts.sources[e], key=lambda t: order.get(t, 0)))), LD.DOC_CHARS)
            for e, (u, v) in enumerate(ts.edge_list) if u != v]
    return dict(support=dict(regions=len(tri), candidates=LD.dist(ncand), candidate_words=LD.dist(wcand), kept=LD.dist(nkept), kept_words=LD.dist(wkept),
                             regions_capped=capped, triple_coverage=LD.dist(cov_e), triples_without_source=int(nsrc), titles=LD.dist(ntitles)),
                region_triples=LD.dist([len(es) for es in tri.values()]), sigma_doc_chars=LD.dist(lens))


# ---------------------------------------------------------------- check / report
def check():
    import chain_check as C
    os.environ["QCOVER_OFFLINE"] = "1"
    t0 = time.time()
    res = {}
    with C.NetGuard() as g:
        res["extraction"] = extraction_check()
        print("extraction", json.dumps(res["extraction"])[:700], flush=True)
        res["precompute"] = precompute_check()
        print("precompute", json.dumps({k: v for k, v in res["precompute"].items() if k != "mtimes"}), flush=True)
        res["corpus"], rows = corpus_check()
        res["qa"], items = qa_check(rows)
        print("qa", json.dumps(res["qa"])[:700], flush=True)
        res["split"] = make_split(items)
        res["sources"], ts = triple_sources()
        print("sources", res["sources"]["counts"], flush=True)
        patch_specs()
        res["kg"], ctx = {}, None
        for name in ("musique", "musique_full"):
            res["kg"][name], c = LD.kg_stats(name)
            ctx = ctx or c
            print(name, res["kg"][name]["b_search"], res["kg"][name]["partition"]["cov"], flush=True)
        res["passages"] = passages(ctx, ts, rows)
        refs = {ds: LD.ref_overlap(ds) for ds in LD.SPLITS}
        res["estimate"] = LD.estimate(res["kg"]["musique"], res["passages"], refs)
        res["ref_words"] = {ds: refs[ds]["cur_words"] for ds in refs}
        res["net"] = g.calls
    res["seconds"] = time.time() - t0
    (OUT / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("done in %.0f s, net %d" % (res["seconds"], res["net"]))


def f(x, d=2):
    return ("%%.%df" % d) % x


def yn(b):
    return "是" if b else "否"


def report():
    R = json.loads((OUT / "check.json").read_text(encoding="utf-8"))
    I = json.loads((OUT / "ingest.json").read_text(encoding="utf-8"))
    E, P, C, Q, S, K = R["extraction"], R["precompute"], R["corpus"], R["qa"], R["sources"], R["kg"]
    L = ["# MuSiQue 第一阶段：数据接入与检查", "",
         "代码：`experiments/musique_data.py`（不调用 API；源文件只读）；数据在 data 根目录（不提交），中间结果在 `runs/musique/`（git 忽略）。只列数字，不作结论。", "",
         "## 1. 接入", "",
         "来源：AutoGraph-R1 的 checkpoint `%s`（global_step_50，AutoGraph-R1 RL 训练的抽取模型，基座 qwen2.5-3B）在 2026-03-01 建的图 "
         "`constructed_kg/musique_output`（AutoSchemaKG，自定义三元组 schema，event / concept 关闭；向量 Qwen3-Embedding-0.6B）。"
         "我们现用的 HotpotQA 图来自同一 checkpoint（`configs/data_sources.yaml`；graphml md5 相同）；2wiki 的图来自 REAfiner，LoCoMo 的图由 qwen2.5-3b-instruct 抽取。"
         "抽取记录文件名中的模型路径以 `/workspace/data/...` 开头（不是本机路径）。" % CKPT, "",
         "| 内容 | 来源 | 复制到（data 根目录下） | 大小 | 源文件修改时间 | md5 |", "|---|---|---|---|---|---|"]
    for r in I["files"]:
        L.append("| %s | `%s` | `%s` | %d | %s | `%s` |" % (r["what"], r["source"], r["target"], r["size"], r["mtime"], r["md5"]))
    L += ["", "未复制（不完整的运行）：" + "；".join("`%s`（%d 字节，%d 条记录，%s）" % (x["source"].split("/")[-1], x["size"], x["records"], x["mtime"]) for x in I["excluded"]) + "。",
          "其他位置的 musique.json 与所用文件比较：" + "；".join("`%s` %s" % (x["path"], ("md5 相同" if x["same_md5"] else ("内容相同（json 相等）" if x["same_json"] else "不同")) if x["exists"] else "不存在")
                                             for x in I["bench_copies"]) + "。", "",
          "### triples_csv 与图是否混入不完整运行", "",
          "| 项 | 数值 |", "|---|---|"]
    for k, v in E["runs"].items():
        L.append("| %s：记录 / 不同 id / 三元组 / 有效三元组 | %d / %d / %d / %d |" % (k, v["records"], v["ids"], v["triples"], v["valid"]))
    L += ["| triple_edges.csv 行数 | %d |" % E["csv"]["rows"],
          "| csv = 三个运行的有效三元组（按文件名顺序拼接） | %s |" % yn(E["csv"]["equals_all_in_order"]),
          "| csv = 全量运行的有效三元组 | %s |" % yn(E["csv"]["equals_full"]),
          "| 用同一代码对三个文件重跑：csv 逐字节相同（missing_concepts 按行集合）；graphml 节点、边与属性相同 | %s；%s |" % (
              yn(all(E["reproduce"]["csv_identical"].values())), yn(E["reproduce"]["graph_identical"])),
          "| 原图：实体 / 关系边 / 段落节点 | %d / %d / %d |" % (E["shipped_graph"]["entities"], E["shipped_graph"]["relation_edges"], E["shipped_graph"]["passages"]),
          "| 原图关系边的 (头, 关系, 尾) 出现在：%s | %s |" % (" / ".join(sorted(E["shipped_graph"]["edge_triple_in"])),
                                                     " / ".join(str(E["shipped_graph"]["edge_triple_in"][k]) for k in sorted(E["shipped_graph"]["edge_triple_in"]))),
          "| 只用全量运行重建（`runs/musique/rebuild/full`）：实体 / 关系边 / 段落节点 | %d / %d / %d |" % (
              E["full_rebuild"]["entities"], E["full_rebuild"]["relation_edges"], E["full_rebuild"]["passages"]),
          "| 与原图相比：去掉的边 / 新增的边 / 关系不同的边 | %d / %d / %d |" % (E["full_rebuild"]["edges_removed"], E["full_rebuild"]["edges_added"], E["full_rebuild"]["relation_changed"]),
          "| 与原图相比：去掉的实体 / 新增的实体 / file_id 不同的实体 | %d / %d / %d |" % (
              E["full_rebuild"]["entities_removed"], E["full_rebuild"]["entities_added"], E["full_rebuild"]["file_id_changed"]),
          "| 重建图需要新编码的边文本 / 节点名 | %d / %d |" % (E["full_rebuild"]["new_edge_texts"], E["full_rebuild"]["new_node_names"]), "",
          "### precompute 与 graphml", "", "| 项 | 数值 |", "|---|---|",
          "| edge_list / 与 graphml 关系边（顺序）一致 | %d / %s |" % (P["edge_list"], yn(P["edge_list_is_graph_relation_order"])),
          "| node_list / 与 graphml 实体节点（顺序）一致 | %d / %s |" % (P["node_list"], yn(P["node_list_is_entities"])),
          "| text_dict / 与 graphml 段落节点一致；text_list = text_dict 的值 | %d / %s；%s |" % (P["text_dict"], yn(P["text_dict_is_passages"]), yn(P["text_list_is_text_dict"])),
          "| 向量行数（边 / 节点 / 文本，维度） | %d / %d / %d（%s） |" % (P["edge_emb"][0], P["node_emb"][0], P["text_emb"][0], P["edge_emb"][1]),
          "| faiss ntotal（边 / 节点 / 文本） | %d / %d / %d |" % (P["edge_faiss"], P["node_faiss"], P["text_faiss"]), ""]
    L += ["## 2. 语料", "", "| 项 | 数值 |", "|---|---|",
          "| kg_input 记录 / musique_corpus.json 条目 | %d / %d |" % (C["records"], C["corpus_json"]),
          "| kg_input 的 text =「标题: 正文」且 id = 标题（与 musique_corpus.json 逐条） | %s |" % yn(C["kg_input_is_title_colon_text"]),
          "| 同上，但标题中的逗号换成空格（含逗号的标题 %d 个） | %s |" % (C["titles_with_comma"], yn(C["kg_input_is_title_comma_space"])),
          "| 全量抽取记录与 kg_input 逐条对应（id 相同，文本空白归一后相同）；文本逐字相同的 | %s；%d |" % (yn(C["extraction_order_equal"]), C["extraction_text_exact"]),
          "| 段落 id = 抽取记录 original_text 的哈希（text_dict 的值即该文本） | 是 |",
          "| 不同文本 / 不同标题（id） | %d / %d |" % (C["distinct_texts"], C["titles"]),
          "| 每个标题的段落数 最小 / 中位数 / 均值 / p90 / 最大；有多段的标题 | %g / %g / %.2f / %g / %g；%d |" % (
              C["paragraphs_per_title"]["min"], C["paragraphs_per_title"]["median"], C["paragraphs_per_title"]["mean"], C["paragraphs_per_title"]["p90"],
              C["paragraphs_per_title"]["max"], C["titles_with_more_than_one"]),
          "| 段落最多的标题 | %s |" % "；".join("%s（%d）" % (t.replace("|", "\\|"), n) for t, n in C["top_titles"]),
          "| 段落 id（文本哈希）/ text_dict / 在 text_dict 中的 | %d / %d / %d |" % (C["text_ids"], C["text_dict"], C["text_ids_in_text_dict"]),
          "| 每段词数 最小 / 中位数 / 均值 / p90 / 最大 | %g / %g / %.1f / %g / %g |" % (C["words"]["min"], C["words"]["median"], C["words"]["mean"], C["words"]["p90"], C["words"]["max"])]
    if C["records_not_in_text_dict"]:
        L.append("| 不在 text_dict 中的记录（%d 条，列前 5） | %s |" % (len(C["records_not_in_text_dict"]), "；".join(
            "#%d %s（%d 字符）" % (x["pos"], x["title"].replace("|", "\\|"), x["chars"]) for x in C["records_not_in_text_dict"][:5])))
    L += ["", "写出：`data/%s`（位置、标题、段落 id、文本）。" % C["file"], ""]
    m = Q["match"]
    L += ["## 3. 题集", "", "| 项 | 数值 |", "|---|---|",
          "| 题数 / id 唯一 / answerable | %d / %s / %s |" % (Q["questions"], yn(Q["ids_unique"]), "，".join("%s %d" % kv for kv in Q["answerable"].items())),
          "| 跳数类型 | %s |" % "，".join("%s %d" % kv for kv in sorted(Q["hop_types"].items())),
          "| 每题段落数 | %s |" % "，".join("%s 段 %d 题" % kv for kv in sorted(Q["paragraphs_per_question"].items(), key=lambda t: -int(t[0]))),
          "| 每题 supporting 段落数 | %s |" % "，".join("%s 段 %d 题" % kv for kv in sorted(Q["supporting_per_question"].items())),
          "| 有 answer_aliases 的题 / 平均别名数 | %d / %.2f |" % (Q["aliases"]["questions_with_aliases"], Q["aliases"]["mean"]),
          "| 段落对应到语料：按「标题: 正文」/ 只按正文（语料中同一正文挂在另一个标题下）/ 未找到 / 对应到多个段落 id | %d / %d / %d / %d（共 %d） |" % (
              m.get("paragraph_title_text", 0), m.get("paragraph_body_only", 0), m.get("paragraph_missing", 0), m.get("paragraph_ambiguous", 0), m["paragraphs"]),
          "| supporting 段落：找到（其中只按正文）/ 未找到 | %d（%d）/ %d（共 %d） |" % (
              m.get("supporting_found", 0), m.get("supporting_body_only", 0), m.get("supporting_missing", 0), m["supporting"]),
          "| 全部 supporting 段落都找到的题 / 全部 20 段都找到的题 | %d / %d |" % (m.get("questions_all_supporting_found", 0), m.get("questions_all_paragraphs_found", 0)),
          "| 同一题内有重复标题的题 / supporting 段落的标题在该题内重复的题 | %d / %d |" % (Q["questions_with_repeated_title"], Q["questions_supporting_title_repeated"]),
          "| gold 段落（全部题的 supporting，去重）/ 语料 | %d / %d（%.2f%%） |" % (Q["gold_passages"], C["records"], 100 * Q["gold_share"]), "",
          "写出：`data/%s`（HotpotQA 格式：_id、question、answer、answer_aliases、type、context [[标题, [正文]]]、supporting_facts [[标题, 0]]，"
          "另加 gold_text_ids / paragraph_text_ids / question_decomposition）。同一题内标题重复时，按标题取段落的代码会把同名段落合并，"
          "gold 段落以 gold_text_ids 为准。" % Q["file"], "",
          "## 4. 切分", "",
          "1000 题，`numpy.random.default_rng(%d).permutation(1000)` 的前 500 个位置 → A，其余 → B，各保持文件顺序（同 heldout_hotpot.split / LoCoMo）。"
          "`runs/musique/split.json`、`A.txt`、`B.txt`；A 列表 sha256 `%s…`，B `%s…`。" % (SEED, R["split"]["sha256_A"][:16], R["split"]["sha256_B"][:16]), "",
          "| 半区 | 题数 | 跳数类型 |", "|---|---|---|"]
    for h in ("A", "B"):
        L.append("| %s | %d | %s |" % (h, R["split"][h], "，".join("%s %d" % kv for kv in sorted(R["split"]["hop_types"][h].items()))))
    L += ["", "## 5. σ(e)（TripleSources，全量抽取记录）", "", "| 项 | 数值 |", "|---|---|"]
    for k, v in S["counts"].items():
        L.append("| %s | %d |" % (k.replace("|", "：").replace("edge", "非自环边").replace("self_loop", "自环"), v))
    L += ["| 有来源的非自环边每条的来源段落数：中位数 / 均值 / 最大 | %g / %.2f / %d |" % (S["texts_per_edge"]["median"], S["texts_per_edge"]["mean"], S["texts_per_edge"]["max"]), ""]
    L += ["## 6. KG 统计（§3 口径）", "",
          "qcover.io.graph（口径 A）；中枢阈值 = 加权度第 99 百分位（同 2wiki 15、HotpotQA 10 的规则）；中枢 H_rel+lit；B 搜索同 heldout_half.b_search（N = 500）；"
          "Cov、负载、b = 5 小组同 partition_ablation_cov.measure。", "",
          "| 项 | 原 KG | 只用全量运行重建 |", "|---|---|---|"]

    def both(fn):
        return " | ".join(fn(K[n]) for n in ("musique", "musique_full"))
    L += ["| 实体 / 孤立节点 | %s |" % both(lambda k: "%d / %d" % (k["meta"]["n"], k["isolated"])),
          "| 有向关系边（含自环）/ 自环 | %s |" % both(lambda k: "%d / %d" % (k["meta"]["directed_relation_edges"], k["meta"]["self_loops"])),
          "| **w(E)** / 不同 (头, 尾) 对 | %s |" % both(lambda k: "%d / %d" % (k["meta"]["m_weighted"], k["meta"]["unique_pairs"])),
          "| 加权度 p50 / p90 / p95 / p99 / p99.9 / 最大 | %s |" % both(lambda k: " / ".join("%.1f" % k["deg_q"][q] for q in ("50", "90", "95", "99", "99.9")) + " / %g" % k["deg_max"]),
          "| **中枢阈值**（第 99 百分位）；度 ≥ 阈值的实体占比 | %s |" % both(lambda k: "%.2f；%.2f%%" % (k["hub_degree_p99"], 100 * k["share_ge_p99"])),
          "| H_deg / H_rel / 字面量节点 / **中枢 H_rel+lit** | %s |" % both(lambda k: "%d / %d / %d / %d" % (k["H_deg"], k["H_rel"], k["literals"], k["H"])),
          "| 加权度最高的实体（度；是否中枢） | %s |" % both(lambda k: "；".join("%s（%g；%s）" % (n.replace("|", "\\|"), d, yn(h)) for n, d, h in k["top_degree"][:6])),
          "| G′ 连通分量 / 负载超过 B* 的分量 | %s |" % both(lambda k: "%d / %d" % (k["components"], k["large_components"])),
          "| 非中枢最大中枢负载 max h(x) | %s |" % both(lambda k: "%g" % k["b_search"]["h_max"]),
          "| **B\\***（N = 500） | %s |" % both(lambda k: "%d" % k["b_search"]["B"]),
          "| 区域 / **非空区域** | %s |" % both(lambda k: "%d / %d" % (k["partition"]["regions"], k["partition"]["nonempty"])),
          "| m′ / w(Cut) / **Cov** | %s |" % both(lambda k: "%d / %d / %.4f" % (k["partition"]["m_prime"], k["partition"]["cut"], k["partition"]["cov"])),
          "| **每区域平均三元组** | %s |" % both(lambda k: "%.2f" % k["mean_load"]),
          "| **b = 5 小组**（有三元组） | %s |" % both(lambda k: "%d" % k["partition"]["groups"]), "",
          "B 搜索网格（原 KG，B：有负载区域数；B\\* 前后各 5 个；网格从 %d 到 %d）：" % (K["musique"]["grid"][0]["B"], K["musique"]["grid"][-1]["B"]) + "，".join(
              "%d：%d" % (g["B"], g["with_load"]) for g in K["musique"]["grid"] if abs(g["B"] - K["musique"]["b_search"]["B"]) <= 5) + "。", ""]
    PS = R["passages"]["support"]

    def drow(lab, d, fm="%.0f"):
        return "| %s | %s |" % (lab, " | ".join(fm % d[k] for k in ("min", "median", "mean", "p90", "max")))
    L += ["## 7. 段落选取（只分析，不实现）", "",
          "provenance 方案：区域的候选段落 = 该区域全部三元组（诱导边 + 中枢三元组）的 σ(e) 的并集，按支持该区域三元组的条数降序（同数按语料顺序），1500 词截断。"
          "下表为原 KG、B\\* 划分的 %d 个有三元组的区域。MuSiQue 的段落有标题（「标题: 正文」），但同一标题常有多段（§2），按标题分配段落的现有规则会把同名的多段一起分给一个区域。" % PS["regions"], "",
          "| 项 | 最小 | 中位数 | 均值 | p90 | 最大 |", "|---|---|---|---|---|---|",
          drow("区域三元组", R["passages"]["region_triples"]), drow("候选段落数（不截断）", PS["candidates"]), drow("候选词数（不截断）", PS["candidate_words"]),
          drow("截断后段落数", PS["kept"]), drow("截断后词数", PS["kept_words"]), drow("截断后有来源段落在内的三元组占比", PS["triple_coverage"], "%.3f"),
          drow("候选段落涉及的不同标题数", PS["titles"]), "",
          "被 1500 词截断的区域：%d / %d；区域三元组中无来源的：%d。σ 文档（GraphRefine 口径）每条三元组字符数：中位数 %.0f，均值 %.1f。" % (
              PS["regions_capped"], PS["regions"], PS["triples_without_source"], R["passages"]["sigma_doc_chars"]["median"], R["passages"]["sigma_doc_chars"]["mean"]), ""]
    es = R["estimate"]
    lo = lambda xs: "$%.2f–$%.2f" % (min(xs), max(xs)) if isinstance(xs, list) else "$%.2f" % xs  # noqa: E731
    hr = lambda xs: "%.2f–%.2f" % (min(xs), max(xs)) if isinstance(xs, list) else ("%.2f" % xs if xs is not None else "—")  # noqa: E731
    tot_lo = min(es["v4_gen"]["usd"]) + min(es["v4_refine"]["usd"]) + min(es["n1"]["usd"]) + es["q"]["usd"] + es["gr"]["usd"] + 5 * min(es["eval"]["per_kg_usd"])
    tot_hi = max(es["v4_gen"]["usd"]) + max(es["v4_refine"]["usd"]) + max(es["n1"]["usd"]) + es["q"]["usd"] + es["gr"]["usd"] + 5 * max(es["eval"]["per_kg_usd"])
    L += ["## 8. 估算（N = 500，原 KG；按 2wiki / HotpotQA 实测单价，两者各算一遍给出区间）", "",
          "| 步骤 | 依据 | 费用 | 耗时（小时） |", "|---|---|---|---|",
          "| V4 出题（defect-gen-dense-v2） | %d 个小组；每次调用输入 token 按区域段落词数线性外推（%.0f 词 → %.0f token） | %s | %s |" % (
              es["v4_gen"]["groups"], es["v4_gen"]["words"], es["v4_gen"]["tin_per_call"], lo(es["v4_gen"]["usd"]), hr(es["v4_gen"]["hours"])),
          "| V4 refine + old_fact | 按小组数缩放 | %s | %s |" % (lo(es["v4_refine"]["usd"]), hr(es["v4_refine"]["hours"])),
          "| N1 refine + old_fact | 按区域三元组数缩放（%d） | %s | %s |" % (es["n1"]["triples"], lo(es["n1"]["usd"]), hr(es["n1"]["hours"])),
          "| (Q-A) refine（A 500） | 按 2wiki (Q-dev) 每题 | %s | %s |" % (lo(es["q"]["usd"]), hr(es["q"]["hours"])),
          "| GraphRefine | 每条非自环三元组一次调用（%d），输入按 σ 文档字符数外推 | %s | %s |" % (es["gr"]["calls"], lo(es["gr"]["usd"]), hr(es["gr"]["hours"])),
          "| 评测（主表口径，每个 KG 1000 题）× 5 个 KG | 按 2wiki / HotpotQA 每题 | %s | %s |" % (
              lo([5 * x for x in es["eval"]["per_kg_usd"]]), hr([5 * x for x in es["eval"]["per_kg_hours"]])),
          "| **合计** | | **$%.2f–$%.2f** | |" % (tot_lo, tot_hi), "",
          "## 9. 调用、费用、时间", "", "| 项 | 调用 | 费用 | 时间 |", "|---|---|---|---|",
          "| 接入与检查（离线） | 0（联网连接尝试 %d 次） | $0 | %.0f 秒 |" % (R["net"], R["seconds"]), ""]
    REP.parent.mkdir(parents=True, exist_ok=True)
    REP.write_text("\n".join(L), encoding="utf-8")
    print("wrote", REP.relative_to(REPO))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "ingest":
        ingest()
    elif cmd == "check":
        check()
    elif cmd == "report":
        report()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
