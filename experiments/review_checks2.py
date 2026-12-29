"""Second round of review checks for the paper (reports/paper/main.pdf). Read only: evaluation outputs, run logs, samples,
the KGs; no LLM call. Numbers only, the paper is not changed.

    PYTHONPATH=src:third_party:experiments DQ_SETTING=hotpotqa python experiments/review_checks2.py hotpot       # 1. HotpotQA question count
    PYTHONPATH=src:third_party:experiments DQ_SETTING=hotpotqa python experiments/review_checks2.py cross        # 2. triples between groups
    PYTHONPATH=src:third_party:experiments DQ_SETTING=locomo   python experiments/review_checks2.py regions      # 3. LoCoMo regions
    PYTHONPATH=src:third_party:experiments DQ_SETTING=<ds>     python experiments/review_checks2.py seen <ds>   # 5 / 6. Table 9
    PYTHONPATH=src:third_party:experiments DQ_SETTING=<ds>     python experiments/review_checks2.py bounds <ds> # 6. Table 7, forest, gap
    PYTHONPATH=src:third_party:experiments python experiments/review_checks2.py report                          # 4. + reports/paper/review_checks2.md

1. Every evaluation reads data/benchmarks/hotpotqa_944.json (the benchmark's 1,000 rows, repeated _id dropped). Table 1 and
   Table 6 (appendix_handoff.scores) leave out a question when one of the four retrievers' calls failed (pooled.drop_failed);
   Table 3 and Figure 3 keep all 944 and score a failed (question, retriever) 0 (pooled_test). Here appendix_handoff.scores
   is run twice on HotpotQA, once as it is and once with the failed pairs at 0, and Table 1's cells, its Avg. columns and
   Table 6's HotpotQA and pooled cells are recomputed from the second.
2. weak_defect.group_edges: GROUP_TRIPLES = the region's triples with a group member as subject or object. For the b = 3
   and b = 5 runs on HotpotQA every region triple is classed (inside a group / between two groups / one end in no group /
   hub triple) and checked against the deduplicated questions of the groups that hold an end.
3. LoCoMo plan B: the partition's regions with load, the sample's regions, the refine batches, the region without a batch.
4. QCover - original KG in Table 6's format (HotpotQA under the 944-question rule); HippoRAG / HippoRAG2 await the main
   table's re-evaluation after the source passage fix.
5 / 6. Table 9 (insight3_coverage's rules, gold passages by insight2_tables.Data2) on the four datasets; coverage_bounds'
   first / second level, core facts and question coverage on MuSiQue (B = 149) and LoCoMo (plan B, B = 16).
-> runs/paper/review_checks2/*.json, reports/paper/review_checks2.md
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
from qcover import config  # noqa: E402
sys.path.insert(0, str(REPO / "experiments"))
RUNS, PAPER = REPO / "runs", config.reports_dir() / "paper"
OUT, REP = RUNS / "paper" / "review_checks2", PAPER / "review_checks2.md"
DS = ("2wiki", "hotpotqa", "musique", "locomo")
TITLE = {"2wiki": "2Wiki", "hotpotqa": "HotpotQA", "musique": "MuSiQue", "locomo": "LoCoMo"}


def jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def save(name, d):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(d, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 1. HotpotQA: 944 questions
def scores_zero(rows, rts, right=None):
    """pooled.scores_dropped's signature, but a failed (question, retriever) pair scores 0 and the question stays."""
    import pooled as P
    fail = {(q, rt) for q, row in rows.items() for rt in P.failed_rts(row, rts)}
    sc, left = P.scores(rows, rts, right)
    for q, rt in fail:
        if q in sc:
            sc[q][rt] = dict(f1=0.0, em=0.0, right=0.0 if right else None)
    return sc, left, None, (len(fail), len({q for q, _rt in fail}))


def hotpot():
    import appendix_handoff as AH
    import hotpot_check as HC
    import hotpot_full as HF
    import pooled as P
    assert os.environ.get("DQ_SETTING") == "hotpotqa"
    failed = Counter()
    orig = P.scores_dropped

    def spy(rows, rts, right=None):
        for q, row in rows.items():
            for rt in P.failed_rts(row, rts):
                failed[q + "|" + rt] += 1
        return orig(rows, rts, right)
    for rule, fn in (("drop", spy), ("zero", scores_zero)):
        P.scores_dropped = fn
        AH.OUT = OUT / ("hotpot_" + rule)
        AH.scores("hotpotqa")
    P.scores_dropped = orig
    AH.OUT = RUNS / "paper" / "appendix_handoff"
    rows = json.load(open(HF.QSETS["bench"], encoding="utf-8"))
    raw = json.load(open(HC.BENCH["REAfiner"], encoding="utf-8"))
    by = defaultdict(list)
    for r in raw:
        by[r["_id"]].append(json.dumps(r, sort_keys=True))
    save("hotpot_bench.json", dict(rows_file=len(raw), unique=len(by), bench=len(rows), dup_ids=sum(len(v) > 1 for v in by.values()),
                                   dup_rows=sum(len(v) - 1 for v in by.values()), dup_identical=sum(len(set(v)) == 1 for v in by.values() if len(v) > 1),
                                   failed_seen=sorted(failed)))
    print("hotpot: done", len(rows), len(raw))
    hotpot_tables()


def hotpot_tables():
    """Table 1 (cells, Avg., arrows, the dagger) and Table 6 with HotpotQA under the drop rule (as printed) and the zero rule."""
    import appendix_handoff as AH
    from decimal import ROUND_HALF_UP, Decimal
    D0 = {ds: json.loads((AH.OUT / ("%s.json" % ds)).read_text(encoding="utf-8"))["scores"] for ds in DS}
    drop = json.loads((OUT / "hotpot_drop" / "hotpotqa.json").read_text(encoding="utf-8"))["scores"]
    zero = json.loads((OUT / "hotpot_zero" / "hotpotqa.json").read_text(encoding="utf-8"))["scores"]
    assert json.dumps(drop, sort_keys=True) == json.dumps(D0["hotpotqa"], sort_keys=True), "appendix_handoff's HotpotQA scores differ from a fresh run"
    new = dict(D0, hotpotqa=zero)
    csvs = {}
    for ds in DS:
        name, col = AH.TABLE[ds]
        csvs[ds] = ({(r["retriever"], r["method"]): r for r in csv.DictReader(open(PAPER / name, encoding="utf-8"))}, col)
    mean = lambda x: 100 * float(np.mean(list(x.values())))  # noqa: E731
    cells, avg = [], []
    for s in AH.SETTINGS:
        for h in ("seen", "unseen"):
            for k, m in AH.KEY.items():
                tab, col = csvs["hotpotqa"]
                o, n = D0["hotpotqa"][s][h][k], new["hotpotqa"][s][h][k]
                cells.append(dict(setting=s, half=h, method=k, csv=tab[(s, m)]["%s_%s" % (col, h)], old=mean(o), new=mean(n), n_old=len(o), n_new=len(n)))
                assert "%.2f" % mean(o) == cells[-1]["csv"], cells[-1]
            for D, lab in ((D0, "old"), (new, "new")):
                a = {k: float(np.mean([mean(D[ds][s][h][k]) for ds in DS])) for k in AH.KEY}
                avg.append(dict(setting=s, half=h, rule=lab, avg=a, arrow={k: a[k] - a["base"] for k in AH.KEY if k != "base"}))
    # the paper's Avg. columns: the mean of the four printed (2-decimal) cells, arrows = that mean minus the original KG's
    r2 = lambda x: float(Decimal(repr(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))  # noqa: E731
    q2 = lambda d: float(d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))  # noqa: E731
    newcell = {(c["setting"], c["half"], c["method"]): r2(c["new"]) for c in cells}
    printed = []
    for s in AH.SETTINGS:
        for h in ("seen", "unseen"):
            row = dict(setting=s, half=h)
            for lab in ("old", "new"):
                a = {}
                for k, m in AH.KEY.items():
                    v = []
                    for ds in DS:
                        tab, col = csvs[ds]
                        v.append(newcell[(s, h, k)] if lab == "new" and ds == "hotpotqa" else float(tab[(s, m)]["%s_%s" % (col, h)]))
                    a[k] = sum(Decimal(repr(x)) for x in v) / 4
                row[lab] = dict(avg={k: q2(v) for k, v in a.items()}, arrow={k: q2(a[k] - a["base"]) for k in a if k != "base"})
            printed.append(row)
    t6 = []
    for other in ("DeepRefine", "GraphRefine"):
        for h in ("unseen", "seen"):
            for s in AH.SETTINGS:
                row = dict(other=other, half=h, setting=s)
                for D, lab in ((D0, "old"), (new, "new")):
                    pool = {k: {"%s|%s" % (ds, q): v for ds in DS for q, v in D[ds][s][h][k].items()} for k in ("QCover", other)}
                    row[lab] = dict(pooled=AH.test(pool["QCover"], pool[other]), hotpotqa=AH.test(D["hotpotqa"][s][h]["QCover"], D["hotpotqa"][s][h][other]))
                t6.append(row)
    dag = []
    for s in AH.SETTINGS:
        for h in ("seen", "unseen"):
            r = {lab: all(x[lab]["pooled"][1] > 0 and x[lab]["pooled"][2] < 0.05 for x in t6 if x["setting"] == s and x["half"] == h) for lab in ("old", "new")}
            dag.append(dict(setting=s, half=h, **r))
    t3 = {}
    for D, lab in ((D0, "old"), (new, "new")):
        sub, tog = D["hotpotqa"]["Subgraph"], D["hotpotqa"]["ToG"]
        t3[lab] = {k: float(np.mean([100 * (sub[h][k][q] + tog[h][k][q]) / 2 for h in ("seen", "unseen") for q in sub[h][k] if q in tog[h][k]]))
                   for k in AH.KEY}
    save("hotpot_tables.json", dict(cells=cells, avg=avg, printed=printed, t6=t6, dagger=dag, t3_check=t3))
    print("cells changed:", [(c["setting"], c["half"], c["method"], c["csv"], "%.2f" % c["new"], c["n_old"], c["n_new"]) for c in cells if "%.2f" % c["new"] != c["csv"]])
    print("t3 check (Sub+ToG mean, 944):", {k: {m: round(v, 2) for m, v in x.items()} for k, x in t3.items()})


# ---------------------------------------------------------------- 2. triples between groups (HotpotQA, b = 3 and b = 5)
CROSS = {3: dict(sample=RUNS / "group_b/hotpotqa/b3/sample.json", dense=RUNS / "group_b/hotpotqa/b3/dense"),
         5: dict(sample=RUNS / "heldout/hotpotqa/V4-472/sample.json", dense=RUNS / "heldout/hotpotqa/V4-472/dense")}


def norm(s):
    return " ".join(re.sub(r"[^0-9a-z]+", " ", str(s).lower()).split())


def cross():
    """Every region triple of the b = 3 and b = 5 samples: inside one group, between two groups, with one end in no group
    (an entity whose group has no load, or of a group without an anchor), or a hub triple; and whether a question of a group
    holding an end (a) exists, (b) cites a passage the triple was extracted from, (c) names both ends (question or answer,
    normalised, whole words)."""
    import defect_q  # noqa: F401  -- first: under DQ_SETTING=hotpotqa it patches batch_full / batch_refine
    import batch_refine as BR
    from qcover.io import data as qdata
    from qcover.refine.passages import TripleSources
    assert os.environ.get("DQ_SETTING") == "hotpotqa"
    data = qdata.load_retrieval_data("hotpotqa")
    KG = data["KG"]
    idx = {tuple(e): i for i, e in enumerate(data["edge_list"])}
    TS = TripleSources(data, dataset="hotpotqa")
    G = BR.graph()
    hubs = {str(n) for n, x in zip(G["g"].names, G["H"]) if x}
    name = lambda u: str(KG.nodes[u].get("id", u))  # noqa: E731
    has = lambda text, n: bool(n) and re.search(r"(^| )%s( |$)" % re.escape(n), text) is not None  # noqa: E731
    res = {}
    for b, c in CROSS.items():
        s = json.loads(c["sample"].read_text(encoding="utf-8"))
        qs = defaultdict(list)
        for q in jsonl(c["dense"] / "questions_dedup.jsonl"):
            qs[(int(q["region"]), int(q["group"]))].append((norm(q["question"] + " " + q.get("answer", "")), set(q.get("passages") or ())))
        cnt = Counter()
        texts_known = sum(1 for v in qs.values() for _t, ps in v for p in ps if p in data["text_dict"])
        for r in s["regions"]:
            x = s["reg"][str(r)]
            grp = {}
            for k, gr in enumerate(x["groups"]):
                for mname in gr["members"]:
                    grp[str(mname)] = k
            for e in x["edges"]:
                u, v = tuple(e)
                a, bb = name(u), name(v)
                ga, gb = grp.get(a), grp.get(bb)
                if ga is not None and gb is not None:
                    cat = "inside" if ga == gb else "between"
                elif ga is None and gb is None:
                    cat = "no_group"
                else:
                    out = a if ga is None else bb
                    cat = "hub" if out in hubs else "one_end_no_group"
                cnt[(cat, "triples")] += 1
                adj = [(int(r), g) for g in {ga, gb} if g is not None]
                ql = [q for g in adj for q in qs.get(g, ())]
                src = set(TS.sources[idx[(u, v)]]) if (u, v) in idx else set()
                na, nb = norm(a), norm(bb)
                cnt[(cat, "group_has_question")] += bool(ql)
                cnt[(cat, "cites_source")] += any(src & ps for _t, ps in ql)
                cnt[(cat, "names_both")] += any(has(t, na) and has(t, nb) for t, _ps in ql)
                cnt[(cat, "names_both_and_cites")] += any(has(t, na) and has(t, nb) and (src & ps) for t, ps in ql)
                cnt[(cat, "no_source")] += not src
        res[b] = dict(counts={"%s|%s" % k: v for k, v in cnt.items()}, regions=len(s["regions"]), questions=sum(len(v) for v in qs.values()),
                      cited_passages_in_corpus=texts_known)
        print(b, dict(sorted(res[b]["counts"].items())), flush=True)
    save("cross.json", res)


# ---------------------------------------------------------------- 3. LoCoMo: 500 or 499 regions
def regions():
    """Plan B's partition (runs/locomo/planB/partition.json), its sample (regions with a group that has an allowed anchor),
    the refine batches, and the regions with load but no batch."""
    import locomo_b as LB
    import two_level as TL
    from qcover import hubs
    from qcover.io import datasets
    from qcover.io.graph import internal_weight
    p = json.loads((RUNS / "locomo/planB/partition.json").read_text(encoding="utf-8"))
    s = json.loads((RUNS / "locomo/planB/V4-500B/sample.json").read_text(encoding="utf-8"))
    recs = jsonl(RUNS / "locomo/planB/V4-500B/V4d/runs/V4d/queries.jsonl")
    G, regs = LB.regions()
    A, h = G["g"].A, G["h"]
    load_ = [float(internal_weight(A, r)) + float(h[r].sum()) for r in regs]
    nonempty = [i for i, x in enumerate(load_) if x > 0]
    Nmask = hubs.build_N(G["g"], datasets.load_store("locomo"))[0]
    names = np.asarray(G["g"].names, dtype=object)
    missing = sorted(set(nonempty) - {int(r) for r in s["regions"]})
    detail = []
    for r in missing:
        v = regs[r]
        detail.append(dict(region=r, load=load_[r], entities=[str(names[i]) for i in v], in_N=[bool(Nmask[i]) for i in v],
                           internal=float(internal_weight(A, v)), hub_triples=float(h[v].sum()),
                           skipped=[x for x in s["skipped"] if int(x["region"]) == r]))
    out = dict(partition=dict(regions=p["regions"], nonempty=p["nonempty"], cov=p["cov"]), recomputed_nonempty=len(nonempty),
               sample_regions=len(s["regions"]), skipped_groups=len(s["skipped"]), batches=len(recs),
               batches_with_questions=sum(1 for r in recs if r.get("batch_qids")), missing=detail, anchor_rule=TL.__name__ + ".group_anchor")
    save("locomo_regions.json", out)
    print(json.dumps(out, ensure_ascii=False)[:1500])


# ---------------------------------------------------------------- 5 / 6. Table 9 on four datasets
def seen(ds):
    """Table 9's rows (insight3_coverage's rules) on one dataset: gold passages, triples from them, what each method saw and
    edited. Gold passages by insight2_tables.Data2 (2wiki / HotpotQA titles, MuSiQue gold_text_ids, LoCoMo evidence turns)."""
    import appendix_handoff as AH
    import deeprefine_runs as DRR
    import insight2_tables as I2
    import insight3_coverage as I3
    import query_quality as QQ
    assert os.environ.get("DQ_SETTING") == ds
    if ds == "musique":
        import musique_full  # noqa: F401
    elif ds == "locomo":
        import locomo_b  # noqa: F401
    if ds in I2.EXTRA:
        QQ.SETUP[ds] = I2.EXTRA[ds]
    D = I2.Data2(ds)
    K = D.K
    qrun, orun = DRR.run_dir(ds), AH.QC[ds]
    half = [r["qid"] for r in jsonl(qrun / "queries.jsonl")]
    allq = list(D.qmap)
    g_all = set().union(*(D.gold(q) for q in allq))
    g_half = set().union(*(D.gold(q) for q in half))
    tri_from = lambda gs: sum(1 for _pr, s in D.src.items() if s & gs)  # noqa: E731
    M = I3.Matcher(K)
    out = dict(ds=ds, corpus=len(D.text), questions=len(allq), half=len(half), gold_all=len(g_all), gold_half=len(g_half),
               triples=K["m"], tri_gold_all=tri_from(g_all), tri_gold_half=tri_from(g_half), entities=len(K["ent"]))
    for role, run, kind in (("q", qrun, "q"), ("ours", orun, "ours")):
        sw = I3.seen(run, kind, M)
        ch = I3.changes(run, K)
        out[role] = dict(run=str(run.relative_to(REPO)), units=sw["units"], triples_seen=sw["triples"], entities_seen=sw["entities"],
                         edited=ch["entities"], cache_missing=sw["cache_missing"], unmatched_lines=sw["unmatched_lines"])
    save("seen_%s.json" % ds, out)
    print(json.dumps(out, ensure_ascii=False))


# ---------------------------------------------------------------- 6. Table 7, forest share, Theorem 1's gap
BOUNDS = {"musique": dict(B=149, n_nonempty=501, sample=RUNS / "musique/full/V4-500/sample.json", dense=RUNS / "musique/full/V4-500/dense",
                          refine=RUNS / "musique/full/V4-500/V4d/runs/V4d", label="V4-500"),
          "locomo": dict(B=16, n_nonempty=500, sample=RUNS / "locomo/planB/V4-500B/sample.json", dense=RUNS / "locomo/planB/V4-500B/dense",
                         refine=RUNS / "locomo/planB/V4-500B/V4d/runs/V4d", label="V4-500B")}


def bounds(ds):
    """coverage_bounds' first level, second level, core facts and question coverage on MuSiQue / LoCoMo (LoCoMo: plan B's
    graph, the 18 speakers among the hubs, locomo_b.regions)."""
    import coverage_bounds as CB
    assert os.environ.get("DQ_SETTING") == ds
    import defect_q  # noqa: F401
    if ds == "musique":
        import musique_full  # noqa: F401
        import batch_refine as BR
        G = BR.graph()
    else:
        import locomo_b as LB
        G, _regs = LB.regions()
    CB.SETUP[ds] = BOUNDS[ds]
    cores = CB.comp_cores(G)
    cf = CB.core_facts(G, ds)
    f1 = CB.first_level(G, BOUNDS[ds]["B"], cores)
    regs = f1.pop("_regs")
    f2 = CB.second_level(G, regs, f1["cut"], f1["m_prime"])
    qc = CB.question_coverage(ds)
    out = dict(ds=ds, core=cf, first=f1, second=f2, questions=qc)
    save("bounds_%s.json" % ds, out)
    print(json.dumps(dict(nonempty=f1["nonempty"], cov=f1["cov"], forest_over_mp=cf["forest_over_mp"]), default=float))


# ---------------------------------------------------------------- 4. QCover vs. the original KG in Table 6's format
PENDING = ("HippoRAG", "HippoRAG2")                     # main table not yet re-evaluated after the source passage fix


def vs_original():
    """QCover - original KG, paired sign-flip permutation (appendix_handoff.test), per setting, half, dataset and pooled;
    HotpotQA under the 944-question rule (failed pairs at 0)."""
    import appendix_handoff as AH
    D = {ds: json.loads((AH.OUT / ("%s.json" % ds)).read_text(encoding="utf-8"))["scores"] for ds in DS}
    D["hotpotqa"] = json.loads((OUT / "hotpot_zero" / "hotpotqa.json").read_text(encoding="utf-8"))["scores"]
    rows = []
    for h in ("unseen", "seen"):
        for s in AH.SETTINGS:
            pool = {k: {"%s|%s" % (ds, q): v for ds in DS for q, v in D[ds][s][h][k].items()} for k in ("QCover", "base")}
            row = dict(half=h, setting=s, pending=s in PENDING, pooled=AH.test(pool["QCover"], pool["base"]))
            for ds in DS:
                row[ds] = AH.test(D[ds][s][h]["QCover"], D[ds][s][h]["base"])
            rows.append(row)
    save("vs_original.json", rows)
    return rows


# ---------------------------------------------------------------- report
def P_(p):
    return "<.001" if p < 0.001 else ("%.3f" % p).lstrip("0")


def T_(t):
    return "%+.2f (%s)" % (t[1], P_(t[2]))


def pc(a, b):
    return "%s (%.2f%%)" % (format(int(a), ","), 100 * a / b)


def report():
    H = load("hotpot_tables.json")
    HB = load("hotpot_bench.json")
    C = load("cross.json")
    LR = load("locomo_regions.json")
    V = vs_original()
    S = {ds: load("seen_%s.json" % ds) for ds in DS}
    BD = {ds: load("bounds_%s.json" % ds) for ds in ("musique", "locomo")}
    CBJ = {ds: json.loads((RUNS / ("paper/coverage_bounds/%s.json" % ds)).read_text(encoding="utf-8")) for ds in ("2wiki", "hotpotqa")}
    T2 = {"2wiki": 27.2, "hotpotqa": 10.3, "musique": 8.6, "locomo": 9.6}            # Table 2, DeepRefine's query coverage (%)
    T2E = {"2wiki": 1.5, "hotpotqa": 2.1, "musique": 1.7, "locomo": 16.5}            # Table 2, DeepRefine's entities edited (%)
    I = lambda x: format(int(x), ",")  # noqa: E731, E741
    ent_q = {ds: 100 * S[ds]["q"]["entities_seen"] / S[ds]["entities"] for ds in DS}
    ed_q = {ds: 100 * S[ds]["q"]["edited"] / S[ds]["entities"] for ds in DS}
    changed = [c for c in H["cells"] if "%.2f" % c["new"] != c["csv"]]
    pr = [(p, k) for p in H["printed"] for k in p["old"]["avg"] if p["old"]["avg"][k] != p["new"]["avg"][k] or p["old"]["arrow"].get(k) != p["new"]["arrow"].get(k)]
    t6c = [(r, c) for r in H["t6"] for c in ("pooled", "hotpotqa") if T_(r["old"][c]) != T_(r["new"][c])]
    cnt = {b: Counter({tuple(k.split("|")): v for k, v in C[str(b)]["counts"].items()}) for b in (3, 5)}
    cats = (("inside", "两端在同一小组"), ("between", "两端在两个不同小组"), ("one_end_no_group", "一端不在任何小组（负载为 0 的单点，不出题）"),
            ("no_group", "两端都不在任何小组"), ("hub", "一端是中枢（中枢三元组，记在另一端的小组）"))
    cutc = ("between", "one_end_no_group", "no_group")
    cut = lambda b: sum(cnt[b][(c, "triples")] for c in cutc)  # noqa: E731
    cutm = lambda b, m: sum(cnt[b][(c, m)] for c in cutc)  # noqa: E731
    tot = lambda b, m: sum(cnt[b][(c, m)] for c, _l in cats)  # noqa: E731
    gb = {int(r["b"]): r for r in csv.DictReader(open(PAPER / "group_b_full.csv", encoding="utf-8")) if r["dataset"] == "hotpotqa" and r["variant"] == "QCover"}
    m_prime = 41858
    mis = LR["missing"][0]
    L = ["# 论文核查（第二轮）", "",
         "生成：`experiments/review_checks2.py`（只读已有评测结果、运行日志、sample 和 KG，没有新的 LLM 调用，费用 $0）。中间结果在 `runs/paper/review_checks2/`（不入库）。"
         "对照的论文版本：`reports/paper/main.pdf`（2026-12-21）。只报告，不改论文。", "",
         "## 结论", "",
         "1. **HotpotQA 的所有评测都在去重后的 944 题上跑，没有任何表用 1,000 行。** 不一致的是**失败调用的处理**：Table 1 和 Table 6 把 QCover 有检索器调用失败的 4 道题整题剔除"
         "（QCover 在 seen / unseen 上实为 469 / 471 题），Table 3 和 Figure 3 则保留 944 题、失败记 0 分。按 944 题统一后，Table 1 有 %d 个格子变化（都是 HotpotQA 的 QCover，最大 %.2f 分），"
         "Avg. 列 %d 处变化；Table 6 的显著性结论和 Table 1 的 † 标记都不变。正文 \"4.9 vs. 1.0 points\" 应改为 \"4.9 vs. 1.1\"。" % (
             len(changed), max(abs(float(c["csv"]) - c["new"]) for c in changed), len(pr)),
         "2. **GROUP_TRIPLES 包含另一端在组外的三元组**（`experiments/weak_defect.py` L216–220 `group_edges`：区域三元组中主语或宾语属于该小组的全部；L222–232 填入提示）。"
         "b = 3 时 HotpotQA 区域内 26.8% 的三元组被切在组间，但它们几乎都出现在至少一个出了题的小组的 GROUP_TRIPLES 里，而且按两种近似口径，全部区域三元组被问题触及的比例与 b = 5 几乎相同"
         "（见第 2 节）。所以正文 \"fewer relations between entities are checked by any query\" 在日志里看不到支持。",
         "3. **LoCoMo：非空 region 500 个是对的（Table 4、Table 5），refinement 批数是 499。** 少的一个是第 %d 号 region，只有实体 \"%s\"，负载 %g（%g 条中枢三元组），它在排除集 N 里，不能做锚点，"
         "所以这个 region 没有小组、没有题、没有 refinement 调用。Appendix J.1 的 \"500/499\" 说的是 refinement 单元，与之一致；但正文说调用数等于非空 region 数，在 LoCoMo 上差 1。" % (
             mis["region"], mis["entities"][0], mis["load"], mis["hub_triples"]),
         "4. **QCover vs. original KG**：四个不受来源段落修复影响的设置已算好（第 4 节）；HippoRAG / HippoRAG2 两行要等主表重评后再算，表里先列出修复前的值作参考。",
         "5. **Appendix L**：DeepRefine 看到的实体占比，四个数据集为 %.1f%%–%.1f%%（只看 Table 9 现有的 2Wiki、HotpotQA：%.1f%%–%.1f%%），四个数据集都高于它在 Table 2 的 query coverage。"
         "它编辑的实体占比，三个多跳数据集为 %.1f%%–%.1f%%，LoCoMo 为 %.1f%%；正文的 \"1.5%% to 2.1%%\" 只在不含 LoCoMo 时成立。" % (
             min(ent_q.values()), max(ent_q.values()), min(ent_q["2wiki"], ent_q["hotpotqa"]), max(ent_q["2wiki"], ent_q["hotpotqa"]),
             min(ed_q[d] for d in ("2wiki", "hotpotqa", "musique")), max(ed_q[d] for d in ("2wiki", "hotpotqa", "musique")), ed_q["locomo"]),
         "6. MuSiQue 和 LoCoMo 的森林边占比、Theorem 1 的差距、Table 7 和 Table 9 都已补算（第 6 节）。2Wiki、HotpotQA 用同一代码重算，与论文的 Table 7、Table 9 逐项一致。", ""]
    # 1
    L += ["## 1. HotpotQA 的题数口径", "",
          "**数据。** benchmark 文件有 %s 行，其中 %d 个 `_id` 重复出现，多出 %d 行；重复的行内容完全相同（%d / %d 组）。去掉重复、保留第一次出现，得到 `data/benchmarks/hotpotqa_944.json` 的 %d 题"
          "（`experiments/hotpot_data.py` 的 `bench()`）。`configs/datasets/hotpotqa.yaml` 指向这个文件，所有 KG 的评测都只跑这 944 题，A / B 各 472 题。" % (
              I(HB["rows_file"]), HB["dup_ids"], HB["dup_rows"], HB["dup_identical"], HB["dup_ids"], HB["bench"]), "",
          "**各处的口径。**", "", "| 位置 | 题集 | 失败调用（生成答案为 `[]`）的处理 | HotpotQA 实际题数 |", "|---|---|---|---|",
          "| Table 1 | 944（A / B） | 该题在这个设置里整题剔除（四个检索器一起） | QCover：seen 469、unseen 471；其余方法 472 / 472 |",
          "| Table 6 | 同 Table 1 | 同 Table 1 | 同上；pooled 为 1,969 / 1,971 题 |",
          "| Table 3 | 944 | 失败的（题, 检索器）记 0 分 | 944 |",
          "| Figure 3 | 944 | 同 Table 3 | 944 |", "",
          "失败的 4 对都是 QCover（V4-472）的：%s。重跑过仍失败。" % "，".join("`%s`" % x.replace("Retriever", "") for x in HB["failed_seen"]), "",
          "核对：按“944 题、失败记 0 分”重算，HotpotQA 上 QCover 的 Subgraph 与 ToG 平均为 %.2f，原 KG 为 %.2f，正好是 Table 3 的 40.38 和 Figure 3 的原 KG 34.49；按剔除规则重算，Table 1 的 48 个 HotpotQA 格子逐格一致。" % (
              H["t3_check"]["new"]["QCover"], H["t3_check"]["new"]["base"]), "",
          "### 1.1 Table 1：变化的格子（统一为 944 题、失败记 0 分）", "",
          "| 检索设置 | 半 | 方法 | 原值（题数） | 新值（题数） |", "|---|---|---|---|---|"]
    L += ["| %s | %s | QCover | %s（%d） | %.2f（%d） |" % (c["setting"], c["half"], c["csv"], c["n_old"], c["new"], c["n_new"]) for c in changed]
    shown = lambda p, k: "45.55（论文印的值）" if (p["setting"], p["half"], k) == ("HippoRAG2", "unseen", "QCover") else "%.2f" % p["old"]["avg"][k]  # noqa: E731
    L += ["", "ToG (top-20) 和 Subgraph (2-hop) 没有失败调用，不变。DeepRefine、GraphRefine、原 KG 的格子都不变。", "",
          "### 1.2 Table 1：Avg. 列与箭头", "",
          "按论文的算法：四个数据集的两位小数格子取平均，箭头 = 平均值 − 原 KG 的平均值。", "",
          "| 检索设置 | 半 | 方法 | Avg. 原 → 新 | 箭头 原 → 新 |", "|---|---|---|---|---|"]
    L += ["| %s | %s | %s | %s → %.2f | %s → %s |" % (p["setting"], p["half"], k, shown(p, k), p["new"]["avg"][k],
                                                      "%+.2f" % p["old"]["arrow"][k] if k in p["old"]["arrow"] else "—", "%+.2f" % p["new"]["arrow"][k] if k in p["new"]["arrow"] else "—") for p, k in pr]
    L += ["", "- 受影响的正文数字：Section 5.2 的 \"4.9 vs. 1.0 points on unseen questions for ToG and HippoRAG2\" → ToG +4.88、HippoRAG2 +1.06，即 \"4.9 vs. 1.1\"。其他引用 Avg. 的句子（\"up to 14.4\"、\"at most 1.3\"）是 DeepRefine 的数，不变。",
          "- 取整的小问题（与本项无关）：论文 HippoRAG2 + QCover unseen 的 Avg. 印 45.55，四个格子 53.85、60.52、32.03、35.82 的平均正好是 45.555，按四舍五入应为 45.56；而 Subgraph 原 KG unseen 的 28.065 印成 28.07。两处取整方向不一致，差 0.01。", "",
          "### 1.3 Table 6：变化的格子", "", "QCover − 基线，括号里是 p。变化只在 HotpotQA 列和 pooled 列。", "",
          "| 对比 | 半 | 检索设置 | 列 | 原 | 新 |", "|---|---|---|---|---|---|"]
    L += ["| QCover vs. %s | %s | %s | %s | %s | %s |" % (r["other"], r["half"], r["setting"], "Pooled" if c == "pooled" else "HotpotQA", T_(r["old"][c]), T_(r["new"][c])) for r, c in t6c]
    L += ["", "显著性（p < 0.05）在所有格子上都不变。Table 1 的 †（unseen 上 pooled 显著高于两个基线）仍是 Subgraph、ToG、ToG (top-20)、Subgraph (2-hop) 四个设置。", ""]
    # 2
    L += ["## 2. 第二层合成时 GROUP_TRIPLES 是否含组外三元组", "",
          "**代码。** `experiments/weak_defect.py`：", "",
          "- L216–220 `group_edges(edges, members, graph)`：返回区域三元组中**主语或宾语**是小组成员的全部三元组，不要求另一端在组内。",
          "- L222–232 `gen_messages`：`TRIPLES` = 整个区域的三元组，`GROUP_TRIPLES` = `group_edges` 的结果（去掉编号）。",
          "- 提示模板 `resources/prompts/defect-gen-dense-v2.yaml` L23–24：\"Triples of the group (those with a group entity as subject or object)\"。", "",
          "所以**包含**另一端在组外的三元组：组间三元组会同时出现在两端小组的 GROUP_TRIPLES 里；另外整个区域的三元组本来就都在 TRIPLES 里。", "",
          "**统计方法。** 对 HotpotQA b = 3（`runs/group_b/hotpotqa/b3`）和 b = 5（主表 V4-472）的每个区域三元组，看它两端所在的小组（sample.json 的成员），再用这些小组去重后的问题检查三种近似的“覆盖”：", "",
          "- (a) 有题：至少一个端点小组出了题（该三元组在这个小组的 GROUP_TRIPLES 里）；",
          "- (b) 引用来源：某道题的支持段落包含这条三元组的来源段落（σ(e)）；",
          "- (c) 两端都提到：某道题的问题或答案里同时出现两端的实体名（小写、去标点、整词匹配）。", "",
          "(b)、(c) 都只是近似：日志里没有“这道题检查了哪条三元组”的记录。", "",
          "**切边的构成（b = 3）。** cut₂ = %s（%s / m′ = %s，即正文的 26.8%%）。按端点分：两端在两个不同小组 %s 条；一端是负载为 0 的单点（这类小组被跳过、不出题，见 `dense_v4.region_groups`）%s 条；两端都不在任何小组 %s 条，合计 %s（与 cut₂ 差 %d 条，0.6%% 以内）。" % (
              I(gb[3]["cut2"]), I(gb[3]["cut2"]), I(m_prime), I(cnt[3][("between", "triples")]), I(cnt[3][("one_end_no_group", "triples")]), I(cnt[3][("no_group", "triples")]), I(cut(3)), abs(cut(3) - int(gb[3]["cut2"]))), "",
          "| b | 三元组类别 | 三元组 | (a) 有题 | (b) 引用来源 | (c) 两端都提到 | (b) 且 (c) |", "|---|---|---|---|---|---|---|"]
    ms = ("group_has_question", "cites_source", "names_both", "names_both_and_cites")
    for b in (3, 5):
        for c, lab in cats:
            n = cnt[b][(c, "triples")]
            if not n:
                continue
            L.append("| %d | %s | %s | %s |" % (b, lab, I(n), " | ".join("%.1f%%" % (100 * cnt[b][(c, m)] / n) for m in ms)))
        L.append("| %d | **切在组间的合计** | **%s** | %s |" % (b, I(cut(b)), " | ".join("%.1f%%" % (100 * cutm(b, m) / cut(b)) for m in ms)))
        n = tot(b, "triples")
        L.append("| %d | **全部区域三元组** | **%s** | %s |" % (b, I(n), " | ".join("%.1f%%" % (100 * tot(b, m) / n) for m in ms)))
    L += ["", "要点：", "",
          "- b = 3 切在组间的三元组，%.1f%% 在一个出了题的小组的 GROUP_TRIPLES 里；按 (b)、(c) 口径，它们被问题触及的比例（%.1f%%、%.1f%%）不低于组内三元组（%.1f%%、%.1f%%）。" % (
              100 * cutm(3, "group_has_question") / cut(3), 100 * cutm(3, "cites_source") / cut(3), 100 * cutm(3, "names_both") / cut(3),
              100 * cnt[3][("inside", "cites_source")] / cnt[3][("inside", "triples")], 100 * cnt[3][("inside", "names_both")] / cnt[3][("inside", "triples")]),
          "- 全部区域三元组上，b = 3 与 b = 5 几乎相同：(b) %.1f%% vs. %.1f%%，(c) %.1f%% vs. %.1f%%。" % (
              100 * tot(3, "cites_source") / tot(3, "triples"), 100 * tot(5, "cites_source") / tot(5, "triples"), 100 * tot(3, "names_both") / tot(3, "triples"), 100 * tot(5, "names_both") / tot(5, "triples")),
          "- 所以正文 \"fewer relations between entities are checked by any query\" 这一解释在日志里找不到支持。b = 3 的 F1 较低（Figure 3）可能另有原因，这里没有查。", ""]
    # 3
    L += ["## 3. LoCoMo 的非空 region 数", "",
          "| 量 | 值 | 来源 |", "|---|---|---|",
          "| 区域 / 有负载的区域 | %d / %d | `runs/locomo/planB/partition.json`（B = 16，Cov %.4f）；重算 %d |" % (LR["partition"]["regions"], LR["partition"]["nonempty"], LR["partition"]["cov"], LR["recomputed_nonempty"]),
          "| 有可做锚点小组的区域（sample.json） | %d | 没有锚点的小组 %d 个 |" % (LR["sample_regions"], LR["skipped_groups"]),
          "| refinement 批 / 其中有题的 | %d / %d | V4-500B 的 queries.jsonl |" % (LR["batches"], LR["batches_with_questions"]), "",
          "少的那个 region：第 %d 号，实体只有 \"%s\"（在排除集 N 中：%s），组内三元组 %g 条，中枢三元组 %g 条，负载 %g。它唯一的小组没有可做锚点的实体（`two_level.group_anchor` 返回 None），所以没有出题，也没有 refinement 调用。" % (
              mis["region"], mis["entities"][0], "是" if all(mis["in_N"]) else "否", mis["internal"], mis["hub_triples"], mis["load"]), "",
          "结论：Table 4 / Table 5 的 500 是非空 region 数，正确；Appendix J.1 的 \"500/499\" 是 refinement 单元数，也正确。需要注意的是 Section 3 和 Section 4.3 说调用数等于非空 region 数（\"the number of non-empty regions equals the number of calls\"），在 LoCoMo 上是 499 vs. 500。Table 7 若补 LoCoMo，\"Non-empty regions with a query\" 应写 499 / 500。", ""]
    # 4
    L += ["## 4. QCover vs. original KG（Table 6 的格式）", "",
          "配对置换检验（10,000 次随机变号，双侧，种子 2026，`appendix_handoff.test`），QCover − 原 KG，括号里是 p。HotpotQA 按第 1 节统一为 944 题、失败记 0 分。"
          "**HippoRAG、HippoRAG2 两行是来源段落修复之前的评测**，主表重评后要重算（同一段代码 `vs_original()`），这里只作参考。", "",
          "| 半 | 检索设置 | Pooled | 2WikiMultihopQA | HotpotQA | MuSiQue | LOCOMO |", "|---|---|---|---|---|---|---|"]
    L += ["| %s | %s%s | %s | %s |" % (r["half"].capitalize(), r["setting"], "（待重评）" if r["pending"] else "", T_(r["pooled"]), " | ".join(T_(r[d]) for d in DS)) for r in V]
    L += ["", "题数：pooled 每半 %s 题（2Wiki 500、HotpotQA 472、MuSiQue 500、LoCoMo 500）。" % I(V[0]["pooled"][0]), ""]
    # 5
    L += ["## 5. Appendix L 的数字", "",
          "定义同 Table 9（`experiments/insight3_coverage.py`）：DeepRefine 看到的三元组 = 它所有调用里出现过的 KG 上下文三元组；QCover = 所有 refinement 调用里的区域三元组；实体 = 这些三元组的端点；编辑的实体 = 被接受改动的端点中属于原 KG 的实体。分母是原 KG 的全部实体。", "",
          "| 数据集 | 实体 | DeepRefine 看到的实体 | Table 2 的 query coverage | DeepRefine 编辑的实体 | Table 2 的 entities edited |", "|---|---|---|---|---|---|"]
    L += ["| %s | %s | %s | %.1f%% | %s | %.1f%% |" % (TITLE[ds], I(S[ds]["entities"]), pc(S[ds]["q"]["entities_seen"], S[ds]["entities"]), T2[ds], pc(S[ds]["q"]["edited"], S[ds]["entities"]), T2E[ds]) for ds in DS]
    L += ["", "可填入的句子（按 Table 9 覆盖的数据集选一种）：", "",
          "- 只有 2Wiki、HotpotQA（Table 9 现状）：\"DeepRefine sees %.1f%% to %.1f%% of the entities ... yet it edits 1.5%% to 2.1%%.\"" % (min(ent_q["2wiki"], ent_q["hotpotqa"]), max(ent_q["2wiki"], ent_q["hotpotqa"])),
          "- 四个数据集：\"sees %.1f%% to %.1f%%\"；编辑的范围变成 %.1f%% 到 %.1f%%（LoCoMo 的 16.5%% 来自节点替换，正文 Section 5.2 已有解释），\"1.5%% to 2.1%%\" 要么改成这个范围，要么注明不含 LOCOMO。" % (
              min(ent_q.values()), max(ent_q.values()), min(ed_q.values()), max(ed_q.values())), ""]

    # 6
    def b6(J):
        f, s, c, q = J["first"], J["second"], J["core"], J["questions"]
        return dict(B=f["B"], ne=f["nonempty"], cov=f["cov"], lo=1 - (f["T_tot"] + f["w_EC_L"]) / f["m_prime"], up=1 - f["T_tot"] / f["m_prime"], gap=f["w_EC_L"] / f["m_prime"],
                    hb=s["capped_nodes"], U=s["U_b"], g=s["groups_nonempty"], cov2=s["thm2"]["cov"], lo2=s["thm2"]["lower"], up2=s["thm2"]["upper"],
                    noa=q["skipped"], zero=q["gen_zero"], rq=q["refine_batches"], forest_mp=c["forest_over_mp"], forest_gp=c["forest_over_Gp"],
                    shrink=1 - (c["w_EC_H"] / c["m_prime"]) / (c["w_EC_noH"] / c["m"]))
    R = {ds: b6(BD[ds] if ds in BD else CBJ[ds]) for ds in DS}
    f4 = lambda x: "%.4f" % x  # noqa: E731
    row = lambda lab, fn: "| %s | %s |" % (lab, " | ".join(fn(R[d]) for d in DS))  # noqa: E731
    L += ["## 6. MuSiQue 和 LOCOMO 的补充统计", "",
          "代码：`coverage_bounds.py` 的函数（与论文 2Wiki、HotpotQA 的数字同一套代码），MuSiQue 用主表 V4-500 的配置（B = 149），LOCOMO 用方案 B（18 个说话人也算中枢，B = 16，`locomo_b.regions`）。2Wiki、HotpotQA 两列取自 `runs/paper/coverage_bounds/`，与论文一致，用来对照。", "",
          "### 6.1 森林边占比与 Theorem 1 的差距", "",
          "| 量 | 2Wiki | HotpotQA | MuSiQue | LOCOMO |", "|---|---|---|---|---|",
          row("森林边 / m′（正文 Section 4.1 的口径）", lambda r: "%.1f%%" % (100 * r["forest_mp"])),
          row("森林边 / w(E(G′))（去掉中枢三元组后的边）", lambda r: "%.1f%%" % (100 * r["forest_gp"])),
          row("差距 w(E(C_L)) / m′", lambda r: f4(r["gap"])),
          row("去掉中枢使核心占比缩小", lambda r: "%.0f%%" % (100 * r["shrink"])), "",
          "LOCOMO 的森林边 / m′ 很低，是因为 86%% 的三元组连着说话人，作为中枢三元组不在 G′ 里；在 G′ 内部，森林边占 %.1f%%。" % (100 * R["locomo"]["forest_gp"]), "",
          "### 6.2 Table 7（四个数据集）", "",
          "| 量 | 2Wiki | HotpotQA | MuSiQue | LOCOMO |", "|---|---|---|---|---|",
          row("**第一层** 容量 B", lambda r: str(r["B"])), row("非空 region", lambda r: str(r["ne"])), row("Cov(P₁)", lambda r: f4(r["cov"])),
          row("下界（Theorem 1）", lambda r: f4(r["lo"])), row("上界（Theorem 1）", lambda r: f4(r["up"])),
          row("**第二层，b = 5** h(x) > b 的节点", lambda r: I(r["hb"])), row("U_b", lambda r: I(r["U"])), row("非空小组", lambda r: I(r["g"])),
          row("Cov₂(P₂)", lambda r: f4(r["cov2"])), row("下界（Theorem 16）", lambda r: f4(r["lo2"])), row("上界（Theorem 16）", lambda r: f4(r["up2"])),
          row("**出题** 没有可做锚点的小组", lambda r: I(r["noa"])), row("有锚点但没出题的小组", lambda r: I(r["zero"])),
          row("有题的非空 region", lambda r: "%d / %d" % (r["rq"], r["ne"])), "",
          "MuSiQue 上界 1 − 2/50,035 = 0.99996，四位小数是 1.0000。", "",
          "### 6.3 Table 9（四个数据集）", "",
          "| 量 | 2Wiki | HotpotQA | MuSiQue | LOCOMO |", "|---|---|---|---|---|"]
    srow = lambda lab, fn: "| %s | %s |" % (lab, " | ".join(fn(S[d]) for d in DS))  # noqa: E731
    L += [srow("题（全部 / DeepRefine 用的一半）", lambda s: "%s / %s" % (I(s["questions"]), I(s["half"]))), srow("语料段落", lambda s: I(s["corpus"])),
          srow("金标段落 / 语料（全部题）", lambda s: pc(s["gold_all"], s["corpus"])), srow("金标段落 / 语料（一半）", lambda s: pc(s["gold_half"], s["corpus"])),
          srow("原 KG 三元组 w(E)", lambda s: I(s["triples"])),
          srow("来自金标段落的三元组 / w(E)（全部题）", lambda s: pc(s["tri_gold_all"], s["triples"])), srow("来自金标段落的三元组 / w(E)（一半）", lambda s: pc(s["tri_gold_half"], s["triples"])),
          srow("原 KG 实体", lambda s: I(s["entities"])), srow("refinement 单元：DeepRefine（题）", lambda s: I(s["q"]["units"])),
          srow("refinement 单元：QCover（批）", lambda s: I(s["ours"]["units"])),
          srow("DeepRefine 看到的三元组 / w(E)", lambda s: pc(s["q"]["triples_seen"], s["triples"])), srow("QCover 看到的三元组 / w(E)", lambda s: pc(s["ours"]["triples_seen"], s["triples"])),
          srow("DeepRefine 看到的实体 / 实体", lambda s: pc(s["q"]["entities_seen"], s["entities"])), srow("QCover 看到的实体 / 实体", lambda s: pc(s["ours"]["entities_seen"], s["entities"])),
          srow("DeepRefine 编辑的实体 / 实体", lambda s: pc(s["q"]["edited"], s["entities"])), srow("QCover 编辑的实体 / 实体", lambda s: pc(s["ours"]["edited"], s["entities"])), "",
          "金标段落：2Wiki、HotpotQA 按 supporting_facts 的标题，MuSiQue 用 gold_text_ids，LOCOMO 用证据对话轮次（`insight2_tables.Data2`）。"
          "2Wiki、HotpotQA 两列与论文 Table 9 逐项一致；编辑的实体四列都与 Table 2 一致（1.5 / 2.1 / 1.7 / 16.5，30.8 / 37.7 / 31.7 / 27.6）。", ""]
    REP.write_text("\n".join(L), encoding="utf-8")
    print("wrote", REP)


def main():
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    fn = {"hotpot": hotpot, "hotpot_tables": hotpot_tables, "cross": cross, "regions": regions, "seen": seen, "bounds": bounds,
          "vs_original": vs_original, "report": report}
    fn[sys.argv[1]](*sys.argv[2:])


if __name__ == "__main__":
    main()
