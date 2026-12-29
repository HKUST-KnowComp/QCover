"""Insight 2 / 3 supplement (2wiki, HotpotQA): query coverage, query yield, edit quality by operation, dose-response of the
gain on the places refine touched, case candidates. Numbers only.

    PYTHONPATH=src:third_party:experiments DQ_SETTING=2wiki    python experiments/query_quality.py ds 2wiki
    PYTHONPATH=src:third_party:experiments DQ_SETTING=hotpotqa python experiments/query_quality.py ds hotpotqa
    PYTHONPATH=src:third_party:experiments python experiments/query_quality.py estimate      # item 3 cost (offline)
    PYTHONPATH=src:third_party:experiments python experiments/query_quality.py judge         # item 3 calls (DeepInfra; one dataset at a time)
    PYTHONPATH=src:third_party:experiments python experiments/query_quality.py report

Methods: Ours = 2wiki V4-500-cap (runs/v4cap/2wiki/V4c), HotpotQA V4-472 (runs/heldout/hotpotqa/V4-472/V4d); Q-Refine =
2wiki (Q-dev) (runs/heldout/2wiki/Qdev), HotpotQA (Q-A) (runs/heldout/hotpotqa/QA/q); GraphRefine = runs/graphrefine/<ds>/full;
original = the original KG. Unseen = 2wiki test 500, HotpotQA B 472 (as the main table).
1. Query coverage (title-entity rule). Synthetic queries = the deduplicated questions given to Ours' refine (the batches'
   batch_qids); target entity = the question's group anchor (the generation output records no entity of its own). Historical
   queries = Q-Refine's refine questions; their entities = the KG entities whose name equals a gold paragraph title
   (supporting_facts titles, exact name match; unmatched titles counted). Attention of an entity = the number of queries
   pointing at it.
2. Query yield: accepted changes = edits that changed the KG (Ours: status ok and outcome added / merge / replace / replaced /
   replaced_existing, by the edit's qid; Q-Refine: per refine record, inserts with outcome added and relation updates in mode
   replace / merge). Ours' defect-check-v1 results are quoted from the existing reports.
3. Edit quality: edit-v1-nq ("Insert the fact: (triple)" against the passages the refiner was given: Ours = the batch's
   passages, Q-Refine = the question's original_chunk) on 30 random per stratum (all when fewer; seed 2026, one generator per
   stratum): Ours insert (outcome added) / replace (outcome replace, replaced, replaced_existing: the written triple); Q-Refine
   insert (added) / relation fix (replace or merge: (sub, proposed, obj)). GraphRefine: its existing stratified results.
4. Dose-response on the unseen questions. Touched (strict): a gold passage of the question is the source passage σ(e) of an
   original triple the method modified (removed, relation changed, or rewritten), or the evidence passage of an edge it added
   (Ours: the passage the edit cites; Q-Refine: the question's original_chunk paragraphs naming the edge's head or tail, both
   preferred; GraphRefine adds no edge outside FIX / REWRITE of an original triple). Touched (loose): an original triple from a
   gold passage was in some refine call's input (Ours / Q-Refine: insight3_coverage's prompt triples; GraphRefine: every
   refinable triple). 2wiki also by evidence triples: an evidence fact's two ends match (substring either way, normalised)
   the ends of a triple the method wrote or modified. ΔF1 = method − original on the four-retriever pooling at topN 10
   (reader-corrected, as the main table), 10000 paired bootstrap resamples (seed 2026).
5. Case candidates (no conclusion): GraphRefine DELETEs judged wrong (edit-v1-nq-del incorrect) with related passages /
   triples in the same Ours region; Ours inserts (judged correct first) whose head entity already has original triples and
   between whose ends GraphRefine wrote nothing.
Output: runs/paper/query_quality/ (git-ignored), reports/paper/query_quality.md.
"""
from __future__ import annotations

import ast
import bisect
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
from qcover import config  # noqa: E402
sys.path.insert(0, str(REPO / "experiments"))

import deeprefine_runs as DRR  # noqa: E402

RUNS = REPO / "runs"
OUT = DRR.out(RUNS / "paper" / "query_quality")
REP = config.reports_dir() / "paper" / "query_quality.md"
SEED = 2026
JUDGE_N = 30
LIMIT_USD = 3.0
DATASETS = ("2wiki", "hotpotqa")
TITLE = {"2wiki": "2wiki", "hotpotqa": "HotpotQA"}
RT4 = ["SubgraphRetriever", "TogV3Retriever", "HippoRAGRetriever", "HippoRAG2Retriever"]
CHANGING = ("added", "merge", "replace", "replaced", "replaced_existing")
REPLACE = ("replace", "replaced", "replaced_existing")
SETUP = {
    "2wiki": dict(q_label="(Q-dev)", ours_label="V4-500-cap", unseen="test 500", seen="dev 500",
                  q_run=DRR.run_dir("2wiki"),
                  q_questions=RUNS / "heldout" / "2wiki" / "Qdev" / "questions_bench.jsonl",
                  ours_run=RUNS / "v4cap" / "2wiki" / "V4c" / "runs" / "V4c",
                  ours_sample=RUNS / "heldout" / "2wiki" / "V4-500" / "sample.json",
                  ours_questions=RUNS / "heldout" / "2wiki" / "V4-500" / "dense" / "questions_dedup.jsonl",
                  gr=RUNS / "graphrefine" / "2wiki"),
    "hotpotqa": dict(q_label="(Q-A)", ours_label="V4-472", unseen="B 472", seen="A 472",
                     q_run=DRR.run_dir("hotpotqa"),
                     q_questions=RUNS / "heldout" / "hotpotqa" / "QA" / "q" / "questions_bench.jsonl",
                     ours_run=RUNS / "heldout" / "hotpotqa" / "V4-472" / "V4d" / "runs" / "V4d",
                     ours_sample=RUNS / "heldout" / "hotpotqa" / "V4-472" / "sample.json",
                     ours_questions=RUNS / "heldout" / "hotpotqa" / "V4-472" / "dense" / "questions_dedup.jsonl",
                     gr=RUNS / "graphrefine" / "hotpotqa"),
}


def _jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _lit(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def ws(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def low(s):
    return ws(s).lower()


# ---------------------------------------------------------------- shared data
class Data:
    """The original KG (insight3_coverage.kg_triples), the corpus, the triples' source passages σ(e), the bench."""

    def __init__(self, ds):
        import insight3_coverage as I3
        from qcover.io import data as qdata
        from qcover.refine.passages import TripleSources
        self.ds = ds
        self.K = I3.kg_triples(ds)
        self.by_name = defaultdict(list)
        for k in sorted(self.K["ent"]):
            self.by_name[self.K["name"][k]].append(k)
        data = qdata.load_retrieval_data(ds)
        self.text = data["text_dict"]
        ts = TripleSources(data, dataset=ds)
        self.src = {}
        for (u, v), s in zip(ts.edge_list, ts.sources):
            if u != v and (u, v) in self.K["tri"]:
                self.src[(u, v)] = set(s)
        del data, ts
        self.deg = Counter()
        self.adj = defaultdict(list)
        for (h, t), r in self.K["tri"].items():
            self.deg[h] += 1
            self.deg[t] += 1
            self.adj[h].append((h, r, t))
            self.adj[t].append((h, r, t))
        self.qs, self.half = I3.bench(ds)
        self.qmap = {q["_id"]: q for q in self.qs}
        self._by_text = None

    def keys_of(self, name):
        return self.by_name.get(str(name), [])

    def orig_pairs(self, h, t):
        """Original triples between the entities named h and t (this direction)."""
        return [(a, b) for a in self.keys_of(h) for b in self.keys_of(t) if (a, b) in self.K["tri"]]

    # gold passages (insight3_coverage.gold's matching, per question)
    def _index(self):
        if self._by_text is None:
            self._by_text = {}
            for k, v in self.text.items():
                self._by_text.setdefault(ws(v), []).append(k)
            self._titled = sorted((ws(v), k) for k, v in self.text.items())
        return self._by_text

    def by_title(self, t):
        self._index()
        out = []
        for tt in dict.fromkeys((ws(t), ws(t.replace(",", " ")))):
            i = bisect.bisect_left(self._titled, (tt + ":", ""))
            while i < len(self._titled) and self._titled[i][0].startswith(tt + ":"):
                out.append(self._titled[i][1])
                i += 1
        return list(dict.fromkeys(out))

    def para_ids(self, t, ss):
        """Corpus passages of one context paragraph [title, sentences]: text equal, else by title prefix."""
        by_text = self._index()
        c = []
        for tt in dict.fromkeys((t, t.replace(",", " "))):
            for body in dict.fromkeys((" ".join(ss), "".join(ss))):
                c += by_text.get(ws("%s: %s" % (tt, body)), [])
        c = list(dict.fromkeys(c))
        return c or self.by_title(t)

    def gold(self, qid):
        q = self.qmap[qid]
        ctx = {t: s for t, s in _lit(q["context"])}
        out = set()
        for t in dict.fromkeys(t for t, _i in _lit(q["supporting_facts"])):
            out.update(self.para_ids(t, ctx.get(t, [])))
        return out

    def gold_titles(self, qid):
        return list(dict.fromkeys(t for t, _i in _lit(self.qmap[qid]["supporting_facts"])))


# ---------------------------------------------------------------- run records
def ours_records(ds, D):
    """Ours' batches with their passages (sample.json's region passages, P1 = the first) and the question anchors."""
    s = SETUP[ds]
    sample = json.loads(s["ours_sample"].read_text(encoding="utf-8"))
    qs = {q["qid"]: q for q in _jsonl(s["ours_questions"])}
    recs = _jsonl(s["ours_run"] / "queries.jsonl")
    chk = Counter()
    for r in recs:
        reg = r["meta"]["region"] if isinstance(r.get("meta"), dict) and "region" in r["meta"] else int(r["qid"].rsplit("-r", 1)[1])
        pas = sample["reg"][str(reg)]["passages"]
        chk["n_passages_equal"] += int(r.get("n_passages", len(pas)) == len(pas))
        r["_region"] = reg
        r["_passages"] = list(pas)
        chk["questions_in_file"] += sum(1 for q in r["batch_qids"] if q in qs)
        chk["questions"] += len(r["batch_qids"])
    return recs, qs, sample, dict(chk)


def cited(e, pas):
    """Text ids of the batch passages an Ours edit cites ("P3", "P3, P5", ...)."""
    out = []
    for m in re.findall(r"P(\d+)", str(e.get("passage") or "")):
        k = int(m) - 1
        if 0 <= k < len(pas):
            out.append(pas[k])
    return out


def q_records(ds):
    import two_level as M
    s = SETUP[ds]
    recs = _jsonl(s["q_run"] / "queries.jsonl")
    qq = {q["qid"]: q for q in _jsonl(s["q_questions"])}
    notes = {n["qid"]: n for n in M.relation_notes(s["q_run"])}
    return recs, qq, notes


def chunk_ids(D, q):
    """The corpus passages of a Q-Refine question's original_chunk, per paragraph: [(title, text, [ids])]."""
    out = []
    for c in _lit(q["original_chunk"]):
        t, ss = c[0], c[1]
        ss = ss if isinstance(ss, list) else [str(ss)]
        out.append((t, "%s: %s" % (t, " ".join(str(x) for x in ss)), D.para_ids(t, ss)))
    return out


def q_evidence(D, q, h, t):
    """Q-Refine edge evidence: the chunk paragraphs naming both ends, else either; -> (ids, how)."""
    from qcover.generate.checks import norm
    ch = chunk_ids(D, q)
    nh, nt = norm(h), norm(t)
    both = [i for _t, x, ids in ch for i in ids if nh and nt and nh in norm(x) and nt in norm(x)]
    if both:
        return set(both), "both"
    one = [i for _t, x, ids in ch for i in ids if (nh and nh in norm(x)) or (nt and nt in norm(x))]
    if one:
        return set(one), "one"
    return set(), "none"


# ---------------------------------------------------------------- 1. coverage
def coverage(D, targets):
    """targets: [entity keys per query] -> attention numbers."""
    att = Counter()
    for ks in targets:
        for k in set(ks):
            att[k] += 1
    n_ent = len(D.K["ent"])
    hit = [k for k in D.K["ent"] if att[k] > 0]
    dist = Counter()
    for k in D.K["ent"]:
        c = att[k]
        dist["0" if c == 0 else "1" if c == 1 else "2-5" if c <= 5 else ">5"] += 1
    top = sorted(((c, D.K["name"][k]) for k, c in att.items()), key=lambda x: (-x[0], x[1]))[:10]
    return dict(entities=n_ent, attended=len(hit), dist=dict(dist), multi=sum(1 for k in hit if att[k] >= 2),
                top=[[n, c] for c, n in top], attention_total=sum(att.values()))


def item1(ds, D, orecs, oqs, qrecs):
    # synthetic
    tg, unmatched, n = [], 0, 0
    for r in orecs:
        for qid in r["batch_qids"]:
            n += 1
            ks = D.keys_of(oqs[qid]["anchor"])
            if not ks:
                unmatched += 1
            tg.append(ks)
    ours = dict(queries=n, anchor_unmatched=unmatched, calls=sum(int(r.get("llm_calls") or 0) for r in orecs), batches=len(orecs),
                **coverage(D, tg))
    # historical
    tg, titles, tun = [], 0, 0
    for r in qrecs:
        ks = []
        for t in D.gold_titles(r["qid"]):
            titles += 1
            got = D.keys_of(t)
            tun += not got
            ks += got
        tg.append(ks)
    q = dict(queries=len(qrecs), titles=titles, titles_unmatched=tun, no_entity=sum(1 for x in tg if not x),
             calls=sum(int(r.get("llm_calls") or 0) for r in qrecs), **coverage(D, tg))
    return dict(ours=ours, q=q)


# ---------------------------------------------------------------- 2. yield, op distributions, item 3 pools
def ours_edits(orecs):
    """[(record index, edit index, record, edit)] of the accepted edits (status ok)."""
    return [(i, j, r, e) for i, r in enumerate(orecs) for j, e in enumerate(r["edits"]) if e.get("status") == "ok"]


def item2(orecs, qrecs, notes):
    acc = Counter()
    unk = 0
    ops = Counter()
    for _i, _j, r, e in ours_edits(orecs):
        ops[e.get("outcome")] += 1
        if e.get("outcome") in CHANGING:
            if e.get("qid") in set(r["batch_qids"]):
                acc[e["qid"]] += 1
            else:
                unk += 1
    allq = [q for r in orecs for q in r["batch_qids"]]
    ours = dict(queries=len(allq), with_change=sum(1 for q in allq if acc[q] > 0), changes=sum(acc.values()), changes_without_qid=unk,
                mean=sum(acc.values()) / max(len(allq), 1), ops=dict(ops), status=dict(Counter(e.get("status") for r in orecs for e in r["edits"])))
    qa = Counter()
    wops = Counter()
    rel = Counter()
    for r in qrecs:
        for w in r.get("writes") or []:
            wops["%s:%s" % (w.get("op"), w.get("outcome"))] += 1
            if w.get("op") == "insert_edge" and w.get("outcome") == "added":
                qa[r["qid"]] += 1
    for qid, n in notes.items():
        for u in n["relation_updates"]:
            rel[u["mode"]] += 1
            if u["mode"] in ("replace", "merge"):
                qa[qid] += 1
    q = dict(queries=len(qrecs), with_change=sum(1 for r in qrecs if qa[r["qid"]] > 0), changes=sum(qa.values()),
             mean=sum(qa.values()) / max(len(qrecs), 1), writes=dict(wops), relation_modes=dict(rel),
             inserts=sum(v for k, v in wops.items() if k == "insert_edge:added"), relation_fix=rel["replace"] + rel["merge"])
    return dict(ours=ours, q=q)


def pick(pool, n=JUDGE_N):
    rng = np.random.default_rng(SEED)
    return [pool[k] for k in sorted(rng.choice(len(pool), size=min(n, len(pool)), replace=False).tolist())] if pool else []


def judge_todo(ds, D, orecs, qrecs, qq, notes):
    """[(item, prompt version)] of item 3 (and the pool sizes)."""
    from qcover.refine.single_edge import passage_text
    todo, pools = [], {}
    acc = ours_edits(orecs)
    for op, cond in (("insert", lambda e: e.get("outcome") == "added"), ("replace", lambda e: e.get("outcome") in REPLACE)):
        pool = [x for x in acc if cond(x[3])]
        pools["ours_" + op] = len(pool)
        for i, j, r, e in pick(pool):
            todo.append((dict(key="qq|%s|ours|%s|%d|%d" % (ds, op, i, j), method="ours", op=op, outcome=e.get("outcome"), qid=e.get("qid"),
                              triple=list(e["triple"]), old=e.get("old"), evidence=e.get("evidence"), batch=r["qid"], question="",
                              edit="Insert the fact: (%s, %s, %s)" % tuple(e["triple"]), passages=[D.text[t] for t in r["_passages"]],
                              pool=len(pool)), "edit-v1-nq"))
    ins, relf = [], []
    for i, r in enumerate(qrecs):
        for j, w in enumerate(r.get("writes") or []):
            if w.get("op") == "insert_edge" and w.get("outcome") == "added":
                ins.append((r["qid"], j, tuple(w["args"])))
    for qid in [r["qid"] for r in qrecs]:
        n = notes.get(qid)
        for j, u in enumerate((n or {}).get("relation_updates") or []):
            if u["mode"] in ("replace", "merge"):
                relf.append((qid, j, (u["sub"], u["proposed"], u["obj"]), u["mode"], u.get("old")))
    pools["q_insert"], pools["q_relation"] = len(ins), len(relf)
    for qid, j, t in pick(ins):
        todo.append((dict(key="qq|%s|q|insert|%s|%d" % (ds, qid, j), method="q", op="insert", qid=qid, triple=list(t), question="",
                          edit="Insert the fact: (%s, %s, %s)" % t, passages=[passage_text(c) for c in _lit(qq[qid]["original_chunk"])],
                          pool=len(ins)), "edit-v1-nq"))
    for qid, j, t, mode, old in pick(relf):
        todo.append((dict(key="qq|%s|q|relation|%s|%d" % (ds, qid, j), method="q", op="relation", mode=mode, old=old, qid=qid, triple=list(t),
                          question="", edit="Insert the fact: (%s, %s, %s)" % t,
                          passages=[passage_text(c) for c in _lit(qq[qid]["original_chunk"])], pool=len(relf)), "edit-v1-nq"))
    return todo, pools


# ---------------------------------------------------------------- GraphRefine
def gr_decisions(ds):
    import graphrefine as GRm
    od = SETUP[ds]["gr"] / "full"
    items = {it["key"]: it for it in _jsonl(od / "items.jsonl")}
    res = {}
    for r in _jsonl(od / "calls.jsonl"):
        res[r["key"]] = r
    out = {}
    for k, it in items.items():
        r = res.get(k)
        d = GRm.parse(r["raw"])[1] if r and r["status"] == "ok" else None
        out[it["edge"]] = dict(it, op=d["op"] if d else None, out=d["triple"] if d else None)
    return out


def gr_stats(ds, dec):
    ops = Counter(d["op"] for d in dec.values())
    same = sum(1 for d in dec.values() if d["op"] in ("FIX", "REWRITE") and d["out"] == d["triple"])
    p = SETUP[ds]["gr"] / "edit_judge" / "edit_judge.jsonl"
    strat = {}
    if p.exists():
        rows = _jsonl(p)
        for op in ("DELETE", "FIX", "REWRITE"):
            rs = [r for r in rows if r["op"] == op]
            c = Counter(r["verdict"] for r in rs)
            strat[op] = dict(pool=rs[0]["pool"] if rs else 0, n=len(rs), correct=c["correct"], incorrect=c["incorrect"], unknown=c["unknown"])
    return dict(ops={k or "none": v for k, v in ops.items()}, n=len(dec), fix_rewrite_same=same, strat=strat)


def gr_modified(dec):
    return {i: d for i, d in dec.items() if d["op"] in ("DELETE", "FIX", "REWRITE") and not (d["op"] != "DELETE" and d["out"] == d["triple"])}


# ---------------------------------------------------------------- 4. touched sets
def touched_ours(D, orecs):
    """Passages touched by Ours (σ of modified original triples, cited passages of new edges) and its changed triples (names)."""
    P, how, tri = set(), Counter(), []
    for _i, _j, r, e in ours_edits(orecs):
        oc = e.get("outcome")
        if oc not in CHANGING:
            continue
        ev = set(cited(e, r["_passages"]))
        if oc == "added":
            P |= ev
            how["new_edge_cited"] += 1
            how["new_edge_no_cited"] += not ev
            tri.append(tuple(e["triple"]))
            continue
        if oc in ("merge", "replace"):
            for u in e.get("relation_updates") or []:
                op_ = D.orig_pairs(u["sub"], u["obj"])
                if op_:
                    for pr in op_:
                        P |= D.src.get(pr, set())
                    how["relation_on_original"] += 1
                else:
                    P |= ev
                    how["relation_on_new_edge"] += 1
                tri.append((u["sub"], u["new"] if u.get("new") else u["proposed"], u["obj"]))
            continue
        # replace op: old removed, new written (replaced) or already there (replaced_existing)
        old = e.get("old") or []
        if len(old) == 3:
            op_ = D.orig_pairs(old[0], old[2])
            for pr in op_:
                P |= D.src.get(pr, set())
            how["replace_old_original"] += bool(op_)
            how["replace_old_new_edge"] += not op_
            if not op_:
                P |= ev
            tri.append(tuple(old))
        P |= ev
        tri.append(tuple(e["triple"]))
    return P, dict(how), tri


def touched_q(D, qrecs, qq, notes):
    P, how, tri = set(), Counter(), []
    for r in qrecs:
        q = qq[r["qid"]]
        for w in r.get("writes") or []:
            a = w.get("args") or []
            oc = w.get("outcome")
            if w.get("op") == "insert_edge" and oc == "added":
                ids, h = q_evidence(D, q, a[0], a[-1])
                P |= ids
                how["new_edge_evidence_" + h] += 1
                tri.append((a[0], a[1], a[-1]))
            elif w.get("op") == "delete_edge" and oc == "deleted":
                op_ = D.orig_pairs(a[0], a[-1])
                for pr in op_:
                    P |= D.src.get(pr, set())
                how["delete_original" if op_ else "delete_new_edge"] += 1
                if not op_:
                    ids, _h = q_evidence(D, q, a[0], a[-1])
                    P |= ids
                tri.append((a[0], "", a[-1]))
            elif oc in ("replaced", "merged"):
                ks = D.keys_of(a[0])
                for k in ks:
                    for (h, _r, t) in D.adj[k]:
                        P |= D.src.get((h, t), set())
                how["replace_node:" + str(oc)] += 1
            elif oc not in (None, "noop", "noop_existing_edge", "noop_missing_edge", "noop_same", "failed", "error"):
                how["other:%s:%s" % (w.get("op"), oc)] += 1
    for qid, n in notes.items():
        q = qq[qid]
        for u in n["relation_updates"]:
            if u["mode"] not in ("replace", "merge"):
                continue
            op_ = D.orig_pairs(u["sub"], u["obj"])
            if op_:
                for pr in op_:
                    P |= D.src.get(pr, set())
                how["relation_on_original"] += 1
            else:
                ids, h = q_evidence(D, q, u["sub"], u["obj"])
                P |= ids
                how["relation_on_new_edge_evidence_" + h] += 1
            tri.append((u["sub"], u["proposed"], u["obj"]))
    return P, dict(how), tri


def touched_gr(D, dec):
    P, tri = set(), []
    for _i, d in gr_modified(dec).items():
        P |= set(d["sources"])
        tri.append(tuple(d["triple"]))
        if d["out"]:
            tri.append(tuple(d["out"]))
    return P, tri


def gold_triples(D, gold):
    return {pr for pr, s in D.src.items() if s & gold}


def evidence_hit(D, qid, tri, norm):
    fit = lambda x, y: bool(x) and bool(y) and (x in y or y in x)  # noqa: E731
    ev = _lit(D.qmap[qid].get("evidences") or [])
    for f in ev:
        s, o = norm(f[0]), norm(f[-1])
        for a, b in tri:
            if (fit(s, a) and fit(o, b)) or (fit(s, b) and fit(o, a)):
                return True
    return False


def downstream(ds):
    """{label: per-question four-retriever scores at topN 10} on the unseen set (main-table rows; GraphRefine as graphrefine.stats_ds)."""
    import batch_nq as N
    import four_retrievers as FR
    import graphrefine as GRm
    import pooled as P
    import subgraph_2hop as S2
    from qcover.refine import guard_eval as GE
    cx, get = FR.rows_2wiki() if ds == "2wiki" else FR.rows_hotpot()
    for root in (S2.post_root(ds), GRm.post_root(ds)):
        cx.fix.update(N.n1_fixes(root))
        cx.jd.update(N.n1_judged(root))
    if ds == "2wiki":
        ids = set(json.loads((RUNS / "refine" / "two_level" / "bench_split.json").read_text(encoding="utf-8"))["test"])
        rows, name = get(("test",), 10), "test@10"
        lab = dict(base="original", q="(Q-dev)", ours="V4-500-cap")
    else:
        import heldout_hotpot as HP
        ids = set(HP.split()["B"])
        rows, name = get("B", 10), "bench@10"
        lab = dict(base="original", q="(Q-A)", ours="V4-472")
    gr = cx.corr(GE.read_results(GRm.eval_dir(ds, name) / "results.jsonl"), "graphrefine %s %s" % (ds, name))
    out = {role: P.scores_dropped(rows[k], RT4, cx.right(10))[0] for role, k in lab.items()}
    out["gr"] = P.scores_dropped({q: v for q, v in gr.items() if q in ids}, RT4, cx.right(10))[0]
    return out, ids


def item4(ds, D, orecs, qrecs, qq, notes, dec):
    import insight3_coverage as I3
    import pooled as P
    from qcover.generate.checks import norm
    sc, ids = downstream(ds)
    Po, how_o, tri_o = touched_ours(D, orecs)
    Pq, how_q, tri_q = touched_q(D, qrecs, qq, notes)
    Pg, tri_g = touched_gr(D, dec)
    M = I3.Matcher(D.K)
    seen_o = I3.seen(SETUP[ds]["ours_run"], "ours", M)["tri_set"]
    seen_q = I3.seen(SETUP[ds]["q_run"], "q", M)["tri_set"]
    seen_g = {(it_u, it_v) for it_u, it_v in D.K["tri"]}            # every refinable triple is a GraphRefine input
    n_ok = sum(1 for d in dec.values() if d["op"] is not None)
    unseen = sorted(ids)
    gold = {q: D.gold(q) for q in unseen}
    gtri = {q: gold_triples(D, gold[q]) for q in unseen}
    res = {}
    tri_n = {"q": [(norm(a), norm(c)) for a, _b, c in tri_q], "ours": [(norm(a), norm(c)) for a, _b, c in tri_o],
             "gr": [(norm(a), norm(c)) for a, _b, c in tri_g]}
    for m, Pm, seen in (("q", Pq, seen_q), ("ours", Po, seen_o), ("gr", Pg, seen_g)):
        defs = {"strict": {q: bool(gold[q] & Pm) for q in unseen},
                "loose": {q: bool(gtri[q] & seen) for q in unseen}}
        if ds == "2wiki":
            defs["evidence"] = {q: evidence_hit(D, q, tri_n[m], norm) for q in unseen}
        res[m] = {}
        for dn, t in defs.items():
            row = {}
            for side, want in (("touched", True), ("untouched", False)):
                qs_ = [q for q in unseen if t[q] == want]
                a = {q: sc[m][q] for q in qs_ if q in sc[m]}
                b = {q: sc["base"][q] for q in qs_ if q in sc["base"]}
                c = P.compare(a, b, "f1", RT4, seed=SEED) if qs_ else dict(n=0, mean=None, lo=None, hi=None)
                row[side] = dict(questions=len(qs_), n=c["n"], mean=c["mean"], lo=c["lo"], hi=c["hi"])
            res[m][dn] = row
        all_c = P.compare(sc[m], sc["base"], "f1", RT4, seed=SEED)
        res[m]["all"] = dict(n=all_c["n"], mean=all_c["mean"], lo=all_c["lo"], hi=all_c["hi"])
    f1 = {k: dict(n=len(v), f1=100 * float(np.mean(list(P.pooled(v, "f1").values())))) for k, v in sc.items()}
    return dict(res=res, f1=f1, passages=dict(q=len(Pq), ours=len(Po), gr=len(Pg)), how=dict(q=how_q, ours=how_o),
                gr_calls_ok=n_ok, gold_no_triple=sum(1 for q in unseen if not gtri[q]), gold_none=sum(1 for q in unseen if not gold[q]),
                unseen=len(unseen))


# ---------------------------------------------------------------- 5. cases (GraphRefine part offline; Ours part after item 3)
def region_of(sample):
    out = {}
    for r in sample["regions"]:
        for u, v in sample["reg"][str(r)]["edges"]:
            out.setdefault((u, v), r)
    return out


def snip(s, n=220):
    s = ws(s)
    return s if len(s) <= n else s[:n] + "…"


def gr_delete_cases(ds, D, sample, dec):
    from qcover.generate.checks import norm
    p = SETUP[ds]["gr"] / "edit_judge" / "edit_judge.jsonl"
    rows = [r for r in _jsonl(p) if r["op"] == "DELETE" and r["verdict"] == "incorrect"] if p.exists() else []
    reg = region_of(sample)
    edge_pair = {}
    for (h, t) in D.K["tri"]:
        edge_pair[(D.K["name"][h], D.K["name"][t])] = (h, t)
    out, n_wrong = [], len(rows)
    for r in rows:
        d = dec[r["edge"]]
        h, rel, t = d["triple"]
        pr = edge_pair.get((h, t))
        rid = reg.get(pr) if pr else None
        rel_p, rel_t = [], []
        how = Counter()
        if rid is not None:
            x = sample["reg"][str(rid)]
            nh, nt = norm(h), norm(t)
            for tid in x["passages"]:
                if tid in set(d["sources"]):
                    continue
                tx = norm(D.text[tid])
                if nh and nt and nh in tx and nt in tx:
                    rel_p.append("［含头尾］" + snip(D.text[tid]))
                    how["passage_both"] += 1
                elif len(nt) >= 4 and nt in tx:
                    rel_p.append("［含尾］" + snip(D.text[tid]))
                    how["passage_tail"] += 1
            for u, v in x["edges"]:
                if (u, v) == pr:
                    continue
                a, b = D.K["name"][u], D.K["name"][v]
                na, nb = norm(a), norm(b)
                if {u, v} == set(pr):
                    how["triple_same_pair"] += 1
                    tag = "同一对实体"
                elif u == pr[0] and nb and (nb in nt or nt in nb):
                    how["triple_same_head_tail_overlap"] += 1
                    tag = "同头、尾名互含"
                elif v == pr[1] and na and (na in nh or nh in na):
                    how["triple_same_tail_head_overlap"] += 1
                    tag = "同尾、头名互含"
                elif v == pr[1] or u == pr[1]:
                    how["triple_on_tail_entity"] += 1
                    tag = "含尾实体"
                else:
                    continue
                rel_t.append((tag, "(%s, %s, %s)" % (a, D.K["tri"][(u, v)], b)))
        order = {"同一对实体": 0, "同头、尾名互含": 1, "同尾、头名互含": 2, "含尾实体": 3}
        rel_t = ["［%s］%s" % x for x in sorted(rel_t, key=lambda x: order[x[0]])]
        rel_p = sorted(rel_p, key=lambda x: not x.startswith("［含头尾］"))
        out.append(dict(triple=[h, rel, t], region=rid, sources=[snip(D.text[s_]) for s_ in d["sources"]][:2], reason=r.get("reason"),
                        related_passages=rel_p[:3], related_triples=rel_t[:5], how=dict(how), qualifies=bool(rel_p or rel_t)))
    return dict(wrong_deletes=n_wrong, cases=out)


def ours_insert_cases(ds, D, dec, judged, orecs, oqs):
    """Ours inserts whose head entity has original triples and between whose ends GraphRefine wrote nothing (judged correct first)."""
    from qcover.generate.checks import norm
    gr_pairs = set()
    for d in dec.values():
        if d["op"] in ("KEEP", None):
            continue
        if d["out"]:
            gr_pairs.add((norm(d["out"][0]), norm(d["out"][2])))
    gr_by_ent = defaultdict(Counter)
    for d in dec.values():
        gr_by_ent[d["triple"][0]][d["op"]] += 1
        gr_by_ent[d["triple"][2]][d["op"]] += 1

    def ok(h, t):
        ks = D.keys_of(h)
        if not ks or not any(D.deg[k] for k in ks):
            return False
        if D.orig_pairs(h, t) or D.orig_pairs(t, h):
            return False
        nt = norm(t)
        for k in ks:                                        # the fact already there under a variant name of the tail
            for a, _r, b in D.adj[k]:
                o = norm(D.K["name"][b if a == k else a])
                if nt and o and (nt in o or o in nt):
                    return False
        return (norm(h), nt) not in gr_pairs and (nt, norm(h)) not in gr_pairs

    def case(h, r, t, evid, qid, verdict, reason):
        ks = D.keys_of(h)
        ex = [("(%s, %s, %s)" % (D.K["name"][a], rr, D.K["name"][b])) for k in ks for a, rr, b in D.adj[k]][:5]
        return dict(triple=[h, r, t], evidence=evid, question=oqs.get(qid, {}).get("question"), defect=oqs.get(qid, {}).get("defect"),
                    verdict=verdict, reason=reason, existing=ex, existing_n=sum(D.deg[k] for k in ks),
                    gr_ops_on_head=dict(gr_by_ent.get(h, {})))
    out = []
    for r in judged:
        if r["method"] == "ours" and r["op"] == "insert" and r["verdict"] == "correct" and ok(r["triple"][0], r["triple"][2]):
            out.append(case(*r["triple"], r.get("evidence"), r.get("qid"), "correct", r.get("reason")))
    n_judged = len(out)
    if len(out) < 10:
        cand = [(i, j, rr, e) for i, j, rr, e in ours_edits(orecs) if e.get("outcome") == "added" and oqs.get(e.get("qid"), {}).get("defect") == "missing"]
        for i, j, rr, e in pick(cand, 400):
            if len(out) >= 10:
                break
            h, rel, t = e["triple"]
            if ok(h, t) and not any(c["triple"] == [h, rel, t] for c in out):
                out.append(case(h, rel, t, e.get("evidence"), e.get("qid"), "未判定", None))
    return dict(from_judged=n_judged, cases=out[:10])


# ---------------------------------------------------------------- stages
def run_ds(ds):
    import chain_check as C
    if os.environ.get("DQ_SETTING") != ds:
        raise SystemExit("run with DQ_SETTING=%s" % ds)
    t0 = time.time()
    with C.NetGuard() as g:
        D = Data(ds)
        orecs, oqs, sample, chk = ours_records(ds, D)
        qrecs, qq, notes = q_records(ds)
        dec = gr_decisions(ds)
        out = dict(ds=ds, checks=chk, item1=item1(ds, D, orecs, oqs, qrecs), item2=item2(orecs, qrecs, notes), gr=gr_stats(ds, dec))
        todo, pools = judge_todo(ds, D, orecs, qrecs, qq, notes)
        out["pools"] = pools
        out["item4"] = item4(ds, D, orecs, qrecs, qq, notes, dec)
        out["cases_gr"] = gr_delete_cases(ds, D, sample, dec)
        jp = OUT / ds / "edit_judge.jsonl"
        if jp.exists():
            out["cases_ours"] = ours_insert_cases(ds, D, dec, _jsonl(jp), orecs, oqs)
        out["net"] = g.calls
    out["seconds"] = round(time.time() - t0, 1)
    (OUT / ds).mkdir(parents=True, exist_ok=True)
    with open(OUT / ds / "todo.jsonl", "w", encoding="utf-8") as f:
        for it, v in todo:
            f.write(json.dumps(dict(it, version=v), ensure_ascii=False) + "\n")
    (OUT / ("%s.json" % ds)).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("%s: done in %.0f s, net %d, todo %d" % (ds, out["seconds"], out["net"], len(todo)), flush=True)


def judge_price():
    from qcover import config
    return float(config.env("QCOVER_JUDGE_PRICE_IN_PER_MTOK", "0")), float(config.env("QCOVER_JUDGE_PRICE_OUT_PER_MTOK", "0"))


def estimate():
    """Item 3 cost: cached requests cost nothing; the others by characters (calibrated on cached replies of the same
    judge when any, else 4 characters a token) and the mean completion of the existing edit-v1-nq attempts."""
    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient, chat_request
    from qcover.refine import edit_judge as E
    from qcover.refine import guard_eval as G
    from qcover.refine.llm import refine_endpoint
    from qcover.refine.rag_eval import attempt_totals
    model, _b, _k, extra = refine_endpoint(G.JUDGE_ENV)
    del _k
    cache = CallCache()
    comp = []
    for p in (RUNS / "v4cap" / "2wiki" / "V4c" / "edit_judge" / "attempts.jsonl", RUNS / "heldout" / "hotpotqa" / "V4-472" / "V4d" / "edit_judge" / "attempts.jsonl"):
        if p.exists():
            t = attempt_totals(p)
            if t["calls"] - t["cached"] > 0:
                comp.append(t["completion_tokens"] / max(t["calls"] - t["cached"], 1))
    out_tok = float(np.mean(comp)) if comp else 150.0
    pin, pout = judge_price()
    res = {}
    for ds in DATASETS:
        p = OUT / ds / "todo.jsonl"
        if not p.exists():
            continue
        cached, new, chars, ratio = 0, 0, 0, []
        by = Counter()
        for it in _jsonl(p):
            body = chat_request(model, E.edit_messages("", it["edit"], it["passages"], version=it["version"]), 0.0, 300, extra_body=extra or None)
            rec = cache.get(LLMClient.KIND, {"body": body, "draw": 0})
            n = sum(len(m["content"]) for m in body["messages"])
            by["%s_%s" % (it["method"], it["op"])] += 1
            if rec is not None:
                cached += 1
                u = (rec.get("response") or {}).get("usage") or {}
                if u.get("prompt_tokens"):
                    ratio.append(n / u["prompt_tokens"])
            else:
                new += 1
                chars += n
        cpt = float(np.median(ratio)) if ratio else 4.0
        tin = chars / cpt
        usd = (tin * pin + new * out_tok * pout) / 1e6
        res[ds] = dict(items=dict(by), cached=cached, new=new, prompt_tokens=round(tin), completion_tokens=round(new * out_tok),
                       chars_per_token=cpt, usd=usd, usd_upper=1.3 * usd)
    tot = sum(v["usd"] for v in res.values())
    est = dict(per_ds=res, usd=tot, usd_upper=1.3 * tot, price_in=pin, price_out=pout, completion_per_call=out_tok, limit=LIMIT_USD)
    (OUT / "estimate.json").write_text(json.dumps(est, indent=1), encoding="utf-8")
    print(json.dumps(est, indent=1))
    return est


def judge_one(ds):
    import batch_nq as N
    if os.environ.get("DQ_SETTING") != ds:
        raise SystemExit("run with DQ_SETTING=%s" % ds)
    todo = [(dict({k: v for k, v in it.items() if k != "version"}), it["version"]) for it in _jsonl(OUT / ds / "todo.jsonl")]
    N.stage_judge(ds, out=OUT / ds, todo=todo)


def spent():
    from qcover.refine.rag_eval import attempt_totals
    pin, pout = judge_price()
    s = 0.0
    for ds in DATASETS:
        p = OUT / ds / "edit_judge" / "attempts.jsonl"
        if p.exists():
            t = attempt_totals(p)
            s += (t["prompt_tokens"] * pin + t["completion_tokens"] * pout) / 1e6
    return s


def judge():
    """One dataset at a time, each in its own process; stops on 401 / 402 / 403 or past the guard (no completion mark)."""
    import refine_guard as RG
    est = estimate()
    if est["usd_upper"] > LIMIT_USD:
        raise SystemExit("estimate upper $%.4f > guard $%.2f; not started" % (est["usd_upper"], LIMIT_USD))
    t0 = time.time()
    for ds in DATASETS:
        if (OUT / ds / "edit_judge.jsonl").exists():
            continue
        paths = [OUT / d / "edit_judge" / "attempts.jsonl" for d in DATASETS]
        mark = RG.log_sizes([p for p in paths if p.exists()])
        p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "judge_one", ds], cwd=REPO, env=dict(os.environ, DQ_SETTING=ds))
        while p.poll() is None:
            time.sleep(3)
            err = RG.new_auth_error([q for q in paths if q.exists()], mark)
            why = ("a call got %s" % err) if err else ("spent $%.4f > $%.2f" % (spent(), LIMIT_USD) if spent() > LIMIT_USD else None)
            if why:
                p.terminate()
                (OUT / "STOPPED").write_text("%s in judge %s\n" % (why, ds), encoding="utf-8")
                raise SystemExit("stopped: %s" % why)
        err = RG.new_auth_error([q for q in paths if q.exists()], mark)
        if err:
            (OUT / "STOPPED").write_text("a call got %s in judge %s\n" % (err, ds), encoding="utf-8")
            raise SystemExit("stopped: a call got %s" % err)
        if p.returncode:
            raise SystemExit("judge %s failed (rc %d)" % (ds, p.returncode))
    (OUT / "judge_time.json").write_text(json.dumps(dict(seconds=round(time.time() - t0, 1))), encoding="utf-8")
    print("judge done, spent $%.4f" % spent())


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if cmd == "ds":
        os.environ.setdefault("QCOVER_OFFLINE", "1")
        run_ds(sys.argv[2])
    elif cmd == "estimate":
        estimate()
    elif cmd == "judge":
        judge()
    elif cmd == "judge_one":
        judge_one(sys.argv[2])
    elif cmd == "report":
        import query_quality_report as R
        R.report()
    else:
        raise SystemExit("usage: query_quality.py [ds <dataset> | estimate | judge | report]")


if __name__ == "__main__":
    main()
