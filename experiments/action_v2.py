"""Action space v2 (batch-v3-direct) on 2wiki: refine the whole graph (1007 batches), evaluate dev 500. Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/action_v2.py estimate   # offline: cost estimate
    PYTHONPATH=src:third_party:experiments python experiments/action_v2.py run        # refine V2, V2m, rebuild, judge, eval, post
    PYTHONPATH=src:third_party:experiments python experiments/action_v2.py report     # offline: reports/action_v2/dev.md, examples_dev.md

Input exactly (F)-defect's (defect_q 2wiki Fd: every region's passages, the same defect questions shown as text only, the same
batches and edit limits; DeepSeek V4.1 Flash, temperature 0, the call cache); only the prompt (batch-v3-direct) and the
write rules (qcover.refine.batch, the block above validate_v3) change:
  V2   insert on a pair with an edge: synonym (loose relation rule) -> noop_synonym, another relation -> skipped_existing_pair;
       replace: old triple from the input, one end kept, evidence check, old_fact judge (edit-v1 with the edit's question, as
       (F)-defect's: "correct" -> old_not_wrong), then delete + insert.
  V2m  V2 with another relation merged / replaced by single_edge's old_fact rule as before (synonyms still noop_synonym).
Each from its own copy of the original KG, cumulative, regions in order. After the run: the standard export, then
export.reencode_edges (document-side rows for every new / changed edge) and an alignment check (list lengths, faiss count,
every new / changed row against the encoder on its text). Edit judge: 50 random accepted replaces per group (edit-v1-nq).
Evaluation: dev 500, topN 10, five retrievers, one job at a time, 48 workers, no backoff; reader correction, equiv-v1.
Every call is counted by a spending guard (LIMIT_USD) over everything under runs/action_v2.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from qcover import config  # noqa: E402

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import chain_check as C  # noqa: E402
import failure_dev as FD  # noqa: E402

DS = config.env("DQ_SETTING") if config.env("DQ_SETTING") in ("hotpotqa", "locomo", "musique", "hotpotqa_rx", "2wiki_rx", "musique_rx", "locomo_rx") else "2wiki"   # hotpotqa: the V3d chain only (dense_hotpot.py); locomo: locomo_full.py
OUT = REPO / "runs" / "action_v2" / ("" if DS == "2wiki" else DS)
REP = config.reports_dir() / "action_v2"
REFINE_MAX_TOKENS = 8192                   # frozen_weak_defect_v1 refine_common (2wiki: batch_full.MAX_TOKENS, the same)
SEED = config.seed()
VERSION = "batch-v3-direct"
GROUPS = {"V2": "skip", "V2m": "merge"}
DENSE = {"V3d": "merge"}                   # experiments/dense_v3.py: weak_full's dense questions, V2m's write rules
MODES = dict(GROUPS, **DENSE)
GLAB = {"V2": "V2", "V2m": "V2-保留合并", "Fd": "(F)-缺陷", "V3d": "V3-密集"}
LIMIT_USD = 4.0
LIMITS = {"v2": LIMIT_USD, "dense": 7.0 if DS == "2wiki" else 12.0}   # spending guard per scope (hotpotqa: dense_hotpot.LIMIT_USD)
SUSPECT_MIN_SUBJECTS = 10                  # a full date shared by at least this many subjects
DATE_RELS = ("date of birth", "date of death", "publication date", "inception")


def _jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def rdir(g):
    return OUT / g / "runs" / g


def export_fixed(g):
    return OUT / g / "export_fixed"


def eval_dir(g):
    return OUT / "eval" / g / "dev@10"


def scope(g):
    return "dense" if g in DENSE else "v2"


def items(g="V2"):
    """(F)-defect's batches and questions (V2, V2m); a DENSE group: weak_full's dense items (the same batches and passages,
    the dense questions as text only, edit limit min(120, max(30, n)))."""
    if g in DENSE:
        return dense_items(g)
    import defect_q as DQ
    assert DQ.SETTING == "2wiki"
    return DQ.items("Fd")


def dense_items(g, s=None, text=None):
    import weak_full as WF
    return [dict(it, key="%s-r%d" % (g, it["meta"]["region"])) for it in WF.items("dense", s, text)]


# ---------------------------------------------------------------- I. dates (offline)
def date_census(kg, qs, min_subjects=SUSPECT_MIN_SUBJECTS):
    """Date objects of the KG's entity edges: top values, full dates shared by >= min_subjects subjects, and the dev
    evidence facts (date relations) whose subject has a relation-matching edge to one of those."""
    import chain_check_v2 as V
    ix = V.Index2(kg)
    ent = ix.name
    by_val, subj, nodes = Counter(), {}, {}
    for u, v, _a in kg.edges(data=True):
        if u not in ent or v not in ent:
            continue
        d = V.parse_date(C.norm(ent[v]))
        if d is None:
            continue
        by_val[ent[v]] += 1
        if d[1] is not None and d[2] is not None:
            subj.setdefault(d, set()).add(u)
            nodes.setdefault(d, set()).add(v)
    sus = {d for d, s in subj.items() if len(s) >= min_subjects}
    sus_nodes = set().union(*(nodes[d] for d in sus)) if sus else set()
    facts, qids = set(), set()
    for q in qs:
        for ev in q["evidences"]:
            if ev[1].strip().lower() not in DATE_RELS:
                continue
            m = ix.match2(ev[0])
            sn = m["exact"] + m["approx"] + m["date"]
            if any(v in sus_nodes and V.rel_ok(ev[1], ix.rel(u, v)) for u in sn for v in ix.adj.get(u, ())):
                facts.add((C.norm(ev[0]), ev[1].lower(), C.norm(ev[2])))
                qids.add(q["_id"])
    edges = sum(1 for u, v in kg.edges() if v in sus_nodes and u in ent)
    return dict(n_edges=sum(by_val.values()), n_values=len(by_val), top=by_val.most_common(30),
                suspects=sorted(([ent[n] for n in nodes[d]][0], len(subj[d])) for d in sus), suspect_nodes=sus_nodes,
                suspect_edges=edges, suspect_subjects=len(set().union(*(subj[d] for d in sus))) if sus else 0,
                date_facts=len({(C.norm(e[0]), e[1].lower(), C.norm(e[2])) for q in qs for e in q["evidences"] if e[1].strip().lower() in DATE_RELS}),
                facts=facts, qids=qids)


# ---------------------------------------------------------------- refine
def judge_fns(rd):
    """(verdict judge, is_wrong): edit-v1 on "Insert the fact: (s, r, o)" with the edit's question, as two_level.relation_judge
    (same request, same cache); verdicts logged in rd/relation_verdicts.jsonl."""
    import text_grounded_generate as TG
    from qcover.refine import edit_judge as E
    client, model, extra, att = TG.judge_client(rd)
    log = open(rd / "relation_verdicts.jsonl", "a", encoding="utf-8")

    def judge(question, triple, chunk):
        v = E.judge_edit(client, model, extra, dict(key="rel|%s|%s|%s" % tuple(triple), question=question,
                                                    edit="Insert the fact: (%s, %s, %s)" % tuple(triple), passages=chunk))
        log.write(json.dumps(dict(triple=list(triple), verdict=v["verdict"], reason=v["reason"]), ensure_ascii=False) + "\n")
        log.flush()
        return v["verdict"]

    def is_wrong(question, triple, chunk):
        return judge(question, triple, chunk) != "correct"
    judge.close = lambda: (att.close(), log.close())
    return judge, is_wrong


def stage_refine(g):
    import batch_full as BF
    import batch_nq as N
    import check_mode as CMX
    from qcover.io import datasets
    from qcover.refine import batch as BB
    from qcover.refine import runner as RR
    from qcover.refine import single_edge as SEB
    from qcover.retrievers.encoders import cached_sentence_encoder
    rd = rdir(g)
    if (rd / "summary.json").exists():
        return rd
    its = items(g)
    sc = scope(g)
    rd.mkdir(parents=True, exist_ok=True)
    judge, is_wrong = judge_fns(rd)
    RR.build_deeprefine = lambda data, enc, llm, settings: SEB.build(data, enc, llm, settings, is_wrong, insert_only=False)
    client, model, extra, att = CMX.refine_client(rd)
    pg = BF.Progress("refine_%s" % g, len(its), cost=lambda: spent(sc), out=OUT / g, seq=2)

    class Run(BB.BatchRun):
        def _record(self, i, prop, lines, tmap, plines, reproposed):
            rec = super()._record(i, prop, lines, tmap, plines, reproposed)
            pg.tick(failures=int(rec["parse_status"] != "ok"), retries=max(0, rec["llm_calls"] - 1) + int(bool(reproposed)),
                    error=None if rec["parse_status"] == "ok" else "batch %s: %s" % (rec["qid"], rec["parse_status"]))
            if i % 20 == 0:
                usd = spent(sc)
                if usd > LIMITS[sc]:
                    raise SystemExit("spending guard: $%.4f over $%.2f" % (usd, LIMITS[sc]))
            return rec
    run = Run(g, its, client, model, extra, version=VERSION, root=rd.parent, settings=RR.refine_settings(checkpoint_every=50),
              workers=8, max_tokens=N.max_tokens("2wiki") if DS == "2wiki" else REFINE_MAX_TOKENS)
    run.existing_pair, run.judge = MODES[g], judge
    run.start(cached_sentence_encoder(), None, dataset=DS, run_info=dict(group=g, version=VERSION, existing_pair=MODES[g], setting=DS,
                                                                       inputs="weak_full dense items" if g in DENSE else "defect_q 2wiki Fd items"))
    pg.done = run.done
    run.refine_all()
    run.finish(export=True, kg_name=datasets.spec(DS)["kg_name"])
    att.close()
    judge.close()
    pg.close()
    return rd


def stage_rebuild(g):
    import fix_rerun as FR
    from qcover.io import data as qdata
    from qcover.refine import export as EX
    from qcover.retrievers.encoders import cached_sentence_encoder
    out = export_fixed(g)
    if not (out / "MANIFEST.json").exists():
        s = FR.spec(DS)
        EX.reencode_edges(rdir(g) / "export", out, qdata.load_retrieval_data(DS, verify=False), cached_sentence_encoder(),
                          kg_name=s["kg_name"], encoder_model=s["encoder_model"])
    r = alignment(g)
    (OUT / g / "alignment.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    if not r["ok"]:
        raise SystemExit("alignment check failed for %s: %s" % (g, r))
    return r


def alignment(g, encoder=None):
    """Lists, rows and faiss count agree; the relation edges of the KG are the edge list; every new / changed row equals the
    encoder's vector of its text (the call cache)."""
    import faiss  # noqa: F401
    import fix_rerun as FR
    from qcover.io import data as qdata
    from qcover.refine import export as EX
    from qcover.retrievers.encoders import cached_sentence_encoder
    s = FR.spec(DS)
    d = EX.load_export(export_fixed(g), kg_name=s["kg_name"], encoder_model=s["encoder_model"])
    return check_alignment(d, qdata.load_retrieval_data(DS, verify=False), encoder or cached_sentence_encoder())


def check_alignment(d, original, encoder, tol=1e-4):
    from qcover.refine.export import changed_edges
    kg = d["KG"]
    el = [tuple(e) for e in d["edge_list"]]
    rel_edges = {(u, v) for u, v, a in kg.edges(data=True) if kg.nodes[u].get("type", "entity") != "passage" and kg.nodes[v].get("type", "entity") != "passage"}
    pos = changed_edges(original, d)
    texts = ["%s %s %s" % (kg.nodes[u]["id"], kg.edges[u, v]["relation"], kg.nodes[v]["id"]) for u, v in (el[i] for i in pos)]
    worst = 0.0
    for at in range(0, len(pos), 256):
        vecs = np.asarray(encoder.encode(texts[at:at + 256], normalize_embeddings=False))
        for i, v in zip(pos[at:at + 256], vecs):
            worst = max(worst, float(np.max(np.abs(np.asarray(d["edge_embeddings"][i]) - v))))
    r = dict(edge_list=len(el), rows=len(d["edge_embeddings"]), faiss=int(d["edge_faiss_index"].ntotal), kg_relation_edges=len(rel_edges),
             list_equals_kg=set(el) == rel_edges and len(set(el)) == len(el), changed=len(pos), max_abs_diff=worst)
    r["ok"] = r["edge_list"] == r["rows"] == r["faiss"] and r["list_equals_kg"] and worst <= tol
    return r


def accepted_replaces(recs):
    return [(r, e) for r in recs for e in r["edits"] if e.get("op") == "replace" and e["status"] == "ok"]


CHANGING = ("added", "merge", "replace", "replaced", "replaced_existing")


def accepted_changes(recs):
    """Accepted edits that changed the KG (a new edge, a relation merged / replaced, a replace)."""
    return [(r, e) for r in recs for e in r["edits"] if e["status"] == "ok" and e.get("outcome") in CHANGING]


def stage_judge(g):
    """edit-v1-nq on 50 random accepted replaces (V2, V2m) / accepted changes (a DENSE group)."""
    import batch_nq as N
    out = OUT / g
    if (out / "edit_judge.jsonl").exists():
        return
    recs = _jsonl(rdir(g) / "queries.jsonl")
    its = {it["key"]: it for it in items(g)}
    acc = accepted_changes(recs) if g in DENSE else accepted_replaces(recs)
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(acc), size=min(50, len(acc)), replace=False).tolist()) if acc else []
    todo = []
    for j in pick:
        r, e = acc[j]
        todo.append((dict(key="%s|%s|%d|%s" % (g, e["op"], j, "|".join(e["triple"])), kind="sample", group=g, qid=None, change=e.get("outcome"),
                          old=e["old"], edit="Insert the fact: (%s, %s, %s)" % tuple(e["triple"]), question="",
                          passages=[t for _tid, t in its[r["qid"]]["passages"]]), N.JUDGE_NQ))
    if todo:
        N.stage_judge(DS, out=out, todo=todo)
    else:
        (out / "edit_judge.jsonl").write_text("", encoding="utf-8")


# ---------------------------------------------------------------- money, evaluation, post
def post_root(sc):
    return OUT if sc == "v2" else OUT / "dense_post"


def spent(sc="v2"):
    """Money of one scope: v2 (V2, V2m, the smoke run, their evaluations, post under OUT) / dense (the DENSE groups,
    their evaluations, post under OUT/dense_post)."""
    import batch_full as BF
    import refine_downstream_paper_eval as PE
    parts = []
    gs = GROUPS if sc == "v2" else DENSE
    if sc == "v2":
        for rd in OUT.glob("_smoke/*/runs/*"):             # a smoke run on the first batches (its calls are reused)
            parts += [(rd / "llm_attempts.jsonl", "QCOVER_REFINE"), (rd / "attempts.jsonl", "QCOVER_JUDGE")]
    for g in gs:
        rd = rdir(g)
        parts += [(rd / "llm_attempts.jsonl", "QCOVER_REFINE"), (rd / "attempts.jsonl", "QCOVER_JUDGE"),
                  (OUT / g / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE"), (eval_dir(g) / "attempts.jsonl", PE.READER_ENV)]
    pr = post_root(sc)
    parts += [(p, PE.READER_ENV) for p in pr.glob("post10/reader_fix*/attempts.jsonl")] + [(p, "QCOVER_JUDGE") for p in pr.glob("post10/equiv*/attempts.jsonl")]
    return BF.cost_of([p for p in parts if p[0].exists()])


def stage_eval(g):
    import batch_nq as N
    import ext_eval as X
    import refine_downstream_paper_eval as PE
    if DS != "2wiki":
        raise SystemExit("action_v2.stage_eval is the 2wiki dev evaluation (DQ_SETTING=%s)" % DS)
    d = eval_dir(g)
    if N.eval_ok(d):
        return
    d.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(N.job_cmd("2wiki", "dev", 10, tuple(PE.RETRIEVERS), data=export_fixed(g), out=d), cwd=REPO, env=X._env(),
                         stdout=open(d / "stdout.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT)
    sc = scope(g)
    while p.poll() is None:
        time.sleep(20)
        usd = spent(sc)
        n = sum(1 for _ in open(d / "results.jsonl", encoding="utf-8")) if (d / "results.jsonl").exists() else 0
        print("eval %s: %d / 500, spent $%.4f" % (g, n, usd), flush=True)
        if usd > LIMITS[sc] or N.has_402(d):
            p.terminate()
            raise SystemExit("stopped: spent $%.4f (limit $%.2f) or a 402" % (usd, LIMITS[sc]))
    if not N.eval_ok(d):
        raise SystemExit("evaluation %s: errors or a 402; see %s" % (g, d))


def stage_post(sc="v2"):
    import batch_nq as N
    import refine_downstream_paper_eval as PE
    from qcover.refine import guard_eval as G
    if DS != "2wiki":
        raise SystemExit("action_v2.stage_post is the 2wiki dev post (DQ_SETTING=%s)" % DS)
    gs = GROUPS if sc == "v2" else DENSE
    sets = [(10, tuple(PE.RETRIEVERS), G.read_results(eval_dir(g) / "results.jsonl")) for g in gs if N.eval_ok(eval_dir(g))]
    N.stage_post(("2wiki",), root=post_root(sc), sets=sets)


def run():
    for g in GROUPS:
        if g != "V2" and spent() > 3.0:
            print("over $3 before %s: stopped after V2" % g, flush=True)
            break
        print("refine %s" % g, flush=True)
        _sub("refine", g)
        _sub("rebuild", g)
        _sub("judge", g)
        print("spent $%.4f" % spent(), flush=True)
    for g in GROUPS:
        if (rdir(g) / "summary.json").exists():
            stage_eval(g)
            print("eval %s done, spent $%.4f" % (g, spent()), flush=True)
    stage_post()
    print("post done, spent $%.4f" % spent(), flush=True)


def _sub(stage, g):
    """A stage in its own process (the refine patches runner.build_deeprefine)."""
    env = dict(os.environ)
    r = subprocess.run([sys.executable, str(Path(__file__)), stage, g], cwd=REPO, env=env)
    if r.returncode != 0:
        raise SystemExit("stage %s %s failed (rc %d)" % (stage, g, r.returncode))


# ---------------------------------------------------------------- estimate
def estimate():
    import batch_full as BF
    import defect_full as DF
    from qcover.generate.prompts import load_prompt
    rd = DF.fd_rdir()
    recs = _jsonl(rd / "queries.jsonl")
    calls = sum(r["llm_calls"] for r in recs)
    pin, pout = sum(r["prompt_tokens"] for r in recs), sum(r["completion_tokens"] for r in recs)
    a, b = load_prompt("batch-v1-direct"), load_prompt(VERSION)
    extra_in = ((len(b["system"]) + len(b["user"])) - (len(a["system"]) + len(a["user"]))) * calls / 3.5
    refine = BF.cost_of([(rd / "llm_attempts.jsonl", "QCOVER_REFINE")])
    oldf = BF.cost_of([(rd / "attempts.jsonl", "QCOVER_JUDGE")])
    n_old = sum(1 for _ in open(rd / "attempts.jsonl", encoding="utf-8"))
    rin, rout = 0.14, 0.42
    v2_refine = refine + (extra_in * rin + 0.25 * pout * rout) / 1e6          # longer prompt, outputs +25% (passage ids, split facts)
    fix_rel = sum(1 for r in recs for e in r["edits"] if e.get("op") == "fix_relation")
    v2_old = oldf / max(n_old, 1) * max(fix_rel * 2, 300)                    # replaces only: about twice (F)-defect's fix_relation
    ev = 0.034 * 2                                                           # cheap_dev: dev@10 eval + post per KG
    out = dict(fd_refine=refine, fd_old_fact=oldf, fd_calls=calls, fd_prompt_tokens=pin, fd_completion_tokens=pout, extra_prompt_tokens=extra_in,
               v2_refine=v2_refine, v2_old_fact=v2_old, v2m_refine_upper=v2_refine, v2m_old_fact=oldf, edit_judge=0.02 * 2, eval_post=ev * 2)
    out["total_v2"] = v2_refine + v2_old + 0.02 + ev
    out["total_both_upper"] = out["total_v2"] + v2_refine + oldf + 0.02 + ev
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- report
def run_records(g):
    """A failure_dev.runs()-like entry for a V2 / DENSE group (its items; the questions' answers for the trace's pointer)."""
    import pickle
    its = items(g)
    if g in DENSE:
        import weak_full as WF
        answers = {r["qid"]: r["answer"] for rr in WF.dense_rows().values() for r in rr}
    else:
        import defect_q as DQ
        answers = {r["qid"]: r["answer"] for r in _jsonl(DQ.base() / "Fd" / "questions.jsonl")}
    recs = sorted(_jsonl(rdir(g) / "queries.jsonl"), key=lambda r: r["index"])
    assert [r["qid"] for r in recs] == [it["key"] for it in its], g
    with open(rdir(g) / "kg_after" / "kg.pkl", "rb") as fh:
        kg = pickle.load(fh)
    return dict(rdir=rdir(g), items=its, answers=answers, has_questions=True, recs=recs,
                edits=[dict(e, batch=r["qid"], order=(r["index"], k)) for r in recs for k, e in enumerate(r["edits"])],
                passages={it["key"]: {t for t, _x in it["passages"]} for it in its},
                bq={it["key"]: [(q, answers.get(qid, "")) for qid, q in zip(it["qids"], it["questions"])] for it in its}, kg=kg)


INS_COLS = ("added", "noop_synonym", "skipped_existing_pair", "merge", "replace", "noop")
REP_REJECT = ("old_not_wrong", "bad_evidence", "old_not_in_input")


def edit_table(edits):
    """Counts of a V2 group's edits: proposed / accepted, insert outcomes and rejections, replace outcomes and rejections."""
    c = Counter()
    for e in edits:
        op = e.get("op")
        c["proposed"] += 1
        if e["status"] == "ok":
            c["accepted"] += 1
            c["%s:%s" % (op, e.get("outcome"))] += 1
        else:
            c["%s!%s" % (op if op in ("insert", "replace") else "other", e["status"])] += 1
    return c


def descriptive(o):
    w = str(o).split()
    return len(w) > 4 or (bool(w) and w[0].lower() in ("a", "an", "the"))


def added_objects(edits):
    """Objects of the edges an accepted edit added (insert added; replace replaced)."""
    return [e["triple"][2] for e in edits if e["status"] == "ok" and ("added" in (e.get("write_outcomes") or []))]


def run_report():
    import chain_check_v2 as V
    import batch_nq as N
    import cheap_dev as CD
    import flip_dev as FL
    import pooled as P
    import refine_downstream_paper_eval as PE
    from qcover.generate import text_grounded as T
    from qcover.io import data as qdata
    from qcover.refine import guard_eval as G
    rng = np.random.default_rng(SEED)
    RTS = list(PE.RETRIEVERS)
    RL = {rt: PE.LABEL[rt].replace("（补充）", "") for rt in RTS}
    qs = FD.dev_questions()
    byid = {q["_id"]: q for q in qs}
    data = qdata.load_retrieval_data("2wiki", verify=False)
    kg0 = data["KG"]
    text = data["text_dict"]
    by_title = C.title_ids(text)
    ptitle = {k: T.title(v) for k, v in text.items()}
    by_norm = {}
    for k, v in ptitle.items():
        by_norm.setdefault(C.norm(v), k)
    idx0 = V.Index2(kg0)
    L = ["# action space 第二版（batch-v3-direct）：2wiki dev 对照", "",
         "代码：`experiments/action_v2.py`（写入规则在 `qcover.refine.batch`，prompt `resources/prompts/batch-v3-direct.yaml`）。只列数字，不作结论。"
         "refine 跑全图（1007 批），评测只在 dev 500；输入与 (F)-缺陷 全量相同（同批次、同缺陷题、只给问题文本、同改动上限），只换 action space 与 prompt。", ""]
    # ------------------------------------------------ I
    dc = date_census(kg0, qs)
    L += ["## 一、离线统计（original KG）", "", "宾语能解析成日期的实体间边 %d 条，%d 个不同取值。出现次数前 30：" % (dc["n_edges"], dc["n_values"]), "",
          "| 取值 | 边数 |", "|---|---|"] + ["| %s | %d |" % kv for kv in dc["top"]]
    L += ["", "异常高频（同一完整日期被 ≥ %d 个不同主语共用）：%s；涉及 %d 条边、%d 个主语实体。" % (
        SUSPECT_MIN_SUBJECTS, "、".join("%s（%d 个主语）" % x for x in dc["suspects"]) or "无", dc["suspect_edges"], dc["suspect_subjects"]), "",
          "dev 500 的日期类 evidence 事实（%s）共 %d 条；主语带有这类日期边（关系名含该 evidence 关系的关键词）的 %d 条，涉及 %d 道题：%s。" % (
              " / ".join(DATE_RELS), dc["date_facts"], len(dc["facts"]), len(dc["qids"]),
              "，".join("%s %d" % kv for kv in sorted(Counter(byid[i]["type"] for i in dc["qids"]).items())) or "—"), ""]
    have = [g for g in GROUPS if (rdir(g) / "summary.json").exists()]
    if not have:
        return L + ["refine 未完成。"]
    R = FD.runs()
    RR = {"Fd": R["(F)-缺陷"]}
    for g in have:
        RR[g] = run_records(g)
    labs = have + ["Fd"]
    # ------------------------------------------------ 1. edits
    L += ["## 四、结果", "", "### 1. 改动统计", ""]
    L += ["| 组 | 提出 | 被接受 | insert：新增边 | 同义无变化 | skipped_existing_pair | 关系合并 | 关系替换（old_fact） | 其他无变化 | insert 证据不符 | insert 其他被拒 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    tabs = {g: edit_table(RR[g]["edits"]) for g in have}
    for g in have:
        c = tabs[g]
        oth = sum(v for k, v in c.items() if k.startswith("insert!") and k != "insert!bad_evidence")
        L.append("| %s | %d | %d | %d | %d | %d | %d | %d | %d | %d | %d |" % (GLAB[g], c["proposed"], c["accepted"], c["insert:added"], c["insert:noop_synonym"],
                                                                         c["insert:skipped_existing_pair"], c["insert:merge"], c["insert:replace"], c["insert:noop"],
                                                                         c["insert!bad_evidence"], oth))
    fdc = Counter((e.get("op"), e["status"], FD.edit_effect(e) if e["status"] == "ok" else None) for e in RR["Fd"]["edits"])
    L.append("| (F)-缺陷 | %d | %d | %d | — | — | %d | %d | %d | %d | %d |" % (
        len(RR["Fd"]["edits"]), sum(v for k, v in fdc.items() if k[1] == "ok"), sum(v for k, v in fdc.items() if k[1] == "ok" and k[2] == "added"),
        sum(v for k, v in fdc.items() if k[1] == "ok" and k[2] == "merge"), sum(v for k, v in fdc.items() if k[1] == "ok" and k[2] == "replace"),
        sum(v for k, v in fdc.items() if k[1] == "ok" and k[2] == "noop"), sum(v for k, v in fdc.items() if k[1] == "bad_evidence" and k[0] == "insert"),
        sum(v for k, v in fdc.items() if k[1] not in ("ok", "bad_evidence") and k[0] == "insert")))
    L += ["", "(F)-缺陷 的操作是 insert / fix_relation（旧 action space）：其 insert 落在已有边上时按 old_fact 合并或替换关系名；fix_relation %d 条（被接受 %d、端点被改 %d、证据不符 %d）。" % (
        sum(v for k, v in fdc.items() if k[0] == "fix_relation"), sum(v for k, v in fdc.items() if k[0] == "fix_relation" and k[1] == "ok"),
        sum(v for k, v in fdc.items() if k[0] == "fix_relation" and k[1] == "endpoints_changed"),
        sum(v for k, v in fdc.items() if k[0] == "fix_relation" and k[1] == "bad_evidence")), "",
          "| 组 | replace 提出 | 被接受 | 其中：删旧写新 | 其中：新事实已在（只删旧） | old_not_wrong | 证据不符 | 旧三元组不在输入中 | 其他（各状态） |", "|---|---|---|---|---|---|---|---|---|"]
    for g in have:
        c = tabs[g]
        rp = [e for e in RR[g]["edits"] if e.get("op") == "replace"]
        oth = Counter(e["status"] for e in rp if e["status"] not in ("ok",) + REP_REJECT)
        L.append("| %s | %d | %d | %d | %d | %d | %d | %d | %s |" % (GLAB[g], len(rp), sum(1 for e in rp if e["status"] == "ok"), c["replace:replaced"],
                                                                 c["replace:replaced_existing"], c["replace!old_not_wrong"], c["replace!bad_evidence"],
                                                                 c["replace!old_not_in_input"], "，".join("%s %d" % kv for kv in oth.most_common()) or "0"))
    vd = {g: Counter(e.get("old_verdict") for e in RR[g]["edits"] if e.get("op") == "replace" and e.get("old_verdict")) for g in have}
    L += ["", "replace 的 old_fact 判定结果（判定过的）：%s。规则沿用现有 old_fact：判定不是 correct 即视为旧三元组有误。" % "；".join(
        "%s %s" % (GLAB[g], "，".join("%s %d" % kv for kv in vd[g].most_common())) for g in have),
          "其他状态：bad_op / bad_triple / bad_qid（格式）、no_shared_end（新三元组不保留旧端点）、new_pair_exists（新实体对已有不同关系的边）、old_missing（旧边已不在）、"
          "delete_failed（删除后旧边仍在）、over_limit（超过改动上限）。依据段落 id 只记录、不作拒绝条件；有效段落 id（P1…Pn）占比：%s。" % "；".join(
              "%s %s" % (GLAB[g], FD.pct(sum(1 for e in RR[g]["edits"] if _valid_pid(e.get("passage"), RR[g], e)), len(RR[g]["edits"]))) for g in have), ""]
    # ------------------------------------------------ 2. replace quality
    L += ["### 2. replace 的质量", ""]
    for g in have:
        p = OUT / g / "edit_judge.jsonl"
        rows = _jsonl(p) if p.exists() and p.stat().st_size else []
        v = N.verdicts(rows)
        L.append("- %s：随机 %d 条被接受的 replace（种子 %d）用 edit-v1-nq 判定新三元组：correct %d、incorrect %d、unknown %d；精度 %s。" % (
            GLAB[g], v["n"], SEED, v["correct"], v["incorrect"], v["unknown"], "%.1f%%" % (100 * v["precision"]) if v["precision"] is not None else "—"))
    sus_names = {C.norm(n) for n, _k in dc["suspects"]}
    for g in have:
        acc = [e for e in RR[g]["edits"] if e.get("op") == "replace" and e["status"] == "ok"]
        hit = [e for e in acc if C.norm(e["old"][2]) in sus_names]
        left = sum(1 for u, v in RR[g]["kg"].edges() if v in dc["suspect_nodes"])
        L.append("- %s：被接受的 replace 中旧三元组宾语为高频错误日期的 %d 条；refine 后 KG 中仍指向这些日期节点的边 %d 条（original %d）。" % (
            GLAB[g], len(hit), left, dc["suspect_edges"]))
    L += ["", "被接受与被拒的 replace 各随机 20 条见 `examples_dev.md`。", ""]
    # ------------------------------------------------ 3. evidence
    facts = {}
    for q in qs:
        for ev in q["evidences"]:
            k = (C.norm(ev[0]), ev[1].strip().lower(), C.norm(ev[2]))
            facts.setdefault(k, dict(ev=list(ev), qid=q["_id"], passage=FD.ev_passage(ev, [t for t, _n in q["supporting_facts"]], by_title, by_norm)))
    f0 = {k: FD.ev_state(V.evidence2(idx0, f["ev"])) for k, f in facts.items()}
    miss0 = [k for k in facts if f0[k] != "exists"]
    IX = {g: V.Index2(RR[g]["kg"]) for g in labs}
    L += ["### 3. 证据层面", "", "dev 原本缺失（含关系不对）的 evidence 事实 %d 条（去重后共 %d 条）。" % (len(miss0), len(facts)), "",
          "| 组 | 补回 | 原本存在、refine 后不存在 | %s | 合计仍缺 |" % " | ".join(FD.TLAB[c] for c in FD.TRACE), "|---|---|---|%s---|" % ("---|" * len(FD.TRACE))]
    traces = {}
    for g in labs:
        Rr = RR[g]
        p2b = {}
        for b, ps in Rr["passages"].items():
            for t in ps:
                p2b.setdefault(t, set()).add(b)
        ei = FD.EditIndex(Rr["edits"])
        tr, newly, fixed = {}, 0, 0
        for k, f in facts.items():
            s1 = FD.ev_state(V.evidence2(IX[g], f["ev"]))
            if s1 == "exists":
                fixed += f0[k] != "exists"
                continue
            if f0[k] == "exists":
                newly += 1
                continue
            bs = p2b.get(f["passage"], set()) if f["passage"] else set()
            tr[k] = FD.trace(f["ev"], f["passage"], bs, Rr["bq"], ei.candidates(f["ev"][0]), True)
        traces[g] = tr
        c = Counter(v[0] for v in tr.values())
        L.append("| %s | %d | %d | %s | %d |" % (GLAB[g], fixed, newly, " | ".join(FD.pct(c[x], len(tr)) for x in FD.TRACE), len(tr)))
    L += ["", "a–e 规则同 `failure_dev`（走得最远的一步）。d 的子类（第一条相关被拒改动的状态；V2 组的写入时拒绝也在内）与 d-其他：", "",
          "| 组 | d 子类 |", "|---|---|"]
    for g in labs:
        sub = Counter()
        for k, (c, det) in traces[g].items():
            if c != "d":
                continue
            if det["sub"] == "其他" and det.get("edits"):
                outs = Counter(e.get("outcome") or FD.edit_effect(e) for e in det["edits"])
                sub["已接受但未写入（%s）" % "，".join("%s %d" % kv for kv in outs.most_common())] += 1
            else:
                st = det["edits"][0]["status"] if det.get("edits") else "?"
                sub["%s（%s）" % (det["sub"], st)] += 1
        L.append("| %s | %s |" % (GLAB[g], "；".join("%s %d" % kv for kv in sub.most_common()) or "—"))
    # rows
    cx = P.ctx()
    cx.fix.update(N.n1_fixes(OUT))
    cx.jd.update(N.n1_judged(OUT))
    rows, _sk = P.kg_rows("2wiki", cx, ("dev",), FD.TOPN)
    rows["Fd"] = rows["(F)-缺陷"]
    right = cx.right(FD.TOPN)
    evald = [g for g in have if N.eval_ok(eval_dir(g))]
    for g in evald:
        rows[g] = cx.corr(G.read_results(eval_dir(g) / "results.jsonl"), "action_v2 %s dev@10" % g)
    st0 = {q["_id"]: FD.q_state(q, idx0)[1] for q in qs}
    evp = {q["_id"]: list(dict.fromkeys(p for p in (FD.ev_passage(ev, [t for t, _n in q["supporting_facts"]], by_title, by_norm) for ev in q["evidences"]) if p))
           for q in qs}
    ents = {q["_id"]: {x for ev in q["evidences"] for x in (ev[0], ev[2])} for q in qs}
    m0 = FL.edge_maps(kg0)
    elabs = evald + ["Fd"]
    res = {}
    for g in elabs:
        kg1 = RR[g]["kg"]
        st1 = {q["_id"]: FD.q_state(q, IX[g])[1] for q in qs}
        E = {qid: [FL.ev_pairs(a, b) for a, b in zip(st0[qid], st1[qid])] for qid in byid}
        res[g] = FL.pair_records(byid, RTS, right, rows["original"], rows[g], kg0, m0, kg1, FL.edge_maps(kg1), E, ents, evp, ptitle)
    L += ["", "top-k 中的证据数（均值；前 = original，后 = 该组；证据节点对取 original 与该组 KG 的并集，同 flip_dev）：", "",
          "| 组 | 三元组检索器 对数 | 证据三元组 前 | 后 | 段落检索器 对数 | 证据段落 前 | 后 |", "|---|---|---|---|---|---|---|"]
    for g in elabs:
        tv = [v for (qid, r), v in res[g].items() if r in FL.TRIPLE_RT]
        pv = [v for (qid, r), v in res[g].items() if r not in FL.TRIPLE_RT]
        L.append("| %s | %d | %.3f | %.3f | %d | %.3f | %.3f |" % (GLAB[g], len(tv), np.mean([sum(v["eb"]) for v in tv]), np.mean([sum(v["ea"]) for v in tv]),
                                                                len(pv), np.mean([sum(v["eb"]) for v in pv]), np.mean([sum(v["ea"]) for v in pv])))
    # ------------------------------------------------ 4. questions
    L += ["", "### 4. 题目层面（dev 500，相对 original）", "", "| 组 | 检索器 | 对数 | 对→对 | 错→对 | 对→错 | 错→错 | 净值 |", "|---|---|---|---|---|---|---|---|"]
    for g in elabs:
        for rt in RTS + ["全部"]:
            c = Counter(v["tr"] for (qid, r), v in res[g].items() if rt == "全部" or r == rt)
            L.append("| %s | %s | %d | %d | %d | %d | %d | %+d |" % (GLAB[g], RL.get(rt, rt), sum(c.values()), c["对→对"], c["错→对"], c["对→错"], c["错→错"], c["错→对"] - c["对→错"]))
    for t in ("对→错", "错→对"):
        L += ["", "| 组 | %s 对数 | %s |" % (t, " | ".join(FL.CLAB[t][c] for c in FL.CLS)), "|---|---|%s" % ("---|" * len(FL.CLS))]
        for g in elabs:
            ks = [v for v in res[g].values() if v["tr"] == t]
            c = Counter(v["cls"] for v in ks)
            L.append("| %s | %d | %s |" % (GLAB[g], len(ks), " | ".join(FD.pct(c[x], len(ks)) for x in FL.CLS)))
    sc = {g: P.scores(rows[g], RTS, None)[0] for g in ["original"] + elabs}
    L += ["", "五检索器逐题合并 ΔF1（百分点；10000 次配对 bootstrap，种子 %d）：" % SEED, "", "| 组 | 题数 | ΔF1 | 95%% 区间 | %s |" % " | ".join(RL[r] for r in RTS),
          "|---|---|---|---|%s" % ("---|" * len(RTS))]
    for g in elabs:
        c = P.compare(sc[g], sc["original"], "f1", RTS)
        L.append("| %s | %d | %+.2f | [%+.2f, %+.2f] | %s |" % (GLAB[g], c["n"], c["mean"], c["lo"], c["hi"], " | ".join("%+.2f" % x for x in c["per"])))
    # ------------------------------------------------ 5. atomic objects
    L += ["", "### 5. 新增边的宾语", "", "判定：宾语超过 4 个词，或以 a / an / the 开头，记为描述性短语；另列 3 个词及以上的占比。新增边 = 被接受改动中写入结果为「新增边」的（V2 组含 replace 写入的新边）。", "",
          "| 组 | 新增边 | 描述性短语 | 其中超过 4 个词 | 以 a / an / the 开头 | 3 个词及以上 |", "|---|---|---|---|---|---|"]
    for g in labs:
        objs = added_objects(RR[g]["edits"])
        n = len(objs)
        L.append("| %s | %d | %s | %d | %d | %s |" % (GLAB[g], n, FD.pct(sum(descriptive(o) for o in objs), n), sum(len(str(o).split()) > 4 for o in objs),
                                                    sum(bool(str(o).split()) and str(o).split()[0].lower() in ("a", "an", "the") for o in objs),
                                                    FD.pct(sum(len(str(o).split()) >= 3 for o in objs), n)))
    # ------------------------------------------------ 6. cost
    L += ["", "### 6. 费用", "", "| 组 | refine | old_fact 判定 | edit-v1-nq | 评测 dev@10 |", "|---|---|---|---|---|"]
    import batch_full as BF
    for g in have:
        rd = rdir(g)
        L.append("| %s | $%.4f | $%.4f | $%.4f | $%.4f |" % (GLAB[g], BF.cost_of([(rd / "llm_attempts.jsonl", "QCOVER_REFINE")]), BF.cost_of([(rd / "attempts.jsonl", "QCOVER_JUDGE")]),
                                                         BF.cost_of([(OUT / g / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]) if (OUT / g / "edit_judge" / "attempts.jsonl").exists() else 0.0,
                                                         BF.cost_of([(eval_dir(g) / "attempts.jsonl", PE.READER_ENV)]) if (eval_dir(g) / "attempts.jsonl").exists() else 0.0))
    import refine_downstream_paper_eval as PE2  # noqa: F401
    post = BF.cost_of([(p, PE.READER_ENV) for p in OUT.glob("post10/reader_fix*/attempts.jsonl")] + [(p, "QCOVER_JUDGE") for p in OUT.glob("post10/equiv*/attempts.jsonl")])
    L += ["", "读者修正 + equiv-v1：$%.4f。合计（`runs/action_v2` 下全部调用，守卫上限 $%.2f）：**$%.4f**。" % (post, LIMIT_USD, spent()), ""]
    for g in have:
        a = OUT / g / "alignment.json"
        if a.exists():
            x = json.loads(a.read_text(encoding="utf-8"))
            L.append("- %s 向量对齐校验：edge_list %d、向量行 %d、faiss %d、KG 关系边 %d，edge_list 与 KG 一致 %s；新增 / 改动边 %d 条，与编码器重算向量的最大绝对差 %.2e；%s。" % (
                GLAB[g], x["edge_list"], x["rows"], x["faiss"], x["kg_relation_edges"], x["list_equals_kg"], x["changed"], x["max_abs_diff"], "通过" if x["ok"] else "未通过"))
    E = examples(have, RR, rng)
    return L, E


def _valid_pid(pid, Rr, e):
    s = str(pid or "").strip().upper()
    if not (s.startswith("P") and s[1:].isdigit()):
        return False
    n = len(Rr["passages"].get(e["batch"], ()))
    return 1 <= int(s[1:]) <= n


def examples(have, RR, rng):
    E = ["# action space 第二版：replace 人工核对材料（2wiki）", "", "各组被接受与被拒的 replace 各随机 20 条（种子 %d）：旧 → 新、依据段落 id、证据句、old_fact 判定。" % SEED, ""]
    for g in have:
        rp = [e for e in RR[g]["edits"] if e.get("op") == "replace"]
        for lab, sel in (("被接受", [e for e in rp if e["status"] == "ok"]), ("被拒", [e for e in rp if e["status"] != "ok"])):
            pick = sorted(rng.choice(len(sel), size=min(20, len(sel)), replace=False).tolist()) if sel else []
            E += ["## %s · %s（共 %d 条）" % (GLAB[g], lab, len(sel)), ""]
            for n, j in enumerate(pick, 1):
                e = sel[j]
                E += ["%d. %s：(%s) → (%s)" % (n, e["batch"], " | ".join(e.get("old") or ["—"]), " | ".join(e.get("triple") or ["—"])),
                      "   - 状态：%s%s；old_fact：%s；段落：%s" % (e["status"], "（%s）" % e.get("outcome") if e.get("outcome") else "", e.get("old_verdict") or "—", e.get("passage") or "—"),
                      "   - 证据：%s" % FD._esc(e.get("evidence"))[:300]]
            E.append("")
    return E


def report():
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with C.NetGuard() as g:
        out = run_report()
    L, E = out if isinstance(out, tuple) else (out, None)
    L += ["", "## 运行", "", "生成本报告时的联网连接尝试：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "dev.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    if E:
        (REP / "examples_dev.md").write_text("\n".join(E) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    os.environ["DQ_SETTING"] = DS                         # defect_q's setting (read when it is imported): 2wiki, or hotpotqa
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    g = sys.argv[2] if len(sys.argv) > 2 else None
    if cmd == "estimate":
        estimate()
    elif cmd == "refine":
        stage_refine(g)
    elif cmd == "rebuild":
        print(json.dumps(stage_rebuild(g)))
    elif cmd == "judge":
        stage_judge(g)
    elif cmd == "run":
        run()
    elif cmd == "report":
        report()
    else:
        raise SystemExit("usage: action_v2.py estimate | run | report")




if __name__ == "__main__":
    main()
