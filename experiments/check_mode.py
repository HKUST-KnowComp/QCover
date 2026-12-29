"""Check mode (qcover.refine.check) against DeepRefine's default refine (V0), no new DeepRefine code.

    PYTHONPATH=src:third_party python experiments/check_mode.py run       # everything, resumable
    PYTHONPATH=src:third_party python experiments/check_mode.py status    # progress (also progress.txt)
    PYTHONPATH=src:third_party python experiments/check_mode.py report

Variants, each from its own copy of the original KG, items written in a fixed order:
  V0  DeepRefine as before (text_1000 / text_all, reused)
  V1  check mode, region question + region triples (hub triples included) + region passages
  V2  the same without the question
  V3  passage by passage: one passage + the triples extracted from it (check-v1)
Region passages: the source passages of every region triple, the anchor title's first,
then by how many region triples they state; at most 6 passages / 1500 words (dropped
passages counted). Groups: 1000 = the 844 regions of text_1000 (V3: the passages they
use); all = V1 the 3136 regions of text_all, V2 all 3726 regions, V3 all 6119 passages.

Smoke check first: V1 and V2 of the 1000 group on their first 20 regions; parse failures
> 10% or evidence failures > 30% of the edits stop the run (smoke.json), otherwise the
full runs follow. Evaluation of the six new KGs: text_all questions (3136; the 1000
group also on its own 844 / the other 2292), passage questions (753), benchmark 1000,
ext_1447 (Subgraph, ToG, HippoRAG2), guard_eval (3726, Subgraph + HippoRAG2; equiv-v1,
flip-v1). Edit precision (edit-v1): every delete and replace, 50 inserts. Review sheets:
30 edits of V1 and of V2 (1000 group).
Report: reports/check_mode/report.md; progress: runs/refine/check_mode/progress.txt.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import cross_eval as C  # noqa: E402
import ext_eval as X  # noqa: E402
import refine_downstream_paper_eval as PE  # noqa: E402
import text_full as TF  # noqa: E402
import text_full_analysis as A  # noqa: E402
import text_grounded_generate as TG  # noqa: E402

ROOT = REPO / "runs" / "refine" / "check_mode"
REP = config.reports_dir() / "check_mode"
GROUPS = ("1000", "all")
VARIANTS = ("V1", "V2", "V3")
NEW = ["cm_%s_%s" % (v.lower(), g) for g in GROUPS for v in VARIANTS]
NODEL = [kg + "_nodel" for kg in NEW]        # NEW replayed from kg_before with its insert edits only
EVAL_KGS = NEW + NODEL
V0 = {"1000": "text_1000", "all": "text_all"}
RT3 = ["SubgraphRetriever", "TogV3Retriever", "HippoRAG2Retriever"]
GUARD_RT = ("SubgraphRetriever", "HippoRAG2Retriever")
EVAL_SETS = ("text_all", "passage", "bench", "ext", "guard")
EVAL_PRIORITY = ("bench", "ext", "text_all", "passage", "guard")     # which evaluation of a refined KG starts first
SET_LABEL = {"text_all": "text_all 3136", "passage": "passage 753", "bench": "bench 1000", "ext": "ext_1447",
             "guard": "护栏 3726"}
REFINE_WORKERS = 8
MAX_REFINES, MAX_EVALS, MAX_PROCS = 3, 4, 5
SMOKE_N, SMOKE_PARSE, SMOKE_EVIDENCE = 20, 0.10, 0.30
CHECKPOINT_EVERY = 200
WINDOW, BAD_SHARE, BAD_MIN = 300, 0.05, 5
NO_QUESTION = "(no question: the editor checked the triples against the passages)"


def _jsonl(p):
    return A._jsonl(p)


def _env():
    return dict(os.environ, PYTHONPATH=os.pathsep.join(str(REPO / p) for p in ("src", "third_party")),
                PYTHONUNBUFFERED="1", PYTHONHASHSEED="0")


def variant(kg):
    """cm_v1_1000 -> ("V1", "1000"); cm_v1_1000_nodel -> ("V1-nodel", "1000"); text_1000 -> ("V0", "1000")."""
    if kg in V0.values():
        return "V0", next(g for g, k in V0.items() if k == kg)
    parts = kg.split("_")
    return parts[1].upper() + ("-nodel" if parts[-1] == "nodel" else ""), parts[2]


def kg_of(v, g):
    if v == "V0":
        return V0[g]
    base, _, tail = v.partition("-")
    return "cm_%s_%s%s" % (base.lower(), g, "_nodel" if tail == "nodel" else "")


def nodel_keep(w, rec):
    """Only the writes of insert edits (a replace's delete and insert both go, as do deletes)."""
    return rec["edits"][w["edit"]]["op"] == "insert"


def nodel_one(kg):
    """kg (a NEW variant) replayed from its kg_before in order with its insert edits only."""
    from qcover.refine.replay import replay_writes
    from qcover.retrievers.encoders import cached_sentence_encoder
    out = ROOT / (kg + "_nodel")
    if (out / "summary.json").exists():
        return
    s = replay_writes(ROOT / kg, out, cached_sentence_encoder(), keep=nodel_keep)
    print(kg, json.dumps({k: s[k] for k in ("writes", "outcomes", "changes")}))


def run_dir(kg):
    return ROOT / kg if kg.startswith("cm_") else (TF.REFINE_ROOT / kg)


def export_dir(kg):
    return run_dir(kg) / "export"


# ---------------------------------------------------------------- items
def build_items():
    """Every variant's items, written to ROOT/items_<kg>.json (edges as node-key pairs)."""
    from qcover.generate import text_grounded as T
    from qcover.io import data as qdata
    from qcover.refine.check import select_passages
    from qcover.refine.passages import TripleSources
    data = qdata.load_retrieval_data("2wiki")
    sources = TripleSources(data)
    edge_list = data["edge_list"]
    regions = {r["region"]: r for r in _jsonl(T.V2 / "regions.jsonl")}
    mains = T.main_questions()
    text_q = {q["region"]: q for q in _jsonl(TF.RUN / "queries_text_all.jsonl")}
    r1000 = sorted(q["region"] for q in _jsonl(TF.RUN / "queries_text_1000.jsonl"))
    r_text = sorted(text_q)
    r_all = sorted(mains)
    by_passage = {}
    for e, ss in enumerate(sources.sources):
        for t in ss:
            by_passage.setdefault(t, []).append(e)

    def region_item(r, with_q):
        reg = regions[r]
        idx = [t["edge_list_idx"] for t in reg["triples"] + reg["hub_triples"]]
        weight = Counter(t for e in idx for t in sources.sources[e])
        cands = [(t, x, weight[t]) for t, x in sources.passages_for_edges(idx)]
        chosen, dropped, cut = select_passages(cands, [mains[r]["anchors"][0]])
        return dict(key="r%d" % r, question=text_q[r]["query"] if with_q else None,
                    edges=[list(edge_list[e]) for e in idx], passages=[list(p) for p in chosen],
                    meta=dict(region=r, qid="tf-r%d" % r, candidates=len(cands), dropped=dropped, cut=cut))

    def passage_item(t):
        return dict(key="p:%s" % t, question=None, edges=[list(edge_list[e]) for e in by_passage.get(t, [])],
                    passages=[[t, data["text_dict"][t]]], meta=dict(passage=t))

    def passage_order(items, rest=()):
        seen = []
        for it in items:
            for t, _x in it["passages"]:
                if t not in seen:
                    seen.append(t)
        return seen + [t for t in rest if t not in set(seen)]
    out = {}
    out["cm_v1_1000"] = [region_item(r, True) for r in r1000]
    out["cm_v2_1000"] = [region_item(r, False) for r in r1000]
    out["cm_v3_1000"] = [passage_item(t) for t in passage_order(out["cm_v2_1000"])]
    out["cm_v1_all"] = [region_item(r, True) for r in r_text]
    out["cm_v2_all"] = [region_item(r, False) for r in r_all]
    out["cm_v3_all"] = [passage_item(t) for t in passage_order(out["cm_v2_all"], list(data["text_dict"]))]
    ROOT.mkdir(parents=True, exist_ok=True)
    for kg, items in out.items():
        (ROOT / ("items_%s.json" % kg)).write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    counts = {k: len(v) for k, v in out.items()}
    (ROOT / "items_counts.json").write_text(json.dumps(counts), encoding="utf-8")
    return counts


def item_counts():
    p = ROOT / "items_counts.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def items_of(kg):
    items = json.loads((ROOT / ("items_%s.json" % kg)).read_text(encoding="utf-8"))
    for it in items:
        it["edges"] = [tuple(e) for e in it["edges"]]
        it["passages"] = [tuple(p) for p in it["passages"]]
    return items


# ---------------------------------------------------------------- refine (own process)
def refine_client(out_dir):
    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient
    from qcover.refine.llm import openai_transport, refine_endpoint
    model, base_url, api_key, extra = refine_endpoint("QCOVER_REFINE")
    out_dir.mkdir(parents=True, exist_ok=True)
    att = open(out_dir / "llm_attempts.jsonl", "a", encoding="utf-8")
    client = LLMClient(None if config.env("QCOVER_OFFLINE") else openai_transport(base_url, api_key), CallCache(), att)
    return client, model, extra, att


def refine_one(kg, stop_after=None):
    from qcover.refine.check import CheckRun
    from qcover.refine.runner import refine_settings
    from qcover.retrievers.encoders import cached_sentence_encoder
    d = ROOT / kg
    if (d / "summary.json").exists():
        return
    client, model, extra, att = refine_client(d)
    run = CheckRun(kg, items_of(kg), client, model, extra, root=ROOT,
                   settings=refine_settings(checkpoint_every=CHECKPOINT_EVERY), workers=REFINE_WORKERS)
    t0 = time.time()
    run.start(cached_sentence_encoder(), None, dataset="2wiki", run_info=dict(refine_model=model, refine_extra_body=extra,
                                                                             variant=kg))
    if run.refine_all(stop_after=stop_after):
        s = run.finish(export=True)
        s.update(seconds_wall=round(time.time() - t0, 1), refine_model=model)
        (d / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    att.close()


def smoke_stats(kg, n=SMOKE_N):
    recs = _jsonl(ROOT / kg / "queries.jsonl")[:n]
    edits = [e for r in recs for e in r["edits"]]
    st = Counter(e["status"] for e in edits)
    return dict(regions=len(recs), parse_fail=sum(1 for r in recs if r["parse_status"] != "ok"),
                parse_fail_rate=sum(1 for r in recs if r["parse_status"] != "ok") / max(len(recs), 1),
                edits=len(edits), status=dict(st), evidence_fail_rate=st["bad_evidence"] / max(len(edits), 1),
                ops=dict(Counter(e["op"] for e in edits)), ops_ok=dict(Counter(e["op"] for e in edits if e["status"] == "ok")),
                effective=dict(Counter(e["op"] for e in edits if e.get("effective"))))


def refined(kg):
    return (run_dir(kg) / "summary.json").exists() and (export_dir(kg) / "export.json").exists()


# ---------------------------------------------------------------- evaluation
def eval_out(s, kg):
    return ROOT / "eval" / s / kg


def base_dir(s, kg):
    """Existing results: original and V0 on every set."""
    if s in ("text_all", "passage"):
        return C.out_dir(s, kg)
    if s == "bench":
        return TF.EVS / kg
    if s == "ext":
        return X.out_dir(kg)
    return TF.GUARD / ("s1_original" if kg == "original" else "s1_tf_" + kg)


def results_dir(s, kg):
    return eval_out(s, kg) if kg.startswith("cm_") else base_dir(s, kg)


def eval_cmd(s, kg):
    rts = GUARD_RT if s == "guard" else RT3
    cmd = [sys.executable, "-m", "qcover.refine.rag_eval", "--data", str(export_dir(kg)), "--out", str(eval_out(s, kg)),
           "--workers", "12" if s == "guard" else "16", "--reader-env", PE.READER_ENV, "--retrievers", ",".join(rts),
           "--resume"]
    q = {"text_all": C.qfile("text_all"), "passage": C.qfile("passage"), "ext": X.ROOT / "questions.jsonl",
         "guard": TF.GUARD_Q}.get(s)
    return cmd + (["--questions", str(q), "--n", "1000000"] if q else ["--n", "1000"])


def eval_done(s, kg):
    return (eval_out(s, kg) / "summary.json").exists()


def recent_bad(dirs):
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    bad = tot = 0
    for d in dirs:
        for line in X.tail_lines(d / "attempts.jsonl") + X.tail_lines(d / "llm_attempts.jsonl"):
            try:
                a = json.loads(line)
                t = datetime.fromisoformat(a["time"])
            except (ValueError, KeyError):
                continue
            if (now - t).total_seconds() > WINDOW or a.get("cached"):
                continue
            tot += 1
            bad += a.get("status") in ("rate_limited", "timeout")
    return bad, tot


# ---------------------------------------------------------------- orchestrator
class Adopted:
    """A refine / evaluation process a previous orchestrator started (still running)."""

    def __init__(self, pid):
        self.pid, self.returncode = pid, None

    def poll(self):
        try:
            state = Path("/proc/%d/stat" % self.pid).read_text().split(")")[-1].split()[0]
        except (FileNotFoundError, IndexError):
            return 0
        return 0 if state == "Z" else None


def running_children():
    """-> ({kg: pid} of refine_one processes, {(set, kg): pid} of evaluations) found in /proc."""
    refines, evals = {}, {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            args = (p / "cmdline").read_bytes().decode("utf-8", "replace").split("\0")
        except OSError:
            continue
        if len(args) > 2 and args[1].endswith("check_mode.py") and "--kg" in args and "--stop-after" not in args:
            kg = args[args.index("--kg") + 1]
            if "refine_one" in args:
                refines[kg] = int(p.name)
            elif "nodel_one" in args:
                refines[kg + "_nodel"] = int(p.name)
        if "qcover.refine.rag_eval" in args and "--out" in args:
            out = Path(args[args.index("--out") + 1])
            if out.parent.parent == ROOT / "eval":
                evals[(out.parent.name, out.name)] = int(p.name)
    return refines, evals


def eval_order(jobs):
    return sorted(jobs, key=lambda j: (EVAL_PRIORITY.index(j[0]), EVAL_KGS.index(j[1])))


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    log = open(ROOT / "run.log", "a", encoding="utf-8")
    t_start = time.time()

    def event(**kw):
        log.write(json.dumps(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), **kw), ensure_ascii=False) + "\n")
        log.flush()

    def state(**kw):
        (ROOT / "state.json").write_text(json.dumps(kw, ensure_ascii=False), encoding="utf-8")
        status()
    state(stage="准备输入")
    if not all((ROOT / ("items_%s.json" % kg)).exists() for kg in NEW):
        # own process: the retrieval data it loads is not kept for the whole run
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "items"], cwd=REPO, env=_env(), check=True,
                       stdout=open(ROOT / "items.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT)
        event(event="items", counts=item_counts())
    # smoke
    if not (ROOT / "smoke.json").exists():
        state(stage="冒烟检查（V1、V2 1000 组前 %d 个区域）" % SMOKE_N)
        ps = {kg: subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "refine_one", "--kg", kg,
                                    "--stop-after", str(SMOKE_N)], cwd=REPO, env=_env(),
                                   stdout=open(ROOT / ("smoke_%s.log" % kg), "a", encoding="utf-8"),
                                   stderr=subprocess.STDOUT) for kg in ("cm_v1_1000", "cm_v2_1000")}
        for p in ps.values():
            p.wait()
        sm = {kg: smoke_stats(kg) for kg in ps}
        ok = all(s["regions"] == SMOKE_N and s["parse_fail_rate"] <= SMOKE_PARSE and s["evidence_fail_rate"] <= SMOKE_EVIDENCE
                 for s in sm.values())
        (ROOT / "smoke.json").write_text(json.dumps(dict(ok=ok, stats=sm), indent=1, ensure_ascii=False), encoding="utf-8")
        event(event="smoke", ok=ok, stats=sm)
        if not ok:
            state(stage="冒烟检查未通过，已停止")
            report()
            return
    elif not json.loads((ROOT / "smoke.json").read_text(encoding="utf-8"))["ok"]:
        state(stage="冒烟检查未通过，已停止")
        return
    rq = [kg for kg in EVAL_KGS if not refined(kg)]      # refines, then the replays without deletes
    eq = eval_order([(s, kg) for kg in EVAL_KGS for s in EVAL_SETS if not eval_done(s, kg)])
    refining, evaluating, began, restarts = {}, {}, {}, Counter()
    ar, ae = running_children()                       # left running by an earlier orchestrator
    for kg, pid in ar.items():
        if kg in rq:
            rq.remove(kg)
            refining[kg], began[kg] = Adopted(pid), time.time()
            event(event="adopt", job="refine " + kg, pid=pid)
    for job, pid in ae.items():
        if job in eq:
            eq.remove(job)
            evaluating[job], began[job] = Adopted(pid), time.time()
            event(event="adopt", job="%s %s" % job, pid=pid)
    throttled = False
    while rq or eq or refining or evaluating:
        for kg, p in list(refining.items()):
            if p.poll() is None:
                continue
            if refined(kg):
                s = json.loads((ROOT / kg / "summary.json").read_text(encoding="utf-8"))
                event(event="refine_done", job=kg, refines_done="%d/%d" % (sum(refined(k) for k in EVAL_KGS), len(EVAL_KGS)),
                      hours=round((time.time() - began[kg]) / 3600, 2), hours_total=round((time.time() - t_start) / 3600, 2),
                      writes_changing_kg=s.get("writes_changing_kg"), changes=s.get("changes"))
            else:
                restarts[kg] += 1
                event(event="exit", job="refine " + kg, returncode=p.returncode, restarts=restarts[kg])
                if restarts[kg] <= 3:
                    rq.insert(0, kg)
            del refining[kg]
        for job, p in list(evaluating.items()):
            if p.poll() is None:
                continue
            s, kg = job
            if eval_done(s, kg):
                sm = json.loads((eval_out(s, kg) / "summary.json").read_text(encoding="utf-8"))
                event(event="eval_done", job="%s %s" % (s, kg),
                      evals_done="%d/%d" % (sum(eval_done(a, b) for b in EVAL_KGS for a in EVAL_SETS),
                                            len(EVAL_KGS) * len(EVAL_SETS)),
                      hours=round((time.time() - began[job]) / 3600, 2), hours_total=round((time.time() - t_start) / 3600, 2),
                      f1={PE.LABEL[rt]: round(100 * sm[rt + "_f1"], 2) for rt in RT3 if sm.get(rt + "_f1") is not None})
            else:
                restarts[job] += 1
                event(event="exit", job="%s %s" % job, returncode=p.returncode, restarts=restarts[job])
                if restarts[job] <= 3:
                    eq = eval_order(eq + [job])
            del evaluating[job]
        bad, tot = recent_bad([ROOT / k for k in refining] + [eval_out(*j) for j in evaluating])
        hold = bad >= BAD_MIN and bad > BAD_SHARE * max(tot, 1)
        if hold != throttled:
            event(event="throttle" if hold else "throttle_off", bad=bad, attempts=tot)
            throttled = hold
        if not hold:
            for kg in list(rq):
                if len(refining) >= MAX_REFINES or len(refining) + len(evaluating) >= MAX_PROCS:
                    break
                nodel = kg.endswith("_nodel")
                if nodel and not refined(kg[:-len("_nodel")]):
                    continue                              # a replay waits for its variant
                rq.remove(kg)
                cmd = ["nodel_one", "--kg", kg[:-len("_nodel")]] if nodel else ["refine_one", "--kg", kg]
                refining[kg] = subprocess.Popen([sys.executable, str(Path(__file__).resolve())] + cmd,
                                                cwd=REPO, env=_env(), stderr=subprocess.STDOUT,
                                                stdout=open(ROOT / ("refine_%s.log" % kg), "a", encoding="utf-8"))
                began[kg] = time.time()
                event(event="refine_start", job=kg)
            for job in list(eq):
                if len(evaluating) >= MAX_EVALS or len(refining) + len(evaluating) >= MAX_PROCS:
                    break
                if not refined(job[1]):
                    continue
                eq.remove(job)
                eval_out(*job).mkdir(parents=True, exist_ok=True)
                evaluating[job] = subprocess.Popen(eval_cmd(*job), cwd=REPO, env=_env(), stderr=subprocess.STDOUT,
                                                   stdout=open(eval_out(*job) / "stdout.log", "a", encoding="utf-8"))
                began[job] = time.time()
                event(event="eval_start", job="%s %s" % job)
        state(stage="refine 与评测", refining=sorted(refining), evaluating=["%s %s" % j for j in evaluating],
              refine_queue=rq, eval_queue=["%s %s" % j for j in eq], throttled=throttled)
        time.sleep(30)
    state(stage="判定与报告")
    post()
    event(event="post_done", hours_total=round((time.time() - t_start) / 3600, 2))
    report()
    state(stage="完成")
    event(event="all_done", hours_total=round((time.time() - t_start) / 3600, 2))


# ---------------------------------------------------------------- judgements
def edit_items(kg):
    """V1-V3: every effective delete / replace, 50 effective inserts (seed); V0: every
    deleted / replaced write, 50 added inserts. -> (items, candidates per op)."""
    import pickle
    from qcover.refine import edit_judge as E
    rng = np.random.default_rng(config.seed())
    recs = _jsonl(run_dir(kg) / "queries.jsonl")
    if kg.startswith("cm_"):
        items = {it["key"]: it for it in items_of(kg)}
        cand = [(r, k, e) for r in recs for k, e in enumerate(r["edits"]) if e.get("effective")]
        mk = lambda r, k, e: dict(  # noqa: E731
            key="%s|%s|%d" % (kg, r["qid"], k), kg=kg, qid=r["qid"], op=e["op"], question=r["query"] or NO_QUESTION,
            edit=e["description"].replace("Replace the fact", "Replace a fact: delete").replace(") by (", ") and insert (")
            if e["op"] == "replace" else e["description"], evidence=e["evidence"],
            passages=[t for _tid, t in items[r["qid"]]["passages"]])
        op = lambda e: e["op"]  # noqa: E731
    else:
        chunk = {q["qid"]: q["original_chunk"] for q in _jsonl(TF.RUN / ("queries_%s.jsonl" % kg))}
        with open(run_dir(kg) / "kg_before" / "kg.pkl", "rb") as fh:
            kg0 = pickle.load(fh)
        cand = [(r, k, w) for r in recs for k, w in enumerate(r["writes"]) if w.get("outcome") in ("added", "deleted", "replaced")]
        mk = lambda r, k, w: dict(  # noqa: E731
            key="%s|%s|%d" % (kg, r["qid"], k), kg=kg, qid=r["qid"], op={"insert_edge": "insert", "delete_edge": "delete",
                                                                         "replace_node": "replace"}[w["op"]],
            question=r["query"], edit=E.describe_edit(w, kg0), evidence=None, passages=chunk.get(r["qid"], []))
        op = lambda w: {"insert_edge": "insert", "delete_edge": "delete", "replace_node": "replace"}[w["op"]]  # noqa: E731
    by_op = {o: [c for c in cand if op(c[2]) == o] for o in ("insert", "delete", "replace")}
    ins = by_op["insert"]
    pick = sorted(rng.choice(len(ins), size=min(50, len(ins)), replace=False)) if ins else []
    chosen = [ins[i] for i in pick] + by_op["delete"] + by_op["replace"]
    return [mk(*c) for c in chosen], {o: len(v) for o, v in by_op.items()}


def post():
    from qcover.io import data as qdata
    from qcover.generate import text_grounded as T
    from qcover.refine import edit_judge as E
    from qcover.refine import guard_eval as G
    from qcover.refine.passages import TripleSources
    import pandas as pd
    from review_sheet import write_blank_sheet
    # edit precision
    out = ROOT / "edit_judge"
    client, model, extra, att = TG.judge_client(out)
    for kg in list(V0.values()) + NEW:
        f = out / ("%s.jsonl" % kg)
        if f.exists() or not refined(kg):
            continue
        items, n_cand = edit_items(kg)
        vs = A._pool(lambda it: E.judge_edit(client, model, extra, it), items)
        TF._write_jsonl(f, [dict(kg=kg, candidates=n_cand)] + [dict({k: v for k, v in it.items() if k != "passages"}, **v)
                                                              for it, v in zip(items, vs)])
    att.close()
    # review sheets: 30 effective edits of V1 and V2 (1000 group), 10 per op where there are
    REP.mkdir(parents=True, exist_ok=True)
    for kg in ("cm_v1_1000", "cm_v2_1000"):
        if not refined(kg):
            continue
        items = {it["key"]: it for it in items_of(kg)}
        recs = _jsonl(ROOT / kg / "queries.jsonl")
        cand = [(r, e) for r in recs for e in r["edits"] if e.get("effective")]
        rng = np.random.default_rng(config.seed())
        by = {o: [c for c in cand if c[1]["op"] == o] for o in ("insert", "replace", "delete")}
        want = {o: min(10, len(v)) for o, v in by.items()}
        spare = 30 - sum(want.values())
        for o in ("insert", "replace", "delete"):
            extra_n = min(spare, len(by[o]) - want[o])
            want[o] += extra_n
            spare -= extra_n
        rows = []
        for o in ("insert", "replace", "delete"):
            for i in sorted(rng.choice(len(by[o]), size=want[o], replace=False)) if want[o] else []:
                r, e = by[o][i]
                rows.append({"编号": "%s-%03d" % (kg, len(rows) + 1), "变体": variant(kg)[0], "区域": r["meta"]["region"],
                             "问题": r["query"] or "（不给问题）", "操作": o, "修改": e["description"], "依据句": e["evidence"],
                             "原文": "\n\n".join(t for _tid, t in items[r["qid"]]["passages"]),
                             **{c: "" for c in TG.EDIT_LABELS}})
        write_blank_sheet(pd.DataFrame(rows), REP / ("review_%s.csv" % kg), TG.EDIT_LABELS)
    # guard: equiv-v1 on the new flips, flip-v1 attribution
    qs = {q["_id"]: q for q in _jsonl(TF.GUARD_Q)}
    gbase = G.read_results(TF.GUARD / "s1_original" / "results.jsonl")
    gruns = {kg: G.read_results(eval_out("guard", kg) / "results.jsonl") for kg in EVAL_KGS if eval_done("guard", kg)}
    regions = {r["region"]: r for r in _jsonl(T.V2 / "regions.jsonl")}
    sources = TripleSources(qdata.load_retrieval_data("2wiki"))
    TF.judge_items(G.flip_items(gbase, gruns, qs, regions, sources, GUARD_RT), ROOT / "guard_judge")
    judged = A.guard_judged(A.GUARD_JUDGMENTS + [ROOT / "guard_judge" / "judgments.jsonl"])
    groups = [(kg, eval_out("guard", kg), ROOT / kg) for kg in gruns] + \
             [(kg, base_dir("guard", kg), run_dir(kg)) for kg in V0.values()]
    TF._write_jsonl(ROOT / "flips.jsonl", A.attribute_flips(groups, judged, ROOT / "flip_judge"))


# ---------------------------------------------------------------- progress
def status(write=True):
    from qcover.refine.rag_eval import attempt_totals
    st = json.loads((ROOT / "state.json").read_text(encoding="utf-8")) if (ROOT / "state.json").exists() else {}
    L = ["check_mode —— %s —— 阶段：%s" % (time.strftime("%Y-%m-%d %H:%M:%S"), st.get("stage", "未开始")), ""]
    if (ROOT / "smoke.json").exists():
        sm = json.loads((ROOT / "smoke.json").read_text(encoding="utf-8"))
        L.append("冒烟检查：%s" % ("通过" if sm["ok"] else "未通过"))
        for kg, s in sm["stats"].items():
            L.append("  %s：解析失败 %d/%d（%.0f%%），依据句不合格 %d/%d 条修改（%.0f%%），提议 %s，有效 %s" % (
                kg, s["parse_fail"], s["regions"], 100 * s["parse_fail_rate"], s["status"].get("bad_evidence", 0), s["edits"],
                100 * s["evidence_fail_rate"], s["ops"], s["effective"]))
        L.append("")
    rin, rout = TG._price("QCOVER_REFINE")
    qin, qout = TG._price(PE.READER_ENV)
    cost = 0.0
    L.append("refine（每个变体一个 KG 副本，按固定顺序写入；最多 %d 个同时，每个 %d 个并发调用）" % (MAX_REFINES, REFINE_WORKERS))
    for kg in NEW:
        n = item_counts().get(kg, 0)
        recs = _jsonl(ROOT / kg / "queries.jsonl") if (ROOT / kg / "queries.jsonl").exists() else []
        t = attempt_totals(ROOT / kg / "llm_attempts.jsonl")
        c = (t["prompt_tokens"] * rin + t["completion_tokens"] * rout) / 1e6
        cost += c
        eff = Counter(op for r in recs for op, k in (r.get("effective") or {}).items() for _ in range(k))
        eta = "—"
        last = [r for r in recs[-100:] if r.get("time")]
        if not refined(kg) and len(last) >= 10:
            from datetime import datetime
            span = (datetime.fromisoformat(last[-1]["time"]) - datetime.fromisoformat(last[0]["time"])).total_seconds()
            if span > 0:
                eta = "%.1f 小时" % ((n - len(recs)) * span / (len(last) - 1) / 3600)
        L.append("  %-11s %s %5d/%-5d  剩余约 %s  解析失败 %4d  依据句不合格 %5d  有效 增 %4d / 删 %3d / 替换 %3d  调用 %6d（缓存 %6d，非 ok %3d）  $%.3f" % (
            kg, "完成" if refined(kg) else ("进行中" if recs else "等待"), len(recs), n, eta,
            sum(1 for r in recs if r["parse_status"] != "ok"), sum(r["edit_status"].get("bad_evidence", 0) for r in recs),
            eff["insert"], eff["delete"], eff["replace"], t["calls"], t["cached"], t["not_ok_attempts"], c))
    L += ["", "仅插入的重放（<变体>_nodel，变体完成后从 kg_before 按原顺序只重放插入类修改；删除、替换整条丢弃）"]
    for kg in NODEL:
        m = mod_counts(kg) if refined(kg) else None
        L.append("  %-17s %s" % (kg, "完成：有效插入 %d，丢弃的删除 %d / 替换 %d" % (m["insert"], m["dropped_deletes"], m["dropped_replaces"])
                                 if m else ("进行中" if (ROOT / kg).exists() else "等待")))
    L += ["", "评测（每个新 KG：%s；bench 优先，最多 %d 个同时）" % ("、".join(SET_LABEL[s] for s in EVAL_PRIORITY), MAX_EVALS)]
    for kg in EVAL_KGS:
        cells = []
        for s in EVAL_SETS:
            d = eval_out(s, kg)
            t = attempt_totals(d / "attempts.jsonl")
            cost += (t["prompt_tokens"] * qin + t["completion_tokens"] * qout) / 1e6
            cells.append("%s %s" % (s, "完成" if eval_done(s, kg) else ("%d 题" % TF._lines(d / "results.jsonl") if t["calls"] else "等待")))
        L.append("  %-17s %s" % (kg, "；".join(cells)))
    L += ["", "累计费用（refine + 评测阅读，按 .env 价格）：$%.3f" % cost,
          "调度器每 30 秒更新本文件；也可运行 `python experiments/check_mode.py status`。中断后再运行 `run` 会续跑。"]
    text = "\n".join(L) + "\n"
    if write:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "progress.txt").write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------- report
def nodel_counts(kg):
    """Edits of a _nodel replay: effective when every replayed write of the edit changed the KG."""
    from qcover.refine.runner import CHANGED
    base = {r["index"]: r for r in _jsonl(ROOT / kg[:-len("_nodel")] / "queries.jsonl")}
    groups = {}
    for w in _jsonl(ROOT / kg / "writes.jsonl"):
        groups.setdefault((w["index"], w["edit"]), []).append(w["outcome"] in CHANGED)
    eff = Counter(base[i]["edits"][e]["op"] for (i, e), ok in groups.items() if all(ok))
    dropped = Counter(e["op"] for r in base.values() for e in r["edits"] if e["op"] != "insert" and e.get("effective"))
    lost = sum(1 for (i, e), ok in groups.items() if base[i]["edits"][e].get("effective") and not all(ok))
    gained = sum(1 for (i, e), ok in groups.items() if not base[i]["edits"][e].get("effective") and all(ok))
    return dict(items=len(base), insert=eff["insert"], delete=0, replace=0, dropped_deletes=dropped["delete"],
                dropped_replaces=dropped["replace"], lost=lost, gained=gained)


def mod_counts(kg):
    if kg.endswith("_nodel"):
        return nodel_counts(kg)
    recs = _jsonl(run_dir(kg) / "queries.jsonl") if (run_dir(kg) / "queries.jsonl").exists() else []
    if kg.startswith("cm_"):
        eff = Counter(op for r in recs for op, k in (r.get("effective") or {}).items() for _ in range(k))
        prop = Counter(e["op"] for r in recs for e in r["edits"])
        stat = Counter(e["status"] for r in recs for e in r["edits"])
        return dict(items=len(recs), insert=eff["insert"], delete=eff["delete"], replace=eff["replace"], proposed=dict(prop),
                    status=dict(stat), parse_fail=sum(1 for r in recs if r["parse_status"] != "ok"),
                    reproposed=sum(1 for r in recs if r["reproposed"]),
                    dropped=sum((r.get("meta") or {}).get("dropped", 0) for r in recs),
                    regions_dropped=sum(1 for r in recs if (r.get("meta") or {}).get("dropped")),
                    cut=sum(1 for r in recs if (r.get("meta") or {}).get("cut")))
    oc = Counter("%s:%s" % (w["op"], w.get("outcome")) for r in recs for w in r["writes"])
    return dict(items=len(recs), insert=oc["insert_edge:added"], delete=oc["delete_edge:deleted"],
                replace=oc["replace_node:replaced"])


def precision(kg):
    p = ROOT / "edit_judge" / ("%s.jsonl" % kg)
    if not p.exists():
        return None
    rows = _jsonl(p)[1:]
    out = {}
    for o in ("insert", "delete", "replace"):
        rs = [r for r in rows if r["op"] == o]
        out[o] = dict(n=len(rs), correct=sum(1 for r in rs if r["verdict"] == "correct"),
                      incorrect=sum(1 for r in rs if r["verdict"] == "incorrect"),
                      unknown=sum(1 for r in rs if r["verdict"] == "unknown"))
    return out


def report():
    from qcover.refine import guard_eval as G
    from qcover.refine.rag_eval import attempt_totals
    L = ["# 核对模式（check mode）", "",
         "代码：`experiments/check_mode.py`、`qcover.refine.check`（不改 DeepRefine 源码：不调用其 refine()，修改经其 _insert_edge / "
         "_delete_edge 写入）；prompt `check-v1`（V2、V3）/ `check-v1-question`（V1）；结果在 `runs/refine/check_mode/`（git 忽略）。"
         "只列数字，不作结论。", ""]
    sm = json.loads((ROOT / "smoke.json").read_text(encoding="utf-8")) if (ROOT / "smoke.json").exists() else None
    if sm:
        L += ["## 冒烟检查（V1、V2 1000 组前 %d 个区域；阈值：解析失败 ≤ %.0f%%，依据句不合格 ≤ %.0f%% 的修改）：%s" % (
            SMOKE_N, 100 * SMOKE_PARSE, 100 * SMOKE_EVIDENCE, "通过" if sm["ok"] else "未通过"), "",
              "| 变体 | 区域 | 解析失败 | 提议修改 | 依据句不合格 | 各状态 | 提议（增 / 替换 / 删） | 有效写入 |", "|---|---|---|---|---|---|---|---|"]
        for kg, s in sm["stats"].items():
            L.append("| %s | %d | %d（%.0f%%） | %d | %d（%.0f%%） | %s | %s | %s |" % (
                kg, s["regions"], s["parse_fail"], 100 * s["parse_fail_rate"], s["edits"], s["status"].get("bad_evidence", 0),
                100 * s["evidence_fail_rate"], s["status"], " / ".join(str(s["ops"].get(o, 0)) for o in ("insert", "replace", "delete")),
                s["effective"]))
        L.append("")
    rows = [(v, g) for g in GROUPS for v in ("V0",) + tuple(x for b in VARIANTS for x in (b, b + "-nodel"))]
    have = {(v, g): refined(kg_of(v, g)) for v, g in rows}
    # modifications
    L += ["## 1. 修改", "", "V1–V3 的修改数为有效写入（插入加了边、删除删了边、替换的删与插都生效）；V0 为 DeepRefine 的写入结果（替换 = replace_node）。"
          "Vk-nodel（仅插入）：Vk 完成后从 kg_before 按原顺序只重放其插入类修改，删除与替换整条丢弃；「重放后失效 / 新生效」为原本有效、"
          "重放时未生效 / 原本未生效、重放时生效的插入。", "",
          "| 变体 | 组 | 条目 | 增 | 删 | 替换 | 提议（增 / 替换 / 删） | 校验结果 | 解析失败 | 重新请求 | 截断段落的区域 / 段落 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v, g in rows:
        if not have[(v, g)]:
            continue
        m = mod_counts(kg_of(v, g))
        if v == "V0":
            L.append("| V0 | %s | %d | %d | %d | %d | | | | | |" % (g, m["items"], m["insert"], m["delete"], m["replace"]))
        elif v.endswith("-nodel"):
            L.append("| %s（仅插入） | %s | %d | %d | %d | %d | 丢弃的删除 %d / 替换 %d | 重放后失效 %d / 新生效 %d | | | |" % (
                v, g, m["items"], m["insert"], m["delete"], m["replace"], m["dropped_deletes"], m["dropped_replaces"],
                m["lost"], m["gained"]))
        else:
            L.append("| %s | %s | %d | %d | %d | %d | %s | %s | %d | %d | %d / %d |" % (
                v, g, m["items"], m["insert"], m["delete"], m["replace"],
                " / ".join(str(m["proposed"].get(o, 0)) for o in ("insert", "replace", "delete")),
                "，".join("%s %d" % kv for kv in sorted(m["status"].items(), key=lambda kv: -kv[1])), m["parse_fail"],
                m["reproposed"], m["regions_dropped"], m["dropped"]))
    L.append("")
    # precision
    L += ["## 2. 编辑精度（edit-v1：全部删除与替换，插入随机 50 条，种子 %d；正确 / 错误 / 无法判断）" % config.seed(), "",
          "V1–V3 的替换按「删除旧事实并插入新事实」交 edit-v1 判；V2、V3 无问题。", "",
          "| 变体 | 组 | 插入 | 删除 | 替换 |", "|---|---|---|---|---|"]
    for v, g in rows:
        pr = precision(kg_of(v, g))
        if pr:
            L.append("| %s | %s | %s |" % (v, g, " | ".join("%d / %d / %d（%d）" % (pr[o]["correct"], pr[o]["incorrect"], pr[o]["unknown"],
                                                                                pr[o]["n"]) for o in ("insert", "delete", "replace"))))
    L.append("")
    # evaluations
    sig = {}
    for s in ("text_all", "passage", "bench", "ext"):
        kgs = ["original"] + [kg_of(v, g) for v, g in rows if have[(v, g)] and (not kg_of(v, g).startswith("cm_") or eval_done(s, kg_of(v, g)))]
        res = {k: G.read_results(results_dir(s, k) / "results.jsonl") for k in kgs}
        for r in A.significance_rows(res, kgs[1:], retrievers=RT3):
            sig[(s, r["retriever"], r["kg"])] = r
        L += ["## 3. %s（相对 original；ΔF1 [95%% 区间]，变好 / 变差，符号检验 p）" % SET_LABEL[s], "",
              "| 检索器 | " + " | ".join("%s %s" % variant(k) for k in kgs[1:]) + " |", "|---|" + "---|" * len(kgs[1:])]
        for rt in RT3:
            L.append("| %s | %s |" % (PE.LABEL[rt], " | ".join(
                "%s，%d / %d，%.3g" % (C.ci(sig[(s, rt, k)]), sig[(s, rt, k)]["up"], sig[(s, rt, k)]["down"], sig[(s, rt, k)]["p_sign"])
                for k in kgs[1:])))
        if s == "text_all":
            own = {q["_id"] for q in _jsonl(C.qfile("text_all")) if q["in_text_1000"]}
            rest = set(res["original"]) - own
            rng = np.random.default_rng(config.seed())
            L += ["", "1000 组：自己的 %d 题 / 其余 %d 题" % (len(own), len(rest)), "",
                  "| 检索器 | 变体 | 自己的题 | 其余的题 |", "|---|---|---|---|"]
            for rt in RT3:
                for k in kgs[1:]:
                    if variant(k)[1] != "1000":
                        continue
                    a, b = C.sub_stats(res["original"], res[k], rt, own, rng), C.sub_stats(res["original"], res[k], rt, rest, rng)
                    L.append("| %s | %s | %s，%d / %d，%.3g | %s，%d / %d，%.3g |" % (
                        PE.LABEL[rt], variant(k)[0], C.ci(a), a["up"], a["down"], a["p_sign"], C.ci(b), b["up"], b["down"], b["p_sign"]))
        L.append("")
    # guard
    flips = _jsonl(ROOT / "flips.jsonl") if (ROOT / "flips.jsonl").exists() else []
    judged = A.guard_judged(A.GUARD_JUDGMENTS + [ROOT / "guard_judge" / "judgments.jsonl"])
    gbase = G.read_results(TF.GUARD / "s1_original" / "results.jsonl")
    classes = ("refine 改坏了", "标准答案过时（refine 改对了）", "无相关改动的扰动", "无法判断")
    guard = {}
    L += ["## 4. 护栏（guard_eval 3726 题；equiv-v1 语义判定，flip-v1 归因）", "",
          "| 检索器 | 变体 | 组 | ΔF1 | EM 正 / 负 | 语义正 / 负 | 未判定 | " + " | ".join(classes) + " |",
          "|---|---|---|---|---|---|---|" + "---|" * len(classes)]
    for rt in GUARD_RT:
        for v, g in rows:
            kg = kg_of(v, g)
            if not (have[(v, g)] and (v == "V0" or eval_done("guard", kg))):
                continue
            gr = G.read_results(results_dir("guard", kg) / "results.jsonl")
            f = G.flips(gbase, gr, rt)
            sf = G.semantic_flips(gbase, gr, rt, judged)
            guard[(rt, kg)] = sf
            c = Counter(r["class"] for r in flips if r["set"] == kg and r["retriever"] == rt)
            L.append("| %s | %s | %s | %+.2f | %d / %d | %d / %d | %d | %s |" % (
                PE.LABEL[rt], v, g, 100 * (f["f1"] - f["f1_base"]), sf["em_pos"], sf["em_neg"], sf["sem_pos"], sf["sem_neg"],
                sf["unjudged"], " | ".join(str(c[x]) for x in classes)))
    L.append("")
    # summary table
    L += ["## 总表", "", "ΔF1 [95% 区间]，每格三行依次为 Subgraph / ToG / HippoRAG2；精度 = 正确 / 判定数；护栏负翻转为语义负翻转（Subgraph / HippoRAG2）。", "",
          "| 变体 | 组 | 增 / 删 / 替换 | 精度 增 / 删 / 替换 | 护栏负翻转 | " + " | ".join(SET_LABEL[s] for s in ("text_all", "passage", "bench", "ext")) + " |",
          "|---|---|---|---|---|---|---|---|---|"]
    for v, g in rows:
        kg = kg_of(v, g)
        if not have[(v, g)]:
            continue
        m = mod_counts(kg)
        pr = precision(kg)
        prs = " / ".join("%.2f" % (pr[o]["correct"] / pr[o]["n"]) if pr and pr[o]["n"] else "—" for o in ("insert", "delete", "replace"))
        gs = " / ".join(str(guard[(rt, kg)]["sem_neg"]) if (rt, kg) in guard else "—" for rt in GUARD_RT)
        cells = ["<br>".join(C.ci(sig[(s, rt, kg)]) if (s, rt, kg) in sig else "—" for rt in RT3)
                 for s in ("text_all", "passage", "bench", "ext")]
        L.append("| %s | %s | %d / %d / %d | %s | %s | %s |" % (v, g, m["insert"], m["delete"], m["replace"], prs, gs, " | ".join(cells)))
    L.append("")
    # cost and time
    rin, rout = TG._price("QCOVER_REFINE")
    qin, qout = TG._price(PE.READER_ENV)
    jin, jout = TG._price("QCOVER_JUDGE")
    L += ["## 调用、费用与耗时", "", "| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"]
    tot = 0.0
    costs = [("refine " + kg, ROOT / kg / "llm_attempts.jsonl", rin, rout) for kg in NEW] + \
            [("评测 %s / %s" % (s, kg), eval_out(s, kg) / "attempts.jsonl", qin, qout) for kg in NEW for s in EVAL_SETS] + \
            [("编辑精度判定（edit-v1）", ROOT / "edit_judge" / "attempts.jsonl", jin, jout),
             ("护栏语义判定（equiv-v1）", ROOT / "guard_judge" / "attempts.jsonl", jin, jout),
             ("负翻转归因（flip-v1）", ROOT / "flip_judge" / "attempts.jsonl", jin, jout)]
    for lab, p, a, b in costs:
        if not p.exists():
            continue
        t = attempt_totals(p)
        c = (t["prompt_tokens"] * a + t["completion_tokens"] * b) / 1e6
        tot += c
        L.append("| %s | %d | %d | %.4f |" % (lab, t["calls"], t["cached"], c))
    L += ["| 合计 | | | %.4f |" % tot, ""]
    if (ROOT / "run.log").exists():
        ev = _jsonl(ROOT / "run.log")
        L += ["| 事件 | 时间 | 该项小时数 | 累计小时数 |", "|---|---|---|---|"]
        for e in ev:
            if e["event"] in ("refine_done", "eval_done", "post_done", "all_done", "smoke", "throttle"):
                L.append("| %s %s | %s | %s | %s |" % (e["event"], e.get("job", ""), e["time"], e.get("hours", ""), e.get("hours_total", "")))
        L.append("")
    L += ["refine 模型 DeepSeek V4.1 Flash（关闭思考，temperature 0），阅读模型 Llama-3.1-8B-Instruct-Turbo，判定模型 DeepSeek V4.1 Flash；"
          "按 .env 价格，只计未命中缓存的调用。V0 的 refine 与评测为已有结果，不计入。人工核对表：`reports/check_mode/review_cm_v1_1000.csv`、"
          "`review_cm_v2_1000.csv`。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "status", "report", "items", "refine_one", "nodel_one", "post"])
    ap.add_argument("--kg", choices=NEW)
    ap.add_argument("--stop-after", type=int)
    args = ap.parse_args(argv)
    if args.stage == "refine_one":
        return refine_one(args.kg, args.stop_after)
    if args.stage == "nodel_one":
        return nodel_one(args.kg)
    if args.stage == "status":
        return print(status(write=False))
    if args.stage == "items":
        return print(build_items())
    {"run": run, "report": report, "post": post}[args.stage]()


if __name__ == "__main__":
    main()
