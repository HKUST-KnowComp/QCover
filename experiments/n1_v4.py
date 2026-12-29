"""N1 (no query set) on V4-500, 2wiki: the same regions, region passages, region triples (hub triples included), refiner
model, action space and write rules as V4-500 (heldout_half), batch-v3-direct-noq instead of batch-v3-direct (no query
input, no query instruction, no qid on an edit); each region keeps V4-500's edit limit min(120, max(30, n)), n = V4-500's
deduplicated questions of the region. Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/n1_v4.py estimate   # offline: cost and time
    PYTHONPATH=src:third_party:experiments python experiments/n1_v4.py run        # every stage, guarded (LIMIT_USD)
    PYTHONPATH=src:third_party:experiments python experiments/n1_v4.py report     # offline: reports/heldout/2wiki_n1.md

Refine: action_v2's stages (stage_refine / stage_rebuild / stage_judge) as V4-500 ran them through dense_v4.patch, group
"N1", version batch-v3-direct-noq, V2m's write rules (existing_pair "merge", replace checked by old_fact with an empty
question), 8 workers, output 8192; items = V4-500's items (dense_v4.items on its sample and deduplicated questions) with
the questions removed and the edit limit kept. edit-v1-nq on 50 random accepted changes (action_v2.stage_judge).
Dev recoverable missing facts (two_level.facts, split dev): a fact is written when an added edge or a changed relation of
the run (guard_eval.load_changes) has both ends matching the fact's two ends (two_level.fact_hits' rule); written and
correct when edit-v1-nq judges one of those triples correct against the fact's passages (both N1 and V4-500).
Evaluation: dev 500 and test 500 (bench 1000), topN 10 the five retrievers, topN 20 SimpleGraph / ToG (batch_nq.job_cmd,
one job at a time, 48 workers, no backoff; failed reader calls asked again up to 3 rounds, then left out); reader
correction + equiv-v1 (OUT/post). Per question pooled F1; 10000 paired bootstrap resamples (seed 2026), sign test, and a
paired permutation test of the mean difference (10000 random sign flips of the per-question differences, seed 2026,
two-sided, p = (1 + #{|mean*| >= |mean|}) / (1 + 10000)). original and V4-500 / (Q-heldout) rows as heldout_half.
Guard: the money of every call under OUT against LIMIT_USD; a 402 stops the run.
"""
from __future__ import annotations

import difflib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

os.environ.setdefault("DQ_SETTING", "2wiki")
if os.environ["DQ_SETTING"] != "2wiki":
    raise SystemExit("n1_v4: 2wiki only")

from qcover import config  # noqa: E402

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import heldout_half as H  # noqa: E402

OUT = REPO / "runs" / "n1_v4" / "2wiki"
REP = config.reports_dir() / "heldout"
G1 = "N1"
VERSION = "batch-v3-direct-noq"
BASE_VERSION = "batch-v3-direct"
LIMIT_USD = 15.0
SEED = config.seed()
N_PERM = 10000
STAGES = ("refine", "rebuild", "judge", "hits")
V4_RD = H.V4OUT / H.G / "runs" / H.G                   # V4-500's refine run
_jsonl = H._jsonl


# ---------------------------------------------------------------- items, patch
def items():
    """V4-500's items (region order, passages, triples, edit limit) without the questions."""
    import dense_v4 as D
    H.v4()
    out = []
    for it in D.items(H.sample(), None, H.G):
        n = len(it["qids"])
        assert it["max_edits"] == H.limit(n), (it["key"], it["max_edits"], n)
        out.append(dict(it, key="%s-r%d" % (G1, it["meta"]["region"]), qids=[], questions=[], meta=dict(it["meta"], v4_questions=n)))
    return out


def patch():
    """action_v2 with its paths under OUT, group N1 (V2m's write rules) on items(), version batch-v3-direct-noq, this run's guard."""
    import action_v2 as A
    assert A.DS == "2wiki"
    A.OUT = OUT
    A.VERSION = VERSION
    A.DENSE = {G1: "merge"}
    A.MODES = dict(A.GROUPS, **A.DENSE)
    A.GLAB[G1] = "N1"
    A.LIMITS["dense"] = LIMIT_USD
    A.dense_items = lambda gg, s=None, text=None: items()
    A.spent = lambda sc="v2": guard()[0]
    return A


def rdir():
    return OUT / G1 / "runs" / G1


# ---------------------------------------------------------------- dev recoverable facts
def dev_facts():
    import two_level as M
    return [f for f in M.facts() if f["split"] == "dev"]


def fact_hits(rd, dev):
    """{fact qid: [(h, r, t) written by the run whose two ends match the missing fact's]} (two_level.fact_hits' rule)."""
    from qcover.generate.checks import norm
    from qcover.refine import guard_eval as GE
    ch = GE.load_changes(rd)
    rows = [(c["head"], c["relation"], c["tail"]) for c in ch["added_edges"]] + [(c["head"], c["after"], c["tail"]) for c in ch["relation_changed"]]
    fit = lambda x, y: bool(x) and bool(y) and (x in y or y in x)  # noqa: E731
    out = {}
    for f in dev:
        ms, _mr, mo = (norm(x) for x in f["gap"]["missing_fact"])
        ts = [t for t in rows if (fit(ms, norm(t[0])) and fit(mo, norm(t[2]))) or (fit(ms, norm(t[2])) and fit(mo, norm(t[0])))]
        if ts:
            out[f["qid"]] = ts
    return out


HIT_RUNS = {"N1": (lambda: rdir(), lambda: OUT / "hits" / "N1"), "V4-500": (lambda: V4_RD, lambda: OUT / "hits" / "V4-500")}


def stage_hits():
    """edit-v1-nq on every written triple of each run that matches a dev recoverable missing fact (its passages)."""
    import batch_nq as N
    from qcover.io import data as qdata
    text = qdata.load_retrieval_data("2wiki")["text_dict"]
    dev = dev_facts()
    fq = {f["qid"]: f for f in dev}
    for lab, (rd, od) in HIT_RUNS.items():
        if (od() / "edit_judge.jsonl").exists():
            continue
        todo = [(dict(key="%s|hit|%s|%s" % (lab, q, "|".join(t)), kind="hit", group=lab, qid=q, edit="Insert the fact: (%s, %s, %s)" % tuple(t),
                      question="", passages=[text[p] for p in fq[q]["passage_ids"] if p in text]), N.JUDGE_NQ)
                for q, ts in sorted(fact_hits(rd(), dev).items()) for t in ts]
        od().mkdir(parents=True, exist_ok=True)
        if todo:
            N.stage_judge("2wiki", out=od(), todo=todo)
        else:
            (od() / "edit_judge.jsonl").write_text("", encoding="utf-8")


def hit_counts(lab):
    """(facts written, facts written with a triple judged correct, dev facts)."""
    rd, od = HIT_RUNS[lab]
    p = od() / "edit_judge.jsonl"
    rows = _jsonl(p) if p.exists() and p.stat().st_size else []
    return len({r["qid"] for r in rows}), len({r["qid"] for r in rows if r["verdict"] == "correct"}), len(dev_facts())


# ---------------------------------------------------------------- stages, evaluation, post
def stage(st):
    if st in ("refine", "rebuild", "judge"):
        getattr(patch(), "stage_" + st)(G1)
    elif st == "hits":
        stage_hits()
    elif st == "post":
        stage_post()


def done(st):
    return {"refine": (rdir() / "summary.json").exists(),
            "rebuild": (OUT / G1 / "alignment.json").exists() and json.loads((OUT / G1 / "alignment.json").read_text())["ok"],
            "judge": (OUT / G1 / "edit_judge.jsonl").exists(),
            "hits": all((od() / "edit_judge.jsonl").exists() for _rd, od in HIT_RUNS.values())}[st]


def jobs():
    """[(split, topN, retrievers)]: dev and test (bench 1000)."""
    import refine_downstream_paper_eval as PE
    import two_level_s3 as S3
    return [(sp, t, tuple(PE.RETRIEVERS) if t == 10 else tuple(S3.TOPN_RETRIEVERS)) for sp in ("dev", "test") for t in (10, 20)]


def eval_dir(sp, t):
    return OUT / "eval" / G1 / ("%s@%d" % (sp, t))


def export():
    return OUT / G1 / "export_fixed"


def post_root():
    return OUT / "post"


def stage_post():
    import batch_nq as N
    import pooled as P
    from qcover.refine import guard_eval as GE
    sets = [(t, r, P.drop_failed(GE.read_results(eval_dir(sp, t) / "results.jsonl"), r)[0]) for sp, t, r in jobs()]
    N.stage_post(("2wiki",), root=post_root(), sets=sets)


def post_done():
    import pooled as P
    return P.done_post(post_root(), [eval_dir(sp, t) for sp, t, _r in jobs()])


# ---------------------------------------------------------------- money
def cost_parts():
    import refine_downstream_paper_eval as PE
    rd = rdir()
    parts = [("N1 refine", rd / "llm_attempts.jsonl", "QCOVER_REFINE"), ("N1 old_fact 判定", rd / "attempts.jsonl", "QCOVER_JUDGE"),
             ("N1 编辑判定（edit-v1-nq，50 条）", OUT / G1 / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]
    parts += [("dev 可恢复缺失事实命中判定（edit-v1-nq，%s）" % lab, od() / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE") for lab, (_rd, od) in HIT_RUNS.items()]
    parts += [("评测 N1 %s@%d" % (sp, t), eval_dir(sp, t) / "attempts.jsonl", PE.READER_ENV) for sp, t, _r in jobs()]
    parts += [("读者修正 + equiv-v1", a, PE.READER_ENV) for a in sorted(post_root().glob("post*/reader_fix*/attempts.jsonl"))]
    parts += [("读者修正 + equiv-v1", a, "QCOVER_JUDGE") for a in sorted(post_root().glob("post*/equiv*/attempts.jsonl"))]
    return parts


def costs():
    return H.costs(cost_parts())


def guard():
    return sum(costs().values()), LIMIT_USD


# ---------------------------------------------------------------- estimate (offline)
def priced(calls, p_in, p_out):
    return (sum(x[0] for x in calls) * p_in + sum(x[1] for x in calls) * p_out) / 1e6


def estimate():
    """From V4-500's actuals. Refine: V4-500's calls (cached ones included) with the input scaled by the context share of
    the prompt (passages + triples chars / (those + the questions' chars)), the same output (the same edit limits); hours
    = V4-500's refine hours. old_fact: V4-500's old_fact calls, all priced. edit judge: V4-500's. Hit judge: V4-500's
    written dev facts' triples x 2 (both runs) x V4-500's edit judge money per item. Evaluation: V4-500's dev / test jobs
    (money, hours). Post: heldout_half's money per (question, retriever) pair x 1000 x 7."""
    import batch_full as BF
    import defect_q as DQ
    import dense_v4 as D
    import refine_downstream_paper_eval as PE
    H.v4()
    j_in, j_out = D.BB_price("QCOVER_JUDGE")
    q_in, q_out = D.BB_price("QCOVER_REFINE")
    s, text, graph = H.sample(), DQ.text_dict(), DQ.kg()
    qs = _jsonl(H.V4OUT / "dense" / "questions_dedup.jsonl")
    ctx, qch = D.ctx_chars(s, text, graph), sum(len(q["question"]) + 1 for q in qs)
    ra, oa = H.all_calls(V4_RD / "llm_attempts.jsonl"), H.all_calls(V4_RD / "attempts.jsonl")
    share = ctx / (ctx + qch)
    rin, rout = sum(x[0] for x in ra) * share, sum(x[1] for x in ra)
    tm = {x["stage"]: x["seconds"] for x in _jsonl(H.OUT / "timing.jsonl")}
    tmd = {x["stage"]: x["seconds"] for x in _jsonl(H.OUT / "timing_dev.jsonl")}
    refine = dict(calls=len(ra), tokens_in=int(rin), tokens_out=int(rout), context_share=share, usd=(rin * q_in + rout * q_out) / 1e6,
                  hours=tm["refine"] / 3600)
    old_fact = priced(oa, j_in, j_out)
    judge = BF.cost_of([(H.V4OUT / H.G / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")])
    nh = sum(len(v) for v in fact_hits(V4_RD, dev_facts()).values())
    hits = 2 * nh * judge / 50
    ev = {(sp, t): BF.cost_of([(H.eval_dir("V4-500", t, sp) / "attempts.jsonl", PE.READER_ENV)]) for sp in ("dev", "test") for t in (10, 20)}
    evh = {("test", t): tm["eval V4-500 test@%d" % t] / 3600 for t in (10, 20)}
    evh.update({("dev", t): tmd["eval V4-500 dev@%d" % t] / 3600 for t in (10, 20)})
    pp = json.loads((H.OUT / "estimate.json").read_text(encoding="utf-8"))["post_usd_per_pair"]
    post = pp * 1000 * (5 + 2)
    rows = [("N1 refine", refine["usd"], refine["hours"]), ("N1 old_fact 判定", old_fact, 0.0), ("N1 编辑判定（edit-v1-nq，50 条）", judge, 0.01),
            ("dev 可恢复缺失事实命中判定（N1 + V4-500）", hits, 0.02)]
    rows += [("评测 N1 %s@%d" % k, ev[k], evh[k]) for k in sorted(ev, key=lambda k: (k[0], k[1]))]
    rows += [("读者修正 + equiv-v1", post, 0.1)]
    out = dict(refine=refine, old_fact_usd=old_fact, edit_judge_usd=judge, hit_triples_v4=nh, hit_judge_usd=hits, eval_usd={"%s@%d" % k: v for k, v in ev.items()},
               post_usd=post, post_usd_per_pair=pp, rows=rows, total=sum(r[1] for r in rows), hours=sum(r[2] for r in rows), limit=LIMIT_USD)
    out["upper"], out["hours_upper"] = out["total"] * 1.3, out["hours"] * 1.3
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "estimate.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1, ensure_ascii=False, default=float))
    for r in rows:
        print("%-40s $%.4f %.2f h" % r)
    return out


# ---------------------------------------------------------------- run (guarded)
def log_sizes():
    import dense_v4 as D
    return D.log_sizes([p for _n, p, _pr in cost_parts()])


def _watch(p, what, mark):
    import dense_v4 as D
    t_last = 0.0
    while p.poll() is None:
        time.sleep(30)
        s, lim = guard()
        (OUT / "spent.txt").write_text("%.4f\n" % s, encoding="utf-8")
        why = "spent $%.4f > $%.2f" % (s, lim) if s > lim else "a call got a 402 (no balance)" if D.new_402(mark) else None
        if why:
            p.terminate()
            (OUT / "STOPPED").write_text("%s in %s\n" % (why, what), encoding="utf-8")
            raise SystemExit("stopped: %s in %s" % (why, what))
        if time.time() - t_last > 300:
            t_last = time.time()
            print("%s %s: spent $%.4f" % (time.strftime("%F %T"), what, s), flush=True)


def _timing(st, t0):
    with open(OUT / "timing.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(stage=st, seconds=round(time.time() - t0, 1), end=time.strftime("%F %T"))) + "\n")


def run():
    import batch_nq as N
    import ext_eval as X
    import retrieval_budget as RB
    if not (OUT / "estimate.json").exists():
        raise SystemExit("estimate first")
    e = json.loads((OUT / "estimate.json").read_text(encoding="utf-8"))
    if e["total"] > LIMIT_USD:
        raise SystemExit("estimate $%.2f over the guard $%.2f" % (e["total"], LIMIT_USD))
    (OUT / "STOPPED").unlink(missing_ok=True)
    me, env = str(Path(__file__)), dict(os.environ, DQ_SETTING="2wiki")
    for st in STAGES:                                  # one stage at a time (no two DeepInfra jobs at once)
        if done(st):
            continue
        print("%s %s" % (time.strftime("%F %T"), st), flush=True)
        t0, mark = time.time(), log_sizes()
        p = subprocess.Popen([sys.executable, me, st], cwd=REPO, env=env)
        _watch(p, st, mark)
        if p.returncode or not done(st):
            raise SystemExit("stage %s failed (rc %s)" % (st, p.returncode))
        _timing(st, t0)
    for sp, t, r in jobs():                            # one evaluation job at a time
        d, job = eval_dir(sp, t), "N1 %s@%d" % (sp, t)
        t0 = time.time()
        while True:
            if not N.eval_ok(d):
                d.mkdir(parents=True, exist_ok=True)
                print("%s eval %s" % (time.strftime("%F %T"), job), flush=True)
                mark = log_sizes()
                p = subprocess.Popen(N.job_cmd("2wiki", sp, t, r, data=export(), out=d), cwd=REPO, env=X._env(),
                                     stdout=open(d / "stdout.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT)
                _watch(p, "eval " + job, mark)
                if not N.eval_ok(d):
                    raise SystemExit("evaluation %s: errors or a 402; see %s" % (job, d))
            if not RB.needs_rerun(d, r):
                break
            pairs, nq = RB.strip_failed(d, r)
            print("rerun %s round %d: %d failed pairs in %d questions" % (job, len(RB.rerun_state(d)["rounds"]), pairs, nq), flush=True)
        if time.time() - t0 > 60:
            _timing("eval " + job, t0)
    if not post_done():
        print("%s post" % time.strftime("%F %T"), flush=True)
        t0, mark = time.time(), log_sizes()
        p = subprocess.Popen([sys.executable, me, "post"], cwd=REPO, env=env)
        _watch(p, "post", mark)
        if p.returncode:
            raise SystemExit("post failed (rc %d)" % p.returncode)
        _timing("post", t0)
    print("%s done, spent $%.4f of $%.2f" % (time.strftime("%F %T"), *guard()), flush=True)


def status():
    import batch_nq as N
    print(json.dumps(dict(stages={s: done(s) for s in STAGES}, eval={"%s@%d" % (sp, t): N.eval_ok(eval_dir(sp, t)) for sp, t, _r in jobs()},
                          post=post_done(), guard=guard(), costs=costs()), indent=1, ensure_ascii=False, default=float))


# ---------------------------------------------------------------- statistics
def perm_p(sa, sb, n=N_PERM, seed=SEED):
    """Paired permutation test of the mean per-question pooled F1 difference (random sign flips, two-sided)."""
    import pooled as P
    pa, pb = P.pooled(sa, "f1"), P.pooled(sb, "f1")
    d = np.array([pa[q] - pb[q] for q in pa if q in pb])
    if not len(d):
        return None
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    hits = 0
    for at in range(0, n, 1000):                        # 1000 resamples at a time (memory)
        m = min(1000, n - at)
        null = np.abs((rng.choice((-1.0, 1.0), size=(m, len(d))) * d).mean(axis=1))
        hits += int((null >= obs - 1e-12).sum())
    return (1 + hits) / (n + 1)


# ---------------------------------------------------------------- report (offline)
ROWS = ["original", "(Q-heldout)", "V4-500", "N1"]
PAIRS = [("N1", "original"), ("N1", "V4-500"), ("V4-500", "N1"), ("V4-500", "original"), ("V4-500", "(Q-heldout)")]
SETS = [("dev 500", ("dev",)), ("test 500", ("test",)), ("bench 1000（dev + test）", ("dev", "test"))]


def ctx():
    import batch_nq as N
    cx = H.fold_ctx()
    cx.fix.update(N.n1_fixes(post_root()))
    cx.jd.update(N.n1_judged(post_root()))
    return cx


def n1_rows(cx, sp, t):
    from qcover.refine import guard_eval as GE
    d = eval_dir(sp, t)
    return cx.corr(GE.read_results(d / "results.jsonl"), "N1 %s@%d" % (sp, t)) if (d / "summary.json").exists() else None


def set_rows(cx, splits, t):
    """{label: corrected rows} on the splits: original (dense_v4.kg_rows_ds), V4-500, (Q-heldout) (dev: (Q-test), test:
    (Q-dev)), N1."""
    import dense_v4 as D
    rows, _sk = D.kg_rows_ds(cx, tuple(splits), t)
    out = {"original": rows["original"]}
    for lab, f in (("V4-500", lambda sp: H.new_rows(cx, "V4-500", t, sp)), ("(Q-heldout)", lambda sp: H.new_rows(cx, "Qtest" if sp == "dev" else "Qdev", t, sp)),
                   ("N1", lambda sp: n1_rows(cx, sp, t))):
        parts = [f(sp) for sp in splits]
        if all(p is not None for p in parts):
            m = {}
            for p in parts:
                m = H.merge_folds(m, p)
            out[lab] = m
    return out


def table(title, rows, cx, t):
    import dense_v4 as D
    import pooled as P
    import refine_downstream_paper_eval as PE
    rts = D.topn_rts(t)
    sc = {k: P.scores_dropped(rows[k], rts, cx.right(10) if t == 10 else None)[0] for k in ROWS if k in rows}
    L = ["#### %s，topN %d（%s）" % (title, t, "、".join(PE.LABEL[r] for r in rts)), "",
         "| KG | 题数 | F1（逐题合并） | %s |" % " | ".join(PE.LABEL[r] for r in rts), "|---|---|---|%s" % ("---|" * len(rts))]
    for k in ROWS:
        if k in sc:
            q = sc[k]
            L.append("| %s | %d | %.2f | %s |" % (k, len(q), 100 * float(np.mean(list(P.pooled(q, "f1").values()))),
                                                 " | ".join("%.2f" % (100 * float(np.mean([q[x][rt]["f1"] for x in q]))) for rt in rts)))
        else:
            L.append("| %s | — | 未完成 | %s |" % (k, " | ".join("—" for _ in rts)))
    L += ["", "| 比较 | 题数 | ΔF1（百分点） | 95%% 区间（bootstrap） | p（符号检验） | p（置换检验） | 变好 / 变差 | 检索器 + / − | 各检索器 ΔF1（%s） |" % "、".join(PE.LABEL[r] for r in rts),
          "|---|---|---|---|---|---|---|---|---|"]
    for a, b in PAIRS:
        if a in sc and b in sc:
            c = P.compare(sc[a], sc[b], "f1", rts)
            pp = perm_p(sc[a], sc[b])
            L.append("| %s − %s | %d | %+.2f | [%+.2f, %+.2f] | %.3g | %.3g | %d / %d | %d / %d | %s |" % (
                a, b, c["n"], c["mean"], c["lo"], c["hi"], c["p_sign"], pp, c["up"], c["down"], c["pos"], c["neg"], " / ".join("%+.2f" % x for x in c["per"])))
        else:
            L.append("| %s − %s | — | 未完成 | | | | | | |" % (a, b))
    return L + [""]


def prompt_diff():
    from qcover import config as C
    d = C.resources_dir() / "prompts"
    a = (d / (BASE_VERSION + ".yaml")).read_text(encoding="utf-8").splitlines()
    b = (d / (VERSION + ".yaml")).read_text(encoding="utf-8").splitlines()
    return list(difflib.unified_diff(a, b, "resources/prompts/%s.yaml" % BASE_VERSION, "resources/prompts/%s.yaml" % VERSION, lineterm=""))


def call_row(lab, p, prefix):
    import batch_full as BF
    if not p.exists():
        return "| %s | — | — | — | — |" % lab
    c = H.all_calls(p)
    un = [x for x in c if not x[3]]
    return "| %s | %d / %d | %d | %d | $%.4f |" % (lab, len(un), len(c) - len(un), sum(x[0] for x in un), sum(x[1] for x in un), BF.cost_of([(p, prefix)]))


def run_report():
    import batch_nq as N
    import dense_v4 as D
    import retrieval_budget as RB
    e = json.loads((OUT / "estimate.json").read_text(encoding="utf-8")) if (OUT / "estimate.json").exists() else None
    L = ["# N1（无 query 消融，基于 V4-500，2wiki）", "",
         "代码：`experiments/n1_v4.py`；prompt：`resources/prompts/%s.yaml`；结果在 `runs/n1_v4/2wiki/`（git 忽略）。只列数字，不作结论。" % VERSION, "",
         "- 设置：与 V4-500（`reports/heldout/2wiki.md`）完全相同的区域（B = 123，500 批，区域顺序累积）、区域段落 Π(S)、区域三元组（含中枢三元组）、refiner 模型（QCOVER_REFINE，输出上限 8192，8 并发）、"
         "batch-v3-direct 的动作空间与写入规则（insert / replace、同义判重为无变化、不同关系合并、replace 经 old_fact 校验、证据须逐字引用段落）；唯一区别是不提供 query set（prompt 换成 %s，"
         "改动不带 qid，old_fact 判定时的问题为空串）。" % VERSION,
         "- 改动上限：每个区域沿用 V4-500 在同一区域的上限 min(120, max(30, n))，n 为 V4-500 该区域去重后的题数。",
         "- 编辑精度：edit-v1-nq，随机 50 条被接受的改动（种子 %d）。dev 可恢复缺失事实（two_level.facts 的 dev 部分）："
         "写入 = 该 run 新增的边或改动的关系中有一条两端对上该缺失事实的两端（规则同 (Q) 的命中）；写入且正确 = 其中有一条经 edit-v1-nq（对照该事实的段落）判为 correct。" % SEED,
         "- 评测：bench 1000（dev 500 + test 500），topN 10 五检索器 + topN 20 SimpleGraph、ToG；读者修正 + equiv-v1（topN 20 判对按 EM）；失败的阅读调用重跑至多 %d 轮，仍失败的剔除；"
         "逐题合并，10000 次配对 bootstrap（种子 %d），p 为符号检验；另加配对置换检验（逐题差随机翻号 %d 次，种子 %d，双侧，p = (1 + #{|均值*| ≥ |均值|}) / (1 + %d)）。" % (RB.MAX_RERUN, SEED, N_PERM, SEED, N_PERM),
         "- 对照行：original 同最终报告（dense_v4.kg_rows_ds）；V4-500 = `runs/heldout/2wiki/eval/V4-500/{dev,test}@*`；(Q-heldout) = dev 题用 (Q-test)、test 题用 (Q-dev)（`runs/heldout/2wiki/eval/Qtest/dev@*`、`Qdev/test@*`）。", ""]
    if e:
        L += ["## 0. 运行前估计（守卫上限 $%.2f）" % LIMIT_USD, ""]
        L += H.est_lines(e, "估计依据：refine = V4-500 的 refine 调用（含命中缓存的）全部计价，输入按「段落 + 三元组字符 /（段落 + 三元组 + 问题字符）」= %.3f 缩放，输出同 V4-500（上限相同），耗时同 V4-500 refine；"
                            "old_fact = V4-500 的 old_fact 调用全部计价；编辑判定同 V4-500；命中判定 = V4-500 命中事实的三元组数 %d × 2 × 每条判定费用；"
                            "评测 = V4-500 同 split、同 topN 的评测（费用、耗时）；读者修正按每（题, 检索器）对费用 × 1000 × 7。" % (e["refine"]["context_share"], e["hit_triples_v4"]))
    L += ["## 1. prompt：batch-v3-direct → %s 的完整 diff" % VERSION, "", "```diff"] + prompt_diff() + ["```", ""]
    rd = rdir()
    if (rd / "summary.json").exists():
        recs, edits, _kg = D.load_run(rd)
        recs4, edits4, _kg4 = D.load_run(V4_RD)
        nq = Counter(int(q["region"]) for q in _jsonl(H.V4OUT / "dense" / "questions_dedup.jsonl"))
        lim = {"%s-r%d" % (G1, r): H.limit(nq.get(int(r), 0)) for r in H.sample()["regions"]}
        lim4 = {"%s-r%d" % (H.G, r): H.limit(nq.get(int(r), 0)) for r in H.sample()["regions"]}
        T, _vol = D.refine_tables([("N1", edits, recs, lim, 0), ("V4-500", edits4, recs4, lim4, sum(nq.values()))])
        L += ["## 2. refine", "", "（N1 的「题数」为 0：不提供 query；上限与 V4-500 同区域相同。）", ""] + T + ["", "达改动上限 = 该批提出的改动数 ≥ 该批的改动上限。", ""]
        for lab, rr in (("N1", recs), ("V4-500", recs4)):
            L.append("- %s：refine 调用 %d 次（缓存 %d），截断 %d 次，解析重试 %d 次，解析失败的批 %d。" % (
                lab, sum(r["llm_calls"] for r in rr), sum(r["llm_cached"] for r in rr), sum(r.get("llm_truncated", 0) for r in rr),
                sum(r.get("llm_parse_failed", 0) for r in rr), sum(1 for r in rr if r["parse_status"] != "ok")))
        al = OUT / G1 / "alignment.json"
        if al.exists():
            x = json.loads(al.read_text(encoding="utf-8"))
            L.append("- N1 向量对齐校验：edge_list %d、向量行 %d、faiss %d、KG 关系边 %d；新增 / 改动边 %d 条，最大绝对差 %.2e；%s。" % (
                x["edge_list"], x["rows"], x["faiss"], x["kg_relation_edges"], x["changed"], x["max_abs_diff"], "通过" if x["ok"] else "未通过"))
        for lab, p in (("N1", OUT / G1 / "edit_judge.jsonl"), ("V4-500", H.V4OUT / H.G / "edit_judge.jsonl")):
            v = N.verdicts(_jsonl(p) if p.exists() and p.stat().st_size else [])
            L.append("- %s edit-v1-nq 精度（随机 50 条被接受的改动，种子 %d）：correct %d、incorrect %d、unknown %d；精度 %s。" % (
                lab, SEED, v["correct"], v["incorrect"], v["unknown"], "%.1f%%" % (100 * v["precision"]) if v["precision"] is not None else "—"))
        if done("hits"):
            for lab in ("N1", "V4-500"):
                w, ok, nd = hit_counts(lab)
                L.append("- %s dev 可恢复缺失事实（共 %d 条）命中：写入 %d / 写入且正确 %d。" % (lab, nd, w, ok))
        L += ["", "| 调用 | 调用：未命中缓存 / 命中缓存 | 输入 token（未命中缓存） | 输出 token（未命中缓存） | 费用 |", "|---|---|---|---|---|",
              call_row("N1 refine", rd / "llm_attempts.jsonl", "QCOVER_REFINE"), call_row("N1 old_fact 判定", rd / "attempts.jsonl", "QCOVER_JUDGE"),
              call_row("V4-500 出题", H.V4OUT / "dense" / "gen" / "attempts.jsonl", "QCOVER_JUDGE"),
              call_row("V4-500 refine", V4_RD / "llm_attempts.jsonl", "QCOVER_REFINE"), call_row("V4-500 old_fact 判定", V4_RD / "attempts.jsonl", "QCOVER_JUDGE"), ""]
    cx = ctx()
    L += ["## 3. 下游（读者修正 + equiv-v1）", "",
          "F1 为读者修正后的 F1；逐题合并 = 每题对各检索器等权平均后对题取均值（只取全部检索器都有结果的题）；Δ 为逐题差的均值（百分点），只取两边都进入统计的题。", ""]
    for t in (10, 20):
        L += ["### topN %d" % t, ""]
        for title, splits in SETS:
            L += table(title, set_rows(cx, splits, t), cx, t)
    for sp, t, _r in jobs():
        p = eval_dir(sp, t) / "attempts.jsonl"
        ca = H.all_calls(p) if p.exists() else []
        L.append("- 评测 N1 %s@%d 的阅读调用：%d 次，命中缓存 %d。" % (sp, t, len(ca), sum(x[3] for x in ca)))
    L += ["", "阅读修正时找不到修正回复的输出数：%s。" % ("；".join("%s %d" % kv for kv in sorted(cx.missing.items()) if kv[1]) or "0"), "", "失败调用重跑："]
    for sp, t, _r in jobs():
        d = eval_dir(sp, t)
        st = RB.rerun_state(d) if d.exists() else {"rounds": []}
        L.append("- N1 %s@%d：%s。" % (sp, t, "；".join("第 %d 轮 %d 对 / %d 题" % (x["round"], x["pairs"], x["questions"]) for x in st["rounds"]) or "无失败调用"))
    c = costs()
    L += ["", "## 4. 费用与耗时", "", "| 项 | 费用 |", "|---|---|"] + ["| %s | $%.4f |" % kv for kv in c.items()] + ["| **合计** | **$%.4f** |" % sum(c.values()), ""]
    if e:
        L.append("运行前估计：$%.2f（上界 ×1.3 $%.2f），约 %.1f 小时（上界 %.1f）。" % (e["total"], e["upper"], e["hours"], e["hours_upper"]))
    tm = _jsonl(OUT / "timing.jsonl") if (OUT / "timing.jsonl").exists() else []
    if tm:
        L.append("实际耗时：%s；合计 %.2f 小时。" % ("；".join("%s %.2f 小时" % (x["stage"], x["seconds"] / 3600) for x in tm), sum(x["seconds"] for x in tm) / 3600))
    seg = stopped_segments(tm)
    if seg:
        L += ["", "运行中断（停下的运行；耗时为未写入上面耗时的部分）：%s；含这些段的总耗时 %.2f 小时。" % (
            "；".join("%s → %s（%.2f 小时）" % (a, b, s / 3600) for a, b, s in seg), (sum(x["seconds"] for x in tm) + sum(s for _a, _b, s in seg)) / 3600)]
        L += INTERRUPTIONS
    return L + [""]


# what happened on the stopped runs of this experiment (2026-11-17), for the report
INTERRUPTIONS = [
    "- 第 1 次运行（13:10 起）：refine 做到第 480 批时 DeepInfra 返回 402（余额不足），守卫停下；此前第 1–479 批完成，花费 $1.6929。",
    "- 第 2 次运行（换 key 后，16:23 起）：新 key 无效（401 invalid_api_key），第 480–500 批共 21 批记为 api_error，refine 仍写出了完成标记"
    "（上面第一个「refine 0.03 小时」即此段）；rebuild 的 embedding 同样 401，停下。",
    "- 回退：refine 的完成产物（summary.json、kg_after、changes、export）移到 `runs/n1_v4/2wiki/N1/runs/N1/_finish_401/`，从 ckpt_000450 续跑；"
    "第 451–479 批读缓存，第 480–500 批重新请求，500 批全部解析成功（上面第二个「refine 0.16 小时」）。",
    "- 失败的调用（402 1 次、401 21 次、超时 2 次）不计费，也不计入第 2 节调用表（表中只计成功的调用；命中缓存 60 = 两次续跑各重放第 451–479 批等 30 次）。"
    "第 2 节「refine 调用 504 次（缓存 30）」按最终 500 批的记录统计。",
]


def stopped_segments(tm=()):
    """[(start, stop, seconds)] for every '== n1 start' in run.log followed by '== n1 stopped'; seconds = the segment's
    wall time less the stages of timing.jsonl (`tm`) that ended inside it (those are already in the timing line)."""
    import datetime as dt
    p = OUT / "run.log"
    if not p.exists():
        return []
    out, start = [], None
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("== n1 start "):
            start = line[len("== n1 start "):].strip()
        elif line.startswith("== n1 stopped ") and start:
            stop = line[len("== n1 stopped "):].strip()
            if stop.startswith(start[:10]):
                f = "%Y-%m-%d %H:%M:%S"
                s = (dt.datetime.strptime(stop, f) - dt.datetime.strptime(start, f)).total_seconds()
                s -= sum(x["seconds"] for x in tm if start <= x["end"] <= stop)
                if not out or out[-1][0] != start:
                    out.append((start[11:], stop[11:], s))
            start = None
    return out


def report():
    import chain_check as C
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with C.NetGuard() as g:
        L = run_report()
    L += ["生成本报告时的联网连接尝试：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "2wiki_n1.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "estimate":
        estimate()
    elif cmd in STAGES or cmd == "post":
        stage(cmd)
    elif cmd == "run":
        run()
    elif cmd == "status":
        status()
    elif cmd == "report":
        report()
    else:
        raise SystemExit("usage: n1_v4.py estimate | run | status | report")


if __name__ == "__main__":
    main()
