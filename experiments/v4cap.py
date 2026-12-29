"""V4-500-cap, 2wiki: V4-500 (heldout_half) refined again with a larger output limit and a looser edit limit. Everything
else is V4-500's -- the regions (B500 = 123, 500 batches, cumulative), the region passages, the region triples (hub
triples included), the deduplicated questions (not generated again), batch-v3-direct, V2m's write rules (existing_pair
"merge", replace checked by old_fact), DeepSeek V4.1 Flash, 8 workers. Two changes: output limit min(32768, the model's
maximum output on DeepInfra) and edit limit min(240, max(30, n)), n = the region's deduplicated questions. Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/v4cap.py diag       # offline: truncation diagnosis (V4-500)
    PYTHONPATH=src:third_party:experiments python experiments/v4cap.py estimate   # offline: cost and time
    PYTHONPATH=src:third_party:experiments python experiments/v4cap.py run        # every stage, guarded (LIMIT_USD)
    PYTHONPATH=src:third_party:experiments python experiments/v4cap.py report     # offline: reports/heldout/2wiki_v4cap.md

Truncation diagnosis (diag_run): a batch is cut when the reply its record used ended with finish_reason "length"
(heldout_trunc's rule). A question id is dd-r<region>-g<group>-<k>; a batch's groups are the distinct groups of its
questions in prompt order; an edit belongs to the group of its qid. Per cut batch: edits parsed, edit limit, groups,
the position of the last group with an edit; groups after it got no edit. Estimate of the groups left without any edit
by the cut: those groups, less what the uncut batches leave at their end anyway (their mean share of groups after the
last group with an edit, times the cut batches' groups).
Refine: action_v2's stage_refine / stage_rebuild / stage_judge as V4-500 ran them, group "V4c", batch_nq.max_tokens
patched to MAX_OUT, QCOVER_HTTP_TIMEOUT raised for the refine stage (a 32768-token reply takes longer than 120 s). A batch
whose call ends in an API error stops the stage before run.finish (no summary.json; resumable from the last checkpoint).
Dev recoverable missing facts, edit precision, evaluation, reader correction, statistics: as n1_v4 (bench 1000; the
paired permutation test). N1, V4-500, original and (Q-heldout) rows are read, not run again.
Guard: the money of every call under OUT against LIMIT_USD; a 401 / 402 / 403 in any log of the run stops it at once.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

os.environ.setdefault("DQ_SETTING", "2wiki")
if os.environ["DQ_SETTING"] != "2wiki":
    raise SystemExit("v4cap: 2wiki only")

from qcover import config  # noqa: E402

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import heldout_half as H  # noqa: E402
import n1_v4 as N1  # noqa: E402

OUT = REPO / "runs" / "v4cap" / "2wiki"
REP = config.reports_dir() / "heldout"
G = "V4c"
LABEL = "V4-500-cap"
VERSION = "batch-v3-direct"
CAP_HI = 240                                            # edit limit min(CAP_HI, max(30, n))
WANT_OUT = 32768
MODEL_MAX_OUT = 393216                                  # DeepInfra GET /models/deepseek-ai/DeepSeek-V4.1-Flash: max_output_tokens (2026-11-17)
MAX_OUT = min(WANT_OUT, MODEL_MAX_OUT)
REFINE_HTTP_TIMEOUT = 1800                              # seconds, the refine stage only
LIMIT_USD = 8.0
SEED = config.seed()
STAGES = ("refine", "rebuild", "judge", "hits")
V4_RD = N1.V4_RD
AUTH_ERR = re.compile(rb"Error code: 40[123]")
_jsonl = H._jsonl


def limit(n):
    return min(CAP_HI, max(30, n))


# ---------------------------------------------------------------- items, patch
def items():
    """V4-500's items (region order, questions, passages, triples) with this run's edit limit."""
    import dense_v4 as D
    H.v4()
    out = []
    for it in D.items(H.sample(), None, H.G):
        n = len(it["qids"])
        assert it["max_edits"] == H.limit(n), (it["key"], it["max_edits"], n)
        out.append(dict(it, key="%s-r%d" % (G, it["meta"]["region"]), max_edits=limit(n), meta=dict(it["meta"], v4_limit=H.limit(n))))
    return out


def stop_on_api_error():
    """A batch record with an API error ends the stage before run.finish (no completion marker)."""
    from qcover.refine import batch as BB
    orig = BB.BatchRun._record
    if getattr(orig, "_v4cap", False):
        return

    def rec(self, i, prop, *a, **k):
        r = orig(self, i, prop, *a, **k)
        if r.get("parse_status") == "api_error":
            raise SystemExit("refine batch %s: api_error (%s); stopped before finish" % (r.get("qid"), str(r.get("error"))[:160]))
        return r
    rec._v4cap = True
    BB.BatchRun._record = rec


def patch():
    """action_v2 with its paths under OUT, group V4c (V2m's write rules) on items(), batch-v3-direct, output MAX_OUT."""
    import action_v2 as A
    import batch_nq as NQ
    assert A.DS == "2wiki"
    A.OUT = OUT
    A.VERSION = VERSION
    A.DENSE = {G: "merge"}
    A.MODES = dict(A.GROUPS, **A.DENSE)
    A.GLAB[G] = LABEL
    A.LIMITS["dense"] = LIMIT_USD
    A.dense_items = lambda gg, s=None, text=None: items()
    A.spent = lambda sc="v2": guard()[0]
    NQ.max_tokens = lambda setting: MAX_OUT
    stop_on_api_error()
    return A


def rdir():
    return OUT / G / "runs" / G


# ---------------------------------------------------------------- 0. truncation diagnosis (offline)
def group_of(qid):
    m = re.search(r"-g(\d+)-\d+$", qid or "")
    return int(m.group(1)) if m else None


def diag_run(rd, lim_fn):
    """Per batch of a run: cut or not, edits parsed, limit, groups, last group with an edit; and the totals."""
    import heldout_trunc as T
    recs = _jsonl(rd / "queries.jsonl")
    calls = T.calls_of(rd, {r["qid"] for r in recs})
    rows, tail_share, ordered, n_uncut = [], [], 0, 0
    speed = []
    for r in recs:
        cs = calls.get(r["qid"], [])
        for a in cs:
            u = a.get("usage") or {}
            if a.get("finish_reason") == "length" and not a.get("cached") and (a.get("latency_s") or 0) > 0:
                speed.append(u.get("completion_tokens", 0) / a["latency_s"])
        qids = r.get("batch_qids") or []
        groups = list(dict.fromkeys(g for g in (group_of(q) for q in qids) if g is not None))
        ed = r.get("edits") or []
        eg = [group_of(e.get("qid")) for e in ed]
        with_edit = {g for g in eg if g is not None}
        pos = [groups.index(g) + 1 for g in eg if g in groups]
        last = max(pos) if pos else 0
        cut = bool(cs) and cs[-1].get("finish_reason") == "length" and r.get("parse_status") == "ok"
        row = dict(key=r["qid"], questions=len(qids), groups=len(groups), limit=lim_fn(len(qids)), parsed=len(ed),
                   ok=sum(1 for e in ed if e.get("status") == "ok"), last=last, after=len(groups) - last,
                   zero=sum(1 for g in groups if g not in with_edit), unattributed=sum(1 for g in eg if g not in groups),
                   cut=cut, failed=r.get("parse_status") != "ok", trunc_calls=r.get("llm_truncated", 0), calls=r.get("llm_calls", 0),
                   completion=cs[-1].get("usage", {}).get("completion_tokens", 0) if cs else 0)
        rows.append(row)
        if not cut and not row["failed"] and groups:
            n_uncut += 1
            tail_share.append(row["after"] / len(groups))
            ordered += all(a <= b for a, b in zip(pos, pos[1:]))
    cut_rows = [x for x in rows if x["cut"]]
    share = float(np.mean(tail_share)) if tail_share else 0.0
    tot = dict(batches=len(rows), calls=sum(x["calls"] for x in rows), trunc_calls=sum(x["trunc_calls"] for x in rows),
               batches_with_trunc=sum(1 for x in rows if x["trunc_calls"]), cut=len(cut_rows), failed=sum(1 for x in rows if x["failed"]),
               cut_questions=sum(x["questions"] for x in cut_rows), cut_groups=sum(x["groups"] for x in cut_rows),
               cut_parsed=sum(x["parsed"] for x in cut_rows), cut_ok=sum(x["ok"] for x in cut_rows), cut_limit=sum(x["limit"] for x in cut_rows),
               cut_at_limit=sum(1 for x in cut_rows if x["parsed"] >= x["limit"]), cut_after=sum(x["after"] for x in cut_rows),
               cut_zero=sum(x["zero"] for x in cut_rows), uncut_tail_share=share, uncut=n_uncut, uncut_ordered=ordered,
               groups_all=sum(x["groups"] for x in rows), zero_all=sum(x["zero"] for x in rows),
               lost_groups_est=max(0.0, sum(x["after"] for x in cut_rows) - share * sum(x["groups"] for x in cut_rows)),
               cut_speed_median=float(np.median(speed)) if speed else None, cut_speed_p10=float(np.percentile(speed, 10)) if speed else None)
    return rows, tot


def diag():
    rows, tot = diag_run(V4_RD, H.limit)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diag_v4500.json").write_text(json.dumps(dict(totals=tot, rows=rows), indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(tot, indent=1, ensure_ascii=False))
    return rows, tot


# ---------------------------------------------------------------- stages
def done_judge(p):
    if not p.exists():
        return False
    rows = _jsonl(p) if p.stat().st_size else []
    return all(r.get("verdict") is not None for r in rows)


def hit_dir():
    return OUT / "hits" / G


def stage_hits():
    """edit-v1-nq on every written triple of V4-500-cap matching a dev recoverable missing fact (n1_v4's rule)."""
    import batch_nq as N
    from qcover.io import data as qdata
    text = qdata.load_retrieval_data("2wiki")["text_dict"]
    dev = N1.dev_facts()
    fq = {f["qid"]: f for f in dev}
    od = hit_dir()
    todo = [(dict(key="%s|hit|%s|%s" % (LABEL, q, "|".join(t)), kind="hit", group=LABEL, qid=q, edit="Insert the fact: (%s, %s, %s)" % tuple(t),
                  question="", passages=[text[p] for p in fq[q]["passage_ids"] if p in text]), N.JUDGE_NQ)
            for q, ts in sorted(N1.fact_hits(rdir(), dev).items()) for t in ts]
    od.mkdir(parents=True, exist_ok=True)
    if todo:
        N.stage_judge("2wiki", out=od, todo=todo)
    else:
        (od / "edit_judge.jsonl").write_text("", encoding="utf-8")


def hit_counts(p):
    """(facts written, facts written with a triple judged correct) of a hit judge file."""
    rows = _jsonl(p) if p.exists() and p.stat().st_size else []
    return len({r["qid"] for r in rows}), len({r["qid"] for r in rows if r["verdict"] == "correct"})


def stage(st):
    if st in ("refine", "rebuild", "judge"):
        getattr(patch(), "stage_" + st)(G)
    elif st == "hits":
        stage_hits()
    elif st == "post":
        stage_post()


def judge_file(st):
    return {"judge": OUT / G / "edit_judge.jsonl", "hits": hit_dir() / "edit_judge.jsonl"}.get(st)


def done(st):
    if st == "refine":
        return (rdir() / "summary.json").exists()
    if st == "rebuild":
        p = OUT / G / "alignment.json"
        return p.exists() and json.loads(p.read_text())["ok"]
    return done_judge(judge_file(st))


def jobs():
    return N1.jobs()


def eval_dir(sp, t):
    return OUT / "eval" / G / ("%s@%d" % (sp, t))


def export():
    return OUT / G / "export_fixed"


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
    parts = [("%s refine" % LABEL, rd / "llm_attempts.jsonl", "QCOVER_REFINE"), ("%s old_fact 判定" % LABEL, rd / "attempts.jsonl", "QCOVER_JUDGE"),
             ("%s 编辑判定（edit-v1-nq，50 条）" % LABEL, OUT / G / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE"),
             ("dev 可恢复缺失事实命中判定（edit-v1-nq，%s）" % LABEL, hit_dir() / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]
    parts += [("评测 %s %s@%d" % (LABEL, sp, t), eval_dir(sp, t) / "attempts.jsonl", PE.READER_ENV) for sp, t, _r in jobs()]
    parts += [("读者修正 + equiv-v1", a, PE.READER_ENV) for a in sorted(post_root().glob("post*/reader_fix*/attempts.jsonl"))]
    parts += [("读者修正 + equiv-v1", a, "QCOVER_JUDGE") for a in sorted(post_root().glob("post*/equiv*/attempts.jsonl"))]
    return parts


def costs():
    return H.costs(cost_parts())


def guard():
    return sum(costs().values()), LIMIT_USD


# ---------------------------------------------------------------- estimate (offline)
def estimate():
    """Refine from V4-500's calls (all priced, cached ones included): an uncut batch costs what its V4-500 calls cost (the
    same prompt; its limit only changes when n > 120); a cut batch is one call with V4-500's prompt tokens and an output of
    max(its cut output, tokens per parsed edit x new limit x the uncut batches' mean share of the limit used in the 120
    bin), at most MAX_OUT; the ceiling row: every cut batch writes its new limit (at most MAX_OUT). Hours: V4-500's refine
    hours x output ratio. old_fact: V4-500's old_fact calls x output ratio. Edit judge: V4-500's; hit judge: N1's V4-500
    hit judge money x 1.5. Evaluation and post: N1's actual money and hours (the same bench, the same jobs)."""
    import batch_full as BF
    import dense_v4 as D
    import heldout_trunc as T
    q_in, q_out = D.BB_price("QCOVER_REFINE")
    j_in, j_out = D.BB_price("QCOVER_JUDGE")
    rows, tot = diag_run(V4_RD, H.limit)
    calls = T.calls_of(V4_RD, {x["key"] for x in rows})
    full = defaultdict(list)
    for a in _jsonl(V4_RD / "llm_attempts.jsonl"):
        if a.get("status") == "ok":
            full[a["key"]].append(a)
    share = [min(x["parsed"], x["limit"]) / x["limit"] for x in rows if not x["cut"] and not x["failed"] and x["limit"] == 120]
    r120 = float(np.mean(share)) if share else 1.0
    tin = tout = tout_ceil = old_out = 0
    for x in rows:
        nl = limit(x["questions"])
        if x["cut"]:
            cs = calls[x["key"]]
            u = cs[-1].get("usage") or {}
            tpe = u.get("completion_tokens", 0) / max(1, x["parsed"])
            out_c = min(MAX_OUT, max(u.get("completion_tokens", 0), tpe * nl * r120))
            tin += (cs[0].get("usage") or {}).get("prompt_tokens", 0)
            tout += out_c
            tout_ceil += min(MAX_OUT, tpe * nl)
        else:
            for a in full[x["key"]]:
                u = a.get("usage") or {}
                tin += u.get("prompt_tokens", 0)
                tout += u.get("completion_tokens", 0)
                tout_ceil += u.get("completion_tokens", 0)
        old_out += sum((a.get("usage") or {}).get("completion_tokens", 0) for a in full[x["key"]])
    ratio, ratio_ceil = tout / max(1, old_out), tout_ceil / max(1, old_out)
    refine_usd = (tin * q_in + tout * q_out) / 1e6
    ceil_usd = (tin * q_in + tout_ceil * q_out) / 1e6
    tm = {x["stage"]: x["seconds"] for x in _jsonl(H.OUT / "timing.jsonl")}
    oa = H.all_calls(V4_RD / "attempts.jsonl")
    old_fact = N1.priced(oa, j_in, j_out) * ratio
    judge = BF.cost_of([(H.V4OUT / H.G / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")])
    hits = 1.5 * BF.cost_of([(N1.OUT / "hits" / "V4-500" / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")])
    n1c = N1.costs()
    n1t = {x["stage"]: x["seconds"] for x in _jsonl(N1.OUT / "timing.jsonl")}
    rows_e = [("%s refine" % LABEL, refine_usd, tm["refine"] / 3600 * ratio), ("%s old_fact 判定" % LABEL, old_fact, 0.0),
              ("%s 编辑判定（edit-v1-nq，50 条）" % LABEL, judge, 0.01), ("dev 可恢复缺失事实命中判定（%s）" % LABEL, hits, 0.01)]
    rows_e += [("评测 %s %s@%d" % (LABEL, sp, t), n1c["评测 N1 %s@%d" % (sp, t)], n1t["eval N1 %s@%d" % (sp, t)] / 3600) for sp, t, _r in jobs()]
    rows_e += [("读者修正 + equiv-v1", n1c["读者修正 + equiv-v1"], n1t["post"] / 3600)]
    out = dict(rows=rows_e, total=sum(r[1] for r in rows_e), hours=sum(r[2] for r in rows_e), limit=LIMIT_USD, refine_tokens_in=int(tin),
               refine_tokens_out=int(tout), refine_tokens_out_ceiling=int(tout_ceil), v4_tokens_out=int(old_out), output_ratio=ratio, r120=r120,
               ceiling_refine_usd=ceil_usd, ceiling_total=sum(r[1] for r in rows_e) - refine_usd + ceil_usd + old_fact * (ratio_ceil / max(ratio, 1e-9) - 1),
               max_out=MAX_OUT, cut_batches=tot["cut"])
    out["upper"], out["hours_upper"] = out["total"] * 1.3, out["hours"] * 1.3
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "estimate.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1, ensure_ascii=False, default=float))
    for r in rows_e:
        print("%-44s $%.4f %.2f h" % r)
    return out


# ---------------------------------------------------------------- run (guarded)
def log_paths():
    return [p for _n, p, _pr in cost_parts()] + [OUT / "run.log", rdir() / "embed_attempts.jsonl", rdir() / "run.log"]


def log_sizes():
    return {p: (p.stat().st_size if p.exists() else 0) for p in log_paths()}


def new_auth_error(mark):
    """A 401 / 402 / 403 written to one of the run's logs after the mark (sizes); new logs count from 0."""
    for p in log_paths():
        n = mark.get(p, 0)
        if p.exists() and p.stat().st_size > n:
            with open(p, "rb") as fh:
                fh.seek(n)
                m = AUTH_ERR.search(fh.read())
                if m:
                    return m.group(0).decode()
    return None


def _watch(p, what, mark):
    t_last = t_guard = 0.0
    while p.poll() is None:
        time.sleep(5)
        why = None
        err = new_auth_error(mark)
        if err:
            why = "a call got %s" % err
        elif time.time() - t_guard > 30:
            t_guard = time.time()
            s, lim = guard()
            (OUT / "spent.txt").write_text("%.4f\n" % s, encoding="utf-8")
            why = "spent $%.4f > $%.2f" % (s, lim) if s > lim else None
            if time.time() - t_last > 300:
                t_last = time.time()
                print("%s %s: spent $%.4f" % (time.strftime("%F %T"), what, s), flush=True)
        if why:
            p.terminate()
            (OUT / "STOPPED").write_text("%s in %s\n" % (why, what), encoding="utf-8")
            raise SystemExit("stopped: %s in %s" % (why, what))
    err = new_auth_error(mark)
    if err:
        (OUT / "STOPPED").write_text("a call got %s in %s\n" % (err, what), encoding="utf-8")
        raise SystemExit("stopped: a call got %s in %s" % (err, what))


def _timing(st, t0):
    with open(OUT / "timing.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(stage=st, seconds=round(time.time() - t0, 1), end=time.strftime("%F %T"))) + "\n")


def _aside(p):
    """A judge file with failed verdicts is moved aside (its good calls replay from the cache)."""
    if p is not None and p.exists() and not done_judge(p):
        dest = p.with_name("%s.failed-%s" % (p.name, time.strftime("%Y%m%d-%H%M%S")))
        shutil.move(str(p), str(dest))
        print("moved aside %s (failed verdicts)" % dest, flush=True)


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
    me = str(Path(__file__))
    for st in STAGES:                                  # one stage at a time (no two DeepInfra jobs at once)
        if done(st):
            continue
        _aside(judge_file(st))
        env = dict(os.environ, DQ_SETTING="2wiki")
        if st == "refine":
            env["QCOVER_HTTP_TIMEOUT"] = str(REFINE_HTTP_TIMEOUT)
        print("%s %s" % (time.strftime("%F %T"), st), flush=True)
        t0, mark = time.time(), log_sizes()
        p = subprocess.Popen([sys.executable, me, st], cwd=REPO, env=env)
        _watch(p, st, mark)
        if p.returncode or not done(st):
            raise SystemExit("stage %s failed (rc %s)" % (st, p.returncode))
        _timing(st, t0)
    for sp, t, r in jobs():                            # one evaluation job at a time
        d, job = eval_dir(sp, t), "%s %s@%d" % (LABEL, sp, t)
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
        p = subprocess.Popen([sys.executable, me, "post"], cwd=REPO, env=dict(os.environ, DQ_SETTING="2wiki"))
        _watch(p, "post", mark)
        if p.returncode:
            raise SystemExit("post failed (rc %d)" % p.returncode)
        _timing("post", t0)
    print("%s done, spent $%.4f of $%.2f" % (time.strftime("%F %T"), *guard()), flush=True)


def status():
    import batch_nq as N
    print(json.dumps(dict(stages={s: done(s) for s in STAGES}, eval={"%s@%d" % (sp, t): N.eval_ok(eval_dir(sp, t)) for sp, t, _r in jobs()},
                          post=post_done(), guard=guard(), costs=costs()), indent=1, ensure_ascii=False, default=float))


# ---------------------------------------------------------------- report (offline)
ROWS = ["original", "(Q-heldout)", "V4-500", "N1", LABEL]
PAIRS = [(LABEL, "N1"), (LABEL, "V4-500"), (LABEL, "original"), (LABEL, "(Q-heldout)")]
SETS = N1.SETS


def ctx():
    import batch_nq as N
    cx = N1.ctx()
    cx.fix.update(N.n1_fixes(post_root()))
    cx.jd.update(N.n1_judged(post_root()))
    return cx


def cap_rows(cx, sp, t):
    from qcover.refine import guard_eval as GE
    d = eval_dir(sp, t)
    return cx.corr(GE.read_results(d / "results.jsonl"), "%s %s@%d" % (LABEL, sp, t)) if (d / "summary.json").exists() else None


def set_rows(cx, splits, t):
    out = N1.set_rows(cx, splits, t)
    parts = [cap_rows(cx, sp, t) for sp in splits]
    if all(p is not None for p in parts):
        m = {}
        for p in parts:
            m = H.merge_folds(m, p)
        out[LABEL] = m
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
            pp = N1.perm_p(sc[a], sc[b])
            L.append("| %s − %s | %d | %+.2f | [%+.2f, %+.2f] | %.3g | %.3g | %d / %d | %d / %d | %s |" % (
                a, b, c["n"], c["mean"], c["lo"], c["hi"], c["p_sign"], pp, c["up"], c["down"], c["pos"], c["neg"], " / ".join("%+.2f" % x for x in c["per"])))
        else:
            L.append("| %s − %s | — | 未完成 | | | | | | |" % (a, b))
    return L + [""]


def diag_lines(runs):
    """The truncation diagnosis of each (label, rows, totals) side by side."""
    labs = [lab for lab, _r, _t in runs]
    T = {lab: t for lab, _r, t in runs}
    L = ["| 项 | %s |" % " | ".join(labs), "|---|%s" % ("---|" * len(labs))]

    def row(name, f):
        L.append("| %s | %s |" % (name, " | ".join(f(T[lab]) for lab in labs)))
    row("批数 / refine 调用（含解析重试）", lambda t: "%d / %d" % (t["batches"], t["calls"]))
    row("输出被截断的调用 / 有截断调用的批", lambda t: "%d / %d" % (t["trunc_calls"], t["batches_with_trunc"]))
    row("最终采用的回复被截断的批（截断批）/ 无可解析回复的批", lambda t: "%d / %d" % (t["cut"], t["failed"]))
    row("截断批的题数 / 小组数", lambda t: "%d / %d" % (t["cut_questions"], t["cut_groups"]))
    row("截断批：解析出的改动 / 其中 ok / 改动上限之和", lambda t: "%d / %d / %d" % (t["cut_parsed"], t["cut_ok"], t["cut_limit"]))
    row("截断批中解析出的改动数 ≥ 上限的批", lambda t: "%d / %d" % (t["cut_at_limit"], t["cut"]))
    row("截断批：最后一个有改动的小组之后的小组（未得到改动）", lambda t: "%d" % t["cut_after"])
    row("截断批：没有任何改动的小组（全部位置）", lambda t: "%d" % t["cut_zero"])
    row("未截断批：最后一个有改动的小组之后的小组占比（均值）", lambda t: "%.3f（%d 批）" % (t["uncut_tail_share"], t["uncut"]))
    row("未截断批：改动按小组顺序输出的批", lambda t: "%d / %d" % (t["uncut_ordered"], t["uncut"]))
    row("**估计因截断而一条改动都没得到的小组**", lambda t: "**%.0f**" % t["lost_groups_est"])
    row("全部批：没有任何改动的小组 / 小组总数", lambda t: "%d / %d" % (t["zero_all"], t["groups_all"]))
    row("截断调用的输出速度（token/s，中位数 / p10）", lambda t: "%s / %s" % tuple("%.1f" % v if v is not None else "—" for v in (t["cut_speed_median"], t["cut_speed_p10"])))
    return L


def cut_table(rows, n=None):
    cut = [x for x in rows if x["cut"]]
    L = ["| 批 | 题数 | 小组数 | 改动上限 | 截断前解析出的改动（ok） | 最后一个有改动的小组位置 / 小组数 | 之后的小组 | 无改动的小组 |", "|---|---|---|---|---|---|---|---|"]
    for x in cut[:n] if n else cut:
        L.append("| %s | %d | %d | %d | %d（%d） | %d / %d | %d | %d |" % (x["key"], x["questions"], x["groups"], x["limit"], x["parsed"], x["ok"], x["last"], x["groups"], x["after"], x["zero"]))
    return L


def failed_attempts(p):
    """{status: (attempts, seconds waited)} for the attempts in an llm_attempts file that got no reply (status other than ok)."""
    out = {}
    for a in (_jsonl(p) if Path(p).exists() else []):
        st = a.get("status")
        if st != "ok":
            n, s = out.get(st, (0, 0.0))
            out[st] = (n + 1, s + float(a.get("latency_s") or 0))
    return out


def run_report():
    import batch_nq as N
    import dense_v4 as D
    import retrieval_budget as RB
    e = json.loads((OUT / "estimate.json").read_text(encoding="utf-8")) if (OUT / "estimate.json").exists() else None
    L = ["# V4-500-cap（修正截断 + 放宽改动上限，2wiki）", "",
         "代码：`experiments/v4cap.py`；结果在 `runs/v4cap/2wiki/`（git 忽略）。只列数字，不作结论。", "",
         "- 设置：与 V4-500（`reports/heldout/2wiki.md`）完全相同的区域（B = 123，500 批，区域顺序累积）、区域段落、区域三元组（含中枢三元组）、去重后的题集（不重新出题）、"
         "batch-v3-direct、写入规则（insert / replace、同义判重为无变化、不同关系合并、replace 经 old_fact 校验、证据须逐字引用段落）、refiner（QCOVER_REFINE，8 并发）。",
         "- 只改两处：输出上限 8192 → min(32768, 模型最大输出) = %d；改动上限 min(120, max(30, n)) → min(%d, max(30, n))，n 为该区域去重后的题数。"
         "refine 阶段的 HTTP 超时设为 %d 秒（只影响等待时间）。" % (MAX_OUT, CAP_HI, REFINE_HTTP_TIMEOUT),
         "- 模型最大输出：DeepInfra `GET /models/deepseek-ai/DeepSeek-V4.1-Flash` 的 max_output_tokens = %d（`/v1/openai/models` 中 context_length = max_tokens = 1048576）；查询时间 2026-11-17。" % MODEL_MAX_OUT,
         "- 编辑精度、dev 可恢复缺失事实、评测、统计口径同 `reports/heldout/2wiki_n1.md`（bench 1000，读者修正 + equiv-v1，逐题合并，bootstrap 10000（种子 %d），符号检验，置换检验 10000）。"
         "N1、V4-500、original、(Q-heldout) 用已有结果，不重跑。" % SEED,
         "- 截断诊断：截断批 = 最终采用的回复 finish_reason 为 length 的批（规则同 `reports/heldout/truncation.md`）。题号 dd-r<区域>-g<小组>-<k>，一批的小组按题目顺序；改动按其 qid 归到小组。"
         "估计因截断而一条改动都没得到的小组 = 截断批中最后一个有改动的小组之后的小组数 − 未截断批同一占比的均值 × 截断批的小组数（下限 0）。", ""]
    if e:
        L += ["## 0. 运行前估计（守卫上限 $%.2f）" % LIMIT_USD, ""]
        L += H.est_lines(e, "估计依据：refine = V4-500 的 refine 调用（含命中缓存的）全部计价；未截断批同 V4-500；截断批按一次调用计，输入同 V4-500，输出 = max(原截断输出, 每条改动 token × 新上限 × "
                            "未截断的 120 档批平均用掉的上限比例 %.3f)，至多 %d；输出合计 %d token（V4-500 %d，比值 %.2f）；耗时 = V4-500 refine 耗时 × 输出比值。"
                            "old_fact = V4-500 的 old_fact 调用全部计价 × 输出比值；编辑判定同 V4-500；命中判定 = N1 那次 V4-500 命中判定费用 × 1.5；评测与读者修正 = N1 的实际费用与耗时。"
                            "截断批全部写满新上限时：refine $%.4f，合计 $%.2f。" % (e["r120"], MAX_OUT, e["refine_tokens_out"], e["v4_tokens_out"], e["output_ratio"],
                                                                         e["ceiling_refine_usd"], e["ceiling_total"]))
    rows4, tot4 = diag_run(V4_RD, H.limit)
    runs = [("V4-500（修正前）", rows4, tot4)]
    rd = rdir()
    if (rd / "summary.json").exists():
        rowsc, totc = diag_run(rd, limit)
        runs.append(("%s（修正后）" % LABEL, rowsc, totc))
    L += ["## 1. 截断诊断", ""] + diag_lines(runs) + [""]
    L += ["V4-500 的截断批（%d 批，按区域顺序）：" % tot4["cut"], ""] + cut_table(rows4) + [""]
    if len(runs) > 1 and runs[1][2]["cut"]:
        L += ["%s 的截断批（%d 批）：" % (LABEL, runs[1][2]["cut"]), ""] + cut_table(runs[1][1]) + [""]
    if (rd / "summary.json").exists():
        recs, edits, _kg = D.load_run(rd)
        recs4, edits4, _kg4 = D.load_run(V4_RD)
        recsn, editsn, _kgn = D.load_run(N1.rdir())
        nq = Counter(int(q["region"]) for q in _jsonl(H.V4OUT / "dense" / "questions_dedup.jsonl"))
        regs = H.sample()["regions"]
        lim = {"%s-r%d" % (G, r): limit(nq.get(int(r), 0)) for r in regs}
        lim4 = {"%s-r%d" % (H.G, r): H.limit(nq.get(int(r), 0)) for r in regs}
        limn = {"%s-r%d" % (N1.G1, r): H.limit(nq.get(int(r), 0)) for r in regs}
        T, _vol = D.refine_tables([(LABEL, edits, recs, lim, sum(nq.values())), ("V4-500", edits4, recs4, lim4, sum(nq.values())), ("N1", editsn, recsn, limn, 0)])
        L += ["## 2. refine", "", "（N1：无 query，上限同 V4-500；%s：上限 min(%d, max(30, n))，输出上限 %d。）" % (LABEL, CAP_HI, MAX_OUT), ""] + T
        L += ["", "达改动上限 = 该批提出的改动数 ≥ 该批的改动上限。", ""]
        import heldout_trunc as TR
        for lab, rr in ((LABEL, recs), ("V4-500", recs4), ("N1", recsn)):
            L.append("- %s：refine 调用 %d 次（缓存 %d），截断 %d 次，解析重试 %d 次，解析失败的批 %d。" % (
                lab, sum(r["llm_calls"] for r in rr), sum(r["llm_cached"] for r in rr), sum(r.get("llm_truncated", 0) for r in rr),
                sum(r.get("llm_parse_failed", 0) for r in rr), sum(1 for r in rr if r["parse_status"] != "ok")))
        L.append("- 最终采用的回复被截断的批：%s %d，V4-500 %d，N1 %d。" % (LABEL, runs[1][2]["cut"], tot4["cut"], TR.stats(N1.rdir())["final_cut"]))
        for lab, p in ((LABEL, rd / "llm_attempts.jsonl"), ("V4-500", V4_RD / "llm_attempts.jsonl"), ("N1", N1.rdir() / "llm_attempts.jsonl")):
            f = failed_attempts(p)
            L.append("- %s：未得到回复的 refine 尝试（之后重试；等待为各尝试之和，8 并发）%s。" % (
                lab, "；".join("%s %d 次（等待 %.2f 小时）" % (k, n, s / 3600) for k, (n, s) in sorted(f.items())) or "0"))
        al = OUT / G / "alignment.json"
        if al.exists():
            x = json.loads(al.read_text(encoding="utf-8"))
            L.append("- %s 向量对齐校验：edge_list %d、向量行 %d、faiss %d、KG 关系边 %d；新增 / 改动边 %d 条，最大绝对差 %.2e；%s。" % (
                LABEL, x["edge_list"], x["rows"], x["faiss"], x["kg_relation_edges"], x["changed"], x["max_abs_diff"], "通过" if x["ok"] else "未通过"))
        for lab, p in ((LABEL, OUT / G / "edit_judge.jsonl"), ("V4-500", H.V4OUT / H.G / "edit_judge.jsonl"), ("N1", N1.OUT / N1.G1 / "edit_judge.jsonl")):
            v = N.verdicts(_jsonl(p) if p.exists() and p.stat().st_size else [])
            L.append("- %s edit-v1-nq 精度（随机 50 条被接受的改动，种子 %d）：correct %d、incorrect %d、unknown %d；精度 %s。" % (
                lab, SEED, v["correct"], v["incorrect"], v["unknown"], "%.1f%%" % (100 * v["precision"]) if v["precision"] is not None else "—"))
        nd = len(N1.dev_facts())
        for lab, p in ((LABEL, hit_dir() / "edit_judge.jsonl"), ("V4-500", N1.OUT / "hits" / "V4-500" / "edit_judge.jsonl"), ("N1", N1.OUT / "hits" / "N1" / "edit_judge.jsonl")):
            if p.exists():
                w, ok = hit_counts(p)
                L.append("- %s dev 可恢复缺失事实（共 %d 条）命中：写入 %d / 写入且正确 %d。" % (lab, nd, w, ok))
        L.append("- 因截断而一条改动都没得到的小组（估计）：V4-500（修正前）%.0f，%s（修正后）%.0f；N1 的改动不带题号，无法按小组归属（—）。" % (
            tot4["lost_groups_est"], LABEL, runs[1][2]["lost_groups_est"]))
        L += ["", "| 调用 | 调用：未命中缓存 / 命中缓存 | 输入 token（未命中缓存） | 输出 token（未命中缓存） | 费用 |", "|---|---|---|---|---|",
              N1.call_row("%s refine" % LABEL, rd / "llm_attempts.jsonl", "QCOVER_REFINE"), N1.call_row("%s old_fact 判定" % LABEL, rd / "attempts.jsonl", "QCOVER_JUDGE"),
              N1.call_row("V4-500 refine", V4_RD / "llm_attempts.jsonl", "QCOVER_REFINE"), N1.call_row("V4-500 old_fact 判定", V4_RD / "attempts.jsonl", "QCOVER_JUDGE"),
              N1.call_row("N1 refine", N1.rdir() / "llm_attempts.jsonl", "QCOVER_REFINE"), N1.call_row("N1 old_fact 判定", N1.rdir() / "attempts.jsonl", "QCOVER_JUDGE"), ""]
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
        L.append("- 评测 %s %s@%d 的阅读调用：%d 次，命中缓存 %d。" % (LABEL, sp, t, len(ca), sum(x[3] for x in ca)))
    L += ["", "阅读修正时找不到修正回复的输出数：%s。" % ("；".join("%s %d" % kv for kv in sorted(cx.missing.items()) if kv[1]) or "0"), "", "失败调用重跑："]
    for sp, t, _r in jobs():
        d = eval_dir(sp, t)
        st = RB.rerun_state(d) if d.exists() else {"rounds": []}
        L.append("- %s %s@%d：%s。" % (LABEL, sp, t, "；".join("第 %d 轮 %d 对 / %d 题" % (x["round"], x["pairs"], x["questions"]) for x in st["rounds"]) or "无失败调用"))
    c = costs()
    L += ["", "## 4. 费用与耗时", "", "| 项 | 费用 |", "|---|---|"] + ["| %s | $%.4f |" % kv for kv in c.items()] + ["| **合计** | **$%.4f** |" % sum(c.values()), ""]
    if e:
        L.append("运行前估计：$%.2f（上界 ×1.3 $%.2f），约 %.1f 小时（上界 %.1f）。" % (e["total"], e["upper"], e["hours"], e["hours_upper"]))
    tm = _jsonl(OUT / "timing.jsonl") if (OUT / "timing.jsonl").exists() else []
    if tm:
        L.append("实际耗时：%s；合计 %.2f 小时。" % ("；".join("%s %.2f 小时" % (x["stage"], x["seconds"] / 3600) for x in tm), sum(x["seconds"] for x in tm) / 3600))
    if (OUT / "STOPPED").exists():
        L.append("最近一次停止：%s" % (OUT / "STOPPED").read_text(encoding="utf-8").strip())
    return L + [""]


def report():
    import chain_check as C
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    with C.NetGuard() as g:
        L = run_report()
    L += ["生成本报告时的联网连接尝试：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "2wiki_v4cap.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "diag":
        diag()
    elif cmd == "estimate":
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
        raise SystemExit("usage: v4cap.py diag | estimate | run | status | report")


if __name__ == "__main__":
    main()
