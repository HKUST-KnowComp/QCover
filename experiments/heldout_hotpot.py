"""Held-out half control + N1 on HotpotQA, final configuration: the bench 944 split at random (seed 2026) into A 472 /
B 472; (Q-A) refines on A only; V4-472 is HotpotQA's V4-cap1 with the first level's B chosen for about 472 regions with
load, output limit 32768 and edit limit min(240, max(30, n)); N1-472 is V4-472 without the query set. Numbers only.

    DQ_SETTING=hotpotqa PYTHONPATH=src:third_party:experiments python experiments/heldout_hotpot.py prepare   # offline: split, B, groups, reuse
    DQ_SETTING=hotpotqa PYTHONPATH=src:third_party:experiments python experiments/heldout_hotpot.py estimate  # offline: cost and time
    DQ_SETTING=hotpotqa PYTHONPATH=src:third_party:experiments python experiments/heldout_hotpot.py run       # every stage, guarded
    DQ_SETTING=hotpotqa PYTHONPATH=src:third_party:experiments python experiments/heldout_hotpot.py report    # offline: reports/heldout/hotpotqa.md

Split: hotpot_full.questions("bench") in file order, numpy default_rng(SEED).permutation; A = the first 472 positions of
the permutation, B = the rest, each kept in file order (runs/heldout/hotpotqa/split.json, A.txt, B.txt).
(Q-A): HotpotQA's (Q) flow unchanged (fix_rerun.setup_q / hotpot_full.stage_refine_q: two_level.refine_one, design
"bench", DeepRefine one query at a time, cumulative from a copy of the original KG, insert only, relation fix by
old_fact), the queries = (Q)'s query file (runs/fix/q/hotpotqa/q/questions_bench.jsonl) restricted to A, in its order;
edit-v1 on 50 random changes (fix_rerun.stage_judge_q).
V4-472: dense_v4's V4-cap1 on HotpotQA (hub rule, b = 5 groups, group_anchor, defect-gen-dense-v2, within-group dedup,
batch-v3-direct, write rules) on batch_refine.packed_regions at the B from the largest non-hub hub charge up whose
regions with load are closest to TARGET (heldout_half.b_search); old groups keep their (F) question's focus passage
(matched by node). Generation calls whose prompt equals one of V4-cap1's are served by the cache. Changed: refiner
output limit MAX_OUT, edit limit min(CAP_HI, max(30, n)) (n = the region's deduplicated questions), the refine stages'
HTTP timeout: REFINE_HTTP_TIMEOUT_SPEC until V4-472's refine was stopped (TIMEOUT_CHANGE: requests hung until the timeout),
then streamed calls (refine.llm, QCOVER_HTTP_STREAM_IDLE) with REFINE_STREAM_IDLE seconds without data and
REFINE_HTTP_TIMEOUT in all; the restart replays the finished calls from the cache. defect-check-v1 on 30 random defect questions of the old groups and 30 of the new
(dense_v4.stage_check, seed 2026).
N1-472: V4-472's items (regions, passages, triples, edit limit) without the questions, batch-v3-direct-noq, the same
write rules and output limit (n1_v4's rule on 2wiki).
Evaluation (one job at a time, 48 workers, no backoff): (Q-A), V4-472 and N1-472 on the bench 944 (A and B are its
subsets: every reader call is per question); topN 10 the five retrievers, topN 20 SimpleGraph / ToG; failed reader calls
asked again up to 3 rounds, then left out; reader correction + equiv-v1 (OUT/post). original: the final report's bench
rows (dense_v4.kg_rows_ds), subset by question id. Per question pooled F1, 10000 paired bootstrap resamples (seed 2026),
sign test, paired permutation test (10000 sign flips).
Guard: the money of every call under OUT against LIMIT_USD; a 401 / 402 / 403 in a log stops the run at once; a refine
batch with an API error stops its stage before the run's finish (no completion marker).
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

os.environ.setdefault("DQ_SETTING", "hotpotqa")
if os.environ["DQ_SETTING"] != "hotpotqa":
    raise SystemExit("heldout_hotpot: DQ_SETTING=hotpotqa")

from qcover import config  # noqa: E402

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import heldout_half as H  # noqa: E402
import refine_guard as RG  # noqa: E402

OUT = REPO / "runs" / "heldout" / "hotpotqa"
REP = H.REP
V4OUT = OUT / "V4-472"
N1OUT = OUT / "N1-472"
QDIR = OUT / "QA"                                      # (Q-A) refines A
POST = OUT / "post"
Q_SRC = REPO / "runs" / "fix" / "q" / "hotpotqa"       # HotpotQA's (Q) (fix_rerun.qdir("hotpotqa"))
V4_REF = REPO / "runs" / "dense_v4" / "hotpotqa"       # HotpotQA's V4-cap1
G = H.G                                                # V4-472's group (dense_v4's V4d)
G1 = "N1"                                              # N1-472's group
VERSION = "batch-v3-direct"
VERSION_NQ = "batch-v3-direct-noq"
N_BENCH = 944
TARGET = 472
CAP_HI = 240                                           # edit limit min(CAP_HI, max(30, n))
MODEL_MAX_OUT = 393216                                 # DeepInfra GET /models/deepseek-ai/DeepSeek-V4.1-Flash: max_output_tokens (2026-11-17)
MAX_OUT = min(32768, MODEL_MAX_OUT)
REFINE_HTTP_TIMEOUT_SPEC = 1800                        # the spec's refine HTTP timeout (V4-472 ran with it until TIMEOUT_CHANGE)
REFINE_HTTP_TIMEOUT = 900                              # seconds, the refine stages only: a streamed call's total
REFINE_STREAM_IDLE = 120                               # streamed: no new data for this long ends the call
TIMEOUT_CHANGE = OUT / "timeout_change.json"           # when V4-472's refine was stopped (log line counts) and restarted
TIMEOUT_BEFORE = OUT / "timeout_before"                # V4-472's refine logs at the stop (queries / llm_attempts)
LIMIT_USD = 30.0
SEED = config.seed()
N_PERM = 10000
KGS = ("QA", "V4-472", "N1-472")
KLAB = {"QA": "(Q-A)", "V4-472": "V4-472", "N1-472": "N1-472"}
STAGES = ("gen", "dedup", "check", "refine", "rebuild", "judge", "n1refine", "n1rebuild", "n1judge", "qarefine", "qajudge")
REFINES = ("refine", "n1refine")
_jsonl = H._jsonl


def limit(n):
    return min(CAP_HI, max(30, n))


# ---------------------------------------------------------------- split, B, groups (offline)
def split():
    """{"A": [ids], "B": [ids]} (written once): A = the bench's questions at the first half of a seeded permutation."""
    p = OUT / "split.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    import hotpot_full as HF
    ids = [q["_id"] for q in HF.questions("bench")]
    assert len(ids) == N_BENCH == len(set(ids)), len(ids)
    A, B = halves(ids, SEED)
    s = dict(seed=SEED, n=len(ids), rule="numpy default_rng(seed).permutation(n)[:n // 2] -> A, file order kept", A=A, B=B)
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(s, indent=1), encoding="utf-8")
    for f in ("A", "B"):
        (OUT / ("%s.txt" % f)).write_text("\n".join(s[f]) + "\n", encoding="utf-8")
    return s


def halves(ids, seed):
    """(A, B): the ids at the first n // 2 positions of default_rng(seed).permutation(n), and the rest; file order kept."""
    a = set(np.random.default_rng(seed).permutation(len(ids))[:len(ids) // 2].tolist())
    return [x for i, x in enumerate(ids) if i in a], [x for i, x in enumerate(ids) if i not in a]


def bsearch():
    import defect_q  # noqa: F401  -- the HotpotQA patch of batch_full / batch_refine first
    return H.b_search(OUT / "b472.json", TARGET)


def sample():
    p = V4OUT / "sample.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    import defect_q  # noqa: F401
    return H.make_sample(bsearch()["B"], "hotpotqa", V4OUT)


def ref_sample():
    return json.loads((V4_REF / "sample.json").read_text(encoding="utf-8"))


def reuse():
    p = V4OUT / "reuse.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return H.reuse_of(sample(), ref_sample(), p)


def prepare():
    import dense_v4 as D
    sp, b, s = split(), bsearch(), sample()
    r = reuse()
    print(json.dumps(dict(A=len(sp["A"]), B=len(sp["B"]), Bstar=b["B"], with_load=b["with_load"], regions=b["regions"], coverage=b["coverage"],
                          h_max=b["h_max"], summary=D.summary(s), reuse={k: v for k, v in r.items() if k != "hit"}), indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- V4-472, N1-472 (action_v2 through dense_v4)
def v4():
    """dense_v4 (HotpotQA) on V4-472: its paths under V4OUT, its sample, group V4d only, this run's guard and edit limit."""
    import defect_q  # noqa: F401
    import dense_v4 as D
    assert D.DS == "hotpotqa"
    D.OUT, D.GROUPS = V4OUT, (G,)
    D.sample = sample
    D.guard = guard
    D.limit = lambda g, n: limit(n)
    return D


def v4_patch():
    """action_v2 as dense_v4.patch sets it for V4-472, batch-v3-direct, output MAX_OUT, stop on an API error."""
    A = v4().patch(G)
    A.VERSION = VERSION
    A.REFINE_MAX_TOKENS = MAX_OUT
    RG.stop_on_api_error()
    return A


def n1_items():
    """V4-472's items (region order, passages, triples, edit limit) without the questions."""
    D = v4()
    out = []
    for it in D.items(sample(), None, G):
        n = len(it["qids"])
        assert it["max_edits"] == limit(n), (it["key"], it["max_edits"], n)
        out.append(dict(it, key="%s-r%d" % (G1, it["meta"]["region"]), qids=[], questions=[], meta=dict(it["meta"], v4_questions=n)))
    return out


def n1_patch():
    """action_v2 with its paths under N1OUT, group N1 (V2m's write rules) on n1_items(), batch-v3-direct-noq, output MAX_OUT."""
    import action_v2 as A
    v4()
    assert A.DS == "hotpotqa"
    A.OUT = N1OUT
    A.VERSION = VERSION_NQ
    A.DENSE = {G1: "merge"}
    A.MODES = dict(A.GROUPS, **A.DENSE)
    A.GLAB[G1] = "N1-472"
    A.LIMITS["dense"] = LIMIT_USD
    A.dense_items = lambda gg, s=None, text=None: n1_items()
    A.spent = lambda sc="v2": guard()[0]
    A.REFINE_MAX_TOKENS = MAX_OUT
    RG.stop_on_api_error()
    return A


def rdir(kg):
    return {"V4-472": V4OUT / G / "runs" / G, "N1-472": N1OUT / G1 / "runs" / G1}[kg]


def gen_dir():
    return V4OUT / "dense"


# ---------------------------------------------------------------- (Q-A)
def q_rdir():
    import two_level as M
    return QDIR / "q" / "runs" / M.run_name("bench", "deeprefine")


def q_questions():
    """(Q)'s queries restricted to A, in (Q)'s order."""
    ids = set(split()["A"])
    rows = [r for r in _jsonl(Q_SRC / "q" / "questions_bench.jsonl") if r["qid"] in ids]
    assert len(rows) == TARGET, len(rows)
    return rows


def q_setup():
    """fix_rerun's HotpotQA (Q) setup with its directory at QDIR and A's queries (hotpot_full.q_queries reads them);
    two_level's step-2 directory checked."""
    import fix_rerun as FR
    import hotpot_full as HF
    import two_level as M
    FR.qdir = lambda ds: QDIR                          # fix_rerun's (Q) paths -> this half's directory
    (QDIR / "q").mkdir(parents=True, exist_ok=True)
    p = QDIR / "q" / "questions_bench.jsonl"
    if not p.exists():
        M.TF._write_jsonl(p, q_questions())
    FR.setup_q("hotpotqa")
    assert HF.OUT == QDIR and HF.QDIR == QDIR / "q" and M.S2 == QDIR / "q" and HF.q_rdir() == q_rdir(), (HF.OUT, HF.QDIR, M.S2)
    assert len(HF.q_queries()) == TARGET
    return FR, HF


# ---------------------------------------------------------------- the stages (each in its own process)
def stage(st):
    if st in ("gen", "dedup", "check"):
        getattr(v4(), "stage_" + st)()
    elif st in ("refine", "rebuild", "judge"):
        getattr(v4_patch(), "stage_" + st)(G)
    elif st in ("n1refine", "n1rebuild", "n1judge"):
        getattr(n1_patch(), "stage_" + st[2:])(G1)
    elif st == "qarefine":
        _FR, HF = q_setup()
        if not (q_rdir() / "summary.json").exists():
            HF.stage_refine_q()
    elif st == "qajudge":
        FR, _HF = q_setup()
        FR.stage_judge_q("hotpotqa")
    elif st == "post":
        stage_post()


def judge_file(st):
    return {"judge": V4OUT / G / "edit_judge.jsonl", "n1judge": N1OUT / G1 / "edit_judge.jsonl", "qajudge": QDIR / "edit_judge.jsonl"}.get(st)


def _aligned(p):
    return p.exists() and json.loads(p.read_text(encoding="utf-8"))["ok"]


def done(st):
    if st in ("judge", "n1judge", "qajudge"):
        return RG.done_judge(judge_file(st))
    return {"gen": (gen_dir() / "questions.jsonl").exists(), "dedup": (gen_dir() / "questions_dedup.jsonl").exists(),
            "check": (gen_dir() / "check.jsonl").exists(),
            "refine": (rdir("V4-472") / "summary.json").exists(), "rebuild": _aligned(V4OUT / G / "alignment.json"),
            "n1refine": (rdir("N1-472") / "summary.json").exists(), "n1rebuild": _aligned(N1OUT / G1 / "alignment.json"),
            "qarefine": (q_rdir() / "summary.json").exists()}[st]


def jobs():
    """[(KG, topN, retrievers)]: each KG on the bench 944 (A and B are its subsets)."""
    import refine_downstream_paper_eval as PE
    import two_level_s3 as S3
    return [(kg, t, tuple(PE.RETRIEVERS) if t == 10 else tuple(S3.TOPN_RETRIEVERS)) for kg in KGS for t in (10, 20)]


def eval_dir(kg, t):
    return OUT / "eval" / kg / ("bench@%d" % t)


def export(kg):
    return {"QA": q_rdir() / "export", "V4-472": V4OUT / G / "export_fixed", "N1-472": N1OUT / G1 / "export_fixed"}[kg]


def job_cmd(kg, t, rts):
    """batch_nq.job_cmd (hotpot_full's rag_eval job on the bench 944) on the KG's export."""
    import batch_nq as N
    return N.job_cmd("hotpotqa", "bench", t, rts, data=export(kg), out=eval_dir(kg, t))


def stage_post():
    """In a process without the HotpotQA patch (batch_nq.stage_post)."""
    import batch_full as BF
    import batch_nq as N
    import pooled as P
    from qcover.refine import guard_eval as GE
    assert not getattr(BF, "_hotpot", False)
    sets = [(t, r, P.drop_failed(GE.read_results(eval_dir(kg, t) / "results.jsonl"), r)[0]) for kg, t, r in jobs()]
    N.stage_post(("hotpotqa",), root=POST, sets=sets)


def post_done():
    import pooled as P
    return P.done_post(POST, [eval_dir(kg, t) for kg, t, _r in jobs()])


# ---------------------------------------------------------------- money
def cost_parts():
    import refine_downstream_paper_eval as PE
    parts = [("V4-472 出题", gen_dir() / "gen" / "attempts.jsonl", "QCOVER_JUDGE"),
             ("V4-472 defect-check-v1 抽查", gen_dir() / "check" / "attempts.jsonl", "QCOVER_JUDGE")]
    for kg, d, g in (("V4-472", V4OUT, G), ("N1-472", N1OUT, G1)):
        parts += [("%s refine" % kg, rdir(kg) / "llm_attempts.jsonl", "QCOVER_REFINE"), ("%s old_fact 判定" % kg, rdir(kg) / "attempts.jsonl", "QCOVER_JUDGE"),
                  ("%s 编辑判定（edit-v1-nq，50 条）" % kg, d / g / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]
    parts += [("(Q-A) refine", q_rdir() / "llm_attempts.jsonl", "QCOVER_REFINE"), ("(Q-A) 关系修正判定（old_fact）", q_rdir() / "attempts.jsonl", "QCOVER_JUDGE"),
              ("(Q-A) 编辑判定（edit-v1）", QDIR / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]
    parts += [("评测 %s bench@%d" % (KLAB[kg], t), eval_dir(kg, t) / "attempts.jsonl", PE.READER_ENV) for kg, t, _r in jobs()]
    parts += [("读者修正 + equiv-v1", a, PE.READER_ENV) for a in sorted(POST.glob("post*/reader_fix*/attempts.jsonl"))]
    parts += [("读者修正 + equiv-v1", a, "QCOVER_JUDGE") for a in sorted(POST.glob("post*/equiv*/attempts.jsonl"))]
    return parts


def costs():
    return H.costs(cost_parts())


def guard():
    return sum(costs().values()), LIMIT_USD


# ---------------------------------------------------------------- estimate (offline)
def estimate():
    """V4-472 from HotpotQA's V4-cap1 (heldout_half.v4_estimate with this run's edit limit and output limit; completion
    tokens per unit of edit limit from V4-cap1's batches whose output was not cut): generation (all priced, the calls
    already made before the pause included), refine, old_fact x the output ratio, edit judge; defect-check = V4-cap1's.
    N1-472: V4-472's refine with the input x the context share of the prompt (passages + triples / those + questions),
    the same output, old_fact and edit judge. (Q-A): half of HotpotQA's (Q) refine with every call priced (cached ones
    included), its edit-v1. Evaluation: V4-cap1's bench@10 / bench@20 (money, hours) per KG; post = V4-cap1's post money
    per (question, retriever) pair x the new pairs."""
    import batch_full as BF
    import dense_v4 as D
    import refine_downstream_paper_eval as PE
    j_in, j_out = D.BB_price("QCOVER_JUDGE")
    q_in, q_out = D.BB_price("QCOVER_REFINE")
    v = H.v4_estimate(sample(), ref_sample(), reuse(), V4_REF, lim_fn=limit, max_out=MAX_OUT, uncut_only=True)
    gen, refine, tm = v["gen"], v["refine"], v["tm"]
    gen_spent = BF.cost_of([(gen_dir() / "gen" / "attempts.jsonl", "QCOVER_JUDGE")]) if (gen_dir() / "gen" / "attempts.jsonl").exists() else 0.0
    gen_hours = gen["hours"] * max(0.0, 1 - gen_spent / gen["usd"]) if gen["usd"] else 0.0
    check = BF.cost_of([(V4_REF / "dense" / "check" / "attempts.jsonl", "QCOVER_JUDGE")])
    n1_usd = (refine["tokens_in"] * refine["context_share"] * q_in + refine["tokens_out"] * q_out) / 1e6
    q = H.q_estimate(Q_SRC / "q" / "runs" / "bench_deeprefine", q_in, q_out, j_in, j_out)
    qj = BF.cost_of([(Q_SRC / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")])
    ev = {t: BF.cost_of([(V4_REF / "eval" / G / ("bench@%d" % t) / "attempts.jsonl", PE.READER_ENV)]) for t in (10, 20)}
    evh = {t: tm["eval V4d bench@%d" % t] / 3600 for t in (10, 20)}
    pp = H.post_per_pair(V4_REF)
    post = pp * len(KGS) * N_BENCH * (5 + 2)
    rows = [("V4-472 出题（含暂停前已花 $%.2f）" % gen_spent, gen["usd"], gen_hours), ("V4-472 defect-check-v1 抽查", check, 0.02),
            ("V4-472 refine", refine["usd"], refine["hours"]), ("V4-472 old_fact 判定", v["old_fact"], 0.0), ("V4-472 编辑判定（edit-v1-nq，50 条）", v["judge"], 0.01),
            ("N1-472 refine", n1_usd, refine["hours"]), ("N1-472 old_fact 判定", v["old_fact"], 0.0), ("N1-472 编辑判定（edit-v1-nq，50 条）", v["judge"], 0.01),
            ("(Q-A) refine（含关系修正判定）", q["refine_usd"], q["hours"]), ("(Q-A) 编辑判定（edit-v1）", qj, 0.05)]
    rows += [("评测 %s bench@%d" % (KLAB[kg], t), ev[t], evh[t]) for kg in KGS for t in (10, 20)]
    rows += [("读者修正 + equiv-v1", post, 0.3)]
    out = dict(gen=gen, gen_spent=gen_spent, refine=refine, max_out=MAX_OUT, old_fact_usd=v["old_fact"], edit_judge_usd=v["judge"], check_usd=check,
               n1_refine_usd=n1_usd, q_half=q, q_judge_usd=qj, eval_usd=ev, eval_hours=evh, post_usd=post, post_usd_per_pair=pp, rows=rows,
               total=sum(r[1] for r in rows), hours=sum(r[2] for r in rows), limit=LIMIT_USD)
    out["upper"], out["hours_upper"] = out["total"] * 1.3, out["hours"] * 1.3
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "estimate.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1, ensure_ascii=False, default=float))
    for r in rows:
        print("%-44s $%.4f %.2f h" % r)
    return out


# ---------------------------------------------------------------- run (guarded)
def log_paths():
    return [p for _n, p, _pr in cost_parts()] + [OUT / "run.log"] + [rdir(k) / f for k in ("V4-472", "N1-472") for f in ("run.log", "embed_attempts.jsonl")]


def _watch(p, what, mark):
    t_last = t_guard = 0.0
    while p.poll() is None:
        time.sleep(5)
        why = None
        err = RG.new_auth_error(log_paths(), mark)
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
    err = RG.new_auth_error(log_paths(), mark)
    if err:
        (OUT / "STOPPED").write_text("a call got %s in %s\n" % (err, what), encoding="utf-8")
        raise SystemExit("stopped: a call got %s in %s" % (err, what))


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
    me = str(Path(__file__))
    for st in STAGES:                                  # one stage at a time (no two DeepInfra jobs at once)
        if done(st):
            continue
        RG.aside(judge_file(st))
        env = dict(os.environ, DQ_SETTING="hotpotqa")
        if st in REFINES:
            env["QCOVER_HTTP_TIMEOUT"] = str(REFINE_HTTP_TIMEOUT)
            env["QCOVER_HTTP_STREAM_IDLE"] = str(REFINE_STREAM_IDLE)
            if TIMEOUT_CHANGE.exists():
                tc = json.loads(TIMEOUT_CHANGE.read_text(encoding="utf-8"))
                if "restarted" not in tc:
                    tc["restarted"] = time.strftime("%F %T")
                    TIMEOUT_CHANGE.write_text(json.dumps(tc, indent=1), encoding="utf-8")
        print("%s %s" % (time.strftime("%F %T"), st), flush=True)
        t0, mark = time.time(), RG.log_sizes(log_paths())
        p = subprocess.Popen([sys.executable, me, st], cwd=REPO, env=env)
        _watch(p, st, mark)
        if p.returncode or not done(st):
            raise SystemExit("stage %s failed (rc %s)" % (st, p.returncode))
        _timing(st, t0)
    for kg, t, r in jobs():                            # one evaluation job at a time
        d, job = eval_dir(kg, t), "%s bench@%d" % (KLAB[kg], t)
        t0 = time.time()
        while True:
            if not N.eval_ok(d):
                d.mkdir(parents=True, exist_ok=True)
                print("%s eval %s" % (time.strftime("%F %T"), job), flush=True)
                mark = RG.log_sizes(log_paths())
                p = subprocess.Popen(job_cmd(kg, t, r), cwd=REPO, env=X._env(), stdout=open(d / "stdout.log", "a", encoding="utf-8"),
                                     stderr=subprocess.STDOUT)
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
        t0, mark = time.time(), RG.log_sizes(log_paths())
        p = subprocess.Popen([sys.executable, me, "post"], cwd=REPO, env=dict(os.environ, DQ_SETTING="hotpotqa"))
        _watch(p, "post", mark)
        if p.returncode:
            raise SystemExit("post failed (rc %d)" % p.returncode)
        _timing("post", t0)
    print("%s done, spent $%.4f of $%.2f" % (time.strftime("%F %T"), *guard()), flush=True)


def status():
    import batch_nq as N
    st = {s: done(s) for s in STAGES}
    ev = {"%s bench@%d" % (kg, t): N.eval_ok(eval_dir(kg, t)) for kg, t, _r in jobs()}
    print(json.dumps(dict(stages=st, eval=ev, post=post_done(), guard=guard(), costs=costs()), indent=1, ensure_ascii=False, default=float))


# ---------------------------------------------------------------- report (offline)
ROWS = ["original", "(Q-A)", "V4-472", "N1-472"]
PAIRS = [("V4-472", "N1-472"), ("V4-472", "(Q-A)"), ("N1-472", "(Q-A)"), ("V4-472", "original"), ("N1-472", "original"), ("(Q-A)", "original")]
FOLDS = [("A", "A 472（(Q-A) 见过）"), ("B", "B 472（(Q-A) 没见过）"), ("all", "合并 944")]


def ctx():
    """dense_v4's Ctx on HotpotQA (pooled.ctx + V4-cap1's post) and this run's post store."""
    import batch_nq as N
    import dense_v4 as D
    assert D.OUT == V4_REF, D.OUT
    cx = D.down_ctx()
    cx.fix.update(N.n1_fixes(POST))
    cx.jd.update(N.n1_judged(POST))
    return cx


def new_rows(cx, kg, t):
    from qcover.refine import guard_eval as GE
    d = eval_dir(kg, t)
    return cx.corr(GE.read_results(d / "results.jsonl"), "%s bench@%d" % (kg, t)) if (d / "summary.json").exists() else None


def sub(rows, ids):
    return {q: v for q, v in rows.items() if q in ids}


def fold_rows(cx, t, f):
    """{label: corrected rows on the fold f (A, B or all)}: original from the final report's bench rows, the rest from
    this run's bench jobs, subset by id."""
    import dense_v4 as D
    sp = split()
    ids = set(sp["A"]) | set(sp["B"]) if f == "all" else set(sp[f])
    rows, _sk = D.kg_rows_ds(cx, ("bench",), t)
    out = {"original": sub(rows["original"], ids)} if "original" in rows else {}
    for kg in KGS:
        v = new_rows(cx, kg, t)
        if v is not None:
            out[KLAB[kg]] = sub(v, ids)
    return out


def table(title, rows, cx, t):
    """The F1 table (pooled + per retriever) and the comparison table (bootstrap, sign test, permutation test)."""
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
            pp = RG.perm_p(sc[a], sc[b], N_PERM, SEED)
            L.append("| %s − %s | %d | %+.2f | [%+.2f, %+.2f] | %.3g | %.3g | %d / %d | %d / %d | %s |" % (
                a, b, c["n"], c["mean"], c["lo"], c["hi"], c["p_sign"], pp, c["up"], c["down"], c["pos"], c["neg"], " / ".join("%+.2f" % x for x in c["per"])))
        else:
            L.append("| %s − %s | — | 未完成 | | | | | | |" % (a, b))
    return L + [""]


def nq_regions():
    return Counter(int(q["region"]) for q in _jsonl(gen_dir() / "questions_dedup.jsonl"))


def diag_lines(rows3):
    """The truncation diagnosis of each (label, totals or None) side by side."""
    labs = [lab for lab, _t in rows3]
    L = ["| 项 | %s |" % " | ".join(labs), "|---|%s" % ("---|" * len(labs))]

    def row(name, f):
        L.append("| %s | %s |" % (name, " | ".join(f(t) if t else "—" for _l, t in rows3)))
    row("批数 / refine 调用（含解析重试）", lambda t: "%d / %d" % (t["batches"], t["calls"]))
    row("输出被截断的调用 / 有截断调用的批", lambda t: "%d / %d" % (t["trunc_calls"], t["batches_with_trunc"]))
    row("最终采用的回复被截断的批（截断批）/ 无可解析回复的批", lambda t: "%d / %d" % (t["cut"], t["failed"]))
    row("截断批：解析出的改动 / 其中 ok / 改动上限之和", lambda t: "%d / %d / %d" % (t["cut_parsed"], t["cut_ok"], t["cut_limit"]))
    row("截断批中解析出的改动数 ≥ 上限的批", lambda t: "%d / %d" % (t["cut_at_limit"], t["cut"]))
    return L


def lost_lines(rows2):
    """Groups left without an edit by the cut: V4-472 (its edits carry the question id); N1-472's do not."""
    L = ["| 项 | %s |" % " | ".join(lab for lab, _t in rows2), "|---|%s" % ("---|" * len(rows2))]

    def row(name, f):
        L.append("| %s | %s |" % (name, " | ".join(f(t) if t else "—" for _l, t in rows2)))
    row("截断批的题数 / 小组数", lambda t: "%d / %d" % (t["cut_questions"], t["cut_groups"]))
    row("截断批：最后一个有改动的小组之后的小组", lambda t: "%d" % t["cut_after"])
    row("未截断批：最后一个有改动的小组之后的小组占比（均值）", lambda t: "%.3f（%d 批）" % (t["uncut_tail_share"], t["uncut"]))
    row("**估计因截断而一条改动都没得到的小组**", lambda t: "**%.0f**" % t["lost_groups_est"])
    row("全部批：没有任何改动的小组 / 小组总数", lambda t: "%d / %d" % (t["zero_all"], t["groups_all"]))
    return L


def timeout_kind(a):
    """A timed-out attempt: "idle" (streamed, no data for REFINE_STREAM_IDLE), "total" (streamed, over the total) or
    "http" (the HTTP client's own timeout: the whole reply before the change, the response headers after it)."""
    e = str(a.get("error") or "")
    return "idle" if "no data for" in e else "total" if "total timeout" in e else "http"


def timeout_side(att, recs):
    """Attempts and batches of one side of the change: timed-out attempts (by kind), other attempts without a reply,
    batches with at least one call not served by the cache and their mean seconds, the longest call that got a reply."""
    fresh = [r for r in recs if r["llm_calls"] > r["llm_cached"]]
    to = Counter(timeout_kind(a) for a in att if a.get("status") == "timeout")
    oks = [a["latency_s"] for a in att if a.get("status") == "ok" and not a.get("cached")]
    return dict(attempts=len(att), timeouts=sum(to.values()), kinds=dict(to),
                other=dict(Counter(a["status"] for a in att if a.get("status") not in ("ok", "timeout"))),
                batches=len(fresh), mean_s=sum(r["latency_s"] for r in fresh) / len(fresh) if fresh else None,
                ok_max=max(oks) if oks else None)


def timeout_stats():
    """[(label, side or None)]: V4-472 before the change (TIMEOUT_BEFORE), V4-472 after it (attempts past the stop's
    line count; batches with calls not from the cache), N1-472 (all after it)."""
    if not TIMEOUT_CHANGE.exists():
        return None, []
    tc = json.loads(TIMEOUT_CHANGE.read_text(encoding="utf-8"))
    ld = lambda p: _jsonl(p) if p.exists() else []  # noqa: E731
    v4, n1 = rdir("V4-472"), rdir("N1-472")
    a4 = ld(v4 / "llm_attempts.jsonl")
    return tc, [("V4-472 修改前（%d 秒，非流式）" % REFINE_HTTP_TIMEOUT_SPEC, timeout_side(ld(TIMEOUT_BEFORE / "llm_attempts.jsonl"), ld(TIMEOUT_BEFORE / "queries.jsonl"))),
                ("V4-472 修改后（流式，无数据 %d 秒 / 总 %d 秒）" % (REFINE_STREAM_IDLE, REFINE_HTTP_TIMEOUT),
                 timeout_side(a4[tc["llm_attempts_lines"]:], ld(v4 / "queries.jsonl")) if "restarted" in tc else None),
                ("N1-472（流式，无数据 %d 秒 / 总 %d 秒）" % (REFINE_STREAM_IDLE, REFINE_HTTP_TIMEOUT),
                 timeout_side(ld(n1 / "llm_attempts.jsonl"), ld(n1 / "queries.jsonl")) if (n1 / "queries.jsonl").exists() else None)]


def timeout_lines():
    tc, sides = timeout_stats()
    if tc is None:
        return []
    L = ["### refine HTTP 超时（偏离规格）", "",
         "- 规格：refine HTTP 超时 %d 秒。V4-472 refine 于 %s 开始，按 %d 秒（非流式）运行至 %s 停止（此时完成 %d 批，refine 尝试 %d 次）。" % (
             REFINE_HTTP_TIMEOUT_SPEC, tc.get("refine_started", "—"), REFINE_HTTP_TIMEOUT_SPEC, tc["stopped"], tc["queries_lines"], tc["llm_attempts_lines"]),
         "- 修改原因：运行中大量请求一直没有回复，直到 %d 秒超时才断开，每次占住一个并发槽 30 分钟（修改前的数字见下表）；"
         "输出上限 32768 token，按观察到的最慢约 60 token/s，正常的长回复可达约 550 秒，故不用 300 秒。" % REFINE_HTTP_TIMEOUT_SPEC,
         "- 修改后：流式读取 + 无数据超时 %d 秒（连续 %d 秒收不到新数据即判定挂起），总超时 %d 秒（流式读取与无数据超时均已启用）；超时的尝试照常重试。"
         "重启于 %s：已完成的调用由缓存取回，停止时未完成的批没有完成记录，重新调用；V4-472 余下部分与 N1-472 全程用同一设置。请求体（缓存键）不变。" % (
             REFINE_STREAM_IDLE, REFINE_STREAM_IDLE, REFINE_HTTP_TIMEOUT, tc.get("restarted", "—")), "",
         "| 项 | %s |" % " | ".join(lab for lab, _s in sides), "|---|%s" % ("---|" * len(sides))]

    def row(name, f):
        L.append("| %s | %s |" % (name, " | ".join(f(s) if s else "—" for _l, s in sides)))
    row("refine 尝试（含缓存命中）", lambda s: "%d" % s["attempts"])
    row("超时次数", lambda s: "%d" % s["timeouts"])
    row("其中 无数据 / 超总时长 / HTTP 客户端超时", lambda s: "%d / %d / %d" % (s["kinds"].get("idle", 0), s["kinds"].get("total", 0), s["kinds"].get("http", 0)))
    row("其他未得到回复的尝试", lambda s: "；".join("%s %d" % kv for kv in sorted(s["other"].items())) or "0")
    row("有新调用的批 / 平均批耗时（秒，含重试）", lambda s: "%d / %s" % (s["batches"], "%.1f" % s["mean_s"] if s["mean_s"] is not None else "—"))
    row("得到回复的调用最长耗时（秒）", lambda s: "%.1f" % s["ok_max"] if s["ok_max"] is not None else "—")
    return L + ["", "修改后的批不含从缓存取回的批（停止前已完成的 %d 批在重启后由缓存重放）。HTTP 客户端超时：修改前为整个回复的 %d 秒，修改后为等响应头超过 %d 秒。" % (
        tc["queries_lines"], REFINE_HTTP_TIMEOUT_SPEC, REFINE_STREAM_IDLE), ""]


RUN_START = "== hot2 start"
GAP_LABEL = {"stopped by request (timeout change)": "停止并修改 refine 超时设置", "paused by request": "按要求暂停", "stopped": "失败停止"}


def walls(log):
    """-> ({stage: wall seconds}, [(from, to, why)]) of this run (from the first RUN_START line of run.log): a stage line
    "<time> <stage>" opens a segment that the next stage line, "== ..." marker or "<time> done, ..." closes; spend lines are
    skipped; the gaps are the stop / pause markers up to the next start."""
    import datetime as dt
    import re
    ts = lambda s: dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S")  # noqa: E731
    stage_re = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) ([^:]+)$")
    mark_re = re.compile(r"^== hot2 (.+?) (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)$")
    lines = log.read_text(encoding="utf-8").splitlines()
    i0 = next((i for i, x in enumerate(lines) if x.startswith(RUN_START)), None)
    if i0 is None:
        return {}, []
    out, gaps, cur, gap = {}, [], None, None

    def close(t):
        if cur:
            out[cur[0]] = out.get(cur[0], 0.0) + (t - cur[1]).total_seconds()

    for x in lines[i0:]:
        m = mark_re.match(x)
        if m:
            t = ts(m.group(2))
            close(t)
            cur = None
            if m.group(1) == "start":
                if gap:
                    gaps.append((gap[0], m.group(2), gap[1]))
                gap = None
            elif m.group(1) in GAP_LABEL:
                gap = (m.group(2), GAP_LABEL[m.group(1)])
            continue
        m = stage_re.match(x)
        if m:
            t = ts(m.group(1))
            close(t)
            cur = None if m.group(2).startswith("done") else (m.group(2), t)
            continue
        d = re.match(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) done, ", x)
        if d:
            close(ts(d.group(1)))
            cur = None
    return out, gaps


def run_report():
    import batch_nq as N
    import dense_v4 as D
    import hotpot_full as HF
    import retrieval_budget as RB
    sp, s, s0 = split(), sample(), ref_sample()
    b = json.loads((OUT / "b472.json").read_text(encoding="utf-8"))
    b0 = json.loads((REPO / "runs" / "hotpot" / "full" / "b_star.json").read_text(encoding="utf-8"))
    row0 = next((r for r in b["grid"] if r["B"] == b0["B"]), None)
    sm, sm0, ru = D.summary(s), D.summary(s0), reuse()
    e = json.loads((OUT / "estimate.json").read_text(encoding="utf-8")) if (OUT / "estimate.json").exists() else None
    rel = lambda p: str(Path(p).relative_to(REPO))  # noqa: E731
    L = ["# held-out 半切对照 + N1（HotpotQA，最终配置）", "",
         "代码：`experiments/heldout_hotpot.py`；结果在 `runs/heldout/hotpotqa/`（git 忽略）。只列数字，不作结论。", "",
         "- 划分：bench 944（`%s`，文件顺序）用 numpy default_rng(%d).permutation(944) 随机切分，排列前 472 个位置为 A、其余为 B，各自保持文件顺序；"
         "题号列表在 `runs/heldout/hotpotqa/split.json`（及 `A.txt`、`B.txt`）。A %d 题，B %d 题。" % (
             rel(HF.QSETS["bench"]) if str(HF.QSETS["bench"]).startswith(str(REPO)) else "data/benchmarks/hotpotqa_944.json", SEED, len(sp["A"]), len(sp["B"])),
         "- (Q-A)：与 HotpotQA 的 (Q) 相同的逐题 refine 流程与配置（fix_rerun.setup_q / hotpot_full.stage_refine_q：two_level.refine_one，DeepRefine 逐题、从 original 副本按题序累积、只插入、关系修正按 old_fact），"
         "题集 = (Q) 的题文件（`runs/fix/q/hotpotqa/q/questions_bench.jsonl`）中 A 的 472 题，保持原顺序；不跑 B 半；edit-v1 同 (Q)（全部改动中随机 50 条）。",
         "- V4-472：与 HotpotQA 的 V4-cap1 相同（中枢规则、b = 5、group_anchor、defect-gen-dense-v2、组内逐字去重、batch-v3-direct、写入规则：同义判重为无变化、不同关系合并、replace 经 old_fact 校验），"
         "第一层 B：从非中枢节点的最大中枢负载 max h(x) = %d 起逐个往上搜，取有负载（非空）区域数最接近 %d 的 B。锚点出到过合格 (F) 题的小组沿用该题的焦点段落（按节点对应到新区域）；"
         "出题 prompt 与 V4-cap1 某小组完全相同的由调用缓存取回。" % (b["h_max"], TARGET),
         "- V4-472 与 V4-cap1 不同之处：输出上限 min(32768, 模型最大输出) = %d（DeepInfra `GET /models/deepseek-ai/DeepSeek-V4.1-Flash` 的 max_output_tokens = %d，查询时间 2026-11-17）；"
         "改动上限 min(%d, max(30, n))，n 为该区域去重后的题数；refine 阶段 HTTP 超时：规格 %d 秒，V4-472 refine 中途改为流式读取 + 无数据 %d 秒、总 %d 秒（偏离规格，见第 4 节末）。" % (
             MAX_OUT, MODEL_MAX_OUT, CAP_HI, REFINE_HTTP_TIMEOUT_SPEC, REFINE_STREAM_IDLE, REFINE_HTTP_TIMEOUT),
         "- N1-472：与 V4-472 相同的区域、段落、三元组（含中枢三元组）、写入规则、refiner、输出上限；prompt 用 batch-v3-direct-noq（不输入题目，改动不带题号）；每区域改动上限沿用 V4-472 同区域的上限。",
         "- 缺陷题抽查：defect-check-v1，原有 / 新加入小组的缺陷题（missing 或 wrong）各随机 %d 道（种子 %d），只给区域三元组。" % (D.CHECK_N, SEED),
         "- 评测：(Q-A)、V4-472、N1-472 各在 bench 944 上评测一次（A、B 都是它的子集，阅读调用逐题独立），original 用最终报告的 bench 944 结果（`runs/hotpot/full/eval/topn10/bench/original`、`topn20/bench/original`，未重跑），"
         "按题号取 A / B 子集；topN 10 五检索器 + topN 20 SimpleGraph、ToG；读者修正 + equiv-v1（topN 20 判对按 EM）；失败的阅读调用重跑至多 %d 轮，仍失败的剔除；"
         "逐题合并，10000 次配对 bootstrap（种子 %d），符号检验，置换检验（逐题差随机变号 %d 次，种子 %d，双侧，p = (1 + 超过次数) / (1 + %d)）。" % (RB.MAX_RERUN, SEED, N_PERM, SEED, N_PERM), ""]
    if e:
        L += ["## 0. 运行前估计（守卫上限 $%.2f）" % LIMIT_USD, ""]
        L += H.est_lines(e, "估计依据：参照 HotpotQA 的 V4-cap1。出题：每个 prompt 字符的输入 token、每次调用的输出 token，只算不命中 V4-cap1 缓存的小组（%d / %d 组命中），暂停前已发出的调用计入合计、只把剩余部分计入耗时；"
                            "V4-472 refine：输入按每字符 token；输出每批 = min(%d, 每单位改动上限的输出 token（只取 V4-cap1 未截断的批，%.1f）× 该批新上限)，输出 %d token（V4-cap1 的 %.2f 倍）；old_fact 与耗时按同一输出比例；"
                            "N1-472 refine：输入 × 去掉题目后的上下文占比 %.3f，输出同 V4-472；old_fact、编辑判定同 V4-472；(Q-A) = HotpotQA (Q) refine 全部调用（含当时命中缓存的）按价计的一半，加一份 (Q) 的 edit-v1；"
                            "defect-check 同 V4-cap1；评测 = V4-cap1 的 bench@10 / bench@20（每个 KG 一份）；读者修正按 V4-cap1 每（题, 检索器）对的费用 × %d × 944 × 7。" % (
                                e["gen"]["cached"], e["gen"]["groups"], e["max_out"], e["refine"]["kappa"], e["refine"]["tokens_out"], e["refine"]["output_ratio"],
                                e["refine"]["context_share"], len(KGS)))
    L += ["## 1. V4-472 的区域与小组", "", "| 量 | V4-472 | V4-cap1（参考） |", "|---|---|---|",
          "| 第一层 B* | %d | %d |" % (b["B"], b0["B"]),
          "| 区域 / 非空（有负载）区域 | %d / %d | %s |" % (b["regions"], b["with_load"], "%d / %d" % (row0["regions"], row0["with_load"]) if row0 else "—"),
          "| Cov | %.4f | %s |" % (b["coverage"], "%.4f" % row0["coverage"] if row0 else "—"),
          "| refine 批数（有可选锚点小组的区域） | %d | %d |" % (sm["regions"], sm0["regions"]),
          "| 有三元组的 b = 5 小组 / 无可选锚点（跳过） / 出题小组 | %d / %d / %d | %d / %d / %d |" % (
              sm["with_triples"], sm["skipped_no_anchor"], sm["groups"], sm0["with_triples"], sm0["skipped_no_anchor"], sm0["groups"]),
          "| 其中原有（锚点出到过合格 (F) 题）/ 新加入 | %d / %d | %d / %d |" % (sm["old"], sm["new"], sm0["old"], sm0["new"]),
          "| 1500 词截断掉的段落 | %d | %d |" % (sm["passages_left_out"], sm0["passages_left_out"]), "",
          "出题缓存复用：V4-472 的 %d 个小组中，出题 prompt 与 V4-cap1 某小组完全相同（由调用缓存直接取回）的 %d 组（%.1f%%）；小组成员、区域段落、区域三元组都相同的 %d 组。" % (
              ru["groups"], ru["same_prompt"], 100.0 * ru["same_prompt"] / max(ru["groups"], 1), ru["same_group_context"]), ""]
    gd = gen_dir()
    if (gd / "questions_dedup.jsonl").exists():
        g4, g0 = D.gen_stats(gd), D.gen_stats(V4_REF / "dense")
        cached = sum(1 for x in open(gd / "gen" / "attempts.jsonl", encoding="utf-8") if '"cached": true' in x)
        L += ["## 2. 出题", "", "| 项 | V4-472 | V4-cap1（参考） |", "|---|---|---|",
              "| 小组 | %d | %d |" % (g4["groups"], g0["groups"]),
              "| 调用：未命中缓存 / 命中缓存 | %d / %d | %d / — |" % (g4["calls"], cached, g0["calls"]),
              "| 输入 / 输出 token（未命中缓存） | %d / %d | %d / %d |" % (g4["tin"], g4["tout"], g0["tin"], g0["tout"]),
              "| 费用 | $%.4f | $%.4f |" % (g4["usd"], g0["usd"]),
              "| 调用失败 / 完全没有输出 / 只标「无缺陷」/ 输出被截断的小组 | %d / %d / %d / %d | %d / %d / %d / %d |" % (
                  g4["failed"], g4["no_output"], g4["none_only"], g4["cut"], g0["failed"], g0["no_output"], g0["none_only"], g0["cut"]),
              "| 题数 去重前 / 去重后 | %d / %d | %d / %d |" % (g4["q"], g4["q_dedup"], g0["q"], g0["q_dedup"]),
              "| 组内重复 | %s | %s |" % (D.pct(g4["dup"], g4["q"]), D.pct(g0["dup"], g0["q"])),
              "| 去重后：missing / wrong / none | %s | %s |" % tuple("%d / %d / %d" % (x["defect"]["missing"], x["defect"]["wrong"], x["defect"]["none"]) for x in (g4, g0)),
              "| 出到题的小组（去重后 ≥ 1 题） | %s | %s |" % (D.pct(g4["with_q"], g4["groups"]), D.pct(g0["with_q"], g0["groups"])),
              "| 每小组题数 去重后（最小 / 中位数 / 均值 / p90 / 最大） | %s | %s |" % (D.dist(g4["per1"]), D.dist(g0["per1"])), ""]
    chk = _jsonl(gd / "check.jsonl") if (gd / "check.jsonl").exists() else []
    if chk:
        ck = {sd: [x for x in chk if x["side"] == sd] for sd in ("old", "new")}
        L += ["## 3. 缺陷题抽查（defect-check-v1，原有 / 新加入各随机 %d 道缺陷题，种子 %d）" % (D.CHECK_N, SEED), "",
              "| 侧 | 抽到 | missing | wrong | gives | 无法解析 | 判真率（missing 或 wrong） |", "|---|---|---|---|---|---|---|"]
        for sd, lab in (("old", "原有"), ("new", "新加入")):
            x = ck[sd]
            L.append("| %s | %d | %d | %d | %d | %d | %s |" % (lab, len(x), sum(v["verdict"] == "missing" for v in x), sum(v["verdict"] == "wrong" for v in x),
                                                            sum(v["verdict"] == "gives" for v in x), sum(v["verdict"] is None for v in x),
                                                            D.pct(sum(v["verdict"] in D.DEFECT for v in x), len(x))))
        L.append("")
    have = {kg: (rdir(kg) / "summary.json").exists() for kg in ("V4-472", "N1-472")}
    if any(have.values()):
        nq = nq_regions()
        lim = {kg: {"%s-r%d" % (g, r): limit(nq.get(int(r), 0)) for r in s["regions"]} for kg, g in (("V4-472", G), ("N1-472", G1))}
        runs, diags = [], {}
        for kg in ("V4-472", "N1-472"):
            if have[kg]:
                recs, edits, _kg = D.load_run(rdir(kg))
                runs.append((kg, edits, recs, lim[kg], sum(nq.values()) if kg == "V4-472" else 0))
                diags[kg] = RG.diag_run(rdir(kg), limit, n_of=lambda r: nq.get(int(r["qid"].split("-r")[1]), 0))[1]
        T, _vol = D.refine_tables(runs)
        L += ["## 4. V4-472 与 N1-472 的 refine", "", "（N1-472：无 query，改动上限沿用 V4-472 同区域的上限。）", ""] + T + ["", "达改动上限 = 该批提出的改动数 ≥ 该批的改动上限。", ""]
        for kg, _e, rr, _l, _n in runs:
            L.append("- %s：refine 调用 %d 次（缓存 %d），输入 / 输出 token %d / %d；截断 %d 次，解析重试 %d 次，解析失败的批 %d。" % (
                kg, sum(r["llm_calls"] for r in rr), sum(r["llm_cached"] for r in rr), sum(r["prompt_tokens"] for r in rr), sum(r["completion_tokens"] for r in rr),
                sum(r.get("llm_truncated", 0) for r in rr), sum(r.get("llm_parse_failed", 0) for r in rr), sum(1 for r in rr if r["parse_status"] != "ok")))
            f = RG.failed_attempts(rdir(kg) / "llm_attempts.jsonl")
            L.append("- %s：未得到回复的 refine 尝试（之后重试；等待为各尝试之和，8 并发）%s。" % (
                kg, "；".join("%s %d 次（等待 %.2f 小时）" % (k, n, sec / 3600) for k, (n, sec) in sorted(f.items())) or "0"))
        for kg, d, g in (("V4-472", V4OUT, G), ("N1-472", N1OUT, G1)):
            al = d / g / "alignment.json"
            if al.exists():
                x = json.loads(al.read_text(encoding="utf-8"))
                L.append("- %s 向量对齐校验：edge_list %d、向量行 %d、faiss %d、KG 关系边 %d；新增 / 改动边 %d 条，最大绝对差 %.2e；%s。" % (
                    kg, x["edge_list"], x["rows"], x["faiss"], x["kg_relation_edges"], x["changed"], x["max_abs_diff"], "通过" if x["ok"] else "未通过"))
            p = d / g / "edit_judge.jsonl"
            if p.exists():
                v = N.verdicts(_jsonl(p) if p.stat().st_size else [])
                L.append("- %s edit-v1-nq 精度（随机 50 条被接受的改动，种子 %d）：correct %d、incorrect %d、unknown %d；精度 %s。" % (
                    kg, SEED, v["correct"], v["incorrect"], v["unknown"], "%.1f%%" % (100 * v["precision"]) if v["precision"] is not None else "—"))
        L += ["", "截断（截断批 = 最终采用的回复 finish_reason 为 length 的批）：", ""]
        L += diag_lines([(kg, diags.get(kg)) for kg in ("V4-472", "N1-472")]) + [""]
        L += ["因截断而未得到改动的小组（题号 dd-r<区域>-g<小组>-<k>，一批的小组按题目顺序，改动按其 qid 归到小组；估计 = 截断批中最后一个有改动的小组之后的小组数 − 未截断批同一占比的均值 × 截断批的小组数，下限 0；"
              "N1-472 的改动不带题号，无法按小组归属）：", ""]
        L += lost_lines([("V4-472", diags.get("V4-472")), ("N1-472", None)]) + [""]
    L += timeout_lines()
    L += ["## 5. (Q-A) refine", "",
          "触发 = 原版流程第一步判为答不出；编辑精度 = edit-v1 在全部改动中随机 50 条（种子 %d）；命中列不适用（HotpotQA 没有 evidence 三元组），恒为 0。" % SEED, ""]
    L += H.q_section([("(Q-A)（A 472）", q_rdir(), QDIR / "edit_judge.jsonl"), ("(Q)（944，参考）", Q_SRC / "q" / "runs" / "bench_deeprefine", Q_SRC / "edit_judge.jsonl")])
    cx = ctx()
    L += ["## 6. 下游（读者修正 + equiv-v1）", "",
          "F1 为读者修正后的 F1；逐题合并 = 每题对各检索器等权平均后对题取均值（只取全部检索器都有结果的题）；各检索器列为同一组题上的单检索器 F1。"
          "Δ 为逐题差的均值（百分点），只取两边都进入统计的题；「各检索器 ΔF1」为同一组题上单检索器的差。", ""]
    for t in (10, 20):
        L += ["### topN %d" % t, ""]
        for f, title in FOLDS:
            L += table(title, fold_rows(cx, t, f), cx, t)
    for kg, t, _r in jobs():
        p = eval_dir(kg, t) / "attempts.jsonl"
        ca = H.all_calls(p) if p.exists() else []
        L.append("- 评测 %s bench@%d 的阅读调用：%d 次，命中缓存 %d。" % (KLAB[kg], t, len(ca), sum(x[3] for x in ca)))
    L += ["", "阅读修正时找不到修正回复的输出数：%s。" % ("；".join("%s %d" % kv for kv in sorted(cx.missing.items()) if kv[1]) or "0"), "", "失败调用重跑："]
    for kg, t, _r in jobs():
        d = eval_dir(kg, t)
        st = RB.rerun_state(d) if d.exists() else {"rounds": []}
        L.append("- %s bench@%d：%s。" % (KLAB[kg], t, "；".join("第 %d 轮 %d 对 / %d 题" % (x["round"], x["pairs"], x["questions"]) for x in st["rounds"]) or "无失败调用"))
    c = costs()
    L += ["", "## 7. 费用与耗时", "", "| 项 | 费用 |", "|---|---|"] + ["| %s | $%.4f |" % kv for kv in c.items()]
    L += ["| **合计** | **$%.4f** |" % sum(c.values()), ""]
    if e:
        L.append("运行前估计：$%.2f（上界 ×1.3 $%.2f），约 %.1f 小时（上界 %.1f）。" % (e["total"], e["upper"], e["hours"], e["hours_upper"]))
    sw, gaps = walls(OUT / "run.log") if (OUT / "run.log").exists() else ({}, [])
    if sw:
        L.append("实际耗时（run.log 中本次运行各阶段的墙钟时间，含中断前的各段，不含中断）：%s；合计 %.2f 小时。" % (
            "；".join("%s %.2f 小时" % (k, v / 3600) for k, v in sw.items()), sum(sw.values()) / 3600))
    if gaps:
        L.append("中断：%s。" % "；".join("%s 至 %s（%s）" % g for g in gaps))
    if (OUT / "STOPPED").exists():
        L.append("最近一次停止：%s" % (OUT / "STOPPED").read_text(encoding="utf-8").strip())
    return L + [""]


def report():
    import chain_check as C
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with C.NetGuard() as g:
        L = run_report()
    L += ["生成本报告时的联网连接尝试：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "hotpotqa.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---------------------------------------------------------------- main
def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "prepare":
        prepare()
    elif cmd == "estimate":
        estimate()
    elif cmd in STAGES or cmd == "post":
        stage(cmd)
    elif cmd == "run":
        run()
    elif cmd == "status":
        status()
    elif cmd == "spent":                               # offline: this run's money (heldout_half's guard reads the last line)
        c = costs()
        print(json.dumps(dict(parts=c, hotpot=sum(c.values())), ensure_ascii=False))
    elif cmd == "report":
        report()
    else:
        raise SystemExit("usage: heldout_hotpot.py prepare | estimate | run | status | spent | report | <stage>")


if __name__ == "__main__":
    main()
