"""The main-table DeepRefine runs again with DeepRefine's own actions (insert_edge, delete_edge, replace_node).

    PYTHONPATH=src:third_party:experiments python experiments/deeprefine_full.py run        # everything, resumable
    PYTHONPATH=src:third_party:experiments python experiments/deeprefine_full.py extra      # after run: ToG topN 20, Subgraph 2 hops
    PYTHONPATH=src:third_party:experiments python experiments/deeprefine_full.py simple     # after extra: SimpleGraph topN 10 and 20
    PYTHONPATH=src:third_party:experiments python experiments/deeprefine_full.py status

The earlier runs built DeepRefine with single_edge.build(insert_only=True), which dropped its delete_edge / replace_node
calls (reports/edit_quality/deeprefine_noop.md), and an insert on a pair that already had an edge rewrote its relation
(merge / replace by the old_fact rule), which DeepRefine itself does not do. two_level.refine_one now passes
insert_only=False and rewrite_existing=False: every action runs DeepRefine's code, an insert on an existing pair is a no-op,
and the old_fact judge is never called. Still ours: a new edge's vector is encoded like the precomputed ones
(single_edge.DocSideEdges). Everything else is the earlier runs' (checked before a run starts: the same settings, the same questions file): 2wiki (Q-dev) dev 500, HotpotQA
(Q-A) A 472, MuSiQue and LoCoMo (Q-A) A 500, DeepSeek-V4.1-Flash at temperature 0, at most 5 actions a question (DeepRefine's
benchmark default), one question after another on the growing copy of the original KG. The call cache is on: a request identical to an earlier one gets the stored reply.
Evaluation as the main table: Subgraph, ToG, HippoRAG, HippoRAG2 at topN 10 (2wiki dev 500 + test 500, HotpotQA 944, MuSiQue and
LoCoMo 1000), reruns of failed reader calls (at most 3 rounds), reader correction + equiv-v1 in an own store.
The evaluation reads export_clean (clean_export), not export.
Output: runs/deeprefine_full/<ds>/{q/runs/bench_deeprefine, eval/<split>@10, post}; the earlier runs are only read.
extra: the two extended settings of the main table on the same export_clean, as the earlier runs did them: ToG at topN 20, and
Subgraph at 2 hops (subgraph_2hop's "rag" command for 2wiki / HotpotQA, rag2hop for MuSiQue / LoCoMo); own post store (post_extra).
simple: SimpleGraph at topN 10 and 20, only for the five-retriever pooling of reports/paper/four_retrievers.md (post_simple).
One stage at a time. Stops on a 401 / 402 / 403, when the money passes LIMIT_USD, or when HOURS_MAX is exceeded.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
RUNS = REPO / "runs"
ROOT = RUNS / "deeprefine_full"
DS = ("2wiki", "hotpotqa", "musique", "locomo")
OLD = {"2wiki": RUNS / "heldout" / "2wiki" / "Qdev", "hotpotqa": RUNS / "heldout" / "hotpotqa" / "QA" / "q",
       "musique": RUNS / "musique" / "full" / "QA" / "q", "locomo": RUNS / "locomo" / "full" / "QA" / "q"}
NAME = "bench_deeprefine"
RTS = ("SubgraphRetriever", "TogV3Retriever", "HippoRAGRetriever", "HippoRAG2Retriever")
SPLITS = {"2wiki": ("dev", "test"), "hotpotqa": ("bench",), "musique": ("bench",), "locomo": ("bench",)}
JOBS = {"@10": (10, RTS), "@20": (20, ("TogV3Retriever",)), "@10_2hop": (10, ("SubgraphRetriever",)),
        "@10_simple": (10, ("SimpleGraphRetriever",)), "@20_simple": (20, ("SimpleGraphRetriever",))}
KINDS = {"post": ("@10",), "post_extra": ("@20", "@10_2hop"), "post_simple": ("@10_simple", "@20_simple")}     # post store -> its evaluations
LIMIT_USD, HOURS_MAX = 20.0, 8.0
# $ per 1M tokens, DeepInfra's model list on 2026-12-13
PRICE = {"deepseek": (0.20, 0.60), "reader": (0.02, 0.04)}


def qroot(ds):
    return ROOT / ds / "q"


def rdir(ds):
    return qroot(ds) / "runs" / NAME


def export(ds):
    return rdir(ds) / "export"


def clean_export(ds):
    """The export the retrievers read. DeepRefine's _replace_node removes the old node from the graph, and with it any edge its
    own _delete_edge did not take out first (a node replaced by itself, a neighbour whose name resolves to another node), but
    leaves that edge in edge_list, the embeddings and the faiss index. A retriever that meets such an entry fails on the
    missing graph edge, so a copy without these entries is written to export_clean; the graph itself is not touched."""
    from qcover.refine import export as EX
    src, out = export(ds), rdir(ds) / "export_clean"
    if (out / "export.json").exists():
        return out
    kw = dict(kg_name=json.loads((src / "export.json").read_text(encoding="utf-8"))["kg_name"])
    data = EX.load_export(src, **kw)
    kg = data["KG"]
    keep = [i for i, e in enumerate(data["edge_list"]) if kg.has_edge(*e)]
    gone = [list(map(str, e)) for e in data["edge_list"] if not kg.has_edge(*e)]
    for k in ("edge_list", "edge_embeddings"):
        data[k] = [data[k][i] for i in keep]
    tmp = out.with_name("export_clean.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    info = dict(json.loads((src / "export.json").read_text(encoding="utf-8")), source_export=str(src), edge_list=len(keep), dropped_edge_list_entries=gone)
    EX._write(data, kg, tmp, kw["kg_name"], info["encoder_model"], info)
    bad = EX.validate(EX.load_export(tmp, **kw))
    assert not bad, bad
    tmp.rename(out)
    return out


def eval_dir(ds, sp, n="@10"):
    return ROOT / ds / "eval" / (sp + n)


def post_root(ds, kind="post"):
    return ROOT / ds / kind


def log(msg):
    ROOT.mkdir(parents=True, exist_ok=True)
    line = "%s %s" % (time.strftime("%F %T"), msg)
    print(line, flush=True)
    with open(ROOT / "run.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# ---------------------------------------------------------------- money
def spent():
    from qcover.refine.rag_eval import attempt_totals
    usd = 0.0
    for p in ROOT.rglob("*attempts.jsonl"):
        if p.name == "embed_attempts.jsonl":
            continue
        reader = "eval" in p.parts or any("reader_fix" in x for x in p.parts)
        a, b = PRICE["reader" if reader else "deepseek"]
        t = attempt_totals(p)
        usd += (t["prompt_tokens"] * a + t["completion_tokens"] * b) / 1e6
    return usd


def log_paths():
    return [p for p in ROOT.rglob("*attempts.jsonl")] + list(ROOT.rglob("stdout.log"))


# ---------------------------------------------------------------- stages (each in its own process, DQ_SETTING = the dataset)
def setup(ds):
    """The dataset's own (Q) process setup, with two_level's step-2 directory moved to this run's."""
    import two_level as M
    if ds == "2wiki":
        import heldout_half  # noqa: F401
    elif ds == "hotpotqa":
        import heldout_hotpot as HP
        HP.q_setup()
    elif ds == "musique":
        import musique_full as MF
        MF.q_setup()
    else:
        import locomo_full as LF
        LF.q_setup()
    assert M.DATASET == ds, (M.DATASET, ds)
    M.S2 = qroot(ds)
    return M


def refine(ds):
    from qcover.refine import runner as RR
    M = setup(ds)
    q = qroot(ds) / "questions_bench.jsonl"
    q.parent.mkdir(parents=True, exist_ok=True)
    if not q.exists():
        shutil.copyfile(OLD[ds] / "questions_bench.jsonl", q)
    assert q.read_bytes() == (OLD[ds] / "questions_bench.jsonl").read_bytes()
    old = json.loads((OLD[ds] / "runs" / NAME / "run.json").read_text(encoding="utf-8"))["settings"]
    new = RR.refine_settings(checkpoint_every=100)
    assert old == new, {k: (old.get(k), new.get(k)) for k in set(old) | set(new) if old.get(k) != new.get(k)}
    M.refine_one("bench", "deeprefine", step=2)


def eval_cmd(ds, sp, n="@10"):
    import batch_nq as N
    data, (topn, rts) = clean_export(ds), JOBS[n]
    if ds in ("2wiki", "hotpotqa"):
        cmd = N.job_cmd(ds, sp, topn, rts, data=data, out=eval_dir(ds, sp, n))
        assert cmd[1:3] == ["-m", "qcover.refine.rag_eval"], cmd[:3]
        return [sys.executable, str(REPO / "experiments" / "subgraph_2hop.py"), "rag"] + cmd[3:] if "2hop" in n else cmd
    import locomo_full as LF
    import musique_full as MF
    M = MF if ds == "musique" else LF
    M.questions_file()
    M.export, M.eval_dir = (lambda kg: data), (lambda kg, _n: eval_dir(ds, sp, n))
    return M.job_cmd("QA", n, topn, rts)


def post(ds, kind="post"):
    import batch_nq as N
    import pooled as P
    from qcover.refine import guard_eval as GE
    if ds == "musique":
        import musique_full as MF
        MF.qindex_patch()
    elif ds == "locomo":
        import locomo_full as LF
        LF.qindex_patch()
    sets = [JOBS[n] + (P.drop_failed(GE.read_results(eval_dir(ds, sp, n) / "results.jsonl"), list(JOBS[n][1]))[0],) for n in KINDS[kind] for sp in SPLITS[ds]]
    N.stage_post((ds,), root=post_root(ds, kind), sets=sets)


# ---------------------------------------------------------------- driver
def watch(p, what, mark, t_run):
    import refine_guard as RG
    t = 0.0
    while p.poll() is None:
        time.sleep(5)
        err = RG.new_auth_error(log_paths(), mark)
        why = "a call got %s" % err if err else None
        if not why and time.time() - t > 60:
            t, s = time.time(), spent()
            (ROOT / "spent.txt").write_text("%.4f\n" % s, encoding="utf-8")
            why = "spent $%.2f > $%.2f" % (s, LIMIT_USD) if s > LIMIT_USD else \
                "%.1f hours > %.1f" % ((time.time() - t_run) / 3600, HOURS_MAX) if time.time() - t_run > HOURS_MAX * 3600 else None
        if why:
            p.terminate()
            (ROOT / "STOPPED").write_text("%s in %s\n" % (why, what), encoding="utf-8")
            raise SystemExit("stopped: %s in %s" % (why, what))


def job(cmd, what, out, t_run, ds):
    import refine_guard as RG
    import ext_eval as X
    out.parent.mkdir(parents=True, exist_ok=True)
    log(what)
    t0, mark = time.time(), RG.log_sizes(log_paths())
    with open(out, "a", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, cwd=REPO, env=dict(X._env(), DQ_SETTING=ds), stdout=fh, stderr=subprocess.STDOUT)
        watch(p, what, mark, t_run)
    with open(ROOT / "timing.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(stage=what, seconds=round(time.time() - t0, 1), rc=p.returncode, end=time.strftime("%F %T"))) + "\n")
    log("%s: rc %s, %.1f min, spent $%.3f" % (what, p.returncode, (time.time() - t0) / 60, spent()))
    return p.returncode


def evaluate(ds, kind, me, t_run):
    """The evaluations of a post store (failed reader calls rerun, at most 3 rounds), then their reader correction + equiv-v1."""
    import batch_nq as N
    import pooled as P
    import retrieval_budget as RB
    for n in KINDS[kind]:
        for sp in SPLITS[ds]:
            d, rts = eval_dir(ds, sp, n), JOBS[n][1]
            while True:
                if not N.eval_ok(d):
                    d.mkdir(parents=True, exist_ok=True)
                    cmd = json.loads(subprocess.run(me + ["cmd", ds, sp, n], cwd=REPO, env=dict(os.environ, DQ_SETTING=ds), stdout=subprocess.PIPE, text=True,
                                                    check=True).stdout.strip().splitlines()[-1])
                    job(cmd, "eval %s %s%s" % (ds, sp, n), d / "stdout.log", t_run, ds)
                    if not N.eval_ok(d):
                        raise SystemExit("evaluation %s %s%s: errors; see %s" % (ds, sp, n, d))
                if not RB.needs_rerun(d, rts):
                    break
                log("rerun %s %s%s: %s failed pairs" % (ds, sp, n, RB.strip_failed(d, rts)))
    if not P.done_post(post_root(ds, kind), [eval_dir(ds, sp, n) for n in KINDS[kind] for sp in SPLITS[ds]]):
        if job(me + [kind, ds], "%s %s" % (kind, ds), ROOT / ds / "post.log", t_run, ds):
            raise SystemExit("post %s failed" % ds)


def more(kind):
    me, t_run = [sys.executable, str(Path(__file__).resolve())], time.time()
    assert (ROOT / "DONE").exists(), "run first"
    (ROOT / "STOPPED").unlink(missing_ok=True)
    for ds in DS:
        evaluate(ds, kind, me, t_run)
    log("%s done, spent $%.3f" % (kind, spent()))


def run():
    me, t_run = [sys.executable, str(Path(__file__).resolve())], time.time()
    (ROOT / "STOPPED").unlink(missing_ok=True)
    for ds in DS:
        if not (rdir(ds) / "summary.json").exists():
            if job(me + ["refine", ds], "refine %s" % ds, ROOT / ds / "refine.log", t_run, ds) or not (rdir(ds) / "summary.json").exists():
                raise SystemExit("refine %s failed; see %s" % (ds, ROOT / ds / "refine.log"))
    for ds in DS:
        evaluate(ds, "post", me, t_run)
    (ROOT / "DONE").write_text(time.strftime("%F %T") + "\n", encoding="utf-8")
    log("all done, spent $%.3f" % spent())


def status():
    for ds in DS:
        q = rdir(ds) / "queries.jsonl"
        n = sum(1 for _ in open(q, encoding="utf-8")) if q.exists() else 0
        ev = {sp + n: sum(1 for _ in open(eval_dir(ds, sp, n) / "results.jsonl", encoding="utf-8")) if (eval_dir(ds, sp, n) / "results.jsonl").exists() else 0 for n in JOBS for sp in SPLITS[ds]}
        print(ds, "refined", n, "done" if (rdir(ds) / "summary.json").exists() else "", "| evaluated", ev, "| post", (post_root(ds) / "post10" / "equiv" / "judgments.jsonl").exists())
    print("spent $%.3f" % spent())


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "cmd":
        print(json.dumps(eval_cmd(*sys.argv[2:])))
    elif c == "refine":
        refine(sys.argv[2])
    elif c in KINDS:
        post(sys.argv[2], c)
    else:
        {"run": run, "extra": lambda: more("post_extra"), "simple": lambda: more("post_simple"), "status": status}[c]()
