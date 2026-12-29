"""Table 1's HippoRAG / HippoRAG2 again on the graphs with corrected new-node source passages (node_source_fix.py): QCover,
DeepRefine and GraphRefine on the four datasets. Each evaluation is the original job (same questions, question ids, reader,
topN 10, harness) with --data the corrected export and only the two retrievers; Subgraph / ToG and the original KG do not
change (no new nodes, or retrievers that ignore file_id). Reader correction + equiv-v1 in an own store per graph. All calls
on DeepInfra, one job at a time.

    PYTHONPATH=src:third_party:experiments python experiments/hippo_rerun.py cmds              # print every job (offline)
    ... hippo_rerun.py run                                                                       # evaluations + post, resumable
    DQ_SETTING=<ds> ... hippo_rerun.py cmd <method> <ds> <split> | post <method> <ds>            # (internal)

-> runs/node_source_fix/main_eval/<method>/<ds>/<split>@10, runs/node_source_fix/main_post/<method>/<ds>
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
RUNS = REPO / "runs"
ROOT = RUNS / "node_source_fix"
EVAL, POST = ROOT / "main_eval", ROOT / "main_post"
DS = ("2wiki", "hotpotqa", "musique", "locomo")
METHODS = ("qcover", "deeprefine", "graphrefine")
HIPPO = ("HippoRAGRetriever", "HippoRAG2Retriever")
SPLITS = {"2wiki": ("dev", "test"), "hotpotqa": ("bench",), "musique": ("bench",), "locomo": ("bench",)}
# the evaluations Table 1 reads (summary.json: the same export before the correction, topN 10, these questions)
ORIG = {("qcover", "2wiki"): RUNS / "v4cap/2wiki/eval/V4c", ("qcover", "hotpotqa"): RUNS / "heldout/hotpotqa/eval/V4-472",
        ("qcover", "musique"): RUNS / "musique/full/eval/V4-500", ("qcover", "locomo"): RUNS / "locomo/planB/eval/V4-500B",
        ("graphrefine", "2wiki"): RUNS / "graphrefine/2wiki/eval", ("graphrefine", "hotpotqa"): RUNS / "graphrefine/hotpotqa/eval",
        ("graphrefine", "musique"): RUNS / "musique/full/eval/GraphRefine", ("graphrefine", "locomo"): RUNS / "locomo/full/eval/GraphRefine",
        **{("deeprefine", ds): RUNS / "deeprefine_full" / ds / "eval" for ds in DS}}
PRICE = {"reader": (0.02, 0.04), "deepseek": (0.20, 0.60)}       # DeepInfra $ / 1M tokens: Llama-3.1-8B-Instruct-Turbo (2026-12-21), DeepSeek-V4.1-Flash (2026-12-13, unchanged 2026-12-21)
LIMIT_USD, ROUNDS = 12.0, 3


def orig_dir(m, ds, sp):
    return ORIG[(m, ds)] / (sp + "@10")


def eval_dir(m, ds, sp):
    return EVAL / m / ds / (sp + "@10")


def post_root(m, ds):
    return POST / m / ds


def log(msg):
    ROOT.mkdir(parents=True, exist_ok=True)
    line = "%s %s" % (time.strftime("%F %T"), msg)
    print(line, flush=True)
    with open(ROOT / "main_run.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def spent():
    from qcover.refine.rag_eval import attempt_totals
    usd = 0.0
    for base in (EVAL, POST):
        for p in base.rglob("*attempts.jsonl"):
            a, b = PRICE["deepseek" if "equiv" in str(p) else "reader"]
            t = attempt_totals(p)
            usd += (t["prompt_tokens"] * a + t["completion_tokens"] * b) / 1e6
    return usd


def cmd(m, ds, sp):
    """The original job's command with the corrected export, the two retrievers and this run's directory."""
    import batch_nq as N
    import node_source_fix as NS
    data, out = NS.out_dir(m, ds), eval_dir(m, ds, sp)
    assert (data / "export.json").exists(), data
    if ds in ("2wiki", "hotpotqa"):
        return N.job_cmd(ds, sp, 10, HIPPO, data=data, out=out)
    FM = __import__("musique_full" if ds == "musique" else "locomo_full")
    FM.questions_file()
    FM.export, FM.eval_dir = (lambda kg: data), (lambda kg, _n: out)
    return FM.job_cmd("QA", "@10", 10, HIPPO)


def same_setup(m, ds, sp):
    """The new evaluation asks what the original asked: questions, question file, reader, topN, harness patches."""
    a = json.loads((orig_dir(m, ds, sp) / "summary.json").read_text(encoding="utf-8"))
    b = json.loads((eval_dir(m, ds, sp) / "summary.json").read_text(encoding="utf-8"))
    keys = ("dataset", "questions", "questions_file", "bench_sha256", "reader_model", "reader_env", "topN", "harness_patches", "stochastic_sample")
    diff = {k: (a.get(k), b.get(k)) for k in keys if a.get(k) != b.get(k)}
    assert not diff, (m, ds, sp, diff)
    assert set(open_ids(orig_dir(m, ds, sp))) == set(open_ids(eval_dir(m, ds, sp))), (m, ds, sp)


def open_ids(d):
    with open(d / "results.jsonl", encoding="utf-8") as fh:
        return [json.loads(x)["_id"] for x in fh if x.strip()]


def post(m, ds):
    import batch_nq as N
    import pooled as P
    from qcover.refine import guard_eval as GE
    assert os.environ.get("DQ_SETTING") == ds
    if ds in ("musique", "locomo"):
        __import__("musique_full" if ds == "musique" else "locomo_full").qindex_patch()
    sets = [(10, HIPPO, P.drop_failed(GE.read_results(eval_dir(m, ds, sp) / "results.jsonl"), list(HIPPO))[0]) for sp in SPLITS[ds]]
    N.stage_post((ds,), root=post_root(m, ds), sets=sets)


def job(c, out, what, ds):
    import ext_eval as X
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as fh:
        p = subprocess.Popen(c, cwd=REPO, env=dict(X._env(), DQ_SETTING=ds), stdout=fh, stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(30)
            s = spent()
            (ROOT / "main_spent.txt").write_text("%.4f\n" % s, encoding="utf-8")
            if s > LIMIT_USD:
                p.terminate()
                raise SystemExit("stopped: spent $%.2f > $%.2f in %s" % (s, LIMIT_USD, what))
    log("%s: rc %s, %.1f min, spent $%.3f" % (what, p.returncode, (time.time() - t0) / 60, spent()))
    return p.returncode


def run():
    import batch_nq as N
    import pooled as P
    import retrieval_budget as RB
    me = [sys.executable, str(Path(__file__).resolve())]
    log("start, spent $%.3f" % spent())
    for ds in DS:
        for m in METHODS:
            for sp in SPLITS[ds]:
                d = eval_dir(m, ds, sp)
                for _ in range(ROUNDS + 1):
                    if not N.eval_ok(d):
                        if N.has_402(d):
                            raise SystemExit("a 402 (balance) in %s: top up, remove the directory's failed rows or the directory, run again" % d)
                        d.mkdir(parents=True, exist_ok=True)
                        c = json.loads(subprocess.run(me + ["cmd", m, ds, sp], cwd=REPO, env=dict(os.environ, DQ_SETTING=ds), stdout=subprocess.PIPE, text=True,
                                                      check=True).stdout.strip().splitlines()[-1])
                        job(c, d / "stdout.log", "eval %s %s %s" % (m, ds, sp), ds)
                        if not N.eval_ok(d):
                            raise SystemExit("evaluation %s %s %s: errors or a 402; see %s" % (m, ds, sp, d))
                    if not RB.needs_rerun(d, HIPPO):
                        break
                    log("rerun %s %s %s: %s failed pairs" % (m, ds, sp, RB.strip_failed(d, HIPPO)))
                same_setup(m, ds, sp)
            if not P.done_post(post_root(m, ds), [eval_dir(m, ds, sp) for sp in SPLITS[ds]]):
                if job(me + ["post", m, ds], post_root(m, ds) / "post.log", "post %s %s" % (m, ds), ds):
                    raise SystemExit("post %s %s failed" % (m, ds))
    (ROOT / "MAIN_DONE").write_text(time.strftime("%F %T") + "\n", encoding="utf-8")
    log("all done, spent $%.3f" % spent())


def cmds():
    for ds in DS:
        for m in METHODS:
            for sp in SPLITS[ds]:
                out = subprocess.run([sys.executable, str(Path(__file__).resolve()), "cmd", m, ds, sp], cwd=REPO, env=dict(os.environ, DQ_SETTING=ds),
                                     stdout=subprocess.PIPE, text=True, check=True).stdout.strip().splitlines()[-1]
                c = json.loads(out)
                o = json.loads((orig_dir(m, ds, sp) / "summary.json").read_text(encoding="utf-8"))
                q = c[c.index("--questions") + 1] if "--questions" in c else "(default: %s)" % o.get("questions_file")
                print(m, ds, sp, "| data", c[c.index("--data") + 1], "| questions", q, "| orig", o.get("questions_file"), o.get("questions"),
                      "| qids", c[c.index("--qids") + 1] if "--qids" in c else "-", "| rts", c[c.index("--retrievers") + 1])


def main():
    c = sys.argv[1]
    if c == "cmd":
        print(json.dumps(cmd(*sys.argv[2:5])))
    elif c == "post":
        post(*sys.argv[2:4])
    elif c == "cmds":
        cmds()
    elif c == "run":
        run()
    else:
        raise SystemExit("unknown command %r" % c)


if __name__ == "__main__":
    main()
