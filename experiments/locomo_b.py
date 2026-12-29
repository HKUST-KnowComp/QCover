"""LoCoMo plan B (final configuration): V4-500B and N1-500B on the shipped KG with the speakers added to the hubs. Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/locomo_b.py prepare    # offline: regions, groups, passages
    PYTHONPATH=src:third_party:experiments python experiments/locomo_b.py estimate   # offline: cost and time (plan A's LoCoMo rates)
    PYTHONPATH=src:third_party:experiments python experiments/locomo_b.py run        # every stage, one at a time, guarded
    PYTHONPATH=src:third_party:experiments python experiments/locomo_b.py report     # offline: reports/locomo/planB.md, main-table csv

Everything as plan A (experiments/locomo_full.py, reports/locomo/full.md) except two settings:
- hubs: H_rel+lit (15) plus the 18 speaker entities (locomo10.json speaker_a / speaker_b, exact name match with the graph's
  entities as reports/locomo/coverage.md §2; the lower-case "audrey" not added), 29 hubs;
- first level: batch_refine.packed_regions at B = 16 (N = 500 regions with load, Cov 0.988).
Passages by provenance, b = 5, the anchor rule, defect-gen-dense-v2, within-group dedup, defect-check-v1, batch-v3-direct, the
write rules, output limit 32768, edit limit min(240, max(30, n)), streamed refine, N1 = batch-v3-direct-noq with V4's per
region limit: unchanged (locomo_full's code, its module globals pointed at runs/locomo/planB).
Only V4-500B and N1-500B are generated, refined, judged and evaluated; original, (Q-A), GraphRefine, V4-100 and N1-100 keep
their runs/locomo/full evaluations (read only). The reader correction / equiv-v1 store is runs/locomo/planB/post (every
KG's sets; the old ones hit the call cache). Guard: the calls under runs/locomo/planB against $12; a 401 / 402 / 403 stops.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import locomo_full as LF  # noqa: E402

A_OUT = REPO / "runs" / "locomo" / "full"                  # plan A (read only)
A_V4, A_N1 = A_OUT / "V4-100", A_OUT / "N1-100"
OUT = REPO / "runs" / "locomo" / "planB"
REP = config.reports_dir() / "locomo" / "planB.md"
B, TARGET_N = 16, 500
LIMIT_USD = 12.0
NEW = ("V4-500B", "N1-500B")
KGS = ("original", "QA", "V4-100", "N1-100", "GraphRefine", "V4-500B", "N1-500B")
STAGES = ("gen", "dedup", "check", "refine", "rebuild", "judge", "n1refine", "n1rebuild", "n1judge")
SPEAKER_SKIP = ("audrey",)                                 # coverage.md §2: a case variant, not added
_REG = []


def speakers():
    import locomo_coverage as LC
    return sorted({n for _c, a, b in LC.speakers() for n in (a, b)})


def regions():
    """(the batch_refine.graph dict with the speakers added to H, packed_regions at B)."""
    if _REG:
        return _REG[0]
    import batch_refine as BR
    import locomo_coverage as LC
    LF.patch()
    Gr = BR.graph()
    g = Gr["g"]
    names = set(speakers())
    S = np.asarray([str(x) in names for x in g.names], dtype=bool)
    assert int(S.sum()) == 18 and not any(str(x) in SPEAKER_SKIP for x in np.asarray(g.names, dtype=object)[S]), int(S.sum())
    G1 = LC.make_G(g, Gr["H"] | S)
    G1["speakers"] = S
    _REG.append((G1, BR.packed_regions(G1, B)))
    return _REG[0]


def export(kg):
    return {"original": "original", "QA": LF.q_rdir() / "export", "V4-100": A_V4 / LF.G / "export_fixed", "N1-100": A_N1 / LF.G1 / "export_fixed",
            "GraphRefine": LF.GROUT / "locomo" / "full" / "export_fixed",
            "V4-500B": OUT / "V4-500B" / LF.G / "export_fixed", "N1-500B": OUT / "N1-500B" / LF.G1 / "export_fixed"}[kg]


def eval_dir(kg, n):
    return (OUT if kg in NEW else A_OUT) / "eval" / kg / ("bench" + n)


def a_rdir(kg):
    return {"V4-100": A_V4 / LF.G / "runs" / LF.G, "N1-100": A_N1 / LF.G1 / "runs" / LF.G1}[kg]


def b_rdir(kg):
    return {"V4-500B": LF.rdir("V4-100"), "N1-500B": LF.rdir("N1-100")}[kg]


def cost_parts():
    """Only this run's calls (plan A's are not counted against the guard)."""
    import refine_downstream_paper_eval as PE
    gd = LF.gen_dir()
    parts = [("V4-500B 出题", gd / "gen" / "attempts.jsonl", "QCOVER_JUDGE"), ("V4-500B defect-check-v1 抽查", gd / "check" / "attempts.jsonl", "QCOVER_JUDGE")]
    for kg, d, g in (("V4-500B", LF.V4OUT, LF.G), ("N1-500B", LF.N1OUT, LF.G1)):
        parts += [("%s refine" % kg, b_rdir(kg) / "llm_attempts.jsonl", "QCOVER_REFINE"), ("%s old_fact 判定" % kg, b_rdir(kg) / "attempts.jsonl", "QCOVER_JUDGE"),
                  ("%s 编辑判定（edit-v1-nq，50 条）" % kg, d / g / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]
    parts += [("评测 %s bench%s" % (kg, n), eval_dir(kg, n) / "attempts.jsonl", PE.READER_ENV) for kg, n, _t, _r in LF.jobs() if kg in NEW]
    parts += [("作废的评测 %s" % a.parent.relative_to(OUT / "eval" / "_invalid"), a, PE.READER_ENV)
              for a in sorted((OUT / "eval" / "_invalid").glob("*/*/*/attempts.jsonl"))]
    parts += [("读者修正", a, PE.READER_ENV) for a in sorted(LF.POST.glob("post*/reader_fix*/attempts.jsonl"))]
    parts += [("equiv-v1", a, "QCOVER_JUDGE") for a in sorted(LF.POST.glob("post*/equiv*/attempts.jsonl"))]
    return parts


def _patch():
    if getattr(LF, "_plan_b", False):
        return
    LF.OUT, LF.REP = OUT, REP
    LF.V4OUT, LF.N1OUT, LF.POST = OUT / "V4-500B", OUT / "N1-500B", OUT / "post"
    LF.B, LF.TARGET_N, LF.LIMIT_USD = B, TARGET_N, LIMIT_USD
    LF.KGS = KGS
    LF.KLAB.update({k: k for k in NEW})
    LF.regions, LF.export, LF.eval_dir, LF.cost_parts = regions, export, eval_dir, cost_parts
    n1p = LF.n1_patch

    def n1_patch():
        A = n1p()
        A.GLAB[LF.G1] = "N1-500B"
        return A
    LF.n1_patch = n1_patch
    LF._plan_b = True


_patch()


# ---------------------------------------------------------------- estimate (offline; plan A's LoCoMo rates)
def a_rates():
    import batch_full as BF
    import defect_q as DQ
    import dense_v4 as D
    import heldout_half as H
    s0 = json.loads((A_V4 / "sample.json").read_text(encoding="utf-8"))
    text, graph = DQ.text_dict(), DQ.kg()
    ga = A_V4 / "dense" / "gen" / "attempts.jsonl"
    u = D.usage(ga)
    gh, gc = D.span_hours(ga)
    q0 = LF._jsonl(A_V4 / "dense" / "questions_dedup.jsonl")
    recs = LF._jsonl(a_rdir("V4-100") / "queries.jsonl")
    nq0 = Counter(int(q["region"]) for q in q0)
    kr = [r for r in recs if not r.get("llm_truncated")]
    kappa = sum(r["completion_tokens"] for r in kr) / sum(LF.limit(nq0.get(int(r["meta"]["region"]), 0)) for r in kr)
    in_rate = sum(r["prompt_tokens"] for r in recs) / (D.ctx_chars(s0, text, graph) + sum(len(q["question"]) + 1 for q in q0))
    out_all = sum(r["completion_tokens"] for r in recs)
    gk0 = H.prompt_keys(s0, text, graph)
    q_in, q_out = D.BB_price("QCOVER_REFINE")
    j_in, j_out = D.BB_price("QCOVER_JUDGE")
    ev = {}
    for kg in ("original", "QA", "V4-100", "N1-100", "GraphRefine"):
        ev[kg] = BF.cost_of([(A_OUT / "eval" / kg / ("bench" + n) / "attempts.jsonl", "QCOVER_PAPER_READER") for n in ("@10", "@20", "@10_2hop")])
    tm = [json.loads(x) for x in open(A_OUT / "timing.jsonl", encoding="utf-8")]
    ev_h = {kg: sum(t["seconds"] for t in tm if t["stage"].startswith("eval %s " % LF.KLAB[kg])) / 3600 for kg in ev}
    post_usd = BF.cost_of([(p, "QCOVER_PAPER_READER") for p in (A_OUT / "post").glob("post*/reader_fix*/attempts.jsonl")] +
                          [(p, "QCOVER_JUDGE") for p in (A_OUT / "post").glob("post*/equiv*/attempts.jsonl")])
    return dict(gen_in_per_char=sum(x[0] for x in u) / sum(len(v) for v in gk0.values()), gen_out_per_call=float(np.mean([x[1] for x in u])),
                gen_calls_per_hour=gc / gh, per_group=len(q0) / sum(len(x["groups"]) for x in s0["reg"].values()),
                per_triple=len(q0) / sum(len(x["edges"]) for x in s0["reg"].values()),
                qchars=float(np.mean([len(x["question"]) + 1 for x in q0])), kappa=kappa, in_rate=in_rate,
                oldfact_usd_per_out=BF.cost_of([(a_rdir("V4-100") / "attempts.jsonl", "QCOVER_JUDGE")]) / out_all,
                batch_seconds=float(np.mean([r["latency_s"] for r in recs])), batch_out=float(np.mean([r["completion_tokens"] for r in recs])),
                judge_usd=BF.cost_of([(A_V4 / LF.G / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]),
                check_usd=BF.cost_of([(A_V4 / "dense" / "check" / "attempts.jsonl", "QCOVER_JUDGE")]),
                eval_usd=ev, eval_hours=ev_h, post_usd=post_usd, post_hours=sum(t["seconds"] for t in tm if t["stage"] == "post") / 3600,
                prices=dict(q_in=q_in, q_out=q_out, j_in=j_in, j_out=j_out))


def estimate():
    import defect_q as DQ
    import dense_v4 as D
    import heldout_half as H
    LF.v4()
    rr = a_rates()
    pr = rr["prices"]
    s = LF.sample()
    text, graph = DQ.text_dict(), DQ.kg()
    gk = H.prompt_keys(s, text, graph)
    gin = rr["gen_in_per_char"] * sum(len(v) for v in gk.values())
    gout = rr["gen_out_per_call"] * len(gk)
    gen = dict(groups=len(gk), tokens_in=gin, tokens_out=gout, usd=(gin * pr["j_in"] + gout * pr["j_out"]) / 1e6, hours=len(gk) / rr["gen_calls_per_hour"])
    cch = D.ctx_chars(s, text, graph)

    def refine(nb):
        rin = rr["in_rate"] * (cch + sum(nb.values()) * rr["qchars"])
        outs = [min(float(LF.MAX_OUT), rr["kappa"] * LF.limit(int(round(n)))) for n in nb.values()]
        share = cch / (cch + sum(nb.values()) * rr["qchars"])
        return dict(batches=len(nb), questions_est=sum(nb.values()), tokens_in=rin, tokens_out=sum(outs), usd=(rin * pr["q_in"] + sum(outs) * pr["q_out"]) / 1e6,
                    hours=sum(rr["batch_seconds"] * o / rr["batch_out"] for o in outs) / 8 / 3600, context_share=share,
                    n1_usd=(rin * share * pr["q_in"] + sum(outs) * pr["q_out"]) / 1e6, old_fact=rr["oldfact_usd_per_out"] * sum(outs))
    by_group = refine({r: rr["per_group"] * len(s["reg"][str(r)]["groups"]) for r in s["regions"]})
    by_triple = refine({r: rr["per_triple"] * len(s["reg"][str(r)]["edges"]) for r in s["regions"]})
    rf = max(by_group, by_triple, key=lambda x: x["usd"] + x["n1_usd"] + 2 * x["old_fact"])
    ev_usd, ev_h = max(rr["eval_usd"].values()), max(rr["eval_hours"].values())
    rows = [("V4-500B 出题", gen["usd"], gen["hours"]), ("V4-500B defect-check-v1 抽查", rr["check_usd"], 0.02),
            ("V4-500B refine", rf["usd"], rf["hours"]), ("V4-500B old_fact 判定", rf["old_fact"], 0.0), ("V4-500B 编辑判定（edit-v1-nq，50 条）", rr["judge_usd"], 0.01),
            ("N1-500B refine", rf["n1_usd"], rf["hours"]), ("N1-500B old_fact 判定", rf["old_fact"], 0.0), ("N1-500B 编辑判定（edit-v1-nq，50 条）", rr["judge_usd"], 0.01)]
    rows += [("评测 %s（topN 10 / 20 / 2 跳）" % k, ev_usd, ev_h) for k in NEW]
    rows += [("读者修正 + equiv-v1（两个新 KG）", rr["post_usd"] * 2 / 5, rr["post_hours"])]
    out = dict(gen=gen, refine_by_group=by_group, refine_by_triple=by_triple, refine_used="by_group" if rf is by_group else "by_triple",
               rates=rr, rows=rows, total=sum(r[1] for r in rows), hours=sum(r[2] for r in rows), limit=LIMIT_USD)
    out["upper"], out["hours_upper"] = out["total"] * 1.3, out["hours"] * 1.3
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "estimate.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    for r in rows:
        print("%-44s $%.4f %.2f h" % r)
    print("refine questions est: by group %.0f, by triple %.0f (used %s)" % (by_group["questions_est"], by_triple["questions_est"], out["refine_used"]))
    print("total $%.2f (upper $%.2f), %.1f h (upper %.1f h); guard $%.2f" % (out["total"], out["upper"], out["hours"], out["hours_upper"], LIMIT_USD))
    return out


# ---------------------------------------------------------------- run
def run():
    import batch_nq as N
    import refine_guard as RG
    import retrieval_budget as RB
    e = json.loads((OUT / "estimate.json").read_text(encoding="utf-8"))
    if e["total"] > LIMIT_USD:
        raise SystemExit("estimate $%.2f over the guard $%.2f" % (e["total"], LIMIT_USD))
    for kg, n, _t, _r in LF.jobs():
        if kg not in NEW:
            assert N.eval_ok(eval_dir(kg, n)), (kg, n)
    (OUT / "STOPPED").unlink(missing_ok=True)
    me = str(Path(__file__).resolve())
    LF.log("== run start")
    for st in STAGES:                                  # one stage at a time (no two DeepInfra jobs at once)
        if LF.done(st):
            continue
        RG.aside(LF.judge_file(st))
        LF.log(st)
        t0, mark = time.time(), RG.log_sizes(LF.log_paths())
        p = subprocess.Popen([sys.executable, me, st], cwd=REPO, env=LF._env(True, st in LF.STREAMED))
        LF._watch(p, st, mark)
        if p.returncode or not LF.done(st):
            LF.log("stage %s failed (rc %s)" % (st, p.returncode))
            raise SystemExit("stage %s failed (rc %s)" % (st, p.returncode))
        LF._timing(st, t0)
        LF.log("%s done, spent $%.4f" % (st, LF.guard()[0]))
    for kg, n, t, r in LF.jobs():                      # one evaluation job at a time, the new KGs only
        if kg not in NEW:
            continue
        d, job = eval_dir(kg, n), "%s bench%s" % (kg, n)
        t0 = time.time()
        while True:
            if not N.eval_ok(d):
                d.mkdir(parents=True, exist_ok=True)
                LF.log("eval " + job)
                mark = RG.log_sizes(LF.log_paths())
                p = subprocess.Popen(LF.job_cmd(kg, n, t, r), cwd=REPO, env=LF._env(False), stdout=open(d / "stdout.log", "a", encoding="utf-8"),
                                     stderr=subprocess.STDOUT)
                LF._watch(p, "eval " + job, mark)
                if not N.eval_ok(d):
                    LF.log("evaluation %s: errors or a 402" % job)
                    raise SystemExit("evaluation %s: errors or a 402; see %s" % (job, d))
            if not RB.needs_rerun(d, r):
                break
            pairs, nq = RB.strip_failed(d, r)
            LF.log("rerun %s round %d: %d failed pairs in %d questions" % (job, len(RB.rerun_state(d)["rounds"]), pairs, nq))
        if time.time() - t0 > 30:
            LF._timing("eval " + job, t0)
            LF.log("eval %s done, spent $%.4f" % (job, LF.guard()[0]))
    if not LF.post_done():
        LF.log("post")
        t0, mark = time.time(), RG.log_sizes(LF.log_paths())
        p = subprocess.Popen([sys.executable, me, "post"], cwd=REPO, env=LF._env(False))
        LF._watch(p, "post", mark)
        if p.returncode:
            raise SystemExit("post failed (rc %d)" % p.returncode)
        LF._timing("post", t0)
    LF.log("== run done, spent $%.4f of $%.2f" % LF.guard())


def status():
    import batch_nq as N
    print(json.dumps(dict(stages={s: LF.done(s) for s in STAGES}, eval={"%s %s" % (kg, n): N.eval_ok(eval_dir(kg, n)) for kg, n, _t, _r in LF.jobs()},
                          post=LF.post_done(), guard=LF.guard()), indent=1, ensure_ascii=False, default=float))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd in STAGES + ("post",):
        return LF.stage(cmd)
    {"prepare": LF.prepare, "estimate": estimate, "run": run, "status": status,
     "report": lambda: __import__("locomo_b_report").report()}[cmd]()


if __name__ == "__main__":
    main()
