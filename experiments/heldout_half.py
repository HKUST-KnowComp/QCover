"""Held-out half control (2wiki): (Q-dev) refines on the bench dev 500 only, V4-500 is V4-cap1 with the first level's B
chosen for about 500 non-empty regions; everything is evaluated on the bench test 500 only. Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/heldout_half.py bsearch    # offline: B grid, B for 500
    PYTHONPATH=src:third_party:experiments python experiments/heldout_half.py prepare    # offline: V4-500 groups, passages, reuse
    PYTHONPATH=src:third_party:experiments python experiments/heldout_half.py estimate   # offline: cost and time
    PYTHONPATH=src:third_party:experiments python experiments/heldout_half.py run        # every stage, guarded (LIMIT_USD)
    PYTHONPATH=src:third_party:experiments python experiments/heldout_half.py report     # offline: reports/heldout/2wiki.md

(Q-dev): bench_driven's refine unchanged ((Q)'s flow and settings: two_level.refine_one, design "bench", DeepRefine one
query at a time, cumulative from a copy of the original KG, insert only, relation fix by old_fact), the queries = (Q)'s
query file (runs/fix/q/2wiki/questions_bench.jsonl) restricted to its dev 500, in its order; edit-v1 as bench_driven.
V4-500: dense_v4's V4-cap1 stages unchanged (hub rule, b = 5 groups, group_anchor, defect-gen-dense-v2, within-group
dedup, batch-v3-direct, V2m write rules, limit min(120, max(30, n))) on batch_refine.packed_regions at B500 = the B from
the largest non-hub hub charge up whose regions with load are closest to TARGET (hotpot_full.b_star's rule). An anchor
that got a passing (F) question (batch_full, B* regions) keeps that question's focus passage (dense_v4's "old" groups,
matched by node). Generation calls whose prompt equals one of V4-cap1's are served by the call cache. defect-check is
not run (it changes nothing downstream).
Evaluation: test 500 only, topN 10 the five retrievers, topN 20 SimpleGraph / ToG (batch_nq.job_cmd: 48 workers, no
backoff); failed reader calls asked again up to 3 rounds, then left out (pooled.drop_failed); reader correction + equiv-v1
(batch_nq.stage_post, store under OUT/post). original, (Q) (1000 questions) and V4-cap1 are the final reports' rows
(dense_v4.kg_rows_ds on the split "test"), not run again.
Guard: the money of every call under OUT against LIMIT_USD; a 402 stops the run.

The dev fold (estimate-dev / run-dev / report-dev -> reports/heldout/2wiki_dev.md): (Q-test) = (Q-dev)'s flow on (Q)'s
test 500 in (Q)'s order (OUT/Qtest); V4-500 and (Q-test) evaluated on dev 500 (post store OUT/post_dev); original, (Q)
and V4-cap1 on dev from the final reports' rows (dense_v4.kg_rows_ds on the split "dev"). Both folds merged (1000
questions): (Q-heldout) = (Q-dev) on the test questions and (Q-test) on the dev questions. Its guard: the dev fold's money
(and, from heldout_hotpot, HotpotQA's) against BOTH_LIMIT_USD.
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

os.environ.setdefault("DQ_SETTING", "2wiki")
if os.environ["DQ_SETTING"] != "2wiki" and __name__ == "__main__":
    raise SystemExit("heldout_half: 2wiki only (heldout_hotpot imports its helpers)")

from qcover import config  # noqa: E402

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))

OUT = REPO / "runs" / "heldout" / "2wiki"
REP = config.reports_dir() / "heldout"
V4OUT = OUT / "V4-500"
QOUT = OUT / "Qdev"
POST = OUT / "post"
Q_SRC = REPO / "runs" / "fix" / "q" / "2wiki"           # (Q)'s run (fix_rerun.qdir("2wiki"))
V4_REF = REPO / "runs" / "dense_v4"                     # V4-cap1 (2wiki)
G = "V4d"                                               # dense_v4's group name of V4-cap1 (its limit rule)
TARGET = 500
LIMIT_USD = 25.0
SEED = config.seed()
KGS = ("Qdev", "V4-500")
KLAB = {"Qdev": "(Q-dev)", "Qtest": "(Q-test)", "V4-500": "V4-500"}
STAGES = ("gen", "dedup", "refine", "rebuild", "judge", "qrefine", "qjudge")
# the dev fold
QTOUT = OUT / "Qtest"
QDIRS = {"dev": QOUT, "test": QTOUT}                    # the split refined -> its (Q-...) directory
POST_DEV = OUT / "post_dev"
DEV_KGS = ("Qtest", "V4-500")
DEV_STAGES = ("qtrefine", "qtjudge")
BOTH_LIMIT_USD = 25.0                                   # the dev fold, HotpotQA and the seen evaluations together
# the seen evaluation: (Q-dev) on the half it was refined on, dev 500 (evaluation only; (Q-test) on test not run)
SEEN_SPLIT = {"Qdev": "dev"}
POST_SEEN = OUT / "post_seen"
HOT_OUT = REPO / "runs" / "heldout" / "hotpotqa"


def _jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def limit(n):
    """V4-cap1's edit limit of a batch of n deduplicated questions."""
    return min(120, max(30, n))


# ---------------------------------------------------------------- B for TARGET regions (offline)
def pick_b(grid, target=TARGET):
    """The grid row whose regions with load are closest to target (ties: the smaller B)."""
    return min(grid, key=lambda r: (abs(r["with_load"] - target), r["B"]))


def b_search(p, target):
    """The B for target regions with load (written once to p): hotpot_full.b_star's rule on the process's graph
    (batch_refine), the grid from the largest non-hub hub charge up, until the regions with load fall below 70% of target."""
    import batch_refine as BR
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    Gr = BR.graph()
    hmax = int(np.ceil(Gr["h"][~Gr["H"]].max()))
    grid, B = [], hmax
    while True:
        lo = BR.region_loads(Gr, BR.packed_regions(Gr, B))
        grid.append(dict(B=B, regions=len(lo), with_load=int((lo > 0).sum()), coverage=float(lo.sum()) / Gr["g"].meta["m_weighted"]))
        if grid[-1]["with_load"] < 0.7 * target or B > 2000:
            break
        B += 1
    r = dict(pick_b(grid, target), h_max=hmax, target=target, grid=grid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(r, indent=1), encoding="utf-8")
    return r


def bsearch():
    """B500 (written once) on 2wiki's graph."""
    return b_search(OUT / "b500.json", TARGET)


# ---------------------------------------------------------------- V4-500 groups and passages (offline)
def old_focus(fq56, lab56, names, rg, rid):
    """dense_v4.pick_groups' fq for one region of the new partition: {(region, anchor name): (F) focus passage} of its
    anchors whose (B* region, name) got a passing (F) question."""
    out = {}
    for _key, anc, _mem in rg:
        if anc is None:
            continue
        k = (int(lab56[anc]), names[anc])
        if k in fq56:
            out[(rid, names[anc])] = fq56[k]
    return out


def build():
    """V4OUT/sample.json in dense_v4's format (regions, reg: groups / passages / edges, skipped, checks)."""
    return make_sample(bsearch()["B"], "2wiki", V4OUT)


def make_sample(B, dataset, out):
    """out/sample.json: dense_v4's groups, passages and triples on batch_refine.packed_regions at B, the old groups'
    (F) focus passages carried by node from the B* regions (batch_full's (F) questions)."""
    import defect_q as DQ                              # first: under DQ_SETTING=hotpotqa it patches batch_full / batch_refine
    import batch_full as BF
    import batch_refine as BR
    import chain_check_v2 as CV
    import dense_v4 as D
    from qcover import hubs
    from qcover.io import datasets
    assert BF.DATASET == DQ.DATASET == dataset, (BF.DATASET, DQ.DATASET, dataset)
    S = BR.setup(B)
    lab56 = BR.setup(BF.B_STAR)["lab"]
    g, h = S["G"]["g"], S["G"]["h"]
    Nh = hubs.build_N(g, datasets.load_store(dataset))[0]
    hc = np.minimum(h, BF.B_GROUP)
    ctx = BF.gen_context(S)
    text = ctx["text"]
    el = S["data"]["edge_list"]
    tr = CV.title_regions(dict(S=S), text, CV.Index2(S["data"]["KG"]))
    order = {t: k for k, t in enumerate(text)}
    fq56 = {}
    for q in _jsonl(BF.OUT / "questions.jsonl"):
        fq56.setdefault((q["region"], q["focus"]), q["focus_passage"])
    reg, skipped, chk = {}, [], Counter()
    for rid, v in enumerate(S["regs"]):
        rg = D.region_groups(g.A, g.names, h, hc, Nh, v, BF.B_GROUP)
        gs, sk = D.pick_groups(rid, rg, g.names, old_focus(fq56, lab56, g.names, rg, rid), lambda a, rid=rid: D.focus_passage(ctx, rid, a), chk)
        skipped += sk
        if not gs:
            continue
        assigned = sorted((t for t, x in tr.items() if x == rid), key=order.__getitem__)
        kept, left, own = D.region_passages(gs, assigned, text, DQ.MAX_WORDS)
        reg[str(rid)] = dict(groups=gs, passages=kept, left_out=left, own=len(own), assigned=len([t for t in assigned if t not in own]),
                             edges=[list(el[e]) for e in S["tri"].get(rid, [])])
    s = dict(B=B, regions=sorted(int(r) for r in reg), reg=reg, skipped=skipped, checks=dict(chk), v3_regions=[], old_groups_v3=0)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    return s


def sample():
    p = V4OUT / "sample.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else build()


def ref_sample():
    return json.loads((V4_REF / "sample.json").read_text(encoding="utf-8"))


def prompt_keys(s, text, graph):
    """{(region, group index): the generation prompt (weak_defect.gen_messages, defect-gen-dense-v2) as one string}."""
    import dense_v4 as D
    import weak_defect as W
    W.GEN = D.GEN
    out = {}
    for r in s["regions"]:
        x = s["reg"][str(r)]
        for k, grp in enumerate(x["groups"]):
            out[(int(r), k)] = json.dumps(W.gen_messages(x, grp["members"], text, graph), ensure_ascii=False)
    return out


def same_group(a, b):
    """The same group in the same context: members, region passages and region triples equal."""
    return a[0]["members"] == b[0]["members"] and a[1]["passages"] == b[1]["passages"] and a[1]["edges"] == b[1]["edges"]


def reuse():
    """V4OUT/reuse.json: V4-500 groups whose generation prompt equals one of V4-cap1's (served by the call cache), and
    those equal as group + passages + triples."""
    p = V4OUT / "reuse.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return reuse_of(sample(), ref_sample(), p)


def reuse_of(s, s0, p):
    """reuse()'s counts for the sample s against the reference sample s0, written to p."""
    import defect_q as DQ
    text, graph = DQ.text_dict(), DQ.kg()
    k1, k0 = prompt_keys(s, text, graph), prompt_keys(s0, text, graph)
    have = {v: k for k, v in k0.items()}
    by0 = {}
    for r in s0["regions"]:
        x = s0["reg"][str(r)]
        for grp in x["groups"]:
            by0.setdefault(tuple(grp["members"]), []).append((grp, x))
    same = 0
    for r in s["regions"]:
        x = s["reg"][str(r)]
        same += sum(1 for grp in x["groups"] if any(same_group((grp, x), y) for y in by0.get(tuple(grp["members"]), [])))
    hit = {"%d|%d" % k: "%d|%d" % have[v] for k, v in k1.items() if v in have}
    out = dict(groups=len(k1), ref_groups=len(k0), same_prompt=len(hit), same_group_context=same, hit=hit)
    p.write_text(json.dumps(out), encoding="utf-8")
    return out


def prepare():
    import dense_v4 as D
    b, s = bsearch(), sample()
    r = reuse()
    print(json.dumps(dict(B=b["B"], with_load=b["with_load"], regions=b["regions"], coverage=b["coverage"], h_max=b["h_max"],
                          summary=D.summary(s), reuse={k: v for k, v in r.items() if k != "hit"}), indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- the stages (each in its own process)
def v4():
    """dense_v4 on V4-500: its paths under V4OUT, its sample, group V4d only, this run's guard."""
    import dense_v4 as D
    D.OUT, D.GROUPS = V4OUT, (G,)
    D.sample = sample
    D.guard = guard
    return D


def q_rdir(split="dev"):
    import two_level as M
    return QDIRS[split] / "runs" / M.run_name("bench", "deeprefine")


def q_questions(split="dev"):
    """(Q)'s queries restricted to one split, in (Q)'s order."""
    rows = [r for r in _jsonl(Q_SRC / "questions_bench.jsonl") if r["split"] == split]
    assert len(rows) == 500, len(rows)
    return rows


def bd(split="dev"):
    """bench_driven under QDIRS[split] with that split's queries."""
    import bench_driven as BD
    import two_level as M
    d = QDIRS[split]
    BD.OUT = d
    d.mkdir(parents=True, exist_ok=True)
    p = d / "questions_bench.jsonl"
    if not p.exists():
        M.TF._write_jsonl(p, q_questions(split))
    return BD


def stage(st):
    if st in ("gen", "dedup"):
        getattr(v4(), "stage_" + st)()
    elif st in ("refine", "rebuild", "judge"):
        getattr(v4().patch(G), "stage_" + st)(G)
    elif st in ("qrefine", "qtrefine"):
        bd("dev" if st == "qrefine" else "test").stage_refine()
    elif st in ("qjudge", "qtjudge"):
        bd("dev" if st == "qjudge" else "test").stage_judge()
    elif st == "post":
        stage_post()
    elif st == "post-dev":
        stage_post("dev")
    elif st == "post-seen":
        stage_post("seen")


def done(st):
    return {"gen": (V4OUT / "dense" / "questions.jsonl").exists(), "dedup": (V4OUT / "dense" / "questions_dedup.jsonl").exists(),
            "refine": (V4OUT / G / "runs" / G / "summary.json").exists(),
            "rebuild": (V4OUT / G / "alignment.json").exists() and json.loads((V4OUT / G / "alignment.json").read_text())["ok"],
            "judge": (V4OUT / G / "edit_judge.jsonl").exists(), "qrefine": (q_rdir() / "summary.json").exists(),
            "qjudge": (QOUT / "edit_judge.jsonl").exists(), "qtrefine": (q_rdir("test") / "summary.json").exists(),
            "qtjudge": (QTOUT / "edit_judge.jsonl").exists()}[st]


def jobs(split="test"):
    """[(KG, topN, retrievers)] of a fold: test ((Q-dev), V4-500 on test), dev ((Q-test), V4-500 on dev) or seen ((Q-dev)
    on dev, (Q-test) on test: split_of)."""
    import refine_downstream_paper_eval as PE
    import two_level_s3 as S3
    kgs = {"test": KGS, "dev": DEV_KGS, "seen": tuple(SEEN_SPLIT)}[split]
    return [(kg, t, tuple(PE.RETRIEVERS) if t == 10 else tuple(S3.TOPN_RETRIEVERS)) for kg in kgs for t in (10, 20)]


def split_of(kg, fold):
    """The question split a fold's job of the KG is evaluated on."""
    return SEEN_SPLIT[kg] if fold == "seen" else fold


def eval_dir(kg, t, split="test"):
    """split: the question split, or the fold "seen" (the KG's own half)."""
    return OUT / "eval" / kg / ("%s@%d" % (split_of(kg, split), t))


def export(kg):
    return {"Qdev": q_rdir("dev") / "export", "Qtest": q_rdir("test") / "export"}.get(kg, V4OUT / G / "export_fixed")


def post_root(split="test"):
    return {"test": POST, "dev": POST_DEV, "seen": POST_SEEN}[split]


def stage_post(split="test"):
    import batch_nq as N
    import pooled as P
    from qcover.refine import guard_eval as GE
    sets = [(t, r, P.drop_failed(GE.read_results(eval_dir(kg, t, split) / "results.jsonl"), r)[0]) for kg, t, r in jobs(split)]
    N.stage_post(("2wiki",), root=post_root(split), sets=sets)


def post_done(split="test"):
    import pooled as P
    return P.done_post(post_root(split), [eval_dir(kg, t, split) for kg, t, _r in jobs(split)])


# ---------------------------------------------------------------- money
def cost_parts():
    """[(name, attempts path, price prefix)] of every call under OUT."""
    import refine_downstream_paper_eval as PE
    rd, qd = V4OUT / G / "runs" / G, q_rdir()
    parts = [("V4-500 出题", V4OUT / "dense" / "gen" / "attempts.jsonl", "QCOVER_JUDGE"),
             ("V4-500 refine", rd / "llm_attempts.jsonl", "QCOVER_REFINE"), ("V4-500 old_fact 判定", rd / "attempts.jsonl", "QCOVER_JUDGE"),
             ("V4-500 编辑判定（edit-v1-nq）", V4OUT / G / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE"),
             ("(Q-dev) refine", qd / "llm_attempts.jsonl", "QCOVER_REFINE"), ("(Q-dev) 关系修正判定（old_fact）", qd / "attempts.jsonl", "QCOVER_JUDGE"),
             ("(Q-dev) 编辑判定（edit-v1）", QOUT / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]
    parts += [("评测 %s test@%d" % (KLAB[kg], t), eval_dir(kg, t) / "attempts.jsonl", PE.READER_ENV) for kg, t, _r in jobs()]
    parts += [("读者修正 + equiv-v1", a, PE.READER_ENV) for a in sorted(POST.glob("post*/reader_fix*/attempts.jsonl"))]
    parts += [("读者修正 + equiv-v1", a, "QCOVER_JUDGE") for a in sorted(POST.glob("post*/equiv*/attempts.jsonl"))]
    return parts


def cost_parts_dev():
    """[(name, attempts path, price prefix)] of the dev fold's calls ((Q-test), the dev evaluations, OUT/post_dev)."""
    import refine_downstream_paper_eval as PE
    qd = q_rdir("test")
    parts = [("(Q-test) refine", qd / "llm_attempts.jsonl", "QCOVER_REFINE"), ("(Q-test) 关系修正判定（old_fact）", qd / "attempts.jsonl", "QCOVER_JUDGE"),
             ("(Q-test) 编辑判定（edit-v1）", QTOUT / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]
    parts += [("评测 %s dev@%d" % (KLAB[kg], t), eval_dir(kg, t, "dev") / "attempts.jsonl", PE.READER_ENV) for kg, t, _r in jobs("dev")]
    parts += [("读者修正 + equiv-v1", a, PE.READER_ENV) for a in sorted(POST_DEV.glob("post*/reader_fix*/attempts.jsonl"))]
    parts += [("读者修正 + equiv-v1", a, "QCOVER_JUDGE") for a in sorted(POST_DEV.glob("post*/equiv*/attempts.jsonl"))]
    return parts


def cost_parts_seen():
    """The seen evaluations' calls ((Q-dev) on dev, (Q-test) on test, OUT/post_seen)."""
    import refine_downstream_paper_eval as PE
    parts = [("评测 %s %s@%d" % (KLAB[kg], SEEN_SPLIT[kg], t), eval_dir(kg, t, "seen") / "attempts.jsonl", PE.READER_ENV) for kg, t, _r in jobs("seen")]
    parts += [("读者修正 + equiv-v1", a, PE.READER_ENV) for a in sorted(POST_SEEN.glob("post*/reader_fix*/attempts.jsonl"))]
    parts += [("读者修正 + equiv-v1", a, "QCOVER_JUDGE") for a in sorted(POST_SEEN.glob("post*/equiv*/attempts.jsonl"))]
    return parts


def hotpot_spent():
    """HotpotQA's held-out money (heldout_hotpot, its own process: DQ_SETTING=hotpotqa); 0 before it starts."""
    if not HOT_OUT.exists():
        return 0.0
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("heldout_hotpot.py")), "spent"], cwd=REPO, capture_output=True, text=True,
                       env=dict(os.environ, DQ_SETTING="hotpotqa"))
    if r.returncode:
        raise SystemExit("heldout_hotpot spent failed: %s" % r.stderr[-500:])
    return float(json.loads(r.stdout.strip().splitlines()[-1])["hotpot"])


_HOT = {}                                              # the seen run's HotpotQA money, read once (HotpotQA does not run then)


def costs(parts=None):
    import batch_full as BF
    out = {}
    for name, p, pr in (cost_parts() if parts is None else parts):
        out[name] = out.get(name, 0.0) + (BF.cost_of([(p, pr)]) if p.exists() else 0.0)
    return out


def guard(split="test"):
    """test fold: (money of its calls under OUT, LIMIT_USD); dev fold: (its money, BOTH_LIMIT_USD; HotpotQA runs after)."""
    if split == "dev":
        return sum(costs(cost_parts_dev()).values()), BOTH_LIMIT_USD
    if split == "seen":                                # with the dev fold and HotpotQA (the same $25)
        if "usd" not in _HOT:
            _HOT["usd"] = hotpot_spent()
        return sum(costs(cost_parts_seen() + cost_parts_dev()).values()) + _HOT["usd"], BOTH_LIMIT_USD
    return sum(costs().values()), LIMIT_USD


# ---------------------------------------------------------------- estimate (offline)
def estimate():
    """From V4-cap1 (2wiki) and (Q)'s actuals. Generation: V4-cap1's input tokens per rendered prompt char x V4-500's chars
    of the groups not served by the cache, output per call x those calls, calls an hour as V4-cap1's. Refine: input =
    V4-cap1's tokens per (passage + triple + question) char x V4-500's (questions a group: the cached group's own count, else
    V4-cap1's mean); output per batch = min(8192, V4-cap1's completion tokens per unit of edit limit x the batch's limit);
    old_fact and hours x the output ratio. (Q-dev): half of (Q)'s refine with every call priced (cached ones included: (Q)
    refined again replayed most of them), hours = half its calls x the mean uncached latency; (Q)'s edit-v1. Evaluation: V4-cap1's
    test@10 / test@20 (money, hours) per KG. Post: dense_v4's post money per (question, retriever) pair x the new pairs."""
    import batch_full as BF
    import dense_v4 as D
    import refine_downstream_paper_eval as PE
    j_in, j_out = D.BB_price("QCOVER_JUDGE")
    q_in, q_out = D.BB_price("QCOVER_REFINE")
    v = v4_estimate(sample(), ref_sample(), reuse(), V4_REF)
    gen, refine, old_fact, judge, tm = v["gen"], v["refine"], v["old_fact"], v["judge"], v["tm"]
    # (Q-dev): (Q)'s calls were mostly replayed from the cache when it was refined again, so every call is priced
    qrd = Q_SRC / "runs" / "bench_deeprefine"
    qa, qj = all_calls(qrd / "llm_attempts.jsonl"), all_calls(qrd / "attempts.jsonl")
    qdev = dict(calls=len(qa) // 2, refine_usd=0.5 * ((sum(x[0] for x in qa) * q_in + sum(x[1] for x in qa) * q_out) +
                                                    (sum(x[0] for x in qj) * j_in + sum(x[1] for x in qj) * j_out)) / 1e6,
                judge_usd=BF.cost_of([(Q_SRC / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]),
                hours=0.5 * len(qa) * float(np.mean([x[2] for x in qa if not x[3]])) / 3600)
    # evaluation, post
    ev = {t: BF.cost_of([(V4_REF / "eval" / G / ("test@%d" % t) / "attempts.jsonl", PE.READER_ENV)]) for t in (10, 20)}
    evh = {t: tm["eval V4d test@%d" % t] / 3600 for t in (10, 20)}
    post_pair = post_per_pair(V4_REF)
    post = post_pair * len(KGS) * 500 * (5 + 2)
    rows = [("V4-500 出题", gen["usd"], gen["hours"]), ("V4-500 refine", refine["usd"], refine["hours"]), ("V4-500 old_fact 判定", old_fact, 0.0),
            ("V4-500 编辑判定（edit-v1-nq）", judge, 0.01), ("(Q-dev) refine（含关系修正判定）", qdev["refine_usd"], qdev["hours"]),
            ("(Q-dev) 编辑判定（edit-v1）", qdev["judge_usd"], 0.05)]
    rows += [("评测 %s test@%d" % (KLAB[kg], t), ev[t], evh[t]) for kg in KGS for t in (10, 20)]
    rows += [("读者修正 + equiv-v1", post, 0.1)]
    out = dict(gen=gen, refine=refine, old_fact_usd=old_fact, edit_judge_usd=judge, qdev=qdev, eval_usd=ev, eval_hours=evh, post_usd=post,
               post_usd_per_pair=post_pair, rows=rows, total=sum(r[1] for r in rows), hours=sum(r[2] for r in rows))
    out["upper"] = out["total"] * 1.3
    out["hours_upper"] = out["hours"] * 1.3
    out["limit"] = LIMIT_USD
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "estimate.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    return out


def v4_estimate(s, s0, ru, ref, lim_fn=None, max_out=8192.0, uncut_only=False, timing=None):
    """Generation, refine, old_fact and edit judge of the sample s from V4-cap1's actuals under ref (sample s0, reuse ru;
    see estimate()). lim_fn / max_out: the new run's edit limit and output limit (default V4-cap1's); uncut_only: the
    completion tokens per unit of edit limit from V4-cap1's batches whose output was not cut; timing: (timing.jsonl,
    the refine stage's name) when not (ref / timing.jsonl, "refine V4d")."""
    lim_fn = lim_fn or limit
    import batch_full as BF
    import defect_q as DQ
    import dense_v4 as D
    text, graph = DQ.text_dict(), DQ.kg()
    j_in, j_out = D.BB_price("QCOVER_JUDGE")
    q_in, q_out = D.BB_price("QCOVER_REFINE")
    # generation
    gk, gk0 = prompt_keys(s, text, graph), prompt_keys(s0, text, graph)
    new = [k for k in gk if "%d|%d" % k not in ru["hit"]]
    c_new, c0 = sum(len(gk[k]) for k in new), sum(len(v) for v in gk0.values())
    ga = ref / "dense" / "gen" / "attempts.jsonl"
    u = D.usage(ga)
    gin = sum(x[0] for x in u) / c0 * c_new
    gout = float(np.mean([x[1] for x in u])) * len(new)
    gh, gc = D.span_hours(ga)
    gen = dict(groups=len(gk), cached=len(gk) - len(new), calls=len(new), tokens_in=int(gin), tokens_out=int(gout),
               usd=(gin * j_in + gout * j_out) / 1e6, hours=len(new) / (gc / gh))
    # refine
    q0 = _jsonl(ref / "dense" / "questions_dedup.jsonl")
    n0 = Counter((int(q["region"]), q["group"]) for q in q0)
    per_group = len(q0) / sum(len(s0["reg"][str(r)]["groups"]) for r in s0["regions"])
    qchars = float(np.mean([len(q["question"]) + 1 for q in q0]))
    nb = {}
    for r in s["regions"]:
        n = 0.0
        for k in range(len(s["reg"][str(r)]["groups"])):
            h = ru["hit"].get("%d|%d" % (r, k))
            n += n0_of(h, n0) if h else per_group
        nb[r] = n
    rd0 = ref / G / "runs" / G
    recs = _jsonl(rd0 / "queries.jsonl")
    nq0 = Counter(int(q["region"]) for q in q0)
    kr = [r for r in recs if not (uncut_only and r.get("llm_truncated"))]
    lim0 = sum(limit(nq0.get(int(r["qid"].split("-r")[1]), 0)) for r in kr)
    kappa = sum(r["completion_tokens"] for r in kr) / lim0
    in_rate = sum(r["prompt_tokens"] for r in recs) / (D.ctx_chars(s0, text, graph) + sum(len(q["question"]) + 1 for q in q0))
    cch = D.ctx_chars(s, text, graph)
    rin = in_rate * (cch + sum(nb.values()) * qchars)
    rout = sum(min(float(max_out), kappa * lim_fn(int(round(n)))) for n in nb.values())
    ratio = rout / sum(r["completion_tokens"] for r in recs)
    tpath, tstage = timing or (ref / "timing.jsonl", "refine V4d")
    tm = {x["stage"]: x["seconds"] for x in _jsonl(tpath)}
    refine = dict(batches=len(s["regions"]), questions_est=int(sum(nb.values())), tokens_in=int(rin), tokens_out=int(rout), output_ratio=ratio,
                  usd=(rin * q_in + rout * q_out) / 1e6, hours=tm[tstage] / 3600 * ratio, kappa=kappa, in_rate=in_rate,
                  context_share=cch / (cch + sum(nb.values()) * qchars))
    old_fact = BF.cost_of([(rd0 / "attempts.jsonl", "QCOVER_JUDGE")]) * ratio
    judge = BF.cost_of([(ref / G / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")])
    return dict(gen=gen, refine=refine, old_fact=old_fact, judge=judge, tm=tm)


def post_per_pair(ref):
    """dense_v4's post money (reader correction + equiv-v1) under ref per evaluated (question, retriever) pair."""
    import batch_full as BF
    import refine_downstream_paper_eval as PE
    pairs0 = sum(sum(1 for _ in open(d / "results.jsonl", encoding="utf-8")) * (5 if d.name.endswith("@10") else 2)
                 for d in (ref / "eval").glob("*/*@*") if (d / "results.jsonl").exists())
    return BF.cost_of([(p, PE.READER_ENV) for p in (ref / "post").glob("post*/reader_fix*/attempts.jsonl")] +
                      [(p, "QCOVER_JUDGE") for p in (ref / "post").glob("post*/equiv*/attempts.jsonl")]) / pairs0


def all_calls(p):
    """[(prompt tokens, completion tokens, latency s, cached)] of a log's ok attempts, cached ones included."""
    out = []
    for a in _jsonl(p):
        if a.get("status") == "ok":
            u = a.get("usage") or {}
            out.append((u.get("prompt_tokens", 0), u.get("completion_tokens", 0), a.get("latency_s") or 0.0, bool(a.get("cached"))))
    return out


def n0_of(h, n0):
    """The deduplicated questions of V4-cap1's group "region|group index" (n0: {(region, group index): count})."""
    r, k = (int(x) for x in h.split("|"))
    return n0.get((r, k), 0)


def q_estimate(qrd, q_in, q_out, j_in, j_out):
    """Half of a (Q) run's refine with every call priced (cached ones included) and its hours (half its calls x the mean
    uncached latency)."""
    qa, qj = all_calls(qrd / "llm_attempts.jsonl"), all_calls(qrd / "attempts.jsonl")
    usd = 0.5 * ((sum(x[0] for x in qa) * q_in + sum(x[1] for x in qa) * q_out) + (sum(x[0] for x in qj) * j_in + sum(x[1] for x in qj) * j_out)) / 1e6
    return dict(calls=len(qa) // 2, refine_usd=usd, hours=0.5 * len(qa) * float(np.mean([x[2] for x in qa if not x[3]])) / 3600)


def estimate_dev():
    """The dev fold: (Q-test) as the (Q-dev) estimate (half of (Q)'s refine, every call priced; (Q)'s edit-v1); evaluation =
    V4-cap1's dev@10 / dev@20 per KG (money, hours); post = the test fold estimate's money per (question, retriever) pair x
    the new pairs."""
    import batch_full as BF
    import dense_v4 as D
    import refine_downstream_paper_eval as PE
    j_in, j_out = D.BB_price("QCOVER_JUDGE")
    q_in, q_out = D.BB_price("QCOVER_REFINE")
    qt = q_estimate(Q_SRC / "runs" / "bench_deeprefine", q_in, q_out, j_in, j_out)
    qt["judge_usd"] = BF.cost_of([(Q_SRC / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")])
    tm = {x["stage"]: x["seconds"] for x in _jsonl(V4_REF / "timing.jsonl")}
    ev = {t: BF.cost_of([(V4_REF / "eval" / G / ("dev@%d" % t) / "attempts.jsonl", PE.READER_ENV)]) for t in (10, 20)}
    evh = {t: tm["eval V4d dev@%d" % t] / 3600 for t in (10, 20)}
    pp = json.loads((OUT / "estimate.json").read_text(encoding="utf-8"))["post_usd_per_pair"]
    post = pp * len(DEV_KGS) * 500 * (5 + 2)
    rows = [("(Q-test) refine（含关系修正判定）", qt["refine_usd"], qt["hours"]), ("(Q-test) 编辑判定（edit-v1）", qt["judge_usd"], 0.05)]
    rows += [("评测 %s dev@%d" % (KLAB[kg], t), ev[t], evh[t]) for kg in DEV_KGS for t in (10, 20)]
    rows += [("读者修正 + equiv-v1", post, 0.1)]
    out = dict(qtest=qt, eval_usd=ev, eval_hours=evh, post_usd=post, post_usd_per_pair=pp, rows=rows,
               total=sum(r[1] for r in rows), hours=sum(r[2] for r in rows), limit=BOTH_LIMIT_USD)
    out["upper"], out["hours_upper"] = out["total"] * 1.3, out["hours"] * 1.3
    (OUT / "estimate_dev.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    return out


def estimate_seen():
    """The seen evaluations: each job = V4-cap1's job on the same split and topN (money, hours); post = the test fold
    estimate's money per pair x the new pairs; plus what the $25 guard has already counted (dev fold, HotpotQA)."""
    import batch_full as BF
    import refine_downstream_paper_eval as PE
    tm = {x["stage"]: x["seconds"] for x in _jsonl(V4_REF / "timing.jsonl")}
    rows = []
    for kg, t, _r in jobs("seen"):
        sp = SEEN_SPLIT[kg]
        rows.append(("评测 %s %s@%d" % (KLAB[kg], sp, t), BF.cost_of([(V4_REF / "eval" / G / ("%s@%d" % (sp, t)) / "attempts.jsonl", PE.READER_ENV)]),
                     tm["eval V4d %s@%d" % (sp, t)] / 3600))
    pp = json.loads((OUT / "estimate.json").read_text(encoding="utf-8"))["post_usd_per_pair"]
    rows.append(("读者修正 + equiv-v1", pp * len(SEEN_SPLIT) * 500 * (5 + 2), 0.1))
    dev, hot = sum(costs(cost_parts_dev()).values()), hotpot_spent()
    out = dict(rows=rows, total=sum(r[1] for r in rows), hours=sum(r[2] for r in rows), post_usd_per_pair=pp, limit=BOTH_LIMIT_USD,
               spent_dev_fold=dev, spent_hotpot=hot)
    out["upper"], out["hours_upper"] = out["total"] * 1.3, out["hours"] * 1.3
    (OUT / "estimate_seen.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    return out


# ---------------------------------------------------------------- run (guarded)
FOLD = {"test": dict(stages=STAGES, est="estimate.json", timing="timing.jsonl", spent="spent.txt", post="post"),
        "dev": dict(stages=DEV_STAGES, est="estimate_dev.json", timing="timing_dev.jsonl", spent="spent_dev.txt", post="post-dev"),
        "seen": dict(stages=(), est="estimate_seen.json", timing="timing_seen.jsonl", spent="spent_seen.txt", post="post-seen")}


def fold_parts(split):
    return {"test": cost_parts, "dev": cost_parts_dev, "seen": cost_parts_seen}[split]()


def log_sizes(split="test"):
    import dense_v4 as D
    parts = fold_parts(split)
    return D.log_sizes([p for _n, p, _pr in parts] + [eval_dir(kg, t, split) / "attempts.jsonl" for kg, t, _r in jobs(split)])


def _watch(p, what, mark, split="test"):
    import dense_v4 as D
    t_last = 0.0
    while p.poll() is None:
        time.sleep(30)
        s, lim = guard(split)
        (OUT / FOLD[split]["spent"]).write_text("%.4f\n" % s, encoding="utf-8")
        why = "spent $%.4f > $%.2f" % (s, lim) if s > lim else "a call got a 402 (no balance)" if D.new_402(mark) else None
        if why:
            p.terminate()
            (OUT / "STOPPED").write_text("%s in %s\n" % (why, what), encoding="utf-8")
            raise SystemExit("stopped: %s in %s" % (why, what))
        if time.time() - t_last > 300:
            t_last = time.time()
            print("%s %s: spent $%.4f" % (time.strftime("%F %T"), what, s), flush=True)


def _timing(st, t0, split="test"):
    with open(OUT / FOLD[split]["timing"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(stage=st, seconds=round(time.time() - t0, 1), end=time.strftime("%F %T"))) + "\n")


def run(split="test"):
    """One fold: its stages, then its evaluation jobs (failed reader calls asked again), then its post; guarded."""
    import batch_nq as N
    import ext_eval as X
    import retrieval_budget as RB
    F = FOLD[split]
    if not (OUT / F["est"]).exists():
        raise SystemExit("estimate first")
    e = json.loads((OUT / F["est"]).read_text(encoding="utf-8"))
    spent, lim = guard(split)
    if e["total"] + (spent if split == "seen" else 0.0) > lim:     # seen: on top of the dev fold and HotpotQA so far
        raise SystemExit("estimate $%.2f (+ $%.2f spent) over the guard $%.2f" % (e["total"], spent, lim))
    (OUT / "STOPPED").unlink(missing_ok=True)
    me, env = str(Path(__file__)), dict(os.environ, DQ_SETTING="2wiki")
    for st in F["stages"]:                             # one stage at a time (no two DeepInfra jobs at once)
        if done(st):
            continue
        print("%s %s" % (time.strftime("%F %T"), st), flush=True)
        t0, mark = time.time(), log_sizes(split)
        p = subprocess.Popen([sys.executable, me, st], cwd=REPO, env=env)
        _watch(p, st, mark, split)
        if p.returncode or not done(st):
            raise SystemExit("stage %s failed (rc %s)" % (st, p.returncode))
        _timing(st, t0, split)
    for kg, t, r in jobs(split):                       # one evaluation job at a time
        sp = split_of(kg, split)
        d, job = eval_dir(kg, t, split), "%s %s@%d" % (kg, sp, t)
        t0 = time.time()
        while True:
            if not N.eval_ok(d):
                d.mkdir(parents=True, exist_ok=True)
                print("%s eval %s" % (time.strftime("%F %T"), job), flush=True)
                mark = log_sizes(split)
                p = subprocess.Popen(N.job_cmd("2wiki", sp, t, r, data=export(kg), out=d), cwd=REPO, env=X._env(),
                                     stdout=open(d / "stdout.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT)
                _watch(p, "eval " + job, mark, split)
                if not N.eval_ok(d):
                    raise SystemExit("evaluation %s: errors or a 402; see %s" % (job, d))
            if not RB.needs_rerun(d, r):
                break
            pairs, nq = RB.strip_failed(d, r)
            print("rerun %s round %d: %d failed pairs in %d questions" % (job, len(RB.rerun_state(d)["rounds"]), pairs, nq), flush=True)
        if time.time() - t0 > 60:
            _timing("eval " + job, t0, split)
    if not post_done(split):
        print("%s post" % time.strftime("%F %T"), flush=True)
        t0, mark = time.time(), log_sizes(split)
        p = subprocess.Popen([sys.executable, me, F["post"]], cwd=REPO, env=env)
        _watch(p, "post", mark, split)
        if p.returncode:
            raise SystemExit("post failed (rc %d)" % p.returncode)
        _timing("post", t0, split)
    print("%s done, spent $%.4f of $%.2f" % (time.strftime("%F %T"), *guard(split)), flush=True)


def status(split="test"):
    import batch_nq as N
    st = {s: done(s) for s in FOLD[split]["stages"]}
    ev = {"%s %s@%d" % (kg, split_of(kg, split), t): N.eval_ok(eval_dir(kg, t, split)) for kg, t, _r in jobs(split)}
    c = costs(fold_parts(split))
    print(json.dumps(dict(stages=st, eval=ev, post=post_done(split), guard=guard(split), costs=c), indent=1, ensure_ascii=False, default=float))


# ---------------------------------------------------------------- report (offline)
PAIRS = [("V4-500", "(Q-dev)"), ("V4-500", "original"), ("(Q-dev)", "original"), ("V4-cap1", "V4-500"),
         ("(Q)", "original"), ("V4-cap1", "original"), ("(Q)", "(Q-dev)")]
ROWS = ["original", "(Q)", "(Q-dev)", "V4-cap1", "V4-500"]


def test_rows(cx, t):
    """{label: corrected rows on test 500}: the final reports' original / (Q) / V4-cap1, and this run's KGs."""
    import dense_v4 as D
    from qcover.refine import guard_eval as GE
    rows, _sk = D.kg_rows_ds(cx, ("test",), t)
    out = {k: rows[k] for k in ("original", "(Q)", "V4-cap1") if k in rows}
    for kg in KGS:
        d = eval_dir(kg, t)
        if (d / "results.jsonl").exists():
            out[KLAB[kg]] = cx.corr(GE.read_results(d / "results.jsonl"), "%s test@%d" % (kg, t))
    return out


def tables(title, rows, order, pairs, cx, t):
    """The F1 table (pooled + per retriever) and the comparison table (paired bootstrap, sign test, per retriever Δ)."""
    import dense_v4 as D
    import full_v3 as FV
    import pooled as P
    import refine_downstream_paper_eval as PE
    rts = D.topn_rts(t)
    sc = {k: P.scores_dropped(rows[k], rts, cx.right(10) if t == 10 else None)[0] for k in order if k in rows}
    L = ["### %s，topN %d（%s）" % (title, t, "、".join(PE.LABEL[r] for r in rts)), "",
         "| KG | 题数 | F1（逐题合并） | %s |" % " | ".join(PE.LABEL[r] for r in rts), "|---|---|---|%s" % ("---|" * len(rts))]
    for k in order:
        if k in sc:
            q = sc[k]
            L.append("| %s | %d | %.2f | %s |" % (k, len(q), 100 * float(np.mean(list(P.pooled(q, "f1").values()))),
                                                 " | ".join("%.2f" % (100 * float(np.mean([q[x][rt]["f1"] for x in q]))) for rt in rts)))
        else:
            L.append("| %s | — | 未完成 | %s |" % (k, " | ".join("—" for _ in rts)))
    L += ["", "| 比较 | 题数 | ΔF1（百分点） | 95%% 区间 | p | 变好 / 变差 | 检索器 + / − | 各检索器 ΔF1（%s） |" % "、".join(PE.LABEL[r] for r in rts),
          "|---|---|---|---|---|---|---|---|"]
    for a, b in pairs:
        if a in sc and b in sc:
            c = P.compare(sc[a], sc[b], "f1", rts)
            L.append(FV.cmp_line(a, b, c) + " %s |" % " / ".join("%+.2f" % x for x in c["per"]))
    return L + [""]


def fold_ctx():
    """dense_v4's Ctx (the final protocol's corrections and equiv-v1, plus V4-cap1's post) and this run's post stores."""
    import batch_nq as N
    import dense_v4 as D
    cx = D.down_ctx()
    for root in (POST, POST_DEV, POST_SEEN):
        cx.fix.update(N.n1_fixes(root))
        cx.jd.update(N.n1_judged(root))
    return cx


def downstream():
    cx = fold_ctx()
    L = []
    for t in (10, 20):
        L += tables("test 500", test_rows(cx, t), ROWS, PAIRS, cx, t)
    for kg, t, _r in jobs():
        ca = all_calls(eval_dir(kg, t) / "attempts.jsonl")
        L.append("- 评测 %s test@%d 的阅读调用：%d 次，命中缓存 %d。" % (KLAB.get(kg, kg), t, len(ca), sum(x[3] for x in ca)))
    L += ["", "阅读修正时找不到修正回复的输出数：%s。" % ("；".join("%s %d" % kv for kv in sorted(cx.missing.items()) if kv[1]) or "0"), ""]
    return L


def report():
    import chain_check as C
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with C.NetGuard() as g:
        L = run_report()
    L += ["生成本报告时的联网连接尝试：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "2wiki.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def run_report():
    import batch_nq as N
    import dense_v4 as D
    import fix_report as FRP
    import retrieval_budget as RB
    b, s = bsearch(), sample()
    sm, ru = D.summary(s), reuse()
    e = json.loads((OUT / "estimate.json").read_text(encoding="utf-8")) if (OUT / "estimate.json").exists() else None
    row56 = next((r for r in b["grid"] if r["B"] == 56), None)
    L = ["# held-out 半切对照（2wiki）", "",
         "代码：`experiments/heldout_half.py`；结果在 `runs/heldout/2wiki/`（git 忽略）。只列数字，不作结论。", "",
         "- 划分：bench 的 dev 500 / test 500。(Q-dev) 只用 dev 500 refine；全部 KG 只在 test 500 上评测（不评测 ext）。",
         "- (Q-dev)：与 (Q) 相同的逐题 refine 流程与配置（bench_driven / two_level.refine_one：DeepRefine 逐题、从 original 副本按题序累积、只插入、关系修正按 old_fact），"
         "题集 = (Q) 的题文件（`runs/fix/q/2wiki/questions_bench.jsonl`）中 dev 的 500 题，保持原顺序；edit-v1 同 bench_driven（随机 50 条 + dev 可恢复缺失事实的命中）。",
         "- V4-500：与 V4-cap1 相同（中枢规则、b = 5、group_anchor、defect-gen-dense-v2、组内逐字去重、batch-v3-direct、写入规则、上限 min(120, max(30, n))），"
         "只把第一层的 B 换成 B500：从非中枢节点的最大中枢负载 max h(x) = %d 起逐个往上搜，取有负载区域数最接近 %d 的 B（同 hotpot_full.b_star 的规则）。"
         "锚点出到过合格 (F) 题的小组沿用该题的焦点段落（按节点对应到新区域）。不跑 defect-check（不影响下游）。" % (b["h_max"], TARGET),
         "- 评测：test 500，topN 10 五检索器 + topN 20 SimpleGraph、ToG；读者修正 + equiv-v1（topN 20 判对按 EM）；失败的阅读调用重跑至多 %d 轮，仍失败的剔除；"
         "逐题合并，10000 次配对 bootstrap（种子 %d），p 为符号检验。" % (RB.MAX_RERUN, SEED),
         "- 已有组不重跑，从现有评测输出取 test 500：original topN 10 = `runs/refine/downstream/eval_paper_seed0/original`（bench 1000 题一起评测，按 test 的 500 个题号取子集；"
         "HippoRAG 字段由 `runs/refine/two_level/step4/fix/test/original` 覆盖），topN 20 = `runs/refine/two_level/step4/topn20/test/original`（只含 test）；"
         "(Q)（全量 1000 题版本）= `runs/fix/eval/2wiki/Q/test@10`、`test@20`；V4-cap1 = `runs/dense_v4/eval/V4d/test@10`、`test@20`（都是只含 test 的任务）。"
         "读者修正与 equiv-v1 用最终报告的同一存储（dense_v4.kg_rows_ds 在 split = test 上）。", ""]
    if e:
        L += ["## 0. 运行前估计（守卫上限 $%.2f）" % LIMIT_USD, "", "| 步骤 | 费用 | 耗时（小时） |", "|---|---|---|"]
        L += ["| %s | $%.4f | %.2f |" % tuple(r) for r in e["rows"]]
        L += ["| **合计** | **$%.2f**（上界 ×1.3：$%.2f） | **%.1f**（上界 ×1.3：%.1f） |" % (e["total"], e["upper"], e["hours"], e["hours_upper"]), "",
              "估计依据：出题按 V4-cap1 每个 prompt 字符的输入 token、每次调用的输出 token，只算不命中缓存的小组（预计 %d / %d 组命中缓存）；"
              "refine 输入按 V4-cap1 每字符 token，输出每批 = min(8192, V4-cap1 每单位改动上限的输出 token × 该批上限)，old_fact 与耗时按输出比例；"
              "(Q-dev) = (Q) refine 全部调用（含当时命中缓存的）按价计的一半，耗时 = 一半调用数 × 未命中缓存调用的平均时延；评测 = V4-cap1 的 test@10 / test@20；读者修正按 V4-cap1 每（题, 检索器）对的费用。" % (e["gen"]["cached"], e["gen"]["groups"]), ""]
    L += ["## 1. V4-500 的区域与小组", "", "| 量 | V4-500 | V4-cap1（参考） |", "|---|---|---|",
          "| 第一层 B | %d | 56 |" % b["B"],
          "| 区域 / 有负载的区域 | %d / %d | %s |" % (b["regions"], b["with_load"], "%d / %d" % (row56["regions"], row56["with_load"]) if row56 else "—"),
          "| Cov | %.4f | %s |" % (b["coverage"], "%.4f" % row56["coverage"] if row56 else "—"),
          "| refine 批数（有可选锚点小组的区域） | %d | 1007 |" % sm["regions"],
          "| 有三元组的 b = 5 小组 / 无可选锚点（跳过） / 出题小组 | %d / %d / %d | 6382 / 3 / 6379 |" % (sm["with_triples"], sm["skipped_no_anchor"], sm["groups"]),
          "| 其中锚点出到过合格 (F) 题的小组 | %d | 4863 |" % sm["old"],
          "| 1500 词截断掉的段落 | %d | — |" % sm["passages_left_out"], "",
          "出题缓存复用：V4-500 的 %d 个小组中，出题 prompt 与 V4-cap1 某小组完全相同（由调用缓存直接取回）的 %d 组（%.1f%%）；小组成员、区域段落、区域三元组都相同的 %d 组。" % (
              ru["groups"], ru["same_prompt"], 100.0 * ru["same_prompt"] / max(ru["groups"], 1), ru["same_group_context"]), ""]
    gd = V4OUT / "dense"
    if (gd / "questions.jsonl").exists():
        g4, g0 = D.gen_stats(gd), D.gen_stats(V4_REF / "dense")
        cached = sum(1 for x in open(gd / "gen" / "attempts.jsonl", encoding="utf-8") if '"cached": true' in x)
        L += ["## 2. 出题", "", "| 项 | V4-500 | V4-cap1（参考） |", "|---|---|---|",
              "| 小组 | %d | %d |" % (g4["groups"], g0["groups"]),
              "| 调用：未命中缓存 / 命中缓存 | %d / %d | %d / — |" % (g4["calls"], cached, g0["calls"]),
              "| 输入 / 输出 token（未命中缓存） | %d / %d | %d / %d |" % (g4["tin"], g4["tout"], g0["tin"], g0["tout"]),
              "| 费用 | $%.4f | $%.4f |" % (g4["usd"], g0["usd"]),
              "| 调用失败 / 完全没有输出 / 只标「无缺陷」/ 输出被截断的小组 | %d / %d / %d / %d | %d / %d / %d / %d |" % (
                  g4["failed"], g4["no_output"], g4["none_only"], g4["cut"], g0["failed"], g0["no_output"], g0["none_only"], g0["cut"]),
              "| 题数 去重前 / 去重后 | %d / %d | %d / %d |" % (g4["q"], g4["q_dedup"], g0["q"], g0["q_dedup"]),
              "| 组内重复 | %s | %s |" % (D.pct(g4["dup"], g4["q"]), D.pct(g0["dup"], g0["q"])),
              "| 出到题的小组（去重后 ≥ 1 题） | %s | %s |" % (D.pct(g4["with_q"], g4["groups"]), D.pct(g0["with_q"], g0["groups"])),
              "| 每小组题数 去重后（最小 / 中位数 / 均值 / p90 / 最大） | %s | %s |" % (D.dist(g4["per1"]), D.dist(g0["per1"])), ""]
    rd = V4OUT / G / "runs" / G
    if (rd / "summary.json").exists():
        recs, edits, _kg = D.load_run(rd)
        nq = Counter(int(q["region"]) for q in _jsonl(gd / "questions_dedup.jsonl"))
        lim = {"%s-r%d" % (G, r): limit(nq.get(int(r), 0)) for r in s["regions"]}
        recs0, edits0, _kg0 = D.load_run(V4_REF / G / "runs" / G)
        nq0 = Counter(int(q["region"]) for q in _jsonl(V4_REF / "dense" / "questions_dedup.jsonl"))
        lim0 = {r["qid"]: limit(nq0.get(int(r["qid"].split("-r")[1]), 0)) for r in recs0}
        T, _vol = D.refine_tables([("V4-500", edits, recs, lim, sum(nq.values())), ("V4-cap1", edits0, recs0, lim0, sum(nq0.values()))])
        L += ["## 3. V4-500 refine", ""] + T + ["", "达改动上限 = 该批提出的改动数 ≥ 该批的改动上限。", ""]
        for lab, rr in (("V4-500", recs), ("V4-cap1", recs0)):
            L.append("- %s refine 调用 %d 次（缓存 %d），输入 / 输出 token %d / %d；截断 %d 次，解析重试 %d 次，解析失败的批 %d。" % (
                lab, sum(r["llm_calls"] for r in rr), sum(r["llm_cached"] for r in rr), sum(r["prompt_tokens"] for r in rr), sum(r["completion_tokens"] for r in rr),
                sum(r.get("llm_truncated", 0) for r in rr), sum(r.get("llm_parse_failed", 0) for r in rr), sum(1 for r in rr if r["parse_status"] != "ok")))
        al = V4OUT / G / "alignment.json"
        if al.exists():
            x = json.loads(al.read_text(encoding="utf-8"))
            L.append("- V4-500 向量对齐校验：edge_list %d、向量行 %d、faiss %d、KG 关系边 %d；新增 / 改动边 %d 条，最大绝对差 %.2e；%s。" % (
                x["edge_list"], x["rows"], x["faiss"], x["kg_relation_edges"], x["changed"], x["max_abs_diff"], "通过" if x["ok"] else "未通过"))
        ej = V4OUT / G / "edit_judge.jsonl"
        for lab, p in (("V4-500", ej), ("V4-cap1", V4_REF / G / "edit_judge.jsonl")):
            v = N.verdicts(_jsonl(p) if p.exists() and p.stat().st_size else [])
            L.append("- %s edit-v1-nq 精度（随机 50 条被接受的改动，种子 %d）：correct %d、incorrect %d、unknown %d；精度 %s。" % (
                lab, SEED, v["correct"], v["incorrect"], v["unknown"], "%.1f%%" % (100 * v["precision"]) if v["precision"] is not None else "—"))
        L.append("")
    if (q_rdir() / "summary.json").exists():
        L += ["## 4. (Q-dev) refine", "",
              "触发 = 原版流程第一步判为答不出；编辑精度 = edit-v1 在全部改动中随机 50 条（种子 %d）；命中 = 改动中有一条边两端对应 dev 可恢复缺失事实的两端，且 edit-v1 判为 correct。" % SEED, "",
              "| (Q) | 题数 | refine 调用 | 出错 | 触发 | 新增边 | 关系修正：替换 / 合并 | 丢弃的删除 / 替换节点 | 编辑精度：正确 / 错误 / 无法判断 | 命中：写入 / 写入且正确 | 导出 KG 新增边 / 关系变更 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for lab, rdq, ejp in (("(Q-dev)（dev 500）", q_rdir(), QOUT / "edit_judge.jsonl"), ("(Q)（1000，参考）", Q_SRC / "runs" / "bench_deeprefine", Q_SRC / "edit_judge.jsonl")):
            st = FRP.q_stats(rdq, _jsonl(ejp) if ejp.exists() else [], "Q")
            L.append("| %s | %d | %d | %d | %d | %d | %d / %d | %d / %d | %d / %d / %d | %d / %d | %d / %d |" % (
                lab, st["n"], st["calls"], st["errors"], st["trig"], st["ins"], st["replace"], st["merge"], st["d_del"], st["d_rep"], st["correct"], st["incorrect"],
                st["unknown"], st["hit_w"], st["hit_ok"], st["added"], st["rel"]))
        L.append("")
        for lab, rdq in (("(Q-dev)", q_rdir()), ("(Q)（参考）", Q_SRC / "runs" / "bench_deeprefine")):
            qa, qj = all_calls(rdq / "llm_attempts.jsonl"), all_calls(rdq / "attempts.jsonl")
            L.append("- %s refine 调用：DeepRefine %d 次（命中缓存 %d），关系修正判定 %d 次（命中缓存 %d）。" % (
                lab, len(qa), sum(x[3] for x in qa), len(qj), sum(x[3] for x in qj)))
        L.append("")
    L += ["## 5. 下游（test 500；读者修正 + equiv-v1）", "",
          "F1 为读者修正后的 F1；逐题合并 = 每题对各检索器等权平均后对题取均值（只取全部检索器都有结果的题）；各检索器列为同一组题上的单检索器 F1。"
          "Δ 为逐题差的均值（百分点），只取两边都进入统计的题；「各检索器 ΔF1」为同一组题上单检索器的差。", ""]
    L += downstream()
    L += ["本轮评测任务的失败调用重跑："]
    for kg, t, _r in jobs():
        d = eval_dir(kg, t)
        st = RB.rerun_state(d) if d.exists() else {"rounds": []}
        L.append("- %s test@%d：%s。" % (KLAB[kg], t, "；".join("第 %d 轮 %d 对 / %d 题" % (x["round"], x["pairs"], x["questions"]) for x in st["rounds"]) or "无失败调用"))
    L += ["", "## 6. 费用与耗时", "", "| 项 | 费用 |", "|---|---|"]
    c = costs()
    L += ["| %s | $%.4f |" % kv for kv in c.items()] + ["| **合计** | **$%.4f** |" % sum(c.values()), ""]
    if e:
        L.append("运行前估计：$%.2f（上界 ×1.3 $%.2f），约 %.1f 小时。" % (e["total"], e["upper"], e["hours"]))
    tm = _jsonl(OUT / "timing.jsonl") if (OUT / "timing.jsonl").exists() else []
    if tm:
        L.append("实际耗时：%s；合计 %.2f 小时。" % ("；".join("%s %.2f 小时" % (x["stage"], x["seconds"] / 3600) for x in tm), sum(x["seconds"] for x in tm) / 3600))
    L.append("")
    return L


# ---------------------------------------------------------------- the dev fold's report (offline)
DEV_PAIRS = [("V4-500", "(Q-test)"), ("V4-500", "original"), ("(Q-test)", "original"), ("V4-cap1", "V4-500"), ("(Q)", "(Q-test)")]
DEV_ROWS = ["original", "(Q)", "(Q-test)", "V4-cap1", "V4-500"]
ALL_PAIRS = [("V4-500", "(Q-heldout)"), ("V4-500", "original"), ("(Q-heldout)", "original"), ("V4-cap1", "V4-500")]
ALL_ROWS = ["original", "(Q-heldout)", "V4-cap1", "V4-500"]


def new_rows(cx, kg, t, split):
    """This run's corrected rows of a KG on a split, None before its evaluation."""
    from qcover.refine import guard_eval as GE
    d = eval_dir(kg, t, split)
    return cx.corr(GE.read_results(d / "results.jsonl"), "%s %s@%d" % (kg, split, t)) if (d / "summary.json").exists() else None


def dev_rows(cx, t):
    """{label: corrected rows on dev 500}: the final reports' original / (Q) / V4-cap1, and (Q-test), V4-500."""
    import dense_v4 as D
    rows, _sk = D.kg_rows_ds(cx, ("dev",), t)
    out = {k: rows[k] for k in ("original", "(Q)", "V4-cap1") if k in rows}
    for kg in DEV_KGS:
        r = new_rows(cx, kg, t, "dev")
        if r is not None:
            out[KLAB[kg]] = r
    return out


def merge_folds(a, b):
    """One KG's rows over both folds (the two halves have no question in common)."""
    assert not set(a) & set(b)
    return {**a, **b}


def all_rows(cx, t):
    """{label: corrected rows on bench 1000}: original, V4-cap1 (dev + test), V4-500 (its test and dev evaluations),
    (Q-heldout) = (Q-dev) on test + (Q-test) on dev."""
    import dense_v4 as D
    rows, _sk = D.kg_rows_ds(cx, ("dev", "test"), t)
    out = {k: rows[k] for k in ("original", "V4-cap1") if k in rows}
    for lab, (ka, kb) in (("V4-500", ("V4-500", "V4-500")), ("(Q-heldout)", ("Qdev", "Qtest"))):
        a, b = new_rows(cx, ka, t, "test"), new_rows(cx, kb, t, "dev")
        if a is not None and b is not None:
            out[lab] = merge_folds(a, b)
    return out


def src_lines():
    """Where the existing groups' dev rows come from."""
    import bench_driven as BD
    S3 = BD.patch_s3()
    rel = lambda p: str(Path(p).relative_to(REPO))  # noqa: E731
    o10, o20 = S3.base_dir("original", "dev"), S3.base_dir("original", "dev@20")
    fx = S3.fix_dir("original", "dev")
    return ["- 已有组不重跑，从现有评测输出取 dev 500：original topN 10 = `%s`（%s）%s；topN 20 = `%s`；"
            "(Q)（全量 1000 题版本）= `runs/fix/eval/2wiki/Q/dev@10`、`dev@20`；V4-cap1 = `runs/dense_v4/eval/V4d/dev@10`、`dev@20`（都是只含 dev 的任务）。"
            "读者修正与 equiv-v1 用最终报告的同一存储（dense_v4.kg_rows_ds 在 split = dev 上）。" % (
                rel(o10), "按 dev 的 500 个题号取子集" if S3.split_ids("dev") is not None else "只含 dev",
                "，HippoRAG 字段由 `%s` 覆盖" % rel(fx) if (fx / "results.jsonl").exists() and not S3.is_new("original", "dev") else "", rel(o20)),
            "- 两折合并（bench 1000）：original、V4-cap1 = 上述 dev 与 test 的行合并；V4-500 = 它的 test 评测 + dev 评测；"
            "(Q-heldout) = test 题取 (Q-dev)（`runs/heldout/2wiki/eval/Qdev/test@*`），dev 题取 (Q-test)（`runs/heldout/2wiki/eval/Qtest/dev@*`）。"]


def q_section(rows3):
    """(Q)'s refine table (fix_report.q_stats) and its calls / cache hits for [(label, refine dir, edit_judge path)]."""
    import fix_report as FRP
    L = ["| (Q) | 题数 | refine 调用 | 出错 | 触发 | 新增边 | 关系修正：替换 / 合并 | 丢弃的删除 / 替换节点 | 编辑精度：正确 / 错误 / 无法判断 | 命中：写入 / 写入且正确 | 导出 KG 新增边 / 关系变更 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab, rdq, ejp in rows3:
        if not (rdq / "summary.json").exists():
            L.append("| %s | — | 未完成 | | | | | | | | |" % lab)
            continue
        st = FRP.q_stats(rdq, _jsonl(ejp) if ejp.exists() else [], "Q")
        L.append("| %s | %d | %d | %d | %d | %d | %d / %d | %d / %d | %d / %d / %d | %d / %d | %d / %d |" % (
            lab, st["n"], st["calls"], st["errors"], st["trig"], st["ins"], st["replace"], st["merge"], st["d_del"], st["d_rep"], st["correct"], st["incorrect"],
            st["unknown"], st["hit_w"], st["hit_ok"], st["added"], st["rel"]))
    L.append("")
    for lab, rdq, _e in rows3:
        if (rdq / "summary.json").exists():
            qa, qj = all_calls(rdq / "llm_attempts.jsonl"), all_calls(rdq / "attempts.jsonl")
            L.append("- %s refine 调用：DeepRefine %d 次（命中缓存 %d），关系修正判定 %d 次（命中缓存 %d）。" % (
                lab, len(qa), sum(x[3] for x in qa), len(qj), sum(x[3] for x in qj)))
    return L + [""]


def est_lines(e, basis):
    L = ["| 步骤 | 费用 | 耗时（小时） |", "|---|---|---|"] + ["| %s | $%.4f | %.2f |" % tuple(r) for r in e["rows"]]
    return L + ["| **合计** | **$%.2f**（上界 ×1.3：$%.2f） | **%.1f**（上界 ×1.3：%.1f） |" % (e["total"], e["upper"], e["hours"], e["hours_upper"]), "", basis, ""]


def run_report_dev():
    import retrieval_budget as RB
    e = json.loads((OUT / "estimate_dev.json").read_text(encoding="utf-8")) if (OUT / "estimate_dev.json").exists() else None
    L = ["# held-out 半切对照（2wiki，dev 折与两折合并）", "",
         "代码：`experiments/heldout_half.py`（estimate-dev / run-dev / report-dev）；结果在 `runs/heldout/2wiki/`（git 忽略）。test 折见 `reports/heldout/2wiki.md`。只列数字，不作结论。", "",
         "- (Q-test)：与 (Q-dev) 完全相同的流程与配置（bench_driven / two_level.refine_one，从 original 副本按题序累积），题集 = (Q) 的题文件（`runs/fix/q/2wiki/questions_bench.jsonl`）中 test 的 500 题，保持原顺序；edit-v1 同 (Q-dev)。",
         "- V4-500：test 折的同一个 KG（`runs/heldout/2wiki/V4-500/V4d/export_fixed`），未重新 refine；本折只新增 dev 评测。",
         "- 评测：dev 500，topN 10 五检索器 + topN 20 SimpleGraph、ToG；读者修正 + equiv-v1（topN 20 判对按 EM）；失败的阅读调用重跑至多 %d 轮，仍失败的剔除；"
         "逐题合并，10000 次配对 bootstrap（种子 %d），p 为符号检验。" % (RB.MAX_RERUN, SEED)] + src_lines() + [""]
    if e:
        L += ["## 0. 运行前估计（守卫：dev 折与 HotpotQA 合计 $%.2f）" % BOTH_LIMIT_USD, ""]
        L += est_lines(e, "估计依据：(Q-test) 同 (Q-dev) 的估计（(Q) refine 全部调用按价计的一半，含当时命中缓存的；(Q) 的 edit-v1 费用）；"
                          "评测 = V4-cap1 的 dev@10 / dev@20（费用、耗时）每个 KG 一份；读者修正按 test 折估计的每（题, 检索器）对费用。")
    L += ["## 1. (Q-test) refine", "",
          "触发 = 原版流程第一步判为答不出；编辑精度 = edit-v1 在全部改动中随机 50 条（种子 %d）；命中 = 改动中有一条边两端对应 dev 可恢复缺失事实的两端，且 edit-v1 判为 correct。" % SEED, ""]
    L += q_section([("(Q-test)（test 500）", q_rdir("test"), QTOUT / "edit_judge.jsonl"), ("(Q-dev)（dev 500）", q_rdir("dev"), QOUT / "edit_judge.jsonl"),
                    ("(Q)（1000，参考）", Q_SRC / "runs" / "bench_deeprefine", Q_SRC / "edit_judge.jsonl")])
    cx = fold_ctx()
    L += ["## 2. 下游：dev 500（读者修正 + equiv-v1）", "",
          "F1 为读者修正后的 F1；逐题合并 = 每题对各检索器等权平均后对题取均值（只取全部检索器都有结果的题）；各检索器列为同一组题上的单检索器 F1。"
          "Δ 为逐题差的均值（百分点），只取两边都进入统计的题；「各检索器 ΔF1」为同一组题上单检索器的差。", ""]
    for t in (10, 20):
        L += tables("dev 500", dev_rows(cx, t), DEV_ROWS, DEV_PAIRS, cx, t)
    L += ["## 3. 两折合并：bench 1000（(Q-heldout) = test 题用 (Q-dev)、dev 题用 (Q-test)）", ""]
    for t in (10, 20):
        L += tables("bench 1000（dev + test）", all_rows(cx, t), ALL_ROWS, ALL_PAIRS, cx, t)
    for kg, t, _r in jobs("dev"):
        ca = all_calls(eval_dir(kg, t, "dev") / "attempts.jsonl") if (eval_dir(kg, t, "dev") / "attempts.jsonl").exists() else []
        L.append("- 评测 %s dev@%d 的阅读调用：%d 次，命中缓存 %d。" % (KLAB[kg], t, len(ca), sum(x[3] for x in ca)))
    L += ["", "阅读修正时找不到修正回复的输出数：%s。" % ("；".join("%s %d" % kv for kv in sorted(cx.missing.items()) if kv[1]) or "0"), "",
          "本折评测任务的失败调用重跑："]
    for kg, t, _r in jobs("dev"):
        d = eval_dir(kg, t, "dev")
        st = RB.rerun_state(d) if d.exists() else {"rounds": []}
        L.append("- %s dev@%d：%s。" % (KLAB[kg], t, "；".join("第 %d 轮 %d 对 / %d 题" % (x["round"], x["pairs"], x["questions"]) for x in st["rounds"]) or "无失败调用"))
    c = costs(cost_parts_dev())
    L += ["", "## 4. 费用与耗时", "", "| 项 | 费用 |", "|---|---|"] + ["| %s | $%.4f |" % kv for kv in c.items()] + ["| **合计（dev 折）** | **$%.4f** |" % sum(c.values()), ""]
    if e:
        L.append("运行前估计：$%.2f（上界 ×1.3 $%.2f），约 %.1f 小时。" % (e["total"], e["upper"], e["hours"]))
    tm = _jsonl(OUT / "timing_dev.jsonl") if (OUT / "timing_dev.jsonl").exists() else []
    if tm:
        L.append("实际耗时：%s；合计 %.2f 小时。" % ("；".join("%s %.2f 小时" % (x["stage"], x["seconds"] / 3600) for x in tm), sum(x["seconds"] for x in tm) / 3600))
    return L + [""] + seen_section(cx)


SEEN_ROWS = ["original", "(Q-dev)", "V4-500"]


def seen_section(cx):
    """"(Q-dev) 见过 vs 没见过": the F1 table on dev 500 (original, (Q-dev), V4-500); (Q-dev) - original on dev 500 (seen)
    and on test 500 (unseen, the test fold's job), V4-500 - (Q-dev) on dev 500."""
    import dense_v4 as D
    import full_v3 as FV
    import pooled as P
    import refine_downstream_paper_eval as PE
    import retrieval_budget as RB
    L = ["## 5. (Q-dev) 见过 vs 没见过", "",
         "见过 = (Q-dev) 在 refine 时用过的 dev 500 上评测（本节新评测）；没见过 = (Q-dev) 在 test 500 上（test 折已有的评测，直接列出）。"
         "设置同上：topN 10 五检索器 + topN 20 SimpleGraph、ToG，读者修正 + equiv-v1，逐题合并，10000 次配对 bootstrap（种子 %d），p 为符号检验。"
         "Δ 为逐题差的均值（百分点），只取两边都进入统计的题；original、V4-500 在 dev / test 上的行与上文相同。" % SEED, ""]
    for t in (10, 20):
        rts = D.topn_rts(t)
        right = cx.right(10) if t == 10 else None
        dv, ts = dev_rows(cx, t), test_rows(cx, t)
        q = new_rows(cx, "Qdev", t, "dev")
        if q is not None:
            dv["(Q-dev)"] = q
        sd = {k: P.scores_dropped(dv[k], rts, right)[0] for k in SEEN_ROWS if k in dv}
        st = {k: P.scores_dropped(ts[k], rts, right)[0] for k in ("original", "(Q-dev)") if k in ts}
        L += ["### dev 500，topN %d（%s）" % (t, "、".join(PE.LABEL[r] for r in rts)), "",
              "| KG | 题数 | F1（逐题合并） | %s |" % " | ".join(PE.LABEL[r] for r in rts), "|---|---|---|%s" % ("---|" * len(rts))]
        for k in SEEN_ROWS:
            if k in sd:
                s = sd[k]
                L.append("| %s | %d | %.2f | %s |" % (k, len(s), 100 * float(np.mean(list(P.pooled(s, "f1").values()))),
                                                     " | ".join("%.2f" % (100 * float(np.mean([s[x][rt]["f1"] for x in s]))) for rt in rts)))
            else:
                L.append("| %s | — | 未完成 | %s |" % (k, " | ".join("—" for _ in rts)))
        L += ["", "| 比较 | 题数 | ΔF1（百分点） | 95%% 区间 | p | 变好 / 变差 | 检索器 + / − | 各检索器 ΔF1（%s） |" % "、".join(PE.LABEL[r] for r in rts),
              "|---|---|---|---|---|---|---|---|"]
        for a, b, sc, lab in (("(Q-dev)", "original", sd, "dev 500，见过"), ("(Q-dev)", "original", st, "test 500，没见过"), ("V4-500", "(Q-dev)", sd, "dev 500")):
            if a in sc and b in sc:
                c = P.compare(sc[a], sc[b], "f1", rts)
                L.append(FV.cmp_line(a, "%s（%s）" % (b, lab), c) + " %s |" % " / ".join("%+.2f" % x for x in c["per"]))
            else:
                L.append("| %s − %s（%s） | — | 未完成 | | | | | |" % (a, b, lab))
        L.append("")
    for kg, t, _r in jobs("seen"):
        p = eval_dir(kg, t, "seen") / "attempts.jsonl"
        ca = all_calls(p) if p.exists() else []
        L.append("- 评测 %s %s@%d 的阅读调用：%d 次，命中缓存 %d。" % (KLAB[kg], SEEN_SPLIT[kg], t, len(ca), sum(x[3] for x in ca)))
    L += ["", "本节评测任务的失败调用重跑："]
    for kg, t, _r in jobs("seen"):
        d = eval_dir(kg, t, "seen")
        st = RB.rerun_state(d) if d.exists() else {"rounds": []}
        L.append("- %s %s@%d：%s。" % (KLAB[kg], SEEN_SPLIT[kg], t, "；".join("第 %d 轮 %d 对 / %d 题" % (x["round"], x["pairs"], x["questions"]) for x in st["rounds"]) or "无失败调用"))
    e = json.loads((OUT / "estimate_seen.json").read_text(encoding="utf-8")) if (OUT / "estimate_seen.json").exists() else None
    if e:
        L += ["", "本节运行前估计（计入同一个 $%.2f 守卫；运行前已计：dev 折 $%.4f、HotpotQA $%.4f）：" % (BOTH_LIMIT_USD, e["spent_dev_fold"], e["spent_hotpot"]), ""]
        L += est_lines(e, "估计依据：每个评测任务 = V4-cap1 同一 split、同一 topN 的评测（费用、耗时）；读者修正按 test 折估计的每（题, 检索器）对费用。")
    c = costs(cost_parts_seen())
    L += ["| 项（本节实际） | 费用 |", "|---|---|"] + ["| %s | $%.4f |" % kv for kv in c.items()] + ["| **合计（本节）** | **$%.4f** |" % sum(c.values()), ""]
    tm = _jsonl(OUT / "timing_seen.jsonl") if (OUT / "timing_seen.jsonl").exists() else []
    if tm:
        L.append("实际耗时：%s；合计 %.2f 小时。" % ("；".join("%s %.2f 小时" % (x["stage"], x["seconds"] / 3600) for x in tm), sum(x["seconds"] for x in tm) / 3600))
    return L + [""]


def report_dev():
    import chain_check as C
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with C.NetGuard() as g:
        L = run_report_dev()
    L += ["生成本报告时的联网连接尝试：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "2wiki_dev.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---------------------------------------------------------------- main
def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "bsearch":
        b = bsearch()
        print(json.dumps({k: v for k, v in b.items() if k != "grid"}, indent=1))
    elif cmd == "prepare":
        prepare()
    elif cmd == "estimate":
        estimate()
    elif cmd == "estimate-dev":
        estimate_dev()
    elif cmd == "estimate-seen":
        estimate_seen()
    elif cmd in STAGES + DEV_STAGES or cmd in ("post", "post-dev", "post-seen"):
        stage(cmd)
    elif cmd in ("run", "run-dev", "run-seen"):
        run({"run": "test", "run-dev": "dev", "run-seen": "seen"}[cmd])
    elif cmd in ("status", "status-dev", "status-seen"):
        status({"status": "test", "status-dev": "dev", "status-seen": "seen"}[cmd])
    elif cmd == "report":
        report()
    elif cmd == "report-dev":
        report_dev()
    else:
        raise SystemExit("usage: heldout_half.py bsearch | prepare | estimate | run | status | report | estimate-dev | run-dev | status-dev | report-dev"
                         " | estimate-seen | run-seen | status-seen")


if __name__ == "__main__":
    main()
