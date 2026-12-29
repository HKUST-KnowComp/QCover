"""Retrieval budget scan on 2wiki: KG size x retrieval window (topN 10 / 20 / 40). Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/retrieval_budget.py estimate   # offline: cost and time
    PYTHONPATH=src:third_party:experiments python experiments/retrieval_budget.py run        # every job, post, report (guarded)
    PYTHONPATH=src:third_party:experiments python experiments/retrieval_budget.py report     # offline: reports/retrieval_budget/2wiki.md

Retrievers: the four that take topN (SimpleGraph, ToG, HippoRAG, HippoRAG2; SUPPORT); Subgraph does not read topN and is
left out. KGs (KGS, by added edges): original, (F), (F)-defect, N1, N3, V3-dense; (Q) is not in the grid (it leaks on
bench). Splits: ext 1447, dev 500 + test 500 (bench 1000).
Results: topN 10 and SimpleGraph / ToG at topN 20 are the existing evaluations of each KG (the final reports' sources,
read only: old_raw); new jobs (new_jobs) are HippoRAG / HippoRAG2 at topN 20 and the four at topN 40, each as the final
protocol (batch_nq.job_cmd: rag_eval with --topn, 48 workers, no backoff, one job at a time) on the KG's export
(export_of), under runs/retrieval_budget/eval/<kg>/<split>@<topN>.
Rule: every (KG, retriever, topN, split) with reader correction + equiv-v1 (stage_post: the correction of outputs without
an answer section at every topN, equiv-v1 on every EM-wrong corrected answer at every topN; what any earlier run corrected
or judged is reused; judgments are keyed by (question, answer), so the topN 20 answers of the earlier runs get theirs
here). Right = EM or equiv-v1 at every topN.
Failed reader calls (answer "[]" after every transport attempt, which atlas_rag scores 0): a new job's questions with one
are rerun up to MAX_RERUN rounds (strip_failed + rag_eval --resume); the (question, retriever) pairs still failed, and
those in the existing topN 10 / 20 results, are taken out of the statistics (drop_failed), not scored 0.
The guard stops the run when the money spent from its first start passes LIMIT_USD.
"""
from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))

OUT = REPO / "runs" / "retrieval_budget"
REP = config.reports_dir() / "retrieval_budget"
SEED = config.seed()
LIMIT_USD = 15.0
TOPNS = (10, 20, 40)
RTS = ("SimpleGraphRetriever", "TogV3Retriever", "HippoRAGRetriever", "HippoRAG2Retriever")
TRIPLE = ("SimpleGraphRetriever", "TogV3Retriever")
PASSAGE = ("HippoRAGRetriever", "HippoRAG2Retriever")
NEW_RTS = {20: PASSAGE, 40: RTS}
SPLITS = ("ext", "dev", "test")
GROUPS = (("ext 1447", ("ext",)), ("bench 1000（dev + test）", ("dev", "test")))
NQ = {"dev": 500, "test": 500, "ext": 1447}
# key, label, added edges (accepted changes that wrote a new edge, as given for the grid)
KGS = (("original", "original", 0), ("F", "(F)", 2896), ("Fd", "(F)-缺陷", 5248), ("N1", "N1", 8373), ("N3", "N3", 11317), ("V3d", "V3-密集", 17445))
LAB = {k: lab for k, lab, _n in KGS}
ADDED = {k: n for k, _lab, n in KGS}
# step 0: what each retriever does with topN (third_party/DeepRefine/AutoSchemaKG/atlas_rag, read only)
SUPPORT = [
    ("SimpleGraphRetriever", "支持", "retriever/simple_retriever.py:84–100：edge_faiss_index.search(query, topN)，返回 topN 条边；上限 = KG 的边数（见第 5 节）。"),
    ("TogV3Retriever", "支持", "retriever/tog_v3.py:56–120、155–187：起始节点取 topN（去重后最多 2·topN），每层 prune 保留 topN 条路径，Dmax = 3；"
                                "返回这些路径上的三元组。无硬上限；topN 增大时路径与 reasoning 调用的输入同比增大。"),
    ("HippoRAGRetriever", "支持", "retriever/hipporag.py:253–294：PPR 后按段落得分排序取前 topN 段；个性化向量的节点数取 inference_config.topk_nodes = 10，不随 topN 变。"
                                  "上限 = 与实体节点相连的段落数。"),
    ("HippoRAG2Retriever", "支持", "retriever/hipporag2.py:259–305：PPR 后取得分 > 0 的段落前 topN 段（无节点时取 text_dict 前 topN）；"
                                   "检索边数取 topk_edges = 50，不随 topN 变。上限 = PPR 得分 > 0 的段落数。"),
    ("SubgraphRetriever", "不支持", "retriever/simple_retriever.py:260–280：retrieve(question, **kwargs) 不读取 topN；起始节点为 retrieve_topk_nodes 的默认 topN = 5（第 264 行），"
                                    "取 1 跳子图，再按 max_subgraph_context_tokens = 30000 截断。topN = 10 / 20 / 40 得到的上下文相同，所以不在本次网格内。"),
]
PREDICTIONS = [
    ("预测 1", "ΔF1 对 topN 的斜率随新增边数单调上升；(F) 最小，V3-密集 最大。",
     "判定：ext 上五张 refine 后 KG 的斜率点估计按新增边数排序严格递增，则成立；否则不成立（同时列出 (F) 是否最小、V3-密集 是否最大）。"),
    ("预测 2", "A 类（证据被挤出）的对数随 topN 增大而下降，且在新增边多的 KG 上下降更快。",
     "判定：ext 上 (a) 五张 refine 后 KG 的 A 类对数都满足 topN 10 > 20 > 40；(b) 相对降幅 (A@10 − A@40) / A@10 与新增边数的 Spearman 相关系数 > 0。两条都满足则成立。"),
    ("预测 3", "topN 40 下，V3-密集 与 (F) 的差距明显大于 topN 10 下的差距。",
     "判定：ext 上逐题差的差 [(V3-密集 − (F))@40 − (V3-密集 − (F))@10]（五检索器中可用的四个逐题合并 F1）的 95% 配对 bootstrap 区间下界 > 0，则成立。"),
]


def _jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


# ---------------------------------------------------------------- paths, jobs
def export_of(k):
    import action_v2 as A
    import batch_n3 as N3
    import batch_nq as N
    import defect_full as DF
    import fix_rerun as FR
    return {"original": lambda: "original", "F": lambda: FR.export_of("2wiki", "F"), "Fd": lambda: str(DF.fd_rdir() / "export"),
            "N1": lambda: str(N.rdir("2wiki") / "export"), "N3": lambda: str(N3.rdir("2wiki") / "export"), "V3d": lambda: str(A.export_fixed("V3d"))}[k]()


def eval_dir(k, split, t):
    return OUT / "eval" / k / ("%s@%d" % (split, t))


def new_jobs():
    """(kg, split, topN, retrievers), ext first, then dev, test; per split topN 20 then 40, KGs in order."""
    return [(k, s, t, NEW_RTS[t]) for s in SPLITS for t in (20, 40) for k, _lab, _n in KGS]


def job_cmd(k, split, t, rts):
    import batch_nq as N
    return N.job_cmd("2wiki", split, t, tuple(rts), data=export_of(k), out=eval_dir(k, split, t))


def eval_ok(d):
    import batch_nq as N
    return N.eval_ok(d)


# ---------------------------------------------------------------- rows
class Uncorrected:
    """fix_report.Ctx's readers without the reader correction: Ctx.old / Ctx.new correct the rows they read (self.corr),
    so through this wrapper original and (F) come back raw like the other KGs, and rows() corrects every KG once."""

    def __init__(self, cx):
        self.cx = cx

    def __getattr__(self, name):
        return getattr(self.cx, name)

    def corr(self, rows, tag):
        return rows

    def old(self, ds, kg, split, t):
        import fix_report as FRP
        return FRP.Ctx.old(self, ds, kg, split, t)

    def new(self, ds, kg, split, t):
        import fix_report as FRP
        return FRP.Ctx.new(self, ds, kg, split, t)

    def union(self, f, ds, kg, splits, t):
        import fix_report as FRP
        return FRP.Ctx.union(self, f, ds, kg, splits, t)


def old_raw(cx, k, split, t):
    """The existing evaluation of a KG (topN 10: the five retrievers; topN 20: SimpleGraph, ToG), uncorrected (every KG
    alike: original and (F) through Uncorrected)."""
    import batch_n3 as N3
    import batch_nq as N
    import defect_full as DF
    import full_v3 as FV
    from qcover.refine import guard_eval as G
    rc = Uncorrected(cx)
    if k == "original":
        return rc.old("2wiki", "original", split, t)
    if k == "F":
        return N.f_fixed(rc, "2wiki", (split,), t)
    d = {"Fd": lambda: DF.fd_eval("2wiki", split, t), "N1": lambda: N.eval_dir("2wiki", split, t), "N3": lambda: N3.eval_dir("2wiki", split, t),
         "V3d": lambda: FV.ev_dir("V3d")(None, split, t)}[k]()
    return G.read_results(d / "results.jsonl")


def merge(base, new, rts):
    """base's rows with the fields of the retrievers rts taken from new (a field belongs to a retriever when it starts
    with its name; other fields: base's, else new's)."""
    out = {}
    for q in list(base) + [q for q in new if q not in base]:
        row = dict(base.get(q) or {})
        for key, v in (new.get(q) or {}).items():
            if any(key.startswith(r) for r in rts) or key not in row:
                row[key] = v
        out[q] = row
    return out


def raw(cx, k, split, t, keep_failed=False):
    """{qid: row} of a (KG, split, topN) with the four retrievers' fields, uncorrected; the failed (question, retriever)
    pairs (answer FAILED after the reruns) taken out of the statistics (drop_failed) unless keep_failed."""
    from qcover.refine import guard_eval as G
    if t == 10:
        r = old_raw(cx, k, split, 10)
    else:
        new = G.read_results(eval_dir(k, split, t) / "results.jsonl") if (eval_dir(k, split, t) / "results.jsonl").exists() else {}
        r = merge(old_raw(cx, k, split, 20), new, NEW_RTS[20]) if t == 20 else new
    return r if keep_failed else drop_failed(r)[0]


# ---------------------------------------------------------------- failed reader calls
MAX_RERUN = 3        # rounds of rerunning a job's questions with a failed answer


def failed_rts(row, rts=None):
    """pooled.failed_rts: the retrievers of a row whose answer is "[]" (a reader call failed every transport attempt)."""
    import pooled as P
    return P.failed_rts(row, rts)


def drop_failed(rows, rts=None):
    """pooled.drop_failed: the failed pairs out of the statistics (f1 / em -> None; the reader correction skips them too)."""
    import pooled as P
    return P.drop_failed(rows, rts)


def rerun_state(d):
    p = d / "failed_rerun.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"rounds": []}


def failed_lines(d, rts):
    """results.jsonl of a job split into (kept lines, rows with a failed answer of rts)."""
    keep, bad = [], []
    p = d / "results.jsonl"
    for line in (open(p, encoding="utf-8") if p.exists() else []):
        try:
            row = json.loads(line)
        except ValueError:
            continue                                   # a cut-off last line: rag_eval --resume redoes it
        if failed_rts(row, rts):
            bad.append(row)
        else:
            keep.append(line if line.endswith("\n") else line + "\n")
    return keep, bad


def needs_rerun(d, rts):
    return eval_ok(d) and len(rerun_state(d)["rounds"]) < MAX_RERUN and bool(failed_lines(d, rts)[1])


def strip_failed(d, rts):
    """One rerun round: the rows with a failed answer move from results.jsonl to failed_rows.jsonl and summary.json goes,
    so rag_eval --resume asks those questions again (a failed call is not cached). -> (pairs, questions) taken out."""
    keep, bad = failed_lines(d, rts)
    st = rerun_state(d)
    rnd = len(st["rounds"]) + 1
    with open(d / "failed_rows.jsonl", "a", encoding="utf-8") as fh:
        for row in bad:
            fh.write(json.dumps(dict(row, _rerun_round=rnd), ensure_ascii=False) + "\n")
    tmp = d / "results.jsonl.tmp"
    tmp.write_text("".join(keep), encoding="utf-8")
    os.replace(tmp, d / "results.jsonl")
    (d / "summary.json").unlink(missing_ok=True)
    pairs = sum(len(failed_rts(r, rts)) for r in bad)
    st["rounds"].append(dict(round=rnd, pairs=pairs, questions=len(bad), time=time.strftime("%Y-%m-%d %H:%M:%S")))
    (d / "failed_rerun.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    return pairs, len(bad)


def failure_rows(cx):
    """Per (KG, split, topN) cell: rerun rounds of the new job, failed pairs left (the four retrievers), their questions,
    and the questions in the statistics (every retriever scored after the exclusion)."""
    import pooled as P
    out = []
    for k, _l, _n in KGS:
        for s in SPLITS:
            for t in TOPNS:
                r = raw(cx, k, s, t, keep_failed=True)
                kept, gone = drop_failed(r, RTS)
                rounds = rerun_state(eval_dir(k, s, t))["rounds"] if t in NEW_RTS else []
                out.append(dict(kg=k, split=s, topn=t, rounds=rounds, pairs=len(gone), questions=len({q for q, _rt in gone}),
                                scored=len(P.scores(kept, list(RTS))[0]), total=len(r)))
    return out


def fixes(root=OUT):
    out = {}
    for t in TOPNS:
        p = root / ("post%d" % t) / "reader_fix" / "corrections.jsonl"
        if p.exists():
            out.update({(r["question"], r["generated"]): r["reply"] for r in _jsonl(p) if r.get("reply") is not None})
    return out


def judged(root=OUT):
    p = root / "post" / "equiv" / "judgments.jsonl"
    return {(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(p) if r["equivalent"] is not None} if p.exists() else {}


def ctx():
    """Every earlier run's corrections and judgments (full_v3.ctx) plus this scan's."""
    import full_v3 as FV
    cx = FV.ctx()
    cx.fix.update(fixes())
    cx.jd.update(judged())
    return cx


def rows(cx, k, splits, t):
    out = {}
    for s in splits:
        out.update(cx.corr(raw(cx, k, s, t), "budget %s %s@%d" % (k, s, t)))
    return out


# ---------------------------------------------------------------- money, time
def cost_parts():
    import refine_downstream_paper_eval as PE
    return ([(p, PE.READER_ENV) for p in OUT.glob("eval/*/*@*/attempts.jsonl")] + [(p, PE.READER_ENV) for p in OUT.glob("post*/reader_fix*/attempts.jsonl")]
            + [(p, "QCOVER_JUDGE") for p in OUT.glob("post/equiv*/attempts.jsonl")])


def total():
    import batch_full as BF
    return BF.cost_of(cost_parts())


def base():
    p = OUT / "spent_base.txt"
    return float(p.read_text()) if p.exists() else total()


# ---------------------------------------------------------------- post
def stage_post():
    """Reader correction (every topN) and equiv-v1 (every topN) over every (KG, split, topN) of the grid; as
    batch_nq.stage_post otherwise (corrections per topN in post<t>, judgments in post/equiv)."""
    import batch_nq as N
    import fix_rerun as FR
    import hotpot_full as HF
    import reader_fail as RF
    import reader_fix as RX
    M = N.M
    S3 = FR.BD.patch_s3()
    cx = ctx()
    qs = FR.qindex()
    sets = [(t, RTS, raw(cx, k, s, t)) for k, _l, _n in KGS for s in SPLITS for t in TOPNS]
    have = {**cx.fix, **FR.fix_all(), **fixes()}
    for t in TOPNS:
        store, todo = OUT / ("post%d" % t), {}
        for tt, rts, rr in sets:
            if tt != t:
                continue
            for q, row in rr.items():
                for rt in rts:
                    gen = row.get(rt + "_generated_answer", "")
                    if row.get(rt + "_f1") is not None and RF.no_answer(gen, row.get(rt + "short_answer", "")):
                        key = (row.get("question") or qs[q]["question"], str(gen))
                        if key not in have:
                            todo.setdefault(key, None)
        print("reader correction topN %d: %d" % (t, len(todo)), flush=True)
        if todo:
            RX.finalize(list(todo), store / "reader_fix_new")
            if N.has_402(store / "reader_fix_new"):
                raise SystemExit("a call got a 402 (no balance) in %s: top up, then rerun" % store)
            S3._merge_corrections(store)
    fix, judge = {**cx.fix, **FR.fix_all(), **fixes()}, RX.judger()
    jd, items = {**cx.jd, **FR.judged_all(), **judged()}, {}
    hot = set(HF.qindex())
    for _t, rts, rr in sets:
        for q, row in RX.corrected(rr, list(rts), fix, judge, qs)[0].items():
            for rt in rts:
                if row.get(rt + "_em") == 0:
                    cand = M.MA.answer(row, rt)
                    if (q, cand) not in jd:
                        s = qs[q]
                        sep = "" if q in hot else " "
                        items.setdefault((q, cand), dict(key="%s|%s" % (q, cand), qid=q, question=s["question"], reference=s["answer"], candidate=cand,
                                                         passages=[(ti, "%s: %s" % (ti, sep.join(ss).strip())) for ti, ss in s["context"]]))
    print("equiv items %d" % len(items), flush=True)
    store = OUT / "post"
    if items:
        M.TF.judge_items(items, store / "equiv_new")
        if N.has_402(store / "equiv_new"):
            raise SystemExit("a call got a 402 (no balance) in equiv: top up, then rerun")
        S3._merge_judgments(store)
    store.mkdir(parents=True, exist_ok=True)
    (store / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"), encoding="utf-8")


def post_done():
    p = OUT / "post" / "DONE"
    return p.exists() and all(eval_ok(eval_dir(*j[:3])) and p.stat().st_mtime >= (eval_dir(*j[:3]) / "summary.json").stat().st_mtime for j in new_jobs())


# ---------------------------------------------------------------- run
def prerequisites():
    """The V3-dense full evaluation (full_v3) is done: its every job and post."""
    import full_v3 as FV
    return not FV.todo("V3d") and FV.post_done("V3d")


def lines(p):
    return sum(1 for _ in open(p, encoding="utf-8")) if p.exists() else 0


def run():
    import batch_full as BF
    import batch_nq as N
    import ext_eval as X
    import refine_downstream_paper_eval as PE
    if not prerequisites():
        raise SystemExit("the V3-dense full evaluation (experiments/full_v3.py) is not done: not started")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STOPPED").unlink(missing_ok=True)
    b = base()
    (OUT / "spent_base.txt").write_text("%.4f\n" % b, encoding="utf-8")
    todo = [j for j in new_jobs() if not eval_ok(eval_dir(*j[:3])) or needs_rerun(eval_dir(*j[:3]), j[3])]
    done0 = sum(min(lines(eval_dir(*j[:3]) / "results.jsonl"), NQ[j[1]]) for j in todo)
    pg = BF.Progress("scan", sum(NQ[j[1]] for j in todo) - done0, cost=lambda: total() - b, out=OUT, seq=0)

    def guard(p, what):
        s = total() - b
        (OUT / "spent.txt").write_text("%.4f\n" % s, encoding="utf-8")
        if s > LIMIT_USD:
            p.terminate()
            (OUT / "STOPPED").write_text("spent $%.4f > $%.2f in %s\n" % (s, LIMIT_USD, what), encoding="utf-8")
            pg.close("stopped")
            raise SystemExit("stopped: spent $%.4f" % s)

    for j in todo:
        k, s, t, rts = j
        d = eval_dir(k, s, t)
        d.mkdir(parents=True, exist_ok=True)
        jp = BF.Progress("eval:%s %s@%d" % (LAB[k], s, t), NQ[s], cost=lambda d=d: BF.cost_of([(d / "attempts.jsonl", PE.READER_ENV)]), out=OUT, seq=10)
        pg.status = "%s %s@%d" % (LAB[k], s, t)
        t0 = time.time()
        while True:                                    # the job, then up to MAX_RERUN rounds on its failed answers
            if not eval_ok(d):
                print("eval %s %s@%d %s" % (k, s, t, ",".join(rts)), flush=True)
                p = subprocess.Popen(job_cmd(*j), cwd=REPO, env=X._env(), stdout=open(d / "stdout.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT)
                while p.poll() is None:
                    time.sleep(30)
                    jp.done = lines(d / "results.jsonl")
                    jp.write(force=True)
                    pg.done = sum(min(lines(eval_dir(*x[:3]) / "results.jsonl"), NQ[x[1]]) for x in todo) - done0
                    pg.write(force=True)
                    if N.has_402(d):
                        p.terminate()
                        raise SystemExit("a call got a 402 (no balance) in %s: top up, then rerun" % d)
                    guard(p, "%s %s@%d" % (k, s, t))
                if not eval_ok(d):
                    pg.close("failed")
                    raise SystemExit("evaluation %s %s@%d: errors or a 402; see %s (rerun to redo it)" % (k, s, t, d))
            if not needs_rerun(d, rts):
                break
            pairs, nq = strip_failed(d, rts)
            print("rerun %s %s@%d round %d: %d failed pairs in %d questions" % (k, s, t, len(rerun_state(d)["rounds"]), pairs, nq), flush=True)
        jp.done = lines(d / "results.jsonl")
        jp.close("done")
        with open(OUT / "timing.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(kg=k, split=s, topn=t, retrievers=list(rts), seconds=round(time.time() - t0, 1),
                                     end=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    if not post_done():
        pg.status = "读者修正 + equiv-v1"
        p = subprocess.Popen([sys.executable, str(REPO / "experiments" / "retrieval_budget.py"), "post"], env=dict(os.environ, DQ_SETTING="2wiki"))
        t0 = time.time()
        while p.poll() is None:
            time.sleep(30)
            guard(p, "post")
        if p.returncode:
            pg.close("failed")
            raise SystemExit("post failed (rc %d)" % p.returncode)
        with open(OUT / "timing.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(kg="-", split="-", topn=0, retrievers=["post"], seconds=round(time.time() - t0, 1), end=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    pg.close("done")
    report()
    print("done, spent $%.4f" % (total() - b), flush=True)


# ---------------------------------------------------------------- estimate (offline)
TEMPLATE_TOKENS = 300          # reader prompt besides the context
ANSWER_TOKENS = 400            # reader output per answer (the topN 10 runs average about 290 per retriever-question)
CHARS_PER_TOKEN = 3.5


def estimate():
    """Reader cost per new (retriever, topN) from the context the retriever returned at topN 10 / 20 on (F)-defect (ext):
    linear in topN for SimpleGraph and the passage retrievers; ToG at 40 = its topN 20 job's share times two (paths and
    reasoning inputs both double). No cache hit assumed for the reader answers (the entity / filter calls do not depend on
    topN and hit the cache). Post: (F)-defect's equiv-v1 cost per EM-wrong answer slot, times the new slots, two thirds
    of them new (an answer string repeats across topN). Time: the topN 10 job's questions per minute, scaled by context."""
    import batch_full as BF
    import defect_full as DF
    import refine_downstream_paper_eval as PE
    import text_grounded_generate as TG
    pin, pout = TG._price(PE.READER_ENV)
    d10, d20 = DF.fd_eval("2wiki", "ext", 10), DF.fd_eval("2wiki", "ext", 20)
    ctx = {}
    for t, d in ((10, d10), (20, d20)):
        for r in _jsonl(d / "results.jsonl"):
            for rt in RTS + ("SubgraphRetriever",):
                v = r.get(rt + "_passages")
                if v is not None:
                    ctx.setdefault((rt, t), []).append(sum(len(str(x)) for x in (v if isinstance(v, list) else [v])))
    c = {k: float(np.mean(v)) for k, v in ctx.items()}
    per_q = lambda chars: ((TEMPLATE_TOKENS + chars / CHARS_PER_TOKEN) * pin + ANSWER_TOKENS * pout) / 1e6  # noqa: E731
    sg20 = per_q(c[("SimpleGraphRetriever", 20)])
    tog20 = BF.cost_of([(d20 / "attempts.jsonl", PE.READER_ENV)]) / 1447 - sg20
    unit = {(rt, 20): per_q(c[(rt, 10)] * 2) for rt in PASSAGE}
    unit.update({(rt, 40): per_q(c[(rt, 10)] * 4) for rt in ("SimpleGraphRetriever",) + PASSAGE})
    unit[("TogV3Retriever", 40)] = 2 * max(tog20, per_q(c[("TogV3Retriever", 20)]))
    nq = sum(NQ.values())
    ev = sum(unit[(rt, t)] for t in (20, 40) for rt in NEW_RTS[t]) * nq * len(KGS)
    fpost = BF.cost_of([(p, "QCOVER_JUDGE") for p in DF.BASE.glob("post*/equiv*/attempts.jsonl")])
    slots_f = 5 * nq
    slots_new = (2 + 2 + 4) * nq * len(KGS)            # topN 20: HippoRAG pair new + SG / ToG never judged; topN 40: four
    post = fpost / slots_f * slots_new * (2 / 3)
    # time: 5 retrievers at topN 10 ran at about RATE10 questions per minute
    rate10 = 35.0
    ctx10 = sum(c[(rt, 10)] for rt in RTS + ("SubgraphRetriever",))
    low = high = 0.0                                   # minutes: by retrievers per job / by context length
    for t in (20, 40):
        cx_t = sum(c[(rt, 10)] * t / 10 for rt in NEW_RTS[t])
        low += nq * len(KGS) / rate10 * len(NEW_RTS[t]) / 5
        high += nq * len(KGS) / rate10 * max(len(NEW_RTS[t]) / 5, cx_t / ctx10)
    out = dict(unit_per_question={"%s@%d" % k: round(v * 1e6, 1) for k, v in unit.items()}, unit="1e-6 $",
               context_chars={"%s@%d" % k: round(v) for k, v in c.items()}, eval=ev, post=post, total=ev + post,
               upper=(ev + post) * 1.25, hours=low / 60, hours_upper=high / 60, jobs=len(new_jobs()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "estimate.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- analysis helpers
def log_slope(xs, ys):
    """OLS slope of ys on log2(xs) and its standard error (n - 2 degrees of freedom; nan when n <= 2)."""
    x = np.log2(np.asarray(xs, dtype=float))
    y = np.asarray(ys, dtype=float)
    xc = x - x.mean()
    sxx = float((xc ** 2).sum())
    b = float((xc * (y - y.mean())).sum() / sxx)
    n = len(x)
    if n <= 2:
        return b, float("nan")
    res = y - (y.mean() + b * xc)
    return b, float(math.sqrt((res ** 2).sum() / (n - 2) / sxx))


def question_slopes(d_by_t):
    """Per question, the OLS slope of its ΔF1 (percentage points) on log2(topN): {topN: {qid: Δ}} over the questions
    every topN has -> {qid: slope}. The mean of these slopes equals the slope of the mean Δ."""
    ts = sorted(d_by_t)
    ids = set.intersection(*(set(d_by_t[t]) for t in ts))
    x = np.log2(np.asarray(ts, dtype=float))
    xc = x - x.mean()
    sxx = float((xc ** 2).sum())
    return {q: float(sum(c * d_by_t[t][q] for c, t in zip(xc, ts)) / sxx) for q in ids}


def slope_stats(d_by_t):
    """Mean of the per-question slopes and its standard error over the questions."""
    s = np.asarray(list(question_slopes(d_by_t).values()))
    return float(s.mean()), float(s.std(ddof=1) / math.sqrt(len(s))), len(s)


def corr(xs, ys):
    """Pearson and Spearman (average ranks) correlation coefficients."""
    from scipy import stats
    return float(stats.pearsonr(xs, ys)[0]), float(stats.spearmanr(xs, ys)[0])


def pooled_delta(sa, sb, metric="f1"):
    """{qid: pooled(a) - pooled(b)} in percentage points over the questions both scored."""
    import pooled as P
    ids = sorted(set(sa) & set(sb))
    pa, pb = P.pooled({q: sa[q] for q in ids}, metric), P.pooled({q: sb[q] for q in ids}, metric)
    return {q: (pa[q] - pb[q]) * 100 for q in ids}


def diff_in_diff(d40, d10, seed=SEED):
    """Paired over the questions both have: mean of d40 - d10, with text_full_analysis.paired_stats."""
    import text_full_analysis as T
    ids = sorted(set(d40) & set(d10))
    return T.paired_stats([d40[q] - d10[q] for q in ids], np.random.default_rng(seed))


def monotone_up(vals):
    return all(b > a for a, b in zip(vals, vals[1:]))


def judge_p1(slopes):
    """slopes: [(kg label, added edges, slope)] of the refined KGs."""
    s = sorted(slopes, key=lambda x: x[1])
    v = [x[2] for x in s]
    return dict(holds=monotone_up(v), min_first=v[0] == min(v), max_last=v[-1] == max(v), order=[x[0] for x in sorted(slopes, key=lambda x: x[2])])


def judge_p2(a_counts):
    """a_counts: [(kg label, added edges, {topN: class-A pairs})] of the refined KGs."""
    dec = {lab: all(c[t1] > c[t2] for t1, t2 in zip(TOPNS, TOPNS[1:])) for lab, _n, c in a_counts}
    rel = [((c[TOPNS[0]] - c[TOPNS[-1]]) / c[TOPNS[0]] if c[TOPNS[0]] else float("nan")) for _l, _n, c in a_counts]
    ok = [(n, r) for (_l, n, _c), r in zip(a_counts, rel) if not math.isnan(r)]
    sp = corr([n for n, _r in ok], [r for _n, r in ok])[1] if len(ok) >= 3 else float("nan")
    return dict(decreasing=dec, all_decreasing=all(dec.values()), relative_drop=dict(zip([x[0] for x in a_counts], rel)), spearman=sp,
                holds=all(dec.values()) and sp > 0)


# ---------------------------------------------------------------- evidence (offline)
def parse(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return ast.literal_eval(v)
    return v


def questions(split):
    """Question dicts (evidences / supporting_facts as lists) of a split, in its qid file's order."""
    import bench_driven as BD
    import chain_check as C
    import ext_eval as X
    S3 = BD.patch_s3()
    ids = [x.strip() for x in open(S3.ids_file(split), encoding="utf-8") if x.strip()]
    pool = X.questions() if split == "ext" else C.bench()
    by = {q["_id"]: q for q in pool}
    return [dict(by[q], evidences=parse(by[q]["evidences"]), supporting_facts=parse(by[q]["supporting_facts"])) for q in ids if q in by]


def kg_of(k):
    import pickle
    from qcover.io import data as qdata
    if k == "original":
        return qdata.load_retrieval_data("2wiki", verify=False)["KG"]
    with open(os.path.join(export_of(k), "kg.pkl"), "rb") as fh:
        return pickle.load(fh)


def rel_edges(g):
    """Relation edges: neither end a passage node (as action_v2.check_alignment)."""
    return {(u, v) for u, v in g.edges() if g.nodes[u].get("type", "entity") != "passage" and g.nodes[v].get("type", "entity") != "passage"}


def kg_sizes(kgs):
    """{kg: (relation edges, relation edges not in original (by node pair and direction), share of the original's relation edges)}."""
    e0 = rel_edges(kgs["original"])
    out = {}
    for k, g in kgs.items():
        e = rel_edges(g)
        out[k] = (len(e), len(e - e0), len(e - e0) / len(e0))
    return out


# ---------------------------------------------------------------- report
def run_report():
    import batch_full as BF
    import chain_check as C
    import chain_check_v2 as V
    import failure_dev as FD
    import flip_dev as FL
    import pooled as P
    import refine_downstream_paper_eval as PE
    from qcover.generate import text_grounded as T
    from qcover.io import data as qdata
    RL = {rt: PE.LABEL[rt].replace("（补充）", "") for rt in RTS}
    cx = ctx()
    right = cx.right(10)                                   # EM or equiv-v1 (topN-free judgments) at every topN
    keys = [k for k, _l, _n in KGS]
    refined = keys[1:]
    L = ["# 检索预算扫描：KG 规模 × 检索窗口（2wiki）", "",
         "代码：`experiments/retrieval_budget.py`；结果在 `runs/retrieval_budget/`（git 忽略）。只列数字；预测的成立 / 不成立按下面事先写定的判定规则给出。", "",
         "## 0. 预先登记的预测与判定规则", "",
         "（预测与判定规则在评测开始前写入代码，未按结果改动。）", ""]
    for name, text, rule in PREDICTIONS:
        L += ["- **%s**：%s %s" % (name, text, rule)]
    L += ["", "## 1. 检索器与 topN", "", "| 检索器 | topN > 10 | 依据（atlas_rag 源码，未改动） |", "|---|---|---|"]
    L += ["| %s | %s | %s |" % (PE.LABEL.get(r, r).replace("（补充）", ""), s, why) for r, s, why in SUPPORT]
    L += ["", "本次网格用 SimpleGraph、ToG、HippoRAG、HippoRAG2 四个（10 / 20 / 40 三档同一集合）。"
          "逐题合并 = 每题对这四个检索器取平均（等权），只取四个都有结果的题；Δ 为逐题差的均值（百分点），95% 区间为 10000 次配对 bootstrap（种子 %d）。"
          "判对 = EM 或 equiv-v1（三档同一口径；每档都做读者修正）。topN 10 与 topN 20 的 SimpleGraph / ToG 用各 KG 已有的评测（(F) 为修复后的结果），"
          "其余为本次新评。(Q) 不在本次网格内（在 bench 上有泄漏）。" % SEED, ""]
    # scores
    SC = {}
    for gname, splits in GROUPS:
        for t in TOPNS:
            for k in keys:
                SC[(gname, t, k)] = P.scores(rows(cx, k, splits, t), list(RTS), right)[0]
    kgs = {k: kg_of(k) for k in keys}
    size = kg_sizes(kgs)
    sec = 1
    CMP = {}
    for gname, _splits in GROUPS:
        sec += 1
        L += ["## %d. ΔF1（相对同一 topN 下的 original）：%s" % (sec, gname), "",
              "| KG（新增边） | %s |" % " | ".join("topN %d：ΔF1 [95%% 区间] | 题数" % t for t in TOPNS), "|---|%s" % ("---|---|" * len(TOPNS))]
        for k in refined:
            cells = []
            for t in TOPNS:
                c = P.compare(SC[(gname, t, k)], SC[(gname, t, "original")], "f1", list(RTS))
                CMP[(gname, t, k)] = c
                cells.append("%+.2f [%+.2f, %+.2f] | %d" % (c["mean"], c["lo"], c["hi"], c["n"]))
            L.append("| %s（%d） | %s |" % (LAB[k], ADDED[k], " | ".join(cells)))
        L.append("| original（0）F1 绝对值 | %s |" % " | ".join("%.2f | %d" % (100 * np.mean(list(P.pooled(SC[(gname, t, "original")], "f1").values())), len(SC[(gname, t, "original")]))
                                                       for t in TOPNS))
        L.append("")
    # slopes
    sec += 1
    L += ["## %d. 斜率：ΔF1 对 log2(topN) 的线性拟合" % sec, "",
          "斜率 = 每题 ΔF1 对 log2(topN) 的最小二乘斜率的均值（等于均值 ΔF1 的斜率；单位：百分点 / topN 翻倍）；标准误为逐题斜率在题目间的标准误；"
          "只取三档都有结果的题。另列三点拟合（均值 ΔF1 对 log2(topN)，1 个自由度）的标准误。相关系数在五张 refine 后 KG 上计算（n = 5）。", ""]
    SL = {}
    for gname, _splits in GROUPS:
        L += ["### %s" % gname, "", "| KG | 新增边 | 斜率 | 标准误（逐题） | 题数 | 标准误（三点拟合） |", "|---|---|---|---|---|---|"]
        for k in refined:
            d = {t: pooled_delta(SC[(gname, t, k)], SC[(gname, t, "original")]) for t in TOPNS}
            m, se, n = slope_stats(d)
            _b, se3 = log_slope(TOPNS, [CMP[(gname, t, k)]["mean"] for t in TOPNS])
            SL[(gname, k)] = (m, se, n)
            L.append("| %s | %d | %+.3f | %.3f | %d | %.3f |" % (LAB[k], ADDED[k], m, se, n, se3))
        pr, sp = corr([ADDED[k] for k in refined], [SL[(gname, k)][0] for k in refined])
        pr2, sp2 = corr([size[k][1] for k in refined], [SL[(gname, k)][0] for k in refined])
        L += ["", "斜率与新增边数（上表）的相关：Pearson %.3f，Spearman %.3f；与实测新增边数（第 %d 节）的相关：Pearson %.3f，Spearman %.3f。" % (pr, sp, sec + 1, pr2, sp2), ""]
    # sizes
    sec += 1
    L += ["## %d. 各 KG 的边数与 ΔF1" % sec, "",
          "边数 = 关系边（两端都不是段落节点）；实测新增边 = refine 后 KG 中不在 original 里的有向关系边（按节点对）；新增边（登记）= 网格登记的被接受改动中写入新边的条数。", "",
          "| KG | 关系边数 | 实测新增边 | 占 original 关系边数 | 新增边（登记） | %s |" % " | ".join("ext ΔF1@%d" % t for t in TOPNS) + " %s |" % " | ".join("bench ΔF1@%d" % t for t in TOPNS),
          "|---|---|---|---|---|%s" % ("---|" * (2 * len(TOPNS)))]
    for k in keys:
        e, a, share = size[k]
        dl = ["%+.2f" % CMP[(g, t, k)]["mean"] if k != "original" else "0" for g, _s in GROUPS for t in TOPNS]
        L.append("| %s | %d | %d | %.1f%% | %d | %s |" % (LAB[k], e, a, 100 * share, ADDED[k], " | ".join(dl)))
    L.append("")
    # evidence in the top-k, transitions, classes
    data = qdata.load_retrieval_data("2wiki", verify=False)
    text = data["text_dict"]
    by_title = C.title_ids(text)
    ptitle = {kk: T.title(v) for kk, v in text.items()}
    by_norm = {}
    for kk, v in ptitle.items():
        by_norm.setdefault(C.norm(v), kk)
    kg0 = kgs["original"]
    idx = {k: V.Index2(g) for k, g in kgs.items()}
    m = {k: FL.edge_maps(g) for k, g in kgs.items()}
    EV, TR, CL = {}, {}, {}
    for gname, splits in GROUPS:
        qs = [q for s in splits for q in questions(s)]
        byid = {q["_id"]: q for q in qs}
        evp = {q["_id"]: list(dict.fromkeys(p for p in (FD.ev_passage(ev, [t for t, _n in q["supporting_facts"]], by_title, by_norm) for ev in q["evidences"]) if p))
               for q in qs}
        ents = {q["_id"]: {x for ev in q["evidences"] for x in (ev[0], ev[2])} for q in qs}
        st = {k: {q["_id"]: FD.q_state(q, idx[k])[1] for q in qs} for k in keys}
        for t in TOPNS:
            r0 = rows(cx, "original", splits, t)
            for k in keys:
                E = {qid: [FL.ev_pairs(a, b) for a, b in zip(st["original"][qid], st[k][qid])] for qid in byid}
                rk = r0 if k == "original" else rows(cx, k, splits, t)
                res = FL.pair_records(byid, list(RTS), right, r0, rk, kg0, m["original"], kgs[k], m[k], E, ents, evp, ptitle)
                tv = [v for (_q, r), v in res.items() if r in TRIPLE]
                pv = [v for (_q, r), v in res.items() if r in PASSAGE]
                EV[(gname, t, k)] = (len(tv), float(np.mean([sum(v["ea"]) for v in tv])) if tv else float("nan"),
                                     len(pv), float(np.mean([sum(v["ea"]) for v in pv])) if pv else float("nan"))
                if k != "original":
                    TR[(gname, t, k)] = Counter(v["tr"] for v in res.values())
                    CL[(gname, t, k)] = Counter(v["cls"] for v in res.values() if v["tr"] == "对→错")
    sec += 1
    L += ["## %d. top-k 中的证据数" % sec, "",
          "规则同 `flip_dev`：三元组检索器（SimpleGraph、ToG）的条目映射回该 KG 的边，连上某条证据的节点对（original 与该 KG 上的关系匹配节点对的并集）即算该证据在 top-k 中；"
          "段落检索器（HippoRAG、HippoRAG2）按证据段落的标题。每个（题, 检索器）对数一次在 top-k 中的证据条数，取均值；占用率 = 证据数 ÷ topN。"
          "original 一行用 original 自身的证据节点对。", ""]
    for gname, _splits in GROUPS:
        L += ["### %s" % gname, "", "| KG | %s |" % " | ".join("topN %d 三元组 | 占用率 | 段落 | 占用率" % t for t in TOPNS), "|---|%s" % ("---|---|---|---|" * len(TOPNS))]
        for k in keys:
            cells = []
            for t in TOPNS:
                _nt, et, _np, ep = EV[(gname, t, k)]
                cells.append("%.3f | %.4f | %.3f | %.4f" % (et, et / t, ep, ep / t))
            L.append("| %s | %s |" % (LAB[k], " | ".join(cells)))
        L.append("")
    sec += 1
    L += ["## %d. 四种转移与对→错的归类（相对同一 topN 下的 original；（题, 检索器）对）" % sec, "",
          "归类同 `flip_dev`：A 证据被挤出、B 证据边被改写、C 证据不变而上下文变了、D top-k 完全相同、E 其他（证据新进入）。", ""]
    for gname, _splits in GROUPS:
        L += ["### %s" % gname, "", "| KG | topN | 对数 | 对→对 | 错→对 | 对→错 | 错→错 | 净值 | A | B | C | D | E |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in refined:
            for t in TOPNS:
                c, cl = TR[(gname, t, k)], CL[(gname, t, k)]
                L.append("| %s | %d | %d | %d | %d | %d | %d | %+d | %s |" % (LAB[k], t, sum(c.values()), c["对→对"], c["错→对"], c["对→错"], c["错→错"], c["错→对"] - c["对→错"],
                                                                         " | ".join(str(cl[x]) for x in FL.CLS)))
        L.append("")
    # predictions
    g0 = GROUPS[0][0]
    p1 = judge_p1([(LAB[k], ADDED[k], SL[(g0, k)][0]) for k in refined])
    p2 = judge_p2([(LAB[k], ADDED[k], {t: CL[(g0, t, k)]["A"] for t in TOPNS}) for k in refined])
    d40 = pooled_delta(SC[(g0, 40, "V3d")], SC[(g0, 40, "F")])
    d10 = pooled_delta(SC[(g0, 10, "V3d")], SC[(g0, 10, "F")])
    dd = diff_in_diff(d40, d10)
    yes = lambda b: "成立" if b else "不成立"  # noqa: E731
    sec += 1
    L += ["## %d. 预测对照（ext）" % sec, "",
          "- 预测 1：%s。斜率（按新增边数排序）：%s；(F) 最小：%s；V3-密集 最大：%s；斜率从小到大：%s。" % (
              yes(p1["holds"]), "，".join("%s %+.3f" % (LAB[k], SL[(g0, k)][0]) for k in refined), "是" if p1["min_first"] else "否",
              "是" if p1["max_last"] else "否", " < ".join(p1["order"])),
          "- 预测 2：%s。A 类对数（topN 10 / 20 / 40）：%s；三档都递减：%s；相对降幅与新增边数的 Spearman：%.3f。" % (
              yes(p2["holds"]), "；".join("%s %s（降幅 %s）" % (LAB[k], " / ".join(str(CL[(g0, t, k)]["A"]) for t in TOPNS),
                                                         "%.1f%%" % (100 * p2["relative_drop"][LAB[k]]) if not math.isnan(p2["relative_drop"][LAB[k]]) else "—") for k in refined),
              "全部" if p2["all_decreasing"] else "否（%s）" % "、".join(lab for lab, ok in p2["decreasing"].items() if not ok), p2["spearman"]),
          "- 预测 3：%s。(V3-密集 − (F))@10 = %+.2f，@40 = %+.2f；差的差 %+.2f，95%% 区间 [%+.2f, %+.2f]，p = %.3g，题数 %d。" % (
              yes(dd["lo"] > 0), float(np.mean(list(d10.values()))), float(np.mean(list(d40.values()))), dd["mean"], dd["lo"], dd["hi"], dd["p_sign"], dd["n"]), ""]
    # appendix
    sec += 1
    L += ["## %d. 附：逐检索器 ΔF1（相对同一 topN 下的 original，百分点）" % sec, "", "| 题集 | KG | topN | %s |" % " | ".join(RL[r] for r in RTS), "|---|---|---|%s" % ("---|" * len(RTS))]
    for gname, _splits in GROUPS:
        for k in refined:
            for t in TOPNS:
                L.append("| %s | %s | %d | %s |" % (gname, LAB[k], t, " | ".join("%+.2f" % x for x in CMP[(gname, t, k)]["per"])))
    sec += 1
    L += ["", "## %d. 失败的阅读调用（答案为 `[]`）" % sec, "",
          "阅读调用 5 次传输尝试全部失败时，atlas_rag 把答案记为 `[]` 并按 0 分计。规则：本扫描新跑的任务结束后，把含 `[]` 的题从结果中移出再续跑"
          "（失败的调用不入缓存，会重新请求），最多 %d 轮；之后仍为 `[]` 的（题, 检索器）对从统计中剔除（不按 0 分计）。由于逐题合并只取四个检索器都有结果的题，"
          "剔除一个对即该题在该单元格不参与统计；配对比较只取两边都参与的题。topN 10 与 topN 20 的 SimpleGraph / ToG 为已有评测，不重跑，只剔除。"
          "下表为每个单元格（四个检索器）：重跑轮次（每轮移出的对数 / 题数）、重跑后仍失败的对数与涉及题数、剔除后参与统计的题数 / 题总数。" % MAX_RERUN, "",
          "| KG | 题集 | topN | 重跑（每轮对数 / 题数） | 仍失败的对数 | 涉及题数 | 参与统计的题数 / 总数 |", "|---|---|---|---|---|---|---|"]
    for f in failure_rows(cx):
        L.append("| %s | %s | %d | %s | %d | %d | %d / %d |" % (LAB[f["kg"]], f["split"], f["topn"],
                                                        "；".join("%d / %d" % (r["pairs"], r["questions"]) for r in f["rounds"]) or "—",
                                                        f["pairs"], f["questions"], f["scored"], f["total"]))
    sec += 1
    L += ["", "## %d. 费用与耗时" % sec, "", "| KG | 题集 | topN | 检索器 | 费用 | 耗时 |", "|---|---|---|---|---|---|"]
    tim = {(r["kg"], r["split"], r["topn"]): r["seconds"] for r in _jsonl(OUT / "timing.jsonl")} if (OUT / "timing.jsonl").exists() else {}
    for k, s, t, rts in new_jobs():
        L.append("| %s | %s | %d | %s | $%.4f | %s |" % (LAB[k], s, t, "、".join(RL[r] for r in rts), BF.cost_of([(eval_dir(k, s, t) / "attempts.jsonl", PE.READER_ENV)]),
                                                     "%.1f 分钟" % (tim[(k, s, t)] / 60) if (k, s, t) in tim else "—"))
    post_r = BF.cost_of([(p, PE.READER_ENV) for p in OUT.glob("post*/reader_fix*/attempts.jsonl")])
    post_j = BF.cost_of([(p, "QCOVER_JUDGE") for p in OUT.glob("post/equiv*/attempts.jsonl")])
    L += ["| 读者修正 | — | 10 / 20 / 40 | — | $%.4f | %s |" % (post_r, "%.1f 分钟（与 equiv-v1 合计）" % (tim[("-", "-", 0)] / 60) if ("-", "-", 0) in tim else "—"),
          "| equiv-v1 | — | 10 / 20 / 40 | — | $%.4f | |" % post_j, ""]
    b = base()
    L += ["合计（守卫计数，自首次启动起）：$%.4f，守卫上限 $%.2f；评测总耗时 %.1f 小时。阅读修正时找不到修正回复的输出数：%s。" % (
        total() - b, LIMIT_USD, sum(v for kk, v in tim.items() if kk[2]) / 3600, "；".join("%s %d" % kv for kv in sorted(cx.missing.items()) if kv[1]) or "0")]
    est = OUT / "estimate.json"
    if est.exists():
        e = json.loads(est.read_text(encoding="utf-8"))
        L.append("运行前估计：费用 $%.2f（上界 $%.2f），评测耗时 %.1f–%.1f 小时（按每任务检索器数 / 按上下文长度折算）。" % (e["total"], e["upper"], e["hours"], e["hours_upper"]))
    L.append("")
    return L


def report():
    import chain_check as C
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with C.NetGuard() as g:
        L = run_report()
    L += ["## 运行", "", "生成本报告时的联网连接尝试：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "2wiki.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    os.environ["DQ_SETTING"] = "2wiki"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    cmd = sys.argv[1:] or [""]
    if cmd == ["estimate"]:
        estimate()
    elif cmd == ["run"]:
        run()
    elif cmd == ["post"]:
        stage_post()
    elif cmd == ["report"]:
        report()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
