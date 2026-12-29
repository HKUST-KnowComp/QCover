"""HotpotQA step 3: questions over the B* regions, (F) batch-v1-direct and (Q) bench-driven refine, downstream
evaluation, with live progress.

    PYTHONPATH=src:third_party python experiments/hotpot_full.py plan     # offline: B*, regions, foci
    PYTHONPATH=src:third_party python experiments/hotpot_full.py run      # every stage, resumable
    python experiments/progress.py --dir runs/hotpot/full                  # live progress

Data: data/kg/kg_hotpotqa.pkl (extracted by AutoGraph-R1's RL checkpoint, not 2wiki's Qwen2.5-3B-Instruct) with the
retrieval data of experiments/hotpot_data.py; benchmark = data/benchmarks/hotpotqa_944.json (the 1000 rows, repeated
_ids dropped), extended set = data/benchmarks/hotpotqa_ext_536.json.
1. Regions and questions: batch_full's procedure with DATASET = hotpotqa -- H_rel+lit with hub degree 10 (the 99th
   percentile of the weighted degree, as 2wiki's 15), CERT inside components over capacity, the rest packed first-fit;
   B* = the B (from the largest non-hub hub charge up) whose regions with load are closest to 944; second level b = 5,
   one anchor per group with triples; single-v3, k = 2, the context the focus's B* region (TripleSources over the
   HotpotQA extraction record).
2. Refine: (F) batch-v1-direct, a batch = one region's questions, regions in order, from a copy of the original KG,
   output limit MAX_TOKENS (32768: the 3 x questions edit cap of a 70-question batch at ~80 tokens an edit, twice);
   (Q) the 944 benchmark questions, one refine() each (two_level.refine_one, step 2's settings), original_chunk the
   question's own context. edit-v1 on 50 random KG changes per KG (seed 2026). No recoverable-fact hits (HotpotQA has
   no such labels).
3. Evaluation: benchmark 944 and ext 536, original / (F) / (Q): topN 10 with step 3's protocol (five retrievers,
   HippoRAG empty-filter fallback, reader correction, equiv-v1) and topN 20 (SimpleGraph / ToG, EM / F1).
Report: reports/hotpot/full.md. Numbers only.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import batch_full as BF  # noqa: E402
import batch_refine as BR  # noqa: E402
import progress as PG  # noqa: E402
import two_level as M  # noqa: E402

DATASET = "hotpotqa"
OUT = REPO / "runs" / "hotpot" / "full"
QDIR = OUT / "q"                         # two_level.S2 of (Q): questions_bench.jsonl, runs/bench_deeprefine
REP = config.reports_dir() / "hotpot"
DATA = config.data_root() / "benchmarks"
QSETS = {"bench": DATA / "hotpotqa_944.json", "ext": DATA / "hotpotqa_ext_536.json"}
QLAB = {"bench": "benchmark 944", "ext": "扩展集 536"}
TARGET = 944
GROUP, KG, DESIGN = "F", "Q", "bench"
KGS = ("original", GROUP, KG)
KLAB = {"original": "original", GROUP: "(F) batch-v1-direct，每批 = 区域", KG: "(Q) bench 驱动逐条 refine（944 题）"}
MAX_TOKENS = 32768
EDIT_SAMPLE = 50
SEED = config.seed()
SEQ = {"gen": 1, "refine_F": 2, "refine_Q": 3, "judge": 4, "eval": 50, "post": 90, "report": 99}
PAR = 3
TOPNS = (10, 20)
BINS = ((1, 10), (11, 20), (21, 40), (41, None))
MIN_BIN_SAMPLE = 10
EMBED_USD = 0.021                        # reports/hotpot/step2_prep.md section 3 (2.10M tokens at $0.010 / 1M)


def _jsonl(p):
    return M._jsonl(p)


# ---------------------------------------------------------------- setup
def b_star():
    """B* (written once): the B from the largest non-hub hub charge up whose regions with load are closest to TARGET."""
    p = OUT / "b_star.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))["B"]
    G = BR.graph()
    hmax = int(np.ceil(G["h"][~G["H"]].max()))
    grid = []
    for B in range(hmax, 151):
        lo = BR.region_loads(G, BR.packed_regions(G, B))
        grid.append(dict(B=B, regions=len(lo), with_load=int((lo > 0).sum()), coverage=float(lo.sum()) / G["g"].meta["m_weighted"]))
    best = min(grid, key=lambda r: (abs(r["with_load"] - TARGET), r["B"]))
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(B=best["B"], h_max=hmax, target=TARGET, grid=grid), indent=1), encoding="utf-8")
    return best["B"]


def patch():
    """batch_full / batch_refine / two_level on HotpotQA, under OUT."""
    if getattr(BF, "_hotpot", False):
        return
    BR.DATASET = BF.DATASET = M.DATASET = DATASET
    BF.OUT = OUT
    BF.GROUPS = {GROUP: "batch-v1-direct"}
    BF.KLAB = dict(KLAB)
    BF.SEQ.update(SEQ)
    BF.MAX_TOKENS = MAX_TOKENS
    M.S2 = QDIR
    BF.B_STAR = b_star()
    BF._hotpot = True


def progress(stage, total, cost=None):
    return BF.Progress(stage, total, cost=cost, out=OUT, seq=SEQ.get(stage.split(":")[0], 50))


def merge_progress():
    PG.merged(OUT, PG.load(OUT))


def questions(qset):
    return json.load(open(QSETS[qset], encoding="utf-8"))


def questions_jsonl(qset):
    p = OUT / ("questions_%s.jsonl" % qset)
    if not p.exists():
        M.TF._write_jsonl(p, questions(qset))
    return p


def q_rdir():
    return QDIR / "runs" / M.run_name(DESIGN, "deeprefine")


def q_queries():
    """(Q)'s queries (written once): the benchmark in file order, original_chunk = the question's context."""
    p = QDIR / ("questions_%s.jsonl" % DESIGN)
    if not p.exists():
        rows = [dict(qid=q["_id"], question=q["question"], original_chunk=q["context"], answer=q["answer"]) for q in questions("bench")]
        M.TF._write_jsonl(p, rows)
    return _jsonl(p)


# ---------------------------------------------------------------- refine
def refine_cost(rdir):
    return BF.cost_of([(rdir / "llm_attempts.jsonl", "QCOVER_REFINE"), (rdir / "attempts.jsonl", "QCOVER_JUDGE")])


def stage_refine_q():
    """In its own process: two_level.refine_one (step 2) on the benchmark; progress from queries.jsonl every 30 s."""
    patch()
    qs = q_queries()
    rd = q_rdir()
    pg = progress("refine_Q", len(qs), cost=lambda: refine_cost(rd))
    stop = threading.Event()

    def watch():
        while not stop.wait(30):
            recs = _jsonl(rd / "queries.jsonl") if (rd / "queries.jsonl").exists() else []
            pg.done = len(recs)
            pg.failures = sum(1 for r in recs if r.get("error"))
            if (rd / "llm_attempts.jsonl").exists():
                pg.retries = sum(1 for line in open(rd / "llm_attempts.jsonl", encoding="utf-8") if '"transport_attempt": 0' not in line)
            pg.write(force=True)
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    M.refine_one(DESIGN, "deeprefine", step=2)
    stop.set()
    pg.done = len(_jsonl(rd / "queries.jsonl"))
    pg.close()


def stage_refine_f():
    patch()
    BF.stage_refine(GROUP)


def q_changes():
    """(qid, (s, r, o), kind, question, passages) of (Q)'s KG changes, as batch_full.changes (the writes and relation
    updates two_level.effective_writes counts; the context entries as passage strings)."""
    from qcover.refine.single_edge import passage_text
    qs = {q["qid"]: q for q in q_queries()}
    rd = q_rdir()
    out = []
    for r in _jsonl(rd / "queries.jsonl"):
        q = qs[r["qid"]]
        for w in r["writes"]:
            if w["op"] == "insert_edge" and w.get("outcome") == "added":
                out.append((r["qid"], tuple(w["args"]), "insert", q["question"], [passage_text(c) for c in q["original_chunk"]]))
    for n in M.relation_notes(rd):
        q = qs[n["qid"]]
        for u in n["relation_updates"]:
            if u["mode"] in ("replace", "merge"):
                out.append((n["qid"], (u["sub"], u["proposed"], u["obj"]), "relation", q["question"],
                            [passage_text(c) for c in q["original_chunk"]]))
    return out


def stage_judge(S):
    """edit-v1 on EDIT_SAMPLE random changes of each KG (seed 2026)."""
    from qcover.refine import edit_judge as E
    import text_grounded_generate as TG
    if (OUT / "edit_judge.jsonl").exists():
        return
    its = []
    for kg, ch in ((GROUP, BF.changes(S, GROUP)), (KG, q_changes())):
        rng = np.random.default_rng(SEED)
        pick = sorted(rng.choice(len(ch), size=min(EDIT_SAMPLE, len(ch)), replace=False).tolist()) if ch else []
        its += [dict(key="%s|%d|%s" % (kg, i, "|".join(ch[i][1])), kind="sample", group=kg, qid=ch[i][0], change=ch[i][2],
                     edit="Insert the fact: (%s, %s, %s)" % ch[i][1], question=ch[i][3], passages=ch[i][4]) for i in pick]
    client, model, extra, att = TG.judge_client(OUT / "edit_judge")
    pg = progress("judge", len(its), cost=lambda: BF.cost_of([(OUT / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]))

    def one(it):
        v = E.judge_edit(client, model, extra, it)
        pg.tick()
        return v
    vs = M.A._pool(one, its)
    att.close()
    M.TF._write_jsonl(OUT / "edit_judge.jsonl", [dict({k: v for k, v in it.items() if k != "passages"}, **v) for it, v in zip(its, vs)])
    pg.close()


# ---------------------------------------------------------------- evaluation
def export_of(kg):
    return "original" if kg == "original" else str((OUT / "runs" / GROUP if kg == GROUP else q_rdir()) / "export")


def eval_dir(kg, qset, t):
    return OUT / "eval" / ("topn%d" % t) / qset / kg


def eval_jobs(kgs=KGS):
    return [(kg, s, t) for kg in kgs for t in TOPNS for s in QSETS]


def job_cmd(kg, qset, t):
    import refine_downstream_paper_eval as PE
    import two_level_s3 as S3
    rts = PE.RETRIEVERS if t == 10 else S3.TOPN_RETRIEVERS
    return [sys.executable, "-m", "qcover.refine.rag_eval", "--data", export_of(kg), "--dataset", DATASET, "--out", str(eval_dir(kg, qset, t)),
            "--questions", str(questions_jsonl(qset)), "--n", "1000000", "--workers", "16", "--reader-env", PE.READER_ENV,
            "--retrievers", ",".join(rts), "--hipporag-empty-fallback", "--resume", "--topn", str(t)]


def stage_eval(jobs, par=PAR):
    """The jobs, at most `par` at once, a failed one started again (it resumes) twice; progress per job."""
    import ext_eval as X
    import refine_downstream_paper_eval as PE
    pending = [j for j in jobs if not (eval_dir(*j) / "summary.json").exists()]
    running, tries, pgs = {}, Counter(), {}
    while pending or running:
        for j, p in list(running.items()):
            if p.poll() is None:
                continue
            del running[j]
            if p.returncode != 0 and tries[j] < 2:
                tries[j] += 1
                pending.insert(0, j)
                pgs[j].last_error = "rc %d, retry %d" % (p.returncode, tries[j])
            else:
                _eval_progress(j, pgs[j])
                pgs[j].close("done" if p.returncode == 0 else "failed")
        while pending and len(running) < par:
            j = pending.pop(0)
            out = eval_dir(*j)
            out.mkdir(parents=True, exist_ok=True)
            if j not in pgs:
                pgs[j] = progress("eval:%s:%s@%d" % j, len(questions(j[1])), cost=lambda o=out: BF.cost_of([(o / "attempts.jsonl", PE.READER_ENV)]))
            running[j] = subprocess.Popen(job_cmd(*j), cwd=REPO, env=X._env(), stdout=open(out / "stdout.log", "a", encoding="utf-8"),
                                          stderr=subprocess.STDOUT)
        for j in running:
            _eval_progress(j, pgs[j])
        merge_progress()
        time.sleep(30)
    bad = [j for j in jobs if not (eval_dir(*j) / "summary.json").exists()]
    if bad:
        raise SystemExit("evaluation jobs failed: %s" % bad)


def _eval_progress(j, pg):
    out = eval_dir(*j)
    rows = _jsonl(out / "results.jsonl") if (out / "results.jsonl").exists() else []
    pg.done = len(rows)
    pg.failures = sum(1 for r in rows if r.get("error"))
    errs = [r["error"] for r in rows if r.get("error")]
    if errs:
        pg.last_error = errs[-1][:200]
    if (out / "attempts.jsonl").exists():
        pg.retries = sum(1 for line in open(out / "attempts.jsonl", encoding="utf-8") if '"status": "ok"' not in line)
    pg.write(force=True)


def results(kg, qset, t):
    from qcover.refine import guard_eval as G
    d = eval_dir(kg, qset, t)
    return G.read_results(d / "results.jsonl") if (d / "summary.json").exists() else {}


def qindex():
    out = {}
    for s in QSETS:
        out.update({q["_id"]: q for q in questions(s)})
    return out


def fix_replies():
    out = {}
    for st in ("post10", "post20"):
        p = OUT / st / "reader_fix" / "corrections.jsonl"
        if p.exists():
            out.update({(r["question"], r["generated"]): r["reply"] for r in _jsonl(p)})
    return out


def judged():
    p = OUT / "post10" / "equiv" / "judgments.jsonl"
    return {(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(p) if r["equivalent"] is not None} if p.exists() else {}


def corrected(t):
    """{(kg, qset): rows} under the reader correction protocol at topN t."""
    import reader_fix as RX
    import refine_downstream_paper_eval as PE
    fix, judge, qs = fix_replies(), RX.judger(), qindex()
    out = {}
    for kg in KGS:
        for s in QSETS:
            rows = results(kg, s, t)
            if rows:
                out[(kg, s)] = RX.corrected(rows, PE.RETRIEVERS, fix, judge, qs)[0]
    return out


def post(t, equiv):
    """two_level_s3.post3 on these results: reader correction of every output without an answer section, then
    (topN 10) equiv-v1 on the EM-wrong corrected answers."""
    import reader_fail as RF
    import reader_fix as RX
    import refine_downstream_paper_eval as PE
    import two_level_s3 as S3
    store = OUT / ("post%d" % t)
    qs, have, todo = qindex(), fix_replies(), {}
    for kg in KGS:
        for s in QSETS:
            for q, row in results(kg, s, t).items():
                for rt in PE.RETRIEVERS:
                    gen = row.get(rt + "_generated_answer", "")
                    if row.get(rt + "_f1") is not None and RF.no_answer(gen, row.get(rt + "short_answer", "")):
                        key = (row.get("question") or qs[q]["question"], str(gen))
                        if key not in have:
                            todo.setdefault(key, None)
    if todo:
        RX.finalize(list(todo), store / "reader_fix_new")
        S3._merge_corrections(store)
    if not equiv:
        return
    jd, items = judged(), {}
    for rows in corrected(t).values():
        for q, row in rows.items():
            for rt in PE.RETRIEVERS:
                if row.get(rt + "_em") == 0:
                    cand = M.MA.answer(row, rt)
                    if (q, cand) not in jd:
                        s = qs[q]
                        items.setdefault((q, cand), dict(key="%s|%s" % (q, cand), qid=q, question=s["question"], reference=s["answer"], candidate=cand,
                                                         passages=[(ti, "%s: %s" % (ti, "".join(ss).strip())) for ti, ss in s["context"]]))
    if items:
        M.TF.judge_items(items, store / "equiv_new")
        S3._merge_judgments(store)


def stage_post():
    import refine_downstream_paper_eval as PE
    pg = progress("post", 2, cost=lambda: BF.cost_of([(OUT / "post10" / "reader_fix" / "attempts.jsonl", PE.READER_ENV),
                                                       (OUT / "post10" / "equiv" / "attempts.jsonl", "QCOVER_JUDGE"),
                                                       (OUT / "post20" / "reader_fix" / "attempts.jsonl", PE.READER_ENV)]))
    post(10, True)
    pg.tick()
    post(20, False)
    pg.tick()
    pg.close()


# ---------------------------------------------------------------- report
def bin_of(n):
    for lo, hi in BINS:
        if n >= lo and (hi is None or n <= hi):
            return (lo, hi)


def bin_label(b):
    return "%d–%d" % b if b[1] else "%d 以上" % b[0]


def batch_diagnostic(S, ej):
    """(F) by batch size: batches, questions, KG changes per question, parse failures, edit-v1 sample precision."""
    recs = _jsonl(OUT / "runs" / GROUP / "queries.jsonl")
    size = {q: len(r["batch_qids"]) for r in recs for q in r["batch_qids"]}
    per_q = Counter(c[0] for c in BF.changes(S, GROUP))
    L = ["| 批大小（题） | 批数 | 题数 | 每题平均改动 | 解析失败的批（最终） | 解析失败的调用 / 调用 | 输出被截断的调用 | 每批输出 token 均值 / 最大 | "
         "编辑精度抽样：正确 / 判定条数 |", "|---|---|---|---|---|---|---|---|---|"]
    for b in BINS:
        rs = [r for r in recs if bin_of(len(r["batch_qids"])) == b]
        if not rs:
            L.append("| %s | 0 | | | | | | | |" % bin_label(b))
            continue
        qids = [q for r in rs for q in r["batch_qids"]]
        calls = sum(r["llm_calls"] for r in rs)
        pf = sum(r.get("llm_parse_failed", 0) for r in rs)
        bad = sum(1 for r in rs if r["parse_status"] != "ok")
        ct = [r["completion_tokens"] for r in rs]
        sm = [r for r in ej if r["group"] == GROUP and r["kind"] == "sample" and bin_of(size.get(r["qid"], 0)) == b]
        ok = sum(1 for r in sm if r["verdict"] == "correct")
        prec = "%d / %d（%.0f%%）" % (ok, len(sm), 100 * ok / len(sm)) if sm else "0 / 0"
        if len(sm) < MIN_BIN_SAMPLE:
            prec += "，样本不足（< %d）" % MIN_BIN_SAMPLE
        L.append("| %s | %d | %d | %.2f | %d（%.1f%%） | %d / %d（%.1f%%） | %d | %.0f / %d | %s |" % (
            bin_label(b), len(rs), len(qids), sum(per_q[q] for q in qids) / len(qids), bad, 100 * bad / len(rs), pf, calls,
            100 * pf / max(calls, 1), sum(r.get("llm_truncated", 0) for r in rs), np.mean(ct), max(ct), prec))
    return L


def report():
    import bench_driven as BD
    import two_level_s3 as S3
    import two_level_s4 as S4
    from qcover.refine import guard_eval as G
    patch()
    S = BF.setup()
    pg = progress("report", 1)
    qs = _jsonl(OUT / "questions.jsonl")
    gens = _jsonl(OUT / "generations.jsonl")
    ga = _jsonl(OUT / "groups.jsonl")
    lo = BR.region_loads(S["G"], S["regs"])
    with_tri = [k for k in range(len(S["regs"])) if lo[k] > 0]
    nq = Counter(q["region"] for q in qs)
    per = np.asarray([nq.get(k, 0) for k in with_tri])
    st = Counter(x["status"] for x in gens)
    bs = json.loads((OUT / "b_star.json").read_text(encoding="utf-8"))
    L = ["# HotpotQA：出题、批量 refine、bench 驱动 refine 与下游评测", "",
         "代码：`experiments/hotpot_full.py`（batch_full / two_level 的流程，数据集 hotpotqa）；结果在 `runs/hotpot/full/`（git 忽略）。只列数字，不作结论。", "",
         "## 1. 设置", "",
         "- KG：`data/kg/kg_hotpotqa.pkl`，**抽取模型与 2wiki 不同**（AutoGraph-R1 RL 检查点；2wiki 为 Qwen2.5-3B-Instruct）；"
         "是否为 DeepRefine 论文 HotpotQA 评测所用 KG 无法确认（`step2_prep.md` 第 1 节）。检索数据为 qcover 预计算（`step2_prep.md` 第 3 节）。",
         "- 题目：benchmark 944 题（1000 行去掉重复 _id，保留首次出现）；扩展集 536 题（ext_1447 的构造规则）。",
         "- 中枢：H_rel+lit，阈值 10，规则为「实体加权度 99 分位」（2wiki 的 15 同为其 99 分位）。",
         "- 划分：负荷超过 B 的连通分量用 CERT，其余首次适配装箱；B 从非中枢节点的最大中枢负荷（%d）起搜索，取有负荷的区域数最接近 %d 的 B：B* = %d"
         "（有负荷的区域 %d 个）。第二层 b = 5；出题 single-v3，k = 2，段落上下文为焦点所在 B* 区域三元组的出处段落。" % (
             bs["h_max"], TARGET, bs["B"], next(g["with_load"] for g in bs["grid"] if g["B"] == bs["B"])),
         "- (F)：batch-v1-direct，每批 = 一个区域的全部题，输出上限 %d token；(Q)：benchmark 944 题逐条 refine()，step2 设置，original_chunk 为题目自带的 context。"
         "两者都从 original KG 副本出发，只接受插入与关系修正（单边限制 old_fact 规则）。" % MAX_TOKENS,
         "- 编辑精度 = edit-v1 在该 KG 全部改动中随机 %d 条（种子 %d）。HotpotQA 没有可恢复缺失事实的标注，不报命中。" % (EDIT_SAMPLE, SEED), "",
         "## 2. 出题", "",
         "| 量 | 数 |", "|---|---|",
         "| 区域（有负荷） | %d（%d；大分量的连通区域 %d，小分量拼成的区域 %d） |" % (len(S["regs"]), len(with_tri), sum(1 for k in S["kinds"] if k == "cert"),
                                                          sum(1 for k in S["kinds"] if k == "packed")),
         "| 有三元组的小组 | %d |" % len(ga),
         "| 焦点（有可选锚点的小组） | %d（无可选锚点 %d） |" % (sum(1 for x in ga if x["anchor"]), sum(1 for x in ga if not x["anchor"])),
         "| 出题请求（去重的焦点） | %d：有合格题 %d，无合格题 %d，其他 %d |" % (len(gens), st["ok"], st["no_valid_question"],
                                                               len(gens) - st["ok"] - st["no_valid_question"]),
         "| 题数 | %d |" % len(qs),
         "| 有题的区域 / 有负荷的区域 | %d / %d（%.1f%%） |" % (sum(1 for k in with_tri if nq.get(k)), len(with_tri),
                                                         100 * sum(1 for k in with_tri if nq.get(k)) / max(len(with_tri), 1)),
         "| 每区域题数（有负荷的区域）最小 / 中位数 / 最大；p10 / p25 / p75 / p90 | %d / %g / %d；%s |" % (
             per.min(), np.median(per), per.max(), " / ".join("%g" % np.percentile(per, p) for p in (10, 25, 75, 90))), ""]
    # refine
    ej = _jsonl(OUT / "edit_judge.jsonl") if (OUT / "edit_judge.jsonl").exists() else []
    fd, rd = OUT / "runs" / GROUP, q_rdir()
    frecs, qrecs = _jsonl(fd / "queries.jsonl"), _jsonl(rd / "queries.jsonl")
    fch, qch = G.load_changes(fd), G.load_changes(rd)
    frel = Counter(u["mode"] for r in frecs for u in r["relation_updates"])
    fins = sum(1 for c in BF.changes(S, GROUP) if c[2] == "insert")
    notes = M.relation_notes(rd)
    qrel = Counter(u["mode"] for n in notes for u in n["relation_updates"])
    qdrop = Counter(x["op"] for n in notes for x in n["dropped"])
    qins = sum(1 for r in qrecs for w in r["writes"] if w["op"] == "insert_edge" and w.get("outcome") == "added")
    trig = sum(1 for r in qrecs if r["judgements"] and not r["judgements"][0])
    sv = {k: Counter(r["verdict"] for r in ej if r["group"] == k and r["kind"] == "sample") for k in (GROUP, KG)}
    L += ["## 3. refine", "",
          "| KG | 题数 | 批数 / refine() 次数 | 调用（含重问） | 解析失败（调用 / 批） | 触发（Q：第一步判为答不出） | 新增边 | 关系修正：替换 / 合并 | "
          "丢弃的删除 / 替换节点 | 编辑精度：正确 / 错误 / 无法判断 | 导出 KG 新增边 / 关系变更 |", "|---|---|---|---|---|---|---|---|---|---|---|",
          "| %s | %d | %d | %d | %d / %d | 不适用 | %d | %d / %d | 不适用 | %d / %d / %d | %d / %d |" % (
              KLAB[GROUP], sum(len(r["batch_qids"]) for r in frecs), len(frecs), sum(r["llm_calls"] for r in frecs),
              sum(r.get("llm_parse_failed", 0) for r in frecs), sum(1 for r in frecs if r["parse_status"] != "ok"), fins, frel["replace"], frel["merge"],
              sv[GROUP]["correct"], sv[GROUP]["incorrect"], sv[GROUP]["unknown"], len(fch["added_edges"]), len(fch["relation_changed"])),
          "| %s | %d | %d | %d | 不适用 | %d | %d | %d / %d | %d / %d | %d / %d / %d | %d / %d |" % (
              KLAB[KG], len(qrecs), len(qrecs), sum(r["llm_calls"] for r in qrecs), trig, qins, qrel["replace"], qrel["merge"],
              qdrop["delete_edge"], qdrop["replace_node"], sv[KG]["correct"], sv[KG]["incorrect"], sv[KG]["unknown"],
              len(qch["added_edges"]), len(qch["relation_changed"])), "",
          "## 4. (F) 按批大小分组的诊断", "",
          "改动 = 该批题目的新增边与关系修正（batch_full.changes，按题号计）；解析失败的批 = 重问后仍未解析；编辑精度抽样为第 3 节的 %d 条中落在该组的。"
          "样本少于 %d 条的组注明样本不足。" % (EDIT_SAMPLE, MIN_BIN_SAMPLE), "",
          "输出上限 %d token 的依据（运行前确认）：每批改动上限 max(10, 3n)，2wiki 每条改动约 80 输出 token，约 70 题一批最多约 1.7 万 token；"
          "实测端点 max_tokens 24000 时单次输出 17603 token、finish 为 stop、用时 47.6 s（HTTP 超时 120 s）。" % MAX_TOKENS, ""]
    L += batch_diagnostic(S, ej) + [""]
    # budget
    rq, rj = BD.usage([(rd / "llm_attempts.jsonl", "QCOVER_REFINE")]), BD.usage([(rd / "attempts.jsonl", "QCOVER_JUDGE")])
    fq, fj = BD.usage([(fd / "llm_attempts.jsonl", "QCOVER_REFINE")]), BD.usage([(fd / "attempts.jsonl", "QCOVER_JUDGE")])
    fg = BD.usage([(OUT / "gen" / "attempts.jsonl", "QCOVER_JUDGE")])
    nfq = sum(len(r["batch_qids"]) for r in frecs)
    row = "| %s | %s | %s | %s | %d（来自缓存 %d） | %.2fM / %.2fM | %.4f |"
    tot = lambda *us: tuple(sum(u[i] for u in us) for i in range(5))  # noqa: E731
    L += ["## 5. 预算统计", "",
          "调用 = 请求次数（含来自缓存）；token 与费用只计未命中缓存的调用（按 .env 价格）。refine 次数：(Q) 为 refine() 次数，(F) 为批数。", "",
          "| KG | 项 | refine 次数 | 处理的 query 数 | LLM 调用 | 输入 / 输出 token | 费用 $ |", "|---|---|---|---|---|---|---|",
          row % ((KLAB[KG], "refine（DeepRefine 流程）", len(qrecs), len(qrecs)) + rq[:2] + (rq[2] / 1e6, rq[3] / 1e6, rq[4])),
          row % ((KLAB[KG], "关系修正判定（edit-v1）", "", "") + rj[:2] + (rj[2] / 1e6, rj[3] / 1e6, rj[4])),
          row % ((KLAB[KG], "合计", len(qrecs), len(qrecs)) + tot(rq, rj)[:2] + (tot(rq, rj)[2] / 1e6, tot(rq, rj)[3] / 1e6, tot(rq, rj)[4])),
          row % ((KLAB[GROUP], "出题（single-v3，%d 个焦点）" % len(gens), "", nfq) + fg[:2] + (fg[2] / 1e6, fg[3] / 1e6, fg[4])),
          row % ((KLAB[GROUP], "refine（batch-v1-direct）", len(frecs), nfq) + fq[:2] + (fq[2] / 1e6, fq[3] / 1e6, fq[4])),
          row % ((KLAB[GROUP], "关系修正判定（edit-v1）", "", "") + fj[:2] + (fj[2] / 1e6, fj[3] / 1e6, fj[4])),
          row % ((KLAB[GROUP], "合计（含出题）", len(frecs), nfq) + tot(fg, fq, fj)[:2] + (tot(fg, fq, fj)[2] / 1e6, tot(fg, fq, fj)[3] / 1e6,
                                                                                        tot(fg, fq, fj)[4])), ""]
    # evaluation
    sec = 0
    for t in TOPNS:
        res_c = corrected(t)
        right = _equiv_right(judged()) if t == 10 else S4.em_right
        rts = S3.PE.RETRIEVERS if t == 10 else S3.TOPN_RETRIEVERS
        title = "topN = 10，step3 协议（变对 / 变错：对 = EM 为 1 或 equiv-v1 等价）" if t == 10 else "topN = 20，SimpleGraph / ToG，只报 EM / F1（变对 / 变错按 EM）"
        for s in QSETS:
            res = {kg: res_c[(kg, s)] for kg in KGS if (kg, s) in res_c}
            note = "**(Q) 在 benchmark 944 上见过评测题**（这 944 题即其 refine 的 query）。" if s == "bench" else "(Q) 未见过这些题。"
            sec += 1
            L += ["## 6.%d 下游评测：%s，%s" % (sec, QLAB[s], title), "",
                  "ΔF1 / ΔEM 相对 original，配对 bootstrap 10000 次，种子 %d；p 为 F1 符号检验。%s" % (SEED, note), ""]
            if "original" in res:
                rng = np.random.default_rng(SEED)
                L += BF.table(res, (GROUP, KG), rts, right, rng)
            L.append("")
    # cost
    import refine_downstream_paper_eval as PE
    parts = [("出题（single-v3）", [(OUT / "gen" / "attempts.jsonl", "QCOVER_JUDGE")]),
             ("refine %s（含关系修正判定）" % KLAB[GROUP], [(fd / "llm_attempts.jsonl", "QCOVER_REFINE"), (fd / "attempts.jsonl", "QCOVER_JUDGE")]),
             ("refine %s（含关系修正判定）" % KLAB[KG], [(rd / "llm_attempts.jsonl", "QCOVER_REFINE"), (rd / "attempts.jsonl", "QCOVER_JUDGE")]),
             ("edit-v1", [(OUT / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")])] + \
        [("评测 %s / %s / topN %d" % (KLAB[kg], QLAB[s], t), [(eval_dir(kg, s, t) / "attempts.jsonl", PE.READER_ENV)]) for kg, s, t in eval_jobs()] + \
        [("阅读修正与 equiv-v1", [(OUT / "post10" / "reader_fix" / "attempts.jsonl", PE.READER_ENV), (OUT / "post10" / "equiv" / "attempts.jsonl", "QCOVER_JUDGE"),
                               (OUT / "post20" / "reader_fix" / "attempts.jsonl", PE.READER_ENV)])]
    L += ["## 费用", "", "| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"]
    total = 0.0
    for name, ps in parts:
        u = BD.usage([p for p in ps if Path(p[0]).exists()])
        if not u[0]:
            continue
        total += u[4]
        L.append("| %s | %d | %d | %.4f |" % (name, u[0], u[1], u[4]))
    total += EMBED_USD
    L += ["| 嵌入预计算（第 2 步，`step2_prep.md`） | 417 次请求 | 0 | %.4f |" % EMBED_USD, "| 合计 | | | %.4f |" % total, "",
          "出题 / refine / 判定：DeepSeek V4.1 Flash；阅读：Llama-3.1-8B-Instruct-Turbo；按 .env 价格，只计未命中缓存的调用；嵌入按 DeepInfra 标价 $0.010 / 1M token。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "full.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    pg.tick()
    pg.close()


def _equiv_right(jd):
    def right(row, q, rt):
        if not row or row.get(rt + "_em") is None:
            return None
        return row[rt + "_em"] == 1 or bool(jd.get((q, M.MA.answer(row, rt))))
    return right


# ---------------------------------------------------------------- orchestration
def _spawn(args, log):
    import ext_eval as X
    return subprocess.Popen([sys.executable, str(Path(__file__).resolve())] + args, cwd=REPO, env=X._env(),
                            stdout=open(log, "a", encoding="utf-8"), stderr=subprocess.STDOUT)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    patch()
    for st in ("gen", "refine_F", "refine_Q", "judge", "post", "report"):
        p = OUT / "progress" / (st + ".json")
        if not p.exists():
            (OUT / "progress").mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(dict(stage=st, seq=SEQ[st], status="pending", done=0, total=None)), encoding="utf-8")
    for kg, s, t in eval_jobs():
        p = OUT / "progress" / ("eval_%s_%s_%d.json" % (kg, s, t))
        if not p.exists():
            p.write_text(json.dumps(dict(stage="eval:%s:%s@%d" % (kg, s, t), seq=50, status="pending", done=0, total=None)), encoding="utf-8")
    merge_progress()
    for s in QSETS:
        questions_jsonl(s)
    procs = {}
    if not (q_rdir() / "summary.json").exists():
        procs["refine_Q"] = _spawn(["refine", KG], OUT / "refine_Q.log")
    procs["eval_original"] = _spawn(["eval", "original"], OUT / "eval_original.log")
    S = BF.setup()
    BF.stage_gen(S)
    merge_progress()
    if not (OUT / "runs" / GROUP / "summary.json").exists():
        procs["refine_F"] = _spawn(["refine", GROUP], OUT / "refine_F.log")
    rc = BF._wait(procs)
    if any(rc.values()):
        raise SystemExit("a stage failed: %s" % rc)
    stage_judge(S)
    merge_progress()
    stage_eval(eval_jobs((GROUP, KG)))
    stage_post()
    merge_progress()
    report()
    merge_progress()


def plan():
    patch()
    S = BF.setup()
    ga = BF.groups_and_anchors(S)
    lo = BR.region_loads(S["G"], S["regs"])
    print(dict(B_star=BF.B_STAR, regions=len(S["regs"]), with_load=int((lo > 0).sum()), regions_with_triples=len(S["tri"]),
               groups=len(ga), foci=sum(1 for x in ga if x[2] is not None)))


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "refine":
        stage_refine_f() if sys.argv[2] == GROUP else stage_refine_q()
    elif a == "eval":
        patch()
        stage_eval(eval_jobs((sys.argv[2],)) if len(sys.argv) > 2 else eval_jobs(), par=2 if len(sys.argv) > 2 else PAR)
    else:
        {"plan": plan, "run": run, "report": report, "post": stage_post}[a]()
