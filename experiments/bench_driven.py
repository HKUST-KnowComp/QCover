"""Bench-driven refine control: the 1000 benchmark questions (dev 500 + test 500) as DeepRefine queries, one
refine() each, against (F) batch-v1-direct and the original KG.

    PYTHONPATH=src:third_party python experiments/bench_driven.py plan     # offline: queries, checks
    PYTHONPATH=src:third_party python experiments/bench_driven.py run      # every stage, resumable
    python experiments/progress.py --dir runs/bench_driven                 # live progress

1. Queries: runs/refine/downstream/queries/bench_1000.jsonl (its order), the 1000 ids of bench_split's dev + test;
   original_chunk = the sample's own context (10 paragraphs [title, [sentences]], as DeepRefine's script and the
   October bench_1000 run). The October run itself is not reused: it executed every op (deletes, node replaces) and
   had no relation fix.
2. Refine (Q): step 2's refine_one unchanged (two_level.refine_one, design "bench", method deeprefine): from a copy
   of the original KG, cumulative in query order, insert only, relation fix with single_edge's old_fact rule
   (edit-v1 judge), DeepSeek V4.1 Flash, sample_idx 0. edit-v1 on 50 random KG changes (seed 2026) and on every
   change hitting one of the 122 dev recoverable missing facts (two_level.fact_hits).
3. Evaluation: dev / ext_1447 / test at topN 10 (step 3's protocol: five retrievers, HippoRAG empty-filter fallback,
   reader correction, equiv-v1) and topN 20 (SimpleGraph / ToG, EM / F1); original and (F) from batch_full.
   Two tables per topN: bench 1000 (dev + test; (Q) has seen these questions) and ext 1447.
Report: reports/batch/bench_driven.md. Numbers only.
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
import batch_full as BF  # noqa: E402
import progress as PG  # noqa: E402
import two_level as M  # noqa: E402

OUT = REPO / "runs" / "bench_driven"
REP = config.reports_dir() / "batch"
SRC = REPO / "runs" / "refine" / "downstream" / "queries" / "bench_1000.jsonl"
DESIGN, KG = "bench", "Q"
SEED = config.seed()
EDIT_SAMPLE = 50
KLAB = {"original": "original", "F": BF.KLAB["F"], KG: "(Q) bench 驱动逐条 refine（1000 题）"}
SEQ = {"refine": 1, "judge": 2, "post": 90, "report": 99}
PAR = 3


def _jsonl(p):
    return M._jsonl(p)


def rdir():
    return OUT / "runs" / M.run_name(DESIGN, "deeprefine")


def progress(stage, total, cost=None):
    return BF.Progress(stage, total, cost=cost, out=OUT, seq=SEQ.get(stage.split(":")[0], 50))


def merge_progress():
    PG.merged(OUT, PG.load(OUT))


# ---------------------------------------------------------------- 1. queries
def queries():
    """[dict(qid, question, original_chunk, answer, split)] in the October file's order (written once)."""
    p = OUT / ("questions_%s.jsonl" % DESIGN)
    if p.exists():
        return _jsonl(p)
    sp = {q: s for s, ids in M.bench_split().items() for q in ids}
    rows = [dict(qid=r["qid"].split("-", 1)[1], question=r["query"], original_chunk=r["original_chunk"], answer=r.get("answer"))
            for r in _jsonl(SRC)]
    for r in rows:
        r["split"] = sp[r["qid"]]
    assert len(rows) == len(sp) == len({r["qid"] for r in rows})
    M.TF._write_jsonl(p, rows)
    return rows


def plan():
    qs = queries()
    bench = {s["_id"]: s for s in M.MA.bench()}
    same_ctx = sum(1 for q in qs if [list(c) for c in bench[q["qid"]]["context"]] == [list(c) for c in q["original_chunk"]])
    same_q = sum(1 for q in qs if bench[q["qid"]]["question"] == q["question"])
    order = [s["_id"] for s in M.MA.bench()] == [q["qid"] for q in qs]
    n = Counter(len(q["original_chunk"]) for q in qs)
    print(dict(queries=len(qs), split=Counter(q["split"] for q in qs), context_equals_benchmark=same_ctx, question_equals_benchmark=same_q,
               benchmark_order=order, paragraphs=dict(sorted(n.items()))))


# ---------------------------------------------------------------- 2. refine, edit-v1
def stage_refine():
    """In its own process: step 2's refine_one with the run directory under OUT."""
    queries()
    M.S2 = OUT
    M.refine_one(DESIGN, "deeprefine", step=2)


def _refine_cost():
    return BF.cost_of([(rdir() / "llm_attempts.jsonl", "QCOVER_REFINE"), (rdir() / "attempts.jsonl", "QCOVER_JUDGE")])


def watch_refine(p, pg):
    while p.poll() is None:
        recs = _jsonl(rdir() / "queries.jsonl") if (rdir() / "queries.jsonl").exists() else []
        pg.done = len(recs)
        pg.failures = sum(1 for r in recs if r.get("error"))
        errs = [r["error"] for r in recs if r.get("error")]
        if errs:
            pg.last_error = str(errs[-1])[:200]
        if (rdir() / "llm_attempts.jsonl").exists():
            pg.retries = sum(1 for line in open(rdir() / "llm_attempts.jsonl", encoding="utf-8") if '"transport_attempt": 0' not in line)
        pg.write(force=True)
        merge_progress()
        time.sleep(30)
    return p.returncode


def changes():
    """two_level.effective_writes of (Q), the context entries as passage strings."""
    from qcover.refine.single_edge import passage_text
    return [(q, e, [passage_text(c) for c in chunk], qq) for q, e, chunk, qq in M.effective_writes(DESIGN, "deeprefine", OUT)]


def stage_judge():
    from qcover.generate.checks import norm
    from qcover.refine import edit_judge as E
    import text_grounded_generate as TG
    from qcover.io import data as qdata
    if (OUT / "edit_judge.jsonl").exists():
        return
    text = qdata.load_retrieval_data("2wiki")["text_dict"]
    dev = [f for f in M.facts() if f["split"] == "dev"]
    fq = {f["qid"]: f for f in dev}
    ws = changes()
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(ws), size=min(EDIT_SAMPLE, len(ws)), replace=False).tolist()) if ws else []
    name = M.run_name(DESIGN, "deeprefine")
    its = [dict(key="%s|%s|%d" % (name, ws[i][0], i), kind="sample", run=name, qid=ws[i][0], edit=ws[i][1], passages=ws[i][2],
                question=ws[i][3]) for i in pick]
    for q, tris in M.fact_hits(DESIGN, "deeprefine", norm, OUT, dev).items():
        for t in tris:
            its.append(dict(key="%s|hit|%s|%s" % (name, q, "|".join(t)), kind="hit", run=name, qid=q, edit="Insert the fact: (%s, %s, %s)" % t,
                            question=fq[q]["sentence"], passages=[text[t_] for t_ in fq[q]["passage_ids"] if t_ in text]))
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


# ---------------------------------------------------------------- 3. evaluation (batch_full's patched two_level_s3, Q added)
def patch_s3():
    S3 = BF.patch_s3()
    if getattr(S3, "_bench_driven_patched", False):
        return S3
    base, exp, fix, jud = S3.base_dir, S3.export_of, S3.fix_replies, S3.judged3

    def base_dir(kg, split):
        if kg == KG:
            b, t = S3.parse(split)
            return OUT / "eval" / ("topn%d" % t) / b / kg
        return base(kg, split)

    def fix_replies():
        out = fix()
        for st in ("post10", "post20"):
            p = OUT / st / "reader_fix" / "corrections.jsonl"
            if p.exists():
                out.update({(r["question"], r["generated"]): r["reply"] for r in _jsonl(p)})
        return out

    def judged3():
        out = jud()
        p = OUT / "post10" / "equiv" / "judgments.jsonl"
        if p.exists():
            out.update({(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(p) if r["equivalent"] is not None})
        return out
    new = S3.is_new
    S3.base_dir = base_dir
    S3.export_of = lambda kg: str(rdir() / "export") if kg == KG else exp(kg)
    S3.is_new = lambda kg, split: True if kg == KG else new(kg, split)
    S3.fix_replies = fix_replies
    S3.judged3 = judged3
    S3.KGS3 = ("original", "F", KG)
    S3._bench_driven_patched = True
    return S3


def eval_jobs():
    return [(KG, s) for s in BF.EVAL_SPLITS]


def stage_eval():
    """Every eval job of (Q) (at most PAR at once), progress from each job's results / attempts."""
    S3 = patch_s3()
    me = str(Path(__file__).resolve())
    pending = [j for j in eval_jobs() if not (S3.base_dir(*j) / "summary.json").exists()]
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
                BF._eval_progress(S3, j, pgs[j])
                pgs[j].close("done" if p.returncode == 0 else "failed")
        while pending and len(running) < PAR:
            j = pending.pop(0)
            out = S3.base_dir(*j)
            out.mkdir(parents=True, exist_ok=True)
            if j not in pgs:
                pgs[j] = progress("eval:%s:%s" % j, BF.eval_total(j[1]), cost=lambda o=out: BF.cost_of([(o / "attempts.jsonl", S3.PE.READER_ENV)]))
            running[j] = subprocess.Popen([sys.executable, me, "job", j[0], j[1]], cwd=REPO, env=S3.X._env(),
                                          stdout=open(out / "job.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT)
        for j in running:
            BF._eval_progress(S3, j, pgs[j])
        merge_progress()
        time.sleep(30)


def run_job(kg, split):
    patch_s3().run_job("eval", kg, split)


def stage_post():
    S3 = patch_s3()
    pg = progress("post", 2, cost=lambda: BF.cost_of([(OUT / "post10" / "reader_fix" / "attempts.jsonl", S3.PE.READER_ENV),
                                                       (OUT / "post10" / "equiv" / "attempts.jsonl", "QCOVER_JUDGE"),
                                                       (OUT / "post20" / "reader_fix" / "attempts.jsonl", S3.PE.READER_ENV)]))
    S3.post3(splits=("dev", "ext", "test"), store=OUT / "post10", equiv=True)
    pg.tick()
    S3.post3(splits=("dev@20", "ext@20", "test@20"), store=OUT / "post20", equiv=False)
    pg.tick()
    pg.close()


# ---------------------------------------------------------------- report
def table(res, rts, right, rng, ids_of):
    import two_level_s3 as S3
    from qcover.refine import guard_eval as G
    base = res["original"]
    L = ["| 检索器 | KG | 题数 | F1 | EM | ΔF1 [95% 区间] | p | F1 变好 / 变差 | ΔEM [95% 区间] | 变对 / 变错（净） |", "|---|---|---|---|---|---|---|---|---|---|"]
    for rt in rts:
        b0 = {q: base[q] for q in ids_of(base)}
        f0 = G.flips(b0, b0, rt)
        L.append("| %s | original | %d | %.2f | %.2f | | | | | |" % (S3.PE.LABEL[rt], sum(1 for r in b0.values() if r.get(rt + "_f1") is not None),
                                                                 100 * f0["f1"], 100 * f0["em"]))
        for kg in ("F", KG):
            if kg not in res:
                L.append("| %s | %s | 未完成 | | | | | | | |" % (S3.PE.LABEL[rt], KLAB[kg]))
                continue
            ids = [q for q in ids_of(base) if base[q].get(rt + "_f1") is not None and res[kg].get(q, {}).get(rt + "_f1") is not None]
            L.append(S3._sig_line(rt, kg, KLAB[kg], b0, res[kg], ids, right, rng))
    return L


def usage(parts):
    """parts [(attempts path, price prefix)] -> (calls, cached, uncached input tokens, uncached output tokens, $)."""
    from qcover.refine.rag_eval import attempt_totals
    t = Counter()
    for p, _pr in parts:
        t.update(attempt_totals(p))
    return t["calls"], t["cached"], t["prompt_tokens"], t["completion_tokens"], BF.cost_of(parts)


def gold_regions(S):
    """B* regions holding a triple extracted (TripleSources) from a gold passage (supporting_facts title) of the 1000
    benchmark questions -> (region set, gold titles, titles without a corpus passage)."""
    from qcover.refine.passages import TripleSources
    text = S["data"]["text_dict"]
    tnorm = lambda t: " ".join(str(t).replace(",", " ").lower().split())  # noqa: E731 -- corpus titles drop commas
    by_title = {}
    for k, v in text.items():
        by_title.setdefault(tnorm(str(v).split(":", 1)[0]), k)
    ids = set(M.bench_split()["dev"]) | set(M.bench_split()["test"])
    titles = sorted({t for q in M.MA.bench() if q["_id"] in ids for t, _i in q["supporting_facts"]})
    keys, missing = set(), 0
    for t in titles:
        k = by_title.get(tnorm(t))
        if k is None:
            k = next((k for k, v in text.items() if tnorm(str(v)).startswith(tnorm(t) + ":")), None)
        if k is None:
            missing += 1
        else:
            keys.add(k)
    src = TripleSources(S["data"]).sources
    reg = {e: r for r, es in S["tri"].items() for e in es}
    return {reg[e] for e in reg if keys & set(src[e])}, titles, missing


def spread(S, run_dir, gold):
    """Ablation_coverage's counting over the B* regions: every KG change (added edge, relation-changed edge) counts in
    the regions of its ends (both when they differ); ends in no region (hubs, nodes refine created) are skipped."""
    from qcover.refine import guard_eval as G
    nreg = {nid: int(S["lab"][i]) for nid, i in S["pos"].items() if S["lab"][i] >= 0}
    ch = G.load_changes(run_dir)
    per, apart, n, inside = Counter(), 0, 0, 0
    for c in ch["added_edges"] + ch["relation_changed"]:
        n += 1
        rs = {nreg[k] for k in (c["head_key"], c["tail_key"]) if k in nreg}
        if not rs:
            apart += 1
        inside += bool(rs & gold)
        for r in rs:
            per[r] += 1
    weight = {r: len(S["tri"].get(r, [])) for r in range(len(S["regs"]))}
    import two_level_ablation as AB
    _x, _y, gini = AB.lorenz(per, weight)
    counts = sorted(per.values(), reverse=True)
    top = int(np.ceil(0.1 * len(weight)))
    return dict(n=n, apart=apart, counted=sum(per.values()), reached=len(per), regions=len(weight),
                with_tri=sum(1 for w in weight.values() if w), reached_tri=sum(1 for r in per if weight[r]), gini=gini,
                top=top, top10=sum(counts[:top]) / max(sum(per.values()), 1), inside=inside, in_gold=sum(per[r] for r in per if r in gold))


def spread_section():
    S = BF.setup()
    gold, titles, missing = gold_regions(S)
    weight = {r: len(S["tri"].get(r, [])) for r in range(len(S["regs"]))}
    sp = {"F": spread(S, BF.OUT / "runs" / "F", gold), KG: spread(S, rdir(), gold)}
    a = sp[KG]
    L = ["## 5. 改动的区域分布（B* = %d 区域，离线统计）" % BF.B_STAR, "",
         "改动 = refine 前后 KG 的净差（`changes/`）：新增边与关系变更的边（一条边多次关系修正只计一次）。每条改动计入其端点所在的 B* 区域"
         "（两端在不同区域时两个区域各计一次）；端点不在任何区域（中枢节点、refine 新建的节点）时按另一端计；两端都不在区域的单列。"
         "Gini 按区域三元组数（区域内三元组 + 中枢三元组，即 batch_full 的 `tri`）加权，只含有三元组的区域（同 `ablation_coverage.md` 的定义）；"
         "前 10%% 区域 = 计入改动最多的 %d 个（总 %d 个区域的 10%%，向上取整）。" % (a["top"], a["regions"]), "",
         "金标区域 = 含有 bench 1000 题 supporting_facts 段落所抽出三元组（TripleSources）的区域：%d 个金标标题（%d 个找不到语料段落），"
         "%d 个区域，占有三元组区域的 %.1f%%、占三元组（按区域加权）的 %.1f%%。落在金标区域 = 改动至少有一端所在区域是金标区域。" % (
             len(titles), missing, len(gold), 100 * len(gold) / a["with_tri"],
             100 * sum(weight[r] for r in gold) / sum(weight.values())), "",
         "| KG | 改动（新增边 + 关系变更） | 计入区域的次数 | 两端都不在区域 | 区域触达（/ %d） | 有三元组区域触达（/ %d） | 触达率（有三元组） | 加权 Gini | "
         "前 10%% 区域改动占比 | 落在金标区域的改动 | 计入金标区域的次数占比 |" % (a["regions"], a["with_tri"]),
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in ("F", KG):
        x = sp[k]
        L.append("| %s | %d | %d | %d | %d | %d | %.1f%% | %.3f | %.1f%% | %d（%.1f%%） | %.1f%% |" % (
            KLAB[k], x["n"], x["counted"], x["apart"], x["reached"], x["reached_tri"], 100 * x["reached_tri"] / x["with_tri"], x["gini"],
            100 * x["top10"], x["inside"], 100 * x["inside"] / max(x["n"] - x["apart"], 1), 100 * x["in_gold"] / max(x["counted"], 1)))
    L += ["", "落在金标区域的改动的百分比以计入区域的改动（改动 − 两端都不在区域）为分母。", ""]
    return L


def report():
    S3 = patch_s3()
    import two_level_s4 as S4
    from qcover.refine import guard_eval as G
    pg = progress("report", 1)
    qs = queries()
    rd = rdir()
    recs = _jsonl(rd / "queries.jsonl")
    ej = _jsonl(OUT / "edit_judge.jsonl") if (OUT / "edit_judge.jsonl").exists() else []
    dev = [f for f in M.facts() if f["split"] == "dev"]
    trig = sum(1 for r in recs if r["judgements"] and not r["judgements"][0])
    ins = sum(1 for r in recs for w in r["writes"] if w["op"] == "insert_edge" and w.get("outcome") == "added")
    notes = M.relation_notes(rd)
    modes = Counter(u["mode"] for n in notes for u in n["relation_updates"])
    drops = Counter(x["op"] for n in notes for x in n["dropped"])
    sv = Counter(r["verdict"] for r in ej if r["kind"] == "sample")
    hits = [r for r in ej if r["kind"] == "hit"]
    ch = G.load_changes(rd)
    L = ["# bench 驱动 refine 对照", "",
         "代码：`experiments/bench_driven.py`（step2 的 `two_level.refine_one` 原样调用）；结果在 `runs/bench_driven/`（git 忽略）。只列数字，不作结论。", "",
         "## 1. 设置", "",
         "- query：bench 1000 题（`bench_split` 的 dev 500 + test 500），顺序同 `runs/refine/downstream/queries/bench_1000.jsonl`（benchmark 文件顺序），每题一次 refine()。",
         "- original_chunk：题目自带的 10 段 context（[标题, 句子列表]，与 DeepRefine 原脚本及 10 月的 bench_1000 一致）；关系修正判定的段落为「标题: 句子」。",
         "- refine：与 step2 相同（DeepSeek V4.1 Flash；从 original KG 副本出发，按顺序累积写入；只接受插入，开启关系修正，单边限制 old_fact 规则；sample_idx 0）。",
         "- 未复用 10 月的 `runs/refine/downstream/bench_1000`：该次执行全部操作（删除边、替换节点），无关系修正规则，与 step2 设置不同。",
         "- 编辑精度 = edit-v1 在全部 KG 改动（新增边与关系修正）中随机 %d 条（种子 %d）；命中 = 改动中有一条边两端对应 dev 可恢复缺失事实（%d 个）的两端，"
         "且 edit-v1 对照该事实出处判为 correct（`two_level.fact_hits`）。" % (EDIT_SAMPLE, SEED, len(dev)), "",
         "## 2. refine", "",
         "| KG | 题数 | 触发 | 新增边 | 关系修正：替换 / 合并 | 丢弃的删除 / 替换节点 | 编辑精度：正确 / 错误 / 无法判断 | 命中：写入 / 写入且正确（共 %d） | 导出 KG 新增边 / 关系变更 |" % len(dev),
         "|---|---|---|---|---|---|---|---|---|",
         "| %s | %d | %d | %d | %d / %d | %d / %d | %d / %d / %d | %d / %d | %d / %d |" % (
             KLAB[KG], len(recs), trig, ins, modes["replace"], modes["merge"], drops["delete_edge"], drops["replace_node"], sv["correct"],
             sv["incorrect"], sv["unknown"], len({r["qid"] for r in hits}), len({r["qid"] for r in hits if r["verdict"] == "correct"}),
             len(ch["added_edges"]), len(ch["relation_changed"])), "",
         "触发 = 原版流程第一步判为答不出。(F) 的 refine 指标见 `full.md` 第 2 节。", ""]
    # budget
    rq = usage([(rd / "llm_attempts.jsonl", "QCOVER_REFINE")])
    rj = usage([(rd / "attempts.jsonl", "QCOVER_JUDGE")])
    fd = BF.OUT / "runs" / "F"
    frecs = _jsonl(fd / "queries.jsonl")
    fq = usage([(fd / "llm_attempts.jsonl", "QCOVER_REFINE")])
    fj = usage([(fd / "attempts.jsonl", "QCOVER_JUDGE")])
    fg = usage([(BF.OUT / "gen" / "attempts.jsonl", "QCOVER_JUDGE")])
    n_gen = len(_jsonl(BF.OUT / "generations.jsonl"))
    row = "| %s | %s | %s | %s | %d（来自缓存 %d） | %.2fM / %.2fM | %.4f |"
    L += ["## 3. 预算统计", "",
          "调用 = 请求次数（含来自缓存）；token 与费用只计未命中缓存的调用（按 .env 价格）。refine 次数：(Q) 为 refine() 次数，(F) 为批数。", "",
          "| KG | 项 | refine 次数 | 处理的 query 数 | LLM 调用 | 输入 / 输出 token | 费用 $ |", "|---|---|---|---|---|---|---|",
          row % ((KLAB[KG], "refine（DeepRefine 流程）", len(recs), len(recs)) + rq[:2] + (rq[2] / 1e6, rq[3] / 1e6, rq[4])),
          row % ((KLAB[KG], "关系修正判定（edit-v1）", "", "") + rj[:2] + (rj[2] / 1e6, rj[3] / 1e6, rj[4])),
          "| %s | 合计 | %d | %d | %d（来自缓存 %d） | %.2fM / %.2fM | %.4f |" % (
              KLAB[KG], len(recs), len(recs), rq[0] + rj[0], rq[1] + rj[1], (rq[2] + rj[2]) / 1e6, (rq[3] + rj[3]) / 1e6, rq[4] + rj[4]),
          row % ((KLAB["F"], "出题（single-v3，%d 个焦点）" % n_gen, "", sum(len(r["batch_qids"]) for r in frecs)) + fg[:2] +
                 (fg[2] / 1e6, fg[3] / 1e6, fg[4])),
          row % ((KLAB["F"], "refine（batch-v1-direct）", len(frecs), sum(len(r["batch_qids"]) for r in frecs)) + fq[:2] +
                 (fq[2] / 1e6, fq[3] / 1e6, fq[4])),
          row % ((KLAB["F"], "关系修正判定（edit-v1）", "", "") + fj[:2] + (fj[2] / 1e6, fj[3] / 1e6, fj[4])),
          "| %s | 合计（含出题） | %d | %d | %d（来自缓存 %d） | %.2fM / %.2fM | %.4f |" % (
              KLAB["F"], len(frecs), sum(len(r["batch_qids"]) for r in frecs), fg[0] + fq[0] + fj[0], fg[1] + fq[1] + fj[1],
              (fg[2] + fq[2] + fj[2]) / 1e6, (fg[3] + fq[3] + fj[3]) / 1e6, fg[4] + fq[4] + fj[4]), ""]
    # evaluation
    sp20 = tuple("%s@20" % s for s in ("dev", "ext", "test"))
    res_c, _n = S3.corrected3(("dev", "ext", "test") + sp20)
    ext_ids = {q["_id"] for q in S3.X.questions()}
    bench_ids = set(M.bench_split()["dev"]) | set(M.bench_split()["test"])
    sec = 0
    for t, splits, rts, right, title in ((10, ("dev", "ext", "test"), S3.PE.RETRIEVERS, S4.equiv_right(), "topN = 10，step3 协议"),
                                         (20, sp20, S3.TOPN_RETRIEVERS, S4.em_right, "topN = 20，SimpleGraph / ToG，只报 EM / F1（变对 / 变错按 EM）")):
        res = {}
        for kg in ("original", "F", KG):
            if all((kg, s) in res_c for s in splits):
                d = {}
                for s in splits:
                    d.update(res_c[(kg, s)])
                res[kg] = d
        for name, ids, note in (("bench 1000（dev 500 + test 500）", bench_ids, "**(Q) 在 bench 1000 上见过评测题**（这 1000 题即其 refine 的 query）。"),
                                ("ext 1447", ext_ids, "(Q) 未见过这些题。")):
            rng = np.random.default_rng(SEED)
            sec += 1
            L += ["## 4.%d 下游评测：%s，%s" % (sec, name, title), "",
                  "ΔF1 / ΔEM 相对 original，配对 bootstrap 10000 次，种子 %d；p 为 F1 符号检验。%s" % (SEED, note), ""]
            if "original" in res:
                L += table(res, rts, right, rng, lambda rows, ids=ids: sorted(q for q in rows if q in ids))
            L.append("")
    L += spread_section()
    # cost
    parts = [("refine (Q)（含关系修正判定）", [(rd / "llm_attempts.jsonl", "QCOVER_REFINE"), (rd / "attempts.jsonl", "QCOVER_JUDGE")]),
             ("edit-v1", [(OUT / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")])] + \
        [("评测 (Q) / %s" % s, [(S3.base_dir(KG, s) / "attempts.jsonl", S3.PE.READER_ENV)]) for _kg, s in eval_jobs()] + \
        [("阅读修正与 equiv-v1", [(OUT / "post10" / "reader_fix" / "attempts.jsonl", S3.PE.READER_ENV), (OUT / "post10" / "equiv" / "attempts.jsonl", "QCOVER_JUDGE"),
                               (OUT / "post20" / "reader_fix" / "attempts.jsonl", S3.PE.READER_ENV)])]
    L += ["## 费用（本次新增；original 与 (F) 的评测复用 batch_full）", "", "| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"]
    tot = 0.0
    for name, ps in parts:
        u = usage([p for p in ps if Path(p[0]).exists()])
        if not u[0]:
            continue
        tot += u[4]
        L.append("| %s | %d | %d | %.4f |" % (name, u[0], u[1], u[4]))
    L += ["| 合计 | | | %.4f |" % tot, "", "refine / 判定：DeepSeek V4.1 Flash；阅读：Llama-3.1-8B-Instruct-Turbo；按 .env 价格，只计未命中缓存的调用。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "bench_driven.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    pg.tick()
    pg.close()


# ---------------------------------------------------------------- orchestration
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "progress").mkdir(parents=True, exist_ok=True)
    for st in ("refine", "judge", "post", "report"):
        p = OUT / "progress" / (st + ".json")
        if not p.exists():
            p.write_text(json.dumps(dict(stage=st, seq=SEQ[st], status="pending", done=0, total=None)), encoding="utf-8")
    for kg, s in eval_jobs():
        p = OUT / "progress" / ("eval_%s_%s.json" % (kg, s.replace("@", "_")))
        if not p.exists():
            p.write_text(json.dumps(dict(stage="eval:%s:%s" % (kg, s), seq=50, status="pending", done=0, total=None)), encoding="utf-8")
    merge_progress()
    qs = queries()
    if not (rdir() / "summary.json").exists():
        pg = progress("refine", len(qs), cost=_refine_cost)
        p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "refine"], cwd=REPO, env=M.OQ._env(),
                             stdout=open(OUT / "refine.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT)
        rc = watch_refine(p, pg)
        pg.done = len(_jsonl(rdir() / "queries.jsonl"))
        pg.close("done" if rc == 0 else "failed")
        if rc:
            raise SystemExit("refine failed: rc %d" % rc)
    stage_judge()
    merge_progress()
    stage_eval()
    stage_post()
    merge_progress()
    report()
    merge_progress()


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "job":
        run_job(sys.argv[2], sys.argv[3])
    else:
        {"plan": plan, "run": run, "refine": stage_refine, "judge": stage_judge, "eval": stage_eval, "post": stage_post, "report": report}[a]()
