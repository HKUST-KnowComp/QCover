"""Two-level partition, step 4: the test 500, topN sensitivity, crowding baseline.

    PYTHONPATH=src:third_party python experiments/two_level_s4.py crowd_base   # offline (call cache only)
    PYTHONPATH=src:third_party python experiments/two_level_s4.py test         # test 500: original (HippoRAG
                                                                               # reruns), (b) (c) (d); report
    PYTHONPATH=src:third_party python experiments/two_level_s4.py topn         # SimpleGraph / ToG, topN 20 / 30

The method and the test protocol are fixed in reports/two_level/prereg.md (committed before any test
evaluation). Helpers (results, reader correction, equiv-v1, HippoRAG fallback) are two_level_s3's.
Reports: reports/two_level/step4_test.md, step4_topn.md, step4_crowd.md. Numbers only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import refine_downstream_paper_eval as PE  # noqa: E402
import two_level as M  # noqa: E402
import two_level_s3 as S3  # noqa: E402

OUT = S3.OUT4
REP = M.REP
KGS = ("original", "b", "c", "d", "r")
TOPNS = (20, 30)
PAR = 3
RETRIES = 2
LAB = dict(original="original", **{k: M.S2_LABEL[k] for k in M.S2_DESIGNS})


def _jsonl(p):
    return M._jsonl(p)


# ---------------------------------------------------------------- jobs
def test_jobs():
    return [("fix", "original", "test")] + [("eval", kg, "test") for kg in KGS[1:]]


def topn_jobs():
    return [("eval", kg, "%s@%d" % (s, t)) for t in TOPNS for s in ("dev", "ext", "test") for kg in KGS]


def job_done(j):
    return S3.job_done(*j)


def run_jobs(jobs, tag):
    """At most PAR jobs at once, each its own process (resumable; a failure is retried RETRIES times)."""
    import subprocess
    OUT.mkdir(parents=True, exist_ok=True)
    me = str(Path(__file__).resolve())
    logf = open(OUT / ("run_%s.log" % tag), "a", encoding="utf-8")
    t0, lines = time.time(), []

    def note(**kw):
        s = json.dumps(dict(time=time.strftime("%m-%d %H:%M:%S"), hours=round((time.time() - t0) / 3600, 2), **kw), ensure_ascii=False)
        logf.write(s + "\n")
        logf.flush()
        lines.append(s)
    pending = [j for j in jobs if not job_done(j)]
    running, tries, state = {}, Counter(), {}
    while pending or running:
        for j, p in list(running.items()):
            if p.poll() is None:
                continue
            del running[j]
            note(job="/".join(j), rc=p.returncode)
            if p.returncode != 0 and tries[j] < RETRIES:
                tries[j] += 1
                pending.insert(0, j)
            state[j] = "完成" if p.returncode == 0 else "失败（rc %d）" % p.returncode
        while pending and len(running) < PAR:
            j = pending.pop(0)
            running[j] = subprocess.Popen([sys.executable, me, "job", "--kind", j[0], "--kg", j[1], "--split", j[2]], cwd=REPO,
                                          env=S3.X._env(), stdout=open(OUT / ("job_%s_%s_%s.log" % (j[0], j[1], j[2].replace("@", "_"))),
                                                                       "a", encoding="utf-8"), stderr=subprocess.STDOUT)
            state[j] = "运行中"
            note(job="/".join(j), start=True, attempt=tries[j] + 1)
        progress(jobs, state, lines, tag)
        time.sleep(30)
    progress(jobs, state, lines, tag)


def progress(jobs, state, lines, tag):
    from datetime import datetime
    L = ["# step 4 进度：%s（%s）" % (tag, datetime.now().strftime("%Y-%m-%d %H:%M:%S")), "",
         "| 任务 | KG | 题集 | 状态 | 已完成题数 |", "|---|---|---|---|---|"]
    for j in jobs:
        out = S3.fix_dir(j[1], j[2]) if j[0] == "fix" else S3.base_dir(j[1], j[2])
        n = sum(1 for _ in open(out / "results.jsonl", encoding="utf-8")) if (out / "results.jsonl").exists() else 0
        L.append("| %s | %s | %s | %s | %d |" % (j[0], j[1], j[2], "完成" if job_done(j) else state.get(j, "等待"), n))
    L += ["", "日志：`run_%s.log`" % tag] + ["- " + x for x in lines[-8:]]
    (OUT / ("progress_%s.md" % tag)).write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- tables
HEAD = ["| 检索器 | KG | 题数 | F1 | EM | ΔF1 [95% 区间] | p | F1 变好 / 变差 | ΔEM [95% 区间] | 变对 / 变错（净） |",
        "|---|---|---|---|---|---|---|---|---|---|"]


def table(res, rts, right, rng, rng_r=None):
    """step3's format: per retriever, original then each KG against it (questions both scored). (r)'s rows draw
    their bootstrap from rng_r, so the other rows are as they were before (r) was evaluated."""
    rng_r = rng_r if rng_r is not None else np.random.default_rng(config.seed())
    from qcover.refine import guard_eval as G
    base, L = res["original"], list(HEAD)
    for rt in rts:
        f0 = G.flips(base, base, rt)
        L.append("| %s | original | %d | %.2f | %.2f | | | | | |" % (PE.LABEL[rt], sum(1 for r in base.values() if r.get(rt + "_f1") is not None),
                                                                 100 * f0["f1"], 100 * f0["em"]))
        for kg in KGS[1:]:
            if kg not in res:
                if kg != "r":                       # (r) is evaluated at topN 10 and 20 only
                    L.append("| %s | %s | 未完成 | | | | | | | |" % (PE.LABEL[rt], LAB[kg]))
                continue
            ids = [q for q in base if base[q].get(rt + "_f1") is not None and res[kg].get(q, {}).get(rt + "_f1") is not None]
            L.append(S3._sig_line(rt, kg, LAB[kg], base, res[kg], ids, right, rng_r if kg == "r" else rng))
    return L


def em_right(row, q, rt):
    if not row or row.get(rt + "_em") is None:
        return None
    return row[rt + "_em"] == 1


def equiv_right():
    jd = S3.judged3()

    def right(row, q, rt):
        if not row or row.get(rt + "_em") is None:
            return None
        return row[rt + "_em"] == 1 or bool(jd.get((q, M.MA.answer(row, rt))))
    return right


def costs(parts):
    from qcover.refine.rag_eval import attempt_totals
    L = ["| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"]
    tot = 0.0
    for name, paths, a, b in parts:
        t = Counter()
        for p in paths:
            if p.exists():
                t.update(attempt_totals(p))
        if not t["calls"]:
            continue
        c = (t["prompt_tokens"] * a + t["completion_tokens"] * b) / 1e6
        tot += c
        L.append("| %s | %d | %d | %.4f |" % (name, t["calls"], t["cached"], c))
    return L + ["| 合计 | | | %.4f |" % tot]


# ---------------------------------------------------------------- 2. test 500
def run_test():
    run_jobs(test_jobs(), "test")
    S3.post3(splits=("test",), store=OUT)
    report_test()


def report_test():
    from qcover.refine import guard_eval as G
    res_c, counts = S3.corrected3(("dev", "ext", "test"))
    right = equiv_right()
    rng = np.random.default_rng(config.seed())
    rng_r = np.random.default_rng(config.seed())
    L = ["# 两层划分：第 4 步，test 500", "",
         "代码：`experiments/two_level_s4.py test`（辅助函数在 `two_level_s3.py`）；结果在 `runs/refine/two_level/step4/`（git 忽略）。"
         "方法与协议在评测前写入并提交于 `reports/two_level/prereg.md`（第 6 节）。只列数字，不作结论。", "",
         "协议同第 3 步：paper_eval 五检索器、topN = 10、Llama-3.1-8B-Instruct-Turbo、PYTHONHASHSEED=0、HippoRAG 空过滤回退、阅读修正协议、"
         "equiv-v1（变对 / 变错）。ΔF1 / ΔEM 为相对 original 的百分点，95%% 区间为逐题配对 bootstrap 10000 次（种子 %d），p 为 F1 符号检验。"
         "original 的 test 结果来自 `eval_paper_seed0`（基准 1000 题的那次评测），其 HippoRAG 缺分题按预注册第 4 节补分；(b)(c)(d) 本步首次评测 test。" % config.seed(),
         "", "| KG | 题数 | HippoRAG 回退触发 | 有 HippoRAG 分数 |", "|---|---|---|---|"]
    for kg in KGS:
        rows = res_c.get((kg, "test"))
        if not rows:
            L.append("| %s | 未完成 | | |" % LAB[kg])
            continue
        src = S3.fix_dir(kg, "test") if kg == "original" else S3.base_dir(kg, "test")
        fb = sum(1 for r in G.read_results(src / "results.jsonl").values() if r.get(S3.HR + "_fallback")) \
            if (src / "results.jsonl").exists() else 0
        L.append("| %s | %d | %d | %d |" % (LAB[kg], len(rows), fb, sum(1 for r in rows.values() if r.get(S3.HR + "_f1") is not None)))
    L.append("")
    if all((kg, "test") in res_c for kg in ("original", "b", "c")):
        base = res_c[("original", "test")]
        L += ["## 预注册假设（prereg.md 第 2、6.3 节；判定：test 500 上 ΔF1 的 95% 区间下界 > 0 记为支持）", "",
              "| 假设 | 检索器 | KG | 题数 | ΔF1 [95% 区间] | p | 区间下界 > 0 |", "|---|---|---|---|---|---|---|"]
        for h, rt, kg in (("H1（主）", S3.HR, "b"), ("H2（主）", S3.HR, "c"), ("H3（次）", "TogV3Retriever", "b"), ("H4（次）", "TogV3Retriever", "c")):
            new = res_c[(kg, "test")]
            ids = [q for q in base if base[q].get(rt + "_f1") is not None and new.get(q, {}).get(rt + "_f1") is not None]
            s = M.A.paired_stats([(new[q][rt + "_f1"] - base[q][rt + "_f1"]) * 100 for q in ids], np.random.default_rng(config.seed()))
            L.append("| %s | %s | %s | %d | %+.2f [%+.2f, %+.2f] | %.3g | %s |" % (h, PE.LABEL[rt], LAB[kg], s["n"], s["mean"], s["lo"], s["hi"],
                                                                            s["p_sign"], "是" if s["lo"] > 0 else "否"))
        L += ["", "每个假设单独用种子 %d 重新抽 bootstrap，所以区间可能与下表同一格略有差异（下表的各格共用一个随机数流）。" % config.seed(), ""]
    for title, splits in (("test 500", ("test",)), ("合并（dev 500 + ext_1447 + test 500）", ("dev", "ext", "test")),
                          ("bench 1000（dev 500 + test 500）", ("dev", "test")), ("ext_1447 + test 500（不含 dev）", ("ext", "test"))):
        res = {}
        for kg in KGS:
            if all((kg, s) in res_c for s in splits):
                d = {}
                for s in splits:
                    d.update(res_c[(kg, s)])
                res[kg] = d
        if "original" not in res:
            continue
        L += ["## %s（%d 题）" % (title, len(res["original"])), ""] + table(res, PE.RETRIEVERS, right, rng, rng_r) + [""]
    L.append("阅读修正改动的输出数（test）：" + "；".join("%s %d" % (LAB[k], sum(v for x, v in c.items() if x != "missing"))
                                                for (k, s), c in sorted(counts.items()) if s == "test"))
    rin, rout = S3.TG_price(PE.READER_ENV)
    jin, jout = S3.TG_price("QCOVER_JUDGE")
    parts = [("HippoRAG 补分 original / test", [S3.fix_dir("original", "test") / "attempts.jsonl"], rin, rout)] + \
        [("评测 %s / test" % LAB[kg], [S3.base_dir(kg, "test") / "attempts.jsonl"], rin, rout) for kg in KGS[1:]] + \
        [("阅读修正（finalize-v1）", [OUT / "reader_fix" / "attempts.jsonl"], rin, rout), ("equiv-v1", [OUT / "equiv" / "attempts.jsonl"], jin, jout)]
    L += ["", "## 费用", ""] + costs(parts) + ["", "阅读：Llama-3.1-8B-Instruct-Turbo；判定：DeepSeek V4.1 Flash；按 .env 价格，只计未命中缓存的调用。", ""]
    (REP / "step4_test.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---------------------------------------------------------------- 3. topN
R_JOBS = [("eval", "r", s) for s in ("dev", "ext", "test")] + [("eval", "r", "%s@20" % s) for s in ("dev", "ext", "test")]


def run_r():
    """(r) downstream: topN 10 (step 3's protocol) and topN 20 (SimpleGraph, ToG) on dev + ext + test; then the reader
    correction / equiv-v1 for its outputs, step 3's crowding (with (r)), and the step 3 / step 4 reports again."""
    run_jobs(R_JOBS, "r")
    S3.post3(splits=("dev", "ext"), store=S3.OUT)
    S3.post3(splits=("test",), store=OUT)
    S3.post3(splits=tuple("%s@20" % s for s in ("dev", "ext", "test")), store=OUT / "topn_post", equiv=False)
    S3.crowd()
    S3.report3()
    report_test()
    report_topn()


def run_topn():
    run_jobs(topn_jobs(), "topn")
    S3.post3(splits=tuple("%s@%d" % (s, t) for t in TOPNS for s in ("dev", "ext", "test")), store=OUT / "topn_post", equiv=False)
    report_topn()


def report_topn():
    rng = np.random.default_rng(config.seed())
    rng_r = np.random.default_rng(config.seed())
    sp = {t: tuple("%s@%d" % (s, t) for s in ("dev", "ext", "test")) for t in TOPNS}
    res_c, _counts = S3.corrected3(("dev", "ext", "test") + sp[20] + sp[30])
    L = ["# 两层划分：第 4 步，topN 敏感性", "",
         "SimpleGraph、ToG；topN ∈ {10（主结果）, 20, 30}；KG = original、(b)、(c)、(d)；题集 dev 500 + ext_1447 + test 500（2447 题，test 部分在预注册更新提交之后运行）。"
         "阅读修正协议；只报 EM / F1，变对 / 变错按 EM 计（不做 equiv-v1）。ΔF1 / ΔEM 相对同一 topN 的 original，配对 bootstrap 10000 次（种子 %d）。只列数字，不作结论。" % config.seed(), "",
         "2026-10-30 重算：此前版本的 topN 20 / 30 未读入 `step4/topn_post/reader_fix` 的阅读修正（`two_level_s3.fix_replies` 漏了该路径），"
         "即未修正的分数；本版已补入，topN 10 不变。", ""]
    for t in (10,) + TOPNS:
        splits = ("dev", "ext", "test") if t == 10 else sp[t]
        res = {}
        for kg in KGS:
            if all((kg, s) in res_c for s in splits):
                d = {}
                for s in splits:
                    d.update(res_c[(kg, s)])
                res[kg] = d
        if "original" not in res:
            L += ["## topN = %d" % t, "", "未完成。", ""]
            continue
        L += ["## topN = %d（%d 题）" % (t, len(res["original"])), ""] + table(res, S3.TOPN_RETRIEVERS, em_right, rng, rng_r) + [""]
    rin, rout = S3.TG_price(PE.READER_ENV)
    parts = [("评测 %s / %s" % (LAB[kg], s), [S3.base_dir(kg, s) / "attempts.jsonl"], rin, rout) for t in TOPNS for s in sp[t] for kg in KGS] + \
        [("阅读修正（finalize-v1）", [OUT / "topn_post" / "reader_fix" / "attempts.jsonl"], rin, rout)]
    L += ["## 费用", ""] + costs(parts) + [""]
    (REP / "step4_topn.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---------------------------------------------------------------- 4. crowding baseline
CATS = (("变对（EM 0 → 1）", 0, 1), ("答对 → 答对（EM 1 → 1）", 1, 1), ("答错 → 答错（EM 0 → 0）", 0, 0), ("变错（EM 1 → 0）", 1, 0))


def crowd_base():
    """Offline: step 3's crowding definition on the dev questions of every EM transition, SimpleGraph and
    ToG; for each, whether a pushed-out item contains the gold answer string (normalized)."""
    from qcover.generate.checks import norm
    res_c, _n = S3.corrected3(("dev",))
    qs = S3.questions3()
    base = res_c[("original", "dev")]
    rows = []
    for kg in KGS[1:]:
        new = res_c[(kg, "dev")]
        chg = S3.change_keys(kg)
        for rt in S3.TOPN_RETRIEVERS:
            for q in base:
                a, b = base[q].get(rt + "_em"), new.get(q, {}).get(rt + "_em")
                if a is None or b is None:
                    continue
                p, e, ec = S3.displaced(base[q].get(rt + "_passages") or [], new[q].get(rt + "_passages") or [], chg[rt])
                g = norm(qs[q]["answer"])
                rows.append(dict(kg=kg, rt=rt, qid=q, em0=a, em1=b, pushed=len(p), entered=len(e), entered_changed=len(ec),
                                 gold_pushed=bool(g) and any(g in norm(x) for x in p),
                                 gold_kept=bool(g) and any(g in norm(x) for x in (new[q].get(rt + "_passages") or []))))
    S3.TF._write_jsonl(OUT / "crowd_base.jsonl", rows)
    L = ["# 两层划分：第 4 步，挤占基线（dev，离线）", "",
         "定义同第 3 步：挤出 = original 的 top-N 中有、refine 后没有；改动进入 = 新进入 top-N 的项中有该 KG 的新增边或关系修正边；挤占 = 两者同时出现。"
         "对象：交给阅读模型的三元组（topN = 10）；EM 为阅读修正协议下的 EM。金标答案字符串：基准答案规范化（小写、去标点与冠词）后是否为某一项规范化文本的子串。"
         "离线（结果文件与调用缓存），无新调用。只列数字，不作结论。", "",
         "| 检索器 | KG | 类别 | 题数 | 有挤出 | 有改动进入 | 挤占（%） | 被挤出项含金标答案（%） |", "|---|---|---|---|---|---|---|---|"]
    for rt in S3.TOPN_RETRIEVERS:
        for kg in KGS[1:]:
            for name, a, b in CATS:
                rs = [r for r in rows if r["rt"] == rt and r["kg"] == kg and r["em0"] == a and r["em1"] == b]
                n = len(rs)
                both = sum(1 for r in rs if r["pushed"] and r["entered_changed"])
                gp = sum(1 for r in rs if r["gold_pushed"])
                L.append("| %s | %s | %s | %d | %d | %d | %d（%.1f%%） | %d（%.1f%%） |" % (
                    PE.LABEL[rt], LAB[kg], name, n, sum(1 for r in rs if r["pushed"]), sum(1 for r in rs if r["entered_changed"]),
                    both, 100 * both / max(n, 1), gp, 100 * gp / max(n, 1)))
    L.append("")
    (REP / "step4_crowd.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["crowd_base", "test", "report_test", "topn", "report_topn", "job", "r_eval"])
    ap.add_argument("--kind", choices=["fix", "eval"])
    ap.add_argument("--kg", choices=KGS)
    ap.add_argument("--split")
    args = ap.parse_args(argv)
    if args.stage == "job":
        return S3.run_job(args.kind, args.kg, args.split)
    {"crowd_base": crowd_base, "test": run_test, "report_test": report_test, "topn": run_topn, "report_topn": report_topn,
     "r_eval": run_r}[args.stage]()


if __name__ == "__main__":
    main()
