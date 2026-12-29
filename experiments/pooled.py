"""The five retrievers pooled per question (offline, no API call). Numbers only.

    PYTHONPATH=src:third_party python experiments/pooled.py 2wiki        # reports/pooled/2wiki.md

Rows as the final reports (fix_report's Ctx, reader correction, equiv-v1; (F) after the fix rerun, batch_nq.f_fixed;
(Q) re-refined, runs/fix): original, (F), (Q), N1, and N3 / N3-sample / (F)-defect / the weak refiners' groups
(weak_full) once their reader correction and equiv-v1 are on disk (skipped otherwise). A question's score on a KG = the mean over the retrievers (equal weights); only questions every
retriever scored. topN 10: the five retrievers, F1, EM and right (EM or equiv-v1); topN 20: SimpleGraph and ToG, F1 and EM.
Failed reader calls (answer "[]", drop_failed) are out of the statistics, not scored 0; each table lists the KGs with any,
and their numbers before / after (failure_lines).
A pair's difference = the mean of the per-question differences, with text_full_analysis.paired_stats (10000 bootstrap
resamples of the questions, seed 2026 for each pair; sign test over the questions whose difference is not zero) and how
many retrievers alone move the same way.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))

REP = config.reports_dir() / "pooled"
SEED = config.seed()
PAIRS = [("N1", "(F)"), ("(F)", "(Q)"), ("N3", "(F)"), ("N3", "N1"), ("(F)", "N3-抽样"), ("(F)-缺陷", "N3-抽样-2"), ("(F)-缺陷", "(F)"),
         ("(F)-缺陷", "N1"), ("(F)-缺陷", "N3")]
METRICS10, METRICS20 = ("f1", "em", "right"), ("f1", "em")
MLAB = {"f1": "F1", "em": "EM", "right": "判对率（EM 或 equiv）"}
FAILED = "[]"        # atlas_rag's answer when a reader call failed every transport attempt (it scores it 0 without a word)


# ---------------------------------------------------------------- failed reader calls
def failed_rts(row, rts=None):
    """The retrievers of a row whose answer is FAILED (the generated answer; the reader correction leaves it as it is)."""
    import refine_downstream_paper_eval as PE
    return [rt for rt in (rts or PE.RETRIEVERS) if row.get(rt + "_f1") is not None and row.get(rt + "_generated_answer") == FAILED]


def drop_failed(rows, rts=None):
    """rows with the failed (question, retriever) pairs out of the statistics: their f1 / em -> None, so scores() leaves
    the question out (only questions every retriever scored) instead of scoring the failure 0 (or its reader-corrected
    guess from the question alone). -> (rows, {(qid, retriever)})."""
    out, gone = {}, set()
    for q, row in rows.items():
        bad = failed_rts(row, rts)
        if bad:
            row = dict(row)
            for rt in bad:
                row[rt + "_f1"] = row[rt + "_em"] = None
                gone.add((q, rt))
        out[q] = row
    return out, gone


def scores_dropped(rows, rts, right=None):
    """scores() under the failure rule -> (scores, left, scores under the old rule (None when nothing failed), (pairs, questions) dropped)."""
    kept, gone = drop_failed(rows, rts)
    sc, left = scores(kept, rts, right)
    return sc, left, (scores(rows, rts, right)[0] if gone else None), (len(gone), len({q for q, _rt in gone}))


def failure_lines(fail, sc, sc0, pairs, metrics, rts):
    """The KGs with failed pairs in one table: dropped pairs / questions, each metric and each comparison with one of them
    before (failed pair scored as before) and after the exclusion. sc0: {label: old-rule scores} of those KGs."""
    hit = [k for k in sc if fail.get(k, (0, 0))[0]]
    if not hit:
        return []
    L = ["失败调用（答案为 `[]`）的剔除：下列 KG 行有重跑后仍失败的（题, 检索器）对，按新规则从统计中剔除（不再按 0 分或修正后的猜测计）。剔除前 / 剔除后：", "",
         "| KG | 失败对数 | 涉及题数 | 指标 | 剔除前（题数） | 剔除后（题数） |", "|---|---|---|---|---|---|"]
    for k in hit:
        for m in metrics:
            L.append("| %s | %d | %d | %s | %.2f（%d） | %.2f（%d） |" % (k, fail[k][0], fail[k][1], MLAB[m], 100 * np.mean(list(pooled(sc0[k], m).values())), len(sc0[k]),
                                                                    100 * np.mean(list(pooled(sc[k], m).values())), len(sc[k])))
    L += ["", "| 比较 | 指标 | 剔除前：题数 / Δ [95% 区间] | 剔除后：题数 / Δ [95% 区间] |", "|---|---|---|---|"]
    for a, b in pairs:
        if a in hit or b in hit:
            for m in metrics:
                c0 = compare(sc0.get(a, sc[a]), sc0.get(b, sc[b]), m, rts)
                c1 = compare(sc[a], sc[b], m, rts)
                L.append("| %s − %s | %s | %d / %s [%s, %s] | %d / %s [%s, %s] |" % (a, b, MLAB[m], c0["n"], fmt(c0["mean"]), fmt(c0["lo"]), fmt(c0["hi"]),
                                                                                 c1["n"], fmt(c1["mean"]), fmt(c1["lo"]), fmt(c1["hi"])))
    return L + [""]


# ---------------------------------------------------------------- pooling
def scores(rows, rts, right=None):
    """{qid: {retriever: {metric: value}}} of the questions every retriever scored; and the qids left out."""
    out, left = {}, []
    for q, row in rows.items():
        if any(row.get(rt + "_f1") is None for rt in rts):
            left.append(q)
            continue
        out[q] = {rt: dict(f1=float(row[rt + "_f1"]), em=float(row[rt + "_em"] or 0),
                           right=float(bool(right(row, q, rt))) if right else None) for rt in rts}
    return out, left


def pooled(sc, metric):
    """{qid: mean over the retrievers}."""
    return {q: float(np.mean([v[metric] for v in by.values()])) for q, by in sc.items()}


def compare(a, b, metric, rts, seed=SEED):
    """a - b on the questions both scored: pooled paired_stats (percentage points), and per retriever the mean
    difference; -> dict(stats, n, per [Δ per retriever], up = retrievers with Δ > 0)."""
    import text_full_analysis as A
    ids = sorted(set(a) & set(b))
    pa, pb = pooled({q: a[q] for q in ids}, metric), pooled({q: b[q] for q in ids}, metric)
    st = A.paired_stats([(pa[q] - pb[q]) * 100 for q in ids], np.random.default_rng(seed))
    per = [float(np.mean([(a[q][rt][metric] - b[q][rt][metric]) * 100 for q in ids])) if ids else 0.0 for rt in rts]
    return dict(st, per=per, pos=sum(1 for x in per if x > 1e-9), neg=sum(1 for x in per if x < -1e-9))


# ---------------------------------------------------------------- KG rows
def done_post(root, eval_dirs):
    """A run's reader correction and equiv-v1 are on disk: its merged judgments exist after every evaluation."""
    j = root / "post10" / "equiv" / "judgments.jsonl"
    return j.exists() and all((d / "summary.json").exists() for d in eval_dirs) and all(j.stat().st_mtime >= (d / "summary.json").stat().st_mtime
                                                                                       for d in eval_dirs)


def kg_rows(ds, cx, splits, t):
    """{label: rows} for the KGs of the dataset with results (corrected as the final reports)."""
    import batch_n3 as N3
    import batch_nq as N
    import matched as MT
    from qcover.refine import guard_eval as G
    out = {"original": cx.union(cx.old, ds, "original", splits, t), "(F)": N.f_fixed(cx, ds, splits, t),
           "(Q)": cx.union(cx.new, ds, "Q", splits, t)}
    runs = [("N1", N.OUT, lambda sp: N.eval_dir(ds, sp, t)), ("N3", N3.OUT, lambda sp: N3.eval_dir(ds, sp, t))]
    if ds == "2wiki":
        import defect_full as DF
        import weak_full as WF
        runs += [("N3-抽样", MT.ROOT, lambda sp: MT.eval_dir(ds, sp, t)), ("(F)-缺陷", DF.BASE, lambda sp: DF.fd_eval(ds, sp, t)),
                 ("N3-抽样-2", DF.S2, lambda sp: DF.s2_eval(ds, sp, t))]
        runs += [(WF.label(k, q), WF.jdir(k, q), lambda sp, k=k, q=q: WF.eval_dir(k, q, sp, t)) for k, q in WF.ORDER]
    skipped = []
    for lab, root, ev in runs:
        dirs = [ev(sp) for sp in splits]
        if not all((d / "summary.json").exists() for d in dirs):
            skipped.append((lab, "评测未完成"))
            continue
        if not done_post(root, dirs):
            skipped.append((lab, "读者修正 / equiv-v1 未完成"))
            continue
        rows = {}
        for sp, d in zip(splits, dirs):
            rows.update(cx.corr(G.read_results(d / "results.jsonl"), "%s %s@%d" % (lab, sp, t)))
        out[lab] = rows
    return out, skipped


def groups(ds):
    if ds == "2wiki":
        return [("dev 500", ("dev",)), ("test 500", ("test",)), ("bench 1000（dev + test）", ("dev", "test")), ("ext 1447", ("ext",))]
    return [("benchmark 944", ("bench",)), ("扩展集 536", ("ext",))]


# ---------------------------------------------------------------- report
def fmt(x):
    return "%+.2f" % x


def ctx():
    """fix_report's Ctx with every run's reader corrections and equiv-v1 judgments."""
    import batch_n3 as N3
    import batch_nq as N
    import defect_full as DF
    import fix_report as FRP
    import matched as MT
    import weak_full as WF
    cx = FRP.Ctx()
    for root in (N.OUT, N3.OUT, MT.ROOT, DF.BASE, DF.S2) + tuple(WF.jdir(k, q) for k, q in WF.ORDER):
        cx.fix.update(N.n1_fixes(root))
        cx.jd.update(N.n1_judged(root))
    return cx


def run(ds):
    import fix_report as FRP
    import refine_downstream_paper_eval as PE
    import weak_full as WF
    cx = ctx()
    S3 = cx.S3
    L = ["# 五个检索器合并的逐题分析（%s）" % FRP.DSLAB[ds], "",
         "代码：`experiments/pooled.py`（离线）。**API 调用 0、费用 $0**（运行时拦截并计数全部联网连接，见文末）。只列数字，不作结论。", "",
         "口径同正式报告：topN 10 五个检索器（%s），读者修正 + equiv-v1；topN 20 现有的两个检索器（%s），读者修正，只按 F1 / EM。"
         "(F) 为修复后的结果（SimpleGraph、HippoRAG、HippoRAG2 为重建边向量后的评测；Subgraph、ToG 不读存储的边向量，用原结果）；(Q) 为重新 refine 后的评测。"
         % ("、".join(PE.LABEL[r] for r in PE.RETRIEVERS), "、".join(PE.LABEL[r] for r in S3.TOPN_RETRIEVERS)), "",
         "逐题合并：一道题在一个 KG 上的分数 = 各检索器分数的等权平均（判对率：判对记 1）；只用所有检索器都有结果的题。两个 KG 的差 = 逐题平均分之差的平均（百分点）；"
         "95%% 区间为按题重采样的配对 bootstrap 10000 次（每个比较对用种子 %d）；p 为逐题差非零的题上的符号检验；「检索器 +」为各检索器单独 Δ > 0 的个数。" % SEED, "",
         "**(Q) 在 bench 的题上做过 refine（即其 query），ext 未见过；(F) − (Q) 以 ext 为准。**", ""]
    skipped_all = set()
    sec = 0
    for t, rts, metrics in ((10, list(PE.RETRIEVERS), METRICS10), (20, list(S3.TOPN_RETRIEVERS), METRICS20)):
        for gname, splits in groups(ds):
            sec += 1
            rows, skipped = kg_rows(ds, cx, splits, t)
            skipped_all.update(skipped)
            sc, left, sc0, fail = {}, {}, {}, {}
            for lab, r in rows.items():
                sc[lab], left[lab], old, fail[lab] = scores_dropped(r, rts, cx.right(10) if t == 10 else None)
                if old is not None:
                    sc0[lab] = old
            L += ["## %d. %s，topN = %d" % (sec, gname, t), "", "| KG | 题数（全部检索器有结果） | 剔除（其中失败调用） | %s |" % " | ".join(MLAB[m] for m in metrics),
                  "|---|---|---|%s" % ("---|" * len(metrics))]
            for lab in sc:
                L.append("| %s | %d | %d（%d） | %s |" % (lab, len(sc[lab]), len(left[lab]), fail[lab][1],
                                                        " | ".join("%.2f" % (100 * np.mean(list(pooled(sc[lab], m).values()))) if sc[lab] else "—" for m in metrics)))
            pairs = [(k, "original") for k in sc if k != "original"] + [p for p in PAIRS + WF.PAIRS if p[0] in sc and p[1] in sc]
            L += ["", "| 比较 | 指标 | 题数 | Δ（百分点） | 95% 区间 | p | 变好 / 变差 | 检索器 + / − |", "|---|---|---|---|---|---|---|---|"]
            detail = []
            for a, b in pairs:
                for m in metrics:
                    c = compare(sc[a], sc[b], m, rts)
                    if not c["n"]:
                        continue
                    L.append("| %s − %s | %s | %d | %s | [%s, %s] | %.3g | %d / %d | %d / %d |" % (a, b, MLAB[m], c["n"], fmt(c["mean"]), fmt(c["lo"]), fmt(c["hi"]),
                                                                                               c["p_sign"], c["up"], c["down"], c["pos"], c["neg"]))
                    detail.append("| %s − %s | %s | %s |" % (a, b, MLAB[m], " | ".join(fmt(x) for x in c["per"])))
            L += ["", "逐检索器 Δ（同一批题，百分点）：", "", "| 比较 | 指标 | %s |" % " | ".join(PE.LABEL[r] for r in rts), "|---|---|%s" % ("---|" * len(rts))] + detail + [""]
            L += failure_lines(fail, sc, sc0, pairs, metrics, rts)
    if skipped_all:
        L += ["未加入的 KG 行：%s。" % "；".join("%s（%s）" % s for s in sorted(skipped_all)), ""]
    L += ["阅读修正时找不到修正回复的输出数：%s。" % ("；".join("%s %d" % kv for kv in sorted(cx.missing.items()) if kv[1]) or "0"), ""]
    return L


def main():
    import chain_check as C
    ds = sys.argv[1] if len(sys.argv) > 1 else "2wiki"
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with C.NetGuard() as g:
        L = run(ds)
    L += ["## 运行", "", "联网连接尝试：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / ("%s.md" % ds)).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("API calls: %d" % g.calls)


if __name__ == "__main__":
    main()
