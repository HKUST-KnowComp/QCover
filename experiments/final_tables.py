"""Final Table 1 and Table 6 of the paper: HippoRAG / HippoRAG2 of QCover, DeepRefine and GraphRefine from the re-evaluation
on the graphs with corrected new-node source passages (hippo_rerun.py); every other cell from the evaluations Table 1 read
before. HotpotQA (and every dataset) under the 944-question rule: a failed (question, retriever) pair scores 0 and the
question stays (review_checks2.scores_zero). Read only, no API call.

    PYTHONPATH=src:third_party:experiments DQ_SETTING=<ds> python experiments/final_tables.py scores <ds>   # per-question F1
    PYTHONPATH=src:third_party:experiments python experiments/final_tables.py tables                       # Table 1, Table 6, handoff

scores: appendix_handoff.scores with two patches. guard_eval.read_results: reading one of the twelve evaluations Table 1
takes HippoRAG / HippoRAG2 from (every field of the two retrievers is replaced by the re-evaluation's; each must be read).
fix_report.Ctx: the re-evaluation's reader corrections and equiv-v1 judgments added to every context.
tables: cells = mean F1 x 100 (two decimals, half up); Avg. = mean of the four printed cells, arrow = Avg. - the original
KG's (the paper's rule); Table 6 = QCover - baseline, appendix_handoff.test (10,000 sign flips, seed 2026), per dataset and
pooled; dagger = pooled, both baselines, mean > 0 and p < 0.05.
-> runs/paper/final_tables/*.json, reports/paper/final_table1.csv, final_table6.csv, final_tables_handoff.md
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
from qcover import config  # noqa: E402
sys.path.insert(0, str(REPO / "experiments"))
RUNS, PAPER = REPO / "runs", config.reports_dir() / "paper"
OUT = RUNS / "paper" / "final_tables"
DS = ("2wiki", "hotpotqa", "musique", "locomo")
TITLE = {"2wiki": "2WikiMultihopQA", "hotpotqa": "HotpotQA", "musique": "MuSiQue", "locomo": "LOCOMO"}
HIPPO = ("HippoRAGRetriever", "HippoRAG2Retriever")
METHODS = ("base", "DeepRefine", "GraphRefine", "QCover")
LAB = {"base": "Original KG", "DeepRefine": "DeepRefine", "GraphRefine": "GraphRefine", "QCover": "QCover"}


# ---------------------------------------------------------------- per-question F1
def patch(ds):
    import batch_nq as N
    import fix_report as FRP
    import hippo_rerun as HR
    import pooled as P
    import review_checks2 as RC
    from qcover.refine import guard_eval as GE
    sub = {HR.orig_dir(m, ds, sp).resolve(): HR.eval_dir(m, ds, sp) for m in HR.METHODS for sp in HR.SPLITS[ds]}
    for d in sub.values():
        assert (d / "summary.json").exists(), "not re-evaluated: %s" % d
    hits, read0 = Counter(), GE.read_results

    def read(path):
        rows, d = read0(path), Path(path).parent.resolve()
        if d in sub:
            new = read0(sub[d] / "results.jsonl")
            assert set(new) == set(rows), d
            for q, row in rows.items():
                for k in [k for k in row if k.startswith(HIPPO)]:
                    del row[k]
                row.update({k: v for k, v in new[q].items() if k.startswith(HIPPO)})
            hits[str(d)] += 1
        return rows
    GE.read_results = read
    init0 = FRP.Ctx.__init__

    def init(self):
        init0(self)
        for m in HR.METHODS:
            self.fix.update(N.n1_fixes(HR.post_root(m, ds)))
            self.jd.update(N.n1_judged(HR.post_root(m, ds)))
    FRP.Ctx.__init__ = init
    failed = Counter()

    def zero(rows, rts, right=None):
        for q, row in rows.items():
            for rt in P.failed_rts(row, rts):
                failed["%s|%s" % (q, rt)] += 1
        return RC.scores_zero(rows, rts, right)
    P.scores_dropped = zero
    return sub, hits, failed


def scores(ds):
    import appendix_handoff as AH
    assert os.environ.get("DQ_SETTING") == ds
    sub, hits, failed = patch(ds)
    AH.OUT = OUT
    AH.scores(ds)
    miss = [str(d) for d in sub if str(d) not in hits]
    assert not miss, "not read: %s" % miss
    d = json.loads((OUT / ("%s.json" % ds)).read_text(encoding="utf-8"))
    d.update(hits=dict(hits), failed=sorted(failed))
    (OUT / ("%s.json" % ds)).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    print(ds, "substituted", dict(hits), "failed pairs", sorted(failed), "missing corrections", d["missing"])


# ---------------------------------------------------------------- tables
def r2(x):
    return float(Decimal(repr(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def P_(p):
    return "<.001" if p < 0.001 else ("%.3f" % p).lstrip("0")


def T_(t):
    return "%+.2f (%s)" % (t[1], P_(t[2]))


def tables():
    import appendix_handoff as AH
    D = {ds: json.loads((OUT / ("%s.json" % ds)).read_text(encoding="utf-8")) for ds in DS}
    S = {ds: D[ds]["scores"] for ds in DS}
    old = {}
    for ds in DS:
        name, col = AH.TABLE[ds]
        tab = {(r["retriever"], r["method"]): r for r in csv.DictReader(open(PAPER / name, encoding="utf-8"))}
        old[ds] = {(s, h, k): float(tab[(s, m)]["%s_%s" % (col, h)]) for s in AH.SETTINGS for h in ("seen", "unseen") for k, m in AH.KEY.items()}
    cell, n = {}, {}
    for ds in DS:
        for s in AH.SETTINGS:
            for h in ("seen", "unseen"):
                for k in METHODS:
                    x = S[ds][s][h][k]
                    cell[(ds, s, h, k)], n[(ds, s, h, k)] = r2(100 * float(np.mean(list(x.values())))), len(x)
    avg, arrow, avg_old, arrow_old = {}, {}, {}, {}
    for s in AH.SETTINGS:
        for h in ("seen", "unseen"):
            for src, A, W in ((lambda ds, k: cell[(ds, s, h, k)], avg, arrow), (lambda ds, k: old[ds][(s, h, k)], avg_old, arrow_old)):
                a = {k: sum(Decimal(repr(src(ds, k))) for ds in DS) / 4 for k in METHODS}
                for k in METHODS:
                    A[(s, h, k)] = float(a[k].quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
                    if k != "base":
                        W[(s, h, k)] = float((a[k] - a["base"]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    t6 = []
    for other in ("DeepRefine", "GraphRefine", "base"):
        for h in ("unseen", "seen"):
            for s in AH.SETTINGS:
                pool = {k: {"%s|%s" % (ds, q): v for ds in DS for q, v in S[ds][s][h][k].items()} for k in ("QCover", other)}
                row = dict(other=other, half=h, setting=s, pooled=AH.test(pool["QCover"], pool[other]))
                for ds in DS:
                    row[ds] = AH.test(S[ds][s][h]["QCover"], S[ds][s][h][other])
                t6.append(row)
    dag = {(s, h): all(r["pooled"][1] > 0 and r["pooled"][2] < 0.05 for r in t6 if r["setting"] == s and r["half"] == h and r["other"] != "base")
           for s in AH.SETTINGS for h in ("seen", "unseen")}
    k2s = lambda k: "|".join(k)  # noqa: E731
    res = dict(cell={k2s(k): v for k, v in cell.items()}, n={k2s(k): v for k, v in n.items()}, old={k2s((ds,) + k): v for ds in DS for k, v in old[ds].items()},
               avg={k2s(k): v for k, v in avg.items()}, arrow={k2s(k): v for k, v in arrow.items()}, avg_old={k2s(k): v for k, v in avg_old.items()},
               arrow_old={k2s(k): v for k, v in arrow_old.items()}, t6=t6, dagger={k2s(k): v for k, v in dag.items()},
               failed={ds: D[ds]["failed"] for ds in DS}, missing={ds: D[ds]["missing"] for ds in DS}, hits={ds: D[ds]["hits"] for ds in DS})
    (OUT / "tables.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(PAPER / "final_table1.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "method"] + ["%s_%s" % (ds, h) for ds in DS for h in ("seen", "unseen")] + ["avg_seen", "avg_unseen", "arrow_seen", "arrow_unseen", "dagger_unseen"])
        for s in AH.SETTINGS:
            for k in METHODS:
                w.writerow([s, LAB[k]] + ["%.2f" % cell[(ds, s, h, k)] for ds in DS for h in ("seen", "unseen")] + ["%.2f" % avg[(s, h, k)] for h in ("seen", "unseen")]
                           + (["%+.2f" % arrow[(s, h, k)] for h in ("seen", "unseen")] if k != "base" else ["", ""]) + (["1" if dag[(s, "unseen")] else ""] if k == "QCover" else [""]))
    with open(PAPER / "final_table6.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["comparison", "half", "setting", "pooled", "pooled_p", "pooled_n"] + [x for ds in DS for x in (ds, ds + "_p")])
        for r in t6:
            w.writerow(["QCover vs. %s" % LAB[r["other"]], r["half"], r["setting"], "%.2f" % r["pooled"][1], "%.4f" % r["pooled"][2], r["pooled"][0]]
                       + [x for ds in DS for x in ("%.2f" % r[ds][1], "%.4f" % r[ds][2])])
    handoff(res, cell, n, old, avg, arrow, avg_old, arrow_old, t6, dag)


def handoff(res, cell, n, old, avg, arrow, avg_old, arrow_old, t6, dag):
    import appendix_handoff as AH
    import hippo_rerun as HR
    from qcover.refine.rag_eval import attempt_totals
    H = ("seen", "unseen")
    L = ["# 最终版 Table 1 和 Table 6", "",
         "生成：`experiments/final_tables.py`（只读评测结果，不调用 API）；csv：`reports/paper/final_table1.csv`、`reports/paper/final_table6.csv`。重评：`experiments/hippo_rerun.py`。", "",
         "## 与论文现版本（`reports/paper/main.pdf`，2026-12-21）的区别", "",
         "1. **HippoRAG / HippoRAG2 的 QCover、DeepRefine、GraphRefine 三行**在新节点来源段落修复后的图上重评（`reports/paper/node_source_fix.md`）。每个评测与原评测的题目、题号、读者、topN 10 完全相同，只换了图（脚本逐项核对过 summary 和题号）。原 KG 的行、Subgraph、ToG、ToG (top-20)、Subgraph (2-hop) 不受这个修复影响，沿用原评测。",
         "2. **题数口径统一为“全部题、失败调用记 0 分”**（`reports/paper/review_checks2.md` 第 1 节）。HotpotQA 每半 472 题；原来 Table 1 / Table 6 剔除了 QCover 有调用失败的题。",
         "3. 其他（读者修正、equiv-v1、F1 口径、Avg. 与箭头的算法、检验方法）都不变。", ""]
    fl = {ds: res["failed"][ds] for ds in DS if res["failed"][ds]}
    L.append("- 记 0 分的失败（题, 检索器）：%s。" % ("；".join("%s：%s" % (TITLE[ds], "、".join("`%s`" % x for x in v)) for ds, v in fl.items()) if fl else "无"))
    ms = {ds: res["missing"][ds] for ds in DS if res["missing"][ds]}
    L.append("- 找不到读者修正回复的输出：%s。" % (json.dumps(ms, ensure_ascii=False) if ms else "0"))
    L += ["", "## Table 1", "", "读者修正后 F1 × 100，topN 10（ToG (top-20) 为 20）。Avg. = 四个数据集格子的平均，括号里是相对原 KG 的差。† = unseen 上 pooled 显著高于两个基线（Table 6，p < 0.05）。**粗体**的格子与论文现版本不同。", ""]
    L += ["| 检索设置 | 方法 | " + " | ".join("%s %s" % (TITLE[ds], h) for ds in DS for h in H) + " | Avg. seen | Avg. unseen |", "|---|---|" + "---|" * (2 * len(DS) + 2)]
    changed = []
    for s in AH.SETTINGS:
        for k in METHODS:
            cs = []
            for ds in DS:
                for h in H:
                    v, o = cell[(ds, s, h, k)], old[ds][(s, h, k)]
                    cs.append(("**%.2f**" if abs(v - o) > 1e-9 else "%.2f") % v)
                    if abs(v - o) > 1e-9:
                        changed.append((s, k, ds, h, o, v, n[(ds, s, h, k)]))
            av = []
            for h in H:
                t = "%.2f" % avg[(s, h, k)] + ("" if k == "base" else " (%+.2f)" % arrow[(s, h, k)])
                ch = abs(avg[(s, h, k)] - avg_old[(s, h, k)]) > 1e-9 or (k != "base" and abs(arrow[(s, h, k)] - arrow_old[(s, h, k)]) > 1e-9)
                av.append(("**%s**" % t if ch else t) + ("†" if k == "QCover" and h == "unseen" and dag[(s, h)] else ""))
            L.append("| %s | %s | %s | %s |" % (s, LAB[k], " | ".join(cs), " | ".join(av)))
    L += ["", "### 变化的格子（%d 个）" % len(changed), "", "| 检索设置 | 方法 | 数据集 | 半 | 论文 | 最终 | 差 | 题数 |", "|---|---|---|---|---|---|---|---|"]
    L += ["| %s | %s | %s | %s | %.2f | %.2f | %+.2f | %d |" % (s, LAB[k], TITLE[ds], h, o, v, v - o, nn) for s, k, ds, h, o, v, nn in changed]
    L += ["", "### Avg. 与箭头的变化", "", "| 检索设置 | 方法 | 半 | Avg. 论文 → 最终 | 箭头 论文 → 最终 |", "|---|---|---|---|---|"]
    for s in AH.SETTINGS:
        for k in METHODS:
            for h in H:
                a0, a1 = avg_old[(s, h, k)], avg[(s, h, k)]
                w0, w1 = (arrow_old[(s, h, k)], arrow[(s, h, k)]) if k != "base" else (None, None)
                if abs(a0 - a1) > 1e-9 or (w0 is not None and abs(w0 - w1) > 1e-9):
                    L.append("| %s | %s | %s | %.2f → %.2f | %s |" % (s, LAB[k], h, a0, a1, "—" if w0 is None else "%+.2f → %+.2f" % (w0, w1)))
    L += ["", "**正文里引用 Avg. 箭头的数字**（按最终表重算）：", ""]
    for h in ("unseen", "seen"):
        L.append("- %s，QCover 的箭头：%s。" % (h, "，".join("%s %+.2f" % (s, arrow[(s, h, "QCover")]) for s in AH.SETTINGS)))
        L.append("- %s，DeepRefine 的箭头：%s（最大 %+.2f）；GraphRefine：%s。" % (h, "，".join("%s %+.2f" % (s, arrow[(s, h, "DeepRefine")]) for s in AH.SETTINGS),
                                                                     max(arrow[(s, h, "DeepRefine")] for s in AH.SETTINGS), "，".join("%s %+.2f" % (s, arrow[(s, h, "GraphRefine")]) for s in AH.SETTINGS)))
    L.append("- 论文 Section 5.2 的 \"4.9 vs. 1.0 points on unseen questions for ToG and HippoRAG2\" → ToG %+.2f、HippoRAG2 %+.2f。" % (arrow[("ToG", "unseen", "QCover")], arrow[("HippoRAG2", "unseen", "QCover")]))
    L += ["- † 的设置：%s（论文现版本：Subgraph、ToG、ToG (top-20)、Subgraph (2-hop)）。" % ("、".join(s for s in AH.SETTINGS if dag[(s, "unseen")]) or "无")]
    L += ["", "## Table 6", "", "QCover − 基线的 F1 差，括号里是 p（配对置换检验，10,000 次随机变号，双侧，种子 2026）。Pooled 把四个数据集的题放在一起，每题一个配对。", ""]
    for other in ("DeepRefine", "GraphRefine", "base"):
        L += ["### QCover vs. %s" % LAB[other], "", "| 半 | 检索设置 | Pooled | " + " | ".join(TITLE[ds] for ds in DS) + " |", "|---|---|---|" + "---|" * len(DS)]
        for r in t6:
            if r["other"] == other:
                L.append("| %s | %s | %s | %s |" % (r["half"].capitalize(), r["setting"], T_(r["pooled"]), " | ".join(T_(r[ds]) for ds in DS)))
        L.append("")
    nq = {h: next(r["pooled"][0] for r in t6 if r["half"] == h) for h in H}
    L += ["题数：pooled seen %s、unseen %s（2Wiki 500、HotpotQA 472、MuSiQue 500、LOCOMO 500，每半）。" % (format(nq["seen"], ","), format(nq["unseen"], ",")), ""]
    L += ["## 重评的费用", ""]
    tot = Counter()
    for base in (HR.EVAL, HR.POST):
        for p in base.rglob("*attempts.jsonl"):
            kind = "equiv" if "equiv" in str(p) else "reader"
            t = attempt_totals(p)
            tot[kind + "_in"] += t["prompt_tokens"]
            tot[kind + "_out"] += t["completion_tokens"]
            tot[kind + "_calls"] += t["calls"]
    usd_r = (tot["reader_in"] * 0.02 + tot["reader_out"] * 0.04) / 1e6
    usd_e = (tot["equiv_in"] * 0.20 + tot["equiv_out"] * 0.60) / 1e6
    L += ["| 部分 | 调用 | 输入 / 输出 token | 按标价计 | 单价（每 1M token，输入 / 输出） |", "|---|---|---|---|---|",
          "| 评测 reader（含读者修正） | %s | %s / %s | $%.2f | Llama-3.1-8B-Instruct-Turbo $0.02 / $0.04（DeepInfra，2026-12-21 核对） |" % (format(tot["reader_calls"], ","), format(tot["reader_in"], ","), format(tot["reader_out"], ","), usd_r),
          "| 答案等价判断（equiv-v1） | %s | %s / %s | $%.2f | DeepSeek-V4.1-Flash $0.20 / $0.60（DeepInfra，2026-12-13 标价，2026-12-21 核对未变） |" % (format(tot["equiv_calls"], ","), format(tot["equiv_in"], ","), format(tot["equiv_out"], ","), usd_e),
          "", "合计按标价 **$%.2f**（含命中缓存的调用；是上限，实际以 DeepInfra 账单为准）。全部走 DeepInfra。" % (usd_r + usd_e), ""]
    (PAPER / "final_tables_handoff.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", PAPER / "final_tables_handoff.md", "changed cells", len(changed))


def main():
    c = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    if c == "scores":
        scores(sys.argv[2])
    elif c == "tables":
        tables()
    else:
        raise SystemExit("unknown command %r" % c)


if __name__ == "__main__":
    main()
