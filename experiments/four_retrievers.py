"""Four-retriever pooling (offline, no API call): the per-question pooled F1 over DeepRefine's four retrievers (Subgraph,
ToG, HippoRAG, HippoRAG2; SimpleGraph left out) beside the five-retriever pooling of the reports, on both datasets.

    PYTHONPATH=src:third_party:experiments python experiments/four_retrievers.py          # both datasets, then the report
    PYTHONPATH=src:third_party:experiments python experiments/four_retrievers.py 2wiki    # one dataset -> runs/paper/four_retrievers/2wiki.json
    PYTHONPATH=src:third_party:experiments python experiments/four_retrievers.py hotpotqa
    PYTHONPATH=src:third_party:experiments python experiments/four_retrievers.py report   # reports/paper/four_retrievers.md from the two json files

Rows (reader-corrected, equiv-v1 at topN 10, EM at topN 20) are the reports' own:
- 2wiki (v4cap.ctx, every run's reader corrections): original (dense_v4.kg_rows_ds), V4-500 (heldout_half), N1 (n1_v4),
  V4-500-cap (v4cap), (Q-dev) = the (Q) refine on the dev 500 only (heldout_half "Qdev", evaluated on dev and test);
  sets dev 500 / test 500 / 1000.
- HotpotQA (heldout_hotpot.ctx): original, (Q-A), V4-472, N1-472 (heldout_hotpot.fold_rows); sets A 472 / B 472 / 944.
Pooling and statistics are the reports' (pooled.scores_dropped: a question enters when every retriever of the pooling has
a result; pooled.compare: 10000 paired bootstrap resamples, seed 2026; refine_guard.perm_p: 10000 random sign flips,
seed 2026, two-sided). Only the retriever set changes: topN 10 five (Subgraph, ToG, HippoRAG, HippoRAG2, SimpleGraph) vs
four (SimpleGraph left out); topN 20 two (SimpleGraph, ToG) vs ToG alone. Each dataset runs in its own process
(the experiment modules fix DQ_SETTING at import).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
from qcover import config  # noqa: E402
sys.path.insert(0, str(REPO / "experiments"))
import deeprefine_runs as DRR  # noqa: E402

OUT = DRR.out(REPO / "runs" / "paper" / "four_retrievers")
REP = config.reports_dir() / "paper" / "four_retrievers.md"
SEED = 2026
N_PERM = 10000
SG = "SimpleGraphRetriever"
RT10 = ["SubgraphRetriever", "TogV3Retriever", "HippoRAGRetriever", "HippoRAG2Retriever", SG]
RT20 = [SG, "TogV3Retriever"]
VARIANTS = {10: {"5": RT10, "4": [r for r in RT10 if r != SG]}, 20: {"5": RT20, "4": ["TogV3Retriever"]}}
SHORT = {"SubgraphRetriever": "Subgraph", "TogV3Retriever": "ToG", "HippoRAGRetriever": "HippoRAG",
         "HippoRAG2Retriever": "HippoRAG2", SG: "SimpleGraph"}
DS = {
    "2wiki": dict(
        title="2wiki", sets=[("dev 500", ("dev",)), ("test 500", ("test",)), ("合并 1000", ("dev", "test"))],
        kgs=["original", "(Q-dev)", "V4-500", "N1", "V4-500-cap"],
        pairs=[("V4-500-cap", "N1"), ("V4-500-cap", "original"), ("V4-500-cap", "(Q-dev)"), ("N1", "original"), ("N1", "(Q-dev)"),
               ("(Q-dev)", "original"), ("V4-500", "N1"), ("V4-500", "original"), ("V4-500", "(Q-dev)")]),
    "hotpotqa": dict(
        title="HotpotQA", sets=[("A 472", "A"), ("B 472", "B"), ("合并 944", "all")],
        kgs=["original", "(Q-A)", "V4-472", "N1-472"],
        pairs=[("V4-472", "N1-472"), ("V4-472", "original"), ("V4-472", "(Q-A)"), ("N1-472", "original"), ("N1-472", "(Q-A)"),
               ("(Q-A)", "original")]),
}


# ---------------------------------------------------------------- rows (one dataset per process)
def rows_2wiki():
    import heldout_half as H
    import v4cap as VC

    DRR.patch("2wiki")
    cx = DRR.corrections(VC.ctx(), "2wiki")

    def get(splits, t):
        out = VC.set_rows(cx, splits, t)
        out.pop("(Q-heldout)", None)
        parts = [H.new_rows(cx, "Qdev", t, sp) for sp in splits]
        if all(p is not None for p in parts):
            m = {}
            for p in parts:
                m = H.merge_folds(m, p)
            out["(Q-dev)"] = m
        return out
    return cx, get


def rows_hotpot():
    import heldout_hotpot as HP
    DRR.patch("hotpotqa")
    cx = DRR.corrections(HP.ctx(), "hotpotqa")
    return cx, lambda f, t: HP.fold_rows(cx, t, f)


def stats(sc, a, b, rts):
    import pooled as P
    import refine_guard as RG
    c = P.compare(sc[a], sc[b], "f1", rts, seed=SEED)
    return dict(n=c["n"], mean=c["mean"], lo=c["lo"], hi=c["hi"], perm=RG.perm_p(sc[a], sc[b], N_PERM, SEED), up=c["up"], down=c["down"],
                pos=c["pos"], neg=c["neg"], per=c["per"])


def compute(ds):
    import chain_check as C
    import pooled as P
    spec = DS[ds]
    with C.NetGuard() as g:
        cx, get = rows_2wiki() if ds == "2wiki" else rows_hotpot()
        res = []
        for t in (10, 20):
            for name, key in spec["sets"]:
                rows = get(key, t)
                for v, rts in VARIANTS[t].items():
                    sc = {k: P.scores_dropped(rows[k], rts, cx.right(10) if t == 10 else None)[0] for k in spec["kgs"] if k in rows}
                    kg = {k: dict(n=len(q), f1=100 * float(np.mean(list(P.pooled(q, "f1").values()))),
                                  per=[100 * float(np.mean([q[x][rt]["f1"] for x in q])) for rt in rts]) for k, q in sc.items()}
                    cmp = {"%s − %s" % (a, b): stats(sc, a, b, rts) for a, b in spec["pairs"] if a in sc and b in sc}
                    res.append(dict(t=t, set=name, variant=v, rts=rts, kgs=kg, cmp=cmp))
        missing = {k: v for k, v in cx.missing.items() if v}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("%s.json" % ds)).write_text(json.dumps(dict(ds=ds, res=res, missing=missing, net=g.calls), ensure_ascii=False, indent=1), encoding="utf-8")
    print("%s: %d tables, net attempts %d" % (ds, len(res), g.calls))


# ---------------------------------------------------------------- report
def ci0(c):
    return c["lo"] > 0 or c["hi"] < 0


def marks(c5, c4):
    """The differences between the five- and the four-retriever comparison."""
    m = []
    if (c5["mean"] > 0) != (c4["mean"] > 0):
        m.append("ΔF1 符号不同")
    if ci0(c5) != ci0(c4):
        m.append("区间%s 0 → %s 0" % ("不含" if ci0(c5) else "含", "不含" if ci0(c4) else "含"))
    if (c5["perm"] < 0.05) != (c4["perm"] < 0.05):
        m.append("置换 p %s 0.05 → %s 0.05" % ("<" if c5["perm"] < 0.05 else "≥", "<" if c4["perm"] < 0.05 else "≥"))
    return "；".join(m)


def cmp_cells(c):
    return "%d | %+.2f | [%+.2f, %+.2f] | %.3g | %d / %d | %d / %d" % (c["n"], c["mean"], c["lo"], c["hi"], c["perm"], c["up"], c["down"], c["pos"], c["neg"])


def lab(v, t):
    return {(10, "5"): "五检索器", (10, "4"): "四检索器", (20, "5"): "SimpleGraph + ToG", (20, "4"): "仅 ToG"}[(t, v)]


def ds_lines(d):
    spec = DS[d["ds"]]
    by = {(r["t"], r["set"], r["variant"]): r for r in d["res"]}
    L = ["## %s" % spec["title"], ""]
    n_diff = 0
    for t in (10, 20):
        L += ["### topN %d（%s）" % (t, "四检索器 Subgraph、ToG、HippoRAG、HippoRAG2 vs 五检索器（加 SimpleGraph）" if t == 10 else "仅 ToG vs SimpleGraph + ToG"), ""]
        for name, _key in spec["sets"]:
            r5, r4 = by[(t, name, "5")], by[(t, name, "4")]
            L += ["#### %s，topN %d" % (name, t), ""]
            per = r4["rts"]
            L += ["| KG | 题数（%s） | F1（%s） | 题数（%s） | F1（%s） | 差（%s − %s） | %s |" % (
                lab("5", t), lab("5", t), lab("4", t), lab("4", t), lab("4", t), lab("5", t), " | ".join(SHORT[x] for x in per)),
                  "|---|---|---|---|---|---|%s" % ("---|" * len(per))]
            for k in spec["kgs"]:
                a, b = r5["kgs"].get(k), r4["kgs"].get(k)
                if a and b:
                    L.append("| %s | %d | %.2f | %d | %.2f | %+.2f | %s |" % (k, a["n"], a["f1"], b["n"], b["f1"], b["f1"] - a["f1"], " | ".join("%.2f" % x for x in b["per"])))
                else:
                    L.append("| %s | — | — | — | — | — | %s |" % (k, " | ".join("—" for _ in per)))
            L += ["", "| 比较 | 口径 | 题数 | ΔF1（百分点） | 95% 区间（bootstrap） | p（置换检验） | 变好 / 变差 | 检索器 + / − | 差异 |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for a, b in spec["pairs"]:
                key = "%s − %s" % (a, b)
                c5, c4 = r5["cmp"].get(key), r4["cmp"].get(key)
                if not (c5 and c4):
                    L.append("| %s | — | — | 未完成 | | | | | |" % key)
                    continue
                mk = marks(c5, c4)
                n_diff += bool(mk)
                L.append("| %s | %s | %s | |" % (key, lab("5", t), cmp_cells(c5)))
                L.append("| %s | %s | %s | %s |" % (key, lab("4", t), cmp_cells(c4), ("**%s**" % mk) if mk else ""))
            L += ["", "四检索器口径下各检索器 ΔF1（%s）：%s。" % ("、".join(SHORT[x] for x in per), "；".join(
                "%s %s" % (k, " / ".join("%+.2f" % x for x in c["per"])) for k, c in r4["cmp"].items())), ""]
    L += ["- %s：有差异标记的比较 %d 项（共 %d 项）。" % (spec["title"], n_diff, 2 * 3 * len(spec["pairs"])),
          "- 读者修正时找不到修正回复的输出数：%s。" % ("；".join("%s %d" % kv for kv in sorted(d["missing"].items())) or "0"),
          "- 计算时的联网连接尝试：%d 次。" % d["net"], ""]
    return L


def report():
    ds = [json.loads((OUT / ("%s.json" % k)).read_text(encoding="utf-8")) for k in DS]
    L = ["# 四检索器口径（DeepRefine 的 Subgraph、ToG、HippoRAG、HippoRAG2）与五检索器并列", "",
         "代码：`experiments/four_retrievers.py`；只读重算，不调用 API；中间结果在 `runs/paper/four_retrievers/`（git 忽略）。只列数字，不作结论。", "",
         "- " + (DRR.NOTE if DRR.NEW else "DeepRefine：重跑之前的运行。"),
         "- 行与各报告相同（读者修正 + equiv-v1，topN 20 判对按 EM）：",
         "  - 2wiki：original、V4-500、N1、V4-500-cap 同 `reports/heldout/2wiki_v4cap.md`；(Q-dev) = 只在 dev 500 上做的 (Q) refine（heldout_half 的 Qdev），"
         "在 dev（见过）与 test（没见过）上的评测；合并 1000 = dev + test。（原报告中的 (Q-heldout) 为 dev 题用 (Q-test)、test 题用 (Q-dev)，与此处不同。）",
         "  - HotpotQA：original、(Q-A)、V4-472、N1-472 同 `reports/heldout/hotpotqa.md`；(Q-A) 只在 A 472 上 refine。",
         "- 逐题合并：每题对口径内各检索器等权平均后对题取均值；一题进入统计 = 口径内每个检索器都有结果（失败调用剔除规则同各报告），故两种口径的题数可能不同。",
         "- topN 10：五检索器 = Subgraph、ToG、HippoRAG、HippoRAG2、SimpleGraph；四检索器 = 去掉 SimpleGraph。topN 20：原口径 = SimpleGraph + ToG；四检索器口径下只剩 ToG。",
         "- 比较：ΔF1 = 逐题差的均值（百分点，只取两边都进入统计的题）；10000 次配对 bootstrap（种子 %d）的 95%% 区间；置换检验（逐题差随机变号 %d 次，种子 %d，双侧，"
         "p = (1 + 超过次数) / (1 + %d)）；变好 / 变差 = 逐题差 > 0 / < 0 的题数；检索器 + / − = 口径内单检索器 ΔF1 > 0 / < 0 的个数。" % (SEED, N_PERM, SEED, N_PERM),
         "- 差异标记（四检索器行的最后一列，相对同一比较的五检索器行）：ΔF1 符号不同；95% 区间是否含 0 不同；置换 p 是否 < 0.05 不同。",
         "- KG 表右侧各检索器列为四检索器口径（同一组题）上的单检索器 F1。", ""]
    L += ["## 差异一览", "", "| 数据集 | 题集 | topN | 比较 | ΔF1：五 → 四 | 95% 区间：五 → 四 | p（置换）：五 → 四 | 差异 |", "|---|---|---|---|---|---|---|---|"]
    for d in ds:
        spec = DS[d["ds"]]
        by = {(r["t"], r["set"], r["variant"]): r for r in d["res"]}
        for t in (10, 20):
            for name, _key in spec["sets"]:
                for a, b in spec["pairs"]:
                    key = "%s − %s" % (a, b)
                    c5, c4 = by[(t, name, "5")]["cmp"].get(key), by[(t, name, "4")]["cmp"].get(key)
                    mk = marks(c5, c4) if c5 and c4 else ""
                    if mk:
                        L.append("| %s | %s | %d | %s | %+.2f → %+.2f | [%+.2f, %+.2f] → [%+.2f, %+.2f] | %.3g → %.3g | %s |" % (
                            spec["title"], name, t, key, c5["mean"], c4["mean"], c5["lo"], c5["hi"], c4["lo"], c4["hi"], c5["perm"], c4["perm"], mk))
    L += ["", "（topN 20 的「五」为 SimpleGraph + ToG，「四」为仅 ToG。）", ""]
    for d in ds:
        L += ds_lines(d)
    REP.parent.mkdir(parents=True, exist_ok=True)
    REP.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if cmd in DS:
        if os.environ.get("DQ_SETTING") != cmd:
            raise SystemExit("run with DQ_SETTING=%s" % cmd)
        sys.path.insert(0, str(REPO / "experiments"))
        compute(cmd)
    elif cmd == "report":
        report()
    elif cmd == "all":
        for k in DS:
            subprocess.run([sys.executable, __file__, k], check=True, env=dict(os.environ, DQ_SETTING=k))
        report()
    else:
        raise SystemExit("usage: four_retrievers.py [2wiki | hotpotqa | report]")


if __name__ == "__main__":
    main()
