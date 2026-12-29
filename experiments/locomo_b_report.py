"""Report of experiments/locomo_b.py (offline): reports/locomo/planB.md, reports/paper/main_table_locomo.csv (ours = V4-500B)
and its sources (V4-100's numbers kept as a note).

    PYTHONPATH=src:third_party:experiments DQ_SETTING=locomo python experiments/locomo_b.py report

Downstream statistics exactly as experiments/locomo_report.py (its downstream(), with this run's KGs and comparisons): rows
corrected by fix_report.Ctx with runs/locomo/planB/post; failed (question, retriever) pairs dropped; topN 10 judged right by EM
or equiv-v1, topN 20 by EM; per question pooled F1; 10000 paired bootstrap resamples (seed 2026), permutation test."""
from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import locomo_b as LB  # noqa: E402  -- patches locomo_full for plan B
import locomo_full as LF  # noqa: E402
import locomo_report as LR  # noqa: E402

ORDER = ["original", "(Q-A)", "GraphRefine", "V4-100", "N1-100", "V4-500B", "N1-500B"]
PAIRS = [("V4-500B", "original"), ("V4-500B", "(Q-A)"), ("V4-500B", "GraphRefine"), ("V4-500B", "N1-500B"), ("(Q-A)", "original"),
         ("GraphRefine", "original"), ("N1-500B", "original"), ("V4-500B", "V4-100"), ("N1-500B", "N1-100")]
CAT_PAIRS = [("V4-500B", "original"), ("V4-500B", "(Q-A)"), ("V4-500B", "V4-100")]
CAT_KGS = ["original", "(Q-A)", "V4-100", "V4-500B"]
FOLDS = LR.FOLDS


def dist(xs, f="%.0f"):
    xs = np.asarray(list(xs), dtype=float)
    if len(xs) == 0:
        return "—"
    return " / ".join(f % v for v in (xs.min(), np.median(xs), xs.mean(), np.percentile(xs, 90), xs.max()))


def pct(a, b):
    return "%.1f%%" % (100.0 * a / b) if b else "—"


# ---------------------------------------------------------------- per plan
def plans():
    """{"A": dict(sample, partition, gen dir, loads), "B": ...}."""
    import batch_refine as BR
    sA = json.loads((LB.A_V4 / "sample.json").read_text(encoding="utf-8"))
    pA = json.loads((LB.A_OUT / "partition.json").read_text(encoding="utf-8"))
    LF.patch()
    G0 = BR.graph()
    loA = BR.region_loads(G0, BR.packed_regions(G0, 870))
    G1, regs1 = LB.regions()
    loB = BR.region_loads(G1, regs1)
    return {"A": dict(s=sA, p=pA, gd=LB.A_V4 / "dense", loads=loA[loA > 0]),
            "B": dict(s=LF.sample(), p=LF.partition_info(), gd=LF.gen_dir(), loads=loB[loB > 0])}


def region_rows(P, text):
    import dense_v4 as D
    rows = []

    def f(name, a, b):
        rows.append("| %s | %s | %s |" % (name, a, b))
    X = {}
    for k in ("A", "B"):
        s = P[k]["s"]
        rg = [s["reg"][str(r)] for r in s["regions"]]
        X[k] = dict(p=P[k]["p"], rg=rg, sm=D.summary(s), s=s, lo=P[k]["loads"])
    f("B / 中枢数", *("%d / %d" % (X[k]["p"]["B"], X[k]["p"]["H"]) for k in "AB"))
    f("区域 / 有负载的区域 / refine 批数（有可选锚点小组的区域）", *("%d / %d / %d" % (X[k]["p"]["regions"], X[k]["p"]["nonempty"], X[k]["sm"]["regions"]) for k in "AB"))
    f("m′ / w(Cut) / Cov", *("%.0f / %.0f / %.4f" % (X[k]["p"]["m_prime"], X[k]["p"]["cut"], X[k]["p"]["cov"]) for k in "AB"))
    f("负载（有负载的区域）", *(dist(X[k]["lo"]) for k in "AB"))
    f("每区域三元组（批）；合计", *("%s；%d" % (dist(len(x["edges"]) for x in X[k]["rg"]), sum(len(x["edges"]) for x in X[k]["rg"])) for k in "AB"))
    f("每区域候选段落", *(dist(x["own"] + x["assigned"] for x in X[k]["rg"]) for k in "AB"))
    f("每区域段落（1500 词截断后）", *(dist(len(x["passages"]) for x in X[k]["rg"]) for k in "AB"))
    f("每区域段落词数（截断后）", *(dist(sum(len(text[t].split()) for t in x["passages"]) for x in X[k]["rg"]) for k in "AB"))
    f("截断掉的段落 / 被截断的区域", *("%d / %d" % (sum(len(x["left_out"]) for x in X[k]["rg"]), sum(1 for x in X[k]["rg"] if x["left_out"])) for k in "AB"))
    f("区域三元组中无来源的边", *("%d" % sum(x["no_source"] for x in X[k]["rg"]) for k in "AB"))
    f("有三元组的 b = 5 小组 / 无可选锚点（跳过） / 出题小组", *("%d / %d / %d" % (X[k]["sm"]["with_triples"], X[k]["sm"]["skipped_no_anchor"], X[k]["sm"]["groups"]) for k in "AB"))
    f("每区域小组", *(dist(len(x["groups"]) for x in X[k]["rg"]) for k in "AB"))
    f("锚点无来源记录（焦点段落为空）的小组", *("%d" % X[k]["s"]["checks"].get("no_focus_passage", 0) for k in "AB"))
    return rows


def gen_stats(gd):
    import graphrefine as GR
    if not (gd / "questions_dedup.jsonl").exists():
        return None
    gg = LR._jsonl(gd / "gen_groups.jsonl")
    q0, q1 = LR._jsonl(gd / "questions.jsonl"), LR._jsonl(gd / "questions_dedup.jsonl")
    tot, usd = GR.attempts_cost([gd / "gen" / "attempts.jsonl"])
    kinds = Counter(x["kind"] for x in gg)
    per = Counter((q["region"], q["group"]) for q in q1)
    return dict(gg=gg, q0=q0, q1=q1, tot=tot, usd=usd, kinds=kinds, per=per, chk=LR._jsonl(gd / "check.jsonl"))


def gen_rows(GA, GB):
    rows = []

    def f(name, fn):
        rows.append("| %s | %s | %s |" % (name, fn(GA) if GA else "—", fn(GB) if GB else "—"))
    f("小组 / 调用（未命中缓存 / 命中缓存）", lambda g: "%d / %d / %d" % (len(g["gg"]), g["tot"]["calls"] - g["tot"]["cached"], g["tot"]["cached"]))
    f("输入 / 输出 token", lambda g: "%d / %d" % (g["tot"]["prompt_tokens"], g["tot"]["completion_tokens"]))
    f("调用失败 / 完全没有输出 / 只标「无缺陷」/ 输出被截断的小组", lambda g: "%d / %d / %d / %d" % (
        sum(1 for x in g["gg"] if x["status"] != "ok"), g["kinds"].get("no_output", 0), g["kinds"].get("none", 0), sum(1 for x in g["gg"] if x.get("finish_reason") == "length")))
    f("题数 去重前 / 去重后（组内重复）", lambda g: "%d / %d（%d，%.1f%%）" % (len(g["q0"]), len(g["q1"]), len(g["q0"]) - len(g["q1"]), 100.0 * (len(g["q0"]) - len(g["q1"])) / max(len(g["q0"]), 1)))
    f("去重后：missing / wrong / none", lambda g: " / ".join(str(sum(1 for q in g["q1"] if q["defect"] == k)) for k in ("missing", "wrong", "none")))
    f("出到题的小组（去重后 ≥ 1 题）", lambda g: "%d / %d" % (len(g["per"]), len(g["gg"])))
    f("每小组题数 去重后（出题小组）", lambda g: dist([g["per"].get((x["region"], x["group"]), 0) for x in g["gg"]], "%.2f"))
    f("每区域题数 去重后", lambda g: dist(Counter(q["region"] for q in g["q1"]).values()))
    f("费用", lambda g: "$%.4f" % g["usd"])
    return rows


def refine_stats(kg, s, q1):
    nq = Counter(int(q["region"]) for q in q1)
    g = LF.G1 if kg.startswith("N1") else LF.G
    its = [dict(key="%s-r%d" % (g, r), max_edits=LF.limit(nq.get(r, 0))) for r in s["regions"]]
    rd = LB.b_rdir(kg) if kg in LB.NEW else LB.a_rdir(kg)
    return LR.refine_stats(rd, its)


def judge_file(kg):
    return {"V4-100": LB.A_V4 / LF.G, "N1-100": LB.A_N1 / LF.G1, "V4-500B": LF.V4OUT / LF.G, "N1-500B": LF.N1OUT / LF.G1}[kg] / "edit_judge.jsonl"


def refine_rows(P, GA, GB):
    ks = ["V4-100", "N1-100", "V4-500B", "N1-500B"]
    R = {k: refine_stats(k, P["A" if k.endswith("100") else "B"]["s"], (GA if k.endswith("100") else GB or {}).get("q1", [])) for k in ks}
    V = {k: LR.verdicts(judge_file(k)) for k in ks}
    rows = ["| 项 | %s |" % " | ".join(ks), "|---|%s" % ("---|" * len(ks))]

    def f(name, fn):
        rows.append("| %s | %s |" % (name, " | ".join(fn(R[k]) if R[k] else "—" for k in ks)))
    f("批数 / refine 调用（含解析重试）", lambda r: "%d / %d" % (r["batches"], r["calls"]))
    f("输出被截断的批 / 无可解析回复的批", lambda r: "%d / %d" % (r["truncated"], r["failed"]))
    f("提出改动数达到改动上限的批", lambda r: "%d" % r["at_limit"])
    f("提出 / 被接受 / 新增边", lambda r: "%d / %d / %d" % (r["proposed"], r["accepted"], r["added"]))
    f("被接受的结果：新增 / 同义无变化 / 关系合并 / 关系替换（replace 类）/ 其他无变化", lambda r: "%d / %d / %d / %d / %d" % (
        r["outcome"].get("added", 0), r["outcome"].get("noop_synonym", 0), r["outcome"].get("merge", 0),
        sum(r["outcome"].get(k, 0) for k in ("replace", "replaced", "replaced_existing")), r["outcome"].get("None", 0)))
    f("**证据不符：数量（占提出的比例）**", lambda r: "%d（%s）" % (r["status"].get("bad_evidence", 0), pct(r["status"].get("bad_evidence", 0), r["proposed"])))
    f("被拒：超过上限 / old_fact 判定 / 其他", lambda r: "%d / %d / %d" % (
        r["status"].get("over_limit", 0), r["status"].get("old_not_wrong", 0),
        sum(v for k, v in r["status"].items() if k not in ("ok", "over_limit", "bad_evidence", "old_not_wrong"))))
    f("输入 / 输出 token", lambda r: "%d / %d" % (r["prompt"], r["completion"]))
    rows.append("| 编辑精度（edit-v1-nq，被接受改动随机 50 条，种子 2026）：correct / incorrect / unknown | %s |" % " | ".join(
        "%d / %d / %d（%.1f%%）" % (v.get("correct", 0), v.get("incorrect", 0), v.get("unknown", 0), 100.0 * v.get("correct", 0) / max(sum(v.values()), 1)) if v else "—"
        for v in (V[k] for k in ks)))
    al = []
    for k, p in (("V4-500B", LF.V4OUT / LF.G / "alignment.json"), ("N1-500B", LF.N1OUT / LF.G1 / "alignment.json")):
        if p.exists():
            a = json.loads(p.read_text(encoding="utf-8"))
            al.append("- %s 向量对齐校验：edge_list %d、向量行 %d、faiss %d、KG 关系边 %d；新增 / 改动边 %d 条，最大绝对差 %.2e；%s。" % (
                k, a["edge_list"], a["rows"], a["faiss"], a["kg_relation_edges"], a["changed"], a["max_abs_diff"], "通过" if a["ok"] else "未通过"))
    return rows, al


# ---------------------------------------------------------------- report
def downstream():
    LR.ORDER, LR.PAIRS, LR.CAT_PAIRS = ORDER, PAIRS, CAT_PAIRS
    return LR.downstream()


def down_rows(res, cats, missing):
    import four_retrievers as FR4
    L = ["## 4. 下游（读者修正 + equiv-v1）", "",
         "口径同 `reports/locomo/full.md` §6：F1 = 读者修正后 F1；逐题合并 = 每题对所列检索器等权平均后取均值（只取所列检索器都有结果的题）；Δ 为逐题差均值（百分点）；"
         "95% 区间为 bootstrap；p 为置换检验；变好 / 变差 = 逐题差 > 0 / < 0 的题数。original、(Q-A)、GraphRefine、V4-100、N1-100 的评测输出取自 `runs/locomo/full/eval/`（未重跑）。", ""]
    by = {(r["fold"], r["variant"]): r for r in res}
    for vname in ("topN 10 四检索器", "topN 10 五检索器", "topN 20 ToG", "topN 20 SimpleGraph + ToG", "Subgraph 2 跳"):
        rts = by[("all", vname)]["rts"]
        L += ["### %s（%s）" % (vname, "、".join(FR4.SHORT[r] for r in rts)), "",
              "| 题集 | KG | 题数 | F1（逐题合并） | %s |" % " | ".join(FR4.SHORT[r] for r in rts), "|---|---|---|---|%s" % ("---|" * len(rts))]
        for fold, flab in FOLDS:
            for k in ORDER:
                f = by[(fold, vname)]["f1"].get(k)
                if f:
                    L.append("| %s | %s | %d | %.2f | %s |" % (flab, k, f["n"], f["f1"], " | ".join("%.2f" % x for x in f["per"])))
        L += ["", "| 题集 | 比较 | 题数 | ΔF1 | 95% 区间 | p（置换检验） | 变好 / 变差 | 各检索器 ΔF1 |", "|---|---|---|---|---|---|---|---|"]
        for fold, flab in FOLDS:
            for k, c in by[(fold, vname)]["cmp"].items():
                L.append("| %s | %s | %s | %s |" % (flab, k, LR._cells(c), " / ".join("%+.2f" % x for x in c["per"])))
        L.append("")
    L += ["### 按题目类别（topN 10 四检索器逐题合并）", "", "类别编号同 `reports/locomo/stage1.md` §3（1 multi-hop、2 temporal、3 / 4 官方代码未命名；类别 5 只有 2 题，不单列）。", "",
          "| 题集 | 类别 | 题数 | %s | %s |" % (" | ".join(CAT_KGS), " | ".join("%s − %s（Δ，区间，p）" % p for p in CAT_PAIRS)), "|---|---|---|%s" % ("---|" * (len(CAT_KGS) + len(CAT_PAIRS)))]
    for c in cats:
        f = c["f1"]

        def cm(key):
            x = c["cmp"].get(key)
            return "%+.2f [%+.2f, %+.2f] p %.3g" % (x["mean"], x["lo"], x["hi"], x["perm"]) if x else "—"
        L.append("| %s | %d | %s | %s | %s |" % (dict(FOLDS)[c["fold"]], c["cat"], f.get("V4-500B", {}).get("n", 0),
                                                 " | ".join("%.2f" % f[k]["f1"] if k in f and f[k]["n"] else "—" for k in CAT_KGS),
                                                 " | ".join(cm("%s − %s" % p) for p in CAT_PAIRS)))
    L += ["", "读者修正找不到修正回复的输出数：%s。" % ("；".join("%s %d" % kv for kv in missing.items()) or "0"), ""]
    return L


def main_table(res):
    """ours = V4-500B; V4-100's cells kept in the sources file."""
    by = {(r["fold"], r["variant"]): r for r in res}
    meth = [("base", "original"), ("q", "(Q-A)"), ("ours", "V4-500B"), ("gr", "GraphRefine")]
    rows = [("Subgraph", "topN 10 四检索器", 0), ("ToG", "topN 10 四检索器", 1), ("HippoRAG", "topN 10 四检索器", 2), ("HippoRAG2", "topN 10 四检索器", 3),
            ("ToG (top-20)", "topN 20 ToG", 0), ("Subgraph (2-hop)", "Subgraph 2 跳", 0)]
    out, src, old = ["retriever,method,locomo_seen,locomo_unseen"], [], []
    cell = lambda f, j: "%.2f" % f["per"][j] if f else ""  # noqa: E731
    for lab, var, j in rows:
        for m, k in meth:
            a, b = by[("A", var)]["f1"].get(k), by[("B", var)]["f1"].get(k)
            out.append("%s,%s,%s,%s" % (lab, m, cell(a, j), cell(b, j)))
            src.append((lab, m, k, var, a["n"] if a else 0, b["n"] if b else 0))
        a, b = by[("A", var)]["f1"].get("V4-100"), by[("B", var)]["f1"].get("V4-100")
        old.append((lab, cell(a, j), cell(b, j)))
    LF.CSV.write_bytes(("\r\n".join(out) + "\r\n").encode("ascii"))
    L = ["# 论文主表 LoCoMo 行的数据来源", "",
         "生成：`experiments/locomo_b_report.py`（`experiments/locomo_b.py report`，只读评测输出，不调用 API）；csv：`reports/paper/main_table_locomo.csv`；完整结果 `reports/locomo/planB.md` §4。", "",
         "## 口径", "",
         "- 每格 = 该 KG 在该题集上单检索器的读者修正后 F1 × 100（两位小数）；读者修正 + equiv-v1 同主表（topN 10 判对按 EM 或 equiv-v1，topN 20 按 EM）。",
         "- 题集：locomo.json 前 1000 题（`data/benchmarks/locomo_1000.jsonl`）按 `runs/locomo/split.json` 切分：locomo_seen = A 500（(Q-A) refine 用过），locomo_unseen = B 500。",
         "- topN 10 的四行（Subgraph、ToG、HippoRAG、HippoRAG2）只取四个检索器都有结果的题（失败调用重跑至多 3 轮后仍失败的（题, 检索器）对所在的题剔除），四行同一组题；ToG (top-20) 只取 ToG topN 20 有结果的题；Subgraph (2-hop) 只取 2 跳 Subgraph 有结果的题。",
         "- method：base = original（原 KG）；q = (Q-A)（逐题 DeepRefine，A 500 题）；ours = V4-500B（方案 B：说话人加入中枢、N = 500，`reports/locomo/planB.md`）；gr = GraphRefine。"
         "base / q / gr 的评测输出与方案 A 相同（`runs/locomo/full/eval/`），读者修正与 equiv-v1 用方案 B 的存储（`runs/locomo/planB/post`，相同请求命中调用缓存）。", "",
         "## 逐格来源", "", "| retriever | method | KG | 题集变体 | A 题数 | B 题数 | 运行目录（results.jsonl） |", "|---|---|---|---|---|---|---|"]
    rev = {v: k for k, v in LF.KLAB.items()}
    for lab, m, k, var, na, nb in src:
        n = "@20" if "20" in var else "@10_2hop" if "2 跳" in var else "@10"
        L.append("| %s | %s | %s | %s | %d | %d | `%s` |" % (lab, m, k, var, na, nb, LF.eval_dir(rev[k], n).relative_to(REPO)))
    L += ["", "## 附注：方案 A 的 ours（V4-100）", "",
          "此前 csv 中 ours 一行为 V4-100（方案 A，N = 100，中枢不含说话人；`reports/locomo/full.md`）。同一口径（方案 B 的读者修正存储）下的数值：", "",
          "| retriever | locomo_seen | locomo_unseen |", "|---|---|---|"]
    L += ["| %s | %s | %s |" % r for r in old]
    LF.CSV_SRC.write_text("\n".join(L) + "\n", encoding="utf-8")


def report():
    import heldout_half as H
    import defect_q as DQ
    import pooled as P
    import retrieval_budget as RB
    from qcover.refine import guard_eval as GE
    from qcover.refine.rag_eval import attempt_totals
    LF.v4()
    text = DQ.text_dict()
    P_ = plans()
    e = json.loads((LB.OUT / "estimate.json").read_text(encoding="utf-8"))
    cov = json.loads((REPO / "runs" / "locomo" / "coverage.json").read_text(encoding="utf-8"))["locomo"]["speakers"]
    dg = json.loads((REPO / "runs" / "locomo" / "diagnosis.json").read_text(encoding="utf-8"))["item1"]
    top = dg["top"]
    r185 = next((r for r in top if r["region"] == 185), None)
    L = ["# LoCoMo 方案 B（最终配置）", "",
         "代码：`experiments/locomo_b.py`（流程，复用 `experiments/locomo_full.py`）、`experiments/locomo_b_report.py`（本报告）；结果在 `runs/locomo/planB/`（git 忽略）。只列数字，不作结论。", "",
         "## 设定", "",
         "与方案 A（V4-100，`reports/locomo/full.md`）的规格相同，只改两处：",
         "- 中枢：现有 H_rel+lit（15 个）加上 18 个说话人实体（`locomo10.json` 各对话的 speaker_a / speaker_b，名字与图中实体精确匹配，同 `reports/locomo/coverage.md` §2；"
         "小写的 \"audrey\" 不加入），共 %d 个。理由：说话人相关三元组（至少一端是说话人，非自环）%.0f 条，占 w(E) 的 %.2f%%（`reports/locomo/coverage.md` §2）；"
         "方案 A（N = 100）出现巨型区域：负载前 5 个区域含 %.1f%% 的区域三元组、%.1f%% 的题（去重后），区域 185 的 refine 输出被截断、段落截掉 %d 段（`reports/locomo/diagnosis.md` §1）。" % (
             P_["B"]["p"]["H"], cov["triples"], 100 * cov["share"], 100.0 * sum(r["triples"] for r in top) / dg["totals"]["triples"],
             100.0 * sum(r["questions"] for r in top) / dg["totals"]["questions"], r185["left"] if r185 else -1),
         "- 区域数：N = %d（B = %d，Cov %.4f）。" % (P_["B"]["p"]["nonempty"], P_["B"]["p"]["B"], P_["B"]["p"]["cov"]),
         "- 其余不变：段落按来源段落（provenance σ(e)）分配、1500 词上限；b = 5；锚点 two_level.group_anchor；defect-gen-dense-v2 出题（16 并发）、组内逐字去重、defect-check-v1 抽查；"
         "batch-v3-direct（8 并发），写入规则同 V4；输出上限 %d；改动上限 min(%d, max(30, n))；流式读取（无数据 %d 秒 / 总 %d 秒）；N1-500B 用 batch-v3-direct-noq，每区域改动上限沿用 V4-500B 同区域的上限；"
         "编辑精度 edit-v1-nq（被接受改动随机 50 条）。" % (LF.MAX_OUT, LF.CAP_HI, LF.REFINE_STREAM_IDLE, LF.REFINE_HTTP_TIMEOUT),
         "- 只重跑 V4-500B 与 N1-500B 的出题、refine、编辑精度与评测；original、(Q-A)、GraphRefine（及方案 A 的 V4-100、N1-100）沿用 `runs/locomo/full/eval/` 的评测输出。"
         "评测口径同方案 A：每个 KG 在 1000 题上评测一次（A、B 为子集）：topN 10 五检索器、topN 20 SimpleGraph + ToG、Subgraph 2 跳；读者修正 + equiv-v1（topN 20 判对按 EM）；"
         "失败调用重跑至多 3 轮，仍失败的剔除；10000 次配对 bootstrap（种子 2026）；置换检验 10000 次。", ""]
    L += ["## 0. 运行前估计（预算守卫 $%.2f）" % e["limit"], "", "| 步骤 | 费用 | 耗时（小时） |", "|---|---|---|"]
    L += ["| %s | $%.4f | %.2f |" % tuple(r) for r in e["rows"]]
    rr = e["rates"]
    L += ["| **合计** | **$%.2f**（上界 ×1.3：$%.2f） | **%.1f**（上界 ×1.3：%.1f） |" % (e["total"], e["upper"], e["hours"], e["hours_upper"]), "",
          "估计依据（方案 A 的 LoCoMo 实测比率）：出题每 prompt 字符输入 token %.3f、每次调用输出 token %.0f、每小时 %.0f 次调用；refine 题数按每小组 %.2f 题（%.0f 题）与每三元组 %.3f 题（%.0f 题）两种估计取费用较高者（%s），"
          "输入每字符 token %.3f，输出每批 = min(%d, 每单位改动上限输出 token %.1f × 该批上限)，每批 %.0f 秒 / %.0f 输出 token 缩放、8 并发；old_fact 按每输出 token 费用；N1 输入 × 上下文占比；"
          "评测每个 KG 取方案 A 五个 KG 中三个评测任务合计费用与耗时的最大值；读者修正 + equiv-v1 按方案 A 合计 × 2/5。" % (
              rr["gen_in_per_char"], rr["gen_out_per_call"], rr["gen_calls_per_hour"], rr["per_group"], e["refine_by_group"]["questions_est"], rr["per_triple"],
              e["refine_by_triple"]["questions_est"], "按小组" if e["refine_used"] == "by_group" else "按三元组", rr["in_rate"], LF.MAX_OUT, rr["kappa"], rr["batch_seconds"], rr["batch_out"]), ""]
    L += ["## 1. 区域与小组", "", "分布列为 最小 / 中位数 / 均值 / p90 / 最大。", "", "| 项 | 方案 A（N = 100） | 方案 B（N = 500） |", "|---|---|---|"] + region_rows(P_, text) + [""]
    GA, GB = gen_stats(P_["A"]["gd"]), gen_stats(P_["B"]["gd"])
    L += ["## 2. 出题（defect-gen-dense-v2）", "", "| 项 | V4-100（方案 A） | V4-500B |", "|---|---|---|"] + gen_rows(GA, GB) + [""]
    L += ["缺陷题抽查（defect-check-v1，每侧随机 30 道缺陷题，种子 2026；只给区域三元组）：LoCoMo 没有 (F) 题，全部小组都是「新加入」，原有一侧为 0 道。", "",
          "| 侧 | 抽查 | missing / wrong / gives / 无判定 | 判为缺陷（missing 或 wrong） |", "|---|---|---|---|"]
    for lab, g in (("新加入（V4-100，方案 A）", GA), ("新加入（V4-500B）", GB)):
        xs = g["chk"] if g else []
        c = Counter(x["verdict"] for x in xs)
        L.append("| %s | %d | %d / %d / %d / %d | %s |" % (lab, len(xs), c["missing"], c["wrong"], c["gives"], c[None],
                                                        "%d（%s）" % (c["missing"] + c["wrong"], pct(c["missing"] + c["wrong"], len(xs))) if xs else "—"))
    L.append("")
    rrows, al = refine_rows(P_, GA, GB)
    L += ["## 3. refine 与编辑精度", "", "证据不符 = 证据经 norm_text 后不是本批段落（以空格连接）的子串（`qcover.refine.check.evidence_ok`）。", ""] + rrows + [""] + al + [""]
    have = all(LB.eval_dir(k, n).joinpath("summary.json").exists() for k, n, _t, _r in LF.jobs()) and LF.post_done()
    if have:
        res, cats, missing = downstream()
        L += down_rows(res, cats, missing)
        main_table(res)
        L += ["主表行：`reports/paper/main_table_locomo.csv`（ours = V4-500B；来源与 V4-100 的附注见 `reports/paper/main_table_locomo_sources.md`）。", ""]
    L += ["## 5. 评测运行记录", ""]
    for kg, n, _t, r in LF.jobs():
        if kg not in LB.NEW:
            continue
        d = LB.eval_dir(kg, n)
        if (d / "summary.json").exists():
            sm_ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
            rows_ = GE.read_results(d / "results.jsonl")
            kept = P.drop_failed(rows_, list(r))[0]
            L.append("- %s bench%s：`%s`；题数 %d；阅读调用 %s（命中缓存 %s）；重跑轮次 %d；仍有失败调用而剔除的题 %d。" % (
                kg, n, d.relative_to(REPO), len(rows_), sm_.get("reader_calls", "—"), sm_.get("reader_cached", "—"), len(RB.rerun_state(d)["rounds"]), len(rows_) - len(kept)))
    inv = sorted((LB.OUT / "eval" / "_invalid").glob("*/*/*/summary.json"))
    for sp in inv:
        sm_ = json.loads(sp.read_text(encoding="utf-8"))
        L.append("- 作废：`%s`：出错题 %s；阅读调用 %s（命中缓存 %s）。" % (sp.parent.relative_to(REPO), sm_.get("questions_with_errors", "—"), sm_.get("reader_calls", "—"), sm_.get("reader_cached", "—")))
    L.append("")
    cs = H.costs(LF.cost_parts())
    agg = {}
    for name, p, _pr in LF.cost_parts():
        if p.exists():
            a = attempt_totals(p)
            x = agg.setdefault(name, Counter())
            for k in ("calls", "cached", "prompt_tokens", "completion_tokens"):
                x[k] += a[k]
    tm = [json.loads(x) for x in open(LB.OUT / "timing.jsonl", encoding="utf-8")] if (LB.OUT / "timing.jsonl").exists() else []
    L += ["## 6. 调用、token、费用与耗时（只计方案 B 的调用）", "", "| 项 | 调用（未命中缓存 / 命中缓存） | 输入 / 输出 token | 费用 |", "|---|---|---|---|"]
    for name, usd in cs.items():
        x = agg.get(name, Counter())
        L.append("| %s | %d / %d | %d / %d | $%.4f |" % (name, x["calls"] - x["cached"], x["cached"], x["prompt_tokens"], x["completion_tokens"], usd))
    inv_s = [(p.parent.relative_to(LB.OUT / "eval" / "_invalid"), float(json.loads(p.read_text(encoding="utf-8")).get("seconds") or 0))
             for p in sorted((LB.OUT / "eval" / "_invalid").glob("*/*/*/summary.json"))]
    tot = sum(t["seconds"] for t in tm) + sum(s for _p, s in inv_s)
    L += ["| **合计** | | | **$%.4f** |" % sum(cs.values()), "",
          "各阶段墙钟：" + "；".join("%s %.2f 小时" % (t["stage"], t["seconds"] / 3600) for t in tm
                               ) + "".join("；作废的评测 %s %.2f 小时" % (p, s / 3600) for p, s in inv_s) + "；合计 %.2f 小时。" % (tot / 3600), "",
          "向量编码（重建改动边与新节点）经调用缓存的嵌入端点，不计入上表。运行日志：`runs/locomo/planB/run.log`、`chain.log`。"]
    LB.REP.parent.mkdir(parents=True, exist_ok=True)
    LB.REP.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", LB.REP, len(L), "lines")


def paper_table():
    """Only reports/paper/main_table_locomo.csv and its sources, with the DeepRefine runs of deeprefine_runs."""
    import deeprefine_runs as DRR
    DRR.patch("locomo")
    base = LR.ctx
    LR.ctx = lambda: DRR.corrections(base(), "locomo")
    res, _cats, missing = downstream()
    main_table(res)
    if DRR.NEW:
        LF.CSV_SRC.write_text(LF.CSV_SRC.read_text(encoding="utf-8").replace("## 口径\n", "- %s\n\n## 口径\n" % DRR.NOTE, 1).replace("base / q / gr 的评测输出", "base / gr 的评测输出"), encoding="utf-8")
    print("wrote", LF.CSV, "missing corrections", missing)


if __name__ == "__main__":
    paper_table()
