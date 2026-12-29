"""Report of experiments/locomo_full.py (offline): reports/locomo/full.md, reports/paper/main_table_locomo.csv and its sources.

    PYTHONPATH=src:third_party:experiments python experiments/locomo_full.py report

Downstream statistics as graphrefine.stats_ds / four_retrievers: rows corrected by fix_report.Ctx (every run's reader
corrections and equiv-v1 judgments, with this run's post store; the LoCoMo questions added to fix_rerun.qindex); failed
(question, retriever) pairs dropped (pooled.scores_dropped); topN 10 judged right by EM or equiv-v1, topN 20 by EM;
per question pooled F1 over the listed retrievers; ΔF1 = the mean per question difference (questions both sides have);
10000 paired bootstrap resamples (seed 2026), the paired permutation test (10000 sign flips, seed 2026)."""
from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np

from qcover import config

REPO = config.REPO
REP = config.reports_dir() / "locomo" / "full.md"
sys.path.insert(0, str(REPO / "experiments"))
import locomo_full as LF  # noqa: E402

FOUR = ["SubgraphRetriever", "TogV3Retriever", "HippoRAGRetriever", "HippoRAG2Retriever"]
SG2 = "SubgraphRetriever"
PAIRS = [("V4-100", "original"), ("V4-100", "(Q-A)"), ("V4-100", "GraphRefine"), ("V4-100", "N1-100"), ("(Q-A)", "original"),
         ("GraphRefine", "original"), ("N1-100", "original")]
CAT_PAIRS = [("V4-100", "original"), ("V4-100", "(Q-A)")]
FOLDS = [("A", "A 500（(Q-A) 见过）"), ("B", "B 500（(Q-A) 没见过）"), ("all", "合并 1000")]
ORDER = ["original", "(Q-A)", "V4-100", "N1-100", "GraphRefine"]


def _jsonl(p):
    return LF._jsonl(p) if p.exists() else []


def dist(xs, f="%.0f"):
    xs = np.asarray(list(xs), dtype=float)
    if len(xs) == 0:
        return "—"
    return " / ".join(f % v for v in (xs.min(), np.median(xs), xs.mean(), xs.max()))


# ---------------------------------------------------------------- downstream
def ctx():
    import batch_nq as N
    import fix_report as FRP
    LF.qindex_patch()
    cx = FRP.Ctx()
    cx.fix.update(N.n1_fixes(LF.POST))
    cx.jd.update(N.n1_judged(LF.POST))
    return cx


def downstream():
    import four_retrievers as FR
    import pooled as P
    from qcover.refine import guard_eval as GE
    cx = ctx()
    rows = {}
    for kg, n, _t, _r in LF.jobs():
        d = LF.eval_dir(kg, n)
        if (d / "summary.json").exists():
            rows[(LF.KLAB[kg], n)] = cx.corr(GE.read_results(d / "results.jsonl"), "%s %s" % (kg, n))
    sp = LF.split()
    ids = {"A": set(sp["A"]), "B": set(sp["B"]), "all": set(sp["A"]) | set(sp["B"])}
    meta = LF.qmeta()
    variants = [("topN 10 四检索器", "@10", FOUR), ("topN 10 五检索器", "@10", list(FR.RT10)), ("topN 20 ToG", "@20", ["TogV3Retriever"]),
                ("topN 20 SimpleGraph + ToG", "@20", list(FR.RT20)), ("Subgraph 2 跳", "@10_2hop", [SG2])]
    res = []

    def scores(n, rts, keep):
        out = {}
        for k in ORDER:
            r = rows.get((k, n))
            if r is not None:
                out[k] = P.scores_dropped({q: v for q, v in r.items() if q in keep}, rts, cx.right(10) if n != "@20" else None)[0]
        return out

    for fold, _lab in FOLDS:
        for vname, n, rts in variants:
            sc = scores(n, rts, ids[fold])
            f1 = {k: dict(n=len(q), f1=100 * float(np.mean(list(P.pooled(q, "f1").values()))) if q else float("nan"),
                          per=[100 * float(np.mean([q[x][rt]["f1"] for x in q])) if q else float("nan") for rt in rts]) for k, q in sc.items()}
            cmp = {"%s − %s" % (a, b): FR.stats(sc, a, b, rts) for a, b in PAIRS if a in sc and b in sc and sc[a] and sc[b]}
            res.append(dict(fold=fold, variant=vname, rts=rts, f1=f1, cmp=cmp))
    cats = []
    for fold, _lab in FOLDS:
        for c in (1, 2, 3, 4):
            keep = {q for q in ids[fold] if meta[q][0] == c}
            sc = scores("@10", FOUR, keep)
            f1 = {k: dict(n=len(q), f1=100 * float(np.mean(list(P.pooled(q, "f1").values()))) if q else float("nan")) for k, q in sc.items()}
            cmp = {"%s − %s" % (a, b): FR.stats(sc, a, b, FOUR) for a, b in CAT_PAIRS if a in sc and b in sc and len(sc[a]) > 1 and len(sc[b]) > 1}
            cats.append(dict(fold=fold, cat=c, f1=f1, cmp=cmp))
    missing = {k: v for k, v in cx.missing.items() if v}
    return res, cats, missing


def _cells(c):
    return "%d | %+.2f | [%+.2f, %+.2f] | %.3g | %d / %d" % (c["n"], c["mean"], c["lo"], c["hi"], c["perm"], c["up"], c["down"])


# ---------------------------------------------------------------- refine statistics
def refine_stats(rd, its):
    recs = _jsonl(rd / "queries.jsonl")
    if not recs:
        return None
    lim = {it["key"]: it["max_edits"] for it in its}
    st = Counter(e.get("status") for r in recs for e in r["edits"])
    oc = Counter(e.get("outcome") for r in recs for e in r["edits"] if e.get("status") == "ok")
    return dict(batches=len(recs), calls=sum(r["llm_calls"] for r in recs), truncated=sum(1 for r in recs if r.get("llm_truncated")),
                failed=sum(1 for r in recs if r.get("parse_status") != "ok"), at_limit=sum(1 for r in recs if len(r["edits"]) >= lim.get(r["qid"], 1 << 30)),
                proposed=sum(len(r["edits"]) for r in recs), status=dict(st), outcome={str(k): v for k, v in oc.items()},
                accepted=st.get("ok", 0), added=oc.get("added", 0), prompt=sum(r["prompt_tokens"] for r in recs), completion=sum(r["completion_tokens"] for r in recs))


def verdicts(p):
    return Counter(r.get("verdict") for r in _jsonl(p))


# ---------------------------------------------------------------- report
def report():
    import dense_v4 as D
    import heldout_half as H
    LF.v4()
    s = LF.sample()
    pi = LF.partition_info()
    e = json.loads((LF.OUT / "estimate.json").read_text(encoding="utf-8")) if (LF.OUT / "estimate.json").exists() else None
    sp = LF.split()
    L = ["# LoCoMo 全流程（方案 A）", "",
         "代码：`experiments/locomo_full.py`（流程）、`experiments/locomo_report.py`（本报告）；结果在 `runs/locomo/full/`（git 忽略）。只列数字，不作结论。", "",
         "## 设定", "",
         "- KG：原 KG（`data/kg/kg_locomo.pkl`，不用全量抽取运行重建的版本），w(E) = %.0f；σ(e) 用全量抽取记录（`reports/locomo/stage1.md`）。" % pi["w_E"],
         "- 题集：locomo.json 前 1000 题（`data/benchmarks/locomo_1000.jsonl`，_id = locomo-<序号>），按已保存的切分 A %d / B %d（`runs/locomo/split.json`）。" % (len(sp["A"]), len(sp["B"])),
         "- 中枢：现有规则（H_rel+lit，阈值 = 加权度第 99 百分位 = 6），%d 个中枢；说话人不加入中枢。" % pi["H"],
         "- 区域数：N = %d（B = %d，非空区域 %d，Cov %.4f）。理由：LoCoMo 的 KG 只有约 7600 条边，按 N = 500 划分时每区域约 4 个三元组、Cov 0.275；N = 100 时每区域约 70 个三元组，"
         "与 2wiki / HotpotQA 主实验的区域规模相近，且 refine 调用次数少于 Q-Refine 的 500 次（`reports/locomo/coverage.md`）。" % (LF.TARGET_N, pi["B"], pi["nonempty"], pi["cov"]),
         "- 段落：按来源段落（provenance σ(e)）分配。每个区域的候选段落为区域内三元组（含中枢三元组）的来源记录并集；排序为各小组锚点的来源记录在前（按小组顺序；锚点的来源记录 = 以锚点为一端的区域三元组的来源，语料顺序），"
         "其余按语料顺序；上限 1500 词，放不下的段落跳过（multihop_pilot.cap，同现有规则）。没有来源的 27 条边不参与段落分配（仍在区域三元组中）。小组的焦点段落 = 锚点的第一条来源记录。2wiki / HotpotQA 的段落代码未改。",
         "- 第二层：b = 5（dense_v4.region_groups：区域每个连通分量内 hybrid_partition，中枢负载截到 5），锚点 two_level.group_anchor（中枢与字面量除外），无可选锚点的小组跳过。",
         "- V4-100：defect-gen-dense-v2 出题（每小组一次调用，16 并发），组内逐字去重；defect-check-v1 抽查；batch-v3-direct refine（每区域一批，8 并发），写入规则同 V4（同义判重为无变化、不同关系合并、replace 经 old_fact 校验、证据逐字引用段落）；"
         "输出上限 %d；改动上限 min(%d, max(30, n))（n = 该区域去重后题数）；流式读取（无数据 %d 秒 / 总 %d 秒）。" % (LF.MAX_OUT, LF.CAP_HI, LF.REFINE_STREAM_IDLE, LF.REFINE_HTTP_TIMEOUT),
         "- N1-100：同区域、段落、三元组、写入规则与输出上限；prompt 用 batch-v3-direct-noq（不输入题目）；每区域改动上限沿用 V4-100 同区域的上限。",
         "- (Q-A)：与 2wiki / HotpotQA 的 (Q) 相同的逐题 DeepRefine 流程（two_level.refine_one，design bench：逐题、从 original 副本按题序累积、只插入、关系修正按 old_fact），只用 A 的 500 题（文件顺序），"
         "original_chunk = 该题的 context（LoCoMo 的 context 只有 evidence 对话轮）；edit-v1 抽查全部改动中随机 50 条。",
         "- GraphRefine：`experiments/graphrefine.py` 原实现（逐三元组、来源段落为文档、温度 0、公式 11–13 写回、自环原样保留），并发 16；分层编辑精度 DELETE / FIX / REWRITE 各 30 条。",
         "- 评测：每个 KG 在 1000 题上各评测一次（A、B 为子集）：topN 10 五检索器、topN 20 SimpleGraph + ToG、Subgraph 2 跳（num_hop = 2）；读者修正 + equiv-v1（topN 20 判对按 EM）；失败调用重跑至多 3 轮，仍失败的剔除；"
         "逐题合并；10000 次配对 bootstrap（种子 2026）；置换检验 10000 次。读者模型同主表（QCOVER_PAPER_READER）。",
         "- 未新增 `configs/datasets/locomo.yaml`：各进程在导入时补 LoCoMo 的 dataset spec；defect_q / weak_full / action_v2 / dense_v4 / batch_nq 接受 DQ_SETTING=locomo（2wiki / HotpotQA 的行为不变）。", ""]
    if e:
        L += ["## 0. 运行前估计（预算守卫 $%.2f）" % e["limit"], "", "| 步骤 | 费用 | 耗时（小时） |", "|---|---|---|"]
        for name, usd, h in e["rows"]:
            L.append("| %s | $%.4f | %.2f |" % (name, usd, h))
        L += ["| **合计** | **$%.2f**（上界 ×1.3：$%.2f） | **%.1f**（上界 ×1.3：%.1f） |" % (e["total"], e["upper"], e["hours"], e["hours_upper"]), "",
              "估计依据：出题按 HotpotQA V4-472 每个 prompt 字符的输入 token（%.3f）与每次调用的输出 token（%.0f）；refine 输入按每字符 token（%.3f），题数按每小组 %.2f 题估，"
              "输出每批 = min(%d, 每单位改动上限的输出 token %.1f × 该批上限)，耗时按 V4-472 流式设置后每批 %.0f 秒 / %.0f 输出 token 缩放、8 并发；old_fact 按每输出 token 费用；"
              "N1 输入 × 去掉题目后的上下文占比 %.3f；(Q-A) 按 HotpotQA (Q) 每题费用（全部调用计价）× 500；GraphRefine 与评测同 `reports/locomo/stage1.md` §7（评测取两数据集中较高者）。" % (
                  e["rates"]["gen_in_per_char"], e["rates"]["gen_out_per_call"], e["rates"]["in_rate"], e["rates"]["per_group"], LF.MAX_OUT, e["rates"]["kappa"],
                  e["rates"]["batch_seconds"], e["rates"]["batch_out"], e["refine"]["context_share"]), ""]
    # 1. regions
    text = __import__("defect_q").text_dict()
    rg = [s["reg"][str(r)] for r in s["regions"]]
    sm = D.summary(s)
    L += ["## 1. 区域与小组", "", "| 项 | 数值 |", "|---|---|",
          "| B / 区域 / 非空区域 | %d / %d / %d |" % (pi["B"], pi["regions"], pi["nonempty"]),
          "| m′ / w(Cut) / Cov | %.0f / %.0f / %.4f |" % (pi["m_prime"], pi["cut"], pi["cov"]),
          "| 负载（最小 / 中位数 / 最大，非空区域） | %.0f / %.1f / %.0f |" % (pi["load_min"], pi["load_median"], pi["load_max"]),
          "| refine 批数（有可选锚点小组的区域） | %d |" % sm["regions"],
          "| 每区域三元组（最小 / 中位数 / 均值 / 最大；合计） | %s；%d |" % (dist(len(x["edges"]) for x in rg), sum(len(x["edges"]) for x in rg)),
          "| 每区域候选段落（同上） | %s |" % dist(x["own"] + x["assigned"] for x in rg),
          "| 每区域段落（1500 词截断后） / 词数 | %s / %s |" % (dist(len(x["passages"]) for x in rg), dist(sum(len(text[t].split()) for t in x["passages"]) for x in rg)),
          "| 截断掉的段落 / 被截断的区域 | %d / %d |" % (sum(len(x["left_out"]) for x in rg), sum(1 for x in rg if x["left_out"])),
          "| 区域三元组中无来源的边 | %d |" % sum(x["no_source"] for x in rg),
          "| 有三元组的 b = 5 小组 / 无可选锚点（跳过） / 出题小组 | %d / %d / %d |" % (sm["with_triples"], sm["skipped_no_anchor"], sm["groups"]),
          "| 每区域小组（最小 / 中位数 / 均值 / 最大） | %s |" % dist(len(x["groups"]) for x in rg),
          "| 锚点无来源记录（焦点段落为空）的小组 | %d |" % s["checks"].get("no_focus_passage", 0), ""]
    # 2. generation
    gd = LF.gen_dir()
    if (gd / "questions_dedup.jsonl").exists():
        gg = _jsonl(gd / "gen_groups.jsonl")
        q0, q1 = _jsonl(gd / "questions.jsonl"), _jsonl(gd / "questions_dedup.jsonl")
        tot, usd = __import__("graphrefine").attempts_cost([gd / "gen" / "attempts.jsonl"])
        kinds = Counter(x["kind"] for x in gg)
        per = Counter((q["region"], q["group"]) for q in q1)
        chk = _jsonl(gd / "check.jsonl")
        L += ["## 2. 出题（defect-gen-dense-v2）", "", "| 项 | 数值 |", "|---|---|",
              "| 小组 / 调用（未命中缓存 / 命中缓存） | %d / %d / %d |" % (len(gg), tot["calls"] - tot["cached"], tot["cached"]),
              "| 输入 / 输出 token | %d / %d |" % (tot["prompt_tokens"], tot["completion_tokens"]),
              "| 调用失败 / 完全没有输出 / 只标「无缺陷」/ 输出被截断的小组 | %d / %d / %d / %d |" % (
                  sum(1 for x in gg if x["status"] != "ok"), kinds.get("no_output", 0), kinds.get("none", 0), sum(1 for x in gg if x.get("finish_reason") == "length")),
              "| 题数 去重前 / 去重后（组内重复） | %d / %d（%d，%.1f%%） |" % (len(q0), len(q1), len(q0) - len(q1), 100.0 * (len(q0) - len(q1)) / max(len(q0), 1)),
              "| 去重后：missing / wrong / none | %s |" % " / ".join(str(sum(1 for q in q1 if q["defect"] == k)) for k in ("missing", "wrong", "none")),
              "| 出到题的小组（去重后 ≥ 1 题） | %d / %d |" % (len(per), len(gg)),
              "| 每小组题数 去重后（最小 / 中位数 / 均值 / 最大，出题小组） | %s |" % dist([per.get((x["region"], x["group"]), 0) for x in gg], "%.2f"),
              "| 每区域题数 去重后（最小 / 中位数 / 均值 / 最大） | %s |" % dist(Counter(q["region"] for q in q1).values()),
              "| 费用 | $%.4f |" % usd, ""]
        if chk:
            L += ["缺陷题抽查（defect-check-v1，每侧随机 30 道缺陷题，种子 2026；只给区域三元组）：LoCoMo 没有 (F) 题，全部小组都是「新加入」，原有一侧为 0 道。", "",
                  "| 侧 | 抽查 | missing / wrong / gives / 无判定 | 判为缺陷（missing 或 wrong） |", "|---|---|---|---|"]
            for sd in ("old", "new"):
                xs = [x for x in chk if x["side"] == sd]
                L.append("| %s | %d | %s | %s |" % ("原有" if sd == "old" else "新加入", len(xs), " / ".join(str(sum(1 for x in xs if x["verdict"] == v)) for v in ("missing", "wrong", "gives", None)),
                                                    "%d（%.1f%%）" % (sum(1 for x in xs if x["verdict"] in ("missing", "wrong")), 100.0 * sum(1 for x in xs if x["verdict"] in ("missing", "wrong")) / len(xs)) if xs else "—"))
            L.append("")
    # 3. refine V4 / N1
    its4 = LF.v4().items(s, None, LF.G) if (gd / "questions_dedup.jsonl").exists() else []
    r4 = refine_stats(LF.rdir("V4-100"), its4)
    r1 = refine_stats(LF.rdir("N1-100"), [dict(it, key="%s-r%d" % (LF.G1, it["meta"]["region"])) for it in its4])
    if r4 or r1:
        L += ["## 3. refine（V4-100 / N1-100）", "", "| 项 | V4-100 | N1-100 |", "|---|---|---|"]

        def row(name, f):
            L.append("| %s | %s | %s |" % (name, f(r4) if r4 else "—", f(r1) if r1 else "—"))
        row("批数 / refine 调用（含解析重试）", lambda r: "%d / %d" % (r["batches"], r["calls"]))
        row("输出被截断的批 / 无可解析回复的批", lambda r: "%d / %d" % (r["truncated"], r["failed"]))
        row("提出改动数达到改动上限的批", lambda r: "%d" % r["at_limit"])
        row("提出 / 被接受 / 新增边", lambda r: "%d / %d / %d" % (r["proposed"], r["accepted"], r["added"]))
        row("被接受的结果：新增 / 同义无变化 / 关系合并 / 关系替换（replace 类）/ 其他无变化", lambda r: "%d / %d / %d / %d / %d" % (
            r["outcome"].get("added", 0), r["outcome"].get("noop_synonym", 0), r["outcome"].get("merge", 0),
            sum(r["outcome"].get(k, 0) for k in ("replace", "replaced", "replaced_existing")), r["outcome"].get("None", 0)))
        row("被拒：超过上限 / 证据不符 / old_fact 判定 / 其他", lambda r: "%d / %d / %d / %d" % (
            r["status"].get("over_limit", 0), r["status"].get("bad_evidence", 0), r["status"].get("old_not_wrong", 0),
            sum(v for k, v in r["status"].items() if k not in ("ok", "over_limit", "bad_evidence", "old_not_wrong"))))
        row("输入 / 输出 token", lambda r: "%d / %d" % (r["prompt"], r["completion"]))
        vv = [verdicts(LF.V4OUT / LF.G / "edit_judge.jsonl"), verdicts(LF.N1OUT / LF.G1 / "edit_judge.jsonl")]
        L.append("| 编辑精度（edit-v1-nq，被接受改动随机 50 条，种子 2026）：correct / incorrect / unknown | %s |" % " | ".join(
            "%d / %d / %d（%.1f%%）" % (v.get("correct", 0), v.get("incorrect", 0), v.get("unknown", 0), 100.0 * v.get("correct", 0) / max(sum(v.values()), 1)) if v else "—" for v in vv))
        L.append("")
        for lab, p in (("V4-100", LF.V4OUT / LF.G / "alignment.json"), ("N1-100", LF.N1OUT / LF.G1 / "alignment.json")):
            if p.exists():
                a = json.loads(p.read_text(encoding="utf-8"))
                L.append("- %s 向量对齐校验：edge_list %d、向量行 %d、faiss %d、KG 关系边 %d；新增 / 改动边 %d 条，最大绝对差 %.2e；%s。" % (
                    lab, a["edge_list"], a["rows"], a["faiss"], a["kg_relation_edges"], a["changed"], a["max_abs_diff"], "通过" if a["ok"] else "未通过"))
        L.append("")
    # 4. GraphRefine
    GR = LF.gr()
    dn = GR.OUT / "locomo" / "full" / "done.json"
    if dn.exists():
        D_ = json.loads(dn.read_text(encoding="utf-8"))
        calls = _jsonl(GR.OUT / "locomo" / "full" / "calls.jsonl")
        ops = Counter()
        pst = Counter()
        for r in calls:
            if r["status"] == "ok":
                ps, pa, _e = GR.parse(r["raw"])
                pst[ps] += 1
                if pa:
                    ops[pa["op"]] += 1
        tot, usd = GR.attempts_cost([GR.OUT / "locomo" / "full" / "llm_attempts.jsonl"])
        wb = D_["write_back"]
        L += ["## 4. GraphRefine", "", "| 项 | 数值 |", "|---|---|",
              "| 三元组（调用数）/ edge_list / 自环（不处理） | %d / %d / %d |" % (D_["n"], D_["edge_list"], D_["self_loops"]),
              "| 调用成功 / 解析：严格 / 宽松 / 按格式拆分 / 失败 | %d / %s |" % (sum(1 for r in calls if r["status"] == "ok"), " / ".join(str(pst.get(k, 0)) for k in ("ok", "ok_lenient", "ok_split", "fail"))),
              "| **KEEP / DELETE / FIX / REWRITE** | %s |" % " / ".join("%d（%.1f%%）" % (ops[o], 100.0 * ops[o] / max(sum(ops.values()), 1)) for o in GR.OPS),
              "| 写回后关系边 / 新建节点 / 改变的边 | %d / %d / %d |" % (wb["triples"], wb["new_nodes"], wb["changed_edges"]),
              "| 对齐校验 | %s |" % ("通过" if wb["alignment"]["ok"] else "未通过"),
              "| 并发（设定 / 结束 / 峰值）；墙钟（调用 / 重建） | %d / %d / %d；%.0f 秒 / %.0f 秒 |" % (D_["calls"]["workers_start"], D_["calls"]["workers_end"], D_["calls"]["peak_in_flight"], D_["wall_s"], D_["rebuild_s"]),
              "| 限流（429）/ 超时 | %d / %d |" % (D_["calls"]["transport"].get("rate_limited", 0), D_["calls"]["transport"].get("timeout", 0)),
              "| 调用（未命中缓存 / 命中缓存）；输入 / 输出 token；费用 | %d / %d；%d / %d；$%.4f |" % (tot["calls"] - tot["cached"], tot["cached"], tot["prompt_tokens"], tot["completion_tokens"], usd), ""]
        ej = _jsonl(GR.OUT / "locomo" / "edit_judge" / "edit_judge.jsonl")
        if ej:
            L += ["分层编辑精度（DELETE：edit-v1-nq-del「原三元组不被来源段落支持或有误」；FIX / REWRITE：edit-v1-nq「修正后的三元组被来源段落支持」；各随机 30 条，种子 2026）：", "",
                  "| 操作 | 可抽总数 | 判定数 | correct / incorrect / unknown | 精度 |", "|---|---|---|---|---|"]
            for op in ("DELETE", "FIX", "REWRITE"):
                rs = [r for r in ej if r["op"] == op]
                c = Counter(r["verdict"] for r in rs)
                L.append("| %s | %d | %d | %d / %d / %d | %s |" % (op, rs[0]["pool"] if rs else 0, len(rs), c["correct"], c["incorrect"], c["unknown"],
                                                                 "%.1f%%" % (100.0 * c["correct"] / len(rs)) if rs else "—"))
            L.append("")
    # 5. (Q-A)
    qr = _jsonl(LF.q_rdir() / "queries.jsonl") if LF.q_rdir().exists() else []
    if qr:
        HF, _M = LF.q_setup()
        ch = HF.q_changes()
        v = verdicts(LF.QDIR / "edit_judge.jsonl")
        tot, usd = __import__("graphrefine").attempts_cost([LF.q_rdir() / "llm_attempts.jsonl"])
        L += ["## 5. (Q-A) refine", "", "| 项 | 数值 |", "|---|---|",
              "| 题数 / 出错 | %d / %d |" % (len(qr), sum(1 for r in qr if r.get("error"))),
              "| 触发（第一步判为答不出） | %d |" % sum(1 for r in qr if r.get("answerable_first") is False),
              "| 改动：新增边 / 关系修正 | %d / %d |" % (sum(1 for c in ch if c[2] == "insert"), sum(1 for c in ch if c[2] != "insert")),
              "| DeepRefine 调用（未命中缓存 / 命中缓存）；输入 / 输出 token | %d / %d；%d / %d |" % (tot["calls"] - tot["cached"], tot["cached"], tot["prompt_tokens"], tot["completion_tokens"]),
              "| 编辑精度（edit-v1，全部改动随机 50 条，种子 2026）：correct / incorrect / unknown | %s |" % (
                  "%d / %d / %d" % (v.get("correct", 0), v.get("incorrect", 0), v.get("unknown", 0)) if v else "—"), ""]
    # 6. downstream
    if any((LF.eval_dir(kg, n) / "summary.json").exists() for kg, n, _t, _r in LF.jobs()) and LF.post_done():
        import four_retrievers as FR4
        res, cats, missing = downstream()
        L += ["## 6. 下游（读者修正 + equiv-v1）", "",
              "F1 = 读者修正后 F1；逐题合并 = 每题对所列检索器等权平均后取均值（只取所列检索器都有结果的题）；Δ 为逐题差均值（百分点）；95% 区间为 bootstrap；p 为置换检验；变好 / 变差 = 逐题差 > 0 / < 0 的题数。", ""]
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
                    L.append("| %s | %s | %s | %s |" % (flab, k, _cells(c), " / ".join("%+.2f" % x for x in c["per"])))
            L.append("")
        L += ["### 按题目类别（topN 10 四检索器逐题合并）", "", "类别编号同 `reports/locomo/stage1.md` §3（1 multi-hop、2 temporal、3 / 4 官方代码未命名；类别 5 只有 2 题，不单列）。", "",
              "| 题集 | 类别 | 题数 | original | (Q-A) | V4-100 | V4-100 − original（Δ，区间，p） | V4-100 − (Q-A)（Δ，区间，p） |", "|---|---|---|---|---|---|---|---|"]
        for c in cats:
            f = c["f1"]

            def cm(key):
                x = c["cmp"].get(key)
                return "%+.2f [%+.2f, %+.2f] p %.3g" % (x["mean"], x["lo"], x["hi"], x["perm"]) if x else "—"
            L.append("| %s | %d | %s | %s | %s | %s | %s | %s |" % (dict(FOLDS)[c["fold"]], c["cat"], f.get("V4-100", {}).get("n", 0),
                                                              *("%.2f" % f[k]["f1"] if k in f and f[k]["n"] else "—" for k in ("original", "(Q-A)", "V4-100")),
                                                              cm("V4-100 − original"), cm("V4-100 − (Q-A)")))
        L += ["", "读者修正找不到修正回复的输出数：%s。" % ("；".join("%s %d" % kv for kv in missing.items()) or "0"), ""]
        # the main-table csv now comes from plan B (experiments/locomo_b_report.py, ours = V4-500B); main_table() is kept
        L += ["主表行：`reports/paper/main_table_locomo.csv` 的 ours 一行已改为方案 B 的 V4-500B（`reports/locomo/planB.md`）；"
              "V4-100 的数值作为附注保留在 `reports/paper/main_table_locomo_sources.md`。", ""]
    # 7. eval records
    import pooled as P
    import retrieval_budget as RB
    L += ["## 7. 评测运行记录", ""]
    for kg, n, _t, r in LF.jobs():
        d = LF.eval_dir(kg, n)
        if (d / "summary.json").exists():
            sm_ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
            from qcover.refine import guard_eval as GE
            rows_ = GE.read_results(d / "results.jsonl")
            kept = P.drop_failed(rows_, list(r))[0]
            L.append("- %s bench%s：`%s`；题数 %d；阅读调用 %s（命中缓存 %s）；重跑轮次 %d；仍有失败调用而剔除的题 %d。" % (
                LF.KLAB[kg], n, d.relative_to(REPO), len(rows_), sm_.get("reader_calls", "—"), sm_.get("reader_cached", "—"),
                len(RB.rerun_state(d)["rounds"]), len(rows_) - len(kept)))
    inv = sorted((LF.OUT / "eval" / "_invalid").glob("*/*/*/summary.json"))
    if inv:
        L += ["", "作废的评测（有出错调用而整体作废，移到 `runs/locomo/full/eval/_invalid/<时间>/` 后从缓存重跑；其调用计入 §8）："]
        for sp in inv:
            sm_ = json.loads(sp.read_text(encoding="utf-8"))
            L.append("- `%s`：出错题 %s；阅读调用 %s（命中缓存 %s）。" % (
                sp.parent.relative_to(REPO), sm_.get("questions_with_errors", "—"), sm_.get("reader_calls", "—"), sm_.get("reader_cached", "—")))
        L += ["", "N1-100 bench@10 运行中途关机（2026-11-25 19:48 开始，约 20:01 关机）。关机时写入的 26 个调用缓存文件为 0 字节（读者 13、嵌入 13），"
              "读到它们的 11 个请求每次立即解析失败（JSONDecodeError），前两次重跑因此作废；19:55–20:05 写入的 5523 个缓存文件逐个校验，只有这 26 个无效，"
              "已移到 `runs/cache/_corrupt_20261126-003501/`（未删除），第三次运行通过。上表 N1-100 bench@10 为第三次运行（几乎全部命中缓存）；§8 的墙钟只计最后一次运行。"]
    L.append("")
    # 8. money and time
    cs = H.costs(LF.cost_parts())
    tm = [json.loads(x) for x in open(LF.OUT / "timing.jsonl", encoding="utf-8")] if (LF.OUT / "timing.jsonl").exists() else []
    L += ["## 8. 调用、token、费用与耗时", "", "| 项 | 调用（未命中缓存 / 命中缓存） | 输入 / 输出 token | 费用 |", "|---|---|---|---|"]
    from qcover.refine.rag_eval import attempt_totals
    agg = {}
    for name, p, _pr in LF.cost_parts():
        if p.exists():
            a = attempt_totals(p)
            x = agg.setdefault(name, Counter())
            for k in ("calls", "cached", "prompt_tokens", "completion_tokens"):
                x[k] += a[k]
    for name, usd in cs.items():
        x = agg.get(name, Counter())
        L.append("| %s | %d / %d | %d / %d | $%.4f |" % (name, x["calls"] - x["cached"], x["cached"], x["prompt_tokens"], x["completion_tokens"], usd))
    L += ["| **合计** | | | **$%.4f** |" % sum(cs.values()), "",
          "各阶段墙钟：" + "；".join("%s %.2f 小时" % (t["stage"], t["seconds"] / 3600) for t in tm) + "；合计 %.2f 小时。" % (sum(t["seconds"] for t in tm) / 3600), "",
          "向量编码（重建改动边与新节点）经调用缓存的嵌入端点，不计入上表。运行日志：`runs/locomo/full/run.log`、`chain.log`。"]
    REP.parent.mkdir(parents=True, exist_ok=True)
    REP.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[-40:]))


def main_table(res):
    """reports/paper/main_table_locomo.csv: retriever, method, locomo_seen (A), locomo_unseen (B)."""
    by = {(r["fold"], r["variant"]): r for r in res}
    meth = [("base", "original"), ("q", "(Q-A)"), ("ours", "V4-100"), ("gr", "GraphRefine")]
    rows = [("Subgraph", "topN 10 四检索器", 0), ("ToG", "topN 10 四检索器", 1), ("HippoRAG", "topN 10 四检索器", 2), ("HippoRAG2", "topN 10 四检索器", 3),
            ("ToG (top-20)", "topN 20 ToG", 0), ("Subgraph (2-hop)", "Subgraph 2 跳", 0)]
    out = ["retriever,method,locomo_seen,locomo_unseen"]
    src = []
    for lab, var, j in rows:
        for m, k in meth:
            a, b = by[("A", var)]["f1"].get(k), by[("B", var)]["f1"].get(k)
            out.append("%s,%s,%s,%s" % (lab, m, "%.2f" % a["per"][j] if a else "", "%.2f" % b["per"][j] if b else ""))
            src.append((lab, m, k, var, a["n"] if a else 0, b["n"] if b else 0))
    LF.CSV.write_bytes(("\r\n".join(out) + "\r\n").encode("ascii"))
    L = ["# 论文主表 LoCoMo 行的数据来源", "",
         "生成：`experiments/locomo_report.py`（`experiments/locomo_full.py report`，只读评测输出，不调用 API）；csv：`reports/paper/main_table_locomo.csv`；完整结果 `reports/locomo/full.md` §6。", "",
         "## 口径", "",
         "- 每格 = 该 KG 在该题集上单检索器的读者修正后 F1 × 100（两位小数）；读者修正 + equiv-v1 同主表（topN 10 判对按 EM 或 equiv-v1，topN 20 按 EM）。",
         "- 题集：locomo.json 前 1000 题（`data/benchmarks/locomo_1000.jsonl`）按 `runs/locomo/split.json` 切分：locomo_seen = A 500（(Q-A) refine 用过），locomo_unseen = B 500。",
         "- topN 10 的四行（Subgraph、ToG、HippoRAG、HippoRAG2）只取四个检索器都有结果的题（失败调用重跑至多 3 轮后仍失败的（题, 检索器）对所在的题剔除），四行同一组题；ToG (top-20) 只取 ToG topN 20 有结果的题；Subgraph (2-hop) 只取 2 跳 Subgraph 有结果的题。",
         "- method：base = original（原 KG）；q = (Q-A)（逐题 DeepRefine，A 500 题）；ours = V4-100；gr = GraphRefine。设定见 `reports/locomo/full.md`。", "",
         "## 逐格来源", "", "| retriever | method | KG | 题集变体 | A 题数 | B 题数 | 运行目录（results.jsonl） |", "|---|---|---|---|---|---|---|"]
    rev = {v: k for k, v in LF.KLAB.items()}
    for lab, m, k, var, na, nb in src:
        n = "@20" if "20" in var else "@10_2hop" if "2 跳" in var else "@10"
        L.append("| %s | %s | %s | %s | %d | %d | `%s` |" % (lab, m, k, var, na, nb, LF.eval_dir(rev[k], n).relative_to(REPO)))
    LF.CSV_SRC.write_text("\n".join(L) + "\n", encoding="utf-8")
