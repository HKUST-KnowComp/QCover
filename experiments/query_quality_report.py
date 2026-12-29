"""reports/paper/query_quality.md from runs/paper/query_quality/ (experiments/query_quality.py). Numbers only."""
from __future__ import annotations

import json
from collections import Counter

import query_quality as Q

# defect-check-v1 results quoted from the existing reports (item 2)
DEFECT_CHECK = {
    "2wiki": dict(src="`reports/dense_v4/2wiki.md` §3（V4-cap1）", note="V4-500-cap 的题沿用 V4-500 的出题；V4-500 未跑 defect-check（`reports/heldout/2wiki.md` 设置一节），"
                  "此处列同一出题 prompt（defect-gen-dense-v2）、同一小组规则的 V4-cap1（`runs/dense_v4`，B 不同）的抽查结果作参考",
                  rows=[("原有", 30, 15, 0, 15, 0), ("新加入", 30, 9, 1, 20, 0)]),
    "hotpotqa": dict(src="`reports/heldout/hotpotqa.md` §3（V4-472）", note="V4-472 自身的抽查",
                     rows=[("原有", 30, 21, 0, 9, 0), ("新加入", 30, 19, 0, 11, 0)]),
}


def _jsonl(p):
    return Q._jsonl(p)


def pct(a, b):
    return "%d / %d（%.2f%%）" % (a, b, 100.0 * a / b) if b else "%d / 0" % a


def ci(c):
    if not c or c.get("mean") is None:
        return "—"
    return "%+.2f [%+.2f, %+.2f]" % (c["mean"], c["lo"], c["hi"])


def load():
    D = {}
    for ds in Q.DATASETS:
        p = Q.OUT / ("%s.json" % ds)
        D[ds] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    return D


def judged(ds):
    p = Q.OUT / ds / "edit_judge.jsonl"
    return _jsonl(p) if p.exists() else None


def judge_cost(ds):
    from qcover.refine.rag_eval import attempt_totals
    p = Q.OUT / ds / "edit_judge" / "attempts.jsonl"
    if not p.exists():
        return None
    t = attempt_totals(p)
    pin, pout = Q.judge_price()
    return dict(t, usd=(t["prompt_tokens"] * pin + t["completion_tokens"] * pout) / 1e6)


def report():
    D = load()
    est = json.loads((Q.OUT / "estimate.json").read_text(encoding="utf-8")) if (Q.OUT / "estimate.json").exists() else None
    L = ["# Insight 2 / 3 补充：query 覆盖、query 产出、改动质量、剂量-反应、案例候选（2wiki、HotpotQA）", "",
         "代码：`experiments/query_quality.py`、`experiments/query_quality_report.py`；中间结果在 `runs/paper/query_quality/`（git 忽略）。只列数字，不作结论。LoCoMo 之后再补。", "",
         "- " + (Q.DRR.NOTE + "Q-Refine 即 DeepRefine；重跑没有关系修正，所以该层为 0。" if Q.DRR.NEW else "DeepRefine：重跑之前的运行。"),
         "- 方法：Ours = 2wiki V4-500-cap（`runs/v4cap/2wiki/V4c`）、HotpotQA V4-472（`runs/heldout/hotpotqa/V4-472/V4d`）；"
         "Q-Refine = 2wiki (Q-dev)（只在 dev 500 上 refine）、HotpotQA (Q-A)（只在 A 472 上 refine）；"
         "GraphRefine = 已有全量结果（`runs/graphrefine/<数据集>/full`）；original = 原始 KG。seen / unseen 题集同主表（2wiki dev 500 / test 500，HotpotQA A 472 / B 472）。",
         "- 原始 KG 三元组 = 实体间关系边、去自环、每个有向 (头, 尾) 一条（insight3_coverage.kg_triples，条数即 w(E)）；实体 = 原始 KG 的实体节点；σ(e) = 三元组的来源段落（qcover.refine.passages.TripleSources）。",
         "- gold 段落：同 `reports/paper/insight3_coverage.md`（supporting_facts 所指的 context 段落对应到语料段落：「标题: 正文」相同，否则按「标题:」前缀）。", ""]
    # 0. estimate
    L += ["## 0. 第 3 项费用估算（调用前）与实际", ""]
    if est:
        L += ["- 判定器 QCOVER_JUDGE（DeepSeek-V4.1-Flash，DeepInfra），单价 输入 $%.4g / 输出 $%.4g 每百万 token；已在调用缓存中的请求不计费。"
              "未缓存请求的输入 token 按字符数估算（缓存中同判定器回复的字符 / token 中位数，没有则 4 字符 / token），输出按已有 edit-v1-nq 判定的平均输出 %.0f token / 次。" % (
                  est["price_in"], est["price_out"], est["completion_per_call"]), "",
              "| 数据集 | 判定条数（按层） | 缓存命中 | 需调用 | 估计输入 / 输出 token | 估计 | 上界（×1.3） |", "|---|---|---|---|---|---|---|"]
        for ds, e in est["per_ds"].items():
            L.append("| %s | %s | %d | %d | %d / %d | $%.4f | $%.4f |" % (Q.TITLE[ds], "，".join("%s %d" % kv for kv in sorted(e["items"].items())), e["cached"], e["new"],
                                                                        e["prompt_tokens"], e["completion_tokens"], e["usd"], e["usd_upper"]))
        L += ["| 合计 | | | | | $%.4f | $%.4f |" % (est["usd"], est["usd_upper"]), "", "预算守卫 $%.0f：估计上界在守卫内，直接运行。" % est["limit"] if est["usd_upper"] <= est["limit"] else "预算守卫 $%.0f：估计上界超过守卫，未运行。" % est["limit"], ""]
    act = {ds: judge_cost(ds) for ds in Q.DATASETS}
    if any(act.values()):
        L += ["实际：%s。" % "；".join("%s %d 次调用（缓存命中 %d），输入 / 输出 token %d / %d，$%.4f" % (Q.TITLE[ds], a["calls"], a["cached"], a["prompt_tokens"], a["completion_tokens"], a["usd"])
                                         for ds, a in act.items() if a), ""]
    # 1. coverage
    L += ["## 1. query 覆盖（标题实体口径）", "",
          "- 合成 query（Ours）：交给 refine 的去重后题目（各批 batch_qids）；目标实体 = 题目所属小组的锚点（defect-gen-dense-v2 的输出不记录实体，故全部用锚点），按名字对应到 KG 实体。",
          "- 历史 query（Q-Refine）：refine 用的题（2wiki dev 500、HotpotQA A 472）；实体 = 名字与 gold 段落标题（supporting_facts 的标题，逐题去重）完全相同的 KG 实体；对应不上的标题另计。",
          "- 被关注次数 = 指向该实体的 query 数（一道题对同一实体只计一次）；分布对全部原始实体计；冗余度 = 被 ≥ 2 道 query 关注的实体 / 被关注实体。",
          "- refine 调用次数 = 运行记录 queries.jsonl 中 llm_calls 之和（Ours 每批一次调用，含截断 / 解析重试；Q-Refine 每题多轮）。", ""]
    for ds in Q.DATASETS:
        d = D[ds]
        if not d:
            continue
        s = Q.SETUP[ds]
        o, q = d["item1"]["ours"], d["item1"]["q"]
        L += ["### %s" % Q.TITLE[ds], "", "| 项 | Ours（%s） | Q-Refine（%s） |" % (s["ours_label"], s["q_label"]), "|---|---|---|",
              "| query 数 | %d（%d 批） | %d |" % (o["queries"], o["batches"], q["queries"]),
              "| refine 调用次数 | %d | %d |" % (o["calls"], q["calls"]),
              "| 目标实体对应不上 | 锚点对应不上 %d 道 | 标题 %d 个中对应不上 %d 个；没有任何对应实体的题 %d 道 |" % (o["anchor_unmatched"], q["titles"], q["titles_unmatched"], q["no_entity"]),
              "| 被关注（次数总和） | %d | %d |" % (o["attention_total"], q["attention_total"]),
              "| 被至少一道 query 关注的实体 / 全部实体 | %s | %s |" % (pct(o["attended"], o["entities"]), pct(q["attended"], q["entities"])),
              "| 关注次数分布：0 / 1 / 2–5 / >5（实体数） | %s | %s |" % tuple(" / ".join("%d" % x["dist"].get(k, 0) for k in ("0", "1", "2-5", ">5")) for x in (o, q)),
              "| 冗余度：被 ≥ 2 道关注 / 被关注实体 | %s | %s |" % (pct(o["multi"], o["attended"]), pct(q["multi"], q["attended"])), "",
              "关注次数最多的前 10 个实体（名字：次数）：", "",
              "- Ours：%s" % "；".join("%s：%d" % (n, c) for n, c in o["top"]),
              "- Q-Refine：%s" % "；".join("%s：%d" % (n, c) for n, c in q["top"]), ""]
    # 2. yield
    L += ["## 2. query 产出", "",
          "- 被接受改动：Ours = 状态 ok 且改动了 KG 的改动（outcome 为 added / merge / replace / replaced / replaced_existing；同义无变化 noop_synonym 不计），按改动所标的 qid 归属到题；"
          "Q-Refine = 逐题 refine 记录中 outcome 为 added 的 insert_edge，加该题 relation_updates 中 mode 为 replace / merge 的关系修正。", "",
          "| 数据集 | 方法 | query 数 | 带来 ≥ 1 条被接受改动的 query | 被接受改动 | 每道 query 平均被接受改动 |", "|---|---|---|---|---|---|"]
    for ds in Q.DATASETS:
        d = D[ds]
        if not d:
            continue
        s = Q.SETUP[ds]
        for lab, x in (("Ours（%s）" % s["ours_label"], d["item2"]["ours"]), ("Q-Refine（%s）" % s["q_label"], d["item2"]["q"])):
            L.append("| %s | %s | %d | %s | %d | %.3f |" % (Q.TITLE[ds], lab, x["queries"], pct(x["with_change"], x["queries"]), x["changes"], x["mean"]))
    L.append("")
    for ds in Q.DATASETS:
        if D[ds] and D[ds]["item2"]["ours"]["changes_without_qid"]:
            L.append("- %s Ours：qid 不在该批题号中的被接受改动 %d 条（未归属）。" % (Q.TITLE[ds], D[ds]["item2"]["ours"]["changes_without_qid"]))
    L += ["", "Ours 的缺陷题判真率（defect-check-v1，原有 / 新加入小组的缺陷题各随机 30 道，种子 2026，只给区域三元组；直接引用已有结果）：", "",
          "| 数据集 | 来源 | 侧 | 抽到 | missing | wrong | gives | 无法解析 | 判真率（missing 或 wrong） |", "|---|---|---|---|---|---|---|---|---|"]
    for ds in Q.DATASETS:
        dc = DEFECT_CHECK[ds]
        for side, n, m, w, g, u in dc["rows"]:
            L.append("| %s | %s | %s | %d | %d | %d | %d | %d | %s |" % (Q.TITLE[ds], dc["src"], side, n, m, w, g, u, pct(m + w, n)))
    L += [""] + ["- %s：%s。" % (Q.TITLE[ds], DEFECT_CHECK[ds]["note"]) for ds in Q.DATASETS] + [""]
    # 3. quality
    L += ["## 3. 改动质量（同一判定器，按操作分层）", "",
          "- 判定器：edit-v1-nq（`Insert the fact: (三元组)` 是否被所给段落支持；DELETE 用 edit-v1-nq-del），DeepSeek-V4.1-Flash，温度 0。段落 = refiner 当时拿到的段落：Ours 为该批（区域）的段落，Q-Refine 为该题的 original_chunk（10 段 context），GraphRefine 为该三元组的来源段落。",
          "- 抽样：每层随机 30 条（不足全取），种子 2026，每层单独一个随机数生成器。Ours：插入 = outcome added；替换 = insert 改写已有关系（outcome replace）与 replace 操作（replaced：删旧写新；replaced_existing：新事实已在、只删旧），判定写入的三元组。"
          "Q-Refine：插入 = outcome added 的 insert_edge；关系修正 = mode 为 replace / merge 的关系更新，判定 (头, 新关系, 尾)。GraphRefine：已有分层结果（`reports/graphrefine/graphrefine.md` §2），DELETE 判「原三元组不被支持或有误」。", ""]
    L += ["### 改动操作分布", "", "| 数据集 | 方法 | 分布 |", "|---|---|---|"]
    for ds in Q.DATASETS:
        d = D[ds]
        if not d:
            continue
        s = Q.SETUP[ds]
        op = d["item2"]["ours"]["ops"]
        rep = sum(op.get(k, 0) for k in Q.REPLACE)
        L.append("| %s | Ours（%s） | 插入 %d / 同义无变化 %d / 合并 %d / 替换 %d（insert 改关系 %d、replace 删旧写新 %d、replace 新事实已在 %d）；（被接受的改动，状态 ok） |" % (
            Q.TITLE[ds], s["ours_label"], op.get("added", 0), op.get("noop_synonym", 0), op.get("merge", 0), rep, op.get("replace", 0), op.get("replaced", 0), op.get("replaced_existing", 0)))
        qx = d["item2"]["q"]
        L.append("| %s | Q-Refine（%s） | 插入 %d / 关系修正 %d（replace %d、merge %d）；写入记录：%s |" % (
            Q.TITLE[ds], s["q_label"], qx["inserts"], qx["relation_fix"], qx["relation_modes"].get("replace", 0), qx["relation_modes"].get("merge", 0),
            "，".join("%s %d" % kv for kv in sorted(qx["writes"].items()))))
        g = d["gr"]["ops"]
        L.append("| %s | GraphRefine | KEEP %d / DELETE %d / FIX %d / REWRITE %d（共 %d 个三元组；无判定 %d；FIX / REWRITE 输出与输入相同 %d） |" % (
            Q.TITLE[ds], g.get("KEEP", 0), g.get("DELETE", 0), g.get("FIX", 0), g.get("REWRITE", 0), d["gr"]["n"], g.get("none", 0), d["gr"]["fix_rewrite_same"]))
    L += ["", "### 编辑精度", "", "| 数据集 | 方法 | 层 | 可抽总数 | 判定数 | correct / incorrect / unknown | 精度 |", "|---|---|---|---|---|---|---|"]
    for ds in Q.DATASETS:
        d = D[ds]
        if not d:
            continue
        s = Q.SETUP[ds]
        rows = judged(ds)
        for m, op, lab, pool in (("ours", "insert", "Ours（%s）" % s["ours_label"], "ours_insert"), ("ours", "replace", "Ours（%s）" % s["ours_label"], "ours_replace"),
                                 ("q", "insert", "Q-Refine（%s）" % s["q_label"], "q_insert"), ("q", "relation", "Q-Refine（%s）" % s["q_label"], "q_relation")):
            name = {"insert": "插入", "replace": "替换", "relation": "关系修正"}[op]
            if rows is None:
                L.append("| %s | %s | %s | %d | 未判定 | | |" % (Q.TITLE[ds], lab, name, d["pools"][pool]))
                continue
            rs = [r for r in rows if r["method"] == m and r["op"] == op]
            c = Counter(r["verdict"] for r in rs)
            L.append("| %s | %s | %s | %d | %d | %d / %d / %d | %s |" % (Q.TITLE[ds], lab, name, d["pools"][pool], len(rs), c["correct"], c["incorrect"], c["unknown"],
                                                                     "%.1f%%" % (100.0 * c["correct"] / len(rs)) if rs else "—"))
        for op in ("DELETE", "FIX", "REWRITE"):
            x = d["gr"]["strat"].get(op)
            if x:
                L.append("| %s | GraphRefine（已有结果） | %s | %d | %d | %d / %d / %d | %s |" % (Q.TITLE[ds], op, x["pool"], x["n"], x["correct"], x["incorrect"], x["unknown"],
                                                                                         "%.1f%%" % (100.0 * x["correct"] / x["n"]) if x["n"] else "—"))
    L.append("")
    for ds in Q.DATASETS:
        rows_r = [r for r in (judged(ds) or []) if r["method"] == "ours" and r["op"] == "replace"]
        rows_q = [r for r in (judged(ds) or []) if r["method"] == "q" and r["op"] == "relation"]
        if rows_r:
            L.append("- %s Ours 替换层按 outcome（correct / incorrect / unknown）：%s。" % (Q.TITLE[ds], "；".join(
                "%s %d / %d / %d" % ((k,) + tuple(sum(1 for r in rows_r if r["outcome"] == k and r["verdict"] == v) for v in ("correct", "incorrect", "unknown")))
                for k in Q.REPLACE if any(r["outcome"] == k for r in rows_r))))
        if rows_q:
            L.append("- %s Q-Refine 关系修正层按 mode（correct / incorrect / unknown）：%s。" % (Q.TITLE[ds], "；".join(
                "%s %d / %d / %d" % ((k,) + tuple(sum(1 for r in rows_q if r.get("mode") == k and r["verdict"] == v) for v in ("correct", "incorrect", "unknown")))
                for k in ("replace", "merge") if any(r.get("mode") == k for r in rows_q))))
    L.append("")
    # 4. dose-response
    L += ["## 4. 剂量-反应：收益是否只出现在 refine 碰到的地方", "",
          "- 只用 unseen 题（2wiki test 500、HotpotQA B 472）。ΔF1 = 该方法 − original，topN 10 四检索器（Subgraph、ToG、HippoRAG、HippoRAG2）逐题合并（读者修正 + equiv-v1，失败对剔除，同主表）；只取两边都有结果的题；95% 区间为 10000 次配对 bootstrap（种子 2026）。",
          "- 被碰到（严格）：该题 gold 段落中至少一段属于「该方法修改过的原始三元组的来源段落 σ(e)」或「该方法新增边的证据段落」。修改 = 删除、关系改变（合并 / 替换）、GraphRefine 的 DELETE / FIX / REWRITE（输出与输入相同的不算）。"
          "新增边的证据段落：Ours = 该改动所引的批内段落（P 编号）；Q-Refine 的改动不带段落，取该题 original_chunk 中同时含头、尾名字的段落（归一化子串），都不含则取含其一的段落，再没有则无；GraphRefine 只在 FIX / REWRITE 原三元组时写出新边，按原三元组的 σ(e)。"
          "Q-Refine 关系修正落在本次运行新增的边上时，同样按上述 original_chunk 规则取段落。",
          "- 被碰到（宽松）：该题 gold 段落抽出的原始三元组中至少一条出现在该方法某次 refine 调用的输入里（Ours / Q-Refine：`insight3_coverage.py` 从调用缓存取回的 prompt 三元组；GraphRefine：每个非自环三元组各调用一次，全部在输入里）。",
          "- 2wiki 另按 evidence 三元组：题目的某条 evidence 事实 (s, r, o) 两端与该方法写入或修改的某个三元组两端对上（归一化后互为子串，方向不限；写入 = 新增边、关系改变后的三元组，修改 = 被删 / 被改的原三元组）。", ""]
    for ds in Q.DATASETS:
        d = D[ds]
        if not d:
            continue
        s = Q.SETUP[ds]
        x = d["item4"]
        lab = {"q": "Q-Refine（%s）" % s["q_label"], "ours": "Ours（%s）" % s["ours_label"], "gr": "GraphRefine"}
        L += ["### %s（%s）" % (Q.TITLE[ds], s["unseen"]), "",
              "四检索器逐题合并 F1（unseen）：%s。gold 段落没有任何原始三元组的题 %d 道；没有对上 gold 段落的题 %d 道。" % (
                  "；".join("%s %.2f（%d 题）" % ({"base": "original"}.get(k, lab.get(k, k)), v["f1"], v["n"]) for k, v in x["f1"].items()), x["gold_no_triple"], x["gold_none"]),
              "被碰到的段落数（严格定义的段落集合）：Q-Refine %d，Ours %d，GraphRefine %d。" % (x["passages"]["q"], x["passages"]["ours"], x["passages"]["gr"]), "",
              "| 方法 | 定义 | 被碰到：题数 | 被碰到：ΔF1 [95% 区间]（计入题数） | 没被碰到：题数 | 没被碰到：ΔF1 [95% 区间]（计入题数） |", "|---|---|---|---|---|---|"]
        for m in ("q", "ours", "gr"):
            for dn, dl in (("strict", "严格"), ("loose", "宽松"), ("evidence", "evidence 三元组")):
                r = x["res"][m].get(dn)
                if not r:
                    continue
                a, b = r["touched"], r["untouched"]
                L.append("| %s | %s | %d | %s（%d） | %d | %s（%d） |" % (lab[m], dl, a["questions"], ci(a), a["n"], b["questions"], ci(b), b["n"]))
            L.append("| %s | 全部 unseen | %d | %s | | |" % (lab[m], x["res"][m]["all"]["n"], ci(x["res"][m]["all"])))
        L += ["", "严格定义中各类改动的计数：Ours %s；Q-Refine %s。" % (
            "，".join("%s %d" % kv for kv in sorted(x["how"]["ours"].items())), "，".join("%s %d" % kv for kv in sorted(x["how"]["q"].items()))), ""]
    # 5. cases
    L += ["## 5. 案例候选（供人工挑选，不作结论）", "",
          "### GraphRefine：被判为删错的 DELETE", "",
          "- 范围：GraphRefine 已有分层判定（`runs/graphrefine/<数据集>/edit_judge/edit_judge.jsonl`，DELETE 各随机 30 条）中 edit-v1-nq-del 判为 incorrect（即判定删除有误）的条目；判定理由原样列出。"
          "区域 = 该三元组在 Ours 分区（`sample.json` 的区域三元组）中所在的区域。相关段落 = 该区域的段落中除该三元组来源段落外，［含头尾］同时含头、尾名字，或［含尾］只含尾名字（尾名归一化后 ≥ 4 字符）的段落（归一化子串，各列至多 3 段，含头尾在前）。"
          "相关三元组 = 该区域的其他原始三元组中：［同一对实体］连接同一对实体；［同头、尾名互含］同头且尾名互为子串；［同尾、头名互含］同尾且头名互为子串；［含尾实体］以该尾实体为一端（各列至多 5 条，按此顺序）。"
          "列出有相关段落或三元组的条目（至多 10 个）。", ""]
    for ds in Q.DATASETS:
        d = D[ds]
        if not d:
            continue
        cg = d["cases_gr"]
        q_ = [c for c in cg["cases"] if c["qualifies"]]
        L += ["#### %s：删错 %d 条，其中区域内有相关段落或三元组的 %d 条" % (Q.TITLE[ds], cg["wrong_deletes"], len(q_)), ""]
        for k, c in enumerate(q_[:10], 1):
            L += ["%d. 原三元组 `(%s, %s, %s)`（区域 %s）" % ((k,) + tuple(c["triple"]) + (c["region"],)),
                  "   - 来源段落：%s" % " ‖ ".join(c["sources"]),
                  "   - 判定理由：%s" % (c["reason"] or "—")]
            if c["related_passages"]:
                L.append("   - 同区域其他段落：%s" % " ‖ ".join(c["related_passages"]))
            if c["related_triples"]:
                L.append("   - 同区域其他三元组：%s" % "；".join(c["related_triples"]))
        L.append("")
    L += ["### Ours：插入的缺失事实（原 KG 中该实体已有其他三元组、GraphRefine 未补）", "",
          "- 条件：Ours 插入（outcome added）的三元组，头实体在原始 KG 中已有关系三元组；原始 KG 中头尾之间（两个方向）没有三元组，头实体的原有三元组的另一端名字也不与插入的尾名互为子串（归一化后；排除同一事实换了写法的情况）；GraphRefine 的 FIX / REWRITE 输出中也没有连接这两端的三元组（GraphRefine 不新增原 KG 之外的事实）。"
          "优先取第 3 项判为 correct 的插入；不足 10 个时从出题类型为 missing 的插入中随机补足（种子 2026，标「未判定」）。", ""]
    for ds in Q.DATASETS:
        d = D[ds]
        if not d or "cases_ours" not in d:
            continue
        co = d["cases_ours"]
        L += ["#### %s（其中来自判为 correct 的插入 %d 个）" % (Q.TITLE[ds], co["from_judged"]), ""]
        for k, c in enumerate(co["cases"], 1):
            L += ["%d. 插入 `(%s, %s, %s)`（判定：%s；出题类型：%s）" % ((k,) + tuple(c["triple"]) + (c["verdict"], c["defect"] or "—")),
                  "   - 题目：%s" % (c["question"] or "—"),
                  "   - 证据：%s" % Q.snip(c["evidence"] or "—", 300),
                  "   - 原 KG 中该实体的三元组（共 %d 条，列前 5）：%s" % (c["existing_n"], "；".join(c["existing"])),
                  "   - GraphRefine 对含该实体的三元组的操作：%s" % ("，".join("%s %d" % (k_ or "无判定", v) for k_, v in sorted(c["gr_ops_on_head"].items(), key=lambda kv: str(kv[0]))) or "—")]
        L.append("")
    # 6. costs
    L += ["## 6. 调用、费用、时间", "", "| 项 | 调用 | 费用 | 时间 |", "|---|---|---|---|"]
    for ds in Q.DATASETS:
        d = D[ds]
        if d:
            L.append("| %s 第 1、2、4、5 项与第 3 项抽样（离线，只读运行记录、调用缓存、数据文件） | 0（联网连接尝试 %d 次） | $0 | %.0f 秒 |" % (Q.TITLE[ds], d["net"], d["seconds"]))
    for ds, a in act.items():
        if a:
            L.append("| %s 第 3 项判定（edit-v1-nq） | %d（缓存命中 %d），输入 / 输出 token %d / %d | $%.4f | — |" % (Q.TITLE[ds], a["calls"], a["cached"], a["prompt_tokens"], a["completion_tokens"], a["usd"]))
    tot = sum(a["usd"] for a in act.values() if a)
    L += ["| 合计 | | $%.4f | |" % tot, ""]
    if (Q.OUT / "judge_time.json").exists():
        jt = json.loads((Q.OUT / "judge_time.json").read_text(encoding="utf-8"))
        L += ["第 3 项判定墙钟：%.0f 秒。" % jt["seconds"], ""]
    Q.REP.parent.mkdir(parents=True, exist_ok=True)
    Q.REP.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
