"""Report of the rerun after the edge-encoding fix (experiments/fix_rerun.py), offline (results and the call cache only).

    PYTHONPATH=src:third_party:experiments python experiments/fix_report.py report          # reports/fix/report.md
    PYTHONPATH=src:third_party:experiments python experiments/fix_report.py step5 before    # one process each
    PYTHONPATH=src:third_party:experiments python experiments/fix_report.py step5 after

report  before / after the fix for 2wiki (b), (E), (F) and HotpotQA (F) (the retrievers that read stored edge vectors),
        (Q) refined again (old / new), the dose groups, the order control, costs.
step5   two_level's crowding check (step3 section 3, step4_crowd), topN sensitivity (step4_topn), test 500 (step4_test),
        meeting_extra and summary_for_meeting, generated again from the same code: "before" on the results as they were,
        "after" with (b)'s SimpleGraph / HippoRAG / HippoRAG2 rows at topN 10 and SimpleGraph at topN 20 from the rebuilt
        export (runs/fix), its HippoRAG candidates replayed on the rebuilt export. Reports go to reports/fix/step5/<which>/,
        the crowding rows to runs/fix/step5/<which>/; the committed two_level reports are not touched.
Numbers only.
"""
from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import fix_rerun as FR  # noqa: E402

OUT, REP, SEED = FR.OUT, FR.REP, FR.SEED
HEAD = ["| 检索器 | KG | 题数 | F1 | EM | ΔF1 [95% 区间] | p | F1 变好 / 变差 | ΔEM [95% 区间] | 变对 / 变错（净） |",
        "|---|---|---|---|---|---|---|---|---|---|"]
GROUPS = {"2wiki": (("bench 1000（dev 500 + test 500）", ("dev", "test")), ("ext 1447", ("ext",))),
          "hotpotqa": (("benchmark 944", ("bench",)), ("扩展集 536", ("ext",)))}
DSLAB = {"2wiki": "2wiki", "hotpotqa": "HotpotQA"}
STEP5_FIXED = ("b",)                     # the two_level KGs rebuilt; (c), (d), (r) were not
STEP5_COPY = ("step1.md", "step2.md", "ablation_coverage.md", "degree_dist.md", "partition_compare.md")


def _jsonl(p):
    return FR._jsonl(p)


# ---------------------------------------------------------------- rows under the protocol
class Ctx:
    """The corrections, equiv-v1 judgments and questions of every run (two_level, batch_full, bench_driven, hotpot, fix)."""

    def __init__(self):
        import reader_fix as RX
        self.RX, self.S3 = RX, FR.BD.patch_s3()
        self.fix, self.jd, self.qs, self.judge = FR.fix_all(), FR.judged_all(), FR.qindex(), RX.judger()
        self.missing = Counter()

    def corr(self, rows, tag):
        import refine_downstream_paper_eval as PE
        out, n = self.RX.corrected(rows, PE.RETRIEVERS, self.fix, self.judge, self.qs)
        self.missing[tag] += n["missing"]
        return out

    def right(self, t):
        import two_level as M
        if t != 10:
            return lambda row, q, rt: None if not row or row.get(rt + "_em") is None else row[rt + "_em"] == 1

        def right(row, q, rt):
            if not row or row.get(rt + "_em") is None:
                return None
            return row[rt + "_em"] == 1 or bool(self.jd.get((q, M.MA.answer(row, rt))))
        return right

    def old(self, ds, kg, split, t):
        """The results before the fix (Q: the earlier (Q) run)."""
        import hotpot_full as HF
        if ds == "2wiki":
            rows = self.S3.results3(kg, split if t == 10 else "%s@%d" % (split, t))
        else:
            rows = HF.results(kg, split, t)
        return self.corr(rows, "old %s %s %s@%d" % (ds, kg, split, t))

    def new(self, ds, kg, split, t):
        from qcover.refine import guard_eval as G
        d = FR.eval_dir(ds, kg, split, t)
        if not (d / "summary.json").exists():
            raise SystemExit("not evaluated: %s" % d)
        return self.corr(G.read_results(d / "results.jsonl"), "new %s %s %s@%d" % (ds, kg, split, t))

    def union(self, f, ds, kg, splits, t):
        out = {}
        for s in splits:
            out.update(f(ds, kg, s, t))
        return out


def scored(a, b, rt):
    return [q for q in a if a[q].get(rt + "_f1") is not None and b.get(q, {}).get(rt + "_f1") is not None]


def compare(cx, base, sides, rts, t, rng):
    """HEAD table: per retriever, `base` then each (label, rows, against) of `sides` against its own base (default original)."""
    import refine_downstream_paper_eval as PE
    from qcover.refine import guard_eval as G
    L = list(HEAD)
    for rt in rts:
        f0 = G.flips(base, base, rt)
        L.append("| %s | original | %d | %.2f | %.2f | | | | | |" % (PE.LABEL[rt], sum(1 for r in base.values() if r.get(rt + "_f1") is not None),
                                                                 100 * f0["f1"], 100 * f0["em"]))
        for lab, rows, against in sides:
            b = base if against is None else against
            L.append(cx.S3._sig_line(rt, "", lab, b, rows, scored(b, rows, rt), cx.right(t), rng))
    return L


# ---------------------------------------------------------------- refine statistics
def q_stats(rd, ej, group):
    """(Q)'s refine: bench_driven.report's / hotpot_full.report's counts."""
    import two_level as M
    from qcover.refine import guard_eval as G
    recs = _jsonl(rd / "queries.jsonl")
    notes = M.relation_notes(rd)
    modes = Counter(u["mode"] for n in notes for u in n["relation_updates"])
    drops = Counter(x["op"] for n in notes for x in n["dropped"])
    sv = Counter(r["verdict"] for r in ej if r["kind"] == "sample" and r.get("group", group) == group)
    hits = [r for r in ej if r["kind"] == "hit"]
    ch = G.load_changes(rd)
    return dict(n=len(recs), calls=sum(r.get("llm_calls", 0) for r in recs), trig=sum(1 for r in recs if r["judgements"] and not r["judgements"][0]),
                ins=sum(1 for r in recs for w in r["writes"] if w["op"] == "insert_edge" and w.get("outcome") == "added"),
                replace=modes["replace"], merge=modes["merge"], d_del=drops["delete_edge"], d_rep=drops["replace_node"],
                correct=sv["correct"], incorrect=sv["incorrect"], unknown=sv["unknown"], hit_w=len({r["qid"] for r in hits}),
                hit_ok=len({r["qid"] for r in hits if r["verdict"] == "correct"}), added=len(ch["added_edges"]), rel=len(ch["relation_changed"]),
                errors=sum(1 for r in recs if r.get("error")))


def q_paths():
    """{ds: [(label, refine dir, edit_judge rows)]}: the earlier (Q) and the one refined again."""
    import bench_driven as BD
    import hotpot_full as HF
    import two_level as M
    old2 = BD.OUT / "runs" / M.run_name(BD.DESIGN, "deeprefine")
    oldh = HF.OUT / "q" / "runs" / M.run_name(HF.DESIGN, "deeprefine")
    ej = lambda p: _jsonl(p) if p.exists() else []  # noqa: E731
    return {"2wiki": [("修复前", old2, ej(BD.OUT / "edit_judge.jsonl")), ("重新 refine", FR.q_rdir("2wiki"), ej(FR.qdir("2wiki") / "edit_judge.jsonl"))],
            "hotpotqa": [("修复前", oldh, ej(HF.OUT / "edit_judge.jsonl")), ("重新 refine", FR.q_rdir("hotpotqa"), ej(FR.qdir("hotpotqa") / "edit_judge.jsonl"))]}


# ---------------------------------------------------------------- costs
def usage(parts):
    import bench_driven as BD
    return BD.usage([p for p in parts if Path(p[0]).exists()])


def cost_parts(root):
    """[(name, parts)] of the calls under a runs/fix tree (root = OUT, or one directory of _invalid_402)."""
    import refine_downstream_paper_eval as PE
    R = PE.READER_ENV
    out = []
    for d in sorted(root.glob("eval/*/*/*")):
        out.append(("评测 %s / %s / %s" % (d.parts[-3], d.parts[-2], d.parts[-1]), [(d / "attempts.jsonl", R)]))
    for ds in FR.SPLITS:
        for rd in sorted(root.glob("q/%s/runs/*" % ds)) + sorted(root.glob("q/%s/q/runs/*" % ds)):
            out.append(("(Q) refine %s（含关系修正判定）" % ds, [(rd / "llm_attempts.jsonl", "QCOVER_REFINE"), (rd / "attempts.jsonl", "QCOVER_JUDGE")]))
        e = root / "q" / ds / "edit_judge" / "attempts.jsonl"
        if e.exists():
            out.append(("(Q) edit-v1 %s" % ds, [(e, "QCOVER_JUDGE")]))
    for rd in sorted(root.glob("dose/*/runs/*")):
        out.append(("剂量 %s refine（含关系修正判定）" % rd.parts[-3], [(rd / "llm_attempts.jsonl", "QCOVER_REFINE"), (rd / "attempts.jsonl", "QCOVER_JUDGE")]))
    if (root / "shuffle").exists():
        out.append(("打乱顺序对照（作答）", [(root / "shuffle" / "attempts.jsonl", R)]))
    for t in (10, 20):
        ps = [(p, R) for p in root.glob("post%d/reader_fix*/attempts.jsonl" % t)] + [(p, "QCOVER_JUDGE") for p in root.glob("post%d/equiv*/attempts.jsonl" % t)]
        if ps:
            out.append(("阅读修正%s topN %d" % ("与 equiv-v1" if t == 10 else "", t), ps))
    return out


# ---------------------------------------------------------------- report
def report():
    import hotpot_full as HF
    import batch_full as BF
    import bench_driven as BD
    import refine_downstream_paper_eval as PE
    import two_level as M
    cx = Ctx()
    S3 = cx.S3
    L = ["# 边向量编码修复后的重跑", "",
         "代码：`experiments/fix_rerun.py`（运行）、`experiments/fix_report.py`（本报告，离线）；结果在 `runs/fix/`（git 忽略）。只列数字，不作结论。", "",
         "## 1. 设置", "",
         "- 修复（09ad7f8）：新增与关系修正边改用无前缀编码（与 original 同一侧），`qcover.refine.export.reencode_edges` 重建已有导出，KG 内容不变；"
         "`single_edge.DocSideEdges` 让 refine 过程中写入的向量也一致。问题见 `reports/hipporag2_diag.md` 第 2 节。",
         "- 重建向量（方案 A）：2wiki %s、%s、%s，HotpotQA %s。重新评测读取边向量的三个检索器：topN 10 的 SimpleGraph、HippoRAG、HippoRAG2，"
         "topN 20 的 SimpleGraph；Subgraph、ToG 不读存储的边向量，沿用修复前的结果。" % (BF.KLAB["b"], BF.KLAB["E"], BF.KLAB["F"], HF.KLAB["F"]),
         "- **(b) 只重建了向量**：它的 refine 走 DeepRefine 逐条流程，检索时读的是带前缀的向量，所以写入的内容本身也是在旧向量下产生的，本次未重跑。"
         "(c)、(d)、(r) 也受同一问题影响，未重建（第 8 节）。",
         "- (Q) 用修复后的代码重新 refine（2wiki bench 1000 题、HotpotQA benchmark 944 题，设置同修复前），edit-v1 抽 50 条（种子 %d），五个检索器 topN 10 + "
         "SimpleGraph / ToG topN 20。" % SEED,
         "- 剂量（HotpotQA，只评测 HippoRAG2 topN 10）：(F) 有题区域的一个随机排列（种子 %d）取前 25%% / 50%%，batch refine 重做（调用来自缓存）；"
         "「只保留新增边」= 修复后的 (F) 把已有边的关系与行向量恢复为 original，新边只保留第一个关系；100%% = 修复后的 (F)。" % SEED,
         "- 顺序对照（HotpotQA）：original 的 HippoRAG2 top-10 段落按题打乱顺序（种子 %d 与题号），只重新作答。" % SEED,
         "- 协议：阅读修正（finalize-v1）；topN 10 用 equiv-v1 判变对 / 变错，topN 20 只按 EM。ΔF1 / ΔEM 为百分点，配对 bootstrap 10000 次（种子 %d），"
         "p 为 F1 符号检验。表中每个 ΔF1 都相对 original，「修复后 − 修复前」一行相对修复前的同一 KG。" % SEED, "",
         "## 2. 重建核对", "",
         "每个导出抽 200 条新增或修正边（种子 %d），与本地无前缀 / 带前缀重新编码的余弦。" % SEED, "",
         "| 数据集 | KG | 新增或修正边 | 抽样 | 无前缀：均值 / 最小 | 带前缀：均值 |", "|---|---|---|---|---|---|"]
    for r in _jsonl(OUT / "verify_vectors.jsonl"):
        L.append("| %s | %s | %d | %d | %.5f / %.5f | %.4f |" % (DSLAB[r["ds"]], r["kg"], r["changed"], r["n"], r["no_prefix_mean"], r["no_prefix_min"], r["prefix_mean"]))
    L.append("")
    # 3-4. before / after
    sec = 2
    for ds, kgs in (("2wiki", ("b", "E", "F")), ("hotpotqa", ("F",))):
        sec += 1
        L += ["## %d. %s：修复前 / 修复后" % (sec, DSLAB[ds]), ""]
        sub = 0
        for t, rts in ((10, FR.THREE), (20, (FR.SG,))):
            for gname, splits in GROUPS[ds]:
                sub += 1
                o = cx.union(cx.old, ds, "original", splits, t)
                sides = []
                for kg in kgs:
                    a, b = cx.union(cx.old, ds, kg, splits, t), cx.union(cx.new, ds, kg, splits, t)
                    sides += [("(%s) 修复前" % kg, a, None), ("(%s) 修复后" % kg, b, None), ("(%s) 修复后 − 修复前" % kg, b, a)]
                L += ["### %d.%d %s，topN = %d%s" % (sec, sub, gname, t, "" if t == 10 else "（只按 EM）"), ""] + \
                    compare(cx, o, sides, rts, t, np.random.default_rng(SEED)) + [""]
    # 5. (Q)
    sec += 1
    L += ["## %d. (Q)：修复前 / 重新 refine" % sec, "", "### %d.1 refine" % sec, "",
          "触发 = 原版流程第一步判为答不出；编辑精度 = edit-v1 在全部改动中随机 50 条；命中（只有 2wiki）= 改动中有一条边两端对应 dev 可恢复缺失事实的两端，"
          "且 edit-v1 判为 correct（共 %d 个事实）。" % len([f for f in M.facts() if f["split"] == "dev"]), "",
          "| 数据集 | (Q) | 题数 | 出错 | 触发 | 新增边 | 关系修正：替换 / 合并 | 丢弃的删除 / 替换节点 | 编辑精度：正确 / 错误 / 无法判断 | 命中：写入 / 写入且正确 | "
          "导出 KG 新增边 / 关系变更 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    qp = q_paths()
    for ds, runs in qp.items():
        for lab, rd, ej in runs:
            s = q_stats(rd, ej, "Q")
            L.append("| %s | %s | %d | %d | %d | %d | %d / %d | %d / %d | %d / %d / %d | %s | %d / %d |" % (
                DSLAB[ds], lab, s["n"], s["errors"], s["trig"], s["ins"], s["replace"], s["merge"], s["d_del"], s["d_rep"], s["correct"], s["incorrect"],
                s["unknown"], "%d / %d" % (s["hit_w"], s["hit_ok"]) if ds == "2wiki" else "不适用", s["added"], s["rel"]))
    L.append("")
    sub = 1
    for ds in ("2wiki", "hotpotqa"):
        for t, rts in ((10, PE.RETRIEVERS), (20, S3.TOPN_RETRIEVERS)):
            for gname, splits in GROUPS[ds]:
                sub += 1
                o = cx.union(cx.old, ds, "original", splits, t)
                a, b = cx.union(cx.old, ds, "Q", splits, t), cx.union(cx.new, ds, "Q", splits, t)
                seen = "**(Q) 在这些题上做过 refine**（即其 query）。" if splits != ("ext",) else "(Q) 未见过这些题。"
                L += ["### %d.%d %s %s，topN = %d%s" % (sec, sub, DSLAB[ds], gname, t, "" if t == 10 else "（只按 EM）"), "", seen, ""] + \
                    compare(cx, o, [("(Q) 修复前", a, None), ("(Q) 重新 refine", b, None), ("(Q) 重新 − 修复前", b, a)], rts, t,
                            np.random.default_rng(SEED)) + [""]
    # 6. dose
    sec += 1
    from qcover.refine import guard_eval as G
    L += ["## %d. 剂量（HotpotQA，HippoRAG2，topN = 10）" % sec, "",
          "| 组 | 区域（批） | 导出 KG 新增边 / 关系变更 | 说明 |", "|---|---|---|---|"]
    fch = G.load_changes(HF.OUT / "runs" / "F")
    nb = len(_jsonl(HF.OUT / "runs" / "F" / "queries.jsonl"))
    for g in FR.DOSES:
        rd = OUT / "dose" / g / "runs" / "F"
        ch = G.load_changes(rd)
        u = usage([(rd / "llm_attempts.jsonl", "QCOVER_REFINE")])
        L.append("| %d%% | %d / %d | %d / %d | refine 调用 %d，来自缓存 %d |" % (round(100 * FR.DOSES[g]), len(_jsonl(rd / "queries.jsonl")), nb,
                                                                   len(ch["added_edges"]), len(ch["relation_changed"]), u[0], u[1]))
    meta = json.loads((OUT / "dose" / "edges" / "export" / "export.json").read_text(encoding="utf-8"))
    L += ["| 100%% | %d / %d | %d / %d | 修复后的 (F) |" % (nb, nb, len(fch["added_edges"]), len(fch["relation_changed"])),
          "| 只保留新增边 | %d / %d | %d / 0 | 恢复已有边的关系 %s 条；新边去掉合并的关系 %s 条 |" % (nb, nb, len(fch["added_edges"]),
                                                                       meta["relations_restored"], meta["new_edges_merge_undone"]), ""]
    for gname, splits in GROUPS["hotpotqa"] + (("合并 1480", ("bench", "ext")),):
        o = cx.union(cx.old, "hotpotqa", "original", splits, 10)
        sides = [("%d%%" % round(100 * FR.DOSES[g]), cx.union(cx.new, "hotpotqa", g, splits, 10), None) for g in FR.DOSES]
        sides += [("100%（修复后 (F)）", cx.union(cx.new, "hotpotqa", "F", splits, 10), None),
                  ("只保留新增边", cx.union(cx.new, "hotpotqa", "edges", splits, 10), None)]
        L += ["### %s" % gname, ""] + compare(cx, o, sides, (FR.V2,), 10, np.random.default_rng(SEED)) + [""]
    # 7. order control
    sec += 1
    sh = cx.corr({r["_id"]: r for r in _jsonl(OUT / "shuffle" / "results.jsonl")}, "shuffle")
    L += ["## %d. 顺序对照（HotpotQA，original，HippoRAG2 top-10 打乱顺序）" % sec, "",
          "同一组 10 个段落，只改变交给阅读模型的顺序；ΔF1 相对 original 的记录顺序。", ""]
    for gname, splits in GROUPS["hotpotqa"] + (("合并 1480", ("bench", "ext")),):
        o = cx.union(cx.old, "hotpotqa", "original", splits, 10)
        s = {q: sh[q] for q in o if q in sh}
        same = sum(1 for q in s if [str(x) for x in s[q].get(FR.V2 + "_id") or []] != [str(x) for x in o[q].get(FR.V2 + "_id") or []]
                   and sorted(map(str, s[q].get(FR.V2 + "_id") or [])) == sorted(map(str, o[q].get(FR.V2 + "_id") or [])))
        diff = sum(1 for q in s if str(s[q].get(FR.V2 + "_generated_answer")) != str(o[q].get(FR.V2 + "_generated_answer")))
        ans = sum(1 for q in s if M.MA.answer(s[q], FR.V2) != M.MA.answer(o[q], FR.V2))
        L += ["### %s" % gname, "", "顺序确有变化且段落集合相同的题：%d / %d；阅读模型输出全文与记录不同：%d；抽出的答案（阅读修正后）不同：%d。" % (
            same, len(s), diff, ans), ""] + \
            compare(cx, o, [("original，打乱顺序", s, None)], (FR.V2,), 10, np.random.default_rng(SEED)) + [""]
    # 8. scope
    sec += 1
    L += ["## %d. 未覆盖的范围" % sec, "",
          "- (b) 的 KG 内容在旧向量下写入，未重跑 refine（方案 B）。",
          "- 2wiki (c)、(d)、(r) 以及更早的 `runs/refine/*` 导出未重建；topN 30 未重跑。`reports/fix/step5/after/` 只替换了 (b) 的行，其余设计仍是修复前的数字。",
          "- 阅读修正时找不到修正回复的输出数：%s。" % ("；".join("%s %d" % kv for kv in sorted(cx.missing.items()) if kv[1]) or "0"), ""]
    L += step5_section(sec + 1)
    # costs
    L += ["## 费用", "", "调用 = 请求次数（含来自缓存）；费用只计未命中缓存的调用，按 .env 价格。", "",
          "| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"]
    tot = 0.0
    agg = {}
    for name, ps in cost_parts(OUT):
        u = usage(ps)
        a = agg.setdefault(name.split(" / ")[0] if name.startswith("评测") else name, [0, 0, 0.0])
        a[0] += u[0]
        a[1] += u[1]
        a[2] += u[4]
    for name, (c, k, d) in agg.items():
        if c:
            tot += d
            L.append("| %s | %d | %d | %.4f |" % (name, c, k, d))
    inv = 0.0
    inv_rows = []
    for d in sorted((OUT / "_invalid_402").glob("*")):
        for name, ps in cost_parts(d):
            u = usage(ps)
            inv += u[4]
            inv_rows.append(u)
    L += ["| 合计（有效结果） | | | %.4f |" % tot,
          "| 作废的结果（遇到 402 后移到 `_invalid_402/`；其中成功的调用在重跑时来自缓存） | %d | %d | %.4f |" % (
              sum(u[0] for u in inv_rows), sum(u[1] for u in inv_rows), inv),
          "| 合计（实际支出） | | | %.4f |" % (tot + inv), "",
          "重新编码边向量的嵌入调用不在上表（约 38 万 token，约 $0.004，`hipporag2_diag.md` 第 2 节的估计）。", "",
          "估计（`hipporag2_diag.md` 第 2、4 节）：方案 A 约 $1.4（$1.0–1.8）；(Q) 重新 refine 2wiki $0.70 + HotpotQA $0.72，重新评测五个检索器约 $0.43 / KG；"
          "剂量 3 组约 $0.4–0.5；顺序对照约 $0.12。", "",
          "refine / 判定：DeepSeek V4.1 Flash；阅读：Llama-3.1-8B-Instruct-Turbo。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("missing corrections", dict(cx.missing))


# ---------------------------------------------------------------- step 5
STEP5_FILES = ("step3.md", "step4_test.md", "step4_topn.md", "step4_crowd.md", "meeting_extra.md", "summary_for_meeting.md")


def step5_section(sec):
    """Section `sec` of report.md: step 5's files, before against the committed ones and after against before; the rows of
    summary_for_meeting.md that changed."""
    import difflib
    import two_level as M
    b, a = REP / "step5" / "before", REP / "step5" / "after"
    L = ["## %d. 第 5 步：两层划分的挤占、topN 敏感性与会前汇总，修复前 / 修复后" % sec, ""]
    if not all((d / f).exists() for d in (b, a) for f in STEP5_FILES):
        return L + ["未运行（`fix_report.py step5 before|after`）。", ""]
    L += ["同一代码生成两次（离线）：修复前 = 现有结果；修复后 = (b) 的 SimpleGraph / HippoRAG / HippoRAG2（topN 10）与 SimpleGraph（topN 20）换成重建向量后的评测，"
          "(b) 的 HippoRAG 候选边在重建的导出上离线重放；(c)、(d)、(r)、topN 30 未重跑，沿用原数字。文件在 `reports/fix/step5/before/`、`after/`，"
          "挤占的逐题记录在 `runs/fix/step5/`。表头里的 HippoRAG 回退触发数与各报告的费用节仍是原评测的。", "",
          "| 文件 | 修复前与已提交版本 | 修复后改变的行 |", "|---|---|---|"]
    for f in STEP5_FILES:
        x, y = (b / f).read_text(encoding="utf-8").splitlines(), (a / f).read_text(encoding="utf-8").splitlines()
        same = (M.REP / f).read_bytes() == (b / f).read_bytes()
        L.append("| %s | %s | %d |" % (f, "逐字节相同" if same else "不同", sum(1 for d in difflib.ndiff(x, y) if d.startswith("+ "))))
    L += ["", "`summary_for_meeting.md` 中改变的行（其余行不变）：", ""]
    x, y = (b / "summary_for_meeting.md").read_text(encoding="utf-8").splitlines(), (a / "summary_for_meeting.md").read_text(encoding="utf-8").splitlines()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        head = next((x[k] for k in range(i1, -1, -1) if x[k].startswith("## ")), "")
        top = next((k for k in range(i1, -1, -1) if x[k].startswith("|") and (k == 0 or not x[k - 1].startswith("|"))), None)
        L += ["%s（%s）" % (head.lstrip("# "), "第 %d 行起" % (i1 + 1)), ""]
        if top is not None:
            L += ["| 版本 " + x[top], "|---" + x[top + 1]]
        L += ["| 修复前 " + r for r in x[i1:i2]] + ["| 修复后 " + r for r in y[j1:j2]] + [""]
    return L


def patch_after(S3):
    """(b)'s rows at topN 10 (SimpleGraph, HippoRAG, HippoRAG2) and 20 (SimpleGraph) from runs/fix; runs/fix's corrections
    and judgments added; (b)'s HippoRAG replayed on the rebuilt export."""
    from qcover.refine import guard_eval as G
    results3, fix, jud, exp = S3.results3, S3.fix_replies, S3.judged3, S3.export_of

    def results(kg, split):
        rows = results3(kg, split)
        if kg not in STEP5_FIXED or not rows:
            return rows
        b, t = S3.parse(split)
        d = FR.eval_dir("2wiki", kg, b, t)
        if not (d / "summary.json").exists():
            return rows                                            # topN 30: not rerun
        new = G.read_results(d / "results.jsonl")
        rts = FR.THREE if t == 10 else (FR.SG,)
        miss = [q for q in rows if q not in new]
        if miss:
            raise SystemExit("%s %s: %d questions not in %s" % (kg, split, len(miss), d))
        own = lambda k: any(k.startswith(rt) for rt in rts)  # noqa: E731
        return {q: dict({k: v for k, v in r.items() if not own(k)}, **{k: v for k, v in new[q].items() if own(k)}) for q, r in rows.items()}

    def fix_replies():
        out = fix()
        for t in (10, 20):
            p = OUT / ("post%d" % t) / "reader_fix" / "corrections.jsonl"
            if p.exists():
                out.update({(r["question"], r["generated"]): r["reply"] for r in _jsonl(p) if r.get("reply") is not None})
        return out

    def judged3():
        out = jud()
        p = OUT / "post10" / "equiv" / "judgments.jsonl"
        if p.exists():
            out.update({(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(p) if r["equivalent"] is not None})
        return out
    S3.results3, S3.fix_replies, S3.judged3 = results, fix_replies, judged3
    S3.export_of = lambda kg: FR.export_of("2wiki", kg) if kg in STEP5_FIXED else exp(kg)


def step5(which):
    import two_level as M
    import two_level_meeting as TM
    import two_level_s3 as S3
    import two_level_s4 as S4
    if getattr(S3, "_bench_driven_patched", False) or getattr(S3, "_batch_full_patched", False):
        raise SystemExit("two_level_s3 is patched for batch_full / bench_driven in this process")
    dst, data = REP / "step5" / which, OUT / "step5" / which
    dst.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    for f in STEP5_COPY:
        shutil.copyfile(M.REP / f, dst / f)
    S3.REP = S4.REP = TM.REP = dst
    TM.FIG = dst / "figures"
    mine = ("crowd.jsonl", "crowd_base.jsonl")
    write = S3.TF._write_jsonl
    S3.TF._write_jsonl = lambda p, rows: write(data / Path(p).name if Path(p).name in mine else p, rows)
    read = TM._jsonl
    TM._jsonl = lambda p: read(data / Path(p).name if Path(p).name in mine else p)
    section = S3._crowd_section

    def crowd_section(lab):
        keep = S3.OUT
        S3.OUT = data
        try:
            return section(lab)
        finally:
            S3.OUT = keep
    S3._crowd_section = crowd_section
    if which == "after":
        patch_after(S3)
    S3.crowd()
    S3.report3()
    S4.report_test()
    S4.report_topn()
    TM.extra()                                                     # runs S4.crowd_base (step4_crowd.md)
    TM.summary()


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "report":
        report()
    elif cmd == "step5" and len(sys.argv) > 2 and sys.argv[2] in ("before", "after"):
        step5(sys.argv[2])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
