"""V3-dense: dense questions + DeepSeek V4.1 Flash with action space v2 (batch-v3-direct, V2m's write rules), 2wiki full
refine (1007 batches), dev 500 evaluation. Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/dense_v3.py run       # refine, rebuild, judge, eval, post (guarded)
    PYTHONPATH=src:third_party:experiments python experiments/dense_v3.py report    # offline: reports/action_v2/dense_dev.md

Questions: the 80782 dense questions of the gemma dense round (weak_full: defect-gen-dense-v1, DeepSeek), the question text only;
passages, triples, batches: (F)-defect's (every region's passages); edit limit min(120, max(30, the batch's questions)) as
the gemma dense round. Write rules: action_v2's V2m (synonym -> noop, replace checked by old_fact, another relation merged
by single_edge's rule). Stages are action_v2's (group V3d, scope "dense": guard LIMITS["dense"], post under
runs/action_v2/dense_post). Against V2m (7632 defect questions), (F)-defect and original (existing results).
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import action_v2 as A  # noqa: E402
import chain_check as C  # noqa: E402
import failure_dev as FD  # noqa: E402

G = "V3d"
REP = A.REP
SEED = config.seed()


def run():
    print("refine %s" % G, flush=True)
    for stage in ("refine", "rebuild", "judge"):
        A._sub(stage, G)
        print("%s done, spent $%.4f" % (stage, A.spent("dense")), flush=True)
    A.stage_eval(G)
    print("eval done, spent $%.4f" % A.spent("dense"), flush=True)
    A.stage_post("dense")
    print("post done, spent $%.4f" % A.spent("dense"), flush=True)


def at_limit(recs, limits):
    """Batches whose proposed edits reached their edit limit."""
    return sum(1 for r in recs if len(r.get("edits") or []) >= limits[r["qid"]])


def limits_of(g):
    if g == "Fd":
        import defect_q as DQ
        return {it["key"]: it["max_edits"] for it in DQ.items("Fd")}
    return {it["key"]: it["max_edits"] for it in A.items(g)}


def dev_base():
    """The original side of dev: questions, KG, passage titles (by title / normalized title), its chain_check_v2 index."""
    import chain_check_v2 as V
    from qcover.generate import text_grounded as T
    from qcover.io import data as qdata
    qs = FD.dev_questions()
    data = qdata.load_retrieval_data("2wiki", verify=False)
    text = data["text_dict"]
    ptitle = {k: T.title(v) for k, v in text.items()}
    by_norm = {}
    for k, v in ptitle.items():
        by_norm.setdefault(C.norm(v), k)
    return dict(qs=qs, byid={q["_id"]: q for q in qs}, kg0=data["KG"], by_title=C.title_ids(text), ptitle=ptitle, by_norm=by_norm, idx0=V.Index2(data["KG"]))


def dev_rows():
    """{label: dev@10 rows} of pooled.kg_rows plus V3d / V2m (reader correction, equiv-v1), and the right rule."""
    import batch_nq as N
    import pooled as P
    from qcover.refine import guard_eval as GE
    cx = P.ctx()
    for root in (A.OUT, A.post_root("dense")):
        cx.fix.update(N.n1_fixes(root))
        cx.jd.update(N.n1_judged(root))
    rows, _sk = P.kg_rows("2wiki", cx, ("dev",), FD.TOPN)
    rows["Fd"] = rows["(F)-缺陷"]
    for g in (G, "V2m"):
        rows[g] = cx.corr(GE.read_results(A.eval_dir(g) / "results.jsonl"), "action_v2 %s dev@10" % g)
    return rows, cx.right(FD.TOPN)


def flip_res(B, RR, IX, labs, rows, right):
    """{group: flip_dev.pair_records against original} on dev (evidence pairs: original's and the group's KG)."""
    import flip_dev as FL
    import refine_downstream_paper_eval as PE
    qs, byid, kg0 = B["qs"], B["byid"], B["kg0"]
    st0 = {q["_id"]: FD.q_state(q, B["idx0"])[1] for q in qs}
    evp = {q["_id"]: list(dict.fromkeys(p for p in (FD.ev_passage(ev, [t for t, _n in q["supporting_facts"]], B["by_title"], B["by_norm"]) for ev in q["evidences"]) if p))
           for q in qs}
    ents = {q["_id"]: {x for ev in q["evidences"] for x in (ev[0], ev[2])} for q in qs}
    m0 = FL.edge_maps(kg0)
    res = {}
    for g in labs:
        kg1 = RR[g]["kg"]
        st1 = {q["_id"]: FD.q_state(q, IX[g])[1] for q in qs}
        E = {qid: [FL.ev_pairs(a, b) for a, b in zip(st0[qid], st1[qid])] for qid in byid}
        res[g] = FL.pair_records(byid, list(PE.RETRIEVERS), right, rows["original"], rows[g], kg0, m0, kg1, FL.edge_maps(kg1), E, ents, evp, B["ptitle"])
    return res


def run_report():
    import batch_full as BF
    import batch_nq as N
    import chain_check_v2 as V
    import flip_dev as FL
    import pooled as P
    import refine_downstream_paper_eval as PE
    RTS = list(PE.RETRIEVERS)
    RL = {rt: PE.LABEL[rt].replace("（补充）", "") for rt in RTS}
    labs = [G, "V2m", "Fd"]
    LAB = dict(A.GLAB)
    B = dev_base()
    qs, by_title, by_norm, idx0 = B["qs"], B["by_title"], B["by_norm"], B["idx0"]
    R = FD.runs()
    RR = {"Fd": R["(F)-缺陷"], "V2m": A.run_records("V2m"), G: A.run_records(G)}
    IX = {g: V.Index2(RR[g]["kg"]) for g in labs}
    L = ["# V3-密集：密集题 + DeepSeek + action space 第二版（2wiki dev）", "",
         "代码：`experiments/dense_v3.py`（阶段同 `experiments/action_v2.py`，组 V3d）。只列数字，不作结论。refine 跑全图（1007 批），评测只在 dev 500。", "",
         "- V3-密集：refiner DeepSeek V4.1 Flash；题目为 gemma 密集那一轮已生成的 80782 道密集题（defect-gen-dense-v1，DeepSeek 出题），只给问题文本；"
         "段落、三元组、批次同 (F)-缺陷（区域全部段落）；改动上限 min(120, max(30, 该批题数))；prompt batch-v3-direct，写入规则同 V2-保留合并"
         "（同义判重为无变化、replace 经 old_fact 校验、不同关系仍按旧规则合并）。",
         "- 对照（已有结果）：V2-保留合并（缺陷题 7632 道，同 prompt 与写入规则）、(F)-缺陷（旧 action space）、original。", "",
         "题目数：%s。" % "；".join("%s %d" % (LAB[g], sum(len(it["qids"]) for it in RR[g]["items"])) for g in labs), ""]
    # ------------------------------------------------ 1. evidence
    facts = {}
    for q in qs:
        for ev in q["evidences"]:
            k = (C.norm(ev[0]), ev[1].strip().lower(), C.norm(ev[2]))
            facts.setdefault(k, dict(ev=list(ev), qid=q["_id"], passage=FD.ev_passage(ev, [t for t, _n in q["supporting_facts"]], by_title, by_norm)))
    f0 = {k: FD.ev_state(V.evidence2(idx0, f["ev"])) for k, f in facts.items()}
    miss0 = [k for k in facts if f0[k] != "exists"]
    L += ["## 1. 主指标：证据层面", "", "dev 原本缺失（含关系不对）的 evidence 事实 %d 条（去重后共 %d 条；original 上补回 0）。" % (len(miss0), len(facts)), "",
          "| 组 | 补回 | 原本存在、refine 后不存在 | %s | 合计仍缺 |" % " | ".join(FD.TLAB[c] for c in FD.TRACE), "|---|---|---|%s---|" % ("---|" * len(FD.TRACE))]
    traces = {}
    for g in labs:
        Rr = RR[g]
        p2b = {}
        for b, ps in Rr["passages"].items():
            for t in ps:
                p2b.setdefault(t, set()).add(b)
        ei = FD.EditIndex(Rr["edits"])
        tr, newly, fixed = {}, 0, 0
        for k, f in facts.items():
            s1 = FD.ev_state(V.evidence2(IX[g], f["ev"]))
            if s1 == "exists":
                fixed += f0[k] != "exists"
                continue
            if f0[k] == "exists":
                newly += 1
                continue
            bs = p2b.get(f["passage"], set()) if f["passage"] else set()
            tr[k] = FD.trace(f["ev"], f["passage"], bs, Rr["bq"], ei.candidates(f["ev"][0]), True)
        traces[g] = tr
        c = Counter(v[0] for v in tr.values())
        L.append("| %s | %d | %d | %s | %d |" % (LAB[g], fixed, newly, " | ".join(FD.pct(c[x], len(tr)) for x in FD.TRACE), len(tr)))
    L += ["", "a–e 规则同 `failure_dev`（走得最远的一步）。", ""]
    rows, right = dev_rows()
    res = flip_res(B, RR, IX, labs, rows, right)
    L += ["top-k 中的证据数（均值；前 = original，后 = 该组；证据节点对取 original 与该组 KG 的并集，同 flip_dev，所以「前」也随组变化）：", "",
          "| 组 | 三元组检索器 对数 | 证据三元组 前 | 后 | 段落检索器 对数 | 证据段落 前 | 后 |", "|---|---|---|---|---|---|---|"]
    for g in labs:
        tv = [v for (qid, r), v in res[g].items() if r in FL.TRIPLE_RT]
        pv = [v for (qid, r), v in res[g].items() if r not in FL.TRIPLE_RT]
        L.append("| %s | %d | %.3f | %.3f | %d | %.3f | %.3f |" % (LAB[g], len(tv), np.mean([sum(v["eb"]) for v in tv]), np.mean([sum(v["ea"]) for v in tv]),
                                                                len(pv), np.mean([sum(v["eb"]) for v in pv]), np.mean([sum(v["ea"]) for v in pv])))
    L.append("| original | 1500 | — | 同前 | 1000 | — | 同前 |")
    # ------------------------------------------------ 2. edits
    L += ["", "## 2. 改动统计", "",
          "| 组 | 提出 | 被接受 | 新增边 | 同义无变化 | 关系合并 | 关系替换（old_fact） | 其他无变化 | 证据不符（率） | 达改动上限的批数 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for g in (G, "V2m"):
        c = A.edit_table(RR[g]["edits"])
        nb = sum(1 for e in RR[g]["edits"] if e["status"] == "bad_evidence")
        L.append("| %s | %d | %d | %d | %d | %d | %d | %d | %s | %d / %d |" % (
            LAB[g], c["proposed"], c["accepted"], c["insert:added"], c["insert:noop_synonym"], c["insert:merge"], c["insert:replace"], c["insert:noop"],
            FD.pct(nb, c["proposed"]), at_limit(RR[g]["recs"], limits_of(g)), len(RR[g]["recs"])))
    fd_e = RR["Fd"]["edits"]
    ef = Counter(FD.edit_effect(e) for e in fd_e if e["status"] == "ok")
    nb = sum(1 for e in fd_e if e["status"] == "bad_evidence")
    L.append("| (F)-缺陷 | %d | %d | %d | — | %d | %d | %d | %s | %d / %d |" % (len(fd_e), sum(1 for e in fd_e if e["status"] == "ok"), ef["added"], ef["merge"], ef["replace"],
                                                                         ef["noop"], FD.pct(nb, len(fd_e)), at_limit(RR["Fd"]["recs"], limits_of("Fd")), len(RR["Fd"]["recs"])))
    L += ["", "达改动上限 = 该批提出的改动数 ≥ 该批的改动上限（V3-密集：min(120, max(30, 题数))；其余：max(10, 3 × 题数)）。(F)-缺陷 为旧 action space（insert / fix_relation）。", "",
          "| 组 | replace 提出 | 被接受 | 其中：删旧写新 | 其中：新事实已在（只删旧） | old_not_wrong | 证据不符 | 旧三元组不在输入中 | 其他（各状态） |", "|---|---|---|---|---|---|---|---|---|"]
    for g in (G, "V2m"):
        c = A.edit_table(RR[g]["edits"])
        rp = [e for e in RR[g]["edits"] if e.get("op") == "replace"]
        oth = Counter(e["status"] for e in rp if e["status"] not in ("ok",) + A.REP_REJECT)
        L.append("| %s | %d | %d | %d | %d | %d | %d | %d | %s |" % (LAB[g], len(rp), sum(1 for e in rp if e["status"] == "ok"), c["replace:replaced"], c["replace:replaced_existing"],
                                                                 c["replace!old_not_wrong"], c["replace!bad_evidence"], c["replace!old_not_in_input"],
                                                                 "，".join("%s %d" % kv for kv in oth.most_common()) or "0"))
    oth_ins = {g: Counter(e["status"] for e in RR[g]["edits"] if e.get("op") != "replace" and e["status"] not in ("ok", "bad_evidence")) for g in (G, "V2m")}
    L += ["", "insert 的其他被拒（各状态）：%s。" % "；".join("%s %s" % (LAB[g], "，".join("%s %d" % kv for kv in oth_ins[g].most_common()) or "0") for g in (G, "V2m")), ""]
    pv = {}
    rows_v3 = A._jsonl(A.OUT / G / "edit_judge.jsonl") if (A.OUT / G / "edit_judge.jsonl").exists() else []
    pv[G] = (N.verdicts(rows_v3), "随机 50 条被接受改动（新增边、关系合并 / 替换、replace）")
    fdj = REPO / "runs" / "defect_q" / "2wiki" / "Fd" / "edit_judge.jsonl"
    pv["Fd"] = (N.verdicts([r for r in A._jsonl(fdj) if r.get("kind") == "sample" and r.get("group", "Fd") == "Fd"]) if fdj.exists() else N.verdicts([]),
                "其全量运行的随机 50 条改动（新增边与关系改动）")
    v2mj = A.OUT / "V2m" / "edit_judge.jsonl"
    pv["V2m"] = (N.verdicts(A._jsonl(v2mj)) if v2mj.exists() and v2mj.stat().st_size else N.verdicts([]), "随机 50 条被接受的 replace（上一轮，抽样对象不同）")
    L += ["edit-v1-nq 精度（种子 %d）：" % SEED, ""]
    for g in labs:
        v, what = pv[g]
        L.append("- %s：%s：correct %d、incorrect %d、unknown %d；精度 %s。" % (LAB[g], what, v["correct"], v["incorrect"], v["unknown"],
                                                                       "%.1f%%" % (100 * v["precision"]) if v["precision"] is not None else "—"))
    # ------------------------------------------------ 3. questions
    L += ["", "## 3. 题目层面（dev 500，相对 original）", "", "| 组 | 检索器 | 对数 | 对→对 | 错→对 | 对→错 | 错→错 | 净值 |", "|---|---|---|---|---|---|---|---|"]
    for g in labs:
        for rt in RTS + ["全部"]:
            c = Counter(v["tr"] for (qid, r), v in res[g].items() if rt == "全部" or r == rt)
            L.append("| %s | %s | %d | %d | %d | %d | %d | %+d |" % (LAB[g], RL.get(rt, rt), sum(c.values()), c["对→对"], c["错→对"], c["对→错"], c["错→错"], c["错→对"] - c["对→错"]))
    for t in ("对→错", "错→对"):
        L += ["", "| 组 | %s 对数 | %s |" % (t, " | ".join(FL.CLAB[t][c] for c in FL.CLS)), "|---|---|%s" % ("---|" * len(FL.CLS))]
        for g in labs:
            ks = [v for v in res[g].values() if v["tr"] == t]
            c = Counter(v["cls"] for v in ks)
            L.append("| %s | %d | %s |" % (LAB[g], len(ks), " | ".join(FD.pct(c[x], len(ks)) for x in FL.CLS)))
    sc = {g: P.scores(rows[g], RTS, None)[0] for g in ["original"] + labs}
    L += ["", "五检索器逐题合并 ΔF1（相对 original，百分点；10000 次配对 bootstrap，种子 %d）：" % SEED, "",
          "| 组 | 题数 | ΔF1 | 95%% 区间 | %s |" % " | ".join(RL[r] for r in RTS), "|---|---|---|---|%s" % ("---|" * len(RTS))]
    for g in labs:
        c = P.compare(sc[g], sc["original"], "f1", RTS)
        L.append("| %s | %d | %+.2f | [%+.2f, %+.2f] | %s |" % (LAB[g], c["n"], c["mean"], c["lo"], c["hi"], " | ".join("%+.2f" % x for x in c["per"])))
    # ------------------------------------------------ 4. objects
    L += ["", "## 4. 新增边的宾语", "", "判定同上一轮：宾语超过 4 个词，或以 a / an / the 开头，记为描述性短语；新增边 = 被接受改动中写入结果含「新增边」的。", "",
          "| 组 | 新增边 | 描述性短语 | 其中超过 4 个词 | 以 a / an / the 开头 | 3 个词及以上 |", "|---|---|---|---|---|---|"]
    for g in labs:
        objs = A.added_objects(RR[g]["edits"])
        n = len(objs)
        L.append("| %s | %d | %s | %d | %d | %s |" % (LAB[g], n, FD.pct(sum(A.descriptive(o) for o in objs), n), sum(len(str(o).split()) > 4 for o in objs),
                                                    sum(bool(str(o).split()) and str(o).split()[0].lower() in ("a", "an", "the") for o in objs),
                                                    FD.pct(sum(len(str(o).split()) >= 3 for o in objs), n)))
    # ------------------------------------------------ 5. alignment, cost
    L += ["", "## 5. 向量对齐校验与费用", ""]
    a = A.OUT / G / "alignment.json"
    if a.exists():
        x = json.loads(a.read_text(encoding="utf-8"))
        L.append("- 向量对齐校验（%s）：edge_list %d、向量行 %d、faiss %d、KG 关系边 %d，edge_list 与 KG 一致 %s；新增 / 改动边 %d 条，与编码器重算向量的最大绝对差 %.2e；%s。" % (
            LAB[G], x["edge_list"], x["rows"], x["faiss"], x["kg_relation_edges"], x["list_equals_kg"], x["changed"], x["max_abs_diff"], "通过" if x["ok"] else "未通过"))
    rd = A.rdir(G)
    recs = RR[G]["recs"]
    pr = A.post_root("dense")
    post = BF.cost_of([(p, PE.READER_ENV) for p in pr.glob("post10/reader_fix*/attempts.jsonl")] + [(p, "QCOVER_JUDGE") for p in pr.glob("post10/equiv*/attempts.jsonl")])
    L += ["- refine 调用 %d 次（缓存 %d），输入 / 输出 token %d / %d；截断 %d 次，解析重试 %d 次，解析失败的批 %d。" % (
        sum(r["llm_calls"] for r in recs), sum(r["llm_cached"] for r in recs), sum(r["prompt_tokens"] for r in recs), sum(r["completion_tokens"] for r in recs),
        sum(r.get("llm_truncated", 0) for r in recs), sum(r.get("llm_parse_failed", 0) for r in recs), sum(1 for r in recs if r["parse_status"] != "ok")), "",
          "| 项 | 费用 |", "|---|---|",
          "| refine | $%.4f |" % BF.cost_of([(rd / "llm_attempts.jsonl", "QCOVER_REFINE")]),
          "| old_fact 判定 | $%.4f |" % BF.cost_of([(rd / "attempts.jsonl", "QCOVER_JUDGE")]),
          "| 编辑判定（edit-v1-nq） | $%.4f |" % (BF.cost_of([(A.OUT / G / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]) if (A.OUT / G / "edit_judge" / "attempts.jsonl").exists() else 0.0),
          "| 评测 dev@10 | $%.4f |" % BF.cost_of([(A.eval_dir(G) / "attempts.jsonl", PE.READER_ENV)]),
          "| 读者修正 + equiv-v1 | $%.4f |" % post,
          "| **合计**（守卫上限 $%.2f） | **$%.4f** |" % (A.LIMITS["dense"], A.spent("dense")), "",
          "密集题本身为 gemma 密集那一轮已生成的题，本轮未重新出题、不计费。", ""]
    return L


def report():
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with C.NetGuard() as g:
        L = run_report()
    L += ["## 运行", "", "- refine 中途暂停一次（711 / 1007 批后）后续跑；续跑时前 711 批经缓存复用，费用记录不变（$1.4637）。上面的「缓存」次数为各批记录中标记命中缓存的调用数。",
          "- 生成本报告时的联网连接尝试：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "dense_dev.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    os.environ["DQ_SETTING"] = "2wiki"
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "run":
        run()
    elif cmd == "report":
        report()
    else:
        raise SystemExit("usage: dense_v3.py run | report")


if __name__ == "__main__":
    main()
