"""Reader correction protocol (finalize-v1) and the summary of the reader / single-edge analyses.

    PYTHONPATH=src:third_party python experiments/reader_fix.py all      # correct, judge, report
    PYTHONPATH=src:third_party python experiments/reader_fix.py report

Correction (applied the same way to every KG): every reader output without an answer section
(reader_fail.no_answer) gets one more call of the same reader (Llama-3.1-8B-Instruct-Turbo,
prompt finalize-v1: the question and the output, "give the final answer", temperature 0,
max_tokens 64, through the call cache); the reply replaces the extracted answer and is scored
with the evaluation's own QAJudger (EM, token F1).
Reported under both protocols (original / corrected): F1, EM and ΔF1 against original
(95% bootstrap interval, sign test; HippoRAG on the questions all three KGs scored) on
original, bench_1000, text_all (eval_paper_seed0, 5 retrievers); the oracle experiment's
turned-right counts (oracle_query: wrong on the original KG and right on the KG its ideal
question left, right = EM 1 or equiv-v1 equivalent, both sides under the same protocol).
Report: reports/reader_fix/report.md (with the summary of reader_fail and single_edge_oracle).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import miss_attrib as MA  # noqa: E402
import oracle_query as OQ  # noqa: E402
import reader_fail as RF  # noqa: E402
import refine_downstream_paper_eval as PE  # noqa: E402
import text_full as TF  # noqa: E402
import text_full_analysis as A  # noqa: E402
import text_grounded_generate as TG  # noqa: E402

OUT = REPO / "runs" / "refine" / "reader_fix"
REP = config.reports_dir() / "reader_fix"
KGS = ("original", "bench_1000", "text_all")
RTS = PE.RETRIEVERS
MAX_TOKENS = 64


def judger():
    from qcover.refine.rag_eval import AUTOSCHEMAKG
    sys.path.insert(0, str(AUTOSCHEMAKG))
    from atlas_rag.evaluation.evaluation import QAJudger       # the evaluation's own scorer
    return QAJudger()


def bench():
    return {q["_id"]: q for q in MA.bench()}


def base_results():
    from qcover.refine import guard_eval as G
    res = {kg: G.read_results(TF.EVS / kg / "results.jsonl") for kg in KGS}
    oracle = {q: OQ.reanswers(q) for q in OQ.records()}
    return res, {q: r for q, r in oracle.items() if r}


def outputs_to_fix(res, oracle):
    """[(question, generated)] of every output without an answer section, unique."""
    bq = bench()
    seen = {}
    rows = [(row, rt) for kg in KGS for row in res[kg].values() for rt in RTS] + \
           [(row, rt) for row in oracle.values() for rt in MA.RT3]
    for row, rt in rows:
        if row.get(rt + "_f1") is None:
            continue
        gen = row.get(rt + "_generated_answer", "")
        if RF.no_answer(gen, row.get(rt + "short_answer", "")):
            q = row.get("question") or bq.get(row.get("_id"), {}).get("question", "")
            seen.setdefault((q, str(gen)), None)
    return list(seen)


def correct_all():
    res, oracle = base_results()
    finalize(outputs_to_fix(res, oracle), OUT)


def finalize(todo, out_dir):
    """finalize-v1 on every (question, generated) of `todo` -> out_dir / corrections.jsonl (attempts.jsonl beside it)."""
    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient, chat_request
    from qcover.generate.prompts import load_prompt
    from qcover.refine.llm import openai_transport, refine_endpoint
    model, base_url, api_key, extra = refine_endpoint(PE.READER_ENV)
    out_dir.mkdir(parents=True, exist_ok=True)
    att = open(out_dir / "attempts.jsonl", "a", encoding="utf-8")
    client = LLMClient(None if config.env("QCOVER_OFFLINE") else openai_transport(base_url, api_key), CallCache(), att)
    p = load_prompt("finalize-v1")

    def one(qg):
        q, gen = qg
        msgs = [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"].format(QUESTION=q, REASONING=gen)}]
        r = client.complete(chat_request(model, msgs, 0.0, MAX_TOKENS, extra_body=extra or None), {"phase": "finalize"})
        return r.get("text") if r["status"] == "ok" else None
    replies = A._pool(one, todo, workers=8)
    att.close()
    TF._write_jsonl(out_dir / "corrections.jsonl", [dict(question=q, generated=g, reply=r) for (q, g), r in zip(todo, replies)])


def corrections():
    return {(r["question"], r["generated"]): r["reply"] for r in A._jsonl(OUT / "corrections.jsonl")}


def corrected(rows, rts, fix, judge, bq):
    """rows {qid: row} under the correction protocol: outputs without an answer section get the
    finalize-v1 reply as their answer, scored again; -> ({qid: row}, outputs replaced)."""
    out, n = {}, Counter()
    for qid, row in rows.items():
        r2 = dict(row)
        for rt in rts:
            if row.get(rt + "_f1") is None:
                continue
            gen = row.get(rt + "_generated_answer", "")
            if not RF.no_answer(gen, row.get(rt + "short_answer", "")):
                continue
            q = row.get("question") or bq[qid]["question"]
            reply = fix.get((q, str(gen)))
            if reply is None:
                n["missing"] += 1
                continue
            em, f1 = judge.judge(reply, row.get("answer") or bq[qid]["answer"])
            r2[rt + "short_answer"] = judge.split_answer(reply).strip()
            r2[rt + "_em"], r2[rt + "_f1"] = em, f1
            n[rt] += 1
        out[qid] = r2
    return out, n


def equiv_needed(res_c, oracle_c):
    """EM-wrong corrected answers on the oracle questions (original KG and re-answers) to judge."""
    bq = bench()
    items = {}
    for q, row in [(q, res_c["original"].get(q)) for q in oracle_c] + list(oracle_c.items()):
        for rt in MA.RT3:
            if row and row.get(rt + "_em") == 0:
                cand = MA.answer(row, rt)
                s = bq[q]
                items.setdefault((q, cand), dict(key="%s|%s" % (q, cand), qid=q, question=s["question"], reference=s["answer"],
                                                 candidate=cand, passages=[(t, "%s: %s" % (t, " ".join(ss))) for t, ss in s["context"]]))
    return items


def run_all():
    correct_all()
    judge = judger()
    bq = bench()
    fix = corrections()
    res, oracle = base_results()
    res_c = {kg: corrected(res[kg], RTS, fix, judge, bq)[0] for kg in KGS}
    oracle_c = {q: corrected({q: r}, MA.RT3, fix, judge, bq)[0][q] for q, r in oracle.items()}
    TF.judge_items(equiv_needed(res_c, oracle_c), OUT / "equiv")
    report()


def judged_all():
    out = {}
    for p in (MA.OUT / "equiv" / "judgments.jsonl", OQ.OUT / "equiv" / "judgments.jsonl", OUT / "equiv" / "judgments.jsonl",
              RF.OUT / "equiv" / "judgments.jsonl", TF.EVS / "semantic" / "judgments.jsonl"):
        if p.exists():
            out.update({(r["qid"], r["candidate"]): r["equivalent"] for r in A._jsonl(p) if r["equivalent"] is not None})
    return out


def report():
    from qcover.refine import guard_eval as G
    from qcover.refine.rag_eval import attempt_totals
    judge = judger()
    bq = bench()
    fix = corrections()
    res, oracle = base_results()
    res_c, counts = {}, {}
    for kg in KGS:
        res_c[kg], counts[kg] = corrected(res[kg], RTS, fix, judge, bq)
    oracle_c = {q: corrected({q: r}, MA.RT3, fix, judge, bq)[0][q] for q, r in oracle.items()}
    jd = judged_all()
    L = ["# 阅读修正协议与汇总", "",
         "代码：`experiments/reader_fix.py`（修正）、`experiments/reader_fail.py`（第 1 项）、`experiments/single_edge_oracle.py`（第 3 项）。"
         "只列数字，不作结论。", "",
         "## 1. 阅读模型失败（摘自 `reports/reader_fail/report.md`）", "",
         "无答案段 = 输出中没有 \"Answer:\" 段（抽取到的答案就是推理本身或为空）；被截断 = finish_reason 为 length；重复 = 同一句（≥ %d 字符）出现 ≥ %d 次。" % (
             RF.MIN_SENT, RF.REPEATS), "",
         "| 检索器 | " + " | ".join("%s：无答案段（其中截断 / 重复）" % kg for kg in KGS) + " | original 上其中判错 |", "|---|" + "---|" * (len(KGS) + 1)]
    rf = A._jsonl(RF.OUT / "outputs.jsonl")
    rjp = RF.OUT / "equiv" / "judgments.jsonl"
    rjd = {(r["qid"], r["candidate"]): r["equivalent"] for r in A._jsonl(rjp)} if rjp.exists() else {}
    for rt in RTS:
        cells = []
        for kg in KGS:
            rs = [r for r in rf if r["kg"] == kg and r["rt"] == rt]
            na = [r for r in rs if r["no_answer"]]
            cells.append("%d / %d（%.1f%%；%d / %d）" % (len(na), len(rs), 100 * len(na) / max(len(rs), 1),
                                                     sum(r["truncated"] for r in na), sum(r["repeated"] for r in na)))
        na0 = [r for r in rf if r["kg"] == "original" and r["rt"] == rt and r["no_answer"]]
        wrong = sum(1 for r in na0 if r["em"] == 0 and rjd.get((r["qid"], r["short"])) is False)
        L.append("| %s | %s | %d |" % (PE.LABEL[rt], " | ".join(cells), wrong))
    L.append("")
    # 2. correction
    L += ["## 2. 阅读修正（finalize-v1：同一阅读模型，temperature 0，max_tokens %d；对所有 KG 同等应用）" % MAX_TOKENS, "",
          "修正 = 无答案段的输出再调用一次阅读模型，只要求根据其推理给出最终答案，回复按评测自身的 QAJudger 重新计 EM / F1。", "",
          "| 检索器 | KG | 修正的输出 | 修正后 EM 为 1 | F1 原协议 → 修正 | EM 原协议 → 修正 |", "|---|---|---|---|---|---|"]
    for rt in RTS:
        for kg in KGS:
            f = G.flips(res[kg], res[kg], rt)
            fc = G.flips(res_c[kg], res_c[kg], rt)
            fixed_em = sum(1 for q, r in res_c[kg].items() if r.get(rt + "_em") == 1 and res[kg][q].get(rt + "_em") == 0)
            L.append("| %s | %s | %d | %d | %.2f → %.2f | %.2f → %.2f |" % (
                PE.LABEL[rt], kg, counts[kg][rt], fixed_em, 100 * f["f1"], 100 * fc["f1"], 100 * f["em"], 100 * fc["em"]))
    L.append("")
    s0 = {(r["retriever"], r["kg"]): r for r in A.significance_rows(res, list(KGS[1:]))}
    s1 = {(r["retriever"], r["kg"]): r for r in A.significance_rows(res_c, list(KGS[1:]))}
    n_h = next(r["n"] for r in s0.values() if r["retriever"] == "HippoRAGRetriever")
    L += ["ΔF1（相对 original，百分点；95%% 区间为逐题配对 bootstrap 10000 次、种子 %d；p 为符号检验；HippoRAG 只用三个 KG 都有分数的 %d 题）：" % (
        config.seed(), n_h), "",
          "| 检索器 | KG | 原协议 ΔF1 [95% 区间]，变好 / 变差，p | 修正协议 ΔF1 [95% 区间]，变好 / 变差，p |", "|---|---|---|---|"]
    for rt in RTS:
        for kg in KGS[1:]:
            a, b = s0[(rt, kg)], s1[(rt, kg)]
            L.append("| %s | %s | %+.2f [%+.2f, %+.2f]，%d / %d，%.3g | %+.2f [%+.2f, %+.2f]，%d / %d，%.3g |" % (
                PE.LABEL[rt], kg, a["mean"], a["lo"], a["hi"], a["up"], a["down"], a["p_sign"],
                b["mean"], b["lo"], b["hi"], b["up"], b["down"], b["p_sign"]))
    L.append("")
    # oracle
    items = [it for it in A._jsonl(OQ.OUT / "items.jsonl") if it.get("oracle")]
    recs = OQ.records()

    def right(row, q, rt):
        if not row or row.get(rt + "_em") is None:
            return None
        return row[rt + "_em"] == 1 or bool(jd.get((q, MA.answer(row, rt))))
    L += ["oracle 实验（`reports/oracle_query/report.md` 的 100 题）：分母 = 该检索器在 original KG 上答错的题（同一协议下 EM 为 0 且 equiv-v1 判不等价）；"
          "变对 = 理想题 refine 后的 KG 上答对（KG 未改动的题按 original 的回答计）。", "",
          "| 类别 | 协议 | " + " | ".join("%s 变对 / 原本答错" % PE.LABEL[rt] for rt in MA.RT3) + " | 任一检索器变对 |", "|---|---|" + "---|" * (len(MA.RT3) + 1)]
    for c in OQ.CATS + ("全部",):
        rs = [it for it in items if c == "全部" or it["gap"]["category"] == c]
        if not rs:
            continue
        for lab, base, new in (("原协议", res["original"], oracle), ("修正协议", res_c["original"], oracle_c)):
            cells, anyfix = [], set()
            for rt in MA.RT3:
                wrong = [it["qid"] for it in rs if right(base.get(it["qid"]), it["qid"], rt) is False]
                fixed = [q for q in wrong if right(new.get(q) if recs.get(q, {}).get("changed") else base.get(q), q, rt)]
                anyfix |= set(fixed)
                cells.append("%d / %d" % (len(fixed), len(wrong)))
            L.append("| %s | %s | %s | %d |" % (OQ.CAT_LABEL.get(c, c), lab, " | ".join(cells), len(anyfix)))
    L.append("")
    # 3. single edge
    se = (config.reports_dir() / "single_edge_oracle" / "report.md").read_text(encoding="utf-8").splitlines()
    start = next(i for i, x in enumerate(se) if x.startswith("| 组 |"))
    table = []
    for x in se[start:]:                                  # the first table only
        if not x.startswith("|"):
            break
        table.append(x)
    note = next((x for x in se if x.startswith("edit-v1 对原关系的判定")), "")
    L += ["## 3. 单边限制（摘自 `reports/single_edge_oracle/report.md`，原协议）", "",
          "oracle 实验 C 类 21 题与 A 类「插入因边已存在被丢弃」8 题；(s, o) 已有边且关系不同时，edit-v1 判原关系有误则替换，否则合并为「旧关系; 新关系」。", ""] + \
        table[:2] + table[2:] + ["", note, ""]
    # cost
    qin, qout = TG._price(PE.READER_ENV)
    jin, jout = TG._price("QCOVER_JUDGE")
    L += ["## 费用", "", "| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"]
    tot = 0.0
    for lab, p, a, b in (("第 1 项 equiv-v1", RF.OUT / "equiv" / "attempts.jsonl", jin, jout),
                         ("第 2 项 阅读修正（finalize-v1）", OUT / "attempts.jsonl", qin, qout),
                         ("第 2 项 equiv-v1", OUT / "equiv" / "attempts.jsonl", jin, jout)):
        t = attempt_totals(p)
        c = (t["prompt_tokens"] * a + t["completion_tokens"] * b) / 1e6
        tot += c
        L.append("| %s | %d | %d | %.4f |" % (lab, t["calls"], t["cached"], c))
    se_cost = next((x for x in se if x.startswith("| 合计 | | |")), None)
    if se_cost:
        c3 = float(se_cost.split("|")[-2])
        tot += c3
        L.append("| 第 3 项（单边限制重跑，见其报告） | | | %.4f |" % c3)
    L += ["| 合计 | | | %.4f |" % tot, "", "阅读模型 Llama-3.1-8B-Instruct-Turbo、判定模型 DeepSeek V4.1 Flash，按 .env 价格，只计未命中缓存的调用。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "report"])
    args = ap.parse_args(argv)
    run_all() if args.stage == "all" else report()


if __name__ == "__main__":
    main()
