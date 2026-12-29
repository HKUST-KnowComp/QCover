"""Reader failures in the benchmark evaluations (eval_paper_seed0, every KG x 5 retrievers).

    PYTHONPATH=src:third_party python experiments/reader_fail.py stats      # item 1 (equiv-v1 on original only)

An output (the reader's generated answer of one retriever on one question):
  no answer section  no "Answer:" in it, so the extracted short answer is the reasoning itself
                     (it starts with "Thought:") or empty
  truncated          the reply that produced it ended with finish_reason "length" (matched by
                     text in the evaluation's attempts.jsonl)
  repeated           one sentence of at least MIN_SENT characters occurs at least REPEATS times
Only scored outputs count (a retriever error leaves none). On the original KG, the outputs
without an answer section are also checked against the reference: EM 0 and equiv-v1 not
equivalent (input the question's context paragraphs) = judged wrong.
Report: reports/reader_fail/report.md. Numbers only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import refine_downstream_paper_eval as PE  # noqa: E402
import text_full as TF  # noqa: E402
import text_full_analysis as A  # noqa: E402
import text_grounded_generate as TG  # noqa: E402

OUT = REPO / "runs" / "refine" / "reader_fail"
REP = config.reports_dir() / "reader_fail"
MIN_SENT, REPEATS = 20, 3


def kgs():
    return sorted(p.name for p in TF.EVS.iterdir() if (p / "summary.json").exists() and p.name != "semantic")


def no_answer(generated, short):
    return "answer:" not in str(generated or "").lower() or not str(short or "").strip() \
        or str(short).lstrip().lower().startswith("thought:")


def repeated(text, min_sent=MIN_SENT, repeats=REPEATS):
    sents = [re.sub(r"\s+", " ", s).strip().lower() for s in re.split(r"[.!?\n]+", str(text or ""))]
    c = Counter(s for s in sents if len(s) >= min_sent)
    return bool(c) and max(c.values()) >= repeats


def finish_reasons(attempts_path):
    """reply text (stripped) -> finish_reason, from an evaluation's attempts log."""
    out = {}
    try:
        fh = open(attempts_path, encoding="utf-8")
    except FileNotFoundError:
        return out
    with fh:
        for line in fh:
            try:
                a = json.loads(line)
            except ValueError:
                continue
            if a.get("status") == "ok" and a.get("raw") is not None:
                out[str(a["raw"]).strip()] = a.get("finish_reason")
    return out


def classify(row, rt, fr):
    gen, short = row.get(rt + "_generated_answer", ""), row.get(rt + "short_answer", "")
    return dict(no_answer=no_answer(gen, short), truncated=fr.get(str(gen or "").strip()) == "length",
                matched=str(gen or "").strip() in fr, repeated=repeated(gen))


def stats():
    from qcover.refine import guard_eval as G
    rows = {}
    for kg in kgs():
        res = G.read_results(TF.EVS / kg / "results.jsonl")
        fr = finish_reasons(TF.EVS / kg / "attempts.jsonl")
        for rt in PE.RETRIEVERS:
            for q, row in res.items():
                if row.get(rt + "_f1") is None:
                    continue
                rows[(kg, rt, q)] = dict(classify(row, rt, fr), em=row.get(rt + "_em"), short=str(row.get(rt + "short_answer", "")).strip())
    # equiv-v1 on the original outputs without an answer section that are EM-wrong
    bq = {s["_id"]: s for s in json.load(open(config.data_root() / "benchmarks" / "2wikimultihopqa.json", encoding="utf-8"))}
    items = {}
    for (kg, rt, q), r in rows.items():
        if kg == "original" and r["no_answer"] and r["em"] == 0 and (q, r["short"]) not in items:
            s = bq[q]
            items[(q, r["short"])] = dict(key="%s|%s" % (q, r["short"]), qid=q, question=s["question"], reference=s["answer"],
                                          candidate=r["short"], passages=[(t, "%s: %s" % (t, " ".join(ss))) for t, ss in s["context"]])
    TF.judge_items(items, OUT / "equiv")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "outputs.jsonl").write_text("".join(json.dumps(dict(kg=k, rt=rt, qid=q, **r), ensure_ascii=False) + "\n"
                                               for (k, rt, q), r in rows.items()), encoding="utf-8")
    report()


def report():
    from qcover.refine.rag_eval import attempt_totals
    rows = A._jsonl(OUT / "outputs.jsonl")
    jp = OUT / "equiv" / "judgments.jsonl"
    jd = {(r["qid"], r["candidate"]): r["equivalent"] for r in A._jsonl(jp)} if jp.exists() else {}
    names = kgs()
    L = ["# 阅读模型失败统计（bench 1000，eval_paper_seed0）", "",
         "代码：`experiments/reader_fail.py`。只列数字，不作结论。", "",
         "口径（每个检索器在每道题上的一次输出，只计有分数的输出）：无答案段 = 输出中没有 \"Answer:\" 段，抽取到的答案就是推理本身"
         "（以 \"Thought:\" 开头）或为空；被截断 = 产生该输出的那次调用 finish_reason 为 length（按文本与该评测 attempts 日志匹配）；"
         "重复 = 同一句（≥ %d 字符）出现 ≥ %d 次。格子：无答案段的输出数（占比），其中被截断 / 重复；另列全部输出中被截断 / 重复的数量。" % (MIN_SENT, REPEATS), ""]
    for rt in PE.RETRIEVERS:
        L += ["**%s**" % PE.LABEL[rt], "", "| KG | 输出 | 无答案段 | 其中被截断 / 重复 | 全部输出中被截断 / 重复 | 文本未匹配到调用 |", "|---|---|---|---|---|---|"]
        for kg in names:
            rs = [r for r in rows if r["kg"] == kg and r["rt"] == rt]
            na = [r for r in rs if r["no_answer"]]
            L.append("| %s | %d | %d（%.1f%%） | %d / %d | %d / %d | %d |" % (
                kg, len(rs), len(na), 100 * len(na) / max(len(rs), 1), sum(r["truncated"] for r in na), sum(r["repeated"] for r in na),
                sum(r["truncated"] for r in rs), sum(r["repeated"] for r in rs), sum(1 for r in rs if not r["matched"])))
        L.append("")
    L += ["## original 上无答案段的输出被判错的数量", "", "判错 = EM 为 0 且 equiv-v1 判不等价（输入该题 context 段落）。", "",
          "| 检索器 | 无答案段 | EM 为 1 | EM 为 0 | 其中判等价 | 其中判错 | 未判定 |", "|---|---|---|---|---|---|---|"]
    for rt in PE.RETRIEVERS:
        na = [r for r in rows if r["kg"] == "original" and r["rt"] == rt and r["no_answer"]]
        em0 = [r for r in na if r["em"] == 0]
        v = [jd.get((r["qid"], r["short"])) for r in em0]
        L.append("| %s | %d | %d | %d | %d | %d | %d |" % (PE.LABEL[rt], len(na), len(na) - len(em0), len(em0),
                                                         sum(1 for x in v if x is True), sum(1 for x in v if x is False),
                                                         sum(1 for x in v if x is None)))
    pin, pout = TG._price("QCOVER_JUDGE")
    t = attempt_totals(OUT / "equiv" / "attempts.jsonl")
    L += ["", "费用：equiv-v1 %d 次调用（来自缓存 %d），$%.4f；其余为离线统计。" % (
        t["calls"], t["cached"], (t["prompt_tokens"] * pin + t["completion_tokens"] * pout) / 1e6), ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["stats", "report"])
    args = ap.parse_args(argv)
    stats() if args.stage == "stats" else report()


if __name__ == "__main__":
    main()
