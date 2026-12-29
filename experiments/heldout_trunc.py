"""Truncated refine replies (report only, no setting changed): 2wiki V4-500 / V4-cap1, HotpotQA V4-472 / V4-cap1.

    PYTHONPATH=src:third_party:experiments python experiments/heldout_trunc.py    # offline: reports/heldout/truncation.md

batch-v3-direct's reply is one JSON object, {"edits": [...]} (no judgements), output limit 8192 tokens. A call is
truncated when finish_reason = "length". What the code does with it (qcover.refine.batch: BatchRun._propose,
parse_reply, validate_v3): json_repair closes the cut JSON; when every element of the repaired "edits" list is an object
the reply is used (parse ok): every complete edit is kept and validated as usual, and the cut last edit is validated
with what is left of it (a cut triple -> bad_triple; a cut evidence that is still a substring of the passages passes);
edits the model would have written after the cut are never seen. When the repaired list has an element that is not an
object (the cut right at the start of a new edit) or there is no list, parse_reply answers parse_error ("no edits
list") and the same request is drawn again (draw + 1), up to PARSE_RETRIES = 2 more times; a batch with no parsable
reply has no edit.
Counts per batch come from the run's queries.jsonl (llm_calls, llm_truncated, llm_parse_failed, raw, edits with their
status); per call from llm_attempts.jsonl (finish_reason, parse_status, raw; the last record of each (batch, call)).
Lost edits cannot be counted (they were never generated); two estimates: an upper bound, sum over the batches whose used
reply was cut of (edit limit - edits parsed), floored at 0; and the untruncated batches' mean of edits parsed / limit in
the same limit bin times the batch's limit, minus its edits parsed, floored at 0.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
REP = config.reports_dir() / "heldout"
RUNS = [("2wiki V4-500", REPO / "runs" / "heldout" / "2wiki" / "V4-500" / "V4d" / "runs" / "V4d"),
        ("2wiki V4-cap1", REPO / "runs" / "dense_v4" / "V4d" / "runs" / "V4d"),
        ("HotpotQA V4-472", REPO / "runs" / "heldout" / "hotpotqa" / "V4-472" / "V4d" / "runs" / "V4d"),
        ("HotpotQA V4-cap1", REPO / "runs" / "dense_v4" / "hotpotqa" / "V4d" / "runs" / "V4d")]
BINS = ((30, 30), (31, 60), (61, 119), (120, 120))


def _jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def limit(n):
    return min(120, max(30, n))


def bin_of(lim):
    return next(i for i, (a, b) in enumerate(BINS) if a <= lim <= b)


def fail_kind(raw):
    """Why a cut reply did not parse: "non_object" (the repaired edits list has an element that is not an object: the cut
    at the start of a new edit), "no_list" (no edits list), "other"."""
    import json_repair
    try:
        d = json_repair.loads(raw or "")
    except Exception:  # noqa: BLE001
        return "other"
    if not isinstance(d, dict) or not isinstance(d.get("edits"), list):
        return "no_list"
    return "non_object" if not all(isinstance(e, dict) for e in d["edits"]) else "other"


def calls_of(rd, keys):
    """{batch key: [the last ok record of each call, in call order]}."""
    last = {}
    for a in _jsonl(rd / "llm_attempts.jsonl"):
        if a.get("status") == "ok" and a.get("key") in keys:
            last[(a["key"], a.get("call", 0))] = a
    out = defaultdict(list)
    for (k, c), a in sorted(last.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        out[k].append(a)
    return out


def stats(rd):
    recs = _jsonl(rd / "queries.jsonl")
    keys = {r["qid"] for r in recs}
    calls = calls_of(rd, keys)
    s = Counter()
    used_cut, cut_lims, cut_parsed, cut_ok, last_status, gap = [], [], [], [], Counter(), []
    ratio_bins = defaultdict(list)
    for r in recs:
        lim = limit(len(r.get("batch_qids") or r.get("questions") or []))
        ed = r.get("edits") or []
        s["batches"] += 1
        s["calls"] += r.get("llm_calls", 0)
        s["trunc_calls"] += r.get("llm_truncated", 0)
        s["parse_failed"] += r.get("llm_parse_failed", 0)
        s["batch_failed"] += r.get("parse_status") != "ok"
        cs = calls.get(r["qid"], [])
        for a in cs:
            if a.get("finish_reason") == "length":
                s["trunc_logged"] += 1
                if a.get("parse_status") == "ok":
                    s["trunc_parsed"] += 1
                else:
                    s["trunc_" + fail_kind(a.get("raw"))] += 1
        final_cut = bool(cs) and cs[-1].get("finish_reason") == "length" and r.get("parse_status") == "ok"
        s["batches_with_trunc"] += r.get("llm_truncated", 0) > 0
        if final_cut:
            s["final_cut"] += 1
            s["final_cut_questions"] += len(r.get("batch_qids") or [])
            used_cut.append(r["qid"])
            cut_lims.append(lim)
            cut_parsed.append(len(ed))
            cut_ok.append(sum(1 for e in ed if e.get("status") == "ok"))
            last_status[ed[-1].get("status") if ed else "（无改动）"] += 1
        elif r.get("parse_status") == "ok":
            ratio_bins[bin_of(lim)].append(min(len(ed), lim) / lim)
    s["cut_limit_sum"], s["cut_parsed_sum"], s["cut_ok_sum"] = sum(cut_lims), sum(cut_parsed), sum(cut_ok)
    s["cut_at_limit"] = sum(1 for p, l_ in zip(cut_parsed, cut_lims) if p >= l_)
    s["lost_upper"] = sum(max(0, l_ - p) for p, l_ in zip(cut_parsed, cut_lims))
    mean_bin = {b: float(np.mean(v)) for b, v in ratio_bins.items() if v}
    s["lost_est"] = sum(max(0.0, mean_bin.get(bin_of(l_), 1.0) * l_ - p) for p, l_ in zip(cut_parsed, cut_lims))
    s["cut_by_bin"] = Counter(bin_of(l_) for l_ in cut_lims)
    s["mean_bin"] = mean_bin
    s["untrunc_by_bin"] = {b: len(v) for b, v in ratio_bins.items()}
    s["last_status"] = last_status
    s["proposed_all"] = sum(len(r.get("edits") or []) for r in recs)
    return s


def run_report():
    have = [(lab, rd) for lab, rd in RUNS if (rd / "summary.json").exists()]
    S = {lab: stats(rd) for lab, rd in have}
    labs = [lab for lab, _rd in have]
    L = ["# refine 输出截断统计（只报告，不改设置）", "",
         "代码：`experiments/heldout_trunc.py`。只列数字，不作结论。", "",
         "截断 = 调用的 finish_reason 为 length（输出上限 8192 token）。batch-v3-direct 的回复是一个 JSON 对象 {\"edits\": [...]}（没有 judgements 段）。"
         "处理方式（`src/qcover/refine/batch.py`：BatchRun._propose、parse_reply、validate_v3，未改动）：",
         "- json_repair 把被截断的 JSON 补成合法对象。补出的 edits 列表每个元素都是对象时，该回复被采用（解析成功）：完整的改动全部保留，照常逐条校验；被截断的最后一条按残留内容校验"
         "（三元组不完整则为 bad_triple，op 被截则为 bad_op，被丢弃；evidence 被截短但仍是段落子串的可以通过）；截断点之后模型本来要写的改动不存在，无法恢复。",
         "- 截断点正好落在一条新改动的开头（补出的列表里有非对象元素）或补不出 edits 列表时，parse_reply 记为 parse_error（no edits list），"
         "同一请求以 draw + 1 重抽，最多再抽 2 次；3 次都没有可解析回复的批没有任何改动。",
         "- 丢失改动数无法直接计数（从未生成）。两种估计：上界 = Σ（该批改动上限 − 解析出的改动数，下限 0），只对最终采用的回复被截断的批；"
         "按同上限档未截断批估计 = Σ max(0, 未截断批同档的平均（解析出的改动数 / 上限）× 该批上限 − 解析出的改动数)。上限档：30 / 31–60 / 61–119 / 120。", "",
         "| 项 | %s |" % " | ".join(labs), "|---|%s" % ("---|" * len(labs))]

    def row(name, f):
        L.append("| %s | %s |" % (name, " | ".join(f(S[lab]) for lab in labs)))
    row("批数 / refine 调用（含解析重试）", lambda s: "%d / %d" % (s["batches"], s["calls"]))
    row("输出被截断的调用", lambda s: "%d / %d（%.1f%%）" % (s["trunc_calls"], s["calls"], 100.0 * s["trunc_calls"] / max(s["calls"], 1)))
    row("有截断调用的批", lambda s: "%d / %d" % (s["batches_with_trunc"], s["batches"]))
    row("截断调用（llm_attempts 中找到的）：解析成功 / 截在新改动开头（重抽）/ 无 edits 列表（重抽）/ 其他解析失败（重抽）",
        lambda s: "%d：%d / %d / %d / %d" % (s["trunc_logged"], s["trunc_parsed"], s["trunc_non_object"], s["trunc_no_list"], s["trunc_other"]))
    row("解析重试次数 / 无可解析回复的批", lambda s: "%d / %d" % (s["parse_failed"], s["batch_failed"]))
    row("最终采用的回复被截断的批（截断批）/ 这些批的题数", lambda s: "%d / %d" % (s["final_cut"], s["final_cut_questions"]))
    row("截断批：解析出的改动 / 其中校验通过（ok）/ 改动上限之和", lambda s: "%d / %d / %d" % (s["cut_parsed_sum"], s["cut_ok_sum"], s["cut_limit_sum"]))
    row("截断批中解析出的改动数 ≥ 上限的批", lambda s: "%d / %d" % (s["cut_at_limit"], s["final_cut"]))
    row("截断批最后一条改动的校验状态", lambda s: "，".join("%s %d" % kv for kv in s["last_status"].most_common()) or "—")
    row("截断批按上限档（30 / 31–60 / 61–119 / 120）", lambda s: " / ".join(str(s["cut_by_bin"].get(i, 0)) for i in range(len(BINS))))
    row("未截断批同档的平均（解析出的改动 / 上限）", lambda s: " / ".join("%.2f" % s["mean_bin"][i] if i in s["mean_bin"] else "—" for i in range(len(BINS))))
    row("估计丢失的改动：上界", lambda s: "%d" % s["lost_upper"])
    row("估计丢失的改动：按未截断批同档", lambda s: "%.0f" % s["lost_est"])
    row("全部批解析出的改动（参考）", lambda s: "%d" % s["proposed_all"])
    missing = [lab for lab, rd in RUNS if lab not in S]
    if missing:
        L += ["", "未完成、未列入：%s。" % "、".join(missing)]
    L += ["", "数据：%s。" % "；".join("%s = `%s`" % (lab, rd.relative_to(REPO)) for lab, rd in have), ""]
    return L


def report():
    import chain_check as C
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    with C.NetGuard() as g:
        L = run_report()
    L += ["生成本报告时的联网连接尝试：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "truncation.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    report()
