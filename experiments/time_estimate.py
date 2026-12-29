"""Refinement time of QCover and DeepRefine on the four datasets, estimated from the call logs (read only, no API call).

    PYTHONPATH=src:third_party:experiments python experiments/time_estimate.py
        -> reports/paper/time_estimate.md, reports/paper/time_table.csv,
           reports/paper/time_table_seconds.csv (the paper's table: seconds per dataset and per query; GraphRefine's
           refinement seconds and LLM calls, section 7: one call per triple, calls in parallel on 8 workers)

Scope (the main-table runs):
- QCover refinement = the refine calls (llm_attempts.jsonl of the refine run, prompt batch-v3-direct, one key per region)
  + the old_fact judge (attempts.jsonl of the same run, keys "rel|s|r|o": the replace's old triple and the is_wrong
  judgement on an insert onto a pair that already has an edge). Question generation (dense/gen/attempts.jsonl,
  defect-gen-dense-v2) is counted separately (appendix).
- DeepRefine refinement = the whole per-question flow of the (Q-*) run: every LLM call of DeepRefine (llm_attempts.jsonl:
  judgement loop, expansion, abduction, action generation) + its is_wrong judge calls (attempts.jsonl, "rel|...").
Calls: status ok, one per distinct request_key (the first ok attempt; a resumed log repeats requests from the cache);
failed transport attempts (timeout, connection / API errors, rate limits) are not modelled and are counted apart.

Model: t = t0 + in_tokens / v_in + out_tokens / v_out per call, one set of constants for both methods, fitted on every
measured call (status ok, not served by the cache, latency > 0, distinct request) of all the logs above: median (least
absolute deviation) regression, sklearn QuantileRegressor(quantile=0.5, alpha=0, solver="highs"); the least-squares fit
is reported next to it.
Schedule:
- QCover: regions in parallel, 8 workers, regions taken in their run order by the first free worker (list scheduling);
  inside a region its refine calls and then its old_fact judge calls one after another. A judge call goes to the region
  whose edits (new triple or old triple) hold its (s, o) pair; a call matching k regions counts 1/k in each; a call
  matching none runs as its own task.
- DeepRefine: the questions one after another (edits accumulate question by question), the calls of a question one
  after another: the sum of the call times.
- Generation (appendix): as QCover's refinement (regions in parallel, 8 workers, the groups of a region one after
  another; key dense-r<region>-g<group>).
Wall clock (check, not for the paper): timing.jsonl's stage seconds, DeepRefine's summary.json seconds, the span of the
attempts' timestamps.
"""
from __future__ import annotations

import csv
import heapq
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
from qcover import config  # noqa: E402
RUNS = REPO / "runs"
sys.path.insert(0, str(REPO / "experiments"))
import deeprefine_runs as DRR  # noqa: E402

REP = config.reports_dir() / "paper" / "time_estimate.md"
CSV = config.reports_dir() / "paper" / "time_table.csv"
CSV_SEC = config.reports_dir() / "paper" / "time_table_seconds.csv"  # the paper's table: seconds per dataset, per query
WORKERS = 8
DS = ("2wiki", "hotpotqa", "musique", "locomo")
TITLE = {"2wiki": "2Wiki", "hotpotqa": "HotpotQA", "musique": "MuSiQue", "locomo": "LoCoMo"}
SRC = {
    "2wiki": dict(qc=RUNS / "v4cap" / "2wiki" / "V4c" / "runs" / "V4c", qc_name="V4-500-cap", gen=RUNS / "heldout" / "2wiki" / "V4-500" / "dense" / "gen",
                  dr=DRR.run_dir("2wiki"), dr_name="(Q-dev)",
                  timing_qc=RUNS / "v4cap" / "2wiki" / "timing.jsonl", timing_gen=RUNS / "heldout" / "2wiki" / "timing.jsonl"),
    "hotpotqa": dict(qc=RUNS / "heldout" / "hotpotqa" / "V4-472" / "V4d" / "runs" / "V4d", qc_name="V4-472", gen=RUNS / "heldout" / "hotpotqa" / "V4-472" / "dense" / "gen",
                     dr=DRR.run_dir("hotpotqa"), dr_name="(Q-A)",
                     timing_qc=RUNS / "heldout" / "hotpotqa" / "timing.jsonl", timing_gen=RUNS / "heldout" / "hotpotqa" / "timing.jsonl"),
    "musique": dict(qc=RUNS / "musique" / "full" / "V4-500" / "V4d" / "runs" / "V4d", qc_name="V4-500", gen=RUNS / "musique" / "full" / "V4-500" / "dense" / "gen",
                    dr=DRR.run_dir("musique"), dr_name="(Q-A)",
                    timing_qc=RUNS / "musique" / "full" / "timing.jsonl", timing_gen=RUNS / "musique" / "full" / "timing.jsonl"),
    "locomo": dict(qc=RUNS / "locomo" / "planB" / "V4-500B" / "V4d" / "runs" / "V4d", qc_name="V4-500B", gen=RUNS / "locomo" / "planB" / "V4-500B" / "dense" / "gen",
                   dr=DRR.run_dir("locomo"), dr_name="(Q-A)",
                   timing_qc=RUNS / "locomo" / "planB" / "timing.jsonl", timing_gen=RUNS / "locomo" / "planB" / "timing.jsonl"),
}
GEN_KEY = re.compile(r"^dense-r(\d+)-g\d+$")
# GraphRefine (experiments/graphrefine.py, the main-table gr row): one call per original relation triple, all judged on the
# original KG, then one write-back (Eq. 11-13). Not in the fit (the constants stay those of section 1).
GR = {"2wiki": RUNS / "graphrefine" / "2wiki" / "full", "hotpotqa": RUNS / "graphrefine" / "hotpotqa" / "full",
      "musique": RUNS / "musique" / "full" / "graphrefine" / "musique" / "full", "locomo": RUNS / "locomo" / "full" / "graphrefine" / "locomo" / "full"}
GR_KEY = re.compile(r"^e(\d+)$")


def _jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def calls(p):
    """-> (distinct ok calls [first ok attempt per request_key], Counter of the other statuses, ok attempts)."""
    seen, out, other, n_ok = set(), [], Counter(), 0
    for a in _jsonl(p):
        if a.get("status") != "ok":
            other[a.get("status")] += 1
            continue
        n_ok += 1
        k = a.get("request_key")
        if k in seen:
            continue
        seen.add(k)
        u = a.get("usage") or {}
        out.append(dict(key=a.get("key"), qid=a.get("qid"), inp=u.get("prompt_tokens") or 0, out=u.get("completion_tokens") or 0,
                        lat=a.get("latency_s") or 0.0, cached=bool(a.get("cached")), time=a.get("time")))
    return out, other, n_ok


def load():
    L = {}
    for ds, s in SRC.items():
        L[ds] = {}
        for lab, p in (("refine", s["qc"] / "llm_attempts.jsonl"), ("judge", s["qc"] / "attempts.jsonl"), ("gen", s["gen"] / "attempts.jsonl"),
                       ("dr_llm", s["dr"] / "llm_attempts.jsonl"), ("dr_judge", s["dr"] / "attempts.jsonl")):
            c, other, n_ok = calls(p)
            L[ds][lab] = dict(calls=c, other=other, n_ok=n_ok, path=p)
    return L


# ---------------------------------------------------------------- constants
def fit_calls(ds, lab, L):
    """The calls the constants are fitted on: the logs of the first fit (the DeepRefine runs before the rerun), so that the
    rerun changes DeepRefine's calls and not the constants (QCover's and GraphRefine's times stay)."""
    if lab in ("dr_llm", "dr_judge"):
        return calls(DRR.old_run_dir(ds) / ("llm_attempts.jsonl" if lab == "dr_llm" else "attempts.jsonl"))[0]
    return L[ds][lab]["calls"]


def fit(L):
    from sklearn.linear_model import QuantileRegressor
    rows = [(c["inp"], c["out"], c["lat"]) for ds in DS for lab in L[ds] for c in fit_calls(ds, lab, L) if not c["cached"] and c["lat"] > 0]
    A = np.array(rows, dtype=float)
    X, y = A[:, :2] / 1000.0, A[:, 2]                          # per 1000 tokens
    q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(X, y)
    lad = (float(q.intercept_), float(q.coef_[0]) / 1000.0, float(q.coef_[1]) / 1000.0)
    M = np.column_stack([np.ones(len(y)), A[:, 0], A[:, 1]])
    ols = tuple(float(v) for v in np.linalg.lstsq(M, y, rcond=None)[0])
    return dict(n=len(y), lad=lad, ols=ols, lat_median=float(np.median(y)), in_median=float(np.median(A[:, 0])), out_median=float(np.median(A[:, 1])))


def t_call(c, k):
    t0, a, b = k
    return t0 + a * c["inp"] + b * c["out"]


# ---------------------------------------------------------------- schedules
def makespan(tasks, workers=WORKERS):
    """tasks in order -> finish time of list scheduling on `workers` identical workers."""
    h = [0.0] * workers
    heapq.heapify(h)
    for t in tasks:
        heapq.heappush(h, heapq.heappop(h) + t)
    return max(h) if h else 0.0


def qc_regions(ds, L):
    """-> (region order, {region: [refine calls]}, {region: [(judge call, weight)]}, unmatched judge calls, judge match counts)."""
    recs = _jsonl(SRC[ds]["qc"] / "queries.jsonl")
    order, last = [], {}
    for r in recs:
        if r["qid"] not in last:
            order.append(r["qid"])
        last[r["qid"]] = r
    pairs = defaultdict(set)
    for k, r in last.items():
        for e in r["edits"]:
            for t in (e.get("triple"), e.get("old")):
                if t and len(t) == 3:
                    pairs[(t[0], t[2])].add(k)
                    pairs[(t[2], t[0])].add(k)
    ref = defaultdict(list)
    for c in L[ds]["refine"]["calls"]:
        ref[c["key"]].append(c)
    jud, un, cnt = defaultdict(list), [], Counter()
    for c in L[ds]["judge"]["calls"]:
        p = str(c["key"]).split("|")
        cand = sorted(pairs.get((p[1], p[-1]), ())) if len(p) >= 4 else []
        cnt[min(len(cand), 2)] += 1
        if not cand:
            un.append(c)
        for k in cand:
            jud[k].append((c, 1.0 / len(cand)))
    extra = [k for k in ref if k not in last]                   # refine keys without a region record (none expected)
    return order + extra, ref, jud, un, cnt


def qc_estimate(ds, L, k):
    order, ref, jud, un, cnt = qc_regions(ds, L)
    tr = {r: sum(t_call(c, k) for c in ref.get(r, ())) for r in order}
    tj = {r: sum(w * t_call(c, k) for c, w in jud.get(r, ())) for r in order}
    tu = [t_call(c, k) for c in un]
    both = makespan([tr[r] + tj[r] for r in order] + tu)
    sr, sj = sum(tr.values()), sum(tj.values()) + sum(tu)
    return dict(regions=len(order), makespan=both, refine_only=makespan([tr[r] for r in order]), judge_only=makespan([tj[r] for r in order] + tu),
                sum_refine=sr, sum_judge=sj, refine_part=both * sr / (sr + sj), judge_part=both * sj / (sr + sj),
                max_region=max(tr[r] + tj[r] for r in order), judge_match=dict(cnt), judge_unmatched=len(un))


def qc_queries(ds):
    """Synthesized questions QCover's refine used: the batch_qids of each region's last record in queries.jsonl."""
    last = {}
    for r in _jsonl(SRC[ds]["qc"] / "queries.jsonl"):
        last[r["qid"]] = r
    return sum(len(r["batch_qids"]) for r in last.values())


def dr_estimate(ds, L, k):
    sl = sum(t_call(c, k) for c in L[ds]["dr_llm"]["calls"])
    sj = sum(t_call(c, k) for c in L[ds]["dr_judge"]["calls"])
    qs = {c["qid"] for c in L[ds]["dr_llm"]["calls"]}
    return dict(total=sl + sj, llm=sl, judge=sj, questions=len(_jsonl(SRC[ds]["dr"] / "queries.jsonl")), questions_with_calls=len(qs))


def gr_estimate(ds, k):
    """GraphRefine: its calls (llm_attempts.jsonl, distinct ok requests), the items (one per triple), the parsed ops
    (calls.jsonl, the last line of a key), the write-back counts (done.json); time = the calls in edge order on WORKERS
    workers (the triples are independent) and their serial sum."""
    d = GR[ds]
    cs, other, n_ok = calls(d / "llm_attempts.jsonl")
    items = _jsonl(d / "items.jsonl")
    per_key = Counter(c["key"] for c in cs)
    last = {}
    for r in _jsonl(d / "calls.jsonl"):
        last[r["key"]] = r
    ops = Counter(((r.get("parsed") or {}).get("op") or "unparsed") if r.get("status") == "ok" else "failed" for r in last.values())
    done = json.loads((d / "done.json").read_text(encoding="utf-8"))
    cs_sorted = sorted(cs, key=lambda c: int(GR_KEY.match(str(c["key"])).group(1)) if GR_KEY.match(str(c["key"])) else -1)
    ts = [t_call(c, k) for c in cs_sorted]
    meas = [c for c in cs if not c["cached"] and c["lat"] > 0]
    return dict(calls=len(cs), n_ok=n_ok, other=dict(other), items=len(items), keys=len(per_key), max_per_key=max(per_key.values()) if per_key else 0,
                ops=dict(ops), wb=done["write_back"], self_loops=done.get("self_loops"), edge_list=done.get("edge_list"),
                makespan=makespan(ts), serial=sum(ts), inp=sum(c["inp"] for c in cs), out=sum(c["out"] for c in cs),
                measured_n=len(meas), measured=sum(c["lat"] for c in meas), model_on_measured=sum(t_call(c, k) for c in meas),
                wall_s=done.get("wall_s"), workers=done["calls"].get("workers_start"), cached=sum(c["cached"] for c in cs), path=d)


def gen_estimate(ds, L, k):
    reg, bad = defaultdict(float), 0
    for c in L[ds]["gen"]["calls"]:
        m = GEN_KEY.match(str(c["key"]))
        if not m:
            bad += 1
            continue
        reg[int(m.group(1))] += t_call(c, k)
    order = sorted(reg)
    return dict(regions=len(order), makespan=makespan([reg[r] for r in order]), total=sum(reg.values()), unkeyed=bad)


# ---------------------------------------------------------------- wall clock (check)
def _stage(p, name):
    if not p.exists():
        return None
    v = [r["seconds"] for r in _jsonl(p) if r.get("stage") == name]
    return v[-1] if v else None


def _span(*cs):
    ts = []
    for c in cs:
        for x in c:
            if x.get("time"):
                try:
                    ts.append(datetime.fromisoformat(str(x["time"]).replace("Z", "+00:00")).timestamp())
                except ValueError:
                    pass
    return (max(ts) - min(ts)) if ts else None


def wall(ds, L):
    s = SRC[ds]
    a = lambda lab: L[ds][lab]["calls"]  # noqa: E731
    raw = lambda p: [x for x in _jsonl(p)]  # noqa: E731 -- every attempt (failed ones included) for the span
    dr_sum = json.loads((s["dr"] / "summary.json").read_text(encoding="utf-8"))
    meas = lambda labs: sum(c["lat"] for lab in labs for c in a(lab) if not c["cached"])  # noqa: E731
    fail = lambda labs: sum(x.get("latency_s") or 0 for lab in labs for x in raw(L[ds][lab]["path"]) if x.get("status") != "ok")  # noqa: E731
    return dict(qc_stage=_stage(s["timing_qc"], "refine"), qc_span=_span(raw(L[ds]["refine"]["path"]), raw(L[ds]["judge"]["path"])),
                qc_measured=meas(("refine", "judge")), qc_failed_lat=fail(("refine", "judge")),
                qc_cached=sum(c["cached"] for lab in ("refine", "judge") for c in a(lab)), qc_calls=sum(len(a(lab)) for lab in ("refine", "judge")),
                dr_seconds=dr_sum.get("seconds"), dr_span=_span(raw(L[ds]["dr_llm"]["path"]), raw(L[ds]["dr_judge"]["path"])),
                dr_measured=meas(("dr_llm", "dr_judge")), dr_cached=sum(c["cached"] for lab in ("dr_llm", "dr_judge") for c in a(lab)),
                dr_calls=sum(len(a(lab)) for lab in ("dr_llm", "dr_judge")),
                gen_stage=_stage(s["timing_gen"], "gen"), gen_span=_span(raw(L[ds]["gen"]["path"])), gen_measured=meas(("gen",)),
                gen_cached=sum(c["cached"] for c in a("gen")), gen_calls=len(a("gen")))


# ---------------------------------------------------------------- report
def main():
    L = load()
    F = fit(L)
    K = F["lad"]
    t0, a, b = K
    E = {ds: dict(qc=qc_estimate(ds, L, K), dr=dr_estimate(ds, L, K), gen=gen_estimate(ds, L, K), wall=wall(ds, L)) for ds in DS}
    Eo = {ds: dict(qc=qc_estimate(ds, L, F["ols"]), dr=dr_estimate(ds, L, F["ols"]), gen=gen_estimate(ds, L, F["ols"])) for ds in DS}
    h = lambda s: s / 3600.0  # noqa: E731
    tok = lambda ds, labs, f: sum(c[f] for lab in labs for c in L[ds][lab]["calls"])  # noqa: E731
    n = lambda ds, labs: sum(len(L[ds][lab]["calls"]) for lab in labs)  # noqa: E731

    # validation: model vs measured on the measured calls, per source
    val = []
    for ds in DS:
        for lab, name in (("refine", "QCover refine"), ("judge", "QCover old_fact 判定"), ("gen", "QCover 出题"), ("dr_llm", "DeepRefine LLM"), ("dr_judge", "DeepRefine is_wrong 判定")):
            m = [c for c in L[ds][lab]["calls"] if not c["cached"] and c["lat"] > 0]
            if m:
                val.append((ds, name, len(m), sum(c["lat"] for c in m), sum(t_call(c, K) for c in m), float(np.median([c["lat"] for c in m])),
                            float(np.median([t_call(c, K) for c in m]))))

    Lm = ["# QCover 与 DeepRefine 的 refinement 耗时估算", "",
          "代码：`experiments/time_estimate.py`（只读调用日志，不调用 API；本报告费用 $0）。只列数字，不作结论。", "",
          (DRR.NOTE + "时间模型的常数仍用重跑之前的同一批日志拟合，所以 QCover 和 GraphRefine 的时间不变。重跑没有 is_wrong 判定调用。" if DRR.NEW else "DeepRefine：重跑之前的运行。"), "",
          "## 0. 口径", "",
          "- 运行：主表的运行。QCover = 2Wiki V4-500-cap、HotpotQA V4-472、MuSiQue V4-500、LoCoMo V4-500B；DeepRefine = 主表 q 行的逐题 DeepRefine，"
          "2Wiki (Q-dev)（dev 500 题）、HotpotQA (Q-A)（A 472 题）、MuSiQue (Q-A)（A 500 题）、LoCoMo (Q-A)（A 500 题）。",
          "- QCover refinement = refine 调用（refine 运行的 `llm_attempts.jsonl`，prompt batch-v3-direct，每区域一个 key，含解析重试）+ old_fact 判定"
          "（同一运行的 `attempts.jsonl`，key `rel|s|r|o`：replace 的旧三元组判定，以及 insert 到已有边的实体对时的 is_wrong 判定）；不含出题。"
          "出题（`dense/gen/attempts.jsonl`，defect-gen-dense-v2）单列于附录。",
          "- DeepRefine refinement = (Q-*) 运行的完整逐题流程：DeepRefine 的全部 LLM 调用（`llm_attempts.jsonl`：判断循环、扩展、abduction、动作生成）"
          "+ 其 is_wrong 判定（`attempts.jsonl`，key `rel|...`）。",
          "- 调用：status = ok，每个 request_key 取第一次成功的调用（续跑的日志会从缓存重复记同一请求）；失败的传输尝试（超时、连接 / API 错误、限流）不进模型，单独计数。"
          "命中缓存的调用按其记录的 token 数照常计入（估算的是不用缓存时的耗时）。",
          "- 模型：每次调用 t = t0 + in_tokens / v_in + out_tokens / v_out；两种方法共用同一组常数。",
          "- 调度：QCover 区域之间并行，并发 %d，区域按运行顺序交给最先空闲的 worker（list scheduling）；区域内先 refine 调用、再该区域的 old_fact 判定，逐个串行。"
          "判定调用按其 (s, o) 实体对归到改动（新三元组或旧三元组）含该实体对的区域；对应 k 个区域时每个区域计 1/k；没有对应区域的作为单独任务。"
          "DeepRefine 题目按顺序串行（改动逐题累积），题内调用串行，即全部调用时间之和。出题（附录）同 QCover 的 refinement 调度（区域并行，并发 %d，区域内各小组串行）。" % (WORKERS, WORKERS),
          ""]
    # 1. constants
    Lm += ["## 1. 常数", "",
           "来源：上述全部日志中实测的调用（status = ok、未命中缓存、latency > 0、按 request_key 去重），共 %d 次；四个数据集、两种方法、出题与 refinement 合在一起拟合。"
           "主估计用中位数回归（最小绝对偏差，sklearn QuantileRegressor(quantile = 0.5, alpha = 0, solver = highs)）；最小二乘拟合列在旁边，只作对照。" % F["n"], "",
           "| 拟合 | t0（秒） | v_in（token/秒） | v_out（token/秒） |", "|---|---|---|---|",
           "| **中位数回归（采用）** | **%.3f** | **%.0f** | **%.1f** |" % (t0, 1 / a if a > 0 else float("inf"), 1 / b if b > 0 else float("inf")),
           "| 最小二乘（对照） | %.3f | %.0f | %.1f |" % (F["ols"][0], 1 / F["ols"][1] if F["ols"][1] > 0 else float("inf"), 1 / F["ols"][2] if F["ols"][2] > 0 else float("inf")), "",
           "拟合样本：延迟中位数 %.2f 秒，输入 token 中位数 %.0f，输出 token 中位数 %.0f。" % (F["lat_median"], F["in_median"], F["out_median"]), ""]
    Lm += ["### 1.1 模型对实测调用的复现（采用的常数）", "",
           "| 数据集 | 调用来源 | 实测调用数 | 实测延迟之和（h） | 模型之和（h） | 实测延迟中位数（秒） | 模型中位数（秒） |", "|---|---|---|---|---|---|---|"]
    for ds, name, nn, sm, sp, mm, mp in val:
        Lm.append("| %s | %s | %d | %.2f | %.2f | %.2f | %.2f |" % (TITLE[ds], name, nn, h(sm), h(sp), mm, mp))
    # 2. main
    Lm += ["", "## 2. refinement 耗时（估计，小时）", "",
           "| 数据集 | QCover（并发 %d） | 其中 refine | 其中 old_fact 判定 | DeepRefine（串行） | DeepRefine 题数 |" % WORKERS, "|---|---|---|---|---|---|"]
    for ds in DS:
        q, d = E[ds]["qc"], E[ds]["dr"]
        Lm.append("| %s | **%.2f** | %.2f | %.2f | **%.2f** | %d |" % (TITLE[ds], h(q["makespan"]), h(q["refine_part"]), h(q["judge_part"]), h(d["total"]), d["questions"]))
    Lm += ["", "QCover 的 refine / 判定拆分：合计（同一调度）按两部分的调用时间之和的比例分摊。各部分单独调度的结果与调用时间之和见下表。", "",
           "| 数据集 | 区域 | refine 调用 | old_fact 判定调用 | refine 单独调度（h） | 判定单独调度（h） | refine 调用时间之和（h） | 判定调用时间之和（h） | 最长区域（h） | 判定调用：1 个区域 / ≥2 个 / 无 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for ds in DS:
        q = E[ds]["qc"]
        jm = q["judge_match"]
        Lm.append("| %s | %d | %d | %d | %.2f | %.2f | %.2f | %.2f | %.2f | %d / %d / %d |" % (
            TITLE[ds], q["regions"], n(ds, ("refine",)), n(ds, ("judge",)), h(q["refine_only"]), h(q["judge_only"]), h(q["sum_refine"]), h(q["sum_judge"]),
            h(q["max_region"]), jm.get(1, 0), jm.get(2, 0), jm.get(0, 0)))
    Lm += ["", "| 数据集 | DeepRefine LLM 调用 | is_wrong 判定调用 | 有 LLM 调用的题 | LLM 调用（h） | 判定（h） | 合计（h） |", "|---|---|---|---|---|---|---|"]
    for ds in DS:
        d = E[ds]["dr"]
        Lm.append("| %s | %d | %d | %d | %.2f | %.2f | %.2f |" % (TITLE[ds], n(ds, ("dr_llm",)), n(ds, ("dr_judge",)), d["questions_with_calls"], h(d["llm"]), h(d["judge"]), h(d["total"])))
    Lm += ["", "token（按 request_key 去重后的调用）：", "", "| 数据集 | 方法 | 调用 | 输入 token | 输出 token |", "|---|---|---|---|---|"]
    for ds in DS:
        for name, labs in (("QCover refine", ("refine",)), ("QCover old_fact 判定", ("judge",)), ("DeepRefine（全部）", ("dr_llm", "dr_judge")), ("QCover 出题（附录）", ("gen",))):
            Lm.append("| %s | %s | %d | %d | %d |" % (TITLE[ds], name, n(ds, labs), tok(ds, labs, "inp"), tok(ds, labs, "out")))
    Lm += ["", "最小二乘常数下的同一估计（对照）：%s。" % "；".join(
        "%s QCover %.2f h、DeepRefine %.2f h、出题 %.2f h" % (TITLE[ds], h(Eo[ds]["qc"]["makespan"]), h(Eo[ds]["dr"]["total"]), h(Eo[ds]["gen"]["makespan"])) for ds in DS), ""]
    # 3. appendix: generation
    Lm += ["## 3. 附录：QCover 出题耗时（估计）", "",
           "| 数据集 | 区域 | 出题调用 | 出题（并发 %d，h） | 调用时间之和（h） |" % WORKERS, "|---|---|---|---|---|"]
    for ds in DS:
        g = E[ds]["gen"]
        Lm.append("| %s | %d | %d | %.2f | %.2f |" % (TITLE[ds], g["regions"], n(ds, ("gen",)), h(g["makespan"]), h(g["total"])))
    Lm += ["", "出题之外的 defect-check（HotpotQA、MuSiQue、LoCoMo 的抽样检查，60 / 30 / 30 次调用）不计入。", ""]
    # 4. wall clock
    Lm += ["## 4. 核对：日志中的实际墙钟时间（不进论文）", "",
           "实际运行与上面的模型在以下方面不同：命中缓存的调用几乎不耗时；失败的传输尝试（超时等）占用了 worker；墙钟还包含嵌入、写图等本地时间；"
           "QCover 的实际并发方式见各运行脚本。", "",
           "| 数据集 | 项 | 记录的阶段时间（h） | 调用时间戳跨度（h） | 未缓存调用的实测延迟之和（h） | 命中缓存 / 调用 | 失败尝试 / 其延迟之和（h） |", "|---|---|---|---|---|---|---|"]
    for ds in DS:
        w = E[ds]["wall"]
        ft = lambda v: "%.2f" % h(v) if v is not None else "—"  # noqa: E731
        fq = sum(sum(L[ds][lab]["other"].values()) for lab in ("refine", "judge"))
        Lm.append("| %s | QCover refinement（timing.jsonl refine） | %s | %s | %.2f | %d / %d | %d / %.2f |" % (
            TITLE[ds], ft(w["qc_stage"]), ft(w["qc_span"]), h(w["qc_measured"]), w["qc_cached"], w["qc_calls"], fq, h(w["qc_failed_lat"])))
        fd = sum(sum(L[ds][lab]["other"].values()) for lab in ("dr_llm", "dr_judge"))
        Lm.append("| %s | DeepRefine（summary.json seconds） | %s | %s | %.2f | %d / %d | %d / — |" % (
            TITLE[ds], ft(w["dr_seconds"]), ft(w["dr_span"]), h(w["dr_measured"]), w["dr_cached"], w["dr_calls"], fd))
        fg = sum(L[ds]["gen"]["other"].values())
        Lm.append("| %s | QCover 出题（timing.jsonl gen） | %s | %s | %.2f | %d / %d | %d / — |" % (
            TITLE[ds], ft(w["gen_stage"]), ft(w["gen_span"]), h(w["gen_measured"]), w["gen_cached"], w["gen_calls"], fg))
    Lm += ["", "失败尝试按状态：%s。" % "；".join("%s %s" % (TITLE[ds], ", ".join("%s %s" % (lab, dict(L[ds][lab]["other"])) for lab in L[ds] if L[ds][lab]["other"])) for ds in DS),
           "", "## 5. 日志", ""]
    for ds in DS:
        Lm.append("- %s：%s" % (TITLE[ds], "；".join("%s `%s`（成功尝试 %d，去重后 %d）" % (lab, L[ds][lab]["path"].relative_to(REPO), L[ds][lab]["n_ok"], len(L[ds][lab]["calls"])) for lab in L[ds])))
    # 6. paper table in seconds
    sec = []
    G = {ds: gr_estimate(ds, K) for ds in DS}
    for ds in DS:
        q, d, g = E[ds]["qc"], E[ds]["dr"], E[ds]["gen"]
        nq = qc_queries(ds)
        sec.append(dict(dataset=ds, deeprefine_refine_s="%d" % round(d["total"]), qcover_refine_s="%d" % round(q["makespan"]),
                        qcover_synthesis_s="%d" % round(g["makespan"]), deeprefine_queries=d["questions"], qcover_queries=nq,
                        deeprefine_s_per_query="%.2f" % (d["total"] / d["questions"]), qcover_s_per_query="%.2f" % (q["makespan"] / nq),
                        graphrefine_refine_s="%d" % round(G[ds]["makespan"]), graphrefine_llm_calls=G[ds]["calls"]))
    cols = list(sec[0])
    Lm += ["", "## 6. 论文用耗时表（秒）", "",
           "`reports/paper/time_table_seconds.csv`，由本脚本从上面的估算写出（同一组常数与调度，不调用 API）。", "",
           "| %s |" % " | ".join(cols), "|%s" % ("---|" * len(cols))]
    for r in sec:
        Lm.append("| %s |" % " | ".join(str(r[c]) for c in cols))
    Lm += ["", "各列口径：",
           "- deeprefine_refine_s：DeepRefine 的 refinement 估计秒数（第 2 节“DeepRefine（串行）”）：题目按顺序串行、题内调用串行，"
           "全部 LLM 调用（判断循环、扩展、abduction、动作生成）+ is_wrong 判定的模型时间之和；四舍五入为整数。",
           "- qcover_refine_s：QCover 的 refinement 估计秒数（第 2 节“QCover（并发 %d）”）：refine 调用 + old_fact 判定，区域之间并行、并发 %d，"
           "区域内先 refine 后判定串行；四舍五入为整数。" % (WORKERS, WORKERS),
           "- qcover_synthesis_s：QCover 出题（question synthesis，defect-gen-dense-v2）的估计秒数（第 3 节，附录用）：区域之间并行、并发 %d，区域内各小组串行；四舍五入为整数。" % WORKERS,
           "- deeprefine_queries：DeepRefine 处理的题数（(Q-*) 运行 `queries.jsonl` 的记录数：2Wiki dev 500、HotpotQA A 472、MuSiQue A 500、LoCoMo A 500）。",
           "- qcover_queries：QCover refine 用到的合成题数（refine 运行 `queries.jsonl` 每个区域最后一条记录的 batch_qids 之和，即去重后的合成题数）。",
           "- deeprefine_s_per_query = deeprefine_refine_s ÷ deeprefine_queries；qcover_s_per_query = qcover_refine_s ÷ qcover_queries；"
           "都用未取整的秒数相除，保留两位小数。qcover_s_per_query 不含出题时间。",
           "- graphrefine_refine_s：GraphRefine（主表 gr 行）的 refinement 估计秒数：每条原 KG 关系三元组一次调用，各三元组都在原 KG 上独立判断、全部判断后统一写回，"
           "故按调用并行、并发 %d（与 qcover_refine_s 相同），调用按边序交给最先空闲的 worker；同一组常数（第 1 节，GraphRefine 的调用不参与拟合）；四舍五入为整数。详见第 7 节。" % WORKERS,
           "- graphrefine_llm_calls：GraphRefine 的 LLM 调用总次数（`llm_attempts.jsonl` 中成功的调用，按 request_key 去重；无失败尝试）。", ""]
    # 7. GraphRefine
    Lm += ["## 7. GraphRefine", "",
           "运行：`experiments/graphrefine.py` 的 full 运行（主表 gr 行）；判断器 DeepSeek-V4.1-Flash，温度 0，关闭推理；实际并发 16。口径同第 0 节：成功调用按 request_key 去重，命中缓存的调用按记录的 token 计入；"
           "时间 = 同一组常数（第 1 节）下每次调用的模型时间，按调用并行、并发 %d 调度；串行之和列在旁边。第 6 节表的 graphrefine_refine_s 取并发 %d 的值。" % (WORKERS, WORKERS), "",
           "| 数据集 | 判断的三元组（items） | LLM 调用（去重后） | 每条三元组的调用数（最大） | 失败尝试 | 输入 token | 输出 token | **refinement（并发 %d，秒）** | 串行之和（秒） | 每次调用（秒） |" % WORKERS,
           "|---|---|---|---|---|---|---|---|---|---|"]
    for ds in DS:
        g = G[ds]
        Lm.append("| %s | %d | %d | %d | %d | %d | %d | **%d** | %d | %.2f |" % (TITLE[ds], g["items"], g["calls"], g["max_per_key"], sum(g["other"].values()),
                                                                          g["inp"], g["out"], round(g["makespan"]), round(g["serial"]), g["serial"] / g["calls"]))
    Lm += ["", "### 7.1 每条三元组一次调用、操作类型、是否新增三元组", "",
           "| 数据集 | 原 KG 关系边（含自环） / 自环（不判断） | KEEP | DELETE | FIX | REWRITE | 未解析（不变） | 写回后关系三元组 | 改变的边 | 新建节点 | 输出实体对已被占用而丢弃 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds in DS:
        g = G[ds]
        o, wb, c = g["ops"], g["wb"], g["wb"]["counts"]
        Lm.append("| %s | %d / %d | %d | %d | %d | %d | %d | %d | %d | %d | %d |" % (
            TITLE[ds], g["edge_list"], g["self_loops"], o.get("KEEP", 0), o.get("DELETE", 0), o.get("FIX", 0), o.get("REWRITE", 0),
            o.get("unparsed", 0) + o.get("failed", 0), wb["triples"], wb["changed_edges"], wb["new_nodes"], c.get("dropped_pair_held", 0)))
    Lm += ["", "- 每条三元组一次调用：items（每条非自环关系三元组一项，key `e<边序号>`）的数目 = 去重后的调用数，每个 key 恰好一次调用（上表“每条三元组的调用数（最大）”= 1），无失败尝试、无重问。",
           "- 操作只有 KEEP / DELETE / FIX / REWRITE（GraphRefine 公式 13：KEEP 保留原三元组，DELETE 删除，FIX / REWRITE 以一条输出三元组替换原三元组）；没有新增三元组的操作，"
           "每条输入三元组至多对应一条输出三元组，写回后的关系三元组数不超过原数（上表）。FIX / REWRITE 的输出实体名不在原 KG 中时新建节点（上表“新建节点”），"
           "新节点按 DeepRefine insert_edge 的方式连到另一端所在的文档节点（非关系边）。",
           "", "### 7.2 核对（不进论文）", "",
           "| 数据集 | 命中缓存 / 调用 | 未缓存调用的实测延迟之和（秒） | 同一批调用的模型之和（秒） | 实际墙钟（done.json wall_s，并发 16，秒） |", "|---|---|---|---|---|"]
    for ds in DS:
        g = G[ds]
        Lm.append("| %s | %d / %d | %d | %d | %.1f |" % (TITLE[ds], g["cached"], g["calls"], round(g["measured"]), round(g["model_on_measured"]), g["wall_s"]))
    Lm += ["", "日志：%s。" % "；".join("%s `%s`" % (TITLE[ds], (G[ds]["path"] / "llm_attempts.jsonl").relative_to(REPO)) for ds in DS), ""]
    with open(CSV_SEC, "w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(sec)
    REP.write_text("\n".join(Lm) + "\n", encoding="utf-8")

    rows = []
    for ds in DS:
        q, d, g = E[ds]["qc"], E[ds]["dr"], E[ds]["gen"]
        rows += [dict(dataset=ds, method="QCover", stage="refinement (refine + old_fact judge)", schedule="regions parallel, %d workers" % WORKERS,
                      calls=n(ds, ("refine", "judge")), in_tokens=tok(ds, ("refine", "judge"), "inp"), out_tokens=tok(ds, ("refine", "judge"), "out"), hours="%.2f" % h(q["makespan"])),
                 dict(dataset=ds, method="QCover", stage="refine (share of refinement)", schedule="", calls=n(ds, ("refine",)), in_tokens=tok(ds, ("refine",), "inp"),
                      out_tokens=tok(ds, ("refine",), "out"), hours="%.2f" % h(q["refine_part"])),
                 dict(dataset=ds, method="QCover", stage="old_fact judge (share of refinement)", schedule="", calls=n(ds, ("judge",)), in_tokens=tok(ds, ("judge",), "inp"),
                      out_tokens=tok(ds, ("judge",), "out"), hours="%.2f" % h(q["judge_part"])),
                 dict(dataset=ds, method="DeepRefine", stage="refinement (all calls)", schedule="questions serial, calls serial", calls=n(ds, ("dr_llm", "dr_judge")),
                      in_tokens=tok(ds, ("dr_llm", "dr_judge"), "inp"), out_tokens=tok(ds, ("dr_llm", "dr_judge"), "out"), hours="%.2f" % h(d["total"])),
                 dict(dataset=ds, method="QCover", stage="question generation (appendix)", schedule="regions parallel, %d workers" % WORKERS, calls=n(ds, ("gen",)),
                      in_tokens=tok(ds, ("gen",), "inp"), out_tokens=tok(ds, ("gen",), "out"), hours="%.2f" % h(g["makespan"]))]
    with open(CSV, "w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["dataset", "method", "stage", "schedule", "calls", "in_tokens", "out_tokens", "hours"])
        wr.writeheader()
        wr.writerows(rows)
    print("\n".join(Lm))


if __name__ == "__main__":
    main()
