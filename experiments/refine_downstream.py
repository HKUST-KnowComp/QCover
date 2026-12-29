"""Downstream refine experiment: refine the KG with four query sets, then
DeepRefine's RAG QA evaluation on the 1000 2WikiMultihopQA questions.

    PYTHONPATH=src:third_party python experiments/refine_downstream.py inputs       # offline
    PYTHONPATH=src:third_party python experiments/refine_downstream.py cost_probe   # 20 queries + 20 questions
    PYTHONPATH=src:third_party python experiments/refine_downstream.py estimate     # report: cost and time

inputs
  T            the KG relation triples (edge_list) taken from the supporting
               paragraphs of the 1000 benchmark questions: a paragraph
               ("title: sentences" of the context entry named in
               supporting_facts) is matched to the KG corpus (text_dict) by
               its text; a triple belongs to T when the passage (node file_id)
               of its head or of its tail is one of them -- the same
               endpoint -> passage rule as qcover.refine.passages
  ours_1000_targeted
               1000 of ours_all chosen greedily: a query covers its region's
               triples (triples + hub_triples) within T, the greedy step takes
               the largest new coverage (ties: qid order); once nothing new
               can be covered the remaining picks follow qid order
  groups       bench_1000 (the sample context, as DeepRefine's script);
               ours_1000, ours_1000_targeted, ours_all with original_chunk =
               the passages of all the triples of the query's region
               (runs/refine/downstream/queries/<group>.jsonl)

cost_probe     10 ours_all queries (region passages) and 10 bench_1000
               questions (seed 2026) refined with the configured model on
               fresh KG copies; the reader evaluation of the first 20
               benchmark questions on the original KG
estimate       per-query calls / tokens / time from the probe, times the group
               sizes, at the listed prices -> reports/refine_downstream/estimate.md

Model, endpoint, key, extra_body and prices: QCOVER_REFINE_* and
QCOVER_READER_* (.env). Reports list numbers only.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
ROOT = REPO / "runs" / "refine" / "downstream"
QDIR = ROOT / "queries"
QS = REPO / "runs" / "query_sets"
V2 = REPO / "runs" / "query_set_v2_onepr"
REP = config.reports_dir() / "refine_downstream"
GROUPS = {   # name: sample_idx (each group its own: no group replays another's replies)
    "bench_1000": 11, "ours_1000": 12, "ours_1000_targeted": 13, "ours_all": 14}
PROBE_SAMPLE = 7
PRICES = {   # $ per M input / output tokens
    "deepinfra (after its 0.3 discount)": (0.14, 0.42),
}


def _jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def dist(v, nd=1):
    v = np.asarray(v, dtype=float)
    f = "%." + str(nd) + "f"
    return dict(mean=float(v.mean()), median=float(np.median(v)), p10=float(np.percentile(v, 10)),
                p90=float(np.percentile(v, 90)), min=float(v.min()), max=float(v.max()),
                text=("均值 " + f + "，中位数 " + f + "，p10 " + f + "，p90 " + f + "，最小 %d，最大 %d") % (
                    v.mean(), np.median(v), np.percentile(v, 10), np.percentile(v, 90), v.min(), v.max()))


# ---------------------------------------------------------------- inputs
def greedy_cover(cands, k):
    """cands: [(qid, set of covered ids)] in tie order -> (chosen qids, gains)."""
    covered, chosen, gains = set(), [], []
    left = list(cands)
    while left and len(chosen) < k:
        best_i, best_g = 0, -1
        for i, (_q, s) in enumerate(left):
            g = len(s - covered)
            if g > best_g:
                best_i, best_g = i, g
        q, s = left.pop(best_i)
        chosen.append(q)
        gains.append(best_g)
        covered |= s
    return chosen, gains


def inputs():
    from qcover.io import data as qdata
    from qcover.io.datasets import sha256
    from qcover.refine.passages import PassageIndex
    from qcover.retrievers._pins import load_deeprefine
    fmt = load_deeprefine().DeepRefine.format_original_chunk
    data = qdata.load_retrieval_data("2wiki")
    pix = PassageIndex(data)
    edge_list = data["edge_list"]
    text_id = {}
    for k, v in data["text_dict"].items():
        text_id.setdefault(v, k)

    # supporting passages of the benchmark questions
    samples = json.load(open(config.data_root() / "benchmarks" / "2wikimultihopqa.json", encoding="utf-8"))
    sup, n_par, n_found = set(), 0, 0
    for s in samples:
        ctx = {t: sents for t, sents in s["context"]}
        for title in dict.fromkeys(t for t, _i in s["supporting_facts"]):
            n_par += 1
            if title not in ctx:
                continue
            tid = text_id.get("%s: %s" % (title, " ".join(ctx[title])))
            if tid is not None:
                n_found += 1
                sup.add(tid)
    T = {i for i, (u, v) in enumerate(edge_list) if pix.file_of.get(u) in sup or pix.file_of.get(v) in sup}
    T_both = {i for i, (u, v) in enumerate(edge_list) if pix.file_of.get(u) in sup and pix.file_of.get(v) in sup}

    regions = {r["region"]: r for r in _jsonl(V2 / "regions.jsonl")}
    reg_edges = {k: [t["edge_list_idx"] for t in r["triples"] + r["hub_triples"]] for k, r in regions.items()}
    ours_all = _jsonl(QS / "ours_all.jsonl")
    ours_1000 = _jsonl(QS / "ours_1000.jsonl")
    cover = {q["qid"]: set(reg_edges[q["source"]["region"]]) & T for q in ours_all}
    order = sorted(cover)
    chosen, gains = greedy_cover([(q, cover[q]) for q in order], 1000)
    by = {q["qid"]: q for q in ours_all}
    targeted = [dict(by[q], set="ours_1000_targeted", rank=i + 1, new_coverage=g, coverage=len(cover[q]))
                for i, (q, g) in enumerate(zip(chosen, gains))]
    _write_jsonl(QS / "ours_1000_targeted.jsonl", targeted)

    def cov(qids):
        u = set().union(*(cover[q] for q in qids)) if qids else set()
        return dict(covered=len(u), share=len(u) / len(T))
    all_region_T = set().union(*(set(e) & T for e in reg_edges.values()))
    stats = dict(
        supporting_paragraphs=n_par, supporting_paragraphs_in_corpus=n_found, supporting_passages=len(sup),
        T=len(T), T_both_endpoints=len(T_both), edge_list=len(edge_list),
        T_in_some_region=len(all_region_T),
        coverage={"ours_1000_targeted": cov(chosen), "ours_1000": cov([q["qid"] for q in ours_1000]),
                  "ours_all": cov(order)},
        targeted_positive_gain=sum(1 for g in gains if g > 0),
        targeted_overlap_with_ours_1000=len(set(chosen) & {q["qid"] for q in ours_1000}),
        ours_1000_targeted_sha256=sha256(QS / "ours_1000_targeted.jsonl"))

    # the refine inputs of the four groups
    def region_rows(rows, group):
        out = []
        for q in rows:
            ps = pix.passages_for_edges(reg_edges[q["source"]["region"]])
            chunk = [t for _f, t in ps]
            out.append(dict(q, set=group, original_chunk=chunk, chunk_text=fmt(chunk),
                            passage_ids=[f for f, _t in ps], passages_rule="region"))
        return out
    group_rows = {"bench_1000": _jsonl(QS / "bench_1000.jsonl"),
                  "ours_1000": region_rows(ours_1000, "ours_1000"),
                  "ours_1000_targeted": region_rows(targeted, "ours_1000_targeted"),
                  "ours_all": region_rows(ours_all, "ours_all")}
    stats["groups"] = {}
    for g, rows in group_rows.items():
        _write_jsonl(QDIR / (g + ".jsonl"), rows)
        if g == "bench_1000":
            n = [len(r["original_chunk"]) for r in rows]
            w = [sum(len(("%s: %s" % (t, " ".join(ss))).split()) for t, ss in r["original_chunk"]) for r in rows]
        else:
            n = [len(r["original_chunk"]) for r in rows]
            w = [sum(len(t.split()) for t in r["original_chunk"]) for r in rows]
        stats["groups"][g] = dict(queries=len(rows), passages=dist(n), words=dist(w, 0),
                                  sha256=sha256(QDIR / (g + ".jsonl")))
    (ROOT / "inputs.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "groups"}, indent=1, ensure_ascii=False))
    for g, s in stats["groups"].items():
        print(g, s["queries"], "passages:", s["passages"]["text"], "| words:", s["words"]["text"])
    inputs_report()


def inputs_report():
    s = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    c = s["coverage"]
    L = ["# 下游 refine 实验的输入：目标集合 T、ours_1000_targeted 与各组段落", "",
         "离线构建，不调用模型。代码：`experiments/refine_downstream.py`（`inputs`）。只列数字。", "",
         "## 1. 目标集合 T", "",
         "bench 1000 题的支撑段落：supporting_facts 中每题不重复的标题对应 context 中的段落，按「标题: 句子」文本与 KG 语料 `text_dict` 匹配。"
         "一条 KG 关系三元组（edge_list）属于 T，当且仅当其头或尾实体的来源段落（节点 file_id）是这些段落之一（与 `qcover.refine.passages` 相同的端点 → 段落规则）。", "",
         "| 项 | 数 |", "|---|---|",
         "| 支撑段落（每题不重复标题之和） | %d |" % s["supporting_paragraphs"],
         "| 其中在 KG 语料中找到 | %d |" % s["supporting_paragraphs_in_corpus"],
         "| 不重复的支撑段落（语料 id） | %d |" % s["supporting_passages"],
         "| KG 关系三元组（edge_list） | %d |" % s["edge_list"],
         "| **T**（头或尾的段落是支撑段落） | **%d** |" % s["T"],
         "| 对照：头和尾的段落都是支撑段落 | %d |" % s["T_both_endpoints"],
         "| T 中落在某个区域里的 | %d |" % s["T_in_some_region"], "",
         "## 2. 覆盖 T 的比例", "",
         "一条 query 覆盖其区域的三元组（triples + hub_triples）与 T 的交集。ours_1000_targeted：从 ours_all 中贪心选 1000 条，每步取新增覆盖最大的（同分按 qid 顺序）。", "",
         "| 集合 | 条数 | 覆盖 T 的三元组 | 比例 |", "|---|---|---|---|"]
    for g, n in (("ours_1000_targeted", 1000), ("ours_1000", 1000), ("ours_all", 3726)):
        L.append("| %s | %d | %d | %.1f%% |" % (g, n, c[g]["covered"], 100 * c[g]["share"]))
    L += ["", "ours_1000_targeted 中新增覆盖为正的：%d 条；与 ours_1000 重合：%d 条。文件 `runs/query_sets/ours_1000_targeted.jsonl`，sha256 `%s…`。" % (
        s["targeted_positive_gain"], s["targeted_overlap_with_ours_1000"], s["ours_1000_targeted_sha256"][:16]), "",
          "## 3. 各组 refine 输入的段落", "",
          "bench_1000：样本的整个 context（DeepRefine benchmark 脚本的做法）。ours 三组：query 所在区域全部三元组两端实体的来源段落（试点中的 region 配法）。"
          "文件在 `runs/refine/downstream/queries/`（git 忽略）。", "",
          "| 组 | 条数 | 每题段落数 | 每题词数 |", "|---|---|---|---|"]
    for g, gs in s["groups"].items():
        L.append("| %s | %d | %s | %s |" % (g, gs["queries"], gs["passages"]["text"], gs["words"]["text"]))
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "inputs.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return s


# ---------------------------------------------------------------- runs
def make_llm(att, sample_idx, meta):
    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient
    from qcover.refine.llm import RefineLLM, openai_transport, refine_endpoint
    from qcover.refine.runner import refine_settings
    model, base_url, api_key, extra = refine_endpoint()
    transport = None if config.env("QCOVER_OFFLINE") else openai_transport(base_url, api_key)
    llm = RefineLLM(LLMClient(transport, CallCache(), att), model, extra_body=extra,
                    default_max_new_tokens=refine_settings()["default_max_new_tokens"], meta=meta,
                    sample_idx=sample_idx)
    return llm, model, extra


def refine_group(name, queries, root, sample_idx, export):
    from qcover.refine.runner import RefineRun, refine_settings
    from qcover.retrievers.encoders import cached_sentence_encoder
    run = RefineRun(name, queries, root=root, settings=refine_settings())
    run.dir.mkdir(parents=True, exist_ok=True)
    if (run.dir / "summary.json").exists():
        return json.loads((run.dir / "summary.json").read_text(encoding="utf-8"))
    att = open(run.p("llm_attempts.jsonl"), "a", encoding="utf-8")
    llm, model, extra = make_llm(att, sample_idx, dict(run=name))
    t0 = time.time()
    run.start(cached_sentence_encoder(), llm, dataset="2wiki",
              run_info=dict(refine_model=model, refine_extra_body=extra, sample_idx=sample_idx))
    t_start = time.time() - t0
    run.refine_all()
    t1 = time.time()
    summary = run.finish(export=export)
    summary.update(seconds_start=round(t_start, 1), seconds_finish=round(time.time() - t1, 1),
                   refine_model=model)
    run.p("summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    att.close()
    return summary


def rag_eval(data, out, n=None, qids=None, workers=1):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(REPO / p) for p in ("src", "third_party")))
    cmd = [sys.executable, "-m", "qcover.refine.rag_eval", "--data", str(data), "--out", str(out)]
    cmd += ["--qids", str(qids)] if qids else ["--n", str(n)]
    if workers > 1:
        cmd += ["--workers", str(workers)]
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "stdout.log", "w", encoding="utf-8") as fh:
        r = subprocess.run(cmd, env=env, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit("rag_eval failed (%d), see %s/stdout.log" % (r.returncode, out))
    return json.loads((Path(out) / "summary.json").read_text(encoding="utf-8"))


def cost_probe():
    pdir = ROOT / "cost_probe"
    rng = np.random.default_rng(config.seed())
    ours = _jsonl(QDIR / "ours_all.jsonl")
    bench = _jsonl(QDIR / "bench_1000.jsonl")
    ours_s = [ours[i] for i in rng.choice(len(ours), size=10, replace=False)]
    bench_s = [bench[i] for i in rng.choice(len(bench), size=10, replace=False)]
    for name, qs in (("ours10", ours_s), ("bench10", bench_s)):
        s = refine_group(name, qs, pdir, PROBE_SAMPLE, export=False)
        print(name, json.dumps({k: s[k] for k in ("queries", "errors", "llm_calls", "llm_failed", "llm_thinking",
                                                  "llm_truncated", "prompt_tokens", "completion_tokens",
                                                  "seconds")}))
    ev = rag_eval("original", pdir / "rag_eval_original_20", n=20)
    print("reader", json.dumps({k: ev[k] for k in ("questions", "reader_calls", "reader_failed",
                                                   "reader_thinking", "reader_truncated", "tokens", "seconds")}))


# ---------------------------------------------------------------- formal run
EVAL_WORKERS = 8
TICK = 30                     # seconds between monitor ticks
WINDOW = 300                  # seconds of attempts looked at for 429 / timeout
PAUSE_MIN, PAUSE_SHARE = 5, 0.05
RESUME_QUIET = 600            # resume a paused group after this long without 429 / timeout
MAX_RESTARTS = 3


def refine_one(group):
    """One refine group (its own process): resumable, exports kg_after at the end."""
    s = refine_group(group, _jsonl(QDIR / (group + ".jsonl")), ROOT, GROUPS[group], export=True)
    print(group, "done", json.dumps({k: s[k] for k in ("queries", "errors", "llm_calls", "writes_changing_kg")}))


def _env():
    return dict(os.environ, PYTHONPATH=os.pathsep.join(str(REPO / p) for p in ("src", "third_party")),
                PYTHONUNBUFFERED="1", PYTHONHASHSEED="0")  # fixed set order in atlas_rag retrievers


def _count_lines(path):
    try:
        with open(path, "rb") as fh:
            return sum(1 for _ in fh)
    except FileNotFoundError:
        return 0


class AttemptTail:
    """New lines of an attempts.jsonl since the last read -> (time, bad, ok) events."""

    def __init__(self, path):
        self.path, self.pos = Path(path), 0

    def read(self):
        out = []
        if not self.path.exists():
            return out
        with open(self.path, encoding="utf-8") as fh:
            fh.seek(self.pos)
            for line in fh:
                if not line.endswith("\n"):
                    break
                self.pos += len(line.encode("utf-8"))
                try:
                    a = json.loads(line)
                except ValueError:
                    continue
                out.append(a.get("status"))
        return out


def status(write=True):
    """Progress of every group and evaluation -> text (also runs/refine/downstream/progress.txt)."""
    pin, pout = float(config.env("QCOVER_REFINE_PRICE_IN_PER_MTOK", "0")), \
        float(config.env("QCOVER_REFINE_PRICE_OUT_PER_MTOK", "0"))
    rin, rout = float(config.env("QCOVER_READER_PRICE_IN_PER_MTOK", "0")), \
        float(config.env("QCOVER_READER_PRICE_OUT_PER_MTOK", "0"))
    orch = json.loads((ROOT / "orchestrator.json").read_text(encoding="utf-8")) \
        if (ROOT / "orchestrator.json").exists() else {}
    L = ["DeepSeek V4.1 Flash 下游 refine 实验 —— %s" % time.strftime("%Y-%m-%d %H:%M:%S"), "",
         "refine 组              状态       完成/总数     进度   最近50条均速   预计剩余   调用   失败  429/超时  思考  截断   出错  改动KG的写入   费用$"]
    total_cost = 0.0
    for g in GROUPS:
        d = ROOT / g
        n_total = _count_lines(QDIR / (g + ".jsonl"))
        recs = _jsonl(d / "queries.jsonl") if (d / "queries.jsonl").exists() else []
        done = len(recs)
        st = orch.get("groups", {}).get(g, {}).get("state", "—")
        if (d / "summary.json").exists():
            st = "完成" if (d / "export" / "export.json").exists() else "收尾中"
        last = recs[-50:]
        per = np.mean([r["latency_s"] for r in last]) if last else None
        eta = "%.1f 小时" % (per * (n_total - done) / 3600) if per and done < n_total else "—"
        att = [json.loads(x) for x in open(d / "llm_attempts.jsonl", encoding="utf-8")] \
            if (d / "llm_attempts.jsonl").exists() else []
        bad = sum(1 for a in att if a.get("status") in ("rate_limited", "timeout"))
        cost = sum(r["prompt_tokens"] * pin + r["completion_tokens"] * pout for r in recs) / 1e6
        total_cost += cost
        L.append("%-22s %-9s %5d/%-6d %6.1f%%  %8s s    %9s  %5d  %4d  %7d  %4d  %4d  %5d  %10d   %6.3f" % (
            g, st, done, n_total, 100.0 * done / max(n_total, 1), "%.2f" % per if per else "—", eta,
            sum(r["llm_calls"] for r in recs), sum(r["llm_failed"] for r in recs), bad,
            sum(r.get("llm_thinking", 0) for r in recs), sum(r.get("llm_truncated", 0) for r in recs),
            sum(1 for r in recs if r["error"]), sum(r.get("writes_changing_kg", 0) for r in recs), cost))
    L += ["", "评测（1000 题，SimpleGraph + Subgraph）"
          "     状态       已完成题数   调用   来自缓存   失败  思考  截断   并发调整   费用$"]
    for kg in ["original"] + list(GROUPS):
        d = ROOT / "eval" / kg
        done = _count_lines(d / "results.jsonl")
        st = orch.get("evals", {}).get(kg, {}).get("state", "等待")
        att = [json.loads(x) for x in open(d / "attempts.jsonl", encoding="utf-8")] \
            if (d / "attempts.jsonl").exists() else []
        ok = [a for a in att if a.get("status") == "ok"]
        cost = sum(((a.get("usage") or {}).get("prompt_tokens") or 0) * rin +
                   ((a.get("usage") or {}).get("completion_tokens") or 0) * rout
                   for a in ok if not a.get("cached")) / 1e6
        total_cost += cost
        s = json.loads((d / "summary.json").read_text(encoding="utf-8")) if (d / "summary.json").exists() else {}
        if s:
            st = "完成"
        L.append("  %-36s %-9s %5d/1000   %6d   %7d  %4d  %4d  %4d   %8s   %6.3f" % (
            kg, st, done, len(att), sum(1 for a in ok if a.get("cached")),
            sum(1 for a in att if a.get("status") != "ok"), s.get("reader_thinking", 0), s.get("reader_truncated", 0),
            len(s.get("concurrency_events", [])) if s else "—", cost))
    ev = orch.get("events", [])
    L += ["", "累计费用（按 .env 价格，未计提示缓存折扣）：$%.3f" % total_cost,
          "调度事件（暂停 / 恢复 / 重启）：%d%s" % (len(ev), "" if not ev else "，最近：" + json.dumps(ev[-1], ensure_ascii=False)),
          "", "说明：进度表每 %d 秒由调度器更新；任何时候都可以运行 `python experiments/refine_downstream.py status` 重新计算。" % TICK]
    text = "\n".join(L) + "\n"
    if write:
        (ROOT / "progress.txt").write_text(text, encoding="utf-8")
    return text


def run_all():
    """Orchestrator: 4 refine processes at once; the original-KG evaluation right
    away, each group's evaluation when its export is there (one evaluation at
    a time, EVAL_WORKERS questions at once, rag_eval halves them on 429s).
    Too many 429 / timeouts in the refine attempts -> one group is paused
    (terminated; it resumes later from its last checkpoint, the redone queries
    replay from the cache) and resumed after RESUME_QUIET seconds without any."""
    import collections
    ROOT.mkdir(parents=True, exist_ok=True)
    state_path = ROOT / "orchestrator.json"
    orch = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    orch.setdefault("events", [])
    orch["started"] = orch.get("started") or time.strftime("%Y-%m-%dT%H:%M:%S")
    groups = {g: dict(orch.get("groups", {}).get(g, {}), state="待启动", restarts=orch.get("groups", {})
                      .get(g, {}).get("restarts", 0)) for g in GROUPS}
    evals = {kg: dict(state="等待") for kg in ["original"] + list(GROUPS)}
    procs, eval_proc = {}, None
    tails = {g: AttemptTail(ROOT / g / "llm_attempts.jsonl") for g in GROUPS}
    for t in tails.values():
        t.read()                                          # only new attempts count
    window = collections.deque()
    last_bad = 0.0

    def event(kind, **kw):
        e = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), event=kind, **kw)
        orch["events"].append(e)
        print(json.dumps(e, ensure_ascii=False), flush=True)

    def launch(g):
        log = open(ROOT / (g + ".log"), "a", encoding="utf-8")
        procs[g] = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "refine_one", "--group", g],
                                    cwd=REPO, env=_env(), stdout=log, stderr=subprocess.STDOUT)
        groups[g]["state"] = "运行中"
        groups[g]["pid"] = procs[g].pid

    def save():
        orch["groups"], orch["evals"] = groups, evals
        state_path.write_text(json.dumps(orch, indent=1, ensure_ascii=False), encoding="utf-8")

    def done(g):
        return (ROOT / g / "summary.json").exists() and (ROOT / g / "export" / "export.json").exists()

    for g in GROUPS:
        if done(g):
            groups[g]["state"] = "完成"
        else:
            launch(g)
    while True:
        now = time.time()
        # refine processes
        for g, p in list(procs.items()):
            rc = p.poll()
            if rc is None:
                continue
            del procs[g]
            if done(g):
                groups[g]["state"] = "完成"
                event("refine_done", group=g)
            elif groups[g]["state"] == "已暂停":
                pass
            else:
                groups[g]["restarts"] += 1
                event("refine_exit", group=g, returncode=rc, restarts=groups[g]["restarts"])
                if groups[g]["restarts"] <= MAX_RESTARTS:
                    launch(g)
                else:
                    groups[g]["state"] = "失败"
        # 429 / timeouts in the refine attempts
        bad = ok = 0
        for t in tails.values():
            for s in t.read():
                if s in ("rate_limited", "timeout"):
                    bad += 1
                else:
                    ok += 1
        window.append((now, bad, ok))
        while window and window[0][0] < now - WINDOW:
            window.popleft()
        wb, wt = sum(b for _t, b, _o in window), sum(b + o for _t, b, o in window)
        if bad:
            last_bad = now
        running = [g for g in procs if groups[g]["state"] == "运行中"]
        if wb >= PAUSE_MIN and wb > PAUSE_SHARE * max(wt, 1) and len(running) > 1:
            left = {g: _count_lines(QDIR / (g + ".jsonl")) - _count_lines(ROOT / g / "queries.jsonl")
                    for g in running}
            g = min(left, key=left.get)
            groups[g]["state"] = "已暂停"
            procs[g].terminate()
            procs[g].wait()
            del procs[g]
            event("pause", group=g, window_bad=wb, window_attempts=wt)
            window.clear()
        paused = [g for g in GROUPS if groups[g]["state"] == "已暂停"]
        if paused and now - last_bad > RESUME_QUIET:
            launch(paused[0])
            event("resume", group=paused[0])
        # evaluations, one at a time
        if eval_proc is not None and eval_proc[1].poll() is not None:
            kg, p = eval_proc
            eval_proc = None
            if (ROOT / "eval" / kg / "summary.json").exists():
                evals[kg]["state"] = "完成"
                event("eval_done", kg=kg)
            else:
                evals[kg]["restarts"] = evals[kg].get("restarts", 0) + 1
                evals[kg]["state"] = "等待" if evals[kg]["restarts"] <= MAX_RESTARTS else "失败"
                event("eval_exit", kg=kg, returncode=p.returncode, restarts=evals[kg]["restarts"])
        if eval_proc is None:
            for kg in evals:
                if evals[kg]["state"] != "等待":
                    continue
                if (ROOT / "eval" / kg / "summary.json").exists():
                    evals[kg]["state"] = "完成"
                    continue
                if kg != "original" and not done(kg):
                    continue
                data = "original" if kg == "original" else str(ROOT / kg / "export")
                out = ROOT / "eval" / kg
                out.mkdir(parents=True, exist_ok=True)
                log = open(out / "stdout.log", "a", encoding="utf-8")
                p = subprocess.Popen([sys.executable, "-m", "qcover.refine.rag_eval", "--data", data,
                                      "--out", str(out), "--n", "1000", "--workers", str(EVAL_WORKERS)],
                                     cwd=REPO, env=_env(), stdout=log, stderr=subprocess.STDOUT)
                eval_proc = (kg, p)
                evals[kg]["state"] = "运行中"
                event("eval_start", kg=kg, workers=EVAL_WORKERS)
                break
        save()
        status()
        if all(groups[g]["state"] in ("完成", "失败") for g in GROUPS) and eval_proc is None and \
                all(evals[k]["state"] in ("完成", "失败") for k in evals):
            orch["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            save()
            status()
            print("all done", flush=True)
            return
        time.sleep(TICK)


# ---------------------------------------------------------------- report
RETRIEVERS = ("SimpleGraphRetriever", "SubgraphRetriever")


def _pct(a, b):
    return "%d / %d（%.1f%%）" % (a, b, 100.0 * a / b) if b else "—"


def _ts(s):
    return time.mktime(time.strptime(s, "%Y-%m-%dT%H:%M:%S"))


def report():
    pin, pout = float(config.env("QCOVER_REFINE_PRICE_IN_PER_MTOK")), float(config.env("QCOVER_REFINE_PRICE_OUT_PER_MTOK"))
    rin, rout = float(config.env("QCOVER_READER_PRICE_IN_PER_MTOK")), float(config.env("QCOVER_READER_PRICE_OUT_PER_MTOK"))
    orch = json.loads((ROOT / "orchestrator.json").read_text(encoding="utf-8"))
    inp = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    ev_by_kind = Counter(e["event"] for e in orch["events"])
    done_at = {e["group"]: e["time"] for e in orch["events"] if e["event"] == "refine_done"}
    eval_start = {e["kg"]: e["time"] for e in orch["events"] if e["event"] == "eval_start"}
    eval_done = {e["kg"]: e["time"] for e in orch["events"] if e["event"] == "eval_done"}
    info0 = json.loads((ROOT / "ours_all" / "run.json").read_text(encoding="utf-8"))
    # a partial report covers the finished groups and evaluations only
    groups = [g for g in GROUPS if (ROOT / g / "summary.json").exists()]
    kgs = [kg for kg in ["original"] + list(GROUPS) if (ROOT / "eval" / kg / "summary.json").exists()]
    partial = len(groups) < len(GROUPS) or len(kgs) < len(GROUPS) + 1
    L = ["# 下游 refine 实验：结果（DeepSeek V4.1 Flash）" + ("（部分：%s）" % time.strftime("%Y-%m-%d %H:%M")
                                                            if partial else ""), "",
         *(["**部分结果**：已完成的 refine 组：%s；已完成的评测：%s。" % ("、".join(groups) or "无", "、".join(kgs) or "无"), ""]
           if partial else []),
         "代码：`experiments/refine_downstream.py`；运行目录 `runs/refine/downstream/`（git 忽略）。只列数字，不作结论。"
         "输入（T、ours_1000_targeted、各组段落）见 `inputs.md`，模型探测见 `model_probe.md`，事前推算见 `estimate.md`。", "",
         "- refine 与评测阅读模型：`%s`（deepinfra），extra_body `%s`" % (info0["refine_model"],
                                                                 json.dumps(info0["refine_extra_body"])),
         "- refine 参数（各组相同，configs/default.yaml `refine`）：" + ", ".join(
             "%s=%s" % (k, info0["settings"][k]) for k in ("base_top_k", "max_hops", "max_triple_num",
                                                          "max_triple_num_by_step", "history_horizon_size",
                                                          "skip_action_if_answerable", "max_actions",
                                                          "max_format_retry", "checkpoint_every")),
         "- 每组从原始 KG 的独立副本开始（source/、kg_before/、checkpoints/、kg_after/、changes/、export/），组内按顺序累积修改；"
         "4 组作为 4 个独立进程同时运行。每组一个 sample_idx（%s），组间不共用调用缓存。" % ", ".join(
             "%s %d" % kv for kv in GROUPS.items()),
         "- 段落：bench_1000 用样本的整个 context；ours 三组用 query 所在区域全部三元组的来源段落。",
         "- 评测：DeepRefine 自带 atlas_rag 的 RAGBenchmark._process_single_sample，bench 1000 题，SimpleGraph 与 Subgraph，topN 10，"
         "每个 KG 都从导出的检索数据（连续 faiss id）加载（原始 KG 用 qcover 的检索数据）；%d 个题目并发（429 / 超时过多时自动减半）。"
         "相同的请求（例如 Subgraph 的实体抽取调用，以及检索结果不变时的回答调用）在各 KG 之间从缓存回放。" % EVAL_WORKERS,
         "- 调度事件：%s。" % ("，".join("%s %d" % kv for kv in sorted(ev_by_kind.items()))), ""]

    # ---- refine
    L += ["## 1. refine", "",
          "| 指标 | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    rows = {}
    for g in groups:
        d = ROOT / g
        recs = _jsonl(d / "queries.jsonl")
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        top = [w for r in recs for w in r["writes"]]
        oc = Counter((w["op"], w.get("outcome")) for w in top)
        noop = [w for w in top if w.get("outcome") == "noop_existing_edge"]
        same = sum(1 for w in noop if (w.get("existing_relation") or "").strip().lower() == w["args"][1].strip().lower())
        n = len(recs)
        P, O = sum(r["prompt_tokens"] for r in recs), sum(r["completion_tokens"] for r in recs)
        disc = _count_lines(d / "queries_discarded.jsonl")
        wall = (_ts(done_at[g]) - _ts(orch["started"])) / 3600 if g in done_at else None
        rows[g] = [
            ("query 数", str(n)), ("出错的 query", str(sum(1 for r in recs if r["error"]))),
            ("第一步即判为可答", _pct(sum(r["answerable_first"] for r in recs), n)),
            ("最终判为可答", _pct(sum(r["answerable_last"] for r in recs), n)),
            ("提出修改的 query", _pct(sum(1 for r in recs if r["actions_proposed"]), n)),
            ("提出的动作 / 执行的写入", "%d / %d" % (sum(r["actions_proposed"] for r in recs), len(top))),
            ("改动 KG 的写入", str(sum(1 for w in top if w.get("outcome") in ("added", "deleted", "replaced")))),
            ("— insert（added）", str(oc[("insert_edge", "added")])),
            ("— delete（deleted）", str(oc[("delete_edge", "deleted")])),
            ("— replace（replaced）", str(oc[("replace_node", "replaced")])),
            ("因已有边而无效的 insert", "%d（关系相同 %d，不同 %d）" % (len(noop), same, len(noop) - same)),
            ("其他无效写入", "%d（%s）" % (
                sum(k for (op, o), k in oc.items() if o not in ("added", "deleted", "replaced", "noop_existing_edge")),
                "，".join("%s:%s %d" % (op, o, k) for (op, o), k in sorted(oc.items())
                         if o not in ("added", "deleted", "replaced", "noop_existing_edge")) or "无")),
            ("修改清单（kg_before → kg_after）", "，".join("%s %d" % kv for kv in s["changes"].items())),
            ("kg_after 一致性 / 原 KG 未改动", "%s / %s" % (s["consistency"].get("consistent"), s.get("source_unchanged"))),
            ("LLM 调用（其中来自缓存）", "%d（%d）" % (sum(r["llm_calls"] for r in recs), sum(r["llm_cached"] for r in recs))),
            ("每条调用均值", "%.2f" % (sum(r["llm_calls"] for r in recs) / n)),
            ("失败 / 思考 / 截断的调用", "%d / %d / %d" % (sum(r["llm_failed"] for r in recs),
                                                  sum(r.get("llm_thinking", 0) for r in recs),
                                                  sum(r.get("llm_truncated", 0) for r in recs))),
            ("prompt / completion token（百万）", "%.2f / %.2f" % (P / 1e6, O / 1e6)),
            ("费用 $（按 .env 价格）", "%.3f" % ((P * pin + O * pout) / 1e6)),
            ("各 query 耗时之和（小时）", "%.2f" % (sum(r["latency_s"] for r in recs) / 3600)),
            ("墙钟（调度开始 → 本组完成，小时）", "%.2f" % wall if wall is not None else "—"),
            ("重做的 query（暂停 / 重启后从 checkpoint 续跑）", str(disc)),
        ]
    for i, (lab, _v) in enumerate(rows[groups[0]] if groups else []):
        L.append("| %s | %s |" % (lab, " | ".join(rows[g][i][1] for g in groups)))
    L.append("")

    # ---- consistency of kg_after
    L += ["### kg_after 的一致性", "",
          "检查 kg_after 中 KG 的边、edge_list、边嵌入、faiss 索引与 id 映射是否互相对应（`qcover.refine.state.check`），"
          "并列出造成不一致的写入。", "",
          "| 组 | 一致 | edge_list 中不在 KG 的边 | KG 中不在 edge_list 的边 | replace_node(x, x)（新旧同名） | 出错的写入 | 嵌入调用：总数 / 失败 |",
          "|---|---|---|---|---|---|---|"]
    for g in groups:
        d = ROOT / g
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        c = s["consistency"]
        recs = _jsonl(d / "queries.jsonl")
        self_rep = ["q%d %s（%+d 边）" % (r["index"], w["args"][0], w["edges_after"] - w["edges_before"])
                    for r in recs for w in r["writes"]
                    if w["op"] == "replace_node" and w["args"][0].strip() == w["args"][1].strip()]
        err_w = ["q%d %s %s" % (r["index"], w["op"], (w.get("error") or "")[:60])
                 for r in recs for w in r["writes"] if w.get("outcome") == "error"]
        emb = _jsonl(d / "embed_attempts.jsonl")
        L.append("| %s | %s | %d | %d | %s | %s | %d / %d |" % (
            g, c.get("consistent"), c.get("edge_list_not_in_kg", 0), c.get("kg_edges_not_in_edge_list", 0),
            "；".join(self_rep) or "无", "；".join(err_w) or "无", len(emb),
            sum(1 for a in emb if a.get("status") != "ok")))
    L += ["",
          "- replace_node(x, x)：DeepRefine 的 `_replace_node` 先删除 x 的每条边、再把它们插到「新」节点上，最后删除「旧」节点；新旧同名时，"
          "重新插入的边随节点一起从 KG 中删除，但仍留在 edge_list / 嵌入 / faiss 中（DeepRefine 源码的行为，未改动）。"
          "导出保留 edge_list 原样；atlas_rag 的 SimpleGraphRetriever 丢弃不在 KG 中的检索结果。",
          "- 出错的写入：insert_edge 在 KG 中加边后，为新边计算嵌入的调用返回 429，写入中断，该边在 KG 中而不在 edge_list / faiss 中。"
          "当时嵌入调用没有重试；此后 `qcover.cache.CachedEncoder` 对 429 / 超时 / 5xx / 连接错误按 LLM 调用的策略重试。", ""]

    # ---- evaluation
    res = {kg: {r["_id"]: r for r in _jsonl(ROOT / "eval" / kg / "results.jsonl")} for kg in kgs}
    summ = {kg: json.loads((ROOT / "eval" / kg / "summary.json").read_text(encoding="utf-8")) for kg in kgs}
    base = res["original"]
    L += ["## 2. RAG QA 评测（bench 1000 题）", "",
          "提升 = refine 后 − 不 refine（原始 KG），单位为百分点。逐题对比按每题 F1（与 EM）比较 refine 后与原始 KG。", ""]
    for rt in RETRIEVERS:
        L += ["### %s" % rt, "",
              "| KG | 题数 | EM | F1 | ΔEM | ΔF1 | F1 变好 / 变差 / 不变 | EM 变好 / 变差 / 不变 | recall@2 | recall@5 | 回退答案 \"[]\" |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        b_em, b_f1 = summ["original"][rt + "_em"], summ["original"][rt + "_f1"]
        for kg in kgs:
            s, r = summ[kg], res[kg]
            if kg == "original":
                cmp_f1 = cmp_em = "—"
            else:
                ids = [i for i in base if i in r]
                df = [r[i][rt + "_f1"] - base[i][rt + "_f1"] for i in ids]
                de = [r[i][rt + "_em"] - base[i][rt + "_em"] for i in ids]
                cmp_f1 = "%d / %d / %d" % (sum(x > 1e-9 for x in df), sum(x < -1e-9 for x in df),
                                           sum(abs(x) <= 1e-9 for x in df))
                cmp_em = "%d / %d / %d" % (sum(x > 0 for x in de), sum(x < 0 for x in de), sum(x == 0 for x in de))
            L.append("| %s | %d | %.4f | %.4f | %s | %s | %s | %s | %.4f | %.4f | %d |" % (
                kg, s["questions"], s[rt + "_em"], s[rt + "_f1"],
                "—" if kg == "original" else "%+.2f" % (100 * (s[rt + "_em"] - b_em)),
                "—" if kg == "original" else "%+.2f" % (100 * (s[rt + "_f1"] - b_f1)),
                cmp_f1, cmp_em, s[rt + "_recall@2"], s[rt + "_recall@5"], s.get(rt + "_fallback_answers", 0)))
        L.append("")
    L += ["### 评测调用", "",
          "| KG | 阅读调用 | 来自缓存 | 失败调用 | 有失败的题 | 思考 | 截断 | prompt / completion token（百万） | 费用 $ | 耗时（小时） | 并发 | 传输层错误 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for kg in kgs:
        s = summ[kg]
        t = s["tokens"]
        L.append("| %s | %d | %d | %d | %d | %d | %d | %.2f / %.2f | %.3f | %.2f | %d → %d%s | %s |" % (
            kg, s["reader_calls"], s["reader_cached"], s["reader_failed"], s["questions_with_failures"],
            s.get("reader_thinking", 0), s.get("reader_truncated", 0), t["prompt"] / 1e6, t["completion"] / 1e6,
            (t["prompt"] * rin + t["completion"] * rout) / 1e6, s["seconds"] / 3600,
            s.get("workers_start", 1), s.get("workers_end", 1),
            "（%d 次调整）" % len(s["concurrency_events"]) if s.get("concurrency_events") else "",
            json.dumps(s.get("transport_errors") or {})))
    L.append("")

    # ---- totals
    ref_cost = sum((sum(r["prompt_tokens"] for r in _jsonl(ROOT / g / "queries.jsonl")) * pin +
                    sum(r["completion_tokens"] for r in _jsonl(ROOT / g / "queries.jsonl")) * pout) / 1e6
                   for g in groups)
    ev_cost = sum((s["tokens"]["prompt"] * rin + s["tokens"]["completion"] * rout) / 1e6 for s in summ.values())
    end = orch.get("finished")
    L += ["## 3. 合计", "",
          "| 项 | 值 |", "|---|---|",
          "| refine 费用 $ | %.3f |" % ref_cost, "| 评测费用 $ | %.3f |" % ev_cost, "| 合计 $ | %.3f |" % (ref_cost + ev_cost),
          "| 调度开始 → 全部完成（小时） | %s |" % ("%.2f" % ((_ts(end) - _ts(orch["started"])) / 3600) if end else "—"),
          "| 各评测墙钟（小时） | %s |" % "，".join(
              "%s %.2f" % (kg, (_ts(eval_done[kg]) - _ts(eval_start[kg])) / 3600)
              for kg in eval_done if kg in eval_start),
          "| 价格（$ / 百万 token，输入 / 输出） | refine %.2f / %.2f，阅读 %.2f / %.2f（未计提示缓存折扣） |" % (pin, pout, rin, rout),
          "| T 覆盖（inputs.md） | ours_1000_targeted %.1f%%，ours_1000 %.1f%%，ours_all %.1f%% |" % tuple(
              100 * inp["coverage"][g]["share"] for g in ("ours_1000_targeted", "ours_1000", "ours_all"))]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---------------------------------------------------------------- estimate
def estimate():
    pdir = ROOT / "cost_probe"
    inp = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    per = {}
    for name in ("ours10", "bench10"):
        recs = _jsonl(pdir / name / "queries.jsonl")
        info = json.loads((pdir / name / "run.json").read_text(encoding="utf-8"))
        per[name] = dict(n=len(recs), calls=np.mean([r["llm_calls"] for r in recs]),
                         prompt=np.mean([r["prompt_tokens"] for r in recs]),
                         completion=np.mean([r["completion_tokens"] for r in recs]),
                         seconds=np.mean([r["latency_s"] for r in recs]),
                         thinking=sum(r.get("llm_thinking", 0) for r in recs),
                         truncated=sum(r.get("llm_truncated", 0) for r in recs),
                         failed=sum(r["llm_failed"] for r in recs), errors=sum(1 for r in recs if r["error"]),
                         embed_new=np.mean([r["embed_texts"] - (r.get("embed_texts_cached") or 0) for r in recs]),
                         answerable_first=sum(r["answerable_first"] for r in recs),
                         with_actions=sum(1 for r in recs if r["actions_proposed"]),
                         model=info.get("refine_model"), extra=info.get("refine_extra_body"))
    ev = json.loads((pdir / "rag_eval_original_20" / "summary.json").read_text(encoding="utf-8"))
    rq = ev["questions"]
    reader = dict(calls=ev["reader_calls"] / rq, prompt=ev["tokens"]["prompt"] / rq,
                  completion=ev["tokens"]["completion"] / rq, seconds=ev["seconds"] / rq)
    sizes = {g: inp["groups"][g]["queries"] for g in GROUPS}
    rate = {g: per["bench10" if g.startswith("bench") else "ours10"] for g in GROUPS}
    n_kg = len(GROUPS) + 1
    n_q = 1000

    L = ["# 下游 refine 实验：费用与耗时推算（DeepSeek V4.1 Flash）", "",
         "推算，未跑正式实验。代码：`experiments/refine_downstream.py`（`estimate`）；探测运行在 `runs/refine/downstream/cost_probe/`（git 忽略）。只列数字。", "",
         "## 1. 模型与关闭思考", "",
         "见 `model_probe.md`。正式实验与探测用的配置：refine `%s`，extra_body `%s`；阅读模型 `%s`，extra_body `%s`（.env 的 QCOVER_REFINE_* / QCOVER_READER_*）。" % (
             per["ours10"]["model"], json.dumps(per["ours10"]["extra"]), ev["reader_model"],
             json.dumps(ev["reader_extra_body"])), "",
         "## 2. 探测：每条 query / 每道评测题的调用与 token", "",
         "refine：从 ours_all（区域段落配法）与 bench_1000（整个 context）各随机抽 10 条（种子 %d），各自在原始 KG 的副本上按顺序 refine，参数为 configs 默认值。"
         "评测：原始 KG，benchmark 前 20 题，SimpleGraph + Subgraph。" % config.seed(), "",
         "| 探测 | 条数 | 每条调用 | 每条 prompt tok | 每条 completion tok | 每条耗时 s | 第一步可答 | 提出动作 | 失败调用 | 思考的回复 | 截断（length） | 出错 | 每条新嵌入文本 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, p in per.items():
        L.append("| refine %s | %d | %.2f | %.0f | %.0f | %.2f | %d | %d | %d | %d | %d | %d | %.1f |" % (
            name, p["n"], p["calls"], p["prompt"], p["completion"], p["seconds"], p["answerable_first"],
            p["with_actions"], p["failed"], p["thinking"], p["truncated"], p["errors"], p["embed_new"]))
    L.append("| 评测（每题，两种检索合计） | %d | %.2f | %.0f | %.0f | %.2f | — | — | %d | %d | %d | — | — |" % (
        rq, reader["calls"], reader["prompt"], reader["completion"], reader["seconds"], ev["reader_failed"],
        ev.get("reader_thinking", 0), ev.get("reader_truncated", 0)))
    L += ["", "评测 20 题（原始 KG）：SimpleGraph EM %.3f / F1 %.3f；Subgraph EM %.3f / F1 %.3f；回退答案 \"[]\"：%s / %s。" % (
        ev["SimpleGraphRetriever_em"], ev["SimpleGraphRetriever_f1"], ev["SubgraphRetriever_em"],
        ev["SubgraphRetriever_f1"], ev.get("SimpleGraphRetriever_fallback_answers"),
        ev.get("SubgraphRetriever_fallback_answers")), ""]

    # tokens
    tok = {}
    for g in GROUPS:
        tok["refine " + g] = (sizes[g], rate[g]["calls"] * sizes[g], rate[g]["prompt"] * sizes[g],
                              rate[g]["completion"] * sizes[g])
    tok["评测 × %d 个 KG（原始 + 4 组）" % n_kg] = (n_q * n_kg, reader["calls"] * n_q * n_kg,
                                              reader["prompt"] * n_q * n_kg, reader["completion"] * n_q * n_kg)
    words = {g: inp["groups"][g]["words"]["mean"] for g in GROUPS}
    L += ["## 3. 推算：调用与 token", "",
          "每组的条数 × 探测的每条均值（ours 三组用 ours10，bench 用 bench10）。ours10 抽自 ours_all；各组每题段落平均词数："
          + "，".join("%s %.0f" % (g, w) for g, w in words.items())
          + "（段落只出现在提出动作那一步的提示中）。", "",
          "| 项 | 条数 | 调用 | prompt tok（百万） | completion tok（百万） |", "|---|---|---|---|---|"]
    for k, (n, c, p, o) in tok.items():
        L.append("| %s | %d | %.0f | %.2f | %.2f |" % (k, n, c, p / 1e6, o / 1e6))
    P = sum(v[2] for v in tok.values())
    O = sum(v[3] for v in tok.values())
    L.append("| 合计 | — | %.0f | %.2f | %.2f |" % (sum(v[1] for v in tok.values()), P / 1e6, O / 1e6))
    L += ["", "## 4. 推算：费用（美元）", "",
          "按无提示缓存计（缓存命中的输入更便宜，实际费用不高于此）。", "",
          "| 价格 | 输入 $/M | 输出 $/M | refine 4 组 | 评测 %d 次 | 合计 |" % n_kg, "|---|---|---|---|---|---|"]
    for lab, (pi, po) in PRICES.items():
        rf = sum((v[2] * pi + v[3] * po) / 1e6 for k, v in tok.items() if k.startswith("refine"))
        evc = sum((v[2] * pi + v[3] * po) / 1e6 for k, v in tok.items() if not k.startswith("refine"))
        L.append("| %s | %.3f | %.2f | %.2f | %.2f | %.2f |" % (lab, pi, po, rf, evc, rf + evc))
    L += ["", "## 5. 推算：耗时", "",
          "refine：四组各在独立 KG 副本上，作为 4 个独立进程同时运行；组内必须串行（累积修改）。按探测的每条均值 × 条数，"
          "未计入 4 个进程同时调用网关时延迟的变化（并发 4 的试点中单次调用延迟基本不变）。另加启动、收尾、导出与 checkpoint（每 50 条一次）的时间。"
          "评测：只读，按 4 / 8 个并发；每个 KG 1000 题。", "",
          "| 项 | 串行 | 并行方式 | 推算墙钟 |", "|---|---|---|---|"]
    ser = {g: rate[g]["seconds"] * sizes[g] for g in GROUPS}
    for g in GROUPS:
        L.append("| refine %s（%d 条 × %.2f s） | %.2f 小时 | 独立进程 | %.2f 小时 |" % (
            g, sizes[g], rate[g]["seconds"], ser[g] / 3600, ser[g] / 3600))
    L.append("| refine 4 组合计 | %.2f 小时 | 4 个进程同时 | %.2f 小时（最长的一组） |" % (
        sum(ser.values()) / 3600, max(ser.values()) / 3600))
    ev_ser = reader["seconds"] * n_q * n_kg
    for w in (4, 8):
        L.append("| 评测 %d 个 KG × 1000 题（%.2f s/题） | %.2f 小时 | %d 并发 | %.2f 小时 |" % (
            n_kg, reader["seconds"], ev_ser / 3600, w, ev_ser / w / 3600))
    L += ["", "导出与重建检索数据：每个 KG 约几秒（试点中 kg_after + 导出约 5 秒）；嵌入调用（deepinfra Qwen3-Embedding）只用于新插入的节点与边，"
          "每条 query 新嵌入文本见上表。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "estimate.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["inputs", "inputs_report", "cost_probe", "estimate", "run", "refine_one",
                                      "status", "report"])
    ap.add_argument("--group", choices=sorted(GROUPS))
    args = ap.parse_args(argv)
    if args.stage == "refine_one":
        return refine_one(args.group)
    if args.stage == "status":
        return print(status(write=False))
    {"inputs": inputs, "inputs_report": inputs_report, "cost_probe": cost_probe, "estimate": estimate,
     "run": run_all, "report": report}[args.stage]()


if __name__ == "__main__":
    main()
