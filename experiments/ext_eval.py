"""Extended evaluation set ext_1447 and its evaluation (no new refine).

    PYTHONPATH=src:third_party python experiments/ext_eval.py build      # ext_1447 from the 2Wiki parquet
    PYTHONPATH=src:third_party python experiments/ext_eval.py pilot      # Subgraph on original + text_all, estimate
    PYTHONPATH=src:third_party python experiments/ext_eval.py run        # every KG x 5 retrievers, resumable
    PYTHONPATH=src:third_party python experiments/ext_eval.py status | report

1. build    2Wiki train questions + validation questions not among the 1000 benchmark
            questions whose supporting_facts paragraphs all are corpus passages (up to
            whitespace; cross_eval.covered), from HF framolfese/2WikiMultihopQA
            (data/external/2wiki_hf/). Written in the benchmark's format to
            data/benchmarks/ext_1447.json, ids to data/benchmarks/ext_1447_ids.txt
2. eval     original, bench_1000, text_1000, text_all, passage_1000, ours_all,
            bench_1000_insonly, text_all_insonly; paper_eval setting (Llama-3.1-8B,
            PYTHONHASHSEED=0; Subgraph, ToG, HippoRAG, HippoRAG2, SimpleGraph); EM flips
            judged (equiv-v1, input: the question's context paragraphs)
3. strata   (a) a gold paragraph shared with a gold paragraph of a benchmark question or
            not; (b) exposure rule B per KG (an endpoint of an edge the KG changed is an
            endpoint of a triple extracted from one of the question's gold paragraphs)
4. merged   benchmark 1000 (eval_paper_seed0) + ext_1447 = 2447 questions
Report: reports/ext_eval/report.md. Numbers only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import cross_eval as C  # noqa: E402
import refine_downstream_paper_eval as PE  # noqa: E402
import text_full as TF  # noqa: E402
import text_full_analysis as A  # noqa: E402
import text_grounded_generate as TG  # noqa: E402

ROOT = REPO / "runs" / "refine" / "ext_eval"
REP = config.reports_dir() / "ext_eval"
QFILE = config.data_root() / "benchmarks" / "ext_1447.json"
IDFILE = config.data_root() / "benchmarks" / "ext_1447_ids.txt"
INS = REPO / "runs" / "refine" / "insert_only"
KGS = ["original", "bench_1000", "text_1000", "text_all", "passage_1000", "ours_all",
       "bench_1000_insonly", "text_all_insonly"]
REFINED = KGS[1:]
PILOT_KGS = ("original", "text_all")
PILOT_SAMPLE = 50


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _env():
    return dict(os.environ, PYTHONPATH=os.pathsep.join(str(REPO / p) for p in ("src", "third_party")),
                PYTHONUNBUFFERED="1", PYTHONHASHSEED="0")


def export_of(kg):
    return str(INS / kg / "export") if kg.endswith("_insonly") else TF.export_of(kg)


def changes_dir(kg):
    if kg.endswith("_insonly"):
        return INS / kg
    return TF.REFINE_ROOT / kg if kg in TF.SETS else TF.DOWN / kg


def corpus():
    R = Path(config.env("QCOVER_REAFINER_ROOT"))
    return json.load(open(R / "code" / "benchmark" / "2wikimultihopqa_corpus.json", encoding="utf-8"))


def bench():
    return json.load(open(config.data_root() / "benchmarks" / "2wikimultihopqa.json", encoding="utf-8"))


# ---------------------------------------------------------------- 1. build
def to_bench_format(row):
    sf = C._as_obj(row["supporting_facts"])
    ctx = C._as_obj(row["context"])
    ev = C._as_obj(row["evidences"]) if row.get("evidences") is not None else []
    return dict(_id=row["id"], type=row["type"], question=row["question"], answer=row["answer"],
                context=[[t, list(ss)] for t, ss in zip(ctx["title"], ctx["sentences"])],
                supporting_facts=[[t, int(i)] for t, i in zip(sf["title"], sf["sent_id"])],
                evidences=[list(e) for e in ev])


def build():
    import pyarrow.parquet as pq
    cps = corpus()
    titles = {c["title"] for c in cps}
    paragraphs = {C.para_key(c["title"], c["text"]) for c in cps}
    bench_ids = {q["_id"] for q in bench()}
    rows, by_split = [], Counter()
    for split in ("train", "validation"):
        for f in sorted(C.HF.glob("%s-*.parquet" % split)):
            for r in pq.read_table(f).to_pylist():
                t_ok, p_ok = C.covered(r, titles, paragraphs)
                if p_ok and r["id"] not in bench_ids:
                    q = to_bench_format(r)
                    q["split"] = split
                    rows.append(q)
                    by_split[(split, r["type"])] += 1
    QFILE.parent.mkdir(parents=True, exist_ok=True)
    QFILE.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    IDFILE.write_text("".join(q["_id"] + "\n" for q in rows), encoding="utf-8")
    info = dict(n=len(rows), by_split_type={"%s|%s" % k: v for k, v in sorted(by_split.items())},
                questions_sha256=sha(QFILE), ids_sha256=sha(IDFILE),
                parquet_sha256={f.name: sha(f) for f in sorted(C.HF.glob("*.parquet"))})
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "build.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


def questions():
    return json.load(open(QFILE, encoding="utf-8"))


# ---------------------------------------------------------------- 2. evaluation
def out_dir(kg, pilot=None):
    return ROOT / ("pilot_%s" % pilot) / kg if pilot else ROOT / "eval" / kg


def eval_cmd(kg, out, retrievers, qids=None):
    cmd = [sys.executable, "-m", "qcover.refine.rag_eval", "--data", export_of(kg), "--out", str(out),
           "--workers", "16", "--reader-env", PE.READER_ENV, "--retrievers", ",".join(retrievers), "--resume"]
    if qids:
        return cmd + ["--questions", str(qids), "--n", "1000000"]
    return cmd + ["--questions", str(ROOT / "questions.jsonl"), "--n", "1000000"]


def questions_jsonl():
    """rag_eval reads --questions as JSONL."""
    p = ROOT / "questions.jsonl"
    if not p.exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        TF._write_jsonl(p, questions())
    return p


def _run_one(kg, out, retrievers, qfile):
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out / "stdout.log", "a", encoding="utf-8") as fh:
        r = subprocess.run(eval_cmd(kg, out, retrievers, qfile), cwd=REPO, env=_env(), stdout=fh,
                           stderr=subprocess.STDOUT)
    return r.returncode, time.time() - t0


def pilot():
    """Subgraph on all 1447 questions for original and text_all; and the 5 retrievers on
    PILOT_SAMPLE questions of original (seeded) for the per-question cost of the full run.
    Every reply goes to the call cache, so the full run reuses them."""
    questions_jsonl()
    qs = questions()
    rng = np.random.default_rng(config.seed())
    sample = [qs[i] for i in sorted(rng.choice(len(qs), size=PILOT_SAMPLE, replace=False))]
    sfile = ROOT / "pilot_sample.jsonl"
    TF._write_jsonl(sfile, sample)
    took = {}
    procs = {}
    for kg in PILOT_KGS:
        out = out_dir(kg, "subgraph")
        out.mkdir(parents=True, exist_ok=True)
        fh = open(out / "stdout.log", "a", encoding="utf-8")
        procs[kg] = (time.time(), subprocess.Popen(eval_cmd(kg, out, ["SubgraphRetriever"], ROOT / "questions.jsonl"),
                                                   cwd=REPO, env=_env(), stdout=fh, stderr=subprocess.STDOUT))
    rc, dt = _run_one("original", out_dir("original", "all5"), PE.RETRIEVERS, sfile)
    took["all5 original"] = dict(returncode=rc, seconds=dt)
    for kg, (t0, p) in procs.items():
        p.wait()
        took["subgraph " + kg] = dict(returncode=p.returncode, seconds=time.time() - t0)
    (ROOT / "pilot.json").write_text(json.dumps(took, indent=1), encoding="utf-8")
    print(pilot_report())


def _cost(d, prefix=PE.READER_ENV):
    from qcover.refine.rag_eval import attempt_totals
    t = attempt_totals(d / "attempts.jsonl")
    pin, pout = TG._price(prefix)
    return t, (t["prompt_tokens"] * pin + t["completion_tokens"] * pout) / 1e6


def pilot_report():
    from qcover.refine import guard_eval as G
    took = json.loads((ROOT / "pilot.json").read_text(encoding="utf-8"))
    n = len(questions())
    L = ["## 试跑", "", "| 评测 | 题数 | 检索器 | F1 | EM | 调用 / 来自缓存 | 非 ok 尝试 | 费用 $ | 用时 s |", "|---|---|---|---|---|---|---|---|---|"]
    est = {}
    for lab, d, rts, nq in (("original", out_dir("original", "subgraph"), ["SubgraphRetriever"], n),
                            ("text_all", out_dir("text_all", "subgraph"), ["SubgraphRetriever"], n),
                            ("original（样本）", out_dir("original", "all5"), PE.RETRIEVERS, PILOT_SAMPLE)):
        rows = G.read_results(d / "results.jsonl")
        t, c = _cost(d)
        sec = took[{"original": "subgraph original", "text_all": "subgraph text_all"}.get(lab, "all5 original")]["seconds"]
        for rt in rts:
            f = G.flips(rows, rows, rt)
            L.append("| %s | %d | %s | %.2f | %.2f | %d / %d | %d | %.4f | %.0f |" % (
                lab, len(rows), PE.LABEL[rt], 100 * f["f1"], 100 * f["em"], t["calls"], t["cached"],
                t["not_ok_attempts"], c, sec))
        est[lab] = dict(cost=c, seconds=sec, n=len(rows), calls=t["calls"], cached=t["cached"])
    s = est["original（样本）"]
    per_q_cost, per_q_calls = s["cost"] / s["n"], s["calls"] / s["n"]
    cal = calibration()
    calls = per_q_calls * n
    o_cost = per_q_cost * n
    o_hours = (calls / cal["orig_calls_per_hour"], s["seconds"] / s["n"] * n / 3600)
    r_cost = (o_cost * cal["share_min"], o_cost * cal["share_max"])
    r_hours = (cal["refined_h_per_call_median"] * calls, cal["refined_h_per_call_max"] * calls)
    rounds = -(-len(REFINED) // PAR)
    L += ["", "估计。original：50 题 5 检索器样本的每题费用与调用数（%.1f 次 / 题）按 1447 题外推，耗时取样本外推与 cross_eval "
          "text_all 题集 original 的调用速率（%.0f 次 / 小时）外推两者；其余 7 个 KG：按 cross_eval 的 10 个非 original 评测实测，"
          "未命中缓存的调用为 original 的 %.2f–%.2f，耗时按「该评测小时数 / 其题集 original 的调用数」的中位与最大值乘本次调用数"
          "（最大值来自限流时段），original 之后 %d 个同时跑（%d 轮）；语义判定按 cross_eval 每个（题 × KG × 检索器）的翻转题数与每题费用外推。"
          "试跑的 text_all Subgraph 与 original 同时跑，不能复用 original 的缓存，不用于估计。" % (
              per_q_calls, cal["orig_calls_per_hour"], cal["share_min"], cal["share_max"], PAR, rounds), "",
          "| 项 | 费用 $ | 耗时（小时） |", "|---|---|---|",
          "| original，1447 题 × 5 检索器 | %.2f | %.1f–%.1f |" % (o_cost, min(o_hours), max(o_hours)),
          "| 其余 7 个 KG（每个） | %.2f–%.2f | %.1f–%.1f |" % (r_cost[0], r_cost[1], r_hours[0], r_hours[1]),
          "| 评测合计 | %.2f–%.2f | %.1f–%.1f |" % (o_cost + 7 * r_cost[0], o_cost + 7 * r_cost[1],
                                               min(o_hours) + rounds * r_hours[0], max(o_hours) + rounds * r_hours[1]),
          "| 语义判定（equiv-v1） | %.2f | — |" % (cal["judge_cost_per_cell"] * n * len(REFINED) * len(PE.RETRIEVERS)), ""]
    return "\n".join(L)


def calibration():
    """From the cross_eval run: refined-KG uncached share of original, original call rate,
    refined evaluation hours, judge cost per flip."""
    from datetime import datetime
    from qcover.refine.rag_eval import attempt_totals
    R = C.ROOT
    start, end = {}, {}
    for line in open(R / "run.log", encoding="utf-8"):
        e = json.loads(line)
        t = datetime.fromisoformat(e["time"])
        if e["event"] in ("start", "done"):
            (start if e["event"] == "start" else end)[e["job"]] = t
    hours = lambda job: (end[job] - start[job]).total_seconds() / 3600  # noqa: E731
    shares, per_call = [], []
    for s in C.SETS:
        ou = attempt_totals(R / s / "original" / "attempts.jsonl")
        for kg in C.REFINED:
            t = attempt_totals(R / s / kg / "attempts.jsonl")
            shares.append((t["calls"] - t["cached"]) / (ou["calls"] - ou["cached"]))
            per_call.append(hours("%s %s" % (s, kg)) / ou["calls"])
    # text_all original: the session after the restart (its first 236 questions were done before)
    o = attempt_totals(R / "text_all" / "original" / "attempts.jsonl")
    n = TF._lines(R / "text_all" / "original" / "results.jsonl")
    rate = o["calls"] * (n - 236) / n / hours("text_all original")
    cells = 0
    jcost = 0.0
    for s in C.SETS:
        cells += TF._lines(C.qfile(s)) * len(C.REFINED) * len(C.RETRIEVERS)
        jcost += _cost(R / ("judge_%s" % s), "QCOVER_JUDGE")[1]
    return dict(share_min=min(shares), share_max=max(shares), orig_calls_per_hour=rate,
                refined_h_per_call_median=float(np.median(per_call)), refined_h_per_call_max=max(per_call),
                judge_cost_per_cell=jcost / cells)


def done(kg):
    return (out_dir(kg) / "summary.json").exists()


PAR = 3
WINDOW = 300                  # seconds of attempts looked at for 429 / timeouts
BAD_SHARE, BAD_MIN = 0.05, 5  # above this share (and count) no new evaluation starts


def tail_lines(path, n=3000):
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 400 * n))
            return fh.read().decode("utf-8", "replace").splitlines()[-n:]
    except FileNotFoundError:
        return []


def recent_bad(kgs, now=None):
    """(429 / timeout attempts, all attempts) of the running evaluations in the last WINDOW s."""
    from datetime import datetime, timezone
    now = now or datetime.now(timezone.utc)
    bad = tot = 0
    for kg in kgs:
        for line in tail_lines(out_dir(kg) / "attempts.jsonl"):
            try:
                a = json.loads(line)
                t = datetime.fromisoformat(a["time"])
            except (ValueError, KeyError):
                continue
            if (now - t).total_seconds() > WINDOW or a.get("cached"):
                continue
            tot += 1
            bad += a.get("status") in ("rate_limited", "timeout")
    return bad, tot


def run():
    questions_jsonl()
    ROOT.mkdir(parents=True, exist_ok=True)
    log = open(ROOT / "run.log", "a", encoding="utf-8")
    t_start = time.time()

    def event(**kw):
        log.write(json.dumps(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), **kw), ensure_ascii=False) + "\n")
        log.flush()
    queue = [k for k in KGS if not done(k)]
    running, restarts, began = {}, Counter(), {}
    throttled = False
    while queue or running:
        for kg, p in list(running.items()):
            if p.poll() is None:
                continue
            if done(kg):
                sm = json.loads((out_dir(kg) / "summary.json").read_text(encoding="utf-8"))
                event(event="done", job=kg, kgs_done="%d/%d" % (sum(done(k) for k in KGS), len(KGS)),
                      hours=round((time.time() - began[kg]) / 3600, 2),
                      hours_total=round((time.time() - t_start) / 3600, 2), workers_end=sm.get("workers_end"),
                      f1={PE.LABEL[rt]: round(100 * sm[rt + "_f1"], 2) for rt in PE.RETRIEVERS if sm.get(rt + "_f1") is not None})
            else:
                restarts[kg] += 1
                event(event="exit", job=kg, returncode=p.returncode, restarts=restarts[kg])
                if restarts[kg] <= 3:
                    queue.insert(0, kg)
            del running[kg]
        slots = 1 if not done("original") else PAR       # original first: the others reuse its replies
        bad, tot = recent_bad(running)
        hold = bad >= BAD_MIN and bad > BAD_SHARE * max(tot, 1)
        if hold != throttled:
            event(event="throttle" if hold else "throttle_off", bad=bad, attempts=tot, running=sorted(running))
            throttled = hold
        if hold:
            slots = min(slots, max(len(running), 1))
        while queue and len(running) < slots and (queue[0] == "original" or done("original")):
            kg = queue.pop(0)
            out_dir(kg).mkdir(parents=True, exist_ok=True)
            fh = open(out_dir(kg) / "stdout.log", "a", encoding="utf-8")
            running[kg] = subprocess.Popen(eval_cmd(kg, out_dir(kg), PE.RETRIEVERS, ROOT / "questions.jsonl"),
                                           cwd=REPO, env=_env(), stdout=fh, stderr=subprocess.STDOUT)
            began[kg] = time.time()
            event(event="start", job=kg)
        (ROOT / "state.json").write_text(json.dumps(dict(stage="评测", running=sorted(running), queue=queue),
                                                    ensure_ascii=False), encoding="utf-8")
        status()
        time.sleep(30)
    (ROOT / "state.json").write_text(json.dumps(dict(stage="语义判定与报告"), ensure_ascii=False), encoding="utf-8")
    status()
    judge()
    event(event="judge_done", hours_total=round((time.time() - t_start) / 3600, 2))
    report()
    (ROOT / "state.json").write_text(json.dumps(dict(stage="完成"), ensure_ascii=False), encoding="utf-8")
    status()
    event(event="all_done", hours_total=round((time.time() - t_start) / 3600, 2))


# ---------------------------------------------------------------- judge
def flip_items():
    from qcover.refine import guard_eval as G
    qs = {q["_id"]: q for q in questions()}
    base = G.read_results(out_dir("original") / "results.jsonl")
    items = {}
    for kg in REFINED:
        rows = G.read_results(out_dir(kg) / "results.jsonl")
        for rt in PE.RETRIEVERS:
            f = G.flips(base, rows, rt)
            for ids, side in ((f["pos_ids"], base), (f["neg_ids"], rows)):
                for q in ids:
                    cand = str(side[q].get(rt + "short_answer", "")).strip()
                    if (q, cand) not in items:
                        s = qs[q]
                        items[(q, cand)] = dict(key="%s|%s" % (q, cand), qid=q, question=s["question"],
                                                reference=s["answer"], candidate=cand,
                                                passages=[(t, "%s: %s" % (t, " ".join(ss))) for t, ss in s["context"]])
    return items


def judge():
    TF.judge_items(flip_items(), ROOT / "judge")


def judged():
    p = ROOT / "judge" / "judgments.jsonl"
    return {(r["qid"], r["candidate"]): r["equivalent"] for r in A._jsonl(p) if r["equivalent"] is not None} \
        if p.exists() else {}


# ---------------------------------------------------------------- 3. strata
def gold_keys(q):
    ctx = {t: " ".join(ss) for t, ss in q["context"]}
    return {C.para_key(t, ctx.get(t)) for t in dict.fromkeys(t for t, _i in q["supporting_facts"])}


def overlap_with_bench(qs, bq):
    """{qid: True when a gold paragraph of the question is a gold paragraph of a benchmark question}."""
    bench_gold = set().union(*(gold_keys(q) for q in bq))
    return {q["_id"]: bool(gold_keys(q) & bench_gold) for q in qs}


def gold_entities(qs):
    """{qid: (gold entity names, empty set)} -- endpoints of the triples extracted from the
    question's gold paragraphs (corpus passage -> text_dict id -> TripleSources)."""
    from qcover.generate.checks import norm
    from qcover.io import data as qdata
    from qcover.refine.passages import TripleSources
    data = qdata.load_retrieval_data("2wiki")
    sources = TripleSources(data)
    kg, edge_list = data["KG"], data["edge_list"]
    by_passage = {}
    for e, srcs in enumerate(sources.sources):
        for t in srcs:
            by_passage.setdefault(t, []).append(e)
    tid = {}
    for k, v in data["text_dict"].items():
        tid.setdefault(C.para_key("", v)[1], k)
    pid = {}
    for c in corpus():
        key = C.para_key("", "%s: %s" % (c["title"].replace(",", " "), c["text"]))[1]
        pid[C.para_key(c["title"], c["text"])] = tid.get(key)
    out = {}
    for q in qs:
        ents = set()
        for k in gold_keys(q):
            for e in by_passage.get(pid.get(k), []):
                ents |= {norm(kg.nodes[x].get("id", x)) for x in edge_list[e]}
        out[q["_id"]] = (ents, set())
    return out


def changed_pairs(kg):
    from qcover.generate.checks import norm
    from qcover.refine import guard_eval as G
    ch = G.load_changes(changes_dir(kg))
    return {(norm(c["head"]), norm(c["tail"])) for key in ("added_edges", "removed_edges", "relation_changed")
            for c in ch[key]}


# ---------------------------------------------------------------- progress
def status(write=True):
    from qcover.refine.rag_eval import attempt_totals
    n = len(questions()) if QFILE.exists() else 0
    st = json.loads((ROOT / "state.json").read_text(encoding="utf-8")) if (ROOT / "state.json").exists() else {}
    L = ["ext_eval —— %s —— 阶段：%s" % (time.strftime("%Y-%m-%d %H:%M:%S"), st.get("stage", "未开始")), "",
         "ext_1447（%d 题 × 5 检索器；original 先跑，之后 %d 个同时）" % (n, PAR)]
    qin, qout = TG._price(PE.READER_ENV)
    cost = 0.0
    for kg in KGS:
        d = out_dir(kg)
        t = attempt_totals(d / "attempts.jsonl")
        c = (t["prompt_tokens"] * qin + t["completion_tokens"] * qout) / 1e6
        cost += c
        k = n if done(kg) else TF._lines(d / "results.jsonl")
        L.append("  %-19s %s %5d/%d  调用 %6d（缓存 %6d，非 ok 尝试 %4d）  $%.3f" % (
            kg, "完成" if done(kg) else ("进行中" if t["calls"] else "等待"), k, n, t["calls"], t["cached"],
            t["not_ok_attempts"], c))
    L += ["", "累计阅读费用（按 .env 价格）：$%.3f" % cost,
          "调度器每 30 秒更新；随时可运行 `python experiments/ext_eval.py status`。中断后再运行 `run` 会续跑。"]
    text = "\n".join(L) + "\n"
    if write:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "progress.txt").write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------- report
def report():
    from qcover.refine import guard_eval as G
    info = json.loads((ROOT / "build.json").read_text(encoding="utf-8"))
    qs = questions()
    types = Counter(q["type"] for q in qs)
    L = ["# 扩展人工评测集 ext_1447", "",
         "代码：`experiments/ext_eval.py`；结果在 `runs/refine/ext_eval/`（git 忽略）。不新增 refine。只列数字，不作结论。", "",
         "## 1. 组建", "",
         "来源：HF `framolfese/2WikiMultihopQA`（`data/external/2wiki_hf/`）。入选：train 的题，以及 validation 中不在 bench 1000 题里的题，"
         "其 supporting_facts 标题全部是语料标题、且这些标题在该题 context 中的段落与语料段落去掉空白后相同。"
         "文件：`data/benchmarks/ext_1447.json`（sha256 `%s`）、`data/benchmarks/ext_1447_ids.txt`（sha256 `%s`）。" % (
             info["questions_sha256"], info["ids_sha256"]), "",
         "| split | 题型 | 题数 |", "|---|---|---|"]
    for k, v in info["by_split_type"].items():
        sp, ty = k.split("|")
        L.append("| %s | %s | %d |" % (sp, ty, v))
    L += ["| 合计 | %s | %d |" % ("，".join("%s %d" % kv for kv in types.most_common()), len(qs)), ""]
    if (ROOT / "pilot.json").exists():
        L += [pilot_report(), ""]
    if (ROOT / "run.log").exists():
        ev = [json.loads(line) for line in open(ROOT / "run.log", encoding="utf-8") if line.strip()]
        dn = [e for e in ev if e["event"] == "done"]
        if dn:
            L += ["## 实际运行", "", "original 先单独跑，之后最多 %d 个 KG 同时跑；最近 %d 秒内 429 / 超时占未命中缓存的尝试超过 %.0f%%（且至少 %d 次）时不启动新的评测。" % (
                PAR, WINDOW, 100 * BAD_SHARE, BAD_MIN), "",
                "| 完成顺序 | KG | 完成时间 | 该评测小时数 | 累计小时数 | 结束时每进程并发 |", "|---|---|---|---|---|---|"]
            for e in dn:
                L.append("| %s | %s | %s | %.2f | %.2f | %s |" % (e["kgs_done"], e["job"], e["time"], e["hours"], e["hours_total"],
                                                             e.get("workers_end")))
            th = [e for e in ev if e["event"] == "throttle"]
            fin = next((e for e in ev if e["event"] == "all_done"), None)
            L += ["", "暂停启动新评测：%d 次（%s）。全部完成（含语义判定与报告）：%s 小时。" % (
                len(th), "；".join("%s，%d / %d 次尝试" % (e["time"], e["bad"], e["attempts"]) for e in th) or "无",
                "%.2f" % fin["hours_total"] if fin else "—"), ""]
    if all(done(k) for k in KGS):
        res = {k: G.read_results(out_dir(k) / "results.jsonl") for k in KGS}
        jd = judged()
        sig = {(r["retriever"], r["kg"]): r for r in A.significance_rows(res, REFINED)}
        n_h = next(r["n"] for r in sig.values() if r["retriever"] == "HippoRAGRetriever")
        base = res["original"]
        errs = []
        for kg in KGS:
            sm = json.loads((out_dir(kg) / "summary.json").read_text(encoding="utf-8"))
            for rt, e in (sm.get("errors") or {}).items():
                errs.append("%s / %s：%s" % (kg, PE.LABEL.get(rt, rt), "，".join("%s %d" % kv for kv in e.items())))
        L += ["## 2. 评测（paper_eval 设置，PYTHONHASHSEED=0；相对 original；ΔF1 单位为百分点）", "",
              "逐题配对 bootstrap（10000 次，种子 %d）95%% 区间；符号检验为逐题变好 / 变差的精确二项检验（双侧）；"
              "HippoRAG 只用 8 个 KG 都有分数的 %d 题。EM 翻转题中 EM 判错的一方由 equiv-v1 判定（输入该题 context 段落）。" % (config.seed(), n_h),
              "检索器出错的题：%s。" % ("；".join(errs) or "无"), "",
              "| 检索器 | KG | F1 | EM | ΔF1 [95% 区间] | 变好 / 变差 / 不变 | 符号检验 p | EM 正 / 负 | 语义正 / 负 | EM 翻转但语义未变 | 未判定 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        hippo_ids = None
        for rt in PE.RETRIEVERS:
            ids = None
            if rt == "HippoRAGRetriever":
                ids = [i for i in base if all(res[k].get(i, {}).get(rt + "_f1") is not None for k in KGS)]
                hippo_ids = ids
            f0 = G.flips(base, base, rt, ids)
            L.append("| %s | original | %.2f | %.2f | | | | | | | |" % (PE.LABEL[rt], 100 * f0["f1"], 100 * f0["em"]))
            for kg in REFINED:
                f = G.flips(base, res[kg], rt, ids)
                sf = G.semantic_flips(base, res[kg], rt, jd, ids)
                r = sig[(rt, kg)]
                L.append("| %s | %s | %.2f | %.2f | %s | %d / %d / %d | %.3g | %d / %d | %d / %d | %d | %d |" % (
                    PE.LABEL[rt], kg, 100 * f["f1"], 100 * f["em"], C.ci(r), r["up"], r["down"], r["same"], r["p_sign"],
                    sf["em_pos"], sf["em_neg"], sf["sem_pos"], sf["sem_neg"], sf["em_flip_sem_same"], sf["unjudged"]))
        L.append("")
        # 3. strata
        rng = np.random.default_rng(config.seed())
        ov = overlap_with_bench(qs, bench())
        yes = {q for q, v in ov.items() if v}
        no = set(ov) - yes
        L += ["## 3. 分层", "", "### (a) gold 段落与 bench 1000 题的 gold 段落重合（%d 题） / 不重合（%d 题）" % (len(yes), len(no)), "",
              "| 检索器 | KG | 重合：ΔF1 [95% 区间]，变好 / 变差，p | 不重合：ΔF1 [95% 区间]，变好 / 变差，p |", "|---|---|---|---|"]

        def sub(kg, rt, sel):
            sel = sel if rt != "HippoRAGRetriever" else sel & set(hippo_ids)
            return C.sub_stats(base, res[kg], rt, sel, rng)
        for rt in PE.RETRIEVERS:
            for kg in REFINED:
                a, b = sub(kg, rt, yes), sub(kg, rt, no)
                L.append("| %s | %s | %s，%d / %d，%.3g | %s，%d / %d，%.3g |" % (
                    PE.LABEL[rt], kg, C.ci(a), a["up"], a["down"], a["p_sign"], C.ci(b), b["up"], b["down"], b["p_sign"]))
        ents = gold_entities(qs)
        L += ["", "### (b) 暴露度口径 B（每个 KG 各自计算：该 KG 改动的边有端点属于该题 gold 段落抽出的三元组的端点）", "",
              "| KG | 改动的边 | 被改到的题 | " + " | ".join("%s：被改到 / 没被改到" % PE.LABEL[rt] for rt in PE.RETRIEVERS) + " |",
              "|---|---|---|" + "---|" * len(PE.RETRIEVERS)]
        for kg in REFINED:
            pairs = changed_pairs(kg)
            ex = A.exposed_questions(ents, pairs)["any_gold"]
            cells = []
            for rt in PE.RETRIEVERS:
                a, b = sub(kg, rt, set(ex)), sub(kg, rt, set(ents) - set(ex))
                cells.append("%s（%d） / %s（%d）" % (C.ci(a), a["n"], C.ci(b), b["n"]))
            L.append("| %s | %d | %d | %s |" % (kg, len(pairs), len(ex), " | ".join(cells)))
        L.append("")
        # 4. merged
        bres = A.bench_results(KGS)
        merged = {k: dict(bres[k], **res[k]) for k in KGS}
        msig = A.significance_rows(merged, REFINED)
        n_mh = next(r["n"] for r in msig if r["retriever"] == "HippoRAGRetriever")
        L += ["## 4. 合并：bench 1000 + ext_1447（%d 题）" % (len(bres["original"]) + len(base)), "",
              "bench 1000 的结果取自 `eval_paper_seed0`（同一设置）；HippoRAG 只用 8 个 KG 都有分数的 %d 题。" % n_mh, "",
              "| 检索器 | KG | 题数 | ΔF1 [95% 区间] | 变好 / 变差 / 不变 | 符号检验 p |", "|---|---|---|---|---|---|"]
        for r in msig:
            L.append("| %s | %s | %d | %s | %d / %d / %d | %.3g |" % (
                PE.LABEL[r["retriever"]], r["kg"], r["n"], C.ci(r), r["up"], r["down"], r["same"], r["p_sign"]))
        L.append("")
    # cost
    L += ["## 费用", "", "| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"]
    tot = 0.0
    items = [("试跑 Subgraph / " + k, out_dir(k, "subgraph"), PE.READER_ENV) for k in PILOT_KGS] + \
            [("试跑 5 检索器样本 / original", out_dir("original", "all5"), PE.READER_ENV)] + \
            [("评测 " + k, out_dir(k), PE.READER_ENV) for k in KGS] + [("语义判定（equiv-v1）", ROOT / "judge", "QCOVER_JUDGE")]
    for lab, d, pre in items:
        if not (d / "attempts.jsonl").exists():
            continue
        t, c = _cost(d, pre)
        tot += c
        L.append("| %s | %d | %d | %.4f |" % (lab, t["calls"], t["cached"], c))
    L += ["| 合计 | | | %.4f |" % tot, "", "阅读模型 Llama-3.1-8B-Instruct-Turbo、判定模型 DeepSeek V4.1 Flash，按 .env 价格，只计未命中缓存的调用。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "pilot", "run", "status", "report", "judge"])
    args = ap.parse_args(argv)
    if args.stage == "status":
        return print(status(write=False))
    {"build": build, "pilot": pilot, "run": run, "report": report, "judge": judge}[args.stage]()


if __name__ == "__main__":
    main()
