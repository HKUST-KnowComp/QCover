"""Text-grounded questions for every region (text-v1) and their downstream run.

    PYTHONPATH=src:third_party python experiments/text_full.py run       # everything, resumable
    PYTHONPATH=src:third_party python experiments/text_full.py status    # progress (also progress.txt)
    PYTHONPATH=src:third_party python experiments/text_full.py report

1. generation   all 3726 regions with a main question; passages: the anchor
                triples' sources + up to 3 of its non-hub neighbours' (anchor
                first); prompt text-v1; every premise check (relaxed answer
                check, joined check). A region whose question fails is asked
                again with cache sample 1, then 2; still failing -> no question
2. sets         text_1000: the regions of ours_1000; text_all: every passing question
3. refine       each set from its own copy of the original KG (refine_downstream.refine_group,
                ours_1000 settings), original_chunk = the generation passages
4. bench eval   refine_downstream_paper_eval's setting (Llama-3.1-8B; Subgraph, ToG,
                HippoRAG, HippoRAG2, SimpleGraph); original, bench_1000, ours_1000,
                ours_all re-run with PYTHONHASHSEED=0 next to text_1000, text_all, one
                evaluation at a time (runs/refine/downstream/eval_paper_seed0/; the
                earlier eval_paper/ is kept); EM flips judged (equiv-v1)
5. guard        guard_eval on both sets (3726 KG questions, Subgraph + HippoRAG2,
                one at a time), flips judged; edit precision of 50 edits per set
Reports: reports/text_full/ (numbers only, with cost).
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
import pandas as pd

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import refine_downstream_paper_eval as PE  # noqa: E402
import text_grounded_generate as TG  # noqa: E402
from qcover.generate import text_grounded as T  # noqa: E402

RUN = REPO / "runs" / "text_grounded" / "full"
REFINE_ROOT = REPO / "runs" / "refine" / "text_full"
EVS = REPO / "runs" / "refine" / "downstream" / "eval_paper_seed0"
DOWN = REPO / "runs" / "refine" / "downstream"
GUARD = REPO / "runs" / "refine" / "guard_eval" / "all"
GUARD_Q = REPO / "runs" / "refine" / "guard_eval" / "questions_all.jsonl"
REP = config.reports_dir() / "text_full"
SETS = {"text_1000": 31, "text_all": 32, "passage_1000": 33}       # set: refine cache sample
BENCH_KGS = ["original", "bench_1000", "ours_1000", "ours_all", "text_1000", "text_all", "passage_1000"]
SAMPLES = (0, 1, 2)
N_PASSAGES = 1000


def _jsonl(path):
    return T._jsonl(path)


def _lines(path):
    try:
        with open(path, "rb") as fh:
            return sum(1 for _ in fh)
    except FileNotFoundError:
        return 0


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- 1-2 generation and sets
def gen_rounds(jobs, prefix):
    """jobs {key: job}: ask, then ask the failing ones again with cache sample
    1 and 2 -> final records of the passing ones (prefix + "final.jsonl"),
    missing keys, and the rounds."""
    pending, final, rounds = list(jobs), {}, []
    for s in SAMPLES:
        recs = TG.run_jobs([jobs[k] for k in pending], RUN, workers=8, sample_idx=s,
                           name="%sgenerations_s%d.jsonl" % (prefix, s))
        for k, r in zip(pending, recs):
            r["_key"] = k
        ok = [r for r in recs if r["status"] == "ok" and r.get("all_checks_pass_text")]
        for r in ok:
            final[r["_key"]] = r
        pending = [r["_key"] for r in recs if r["_key"] not in final]
        rounds.append(dict(sample_idx=s, asked=len(recs), passed=len(ok), failing=len(pending)))
    rows = [final[k] for k in jobs if k in final]
    _write_jsonl(RUN / ("%sfinal.jsonl" % prefix), rows)
    _write_jsonl(RUN / ("%smissing.jsonl" % prefix), [dict(key=k) for k in pending])
    (RUN / ("%srounds.json" % prefix)).write_text(json.dumps(rounds, indent=1), encoding="utf-8")
    return rows


def generate():
    from qcover.retrievers._pins import load_deeprefine
    fmt = load_deeprefine().DeepRefine.format_original_chunk
    if not (RUN / "passage_final.jsonl").exists():
        pj = {j["meta"]["passage_id"]: j for j in TG.passage_jobs(N_PASSAGES)}
        prow = gen_rounds(pj, "passage_")
        _write_jsonl(RUN / "queries_passage_1000.jsonl", [
            dict(qid="tp-%s" % r["passage_id"][:16], set="passage_1000", query=r["question"], answer=r["answer"],
                 original_chunk=[t for _f, t in pj[r["passage_id"]]["passages"]],
                 chunk_text=fmt([t for _f, t in pj[r["passage_id"]]["passages"]]), passage_ids=r["passage_ids"],
                 sample_idx=r["sample_idx"]) for r in prow])
    if (RUN / "final.jsonl").exists():
        return
    regions = sorted(T.main_questions())
    jobs = {j["meta"]["region"]: j for j in TG.region_jobs(regions)}
    rows = gen_rounds(jobs, "")
    ours_1000 = {q["source"]["region"] for q in _jsonl(REPO / "runs" / "query_sets" / "ours_1000.jsonl")}
    for name, keep in (("text_1000", lambda k: k in ours_1000), ("text_all", lambda k: True)):
        qs = []
        for r in rows:
            if not keep(r["region"]):
                continue
            ch = [t for _f, t in jobs[r["region"]]["passages"]]
            qs.append(dict(qid="tf-r%d" % r["region"], set=name, query=r["question"], answer=r["answer"],
                           original_chunk=ch, chunk_text=fmt(ch), passage_ids=r["passage_ids"], region=r["region"],
                           sample_idx=r["sample_idx"]))
        _write_jsonl(RUN / ("queries_%s.jsonl" % name), qs)


# ---------------------------------------------------------------- 3 refine
def _env():
    return dict(os.environ, PYTHONPATH=os.pathsep.join(str(REPO / p) for p in ("src", "third_party")),
                PYTHONUNBUFFERED="1", PYTHONHASHSEED="0")


def refine_one(name):
    import refine_downstream as D
    s = D.refine_group(name, _jsonl(RUN / ("queries_%s.jsonl" % name)), REFINE_ROOT, SETS[name], export=True)
    print(name, json.dumps({k: s[k] for k in ("queries", "errors", "llm_calls", "writes_changing_kg")}))


def refined(name):
    return (REFINE_ROOT / name / "summary.json").exists() and (REFINE_ROOT / name / "export" / "export.json").exists()


# ---------------------------------------------------------------- 4-5 evaluations
def export_of(kg):
    if kg == "original":
        return "original"
    if kg in SETS:
        return str(REFINE_ROOT / kg / "export")
    return str(DOWN / kg / "export")


def ready(kg):
    return kg not in SETS or refined(kg)


def bench_cmd(kg):
    return [sys.executable, "-m", "qcover.refine.rag_eval", "--data", export_of(kg), "--out", str(EVS / kg),
            "--n", "1000", "--workers", "16", "--reader-env", PE.READER_ENV, "--retrievers", ",".join(PE.RETRIEVERS),
            "--resume"]


def guard_cmd(name):
    return [sys.executable, "-m", "qcover.refine.rag_eval", "--data", export_of(name), "--questions", str(GUARD_Q),
            "--n", "1000000", "--out", str(GUARD / ("s1_tf_" + name)), "--workers", "12", "--reader-env", PE.READER_ENV,
            "--retrievers", "SubgraphRetriever,HippoRAG2Retriever", "--resume"]


def run():
    """Generation, then the two refines at once; one bench evaluation at a time
    and one guard evaluation at a time (two queues: they share no request);
    then the judgements, the edit precision and the report. progress.txt every 30 s."""
    RUN.mkdir(parents=True, exist_ok=True)
    log = open(RUN / "run.log", "a", encoding="utf-8")

    def event(**kw):
        log.write(json.dumps(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), **kw), ensure_ascii=False) + "\n")
        log.flush()

    import threading
    stop = threading.Event()

    def refresher():                    # progress.txt while generate() runs in this process
        while not stop.wait(30):
            try:
                status()
            except Exception:  # noqa: BLE001 -- a progress glitch must not stop the run
                pass
    state = dict(stage="生成")
    (RUN / "state.json").write_text(json.dumps(state), encoding="utf-8")
    status()
    th = threading.Thread(target=refresher, daemon=True)
    th.start()
    event(event="generate_start")
    generate()
    stop.set()
    event(event="generate_done")
    procs = {}
    for name in SETS:
        if not refined(name):
            fh = open(REFINE_ROOT.parent / ("text_full_%s.log" % name), "a", encoding="utf-8")
            REFINE_ROOT.mkdir(parents=True, exist_ok=True)
            procs["refine " + name] = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "refine_one",
                                                        "--set", name], cwd=REPO, env=_env(), stdout=fh,
                                                       stderr=subprocess.STDOUT)
            event(event="start", job="refine " + name)
    queues = {"bench": [k for k in BENCH_KGS if not (EVS / k / "summary.json").exists()],
              "guard": [n for n in SETS if not (GUARD / ("s1_tf_" + n) / "summary.json").exists()]}
    running = {"bench": None, "guard": None}
    restarts = Counter()
    while procs or any(queues.values()) or any(running.values()):
        for job, p in list(procs.items()):
            if p.poll() is not None:
                event(event="exit", job=job, returncode=p.returncode)
                del procs[job]
        for q in ("bench", "guard"):
            cur = running[q]
            if cur is not None and cur[1].poll() is not None:
                kg, p = cur
                out = EVS / kg if q == "bench" else GUARD / ("s1_tf_" + kg)
                if (out / "summary.json").exists():
                    event(event="done", job="%s %s" % (q, kg))
                else:
                    restarts[(q, kg)] += 1
                    event(event="exit", job="%s %s" % (q, kg), returncode=p.returncode, restarts=restarts[(q, kg)])
                    if restarts[(q, kg)] <= 3:
                        queues[q].insert(0, kg)
                running[q] = None
            if running[q] is None:
                nxt = next((k for k in queues[q] if ready(k)), None)
                if nxt is not None:
                    queues[q].remove(nxt)
                    out = EVS / nxt if q == "bench" else GUARD / ("s1_tf_" + nxt)
                    out.mkdir(parents=True, exist_ok=True)
                    fh = open(out / "stdout.log", "a", encoding="utf-8")
                    cmd = bench_cmd(nxt) if q == "bench" else guard_cmd(nxt)
                    running[q] = (nxt, subprocess.Popen(cmd, cwd=REPO, env=_env(), stdout=fh, stderr=subprocess.STDOUT))
                    event(event="start", job="%s %s" % (q, nxt))
        state = dict(stage="refine 与评测", running={q: (r[0] if r else None) for q, r in running.items()},
                     queues=queues, refining=sorted(procs))
        (RUN / "state.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        status()
        time.sleep(30)
    (RUN / "state.json").write_text(json.dumps(dict(stage="判定、编辑精度与报告")), encoding="utf-8")
    status()
    post()
    (RUN / "state.json").write_text(json.dumps(dict(stage="完成")), encoding="utf-8")
    status()
    event(event="all_done")


# ---------------------------------------------------------------- judgements, edits
def bench_flip_items(base, runs, retrievers):
    from qcover.refine import guard_eval as G
    bench = {s["_id"]: s for s in json.load(open(config.data_root() / "benchmarks" / "2wikimultihopqa.json",
                                                  encoding="utf-8"))}
    items = {}
    for rows in runs.values():
        for rt in retrievers:
            f = G.flips(base, rows, rt)
            for qids, side in ((f["pos_ids"], base), (f["neg_ids"], rows)):
                for q in qids:
                    cand = str(side[q].get(rt + "short_answer", "")).strip()
                    if (q, cand) not in items:
                        s = bench[q]
                        items[(q, cand)] = dict(key="%s|%s" % (q, cand), qid=q, question=s["question"],
                                                reference=s["answer"], candidate=cand,
                                                passages=[(t, "%s: %s" % (t, " ".join(ss))) for t, ss in s["context"]])
    return items


def judge_items(items, out):
    from concurrent.futures import ThreadPoolExecutor
    from qcover.refine import guard_eval as G
    client, model, extra, att = TG.judge_client(out)
    with ThreadPoolExecutor(max_workers=8) as ex:
        recs = list(ex.map(lambda it: G.judge_one(client, model, extra, it), items.values()))
    att.close()
    G.write_jsonl(recs, out / "judgments.jsonl")
    return recs


def post():
    from qcover.io import data as qdata
    from qcover.refine import edit_judge as E
    from qcover.refine import guard_eval as G
    from qcover.refine.passages import TripleSources
    from review_sheet import write_blank_sheet
    # bench flips
    base = G.read_results(EVS / "original" / "results.jsonl")
    runs = {k: G.read_results(EVS / k / "results.jsonl") for k in BENCH_KGS[1:]}
    judge_items(bench_flip_items(base, runs, PE.RETRIEVERS), EVS / "semantic")
    # guard flips
    qs = {q["_id"]: q for q in _jsonl(GUARD_Q)}
    gbase = G.read_results(GUARD / "s1_original" / "results.jsonl")
    gruns = {n: G.read_results(GUARD / ("s1_tf_" + n) / "results.jsonl") for n in SETS}
    regions = {r["region"]: r for r in _jsonl(T.V2 / "regions.jsonl")}
    judge_items(G.flip_items(gbase, gruns, qs, regions, TripleSources(qdata.load_retrieval_data("2wiki")),
                             ("SubgraphRetriever", "HippoRAG2Retriever")), RUN / "guard_judge")
    # edit precision
    import pickle
    from concurrent.futures import ThreadPoolExecutor
    out = RUN / "edit_judge"
    client, model, extra, att = TG.judge_client(out)
    for name in SETS:
        recs = _jsonl(REFINE_ROOT / name / "queries.jsonl")
        chunk = {q["qid"]: q["original_chunk"] for q in _jsonl(RUN / ("queries_%s.jsonl" % name))}
        with open(REFINE_ROOT / name / "kg_before" / "kg.pkl", "rb") as fh:
            kg0 = pickle.load(fh)
        picked, n_cand = E.sample_edits(recs, 50, config.seed())
        items = [dict(key="%s|%s|%d" % (name, r["qid"], j), qid=r["qid"], question=r["query"], op=w["op"],
                      args=w["args"], edit=E.describe_edit(w, kg0), passages=chunk.get(r["qid"], []))
                 for r, j, w in picked]
        with ThreadPoolExecutor(max_workers=8) as ex:
            verdicts = list(ex.map(lambda it: E.judge_edit(client, model, extra, it), items))
        rows = [dict({k: v for k, v in it.items() if k != "passages"}, **v) for it, v in zip(items, verdicts)]
        _write_jsonl(out / ("%s.jsonl" % name), [dict(group=name, candidates=n_cand)] + rows)
        REP.mkdir(parents=True, exist_ok=True)
        sheet = [{"编号": "%s-%03d" % (name, k + 1), "组": name, "qid": it["qid"], "query": it["question"],
                  "操作": it["op"], "修改": it["edit"], "refine 时的原文": "\n\n".join(it["passages"]),
                  **{c: "" for c in TG.EDIT_LABELS}} for k, it in enumerate(items)]
        write_blank_sheet(pd.DataFrame(sheet), REP / ("edit_review_%s.csv" % name), TG.EDIT_LABELS)
    att.close()
    report()


# ---------------------------------------------------------------- progress
def status(write=True):
    from qcover.refine.rag_eval import attempt_totals
    st = json.loads((RUN / "state.json").read_text(encoding="utf-8")) if (RUN / "state.json").exists() else {}
    rp = TG._price
    L = ["text_full —— %s —— 阶段：%s" % (time.strftime("%Y-%m-%d %H:%M:%S"), st.get("stage", "未开始")), "",
         "1 生成（先随机段落 1000 段，再 3726 区域；不通过者用 sample 1、2 重采样；每轮整轮写出）"]
    gin, gout = 0.3 * 2, 0.3 * 2 * 6
    cost = 0.0
    for prefix, lab in (("passage_", "随机段落"), ("", "区域")):
        L.append("  %s：%s" % (lab, "；".join("sample %d 已写出 %d 题" % (s, _lines(RUN / ("%sgenerations_s%d.jsonl" % (prefix, s))))
                                           for s in SAMPLES)))
        if (RUN / ("%srounds.json" % prefix)).exists():
            L.append("    各轮：" + "；".join("sample %(sample_idx)d 问 %(asked)d 过 %(passed)d 剩 %(failing)d" % r
                                         for r in json.loads((RUN / ("%srounds.json" % prefix)).read_text(encoding="utf-8"))))
    t = attempt_totals(RUN / "attempts.jsonl")
    c = (t["prompt_tokens"] * gin + t["completion_tokens"] * gout) / 1e6
    cost += c
    L.append("  生成调用 %d（缓存 %d，非 ok 尝试 %d），费用 $%.3f" % (t["calls"], t["cached"], t["not_ok_attempts"], c))
    L += ["", "3 refine"]
    pin, pout = rp("QCOVER_REFINE")
    for name in SETS:
        n_tot = _lines(RUN / ("queries_%s.jsonl" % name))
        recs = _jsonl(REFINE_ROOT / name / "queries.jsonl") if (REFINE_ROOT / name / "queries.jsonl").exists() else []
        c = sum(r["prompt_tokens"] * pin + r["completion_tokens"] * pout for r in recs) / 1e6
        cost += c
        last = recs[-50:]
        per = np.mean([r["latency_s"] for r in last]) if last else None
        L.append("  %-10s %s %5d/%-5d  改动 KG 的题 %4d  出错 %d  最近 50 条 %s s/条  预计剩余 %s  $%.3f" % (
            name, "完成" if refined(name) else "进行中" if recs else "等待", len(recs), n_tot,
            sum(1 for r in recs if r.get("writes_changing_kg")), sum(1 for r in recs if r["error"]),
            "%.1f" % per if per else "—", "%.1f 小时" % (per * (n_tot - len(recs)) / 3600) if per and n_tot > len(recs) else "—", c))
    qin, qout = rp(PE.READER_ENV)
    for title, items in (("4 bench 评测（一次一个；1000 题 × 5 检索器）", [(k, EVS / k, 1000) for k in BENCH_KGS]),
                         ("5 回归检查（一次一个；3726 题 × 2 检索器）", [(n, GUARD / ("s1_tf_" + n), 3726) for n in SETS])):
        L += ["", title]
        for k, d, n in items:
            t = attempt_totals(d / "attempts.jsonl")
            c = (t["prompt_tokens"] * qin + t["completion_tokens"] * qout) / 1e6
            cost += c
            done = n if (d / "summary.json").exists() else _lines(d / "results.jsonl")
            L.append("  %-11s %s %5d/%d  调用 %6d（缓存 %6d，非 ok 尝试 %4d）  $%.3f" % (
                k, "完成" if (d / "summary.json").exists() else ("进行中" if t["calls"] else "等待"), done, n,
                t["calls"], t["cached"], t["not_ok_attempts"], c))
    L += ["", "累计费用（按 .env 中的价格）：$%.3f" % cost,
          "更新：调度器每 30 秒；随时可运行 `python experiments/text_full.py status`。中断后再运行 `run` 会续跑（已完成的部分不重做）。"]
    text = "\n".join(L) + "\n"
    if write:
        RUN.mkdir(parents=True, exist_ok=True)
        (RUN / "progress.txt").write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------- report
def report():
    from qcover.refine import edit_judge as E
    from qcover.refine import guard_eval as G
    from qcover.refine.rag_eval import attempt_totals
    REP.mkdir(parents=True, exist_ok=True)
    costs = []
    rounds = json.loads((RUN / "rounds.json").read_text(encoding="utf-8"))
    final = _jsonl(RUN / "final.jsonl")
    missing = _jsonl(RUN / "missing.jsonl")
    n_regions = rounds[0]["asked"]
    t = attempt_totals(RUN / "attempts.jsonl")
    gen_cost = (t["prompt_tokens"] * 0.6 + t["completion_tokens"] * 3.6) / 1e6
    costs.append(("生成（qwen3.6-27b）", gen_cost))
    sets = {n: _jsonl(RUN / ("queries_%s.jsonl" % n)) for n in SETS}
    n_ours = _lines(REPO / "runs" / "query_sets" / "ours_1000.jsonl")
    L = ["# text-v1 文本出题：全部区域的生成与下游", "",
         "代码：`experiments/text_full.py`（`qcover.generate.text_grounded`、`refine_downstream`、`qcover.refine.rag_eval`、"
         "`qcover.refine.guard_eval`、`qcover.refine.edit_judge`）；运行目录 `runs/text_grounded/full/`、`runs/refine/text_full/`、"
         "`runs/refine/downstream/eval_paper_seed0/`、`runs/refine/guard_eval/all/s1_tf_*`（git 忽略）。只列数字，不作结论。", "",
         "## 1. 生成", "",
         "全部 %d 个区域（有 query_set_v2_onepr 主问题的区域）各 1 道，提示 text-v1，段落 = 锚点三元组的来源段落 + 至多 3 段锚点邻居"
         "（非中枢、非字面值）三元组的来源段落，标题为锚点的段落在前。前提校验：格式、锚点（点名或为答案）、禁用词、依据在原文中、"
         "答案在依据中（放宽）、非拼接问题；不通过者以 cache sample 1、2 重问（生成 temperature 为 0）。" % n_regions, "",
         "| 轮 | 提问 | 通过 | 仍不通过 |", "|---|---|---|---|"]
    for r in rounds:
        L.append("| sample %d | %d | %d | %d |" % (r["sample_idx"], r["asked"], r["passed"], r["failing"]))
    L += ["", "| 项 | 值 |", "|---|---|",
          "| 最终有题的区域 | %d / %d |" % (len(final), n_regions),
          "| 经过重采样的区域 | %d（其中重采样后通过 %d） |" % (rounds[0]["failing"], rounds[0]["failing"] - len(missing)),
          "| 最终缺题的区域 | %d |" % len(missing),
          "| 组合题（composed） | %d（%.1f%%） |" % (sum(1 for r in final if r.get("composed")),
                                                 100.0 * sum(1 for r in final if r.get("composed")) / max(len(final), 1)),
          "| 答案即锚点（anchor_is_answer） | %d（%.1f%%） |" % (sum(1 for r in final if r.get("anchor_is_answer")),
                                                         100.0 * sum(1 for r in final if r.get("anchor_is_answer")) / max(len(final), 1)),
          "| 跨段落依据（依据来自 ≥ 2 段） | %d（%.1f%%） |" % (sum(1 for r in final if r.get("cross_passage")),
                                                        100.0 * sum(1 for r in final if r.get("cross_passage")) / max(len(final), 1)),
          "| 每题段落数 / 词数（均值） | %.2f / %.0f |" % (np.mean([r["n_passages"] for r in final]),
                                                    np.mean([r["passage_words"] for r in final])),
          "| 生成调用（来自缓存） / 费用 $ | %d（%d） / %.3f |" % (t["calls"], t["cached"], gen_cost), "",
          "首轮（sample 0）不通过的原因（可多项）：%s。" % "，".join(
              "%s %d" % kv for kv in fail_reasons(_jsonl(RUN / "generations_s0.jsonl")).items()), "",
          "## 2. 题集", "",
          "- text_1000：与 ours_1000 相同的 %d 个区域中有题的 %d 个（缺 %d）。" % (n_ours, len(sets["text_1000"]),
                                                                       n_ours - len(sets["text_1000"])),
          "- text_all：全部通过校验的 %d 题。" % len(sets["text_all"])]
    pr = RUN / "passage_rounds.json"
    if pr.exists():
        prounds = json.loads(pr.read_text(encoding="utf-8"))
        pfinal = _jsonl(RUN / "passage_final.jsonl")
        L += ["- passage_1000（第 6 步）：从 6119 段中均匀抽 %d 段（种子 %d），每段 1 道，提示 %s（只给该段落，问题围绕段落主题实体；"
              "锚点类校验以段落标题为主题实体），校验与重采样同上：%s；最终 %d 题，组合题 %d（%.1f%%），答案即主题实体 %d（%.1f%%）。" % (
                  N_PASSAGES, config.seed(), TG.PASSAGE_VERSION,
                  "；".join("sample %(sample_idx)d 问 %(asked)d 过 %(passed)d" % r for r in prounds), len(pfinal),
                  sum(1 for r in pfinal if r.get("composed")), 100.0 * sum(1 for r in pfinal if r.get("composed")) / max(len(pfinal), 1),
                  sum(1 for r in pfinal if r.get("anchor_is_answer")),
                  100.0 * sum(1 for r in pfinal if r.get("anchor_is_answer")) / max(len(pfinal), 1))]
    L.append("")
    refine_section(L, costs)
    bench_section(L, costs)
    guard_section(L, costs)
    # edit precision
    ej = RUN / "edit_judge"
    if all((ej / ("%s.jsonl" % n)).exists() for n in SETS):
        tt = attempt_totals(ej / "attempts.jsonl")
        pin, pout = TG._price(G.JUDGE_ENV)
        costs.append(("编辑精度判定", (tt["prompt_tokens"] * pin + tt["completion_tokens"] * pout) / 1e6))
        L += ["## 6. 编辑精度（每组抽 50 条实际改动 KG 的写入，种子 %d）" % config.seed(), "",
              "判定：提示 edit-v1（DeepSeek V4.1 Flash，temperature 0，缓存），对照该 query 在 refine 时得到的原文；"
              "空白抽查表 `reports/text_full/edit_review_<组>.csv`（UTF-8 with BOM，不含模型判定）。", "",
              "| 组 | 可抽的改动 | 抽取 | 正确 | 错误 | 无法判断 | 未解析 |", "|---|---|---|---|---|---|---|"]
        for n in SETS:
            lines = _jsonl(ej / ("%s.jsonl" % n))
            rs = lines[1:]
            L.append("| %s | %d | %d | %d | %d | %d | %d |" % (n, lines[0]["candidates"], len(rs),
                                                             *(sum(1 for r in rs if r["verdict"] == v) for v in E.VERDICTS),
                                                             sum(1 for r in rs if r["verdict"] is None)))
        L.append("")
    L += ["## 费用（美元）", "", "| 项 | 费用 $ |", "|---|---|"] + ["| %s | %.4f |" % kv for kv in costs]
    L += ["| 合计 | %.4f |" % sum(c for _k, c in costs), "", "嵌入调用走缓存，未计入。", ""]
    (REP / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def fail_reasons(recs):
    c = Counter()
    for r in recs:
        if r["status"] != "ok":
            c["调用或解析失败"] += 1
            continue
        if r.get("all_checks_pass_text"):
            continue
        for k, lab in (("check_format", "格式"), ("check_anchor_v2", "锚点"), ("check_banned", "禁用词"),
                       ("check_evidence", "依据不在原文"), ("check_answer", "答案不在依据"), ("check_not_joined", "拼接")):
            if not r.get(k):
                c[lab] += 1
    return dict(c.most_common())


def refine_section(L, costs):
    pin, pout = TG._price("QCOVER_REFINE")
    L += ["## 3. refine（各自从原始 KG 的副本开始；ours_1000 设置；original_chunk = 出题时的段落）", "",
          "| 指标 | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
    rows = {}
    for n in SETS:
        if not refined(n):
            return
        recs = _jsonl(REFINE_ROOT / n / "queries.jsonl")
        s = json.loads((REFINE_ROOT / n / "summary.json").read_text(encoding="utf-8"))
        k = len(recs)
        top = [w for r in recs for w in r["writes"]]
        oc = Counter((w["op"], w.get("outcome")) for w in top)
        c = sum(r["prompt_tokens"] * pin + r["completion_tokens"] * pout for r in recs) / 1e6
        costs.append(("refine " + n, c))
        wall = (os.path.getmtime(REFINE_ROOT / n / "summary.json") - os.path.getmtime(REFINE_ROOT / n / "run.json")) / 3600
        ch = s["changes"]
        rows[n] = [("query 数", str(k)),
                   ("第一步判为答不出", "%.1f%%" % (100.0 * (k - sum(r["answerable_first"] for r in recs)) / k)),
                   ("改动 KG 的题", "%.1f%%" % (100.0 * sum(1 for r in recs if r.get("writes_changing_kg")) / k)),
                   ("每题平均 增 / 删 / 改 边", "%.3f / %.3f / %.3f" % (ch["added_edges"] / k, ch["removed_edges"] / k,
                                                                ch["relation_changed"] / k)),
                   ("改动 KG 的写入：insert / delete / replace", "%d / %d / %d" % (
                       oc[("insert_edge", "added")], oc[("delete_edge", "deleted")], oc[("replace_node", "replaced")])),
                   ("因已有边而无效的 insert", str(oc[("insert_edge", "noop_existing_edge")])),
                   ("出错的 query / 失败的调用", "%d / %d" % (sum(1 for r in recs if r["error"]), sum(r["llm_failed"] for r in recs))),
                   ("kg_after 一致性", str(s["consistency"].get("consistent"))),
                   ("不一致的来源：replace_node 新旧同名 / 新旧在执行时直接相连 / 出错的写入", "%d / %d / %d" % (
                       sum(1 for w in top if w["op"] == "replace_node" and w["args"][0].strip() == w["args"][-1].strip()),
                       sum(1 for w in top if w["op"] == "replace_node" and w["args"][0].strip() != w["args"][-1].strip()
                           and TG._linked_at_write(w)),
                       sum(1 for w in top if w.get("outcome") == "error"))),
                   ("edge_list 中不在 KG 的边 / KG 中不在 edge_list 的边", "%d / %d" % (
                       s["consistency"].get("edge_list_not_in_kg", 0), s["consistency"].get("kg_edges_not_in_edge_list", 0))),
                   ("费用 $", "%.3f" % c), ("耗时（小时，墙钟）", "%.2f" % wall)]
    for i, (lab, _v) in enumerate(rows[next(iter(SETS))]):
        L.append("| %s | %s |" % (lab, " | ".join(rows[n][i][1] for n in SETS)))
    L.append("")


def bench_section(L, costs):
    from qcover.refine import guard_eval as G
    from qcover.refine.rag_eval import attempt_totals
    kgs = [k for k in BENCH_KGS if (EVS / k / "summary.json").exists()]
    if "original" not in kgs:
        return
    summ = {k: json.loads((EVS / k / "summary.json").read_text(encoding="utf-8")) for k in kgs}
    res = {k: G.read_results(EVS / k / "results.jsonl") for k in kgs}
    base, s0 = res["original"], summ["original"]
    jp = EVS / "semantic" / "judgments.jsonl"
    judged = {(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(jp) if r["equivalent"] is not None} if jp.exists() else {}
    qin, qout = TG._price(PE.READER_ENV)
    L += ["## 4. bench 评测（paper_eval 设置，1000 题；全部 KG 在 PYTHONHASHSEED=0 下重跑，一次一个评测）", "",
          "先前不固定哈希种子的结果仍在 `runs/refine/downstream/eval_paper/`（`reports/refine_downstream/paper_eval.md`）。"
          "Δ 为相对本次的 original，单位为百分点；逐题对比只计两边都有分数的题。受影响子集：检索上下文与 original 不同的题。"
          "语义：EM 翻转题中 EM 判错的一方由 equiv-v1 判定（输入该题 context 的 10 个段落）。"
          "重跑时与先前运行完全相同的请求从缓存回放（每个 KG 的调用与缓存命中见下表）；相同请求只有一份回复。", "",
          "| KG | 阅读调用 | 来自缓存 | 非 ok 尝试 |", "|---|---|---|---|"]
    for k in kgs:
        tt = attempt_totals(EVS / k / "attempts.jsonl")
        L.append("| %s | %d | %d | %d |" % (k, tt["calls"], tt["cached"], tt["not_ok_attempts"]))
    L.append("")
    for rt in PE.RETRIEVERS:
        L += ["### %s" % PE.LABEL[rt], "",
              "| KG | 计分题数 | F1 | EM | ΔF1 | ΔEM | 逐题 F1 变好 / 变差 / 不变 | 受影响题数 | 子集 ΔF1 | EM 翻转 正 / 负 | 语义 正 / 负 | EM 翻转但语义未变 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in kgs:
            s = summ[k]
            if k == "original":
                L.append("| original | %d | %.2f | %.2f | — | — | — | — | — | — | — | — |" % (
                    s.get(rt + "_scored", s["questions"]), 100 * s[rt + "_f1"], 100 * s[rt + "_em"]))
                continue
            _ids, df, _de = PE.compare(res[k], base, rt)
            aff = [i for i in base if i in res[k] and res[k][i].get(rt + "_passages") is not None
                   and list(res[k][i][rt + "_passages"]) != list(base[i].get(rt + "_passages") or [])]
            aids, adf, _ = PE.compare(res[k], base, rt, aff)
            sf = G.semantic_flips(base, res[k], rt, judged)
            L.append("| %s | %d | %.2f | %.2f | %+.2f | %+.2f | %s | %d | %s | %d / %d | %d / %d | %d |" % (
                k, s.get(rt + "_scored", s["questions"]), 100 * s[rt + "_f1"], 100 * s[rt + "_em"],
                100 * (s[rt + "_f1"] - s0[rt + "_f1"]), 100 * (s[rt + "_em"] - s0[rt + "_em"]), PE.bws(df), len(aids),
                "%+.2f" % (100 * np.mean(adf)) if adf else "—", sf["em_pos"], sf["em_neg"], sf["sem_pos"], sf["sem_neg"],
                sf["em_flip_sem_same"]))
        L.append("")
    L += ["原始 KG 与论文 Table 1（2wiki，Naive，Original）：" + "，".join(
        "%s %.2f（论文 %.2f）" % (PE.LABEL[rt], 100 * s0[rt + "_f1"], PE.PAPER["Naive"][rt]) for rt in PE.RETRIEVERS
        if rt in PE.PAPER["Naive"]) + "。", ""]
    for k in kgs:
        tt = attempt_totals(EVS / k / "attempts.jsonl")
        costs.append(("bench 评测 " + k, (tt["prompt_tokens"] * qin + tt["completion_tokens"] * qout) / 1e6))
    if jp.exists():
        tt = attempt_totals(EVS / "semantic" / "attempts.jsonl")
        pin, pout = TG._price(G.JUDGE_ENV)
        costs.append(("bench 翻转的语义判定", (tt["prompt_tokens"] * pin + tt["completion_tokens"] * pout) / 1e6))


def guard_section(L, costs):
    from qcover.refine import guard_eval as G
    from qcover.refine.rag_eval import attempt_totals
    if not all((GUARD / ("s1_tf_" + n) / "summary.json").exists() for n in SETS):
        return
    base = G.read_results(GUARD / "s1_original" / "results.jsonl")
    judged = {}
    for p in (GUARD / "semantic" / "judgments.jsonl", REPO / "runs" / "text_grounded" / "all" / "guard_judge" / "judgments.jsonl",
              RUN / "guard_judge" / "judgments.jsonl"):
        if p.exists():
            judged.update({(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(p) if r["equivalent"] is not None})
    runs = [("噪声基线（original 第 2 遍）", GUARD / "s0_pass2_original"), ("bench_1000", GUARD / "s1_bench_1000"),
            ("ours_1000", GUARD / "s1_ours_1000"), ("ours_all", GUARD / "s1_ours_all")] + \
           [(n, GUARD / ("s1_tf_" + n)) for n in SETS]
    L += ["## 5. 回归检查（guard_eval：3726 道 KG 出题的护栏题，Llama-3.1-8B，Subgraph 与 HippoRAG2）", "",
          "与 guard_eval 全量运行中 original KG 的结果比较；EM 翻转题中 EM 判错的一方由 equiv-v1 判定（输入该题区域三元组的来源段落）；"
          "bench_1000 / ours_1000 / ours_all 与噪声基线为先前的结果，列作对照。", "",
          "| 检索器 | KG | F1 | EM | ΔF1 | EM：正 / 负 | 语义：正 / 负 | EM 翻转但语义未变 | 未判定 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for rt in ("SubgraphRetriever", "HippoRAG2Retriever"):
        for lab, d in runs:
            rows = G.read_results(d / "results.jsonl")
            f = G.flips(base, rows, rt)
            s = G.semantic_flips(base, rows, rt, judged)
            L.append("| %s | %s | %.2f | %.2f | %+.2f | %d / %d | %d / %d | %d | %d |" % (
                PE.LABEL[rt], lab, 100 * f["f1"], 100 * f["em"], 100 * (f["f1"] - f["f1_base"]), s["em_pos"], s["em_neg"],
                s["sem_pos"], s["sem_neg"], s["em_flip_sem_same"], s["unjudged"]))
    L.append("")
    qin, qout = TG._price(PE.READER_ENV)
    for n in SETS:
        tt = attempt_totals(GUARD / ("s1_tf_" + n) / "attempts.jsonl")
        costs.append(("回归检查 " + n, (tt["prompt_tokens"] * qin + tt["completion_tokens"] * qout) / 1e6))
    tt = attempt_totals(RUN / "guard_judge" / "attempts.jsonl")
    pin, pout = TG._price(G.JUDGE_ENV)
    costs.append(("回归检查翻转的语义判定", (tt["prompt_tokens"] * pin + tt["completion_tokens"] * pout) / 1e6))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "status", "report", "refine_one", "post"])
    ap.add_argument("--set", choices=sorted(SETS))
    args = ap.parse_args(argv)
    if args.stage == "refine_one":
        return refine_one(args.set)
    if args.stage == "status":
        return print(status(write=False))
    {"run": run, "report": report, "post": post}[args.stage]()


if __name__ == "__main__":
    main()
