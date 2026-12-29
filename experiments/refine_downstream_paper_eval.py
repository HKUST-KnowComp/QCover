"""DeepRefine-paper evaluation of the refined KGs (refine results unchanged).

    PYTHONPATH=src:third_party python experiments/refine_downstream_paper_eval.py run [--workers 8] [--parallel 1]
    PYTHONPATH=src:third_party python experiments/refine_downstream_paper_eval.py status
    PYTHONPATH=src:third_party python experiments/refine_downstream_paper_eval.py report
    PYTHONPATH=src:third_party python experiments/refine_downstream_paper_eval.py review

Setting (DeepRefine, arXiv 2605.10488v2; its benchmark script
benchmark/autograph/benchmarking_graph_refiner.py):
  reader       the paper's Qwen2.5-7B-Instruct is not served by our API provider; Qwen/Qwen3.5-9B on
               deepinfra with thinking off (QCOVER_PAPER_READER_*, .env)
  retrievers   Subgraph and ToG (the script's), HippoRAG and HippoRAG2 (atlas_rag
               classes the script does not use), SimpleGraph as a supplement
  metric       QAJudger token-level F1 (the paper's), EM alongside
  questions    the 1000 2WikiMultihopQA benchmark questions, on the original KG and
               the four refined KGs of experiments/refine_downstream.py
Runs: runs/refine/downstream/eval_paper/<kg>/ (qcover.refine.rag_eval). Reports:
reports/refine_downstream/paper_eval.md and review/*.csv. Numbers only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from qcover import config

REPO = config.REPO
ROOT = REPO / "runs" / "refine" / "downstream"
EV = ROOT / "eval_paper"
REP = config.reports_dir() / "refine_downstream"
KGS = ["original", "bench_1000", "ours_1000", "ours_1000_targeted", "ours_all"]
GROUPS = KGS[1:]
RETRIEVERS = ["SubgraphRetriever", "TogV3Retriever", "HippoRAGRetriever", "HippoRAG2Retriever", "SimpleGraphRetriever"]
LABEL = {"SubgraphRetriever": "Subgraph", "TogV3Retriever": "ToG", "HippoRAGRetriever": "HippoRAG",
         "HippoRAG2Retriever": "HippoRAG2", "SimpleGraphRetriever": "SimpleGraph（补充）"}
READER_ENV = "QCOVER_PAPER_READER"
# DeepRefine paper, Table 1, 2WikiMultihopQA column, "Original" (token-level F1 x 100, reader Qwen2.5-7B-Instruct)
PAPER = {"Naive": {"SubgraphRetriever": 33.53, "TogV3Retriever": 43.74, "HippoRAGRetriever": 49.77,
                   "HippoRAG2Retriever": 51.47},
         "RL Fine-Tuned (AR1)": {"SubgraphRetriever": 35.60, "TogV3Retriever": 48.56, "HippoRAGRetriever": 50.34,
                                 "HippoRAG2Retriever": 52.61},
         "Graphify": {"SubgraphRetriever": 25.37, "TogV3Retriever": 21.46, "HippoRAGRetriever": 29.03,
                      "HippoRAG2Retriever": 27.98}}
LABEL_COLUMNS = ("修改正确(是/否/不确定)", "原文支持(是/否)", "备注")


def _jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def _lines(path):
    try:
        with open(path, "rb") as fh:
            return sum(1 for _ in fh)
    except FileNotFoundError:
        return 0


def _env():
    return dict(os.environ, PYTHONPATH=os.pathsep.join(str(REPO / p) for p in ("src", "third_party")),
                PYTHONUNBUFFERED="1", PYTHONHASHSEED="0")  # fixed set order in atlas_rag retrievers


def data_of(kg):
    return "original" if kg == "original" else str(ROOT / kg / "export")


# ---------------------------------------------------------------- run
def status(write=True, started=None):
    pin = float(config.env(READER_ENV + "_PRICE_IN_PER_MTOK", "0"))
    pout = float(config.env(READER_ENV + "_PRICE_OUT_PER_MTOK", "0"))
    L = ["论文设置评测（阅读模型 %s）—— %s" % (config.env(READER_ENV + "_MODEL"), time.strftime("%Y-%m-%d %H:%M:%S")), "",
         "KG                    状态      已完成/1000   调用    来自缓存   非ok尝试（按状态）              出错题  已用时    预计剩余   费用$"]
    total = 0.0
    for kg in KGS:
        d = EV / kg
        done = _lines(d / "results.jsonl")
        att = _jsonl(d / "attempts.jsonl") if (d / "attempts.jsonl").exists() else []
        ok = [a for a in att if a.get("status") == "ok"]
        bad = Counter(a.get("status") for a in att if a.get("status") != "ok")
        cost = sum(((a.get("usage") or {}).get("prompt_tokens") or 0) * pin +
                   ((a.get("usage") or {}).get("completion_tokens") or 0) * pout
                   for a in ok if not a.get("cached")) / 1e6
        total += cost
        st = "完成" if (d / "summary.json").exists() else ("运行中" if att else "等待")
        err = sum(1 for r in _jsonl(d / "results.jsonl") if r.get("error")) if done else 0
        el = eta = "—"
        if att:
            t0 = time.mktime(time.strptime(att[0]["time"][:19], "%Y-%m-%dT%H:%M:%S")) - time.timezone
            t1 = time.mktime(time.strptime(att[-1]["time"][:19], "%Y-%m-%dT%H:%M:%S")) - time.timezone
            el = "%.2f 小时" % ((t1 - t0) / 3600)
            if st == "运行中" and done:
                eta = "%.2f 小时" % ((t1 - t0) / done * (1000 - done) / 3600)
        L.append("%-21s %-8s %5d/1000   %6d   %7d   %-30s %5d   %9s  %9s  %6.3f" % (
            kg, st, done, len(att), sum(1 for a in ok if a.get("cached")),
            json.dumps(dict(bad), ensure_ascii=False) if bad else "0", err, el, eta, cost))
    L += ["", "累计阅读费用（按 .env 价格）：$%.3f" % total,
          "说明：每 30 秒更新；`python experiments/refine_downstream_paper_eval.py status` 可随时重新计算。"]
    text = "\n".join(L) + "\n"
    if write:
        EV.mkdir(parents=True, exist_ok=True)
        (EV / "progress.txt").write_text(text, encoding="utf-8")
    return text


def run(workers, parallel, wait_original=True):
    """original first (its reader calls are what the refined KGs mostly replay),
    then the refined KGs, `parallel` at a time; each a rag_eval process.
    wait_original=False starts up to `parallel` KGs at once from the beginning
    (identical requests of different KGs may then be paid twice)."""
    EV.mkdir(parents=True, exist_ok=True)
    queue = [kg for kg in KGS if not (EV / kg / "summary.json").exists()]
    procs = {}
    log = open(EV / "run.log", "a", encoding="utf-8")

    def event(**kw):
        log.write(json.dumps(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), **kw), ensure_ascii=False) + "\n")
        log.flush()

    def start(kg):
        out = EV / kg
        out.mkdir(parents=True, exist_ok=True)
        fh = open(out / "stdout.log", "a", encoding="utf-8")
        procs[kg] = subprocess.Popen(
            [sys.executable, "-m", "qcover.refine.rag_eval", "--data", data_of(kg), "--out", str(out), "--n", "1000",
             "--workers", str(workers), "--reader-env", READER_ENV, "--retrievers", ",".join(RETRIEVERS)],
            cwd=REPO, env=_env(), stdout=fh, stderr=subprocess.STDOUT)
        event(event="start", kg=kg, workers=workers)

    restarts = Counter()
    while queue or procs:
        for kg, p in list(procs.items()):
            if p.poll() is None:
                continue
            del procs[kg]
            if (EV / kg / "summary.json").exists():
                event(event="done", kg=kg)
            else:
                restarts[kg] += 1
                event(event="exit", kg=kg, returncode=p.returncode, restarts=restarts[kg])
                if restarts[kg] <= 3:
                    queue.insert(0, kg)
        original_done = (EV / "original" / "summary.json").exists() or not wait_original
        while queue and len(procs) < (1 if not original_done else parallel):
            if queue[0] != "original" and not original_done and "original" in procs:
                break
            start(queue.pop(0))
        status()
        time.sleep(30)
    status()
    event(event="all_done")


# ---------------------------------------------------------------- report
def results(kg, base=EV):
    return {r["_id"]: r for r in _jsonl(base / kg / "results.jsonl")}


def compare(rows, base, rt, ids=None):
    ids = [i for i in (ids if ids is not None else base) if i in rows
           and rows[i].get(rt + "_f1") is not None and base[i].get(rt + "_f1") is not None]
    df = [rows[i][rt + "_f1"] - base[i][rt + "_f1"] for i in ids]
    de = [rows[i][rt + "_em"] - base[i][rt + "_em"] for i in ids]
    return ids, df, de


def bws(d):
    return "%d / %d / %d" % (sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d), sum(abs(x) <= 1e-9 for x in d))


def affected_section(L, base_dir, kgs, retrievers, title):
    """Questions whose retrieved context differs from the original KG's."""
    if not all((base_dir / kg / "results.jsonl").exists() for kg in ["original"] + kgs):
        return
    base = results("original", base_dir)
    L += [title, "",
          "受影响子集：检索上下文（该检索器返回的三元组 / 段落列表）与 original 不同的题。F1、EM 为子集上的均值（×100），Δ 为百分点。", "",
          "| 检索器 | KG | 受影响题数 | 子集 F1：original → refine 后 | ΔF1 | 子集 EM：original → refine 后 | ΔEM | 子集内 F1 变好 / 变差 / 不变 |",
          "|---|---|---|---|---|---|---|---|"]
    for rt in retrievers:
        for kg in kgs:
            rows = results(kg, base_dir)
            ids = [i for i in base if i in rows and rows[i].get(rt + "_passages") is not None
                   and base[i].get(rt + "_passages") is not None
                   and list(rows[i][rt + "_passages"]) != list(base[i][rt + "_passages"])]
            ids, df, de = compare(rows, base, rt, ids)
            if not ids:
                L.append("| %s | %s | 0 | — | — | — | — | — |" % (LABEL.get(rt, rt), kg))
                continue
            f0 = np.mean([base[i][rt + "_f1"] for i in ids]) * 100
            f1 = np.mean([rows[i][rt + "_f1"] for i in ids]) * 100
            e0 = np.mean([base[i][rt + "_em"] for i in ids]) * 100
            e1 = np.mean([rows[i][rt + "_em"] for i in ids]) * 100
            L.append("| %s | %s | %d | %.2f → %.2f | %+.2f | %.2f → %.2f | %+.2f | %s |" % (
                LABEL.get(rt, rt), kg, len(ids), f0, f1, f1 - f0, e0, e1, e1 - e0, bws(df)))
    L.append("")


def report():
    summ = {kg: json.loads((EV / kg / "summary.json").read_text(encoding="utf-8"))
            for kg in KGS if (EV / kg / "summary.json").exists()}
    kgs = [kg for kg in KGS if kg in summ]
    res = {kg: results(kg) for kg in kgs}
    s0 = summ["original"]
    pin = float(config.env(READER_ENV + "_PRICE_IN_PER_MTOK", "0"))
    pout = float(config.env(READER_ENV + "_PRICE_OUT_PER_MTOK", "0"))
    partial = len(kgs) < len(KGS)
    L = ["# 下游 refine 实验：论文设置的评测" + ("（部分：%s）" % "、".join(kgs) if partial else ""), "",
         "refine 结果不变（`report.md`），只重跑评测。代码：`experiments/refine_downstream_paper_eval.py`、`qcover.refine.rag_eval`；"
         "运行目录 `runs/refine/downstream/eval_paper/`（git 忽略）。只列数字，不作结论。", "",
         "## 设置与出处", "",
         "- 论文：DeepRefine（arXiv 2605.10488v2），Table 1，2WikiMultihopQA 列：token 级 F1，冻结的 Qwen2.5-7B-Instruct 作阅读模型，"
         "嵌入 Qwen3-Embedding-0.6B；论文未给出生成参数与 topN。",
         "- 阅读模型：`%s`（deepinfra），extra_body `%s`。论文用的 Qwen2.5-7B-Instruct 在 deepinfra 上没有。"
         "先试了 Qwen/Qwen3.5-9B（`reasoning_effort: none` 时 20 / 20 无思考），但其 20 题试跑中单次调用平均 18.9 秒、"
         "出现 21 次 120 秒超时，未用。Llama-3.1-8B-Instruct 没有思考模式；atlas_rag 发出的请求（带 "
         "`chat_template_kwargs` 与顶层 `enable_thinking`）20 / 20 正常结束、无推理内容（`model_probe.md`）。" % (
             s0["reader_model"], json.dumps(s0["reader_extra_body"])),
         "- 运行：先以 8 个题目并发只跑 original，114 题后停止，改为 5 个 KG 同时、各 16 个题目并发重新开始（已完成的调用从缓存回放）；"
         "429 / 超时过多时 rag_eval 自动把并发减半（见第 5 节「并发」列）。",
         "- 生成参数沿用 DeepRefine 评测脚本 `benchmark/autograph/benchmarking_graph_refiner.py` 与其自带的 atlas_rag：",
         "  - 阅读模型的默认配置 `_llm_default_config()`（第 119–123 行）：`GenerationConfig()` 加 `chat_template_kwargs={\"enable_thinking\": False}`"
         "（`--llm_enable_thinking` 默认关闭，第 86–94 行）；`GenerationConfig` 默认 max_tokens 2048、temperature 0.7"
         "（`atlas_rag/llm_generator/generation_config.py`），用于没有显式参数的调用（Subgraph 的实体抽取、ToG 的探索与推理、HippoRAG 的 NER 与三元组过滤）；",
         "  - 回答：`RAGBenchmark._process_single_sample`（`atlas_rag/evaluation/benchmark.py` 第 165–182 行）：三元组检索器用 "
         "`generate_with_context_kg`，段落检索器用 `generate_with_context`，均为 max_new_tokens 2048、temperature 0.0；",
         "  - topN 10（`BenchMarkConfig(topN=10)`，第 421 行）；ToG 用 `InferenceConfig(keyword=qa_name)`（第 404、444–449 行），"
         "Subgraph 不传配置（第 456–460 行）；脚本正式评测的是 `[tog_retriever, subgraph_retriever]`（第 463 行），SimpleGraph 构造了但未评测。",
         "- 检索器：Subgraph（论文主表）、ToG、HippoRAG、HippoRAG2、SimpleGraph（补充）。HippoRAG / HippoRAG2 是 DeepRefine 仓库自带 atlas_rag 中的类"
         "（`retriever/hipporag.py`、`retriever/hipporag2.py`），评测脚本不调用；这里与 ToG 一样传 `InferenceConfig(keyword=\"2wikimultihopqa\")`，"
         "其余为 atlas_rag 默认值（topk_nodes 10、ppr_alpha 0.99、hipporag_mode query2edge、is_filter_edges True）。论文称其设置与 AutoGraph-R1 相同，未给出数值。",
         "- 评测工具对 atlas_rag 的补丁（未改源码，只在实例上设置）：%s。`HippoRAGRetriever.query2edge` 使用 `self.edge_faiss_index`"
         "（`hipporag.py` 第 153 行），但 `__init__` 从未设置它，原样运行会报 AttributeError。" % ("；".join(s0.get("harness_patches") or []) or "无"),
         "- 指标：`QAJudger.split_answer` 后的 token 级 F1 与 EM（`atlas_rag/evaluation/evaluation.py`），×100 列出。",
         "- 题目：bench 1000 题；每个 KG 都从导出的检索数据（连续 faiss id）加载，原始 KG 用 qcover 的检索数据。相同的请求在各 KG 间从缓存回放。",
         "- KG 构建方式：本项目的 2wiki KG 由 AutoSchemaKG 抽取，抽取模型 Qwen/Qwen2.5-3B-Instruct（未经 RL 训练；`data/MANIFEST.md`）；"
         "论文中 Naive 构建器的基座同为 Qwen2.5-3B-Instruct，AR1 为其 AutoGraph-R1 RL 微调版本，Graphify 为基于 Cursor Composer-1.5 的 LLM-Wiki 构建。", ""]

    L += ["## 1. 原始 KG 与论文 Table 1（2wiki，Original）对照", "",
          "| 检索器 | 本项目 F1 | 本项目 EM | 计分题数 | 论文 Naive | 论文 AR1 | 论文 Graphify |", "|---|---|---|---|---|---|---|"]
    for rt in RETRIEVERS:
        L.append("| %s | %.2f | %.2f | %d | %s | %s | %s |" % (
            LABEL[rt], 100 * s0[rt + "_f1"], 100 * s0[rt + "_em"], s0.get(rt + "_scored", s0["questions"]),
            *("%.2f" % PAPER[k][rt] if rt in PAPER[k] else "—" for k in PAPER)))
    L.append("")

    L += ["## 2. 各 KG 的 F1 / EM（×100）与相对 original 的变化", "",
          "Δ = refine 后 − original，单位为百分点；逐题对比只计两边都有分数的题。", ""]
    for rt in RETRIEVERS:
        L += ["### %s" % LABEL[rt], "",
              "| KG | 计分题数 | F1 | EM | ΔF1 | ΔEM | 逐题 F1 变好 / 变差 / 不变 | 逐题 EM 变好 / 变差 / 不变 | 回退答案 \"[]\" |",
              "|---|---|---|---|---|---|---|---|---|"]
        for kg in kgs:
            s = summ[kg]
            if kg == "original":
                L.append("| original | %d | %.2f | %.2f | — | — | — | — | %d |" % (
                    s.get(rt + "_scored", s["questions"]), 100 * s[rt + "_f1"], 100 * s[rt + "_em"],
                    s.get(rt + "_fallback_answers", 0)))
                continue
            _ids, df, de = compare(res[kg], res["original"], rt)
            L.append("| %s | %d | %.2f | %.2f | %+.2f | %+.2f | %s | %s | %d |" % (
                kg, s.get(rt + "_scored", s["questions"]), 100 * s[rt + "_f1"], 100 * s[rt + "_em"],
                100 * (s[rt + "_f1"] - s0[rt + "_f1"]), 100 * (s[rt + "_em"] - s0[rt + "_em"]), bws(df), bws(de),
                s.get(rt + "_fallback_answers", 0)))
        L.append("")

    affected_section(L, EV, [k for k in GROUPS if k in kgs], RETRIEVERS, "## 3. 受影响子集（本次评测）")
    affected_section(L, ROOT / "eval", GROUPS, ["SimpleGraphRetriever", "SubgraphRetriever"],
                     "## 4. 受影响子集（先前的 DeepSeek V4.1 Flash 阅读模型评测，`report.md`）")

    L += ["## 5. 评测调用", "",
          "| KG | 阅读调用 | 来自缓存 | 失败调用 | 有失败的题 | 出错的题 | 思考 | 截断 | prompt / completion token（百万） | 费用 $ | 耗时（小时） | 并发 | 传输层错误 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for kg in kgs:
        s = summ[kg]
        t = s["tokens"]
        L.append("| %s | %d | %d | %d | %d | %d%s | %d | %d | %.2f / %.2f | %.3f | %.2f | %d → %d%s | %s |" % (
            kg, s["reader_calls"], s["reader_cached"], s["reader_failed"], s["questions_with_failures"],
            s.get("questions_with_errors", 0), "（%s）" % json.dumps(s["errors"], ensure_ascii=False) if s.get("errors") else "",
            s.get("reader_thinking", 0), s.get("reader_truncated", 0), t["prompt"] / 1e6, t["completion"] / 1e6,
            (t["prompt"] * pin + t["completion"] * pout) / 1e6, s["seconds"] / 3600, s.get("workers_start", 1),
            s.get("workers_end", 1), "（%d 次调整）" % len(s["concurrency_events"]) if s.get("concurrency_events") else "",
            json.dumps(s.get("transport_errors") or {})))
    L.append("")
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "paper_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---------------------------------------------------------------- review sheets
def review(n=50):
    """Per refine group: n writes that changed the KG (seed 2026), with the
    passages refine saw; blank label columns; UTF-8 CSV."""
    sys.path.insert(0, str(REPO / "experiments"))
    import hashlib
    import pickle

    from review_sheet import write_blank_sheet
    out_dir = REP / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.seed())
    for g in GROUPS:
        recs = _jsonl(ROOT / g / "queries.jsonl")
        chunks = {q["qid"]: q.get("chunk_text") or "" for q in _jsonl(ROOT / "queries" / (g + ".jsonl"))}
        with open(ROOT / g / "kg_before" / "kg.pkl", "rb") as fh:
            kg0 = pickle.load(fh)
        cand = [(r, j, w) for r in recs for j, w in enumerate(r["writes"])
                if w.get("outcome") in ("added", "deleted", "replaced")]
        pick = sorted(rng.choice(len(cand), size=min(n, len(cand)), replace=False))
        rows = []
        for k, ci in enumerate(pick):
            r, j, w = cand[ci]
            a = w["args"]
            subj, obj = a[0], a[-1]
            rel = a[1] if w["op"] == "insert_edge" else ""
            if w["op"] == "delete_edge":
                u, v = (hashlib.sha256((x + "_entity").encode("utf-8")).hexdigest() for x in (subj, obj))
                rel = "（删除前：%s）" % kg0.edges[u, v].get("relation") if kg0.has_edge(u, v) else "（删除前的关系不在 kg_before 中）"
            text = chunks.get(r["qid"], "")
            paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
            names = [x.lower() for x in (subj, obj) if x]
            hit = [p for p in paras if any(nm in p.lower() for nm in names)]
            rows.append({"编号": "%s-%03d" % (g, k + 1), "组": g, "query 序号": r["index"], "qid": r["qid"],
                         "query": r["query"], "操作": w["op"],
                         "主语 / 旧节点": subj, "关系": rel, "宾语 / 新节点": obj,
                         "replace 内部写入数": len(w.get("effects") or []) if w["op"] == "replace_node" else "",
                         "同一 query 的写入序号": j + 1,
                         "相关原文段落（提到主语或宾语的段落）": "\n\n".join(hit) or "（原文中没有段落提到主语或宾语）",
                         "全部原文（refine 时的 original_chunk）": text,
                         **{c: "" for c in LABEL_COLUMNS}})
        path = out_dir / ("%s_kg_changes_%d.csv" % (g, n))
        if write_blank_sheet(pd.DataFrame(rows), path, LABEL_COLUMNS):
            print("wrote", path.relative_to(REPO), len(rows), "rows of", len(cand))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "status", "report", "review"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=1, help="refined KGs evaluated at once (after original)")
    ap.add_argument("--no-wait", action="store_true", help="start up to --parallel KGs at once, original included")
    args = ap.parse_args(argv)
    if args.stage == "run":
        return run(args.workers, args.parallel, wait_original=not args.no_wait)
    if args.stage == "status":
        return print(status(write=False))
    return {"report": report, "review": review}[args.stage]()


if __name__ == "__main__":
    main()
