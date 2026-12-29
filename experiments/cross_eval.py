"""Self-evaluation protocol and cross evaluation (no new refine).

    PYTHONPATH=src:third_party python experiments/cross_eval.py run       # everything, resumable
    PYTHONPATH=src:third_party python experiments/cross_eval.py status    # progress (also progress.txt)
    PYTHONPATH=src:third_party python experiments/cross_eval.py report
    PYTHONPATH=src:third_party python experiments/cross_eval.py splits    # item 5 only (offline)

1. question sets  text_all (3136 text-v1 questions, `in_text_1000` marks the 844 of text_1000)
                  and passage (753 questions of passage_1000); reference = the question's own
                  answer; the generation passages kept for the judge
2. evaluation     each set on original, text_1000, text_all, bench_1000, passage_1000, ours_all
                  (paper_eval setting: Llama-3.1-8B reader, PYTHONHASHSEED=0; Subgraph, ToG,
                  HippoRAG2); per set original first, then PAR evaluations at once; the two
                  sets side by side
3. judge          equiv-v1 on every EM flip against original (input: the generation passages)
4. report         ΔF1 with 95% bootstrap interval and sign test; subsets (text_1000's own 844 /
                  the other 2292; questions whose own refine changed the KG or not); the cross
                  table (refine source x question set, bench 1000 from eval_paper_seed0)
5. splits         2Wiki train / validation / test (HF framolfese/2WikiMultihopQA, downloaded
                  to data/external/2wiki_hf/): questions whose supporting_facts titles all
                  are corpus titles, by type
Report: reports/cross_eval/report.md. Numbers only.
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

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import refine_downstream_paper_eval as PE  # noqa: E402
import text_full as TF  # noqa: E402
import text_full_analysis as A  # noqa: E402
import text_grounded_generate as TG  # noqa: E402

ROOT = REPO / "runs" / "refine" / "cross_eval"
REP = config.reports_dir() / "cross_eval"
HF = config.data_root() / "external" / "2wiki_hf" / "data"
KGS = ["original", "text_1000", "text_all", "bench_1000", "passage_1000", "ours_all"]
REFINED = KGS[1:]
RETRIEVERS = ["SubgraphRetriever", "TogV3Retriever", "HippoRAG2Retriever"]
SETS = {"text_all": TF.RUN / "queries_text_all.jsonl", "passage": TF.RUN / "queries_passage_1000.jsonl"}
OWN = {"text_all": "text_all", "passage": "passage_1000"}       # the KG each set drove
PAR = {"text_all": 3, "passage": 2}                             # evaluations at once after original


def _jsonl(p):
    return A._jsonl(p)


def qfile(s):
    return ROOT / ("questions_%s.jsonl" % s)


def out_dir(s, kg):
    return ROOT / s / kg


def _env():
    return dict(os.environ, PYTHONPATH=os.pathsep.join(str(REPO / p) for p in ("src", "third_party")),
                PYTHONUNBUFFERED="1", PYTHONHASHSEED="0")


# ---------------------------------------------------------------- 1. question sets
def questions():
    t1000 = {q["qid"] for q in _jsonl(TF.RUN / "queries_text_1000.jsonl")}
    for s, src in SETS.items():
        if qfile(s).exists():
            continue
        rows = [dict(_id=q["qid"], question=q["query"], answer=q["answer"], supporting_facts=[], context=[],
                     type="text_v1" if s == "text_all" else "passage_v1", in_text_1000=q["qid"] in t1000,
                     region=q.get("region"), passages=q["original_chunk"]) for q in _jsonl(src)]
        TF._write_jsonl(qfile(s), rows)


# ---------------------------------------------------------------- 2. evaluation
def eval_cmd(s, kg):
    return [sys.executable, "-m", "qcover.refine.rag_eval", "--data", TF.export_of(kg), "--questions", str(qfile(s)),
            "--n", "1000000", "--out", str(out_dir(s, kg)), "--workers", "16", "--reader-env", PE.READER_ENV,
            "--retrievers", ",".join(RETRIEVERS), "--resume"]


def done(s, kg):
    return (out_dir(s, kg) / "summary.json").exists()


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    log = open(ROOT / "run.log", "a", encoding="utf-8")

    def event(**kw):
        log.write(json.dumps(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), **kw), ensure_ascii=False) + "\n")
        log.flush()

    def state(**kw):
        (ROOT / "state.json").write_text(json.dumps(kw, ensure_ascii=False), encoding="utf-8")
        status()
    questions()
    queues = {s: [k for k in KGS if not done(s, k)] for s in SETS}
    running = {s: {} for s in SETS}
    restarts = Counter()
    while any(queues.values()) or any(running.values()):
        for s in SETS:
            for kg, p in list(running[s].items()):
                if p.poll() is None:
                    continue
                if done(s, kg):
                    event(event="done", job="%s %s" % (s, kg))
                else:
                    restarts[(s, kg)] += 1
                    event(event="exit", job="%s %s" % (s, kg), returncode=p.returncode, restarts=restarts[(s, kg)])
                    if restarts[(s, kg)] <= 3:
                        queues[s].insert(0, kg)
                del running[s][kg]
            # original first (the other KGs reuse its cached replies), then PAR[s] at a time
            slots = 1 if not done(s, "original") else PAR[s]
            while queues[s] and len(running[s]) < slots and not (queues[s][0] != "original" and not done(s, "original")):
                kg = queues[s].pop(0)
                out_dir(s, kg).mkdir(parents=True, exist_ok=True)
                fh = open(out_dir(s, kg) / "stdout.log", "a", encoding="utf-8")
                running[s][kg] = subprocess.Popen(eval_cmd(s, kg), cwd=REPO, env=_env(), stdout=fh,
                                                  stderr=subprocess.STDOUT)
                event(event="start", job="%s %s" % (s, kg))
        state(stage="评测", running={s: sorted(r) for s, r in running.items()}, queues=queues)
        time.sleep(30)
    state(stage="语义判定与报告")
    judge()
    splits()
    report()
    state(stage="完成")
    event(event="all_done")


# ---------------------------------------------------------------- 3. judge
def flip_items(s):
    from qcover.refine import guard_eval as G
    qs = {q["_id"]: q for q in _jsonl(qfile(s))}
    base = G.read_results(out_dir(s, "original") / "results.jsonl")
    items = {}
    for kg in REFINED:
        rows = G.read_results(out_dir(s, kg) / "results.jsonl")
        for rt in RETRIEVERS:
            f = G.flips(base, rows, rt)
            for qids, side in ((f["pos_ids"], base), (f["neg_ids"], rows)):
                for q in qids:
                    cand = str(side[q].get(rt + "short_answer", "")).strip()
                    if (q, cand) not in items:
                        items[(q, cand)] = dict(key="%s|%s" % (q, cand), qid=q, question=qs[q]["question"],
                                                reference=qs[q]["answer"], candidate=cand,
                                                passages=[(k, t) for k, t in enumerate(qs[q]["passages"])])
    return items


def judge():
    for s in SETS:
        TF.judge_items(flip_items(s), ROOT / ("judge_%s" % s))


def judged(s):
    p = ROOT / ("judge_%s" % s) / "judgments.jsonl"
    return {(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(p) if r["equivalent"] is not None} \
        if p.exists() else {}


# ---------------------------------------------------------------- 5. 2Wiki splits
def _as_obj(v):
    import ast
    return ast.literal_eval(v) if isinstance(v, str) else v


def split_rows(split):
    import pyarrow.parquet as pq
    files = sorted(HF.glob("%s-*.parquet" % split))
    for f in files:
        t = pq.read_table(f, columns=["id", "type", "supporting_facts", "context"])
        for r in t.to_pylist():
            yield r


def para_key(title, text):
    """A paragraph compared without whitespace: the HF copy spaces punctuation differently
    from the benchmark file the corpus was cut from ("Beauchamp (before" / "Beauchamp( before")."""
    return title, re.sub(r"\s+", "", text or "")


def covered(row, titles, paragraphs):
    """paragraphs: para_key()s of the corpus -> (every supporting-fact title is a corpus
    title, ... and its context paragraph is that corpus passage up to whitespace)."""
    sf = _as_obj(row["supporting_facts"])
    ctx = _as_obj(row["context"])
    gold = list(dict.fromkeys(sf["title"]))
    if not gold:
        return None, None
    by_title = dict(zip(ctx["title"], (" ".join(ss) for ss in ctx["sentences"])))
    t_ok = all(t in titles for t in gold)
    p_ok = t_ok and all(para_key(t, by_title.get(t)) in paragraphs for t in gold)
    return t_ok, p_ok


def splits():
    R = Path(config.env("QCOVER_REAFINER_ROOT"))
    corpus = json.load(open(R / "code" / "benchmark" / "2wikimultihopqa_corpus.json", encoding="utf-8"))
    titles = {c["title"] for c in corpus}
    paragraphs = {para_key(c["title"], c["text"]) for c in corpus}
    bench_ids = {q["_id"] for q in json.load(open(config.data_root() / "benchmarks" / "2wikimultihopqa.json",
                                                   encoding="utf-8"))}
    out = {}
    for split in ("train", "validation", "test"):
        c, b = Counter(), Counter()
        for r in split_rows(split):
            t_ok, p_ok = covered(r, titles, paragraphs)
            c[(r["type"], "n")] += 1
            in_bench = r["id"] in bench_ids
            b["ids"] += in_bench
            if t_ok is None:
                c[(r["type"], "e")] += 1
                continue
            c[(r["type"], "t")] += t_ok
            c[(r["type"], "p")] += p_ok
            c[(r["type"], "tx")] += t_ok and not in_bench
            b["titles"] += in_bench and t_ok
            b["paragraphs"] += in_bench and p_ok
        out[split] = dict(types={ty: dict(n=c[(ty, "n")], empty=c[(ty, "e")], titles=c[(ty, "t")],
                                      titles_not_bench=c[(ty, "tx")], paragraphs=c[(ty, "p")])
                                 for ty in sorted({k[0] for k in c})}, bench_ids=b["ids"],
                          bench_titles=b["titles"], bench_paragraphs=b["paragraphs"])
    out["files"] = {f.name: A_sha(f) for f in sorted(HF.glob("*.parquet"))}
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "splits.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def A_sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- progress
def status(write=True):
    from qcover.refine.rag_eval import attempt_totals
    st = json.loads((ROOT / "state.json").read_text(encoding="utf-8")) if (ROOT / "state.json").exists() else {}
    L = ["cross_eval —— %s —— 阶段：%s" % (time.strftime("%Y-%m-%d %H:%M:%S"), st.get("stage", "未开始")), ""]
    qin, qout = TG._price(PE.READER_ENV)
    cost = 0.0
    for s in SETS:
        n = TF._lines(qfile(s))
        L.append("%s（%d 题 × %d 检索器；一次一个 KG）" % (s, n, len(RETRIEVERS)))
        for kg in KGS:
            d = out_dir(s, kg)
            t = attempt_totals(d / "attempts.jsonl")
            c = (t["prompt_tokens"] * qin + t["completion_tokens"] * qout) / 1e6
            cost += c
            k = n if done(s, kg) else TF._lines(d / "results.jsonl")
            L.append("  %-13s %s %5d/%d  调用 %6d（缓存 %6d，非 ok 尝试 %4d）  $%.3f" % (
                kg, "完成" if done(s, kg) else ("进行中" if t["calls"] else "等待"), k, n, t["calls"], t["cached"],
                t["not_ok_attempts"], c))
        L.append("")
    L += ["累计阅读费用（按 .env 价格）：$%.3f" % cost,
          "调度器每 30 秒更新；随时可运行 `python experiments/cross_eval.py status`。中断后再运行 `run` 会续跑。"]
    text = "\n".join(L) + "\n"
    if write:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "progress.txt").write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------- report
def ci(s):
    if s["mean"] is None:
        return "—"
    return "%+.2f [%+.2f, %+.2f]" % (s["mean"], s["lo"], s["hi"])


def sub_stats(base, rows, rt, ids, rng):
    ids = [i for i in ids if base.get(i, {}).get(rt + "_f1") is not None and rows.get(i, {}).get(rt + "_f1") is not None]
    return A.paired_stats([(rows[i][rt + "_f1"] - base[i][rt + "_f1"]) * 100 for i in ids], rng)


def own_changed(kg):
    """qids whose own refine query changed the KG, and all qids of that refine."""
    recs = _jsonl((TF.REFINE_ROOT if kg in TF.SETS else TF.DOWN) / kg / "queries.jsonl")
    return {r["qid"] for r in recs if r.get("writes_changing_kg")}, {r["qid"] for r in recs}


def report():
    from qcover.refine import guard_eval as G
    from qcover.refine.rag_eval import attempt_totals
    L = ["# 自评协议与交叉评测", "",
         "代码：`experiments/cross_eval.py`；结果在 `runs/refine/cross_eval/`（git 忽略）。不新增 refine。只列数字，不作结论。", "",
         "设置：paper_eval（阅读模型 Llama-3.1-8B-Instruct-Turbo，topN 10，PYTHONHASHSEED=0）；检索器 Subgraph、ToG、HippoRAG2"
         "（HippoRAG、SimpleGraph 未跑）；标准答案为题目自带的原文答案；token F1、EM；ΔF1 相对 original，单位为百分点；"
         "逐题配对 bootstrap（10000 次，种子 %d）95%% 区间；符号检验为逐题变好 / 变差的精确二项检验（双侧）。"
         "EM 翻转题中 EM 判错的一方由 equiv-v1（DeepSeek V4.1 Flash）判定，输入该题的出题段落。" % config.seed(), ""]
    costs = []
    qin, qout = TG._price(PE.READER_ENV)
    jin, jout = TG._price("QCOVER_JUDGE")
    ready = {s: all(done(s, k) for k in KGS) for s in SETS}
    res = {s: {k: G.read_results(out_dir(s, k) / "results.jsonl") for k in KGS} for s in SETS if ready[s]}
    errs = []
    for s in res:
        for kg in KGS:
            sm = json.loads((out_dir(s, kg) / "summary.json").read_text(encoding="utf-8"))
            for rt, e in (sm.get("errors") or {}).items():
                errs.append("%s / %s / %s：%s" % (s, kg, PE.LABEL.get(rt, rt), "，".join("%s %d" % kv for kv in e.items())))
    L += ["检索器出错的题（该检索器在该题上无分数，配对比较时略去）：%s。" % ("；".join(errs) or "无"), ""]
    sig = {}
    for s in res:
        qs = {q["_id"]: q for q in _jsonl(qfile(s))}
        jd = judged(s)
        rows = A.significance_rows(res[s], REFINED, retrievers=RETRIEVERS)
        sig[s] = {(r["retriever"], r["kg"]): r for r in rows}
        base = res[s]["original"]
        n_t = sum(1 for q in qs.values() if q["in_text_1000"])
        L += ["## %s 题集（%d 题%s）" % (s, len(qs), "；其中 text_1000 的 %d 题" % n_t if s == "text_all" else ""), "",
              "| 检索器 | KG | F1 | EM | ΔF1 [95% 区间] | 变好 / 变差 / 不变 | 符号检验 p | EM 正 / 负 | 语义正 / 负 | EM 翻转但语义未变 | 未判定 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for rt in RETRIEVERS:
            f0 = G.flips(base, base, rt)
            L.append("| %s | original | %.2f | %.2f | | | | | | | |" % (PE.LABEL[rt], 100 * f0["f1"], 100 * f0["em"]))
            for kg in REFINED:
                f = G.flips(base, res[s][kg], rt)
                sf = G.semantic_flips(base, res[s][kg], rt, jd)
                r = sig[s][(rt, kg)]
                L.append("| %s | %s | %.2f | %.2f | %s | %d / %d / %d | %.3g | %d / %d | %d / %d | %d | %d |" % (
                    PE.LABEL[rt], kg, 100 * f["f1"], 100 * f["em"], ci(r), r["up"], r["down"], r["same"], r["p_sign"],
                    sf["em_pos"], sf["em_neg"], sf["sem_pos"], sf["sem_neg"], sf["em_flip_sem_same"], sf["unjudged"]))
        L.append("")
        rng = np.random.default_rng(config.seed())
        if s == "text_all":
            mine = {q for q, x in qs.items() if x["in_text_1000"]}
            rest = set(qs) - mine
            L += ["### 子集：text_1000 自己的 %d 题 / 其余 %d 题（未参与 text_1000 refine 的区域）" % (len(mine), len(rest)), "",
                  "| 检索器 | KG | 自己的题：ΔF1 [95% 区间]，变好 / 变差，p | 其余的题：ΔF1 [95% 区间]，变好 / 变差，p |", "|---|---|---|---|"]
            for rt in RETRIEVERS:
                for kg in REFINED:
                    a, b = sub_stats(base, res[s][kg], rt, mine, rng), sub_stats(base, res[s][kg], rt, rest, rng)
                    L.append("| %s | %s | %s，%d / %d，%.3g | %s，%d / %d，%.3g |" % (
                        PE.LABEL[rt], kg, ci(a), a["up"], a["down"], a["p_sign"], ci(b), b["up"], b["down"], b["p_sign"]))
            L.append("")
        # own refine changed the KG or not
        groups = [("text_all", set(qs))] if s == "text_all" else [("passage_1000", set(qs))]
        if s == "text_all":
            groups.append(("text_1000", {q for q, x in qs.items() if x["in_text_1000"]}))
        for kg, scope in groups:
            ch, allq = own_changed(kg)
            yes, no = scope & ch, (scope & allq) - ch
            L += ["### 子集：%s 的 KG，按「该题驱动的 refine 是否改动了 KG」（改动了 %d 题 / 未改动 %d 题）" % (kg, len(yes), len(no)), "",
                  "| 检索器 | 改动了：ΔF1 [95% 区间]，变好 / 变差，p | 未改动：ΔF1 [95% 区间]，变好 / 变差，p |", "|---|---|---|"]
            for rt in RETRIEVERS:
                a, b = sub_stats(base, res[s][kg], rt, yes, rng), sub_stats(base, res[s][kg], rt, no, rng)
                L.append("| %s | %s，%d / %d，%.3g | %s，%d / %d，%.3g |" % (
                    PE.LABEL[rt], ci(a), a["up"], a["down"], a["p_sign"], ci(b), b["up"], b["down"], b["p_sign"]))
            L.append("")
        for kg in KGS:
            t = attempt_totals(out_dir(s, kg) / "attempts.jsonl")
            costs.append(("评测 %s / %s" % (s, kg), t, (t["prompt_tokens"] * qin + t["completion_tokens"] * qout) / 1e6))
        t = attempt_totals(ROOT / ("judge_%s" % s) / "attempts.jsonl")
        costs.append(("语义判定 %s（equiv-v1）" % s, t, (t["prompt_tokens"] * jin + t["completion_tokens"] * jout) / 1e6))
    if len(res) == len(SETS):
        bres = A.bench_results(KGS)
        bsig = {(r["retriever"], r["kg"]): r for r in A.significance_rows(bres, REFINED, retrievers=RETRIEVERS)}
        L += ["## 交叉表：行 = refine 来源，列 = 评测题集；ΔF1 [95% 区间]（相对 original）", "",
              "bench 1000 列取自 `eval_paper_seed0`（同一设置的已有结果）；只对这三个检索器重抽 bootstrap，"
              "区间端点与 text_full 分析报告相差至多约 0.05。", ""]
        for rt in RETRIEVERS:
            L += ["**%s**" % PE.LABEL[rt], "", "| refine 来源 | bench 1000 | text_all 3136 | passage 753 |", "|---|---|---|---|"]
            for kg in ("bench_1000", "text_1000", "text_all", "passage_1000", "ours_all"):
                L.append("| %s | %s | %s | %s |" % (kg, ci(bsig[(rt, kg)]), ci(sig["text_all"][(rt, kg)]),
                                                   ci(sig["passage"][(rt, kg)])))
            L.append("")
    sp = json.loads((ROOT / "splits.json").read_text(encoding="utf-8")) if (ROOT / "splits.json").exists() else None
    if sp:
        L += ["## 2Wiki train / dev 中 supporting_facts 全部落在 6119 段内的题数", "",
              "数据：HF `framolfese/2WikiMultihopQA`（parquet，下载到 `data/external/2wiki_hf/`，不提交；%s）。"
              "「标题」= 该题 supporting_facts 的标题全部是语料标题；「段落」= 另外要求该题 context 中这些标题的段落（句子以空格连接）与语料段落去掉全部空白后相同（HF 副本的标点空格与 bench 文件不同，如 'Beauchamp (before' / 'Beauchamp( before'）。"
              "「与 bench 1000 题共同的 id」用于对照 bench 题取自哪个 split。" % "；".join(
                  "%s sha256 %s…%s" % (k, v[:8], v[-6:]) for k, v in sp["files"].items()), "",
              "| split | 题型 | 题数 | 无 supporting_facts | 标题全部在语料中 | 其中不是 bench 1000 题的 | 段落全部在语料中 |", "|---|---|---|---|---|---|---|"]
        for split in ("train", "validation", "test"):
            tys = sp[split]["types"]
            for ty, v in tys.items():
                L.append("| %s | %s | %d | %d | %d | %d | %d |" % (split, ty, v["n"], v["empty"], v["titles"],
                                                          v["titles_not_bench"], v["paragraphs"]))
            L.append("| %s | 合计 | %d | %d | %d | %d | %d |" % (split, sum(v["n"] for v in tys.values()),
                                                     sum(v["empty"] for v in tys.values()),
                                                     sum(v["titles"] for v in tys.values()),
                                                     sum(v["titles_not_bench"] for v in tys.values()),
                                                     sum(v["paragraphs"] for v in tys.values())))
        L += ["", "与 bench 1000 题共同的 id：%s。validation 中这 1000 题：标题全部在语料中 %d，段落全部在语料中 %d。" % (
            "，".join("%s %d" % (k, sp[k]["bench_ids"]) for k in ("train", "validation", "test")),
            sp["validation"]["bench_titles"], sp["validation"]["bench_paragraphs"]), ""]
    L += ["## 费用", "", "| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"]
    for lab, t, c in costs:
        L.append("| %s | %d | %d | %.4f |" % (lab, t["calls"], t["cached"], c))
    L += ["| 合计 | | | %.4f |" % sum(c for _l, _t, c in costs), "",
          "阅读模型 Llama-3.1-8B-Instruct-Turbo、判定模型 DeepSeek V4.1 Flash，按 .env 价格，只计未命中缓存的调用。第 5 项离线计算。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "status", "report", "questions", "judge", "splits"])
    args = ap.parse_args(argv)
    if args.stage == "status":
        return print(status(write=False))
    {"run": run, "report": report, "questions": questions, "judge": judge, "splits": splits}[args.stage]()


if __name__ == "__main__":
    main()
