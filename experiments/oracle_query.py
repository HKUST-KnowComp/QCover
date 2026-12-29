"""Failure cases worked backwards: would an ideal single-fact question make DeepRefine add the missing fact?

    PYTHONPATH=src:third_party python experiments/oracle_query.py all       # every stage, resumable
    PYTHONPATH=src:third_party python experiments/oracle_query.py report

Pool: the benchmark questions answered wrongly on the original KG (miss_attrib) whose cause
is "KG 缺事实或事实错误" for at least one of Subgraph / ToG / HippoRAG2.
1. recover-v1  do the supporting sentences state every needed fact (recoverable)? Then 100
               recoverable questions, stratified by L3 (all / some / none; seed 2026)
2. gap-v1      category A (an attribute of an entity missing) / B (folded into a composite
               description) / C (right pair, wrong relation) / other; the missing fact, the
               entity it is about, its supporting sentence. The entity's region (the region
               holding its KG node) and whether it is an anchor of that region's main question.
               Review sheet: reports/oracle_query/gap_review.csv
3. oracle-v1   an ideal question: about that entity, answer = that fact, one fact only.
               Each question refined alone by DeepRefine's own refine() (default settings,
               DeepSeek V4.1 Flash) on its own copy of the original KG (not cumulative);
               original_chunk = the passage of the supporting sentence. Triggered = the first
               judgement says unanswerable; every KG-changing write judged by edit-v1; inserts
               dropped because the pair had an edge; a changed KG answers the benchmark
               question again (Subgraph, ToG, HippoRAG2; right = EM 1 or equiv-v1 equivalent)
4. closest     the closest text_all question (shared generation passage first; miss_attrib.Cover)
Report: reports/oracle_query/report.md, examples.csv (30). Numbers only.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import miss_attrib as MA  # noqa: E402
import refine_downstream_paper_eval as PE  # noqa: E402
import text_full as TF  # noqa: E402
import text_full_analysis as A  # noqa: E402
import text_grounded_generate as TG  # noqa: E402

OUT = REPO / "runs" / "refine" / "oracle_query"
REP = config.reports_dir() / "oracle_query"
RT3 = MA.RT3
N_SAMPLE, SHARDS = 100, 3
CATS = ("A", "B", "C", "other")
CAT_LABEL = {"A": "A 中间实体属性缺失", "B": "B 属性被揉进复合描述", "C": "C 同一对实体关系抽错", "other": "其他"}


def _jsonl(p):
    return A._jsonl(p)


def _env():
    return dict(os.environ, PYTHONPATH=os.pathsep.join(str(REPO / p) for p in ("src", "third_party")),
                PYTHONUNBUFFERED="1", PYTHONHASHSEED="0")


def pool():
    """{qid: [retrievers whose cause is KG 缺事实或事实错误]}."""
    res = MA.results()
    jd = MA.judged()
    wrong, _u = MA.wrong_sets(res, jd)
    causes = {(r["rt"], r["qid"]): r for r in _jsonl(MA.OUT / "causes.jsonl")}
    out = {}
    for rt in RT3:
        for q in wrong[rt]:
            if causes[(rt, q)]["cause"] == MA.CAUSES[0]:
                out.setdefault(q, []).append(rt)
    return out


# ---------------------------------------------------------------- parsers
def parse_gap(raw):
    import json_repair
    if raw is None or not str(raw).strip():
        return "empty", None, None
    try:
        d = json_repair.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return "parse_error", None, str(exc)
    if not isinstance(d, dict) or str(d.get("category", "")).strip() not in CATS:
        return "parse_error", None, "bad category"
    mf = d.get("missing_fact")
    if not (isinstance(mf, (list, tuple)) and len(mf) == 3 and all(str(x).strip() for x in mf)):
        return "parse_error", None, "bad missing_fact"
    if not str(d.get("entity", "")).strip():
        return "parse_error", None, "no entity"
    tri = d.get("triple")
    return "ok", dict(category=str(d["category"]).strip(), missing_fact=[str(x).strip() for x in mf],
                      entity=str(d["entity"]).strip(), support=str(d.get("support") or "").strip().strip("[]"),
                      triple=str(tri).strip().strip("[]") if tri else None, reason=str(d.get("reason") or "")), None


def parse_oracle(raw):
    import json_repair
    if raw is None or not str(raw).strip():
        return "empty", None, None
    try:
        d = json_repair.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return "parse_error", None, str(exc)
    if not isinstance(d, dict) or not str(d.get("question", "")).strip() or not str(d.get("answer", "")).strip():
        return "parse_error", None, "no question / answer"
    return "ok", dict(question=str(d["question"]).strip(), answer=str(d["answer"]).strip()), None


def support_index(s, n):
    """"S2" -> 1 (None when absent or out of range)."""
    try:
        i = int(str(s).upper().lstrip("S")) - 1
    except ValueError:
        return None
    return i if 0 <= i < n else None


def find_node(name, index, norm):
    """index {normalised name: node key} -> (key, how): exact, else the longest name containing
    or contained in it (at least 4 characters), else (None, "不在 KG")."""
    n = norm(name)
    if n in index:
        return index[n], "exact"
    best = None
    for k, key in index.items():
        if len(k) >= 4 and (k in n or n in k):
            if best is None or len(k) > len(best[0]):
                best = (k, key)
    return (best[1], "fuzzy") if best else (None, "不在 KG")


# ---------------------------------------------------------------- 1-3 prepare
def prepare():
    from qcover.generate import text_grounded as T
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "items.jsonl").exists():
        return
    bq = {q["_id"]: q for q in MA.bench()}
    cov = json.loads((MA.OUT / "cover.json").read_text(encoding="utf-8"))
    pl = pool()
    cv = MA.Cover()
    client, model, extra, att = TG.judge_client(OUT / "judge")

    def support(q):
        return "\n".join("[S%d] %s: %s" % (k + 1, t, s) for k, (t, s) in enumerate(cov[q]["sents"])) or "(none)"

    def triples(q):
        return "\n".join("[T%d] %s | %s | %s" % (k + 1, cv.name(cv.edge_list[e][0]), cv.kg.edges[cv.edge_list[e]].get("relation", ""),
                                                 cv.name(cv.edge_list[e][1])) for k, e in enumerate(cov[q]["edges"])) or "(none)"
    # 1. recoverable
    rparse = A._json_parser({"recoverable": "bool", "reason": "str"})
    qs = sorted(pl)
    rec = A._pool(lambda q: A.run_prompt(client, model, extra, "recover-v1",
                                         dict(QUESTION=bq[q]["question"], ANSWER=bq[q]["answer"], SUPPORT=support(q)),
                                         "recover|" + q, rparse)[0], qs)
    TF._write_jsonl(OUT / "recover.jsonl", [dict(qid=q, retrievers=pl[q], L3=cov[q]["L3"], verdict=v) for q, v in zip(qs, rec)])
    ok = [dict(qid=q, L3=cov[q]["L3"]) for q, v in zip(qs, rec) if v and v["recoverable"]]
    rng = np.random.default_rng(config.seed())
    sample, alloc = T.stratified(ok, lambda r: r["L3"], N_SAMPLE, rng)
    (OUT / "sample.json").write_text(json.dumps(dict(allocation=alloc, qids=[r["qid"] for r in sample]), indent=1), encoding="utf-8")
    # 2. gap category, entity, region, anchor
    sq = [r["qid"] for r in sample]
    gaps = A._pool(lambda q: A.run_prompt(client, model, extra, "gap-v1",
                                          dict(QUESTION=bq[q]["question"], ANSWER=bq[q]["answer"], SUPPORT=support(q),
                                               TRIPLES=triples(q)), "gap|" + q, parse_gap)[0], sq)
    index = {}
    for n in cv.kg.nodes:
        index.setdefault(cv.norm(cv.name(n)), n)
    regions = _jsonl(T.V2 / "regions.jsonl")
    node_region = {}
    for r in regions:
        for n in r.get("entity_node_ids") or []:
            node_region.setdefault(n, r["region"])
    mains = T.main_questions()
    items = []
    for q, g in zip(sq, gaps):
        c = cov[q]
        it = dict(qid=q, retrievers=pl[q], L3=c["L3"], type=bq[q]["type"], question=bq[q]["question"], answer=bq[q]["answer"],
                  gap=g)
        if g:
            key, how = find_node(g["entity"], index, cv.norm)
            reg = node_region.get(key) if key else None
            anchors = [cv.norm(a) for a in mains.get(reg, {}).get("anchors", [])] if reg is not None else []
            si = support_index(g["support"], len(c["sents"]))
            title = c["sents"][si][0] if si is not None else None
            tids = [t for tt, t in zip(c["titles"], c["tids"]) if t and (title is None or tt == title)] or [t for t in c["tids"] if t]
            it.update(node=key, node_match=how, region=reg, anchor=bool(key and cv.norm(cv.name(key)) in anchors),
                      has_text_question=reg in cv.text_regions if reg is not None else False,
                      sentence=c["sents"][si][1] if si is not None else " ".join(s for _t, s in c["sents"]),
                      chunk=[cv.text[t] for t in tids])
        items.append(it)
    # 3. oracle questions
    orc = A._pool(lambda it: A.run_prompt(client, model, extra, "oracle-v1",
                                          dict(ENTITY=it["gap"]["entity"], FACT=" | ".join(it["gap"]["missing_fact"]),
                                               SENTENCE=it["sentence"]), "oracle|" + it["qid"], parse_oracle)[0]
                  if it["gap"] else None, items)
    for it, o in zip(items, orc):
        it["oracle"] = o
    att.close()
    TF._write_jsonl(OUT / "items.jsonl", items)
    review_sheet(items)


def review_sheet(items):
    import pandas as pd
    from review_sheet import write_blank_sheet
    labels = ["类别是否正确", "缺失事实是否正确", "实体是否正确", "备注"]
    rows = []
    for k, it in enumerate(items):
        g = it["gap"] or {}
        rows.append({"编号": k + 1, "qid": it["qid"], "题型": it["type"], "L3": it["L3"], "问题": it["question"], "标准答案": it["answer"],
                     "类别": CAT_LABEL.get(g.get("category"), "未解析"), "缺失事实": " | ".join(g.get("missing_fact") or []),
                     "实体": g.get("entity"), "KG 节点匹配": it.get("node_match"), "所在区域": it.get("region"),
                     "是否区域锚点": it.get("anchor"), "判定理由": g.get("reason"), "支撑句": it.get("sentence"),
                     "理想题": (it.get("oracle") or {}).get("question"), "理想题答案": (it.get("oracle") or {}).get("answer"),
                     **{c: "" for c in labels}})
    REP.mkdir(parents=True, exist_ok=True)
    write_blank_sheet(pd.DataFrame(rows), REP / "gap_review.csv", labels)


# ---------------------------------------------------------------- refine (own processes)
def refine_shard(k, n):
    import faiss
    import refine_downstream as D
    from qcover.io import data as qdata
    from qcover.refine import export as X
    from qcover.refine import state as S
    from qcover.refine.runner import LoggedEncoder, WriteLog, build_deeprefine, changed_kg, refine_settings
    from qcover.retrievers.encoders import cached_sentence_encoder
    items = [it for it in _jsonl(OUT / "items.jsonl") if it.get("oracle")][k::n]
    data = qdata.load_retrieval_data("2wiki")
    passages = S.passage_info(data["KG"])
    settings = refine_settings()
    enc = LoggedEncoder(cached_sentence_encoder(), OUT / ("embed_attempts_%d.jsonl" % k))
    att = open(OUT / ("llm_attempts_%d.jsonl" % k), "a", encoding="utf-8")
    llm, model, extra = D.make_llm(att, 0, dict(run="oracle_query"))
    for i, it in enumerate(items):
        d = OUT / "runs" / it["qid"]
        if (d / "record.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        src = S.prepare_source(data)
        for key in ("node_faiss_index", "edge_faiss_index", "text_faiss_index"):
            src[key] = faiss.clone_index(data[key])                # an independent copy for every question
        dr = build_deeprefine(src, enc, llm, settings)
        log = WriteLog(dr, enc)
        llm.reset_stats(qid=it["qid"], index=i, run="oracle_query")
        t0 = time.time()
        err, rr = None, None
        with open(d / "deeprefine_stdout.log", "w", encoding="utf-8") as fh, contextlib.redirect_stdout(fh):
            try:
                _a, _d, rr = dr.refine(query=it["oracle"]["question"], original_chunk=it["chunk"])
            except Exception as exc:  # noqa: BLE001 -- recorded
                err = type(exc).__name__ + ": " + str(exc)
        writes = log.take()
        hist = list(getattr(rr, "interaction_history", None) or [])
        rec = dict(qid=it["qid"], error=err, seconds=round(time.time() - t0, 1), judgements=[bool(h.answerable) for h in hist],
                   triggered=bool(hist) and not hist[0].answerable, abduction=bool(rr is not None and rr.error_abduction_reason),
                   actions_raw=getattr(rr, "refinement_action_raw", None), writes=writes,
                   changed=any(changed_kg(w) for w in writes), llm_calls=llm.stats["calls"], llm_cached=llm.stats["cached"],
                   prompt_tokens=llm.stats["prompt_tokens"], completion_tokens=llm.stats["completion_tokens"])
        if rec["changed"]:
            S.save(dr, d / "kg_after", passages, meta=dict(qid=it["qid"]))
            X.export(d / "kg_after", d / "export")
            shutil.rmtree(d / "kg_after")
            (d / "qids.txt").write_text(it["qid"] + "\n", encoding="utf-8")
            cmd = [sys.executable, "-m", "qcover.refine.rag_eval", "--data", str(d / "export"), "--out", str(d / "eval"),
                   "--qids", str(d / "qids.txt"), "--reader-env", PE.READER_ENV, "--retrievers", ",".join(RT3)]
            with open(d / "eval_stdout.log", "w", encoding="utf-8") as fh:
                rec["eval_returncode"] = subprocess.run(cmd, cwd=REPO, env=_env(), stdout=fh, stderr=subprocess.STDOUT).returncode
            shutil.rmtree(d / "export")
        (d / "record.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        print("done", it["qid"], rec["triggered"], rec["changed"], flush=True)
        del dr, src
    att.close()


def refine_all():
    ps = [subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "refine_shard", "--shard", str(k), "--of", str(SHARDS)],
                           cwd=REPO, env=_env(), stdout=open(OUT / ("shard_%d.log" % k), "a", encoding="utf-8"),
                           stderr=subprocess.STDOUT) for k in range(SHARDS)]
    for p in ps:
        p.wait()


# ---------------------------------------------------------------- judgements
def records():
    out = {}
    for it in _jsonl(OUT / "items.jsonl"):
        p = OUT / "runs" / it["qid"] / "record.json"
        if p.exists():
            out[it["qid"]] = json.loads(p.read_text(encoding="utf-8"))
    return out


def reanswers(qid):
    from qcover.refine import guard_eval as G
    p = OUT / "runs" / qid / "eval" / "results.jsonl"
    return G.read_results(p).get(qid) if p.exists() else None


def judge():
    from qcover.io import data as qdata
    from qcover.refine import edit_judge as E
    from qcover.refine.runner import changed_kg
    items = {it["qid"]: it for it in _jsonl(OUT / "items.jsonl")}
    recs = records()
    kg0 = qdata.load_retrieval_data("2wiki")["KG"]
    client, model, extra, att = TG.judge_client(OUT / "edit_judge")
    todo = [dict(key="%s|%d" % (q, j), qid=q, j=j, question=items[q]["oracle"]["question"], edit=E.describe_edit(w, kg0),
                 passages=items[q]["chunk"]) for q, r in recs.items() for j, w in enumerate(r["writes"]) if changed_kg(w)]
    vs = A._pool(lambda it: E.judge_edit(client, model, extra, it), todo)
    att.close()
    TF._write_jsonl(OUT / "edit_judge.jsonl", [dict({k: v for k, v in it.items() if k != "passages"}, **v) for it, v in zip(todo, vs)])
    # equivalence of the re-answers that are not EM-right
    bq = {q["_id"]: q for q in MA.bench()}
    eq = {}
    for q in recs:
        row = reanswers(q)
        for rt in RT3:
            if row and row.get(rt + "_em") == 0:
                cand = MA.answer(row, rt)
                s = bq[q]
                eq.setdefault((q, cand), dict(key="%s|%s" % (q, cand), qid=q, question=s["question"], reference=s["answer"],
                                              candidate=cand, passages=[(t, "%s: %s" % (t, " ".join(ss))) for t, ss in s["context"]]))
    TF.judge_items(eq, OUT / "equiv")


# ---------------------------------------------------------------- report
def wrote_fact(writes, entity, answer, norm):
    """An added write whose endpoints name the entity and the answer (normalised, either containing the other)."""
    e, a = norm(entity), norm(answer)
    fit = lambda x, y: bool(x) and bool(y) and (x in y or y in x)  # noqa: E731
    for w in writes:
        if w["op"] == "insert_edge" and w.get("outcome") == "added":
            s, r, o = (norm(x) for x in w["args"])
            if (fit(e, s) and (fit(a, o) or fit(a, r))) or (fit(e, o) and fit(a, s)):
                return True
    return False


def report():
    from qcover.generate.checks import norm
    from qcover.refine.rag_eval import attempt_totals
    from qcover.refine.runner import changed_kg
    items = _jsonl(OUT / "items.jsonl")
    recs = records()
    rec_all = _jsonl(OUT / "recover.jsonl")
    sample = json.loads((OUT / "sample.json").read_text(encoding="utf-8"))
    ej = {}
    for r in _jsonl(OUT / "edit_judge.jsonl") if (OUT / "edit_judge.jsonl").exists() else []:
        ej.setdefault(r["qid"], []).append(r)
    eqp = OUT / "equiv" / "judgments.jsonl"
    jd = {(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(eqp)} if eqp.exists() else {}
    cov = json.loads((MA.OUT / "cover.json").read_text(encoding="utf-8"))
    bq = {q["_id"]: q for q in MA.bench()}
    cv = MA.Cover()
    L = ["# 失败案例倒推：理想题能否让 DeepRefine 补上缺失事实", "",
         "代码：`experiments/oracle_query.py`；结果在 `runs/refine/oracle_query/`（git 忽略）。只列数字，不作结论。", "",
         "## 1. 抽样", "",
         "池：original KG 上 Subgraph / ToG / HippoRAG2 任一答错且该检索器的答错原因为「KG 缺事实或事实错误」的题（miss_attrib）的并集。"
         "recover-v1 判支撑句是否明确写出所需事实；在可恢复的题中按 L3 分层抽 %d 道（比例分配，种子 %d）。" % (N_SAMPLE, config.seed()), "",
         "| 项 | 全部 | 部分 | 没有 | 合计 |", "|---|---|---|---|---|"]
    by = lambda rows, f: Counter(r["L3"] for r in rows if f(r))  # noqa: E731
    for lab, f in (("池", lambda r: True), ("可恢复", lambda r: r["verdict"] and r["verdict"]["recoverable"]),
                   ("不可恢复", lambda r: r["verdict"] and not r["verdict"]["recoverable"]), ("未解析", lambda r: not r["verdict"])):
        c = by(rec_all, f)
        L.append("| %s | %s | %d |" % (lab, " | ".join(str(c[x]) for x in MA.LEVELS), sum(c.values())))
    L.append("| 抽样 | %s | %d |" % (" | ".join(str(sample["allocation"].get(x, 0)) for x in MA.LEVELS), len(sample["qids"])))
    L.append("")
    # 2. categories
    cat = lambda it: (it["gap"] or {}).get("category", "未解析")  # noqa: E731
    L += ["## 2. 归类（gap-v1）", "", "实体所在区域 = 实体的 KG 节点所在的区域；锚点 = 该区域主问题的锚点。人工核对表：`reports/oracle_query/gap_review.csv`。", "",
          "| 类别 | 题数 | 实体在 KG（精确 / 模糊 / 不在） | 有所在区域 | 区域有 text_all 题 | 实体是区域锚点 |", "|---|---|---|---|---|---|"]
    for c in CATS + ("未解析",):
        rs = [it for it in items if cat(it) == c]
        if not rs:
            continue
        m = Counter(it.get("node_match") for it in rs)
        L.append("| %s | %d | %d / %d / %d | %d | %d | %d |" % (
            CAT_LABEL.get(c, c), len(rs), m["exact"], m["fuzzy"], m["不在 KG"], sum(1 for it in rs if it.get("region") is not None),
            sum(1 for it in rs if it.get("has_text_question")), sum(1 for it in rs if it.get("anchor"))))
    L.append("")
    # 3. oracle refine
    L += ["## 3. 理想题单独 refine（每题一个 original KG 副本，DeepRefine 原版 refine()，默认设置）", "",
          "触发 = 第一步判为答不出；正确改动 = 至少一条改动 KG 的写入被 edit-v1 判为 correct；写入缺失事实 = 有一条新增边的端点分别对应该实体与理想题答案"
          "（归一化后包含关系）；因边已存在被丢弃 = 至少一条 insert 结果为 noop_existing_edge。重答：改动了 KG 的题在新 KG 上重答该 bench 题；"
          "变对 = EM 为 1 或 equiv-v1 判等价；分母为该检索器原本答错的题。", "",
          "| 类别 | 题数 | 触发 | 改动了 KG | 正确改动 | 写入缺失事实 | 有插入因边已存在被丢弃 | Subgraph 变对 | ToG 变对 | HippoRAG2 变对 | 任一检索器变对 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]

    def fixed(q, rt):
        row = reanswers(q)
        if not row or row.get(rt + "_em") is None:
            return False
        return row[rt + "_em"] == 1 or bool(jd.get((q, MA.answer(row, rt))))
    rows_all = []
    for c in CATS + ("全部",):
        rs = [it for it in items if it.get("oracle") and (c == "全部" or cat(it) == c) and it["qid"] in recs]
        if not rs:
            continue
        rr = [recs[it["qid"]] for it in rs]
        cells = []
        for rt in RT3:
            ws = [it for it in rs if rt in it["retrievers"]]
            cells.append("%d / %d" % (sum(fixed(it["qid"], rt) for it in ws), len(ws)))
        L.append("| %s | %d | %d | %d | %d | %d | %d | %s | %d |" % (
            CAT_LABEL.get(c, c), len(rs), sum(r["triggered"] for r in rr), sum(r["changed"] for r in rr),
            sum(1 for it in rs if any(v["verdict"] == "correct" for v in ej.get(it["qid"], []))),
            sum(1 for it in rs if wrote_fact(recs[it["qid"]]["writes"], it["gap"]["entity"], it["oracle"]["answer"], norm)),
            sum(1 for r in rr if any(w["op"] == "insert_edge" and w.get("outcome") == "noop_existing_edge" for w in r["writes"])),
            " | ".join(cells), sum(1 for it in rs if any(fixed(it["qid"], rt) for rt in it["retrievers"]))))
        if c == "全部":
            rows_all = rs
    L.append("")
    ops = Counter("%s:%s" % (w["op"], w.get("outcome")) for r in recs.values() for w in r["writes"])
    verd = Counter(v["verdict"] for vs in ej.values() for v in vs)
    L += ["写入结果合计：%s；edit-v1：%s；refine 出错 %d 题；未生成理想题 %d 题。" % (
        "，".join("%s %d" % kv for kv in sorted(ops.items())), "，".join("%s %d" % kv for kv in sorted(verd.items(), key=str)),
        sum(1 for r in recs.values() if r["error"]), sum(1 for it in items if not it.get("oracle"))), ""]
    # 4. closest text_all question
    L += ["## 4. 对照：最接近的 text_all 题", "",
          "最接近：先取共享出题段落的题（支撑句被其依据句覆盖最多者），否则共享区域，否则词重合最高（miss_attrib.Cover.closest）。"
          "「问到该实体」= 该题问题或答案含该实体名；「答案是缺失事实」= 该题答案与理想题答案归一化后互相包含。", "",
          "| 类别 | 题数 | 共享出题段落 / 共享区域 / 词重合 | 问到该实体 | 答案是缺失事实 |", "|---|---|---|---|---|"]
    closest = {}
    for it in items:
        if it.get("gap"):
            near, how = cv.closest(bq[it["qid"]], cov[it["qid"]])
            closest[it["qid"]] = (near, how)
    for c in CATS + ("全部",):
        rs = [it for it in items if it.get("gap") and (c == "全部" or cat(it) == c)]
        if not rs:
            continue
        how = Counter(closest[it["qid"]][1] for it in rs)
        e_hit = sum(1 for it in rs if norm(it["gap"]["entity"]) in norm(cv.tq[closest[it["qid"]][0]]["query"] + " " +
                                                                        cv.tq[closest[it["qid"]][0]]["answer"]))
        a_hit = 0
        for it in rs:
            a, b = norm(cv.tq[closest[it["qid"]][0]]["answer"]), norm((it.get("oracle") or {}).get("answer", ""))
            a_hit += bool(a and b and (a in b or b in a))
        L.append("| %s | %d | %d / %d / %d | %d | %d |" % (CAT_LABEL.get(c, c), len(rs), how["共享出题段落"], how["共享区域"],
                                                       how["词重合最高"], e_hit, a_hit))
    L.append("")
    # examples
    rng = np.random.default_rng(config.seed())
    pick = sorted(rng.choice(len(rows_all), size=min(30, len(rows_all)), replace=False)) if rows_all else []
    ex = []
    for i in pick:
        it = rows_all[i]
        r = recs[it["qid"]]
        near, how = closest.get(it["qid"], (None, None))
        row = reanswers(it["qid"]) or {}
        ex.append({"qid": it["qid"], "原答错的检索器": "、".join(PE.LABEL[rt] for rt in it["retrievers"]), "L3": it["L3"],
                   "问题": it["question"], "标准答案": it["answer"], "类别": CAT_LABEL[it["gap"]["category"]],
                   "缺失事实": " | ".join(it["gap"]["missing_fact"]), "实体": it["gap"]["entity"], "区域": it.get("region"),
                   "是否锚点": it.get("anchor"), "理想题": it["oracle"]["question"], "理想题答案": it["oracle"]["answer"],
                   "触发": r["triggered"], "改动": "\n".join("[%s:%s] %s" % (w["op"], w.get("outcome"), " | ".join(w["args"]))
                                                         for w in r["writes"]),
                   "edit-v1": "；".join("%s（%s）" % (v["verdict"], v["edit"]) for v in ej.get(it["qid"], [])),
                   "重答": "；".join("%s %s%s" % (PE.LABEL[rt], MA.answer(row, rt), "（变对）" if fixed(it["qid"], rt) else "")
                                    for rt in RT3) if row else "未重答（KG 未改动）",
                   "最接近的 text_all 题": "%s（%s）：%s —— %s" % (near, how, cv.tq[near]["query"], cv.tq[near]["answer"]) if near else ""})
    import pandas as pd
    REP.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ex).to_csv(REP / "examples.csv", index=False, encoding="utf-8-sig")
    L += ["例子：`reports/oracle_query/examples.csv`（%d 题，从已 refine 的题中随机抽取，种子 %d）。" % (len(ex), config.seed()), ""]
    # cost
    rin, rout = TG._price("QCOVER_REFINE")
    jin, jout = TG._price("QCOVER_JUDGE")
    qin, qout = TG._price(PE.READER_ENV)
    L += ["## 费用", "", "| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"]
    tot = 0.0
    parts = [("recover-v1 / gap-v1 / oracle-v1", [OUT / "judge" / "attempts.jsonl"], jin, jout),
             ("DeepRefine refine（理想题）", [OUT / ("llm_attempts_%d.jsonl" % k) for k in range(SHARDS)], rin, rout),
             ("重答（阅读模型）", [OUT / "runs" / q / "eval" / "attempts.jsonl" for q in recs], qin, qout),
             ("edit-v1", [OUT / "edit_judge" / "attempts.jsonl"], jin, jout), ("equiv-v1", [OUT / "equiv" / "attempts.jsonl"], jin, jout)]
    for lab, paths, a, b in parts:
        t = Counter()
        for p in paths:
            t.update(attempt_totals(p))
        c = (t["prompt_tokens"] * a + t["completion_tokens"] * b) / 1e6
        tot += c
        L.append("| %s | %d | %d | %.4f |" % (lab, t["calls"], t["cached"], c))
    L += ["| 合计 | | | %.4f |" % tot, "", "DeepSeek V4.1 Flash（判定、refine，关闭思考），阅读模型 Llama-3.1-8B-Instruct-Turbo；按 .env 价格，只计未命中缓存的调用。", ""]
    (REP / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "prepare", "refine_shard", "refine", "judge", "report"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=SHARDS)
    args = ap.parse_args(argv)
    if args.stage == "refine_shard":
        return refine_shard(args.shard, args.of)
    if args.stage == "all":
        prepare()
        refine_all()
        judge()
        return report()
    {"prepare": prepare, "refine": refine_all, "judge": judge, "report": report}[args.stage]()


if __name__ == "__main__":
    main()
