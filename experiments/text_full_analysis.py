"""Follow-up analyses of text_full (no new refine).

    PYTHONPATH=src:third_party python experiments/text_full_analysis.py all      # every stage, then the report
    PYTHONPATH=src:third_party python experiments/text_full_analysis.py <stage>  # significance exposure flips
                                                                                  # missing noop edits report
  significance  per KG x retriever of the benchmark evaluation (eval_paper_seed0): paired bootstrap
                (10000 resamples of the questions, seed 2026) of the mean F1 change, 95% interval;
                exact two-sided sign test on the questions that got better / worse. HippoRAG only on
                the questions every KG scored
  exposure      a question is exposed to a KG's refine when an endpoint of a changed edge (added /
                removed / relation changed) is an entity of the question: an endpoint of a triple
                extracted from one of its gold paragraphs, or of a triple / passage the original
                KG's retrievers returned for it
  flips         guard negative flips (after the equivalence judgement) of text_all and text_1000:
                region edits around the question, the flip-v1 judge (reference and refined answer
                against the region's passages), a class
  missing       the regions without a text question: the anchor check again, relaxed (the anchor or
                the title of a passage of the anchor's triples, OQ-1 fuzzy); still failing -> the
                region's KG main question; text_all_full (3726 questions, source marked)
  noop          every ineffective insert (the pair already had an edge) of text_1000, text_all and
                bench_1000: the noop-v1 judge (a new relation? stated in the passages?)
  edits         edit-v1 on 50 edits of bench_1000 and of ours_all, next to the text groups'
Reports: reports/text_full/analysis.md. Numbers only.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import refine_downstream_paper_eval as PE  # noqa: E402
import text_full as TF  # noqa: E402
import text_grounded_generate as TG  # noqa: E402
from qcover.generate import text_grounded as T  # noqa: E402
from qcover.generate.checks import norm, question_mentions_anchor, answer_matches  # noqa: E402

OUT = TF.RUN / "analysis"
REP = TF.REP
KGS = [k for k in TF.BENCH_KGS if k != "original"]
GUARD_RT = ("SubgraphRetriever", "HippoRAG2Retriever")


def changes_dir(kg):
    return TF.REFINE_ROOT / kg if kg in TF.SETS else TF.DOWN / kg


def _jsonl(p):
    return T._jsonl(p)


def _dump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def _load(name):
    p = OUT / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ---------------------------------------------------------------- a JSON judge on a prompt
def _tri(v):
    if isinstance(v, bool):
        return v
    return "unknown" if str(v).strip().lower() == "unknown" else None


def run_prompt(client, model, extra, version, fmt, key, parse, max_tokens=300, retries=2):
    from qcover.generate.llm import chat_request
    from qcover.generate.prompts import load_prompt
    p = load_prompt(version)
    msgs = [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"].format(**fmt)}]
    body = chat_request(model, msgs, 0.0, max_tokens, extra_body=extra or None)
    res, draw = None, 0
    for call in range(retries + 1):
        res = client.complete(body, {"phase": version, "key": key, "call": call}, draw=draw, parse=parse)
        if res["status"] != "ok" or res["parse_status"] == "ok":
            break
        draw += 1
    ok = res["status"] == "ok" and res.get("parse_status") == "ok"
    return (res["parsed"] if ok else None), res.get("text")


def _json_parser(fields):
    import json_repair

    def parse(raw):
        if raw is None or not str(raw).strip():
            return "empty", None, None
        try:
            d = json_repair.loads(raw)
        except Exception as exc:  # noqa: BLE001
            return "parse_error", None, str(exc)
        if not isinstance(d, dict):
            return "parse_error", None, "not an object"
        out = {}
        for f, kind in fields.items():
            v = d.get(f)
            v = _tri(v) if kind == "tri" else (v if isinstance(v, bool) else None) if kind == "bool" else str(v or "")
            if v is None:
                return "parse_error", None, "bad %s" % f
            out[f] = v
        return "ok", out, None
    return parse


def _passages_block(texts):
    return "\n\n".join("[P%d] %s" % (k + 1, t) for k, t in enumerate(texts)) or "(none)"


def _pool(fn, items, workers=8):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))


# ---------------------------------------------------------------- 1. significance
def binom_two_sided(k, n):
    """Exact two-sided sign-test p value for k successes out of n at p = 0.5."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bench_results(kgs):
    from qcover.refine import guard_eval as G
    return {k: G.read_results(TF.EVS / k / "results.jsonl") for k in kgs}


def significance():
    _dump("significance.json", significance_rows(bench_results(TF.BENCH_KGS), KGS))


def paired_stats(d, rng):
    """d: per-question differences -> mean, 95% bootstrap interval (10000 resamples),
    better / worse / same counts, sign-test p."""
    d = np.asarray(d, dtype=float)
    if not len(d):
        return dict(n=0, mean=None, lo=None, hi=None, up=0, down=0, same=0, p_sign=1.0)
    boot = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
    up, down = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    return dict(n=len(d), mean=float(d.mean()), lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)),
                up=up, down=down, same=len(d) - up - down, p_sign=binom_two_sided(up, up + down))


def significance_rows(res, kgs, base_key="original", retrievers=None):
    """res {kg: bench results}; HippoRAG on the questions every KG of `res` scored."""
    base = res[base_key]
    retrievers = retrievers or PE.RETRIEVERS
    all_scored = {rt: [i for i in base if all(res[k].get(i, {}).get(rt + "_f1") is not None for k in res)]
                  for rt in retrievers}
    rng = np.random.default_rng(config.seed())
    out = []
    for rt in retrievers:
        for k in kgs:
            ids = all_scored[rt] if rt == "HippoRAGRetriever" else \
                [i for i in base if base[i].get(rt + "_f1") is not None and res[k].get(i, {}).get(rt + "_f1") is not None]
            s = paired_stats([(res[k][i][rt + "_f1"] - base[i][rt + "_f1"]) * 100 for i in ids], rng)
            out.append(dict(s, retriever=rt, kg=k))
    return out


# ---------------------------------------------------------------- 2. exposure
def question_entities(data, sources, bench, results):
    """{qid: (gold, context)} sets of normalised entity names: endpoints of the triples
    extracted from the question's gold paragraphs; endpoints of the triples the
    original KG's retrievers returned for it, and of the triples of the passages
    they returned."""
    kg, edge_list = data["KG"], data["edge_list"]
    name = lambda n: kg.nodes[n].get("id", n)  # noqa: E731
    by_passage = defaultdict(list)
    for e, srcs in enumerate(sources.sources):
        for t in srcs:
            by_passage[t].append(e)
    tid = {}
    for k, v in data["text_dict"].items():
        tid.setdefault(v, k)
    by_string = {}
    for u, v in edge_list:
        s, r, o = name(u), kg.edges[u, v].get("relation", ""), name(v)
        by_string["(%s, %s, %s)" % (s, r, o)] = (s, o)
        by_string["%s  %s  %s" % (s, r, o)] = (s, o)

    def of_passage(p):
        return {norm(name(x)) for e in by_passage.get(p, []) for x in edge_list[e]}
    out = {}
    for q in bench:
        ctx = {t: ss for t, ss in q["context"]}
        gold = set()
        for title in {t for t, _i in q["supporting_facts"]}:
            gold |= of_passage(tid.get("%s: %s" % (title, " ".join(ctx.get(title, [])))))
        got = set()
        r = results.get(q["_id"], {})
        for rt in PE.RETRIEVERS:
            for line in r.get(rt + "_passages") or []:
                if line in by_string:
                    got |= {norm(x) for x in by_string[line]}
                elif line in tid:
                    got |= of_passage(tid[line])
        out[q["_id"]] = (gold, got)
    return out


EXPOSURE_RULES = ("any_gold_or_context", "any_gold", "both_gold")


def exposed_questions(ents, changed_pairs):
    """{rule: set of qids}; changed_pairs: normalised (head, tail) of the changed edges."""
    names = {x for pr in changed_pairs for x in pr}
    out = {r: set() for r in EXPOSURE_RULES}
    for q, (gold, got) in ents.items():
        if names & (gold | got):
            out["any_gold_or_context"].add(q)
        if names & gold:
            out["any_gold"].add(q)
        if any(h in gold and t in gold for h, t in changed_pairs):
            out["both_gold"].add(q)
    return out


def exposure():
    _dump("exposure.json", exposure_rows(bench_results(TF.BENCH_KGS), {k: changes_dir(k) for k in KGS}))


def exposure_rows(res, change_dirs, base_key="original"):
    """res {kg: bench results}; change_dirs {kg: run dir holding changes/}."""
    from qcover.io import data as qdata
    from qcover.refine import guard_eval as G
    from qcover.refine.passages import TripleSources
    data = qdata.load_retrieval_data("2wiki")
    sources = TripleSources(data)
    bench = json.load(open(config.data_root() / "benchmarks" / "2wikimultihopqa.json", encoding="utf-8"))
    ents = question_entities(data, sources, bench, res[base_key])
    base = res[base_key]
    out = {}
    for k, cdir in change_dirs.items():
        ch = G.load_changes(cdir)
        pairs = {(norm(c["head"]), norm(c["tail"])) for key in ("added_edges", "removed_edges", "relation_changed")
                 for c in ch[key]}
        row = dict(n=len(ents), changed_edges=len(pairs), rules={})
        for rule, ex in exposed_questions(ents, pairs).items():
            rr = dict(exposed=len(ex), retrievers={})
            for rt in PE.RETRIEVERS:
                def delta(ids):
                    ids = [i for i in ids if base.get(i, {}).get(rt + "_f1") is not None
                           and res[k].get(i, {}).get(rt + "_f1") is not None]
                    d = [res[k][i][rt + "_f1"] - base[i][rt + "_f1"] for i in ids]
                    return dict(n=len(ids), df1=100 * float(np.mean(d)) if d else None,
                                up=int(sum(x > 1e-9 for x in d)), down=int(sum(x < -1e-9 for x in d)))
                rr["retrievers"][rt] = dict(exposed=delta(ex), not_exposed=delta(set(ents) - ex))
            row["rules"][rule] = rr
        out[k] = row
    return out


# ---------------------------------------------------------------- 3. guard negative flips
FLIP_SETS = ("text_all", "text_1000")


GUARD_JUDGMENTS = [TF.GUARD / "semantic" / "judgments.jsonl", TF.RUN / "guard_judge" / "judgments.jsonl",
                   REPO / "runs" / "text_grounded" / "all" / "guard_judge" / "judgments.jsonl"]


def guard_judged(paths=None):
    judged = {}
    for p in paths or GUARD_JUDGMENTS:
        if p.exists():
            judged.update({(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(p) if r["equivalent"] is not None})
    return judged


def flips():
    _dump("flips.json", attribute_flips([(n, TF.GUARD / ("s1_tf_" + n), TF.REFINE_ROOT / n) for n in FLIP_SETS],
                                        guard_judged(), OUT / "flip_judge"))


def attribute_flips(groups, judged, judge_dir):
    """groups [(label, guard results dir, run dir holding changes/)] -> one row per
    semantic negative flip (EM flip not judged equivalent) with the flip-v1
    verdicts and a class."""
    from qcover.io import data as qdata
    from qcover.refine import guard_eval as G
    from qcover.refine.passages import TripleSources
    data = qdata.load_retrieval_data("2wiki")
    sources = TripleSources(data)
    edge_list = data["edge_list"]
    qs = {q["_id"]: q for q in _jsonl(TF.GUARD_Q)}
    regions = {r["region"]: r for r in _jsonl(T.V2 / "regions.jsonl")}
    base = G.read_results(TF.GUARD / "s1_original" / "results.jsonl")
    client, model, extra, att = TG.judge_client(judge_dir)
    parse = _json_parser({"reference_correct": "tri", "candidate_correct": "tri", "reason": "str"})
    rows = []
    for name, gdir, cdir in groups:
        rows_ = G.read_results(gdir / "results.jsonl")
        ch = G.load_changes(cdir)
        for rt in GUARD_RT:
            f = G.flips(base, rows_, rt)
            for q in f["neg_ids"]:
                cand = str(rows_[q].get(rt + "short_answer", "")).strip()
                if judged.get((q, cand)):                  # judged equivalent: not a semantic flip
                    continue
                reg = regions[qs[q]["region"]]
                tri = reg["triples"] + reg["hub_triples"]
                rc = G.region_changes([tuple(edge_list[t["edge_list_idx"]]) for t in tri], ch)
                rows.append(dict(set=name, retriever=rt, qid=q, question=qs[q]["question"], reference=qs[q]["answer"],
                                 original_answer=str(base[q].get(rt + "short_answer", "")).strip(), candidate=cand,
                                 region=qs[q]["region"], region_changed=bool(rc),
                                 changes_in_region=sum(1 for c in rc if c["in_region"]), changes_touching=len(rc),
                                 changes=["[%s%s] %s | %s | %s" % (c["kind"], "" if c["in_region"] else ", outside",
                                                                   c["head"], c["relation"], c["tail"]) for c in rc][:6],
                                 passages=[t for _f, t in sources.passages_for_edges([t["edge_list_idx"] for t in tri])]))

    def one(r):
        parsed, raw = run_prompt(client, model, extra, "flip-v1",
                                 dict(QUESTION=r["question"], REFERENCE=r["reference"],
                                      CANDIDATE=r["candidate"] or "(empty)", PASSAGES=_passages_block(r["passages"])),
                                 "%s|%s|%s" % (r["set"], r["qid"], r["candidate"]), parse)
        return parsed
    verdicts = _pool(one, rows)
    att.close()
    for r, v in zip(rows, verdicts):
        r.pop("passages")
        r.update(v or dict(reference_correct=None, candidate_correct=None, reason=None))
        if not r["region_changed"]:
            r["class"] = "无相关改动的扰动"
        elif r["candidate_correct"] is True:
            r["class"] = "标准答案过时（refine 改对了）"
        elif r["candidate_correct"] is False:
            r["class"] = "refine 改坏了"
        else:
            r["class"] = "无法判断"
    return rows


# ---------------------------------------------------------------- 4. missing regions
def missing():
    from qcover.io import data as qdata
    from qcover.refine.passages import TripleSources
    data = qdata.load_retrieval_data("2wiki")
    sources = TripleSources(data)
    regions = {r["region"]: r for r in _jsonl(T.V2 / "regions.jsonl")}
    mains = T.main_questions()
    final = {r["region"]: r for r in _jsonl(TF.RUN / "final.jsonl")}
    miss = [m["key"] for m in _jsonl(TF.RUN / "missing.jsonl")]
    gens = {s: {r["region"]: r for r in _jsonl(TF.RUN / ("generations_s%d.jsonl" % s))} for s in TF.SAMPLES}
    fuzz_min = config.default()["generate"]["anchor_fuzz_min"]
    rows, reasons = [], Counter()
    for k in sorted(mains):
        if k in final:
            rows.append(dict(region=k, source="text", question=final[k]["question"], answer=final[k]["answer"],
                             sample_idx=final[k]["sample_idx"]))
            continue
        anchor = mains[k]["anchors"][0]
        titles = [T.title(t) for _f, t in T.anchor_passages(regions[k], anchor, sources)]
        names = [anchor] + [t for t in titles if norm(t) != norm(anchor)]
        picked = None
        for s in TF.SAMPLES:
            r = gens[s].get(k)
            if not r or r["status"] != "ok":
                continue
            q = r.get("question") or ""
            named = any(question_mentions_anchor(nm, q, fuzz_min=fuzz_min)["status"] != "missing" for nm in names)
            is_answer = any(answer_matches(r.get("answer"), nm, fuzz_min) for nm in names)
            anchor_ok = named or is_answer
            others = all(r.get(c) for c in ("check_format", "check_banned", "check_evidence", "check_answer",
                                            "check_not_joined"))
            if anchor_ok and others:
                picked = dict(region=k, source="text_relaxed_anchor", question=q, answer=r.get("answer"), sample_idx=s,
                              anchor=anchor, named_by=[nm for nm in names if question_mentions_anchor(
                                  nm, q, fuzz_min=fuzz_min)["status"] != "missing"])
                break
        if picked is None:
            r0 = gens[0].get(k) or {}
            for c, lab in (("check_anchor_v2", "锚点"), ("check_answer", "答案不在依据"), ("check_not_joined", "拼接"),
                           ("check_banned", "禁用词"), ("check_evidence", "依据不在原文"), ("check_format", "格式")):
                if not r0.get(c):
                    reasons[lab] += 1
            picked = dict(region=k, source="kg", question=mains[k]["question"], answer=mains[k]["answer"],
                          qid=mains[k]["qid"])
        rows.append(picked)
    TF._write_jsonl(TF.RUN / "queries_text_all_full.jsonl", rows)
    _dump("missing.json", dict(n=len(rows), sources=dict(Counter(r["source"] for r in rows)), missing=len(miss),
                               kg_fallback_reasons_sample0=dict(reasons.most_common()),
                               relaxed_examples=[r for r in rows if r["source"] == "text_relaxed_anchor"][:5]))


# ---------------------------------------------------------------- 5. ineffective inserts
NOOP_SETS = ("text_1000", "text_all", "bench_1000")


def chunk_texts(chunk):
    out = []
    for c in chunk or []:
        if isinstance(c, (list, tuple)) and len(c) == 2 and isinstance(c[1], list):
            out.append("%s: %s" % (c[0], " ".join(c[1])))
        else:
            out.append(str(c))
    return out


def queries_of(name):
    p = TF.RUN / ("queries_%s.jsonl" % name) if name in TF.SETS else TF.DOWN / "queries" / ("%s.jsonl" % name)
    return {q["qid"]: q for q in _jsonl(p)}


def noop():
    client, model, extra, att = TG.judge_client(OUT / "noop_judge")
    parse = _json_parser({"new_relation": "bool", "supported": "tri", "reason": "str"})
    out = {}
    for name in NOOP_SETS:
        qd = queries_of(name)
        recs = _jsonl(changes_dir(name) / "queries.jsonl")
        items = [dict(qid=r["qid"], question=r["query"], args=w["args"], existing=w.get("existing_relation"),
                      passages=chunk_texts(qd.get(r["qid"], {}).get("original_chunk")))
                 for r in recs for w in r["writes"] if w.get("outcome") == "noop_existing_edge"]

        def one(it):
            a = it["args"]
            parsed, _raw = run_prompt(client, model, extra, "noop-v1",
                                      dict(QUESTION=it["question"], EXISTING="(%s, %s, %s)" % (a[0], it["existing"], a[-1]),
                                           PROPOSED="(%s, %s, %s)" % (a[0], a[1], a[-1]),
                                           PASSAGES=_passages_block(it["passages"])),
                                      "%s|%s|%s" % (name, it["qid"], "|".join(a)), parse)
            return parsed
        vs = _pool(one, items)
        rows = [dict({k: v for k, v in it.items() if k != "passages"}, **(v or {})) for it, v in zip(items, vs)]
        out[name] = rows
    att.close()
    _dump("noop.json", out)


# ---------------------------------------------------------------- 6. edit precision, aligned
EDIT_EXTRA = ("bench_1000", "ours_all")


def edits():
    import pickle
    import pandas as pd
    from qcover.refine import edit_judge as E
    from review_sheet import write_blank_sheet
    out = OUT / "edit_judge"
    client, model, extra, att = TG.judge_client(out)
    for name in EDIT_EXTRA:
        qd = queries_of(name)
        recs = _jsonl(TF.DOWN / name / "queries.jsonl")
        with open(TF.DOWN / name / "kg_before" / "kg.pkl", "rb") as fh:
            kg0 = pickle.load(fh)
        picked, n_cand = E.sample_edits(recs, 50, config.seed())
        items = [dict(key="%s|%s|%d" % (name, r["qid"], j), qid=r["qid"], question=r["query"], op=w["op"], args=w["args"],
                      edit=E.describe_edit(w, kg0), passages=chunk_texts(qd.get(r["qid"], {}).get("original_chunk")))
                 for r, j, w in picked]
        vs = _pool(lambda it: E.judge_edit(client, model, extra, it), items)
        rows = [dict({k: v for k, v in it.items() if k != "passages"}, **v) for it, v in zip(items, vs)]
        TF._write_jsonl(out / ("%s.jsonl" % name), [dict(group=name, candidates=n_cand)] + rows)
        sheet = [{"编号": "%s-%03d" % (name, k + 1), "组": name, "qid": it["qid"], "query": it["question"], "操作": it["op"],
                  "修改": it["edit"], "refine 时的原文": "\n\n".join(it["passages"]), **{c: "" for c in TG.EDIT_LABELS}}
                 for k, it in enumerate(items)]
        write_blank_sheet(pd.DataFrame(sheet), REP / ("edit_review_%s.csv" % name), TG.EDIT_LABELS)
    att.close()


# ---------------------------------------------------------------- report
def report():
    from qcover.refine import edit_judge as E
    from qcover.refine.rag_eval import attempt_totals
    L = ["# text_full 后续分析", "",
         "代码：`experiments/text_full_analysis.py`；结果在 `runs/text_grounded/full/analysis/`（git 忽略）。不新增 refine。只列数字，不作结论。", ""]
    sig = _load("significance.json")
    if sig:
        L += ["## 1. 显著性（bench 评测，相对 original；ΔF1 单位为百分点）", "",
              "逐题配对 bootstrap：对题目重抽样 10000 次（种子 %d），取平均 ΔF1 的 2.5%% / 97.5%% 分位数；符号检验：逐题变好 / 变差两组的精确二项检验（双侧，"
              "p = 0.5，不变的题不计）。HippoRAG 只用所有 KG 都有分数的题。" % config.seed(), "",
              "| 检索器 | KG | 题数 | ΔF1 | 95% 区间 | 变好 / 变差 / 不变 | 符号检验 p |", "|---|---|---|---|---|---|---|"]
        for r in sig:
            L.append("| %s | %s | %d | %+.2f | [%+.2f, %+.2f] | %d / %d / %d | %.3g |" % (
                PE.LABEL[r["retriever"]], r["kg"], r["n"], r["mean"], r["lo"], r["hi"], r["up"], r["down"], r["same"], r["p_sign"]))
        L.append("")
    ex = _load("exposure.json")
    if ex:
        L += ["## 2. 暴露度（bench 1000 题）", "",
              "题目实体：gold 实体 = 该题 gold 段落（supporting_facts 的标题）抽出的三元组的端点；上下文实体 = 原始 KG 上五个检索器为它返回的三元组的端点、"
              "返回段落抽出的三元组的端点。改动的边 = 该 KG refine 增 / 删 / 改关系的边。名称归一化后比较。三种口径："
              "**A**（要求的口径）改动边有端点属于 gold 实体或上下文实体；**B** 改动边有端点属于 gold 实体；**C** 改动边两端都属于 gold 实体。ΔF1 单位为百分点。", ""]
        lab = {"any_gold_or_context": "A", "any_gold": "B", "both_gold": "C"}
        L += ["| KG | 改动的边 | 被触及的题 A / B / C |", "|---|---|---|"]
        for k, row in ex.items():
            L.append("| %s | %d | %s（共 %d） |" % (k, row["changed_edges"], " / ".join(
                str(row["rules"][r]["exposed"]) for r in EXPOSURE_RULES), row["n"]))
        f = lambda x: ("%+.2f（%d；%d↑ %d↓）" % (x["df1"], x["n"], x["up"], x["down"])) if x["df1"] is not None else "—（0）"  # noqa: E731
        for rule in EXPOSURE_RULES:
            L += ["", "口径 %s：ΔF1（题数；变好↑ 变差↓），触及 / 未触及" % lab[rule], "",
                  "| KG | " + " | ".join(PE.LABEL[rt] for rt in PE.RETRIEVERS) + " |", "|---|" + "---|" * len(PE.RETRIEVERS)]
            for k, row in ex.items():
                rr = row["rules"][rule]["retrievers"]
                L.append("| %s | %s |" % (k, " | ".join("%s / %s" % (f(rr[rt]["exposed"]), f(rr[rt]["not_exposed"]))
                                                       for rt in PE.RETRIEVERS)))
        L.append("")
    fl = _load("flips.json")
    if fl:
        L += ["## 3. 护栏负翻转归因（text_all、text_1000；Subgraph 与 HippoRAG2）", "",
              "负翻转：original 答对、refine 后 EM 答错，且 equiv-v1 判定不等价的题。(a) 区域被改动：该区域的三元组、或区域实体参与的边被该组 refine 改动；"
              "(b) flip-v1（DeepSeek V4.1 Flash，temperature 0）对照该区域三元组的来源段落判断标准答案与 refine 后回答是否正确；"
              "(c) 归类：区域未被改动 → 无相关改动的扰动；被改动且 refine 后回答正确 → 标准答案过时（refine 改对了）；被改动且回答不正确 → refine 改坏了；"
              "判定为 unknown → 无法判断。「其中标准答案判错」= 标准答案过时一类中 reference_correct 为 false 的题（其余为两个答案都判为正确）。", "",
              "| 组 | 检索器 | 负翻转 | 区域被改动 | 标准答案正确 / 错误 / 无法判断 | refine 后回答正确 / 错误 / 无法判断 | refine 改坏了 | 标准答案过时（refine 改对了） | 其中标准答案判错 | 无相关改动的扰动 | 无法判断 | refine 后回答为未完成推理（Thought: 开头） |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name in FLIP_SETS:
            for rt in GUARD_RT:
                rs = [r for r in fl if r["set"] == name and r["retriever"] == rt]
                tri = lambda f: "%d / %d / %d" % (sum(1 for r in rs if r[f] is True), sum(1 for r in rs if r[f] is False),  # noqa: E731
                                                 sum(1 for r in rs if r[f] not in (True, False)))
                c = Counter(r["class"] for r in rs)
                stale = sum(1 for r in rs if r["class"] == "标准答案过时（refine 改对了）" and r["reference_correct"] is False)
                thought = sum(1 for r in rs if r["candidate"].lower().startswith("thought:"))
                L.append("| %s | %s | %d | %d | %s | %s | %d | %d | %d | %d | %d | %d |" % (
                    name, PE.LABEL[rt], len(rs), sum(1 for r in rs if r["region_changed"]), tri("reference_correct"),
                    tri("candidate_correct"), c["refine 改坏了"], c["标准答案过时（refine 改对了）"], stale,
                    c["无相关改动的扰动"], c["无法判断"], thought))
        rng = np.random.default_rng(config.seed())
        for cls in ("refine 改坏了", "标准答案过时（refine 改对了）", "无相关改动的扰动"):
            rs = [r for r in fl if r["class"] == cls]
            L += ["", "**%s**（%d 道，随机 3 例，种子 %d）：" % (cls, len(rs), config.seed())]
            for i in sorted(rng.choice(len(rs), size=min(3, len(rs)), replace=False)) if rs else []:
                r = rs[i]
                L.append("- %s / %s / %s `%s` 标准答案「%s」；original 答「%s」，refine 后答「%s」；判定：%s；区域相关改动：%s" % (
                    r["set"], PE.LABEL[r["retriever"]], r["qid"], r["question"], r["reference"], r["original_answer"][:60],
                    r["candidate"][:60], r["reason"], "；".join(r["changes"][:3]) or "无"))
        t = attempt_totals(OUT / "flip_judge" / "attempts.jsonl")
        L += ["", "flip-v1 调用 %d（来自缓存 %d）。" % (t["calls"], t["cached"]), ""]
    ms = _load("missing.json")
    if ms:
        L += ["## 4. 缺题区域与 text_all_full", "",
              "590 个缺题区域：三个 sample 的问题依次用放宽的锚点规则重判——问题点名锚点或锚点三元组来源段落的标题（OQ-1 模糊匹配，即别名、全名、简称），"
              "或答案与它们匹配；其余前提校验（格式、禁用词、依据在原文、答案在依据中、非拼接）不变。第一个通过的 sample 入选；三个都不通过则用该区域原有的 KG 出题。", "",
              "| 来源 | 题数 |", "|---|---|"]
        for s, n in sorted(ms["sources"].items()):
            L.append("| %s | %d |" % ({"text": "text-v1（原本通过）", "text_relaxed_anchor": "text-v1（放宽锚点后通过）",
                                       "kg": "KG 出题（回退）"}.get(s, s), n))
        L += ["| 合计（text_all_full） | %d |" % ms["n"], "",
              "回退到 KG 出题的区域，其 sample 0 不通过的校验（可多项）：%s。文件：`runs/text_grounded/full/queries_text_all_full.jsonl`（字段 source 标明来源）。" % "，".join(
                  "%s %d" % kv for kv in ms["kg_fallback_reasons_sample0"].items()), ""]
        for r in ms["relaxed_examples"][:3]:
            L.append("- 区域 %d（锚点「%s」，按 %s 通过）：%s —— %s" % (r["region"], r["anchor"], "、".join(r["named_by"]) or "答案",
                                                               r["question"], r["answer"]))
        L.append("")
    no = _load("noop.json")
    if no:
        L += ["## 5. 无效插入诊断", "",
              "对象：refine 执行的 insert 中，因（主语, 宾语）对已有边而未写入的全部写入。noop-v1（DeepSeek V4.1 Flash，temperature 0）对照该 query 在 refine 时得到的原文，"
              "判断提议的关系相对已有关系是否为新事实、原文是否支持。", "",
              "| 组 | 无效插入 | 已有关系与提议相同（字面） | 判为新关系 | 原文支持 | 新关系且原文支持 | 比例 | 未解析 |", "|---|---|---|---|---|---|---|---|"]
        for name, rows in no.items():
            ok = [r for r in rows if "new_relation" in r]
            both = sum(1 for r in ok if r["new_relation"] is True and r["supported"] is True)
            L.append("| %s | %d | %d | %d | %d | %d | %.1f%% | %d |" % (
                name, len(rows), sum(1 for r in rows if norm(r.get("existing") or "") == norm(r["args"][1])),
                sum(1 for r in ok if r["new_relation"] is True), sum(1 for r in ok if r["supported"] is True), both,
                100.0 * both / max(len(rows), 1), len(rows) - len(ok)))
        t = attempt_totals(OUT / "noop_judge" / "attempts.jsonl")
        L += ["", "noop-v1 调用 %d（来自缓存 %d）。" % (t["calls"], t["cached"]), ""]
    groups = [(n, TF.RUN / "edit_judge" / ("%s.jsonl" % n), TF.REFINE_ROOT / n) for n in TF.SETS] + \
             [(n, OUT / "edit_judge" / ("%s.jsonl" % n), TF.DOWN / n) for n in EDIT_EXTRA]
    if all(p.exists() for _n, p, _d in groups):
        L += ["## 6. 编辑精度对齐（edit-v1，每组 50 条实际改动 KG 的写入，种子 %d）" % config.seed(), "",
              "精度 = 判为正确 / 抽取数；insert 精度 = 抽中的 insert 中判为正确的比例。估计正确新增事实数 = 有效插入数（实际写入的 insert）× insert 精度。"
              "bench_1000 / ours_all 的空白抽查表：`reports/text_full/edit_review_<组>.csv`。", "",
              "| 组 | query 数 | 可抽的改动 | 正确 / 错误 / 无法判断 | 精度 | 抽中的 insert | insert 精度 | 有效插入数 | 估计正确新增事实数 | 每条 query |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for n, p, d in groups:
            lines = _jsonl(p)
            rs = lines[1:]
            recs = _jsonl(d / "queries.jsonl")
            ins = [r for r in rs if r["op"] == "insert_edge"]
            ip = sum(1 for r in ins if r["verdict"] == "correct") / len(ins) if ins else float("nan")
            added = sum(1 for r in recs for w in r["writes"] if w["op"] == "insert_edge" and w.get("outcome") == "added")
            L.append("| %s | %d | %d | %d / %d / %d | %.2f | %d | %.2f | %d | %.0f | %.3f |" % (
                n, len(recs), lines[0]["candidates"], *(sum(1 for r in rs if r["verdict"] == v) for v in E.VERDICTS),
                sum(1 for r in rs if r["verdict"] == "correct") / len(rs), len(ins), ip, added, added * ip,
                added * ip / len(recs)))
        L.append("")
    # cost
    pin, pout = TG._price("QCOVER_JUDGE")
    cost = 0.0
    rowsc = []
    for sub, lab in (("flip_judge", "负翻转判定（flip-v1）"), ("noop_judge", "无效插入判定（noop-v1）"), ("edit_judge", "编辑精度判定（edit-v1）")):
        t = attempt_totals(OUT / sub / "attempts.jsonl")
        c = (t["prompt_tokens"] * pin + t["completion_tokens"] * pout) / 1e6
        cost += c
        rowsc.append("| %s | %d | %d | %.4f |" % (lab, t["calls"], t["cached"], c))
    L += ["## 费用（DeepSeek V4.1 Flash，按 .env 价格）", "", "| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"] + rowsc + \
         ["| 合计 | | | %.4f |" % cost, "", "第 1、2、4 项为离线计算，无调用。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "analysis.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


STAGES = {"significance": significance, "exposure": exposure, "flips": flips, "missing": missing, "noop": noop,
          "edits": edits, "report": report}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES) + ["all"])
    args = ap.parse_args(argv)
    if args.stage == "all":
        for k in ("significance", "exposure", "missing", "flips", "noop", "edits", "report"):
            print("==", k, flush=True)
            STAGES[k]()
    else:
        STAGES[args.stage]()


if __name__ == "__main__":
    main()
