"""Coverage attribution of the benchmark questions answered wrongly on the original KG.

    PYTHONPATH=src:third_party python experiments/miss_attrib.py all      # judge, cover, cause, report
    PYTHONPATH=src:third_party python experiments/miss_attrib.py report

Wrong: EM 0 on the original KG and the answer not equivalent to the reference (equiv-v1,
input the question's context paragraphs), per retriever (Subgraph, ToG, HippoRAG2) and the
questions wrong under all three.
Coverage of a wrong question by the text_all question set:
  L1 passage   its gold paragraphs (supporting_facts titles) among the text_all questions'
               generation passages: all / some / none
  L2 region    the triples extracted from its gold paragraphs in regions that have a text_all
               question (region triples, hub triples included): all / some / none
  L3 sentence  its supporting sentences (title + sentence index) found in the text_all
               questions' evidence quotes, whitespace removed: the sentence inside a quote, or
               a quote of at least MIN_QUOTE characters inside the sentence: all / some / none
  L4 edit      text_all's refine (and check mode V2-all's) deleted or changed the relation of
               a triple extracted from a gold paragraph with an endpoint among the question's
               entities (endpoints of the gold-paragraph triples named in the question or the
               answer); added edges at those entities are counted apart
Cause (prompt miss-v1, DeepSeek V4.1 Flash, temperature 0, through the call cache), per
(question, retriever): the question, reference, supporting sentences, the gold paragraphs'
KG triples and the retriever's context on the original KG ->
  KG 缺事实或事实错误 (kg_supports false) / 事实在 KG 但没检索到 (in_context false) /
  检索到了但阅读模型答错 (in_context true)
Turned right after refine: EM 1 on text_all / cm_v2_all, or the answer judged equivalent.
Report: reports/miss_attrib/report.md. Numbers only.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import check_mode as CM  # noqa: E402
import cross_eval as C  # noqa: E402
import refine_downstream_paper_eval as PE  # noqa: E402
import text_full as TF  # noqa: E402
import text_full_analysis as A  # noqa: E402
import text_grounded_generate as TG  # noqa: E402

OUT = REPO / "runs" / "refine" / "miss_attrib"
REP = config.reports_dir() / "miss_attrib"
RT3 = ["SubgraphRetriever", "TogV3Retriever", "HippoRAG2Retriever"]
REFINED = {"text_all": TF.EVS / "text_all", "V2-all": CM.eval_out("bench", "cm_v2_all")}
CHANGES = {"text_all": TF.REFINE_ROOT / "text_all", "V2-all": CM.ROOT / "cm_v2_all"}
MIN_QUOTE = 20
CAUSES = ("KG 缺事实或事实错误", "事实在 KG 但没检索到", "检索到了但阅读模型答错")
LEVELS = ("全部", "部分", "没有")


def _jsonl(p):
    return A._jsonl(p)


def _list(v):
    return ast.literal_eval(v) if isinstance(v, str) else list(v or [])


def nows(s):
    return re.sub(r"\s+", "", str(s or ""))


def level(k, n):
    """k of n covered -> 全部 / 部分 / 没有 (n = 0 -> 没有)."""
    return "全部" if n and k == n else ("部分" if k else "没有")


def sentence_matched(sentence, quotes, min_quote=MIN_QUOTE):
    s = nows(sentence)
    return bool(s) and any(s in q or (len(q) >= min_quote and q in s) for q in quotes)


def bench():
    return json.load(open(config.data_root() / "benchmarks" / "2wikimultihopqa.json", encoding="utf-8"))


def results():
    from qcover.refine import guard_eval as G
    out = {"original": G.read_results(TF.EVS / "original" / "results.jsonl")}
    for k, d in REFINED.items():
        out[k] = G.read_results(d / "results.jsonl")
    return out


def answer(row, rt):
    return str(row.get(rt + "short_answer", "")).strip()


# ---------------------------------------------------------------- equivalence
def equiv_items(res, bq):
    """Every EM-wrong original answer, and the EM-wrong refined answers of those questions."""
    items = {}

    def add(q, cand):
        if (q, cand) not in items:
            s = bq[q]
            items[(q, cand)] = dict(key="%s|%s" % (q, cand), qid=q, question=s["question"], reference=s["answer"],
                                    candidate=cand, passages=[(t, "%s: %s" % (t, " ".join(ss))) for t, ss in s["context"]])
    base = res["original"]
    for rt in RT3:
        for q, row in base.items():
            if row.get(rt + "_em") == 0:
                add(q, answer(row, rt))
                for k in REFINED:
                    r2 = res[k].get(q, {})
                    if r2.get(rt + "_em") == 0:
                        add(q, answer(r2, rt))
    return items


def judged():
    p = OUT / "equiv" / "judgments.jsonl"
    return {(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(p)} if p.exists() else {}


def correct(row, rt, jd):
    if not row or row.get(rt + "_em") is None:
        return None
    return row[rt + "_em"] == 1 or bool(jd.get((row.get("_id"), answer(row, rt))))


def wrong_sets(res, jd):
    """{rt: [qid]} -- EM 0 and judged not equivalent (unjudged counted apart)."""
    out, unjudged = {}, Counter()
    for rt in RT3:
        ids = []
        for q, row in res["original"].items():
            if row.get(rt + "_em") != 0:
                continue
            v = jd.get((q, answer(row, rt)))
            if v is None:
                unjudged[rt] += 1
            elif not v:
                ids.append(q)
        out[rt] = ids
    return out, unjudged


# ---------------------------------------------------------------- coverage (offline)
class Cover:
    def __init__(self):
        from qcover.generate import text_grounded as T
        from qcover.generate.checks import norm
        from qcover.io import data as qdata
        from qcover.refine import guard_eval as G
        from qcover.refine.passages import TripleSources
        self.norm = norm
        data = qdata.load_retrieval_data("2wiki")
        self.kg, self.edge_list, self.text = data["KG"], data["edge_list"], data["text_dict"]
        self.sources = TripleSources(data)
        self.by_passage = defaultdict(list)
        for e, ss in enumerate(self.sources.sources):
            for t in ss:
                self.by_passage[t].append(e)
        tid = {C.para_key("", v)[1]: k for k, v in self.text.items()}
        R = Path(config.env("QCOVER_REAFINER_ROOT"))
        self.pid, self.by_text = {}, {}
        for c in json.load(open(R / "code" / "benchmark" / "2wikimultihopqa_corpus.json", encoding="utf-8")):
            t = tid.get(C.para_key("", "%s: %s" % (c["title"].replace(",", " "), c["text"]))[1])
            self.pid[(c["title"], c["text"])] = t
            self.by_text.setdefault(c["text"], t)
        regions = _jsonl(T.V2 / "regions.jsonl")
        self.edge_regions = defaultdict(set)
        for r in regions:
            for t in r["triples"] + r["hub_triples"]:
                self.edge_regions[t["edge_list_idx"]].add(r["region"])
        self.tq = {q["qid"]: q for q in _jsonl(TF.RUN / "queries_text_all.jsonl")}
        self.text_regions = {q["region"] for q in self.tq.values()}
        self.region_q = {q["region"]: qid for qid, q in self.tq.items()}
        self.gen_passages = defaultdict(set)              # tid -> text_all qids
        for qid, q in self.tq.items():
            for t in _list(q["passage_ids"]):
                self.gen_passages[t].add(qid)
        self.quotes = {}                                  # text_all qid -> evidence quotes (no whitespace)
        for r in _jsonl(TF.RUN / "final.jsonl"):
            self.quotes["tf-r%d" % r["region"]] = [nows(x) for x in _list(r.get("evidence"))]
        self.all_quotes = [q for qs in self.quotes.values() for q in qs]
        self.changes = {k: G.load_changes(d) for k, d in CHANGES.items()}

    def name(self, n):
        return self.kg.nodes[n].get("id", n)

    def gold(self, q):
        ctx = {t: ss for t, ss in q["context"]}
        titles = list(dict.fromkeys(t for t, _i in q["supporting_facts"]))
        tids = []
        for t in titles:
            text = " ".join(ctx.get(t, []))
            tids.append(self.pid.get((t, text)) or self.by_text.get(text))
        sents = []
        for t, i in q["supporting_facts"]:
            ss = ctx.get(t, [])
            if 0 <= i < len(ss):
                sents.append((t, ss[i]))
        return titles, tids, sents

    def entities(self, q, edges):
        text = self.norm(q["question"] + " " + q["answer"])
        out = set()
        for e in edges:
            for x in self.edge_list[e]:
                n = self.norm(self.name(x))
                if len(n) >= 3 and n in text:
                    out.add(n)
        return out

    def cover(self, q):
        titles, tids, sents = self.gold(q)
        edges = sorted({e for t in tids if t for e in self.by_passage.get(t, [])})
        l1 = level(sum(1 for t in tids if t in self.gen_passages), len(tids))
        l2 = level(sum(1 for e in edges if self.edge_regions.get(e, set()) & self.text_regions), len(edges)) \
            if edges else "无三元组"
        l3 = level(sum(1 for _t, s in sents if sentence_matched(s, self.all_quotes)), len(sents))
        ents = self.entities(q, edges)
        keys = {tuple(self.edge_list[e]) for e in edges}
        l4 = {}
        for k, ch in self.changes.items():
            changed = [c for key in ("removed_edges", "relation_changed") for c in ch[key]
                       if (c["head_key"], c["tail_key"]) in keys and ({self.norm(c["head"]), self.norm(c["tail"])} & ents)]
            added = [c for c in ch["added_edges"] if {self.norm(c["head"]), self.norm(c["tail"])} & ents]
            l4[k] = dict(changed=len(changed), added=len(added),
                         examples=["[%s] %s | %s | %s" % ("删" if "relation" in c else "改关系", c["head"],
                                                          c.get("relation") or "%s → %s" % (c["before"], c["after"]), c["tail"])
                                   for c in changed][:3] +
                         ["[增] %s | %s | %s" % (c["head"], c["relation"], c["tail"]) for c in added][:3])
        return dict(titles=titles, tids=tids, sents=sents, edges=edges, ents=sorted(ents), L1=l1, L2=l2, L3=l3, L4=l4)

    def closest(self, q, cov):
        """The text_all question closest to q: most matched supporting sentences among those
        generated from a gold passage; else the question of a region holding the most gold
        triples; else the highest word overlap with q's question."""
        cands = {qid for t in cov["tids"] if t for qid in self.gen_passages.get(t, ())}
        if cands:
            def score(qid):
                return (sum(1 for _t, s in cov["sents"] if sentence_matched(s, self.quotes.get(qid, []))),
                        sum(1 for t in cov["tids"] if qid in self.gen_passages.get(t, ())))
            return max(sorted(cands), key=score), "共享出题段落"
        reg = Counter(r for e in cov["edges"] for r in self.edge_regions.get(e, ()) if r in self.text_regions)
        if reg:
            return self.region_q[reg.most_common(1)[0][0]], "共享区域"
        words = lambda s: {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) >= 3}  # noqa: E731
        qw = words(q["question"])
        best = max(sorted(self.tq), key=lambda k: len(qw & words(self.tq[k]["query"])) / max(len(qw | words(self.tq[k]["query"])), 1))
        return best, "词重合最高"


def cover_all(bq, ids):
    cv = Cover()
    rows = {q: cv.cover(bq[q]) for q in sorted(ids)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cover.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return cv, rows


# ---------------------------------------------------------------- cause
def parse_cause(raw):
    import json_repair
    if raw is None or not str(raw).strip():
        return "empty", None, None
    try:
        d = json_repair.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return "parse_error", None, str(exc)
    if not isinstance(d, dict) or not isinstance(d.get("kg_supports"), bool):
        return "parse_error", None, "bad kg_supports"
    ic = d.get("in_context")
    if not isinstance(ic, bool):
        ic = "n/a"
    if d["kg_supports"] and ic == "n/a":
        return "parse_error", None, "in_context missing"
    return "ok", dict(kg_supports=d["kg_supports"], in_context=ic, reason=str(d.get("reason") or "")), None


def cause_class(v):
    if v is None:
        return None
    if not v["kg_supports"]:
        return CAUSES[0]
    return CAUSES[2] if v["in_context"] is True else CAUSES[1]


def cause_items(cv, bq, cov, base, wrong):
    items = []
    for rt in RT3:
        for q in wrong[rt]:
            c = cov[q]
            support = "\n".join("[S%d] %s: %s" % (k + 1, t, s) for k, (t, s) in enumerate(c["sents"])) or "(none)"
            triples = "\n".join("[T%d] %s | %s | %s" % (k + 1, cv.name(cv.edge_list[e][0]),
                                                        cv.kg.edges[cv.edge_list[e]].get("relation", ""),
                                                        cv.name(cv.edge_list[e][1])) for k, e in enumerate(c["edges"])) or "(none)"
            ctx = "\n".join("[C%d] %s" % (k + 1, x) for k, x in enumerate(base[q].get(rt + "_passages") or [])) or "(none)"
            items.append(dict(rt=rt, qid=q, fmt=dict(QUESTION=bq[q]["question"], ANSWER=bq[q]["answer"], SUPPORT=support,
                                                     TRIPLES=triples, CONTEXT=ctx)))
    return items


def run_causes(items):
    client, model, extra, att = TG.judge_client(OUT / "cause")

    def one(it):
        parsed, _raw = A.run_prompt(client, model, extra, "miss-v1", it["fmt"], "%s|%s" % (it["rt"], it["qid"]), parse_cause)
        return parsed
    vs = A._pool(one, items)
    att.close()
    rows = [dict(rt=it["rt"], qid=it["qid"], verdict=v, cause=cause_class(v)) for it, v in zip(items, vs)]
    TF._write_jsonl(OUT / "causes.jsonl", rows)
    return rows


# ---------------------------------------------------------------- stages
def run_all():
    bq = {q["_id"]: q for q in bench()}
    res = results()
    TF.judge_items(equiv_items(res, bq), OUT / "equiv")
    jd = judged()
    wrong, _un = wrong_sets(res, jd)
    ids = set().union(*wrong.values())
    cv, cov = cover_all(bq, ids)
    run_causes(cause_items(cv, bq, cov, res["original"], wrong))
    report(cv)


def report(cv=None):
    from qcover.refine.rag_eval import attempt_totals
    bq = {q["_id"]: q for q in bench()}
    res = results()
    jd = judged()
    wrong, unjudged = wrong_sets(res, jd)
    cov = json.loads((OUT / "cover.json").read_text(encoding="utf-8"))
    causes = {(r["rt"], r["qid"]): r for r in _jsonl(OUT / "causes.jsonl")}
    inter = sorted(set(wrong[RT3[0]]) & set(wrong[RT3[1]]) & set(wrong[RT3[2]]))
    for k in REFINED:                                   # refined answers carry no _id field
        for q, row in res[k].items():
            row.setdefault("_id", q)
    for q, row in res["original"].items():
        row.setdefault("_id", q)

    def fixed(k, q, rt):
        return bool(correct(res[k].get(q), rt, jd))
    L = ["# bench 答错题的覆盖归因", "",
         "代码：`experiments/miss_attrib.py`；结果在 `runs/refine/miss_attrib/`（git 忽略）。只列数字，不作结论。", "",
         "答错 = original KG 上 EM 为 0 且 equiv-v1 判为不等价（输入该题 context 段落）。覆盖层级与答错原因的定义见脚本说明："
         "L1 gold 段落是否为 text_all 题的出题段落；L2 gold 段落抽出的三元组是否在有 text_all 题的区域内；L3 支撑句是否出现在 text_all 题的依据句中"
         "（去空白后逐字：支撑句包含于依据句，或 ≥ %d 字符的依据句包含于支撑句）；L4 text_all / V2-all 的 refine 是否删除或改关系过 gold 段落抽出、"
         "端点为题目实体（gold 三元组中名字出现在问题或答案里的端点）的三元组，新增边另计。答错原因由 miss-v1（DeepSeek V4.1 Flash，temperature 0）"
         "按（题，检索器）判定。变对 = refine 后 EM 为 1 或 equiv-v1 判等价。" % MIN_QUOTE, "",
         "| 检索器 | EM 为 0 | 判等价 | 未判定 | 答错 |", "|---|---|---|---|---|"]
    for rt in RT3:
        em0 = sum(1 for r in res["original"].values() if r.get(rt + "_em") == 0)
        L.append("| %s | %d | %d | %d | %d |" % (PE.LABEL[rt], em0, em0 - len(wrong[rt]) - unjudged[rt], unjudged[rt], len(wrong[rt])))
    L.append("| 三个检索器都答错 | | | | %d |" % len(inter))
    L.append("")
    # coverage layers
    groups = [(PE.LABEL[rt], wrong[rt]) for rt in RT3] + [("三个都答错", inter)]
    L += ["## 1. 覆盖四层（题数）", "",
          "| 题集 | 题数 | L1 全部 / 部分 / 没有 | L2 全部 / 部分 / 没有 / 无三元组 | L3 全部 / 部分 / 没有 | "
          "L4 text_all：改过 / 只有新增 / 没有 | L4 V2-all：改过 / 只有新增 / 没有 |", "|---|---|---|---|---|---|---|"]
    for lab, ids in groups:
        c1 = Counter(cov[q]["L1"] for q in ids)
        c2 = Counter(cov[q]["L2"] for q in ids)
        c3 = Counter(cov[q]["L3"] for q in ids)

        def l4(k):
            ch = sum(1 for q in ids if cov[q]["L4"][k]["changed"])
            ad = sum(1 for q in ids if not cov[q]["L4"][k]["changed"] and cov[q]["L4"][k]["added"])
            return "%d / %d / %d" % (ch, ad, len(ids) - ch - ad)
        L.append("| %s | %d | %s | %s | %s | %s | %s |" % (
            lab, len(ids), " / ".join(str(c1[x]) for x in LEVELS), " / ".join(str(c2[x]) for x in LEVELS + ("无三元组",)),
            " / ".join(str(c3[x]) for x in LEVELS), l4("text_all"), l4("V2-all")))
    L.append("")
    # causes and cross tables
    L += ["## 2. 答错原因（miss-v1）", "", "| 检索器 | 答错 | " + " | ".join(CAUSES) + " | 未解析 |", "|---|---|---|---|---|---|"]
    for rt in RT3:
        cc = Counter(causes[(rt, q)]["cause"] for q in wrong[rt])
        L.append("| %s | %d | %s | %d |" % (PE.LABEL[rt], len(wrong[rt]), " | ".join(str(cc[c]) for c in CAUSES), cc[None]))
    L.append("")
    L += ["## 3. 交叉表：L3 × 答错原因（题数；括号内为 text_all / V2-all refine 后变对的题数）", ""]
    for rt in RT3:
        L += ["**%s**" % PE.LABEL[rt], "", "| L3 | " + " | ".join(CAUSES) + " | 未解析 | 合计 |", "|---|---|---|---|---|---|"]
        for lv in LEVELS:
            cells = []
            for c in CAUSES + (None,):
                qs = [q for q in wrong[rt] if cov[q]["L3"] == lv and causes[(rt, q)]["cause"] == c]
                cells.append("%d（%d / %d）" % (len(qs), sum(fixed("text_all", q, rt) for q in qs),
                                               sum(fixed("V2-all", q, rt) for q in qs)))
            qs = [q for q in wrong[rt] if cov[q]["L3"] == lv]
            cells.append("%d（%d / %d）" % (len(qs), sum(fixed("text_all", q, rt) for q in qs), sum(fixed("V2-all", q, rt) for q in qs)))
            L.append("| %s | %s |" % (lv, " | ".join(cells)))
        L.append("")
    # intersection: (a) by majority of the three judgements; (b) all / none / mixed
    L += ["**三个检索器都答错（%d 题）**：KG 是否含事实取三次判定的多数；含事实时，三个检索器的上下文都含 / 都不含 / 不一致。"
          "括号内为 text_all / V2-all refine 后至少一个检索器变对的题数。" % len(inter), ""]
    icl = ("KG 缺事实或事实错误", "事实在 KG 但都没检索到", "检索到了但都答错", "检索结果不一致")

    def inter_cause(q):
        vs = [causes[(rt, q)]["verdict"] for rt in RT3]
        if any(v is None for v in vs):
            return None
        if sum(v["kg_supports"] for v in vs) < 2:
            return icl[0]
        ic = [v["in_context"] for v in vs if v["kg_supports"]]
        return icl[2] if all(x is True for x in ic) else (icl[1] if all(x is False for x in ic) else icl[3])
    L += ["| L3 | " + " | ".join(icl) + " | 未解析 |", "|---|---|---|---|---|---|"]
    for lv in LEVELS:
        cells = []
        for c in icl + (None,):
            qs = [q for q in inter if cov[q]["L3"] == lv and inter_cause(q) == c]
            cells.append("%d（%d / %d）" % (len(qs), sum(any(fixed("text_all", q, rt) for rt in RT3) for q in qs),
                                           sum(any(fixed("V2-all", q, rt) for rt in RT3) for q in qs)))
        L.append("| %s | %s |" % (lv, " | ".join(cells)))
    L.append("")
    agree = Counter(len({causes[(rt, q)]["verdict"]["kg_supports"] for rt in RT3 if causes[(rt, q)]["verdict"]}) for q in inter)
    L += ["三个都答错的题中，三次 kg_supports 判定一致 %d 题、不一致 %d 题。" % (agree[1], agree[2]), ""]
    # examples
    cv = cv or Cover()
    rng = np.random.default_rng(config.seed())
    L += ["## 4. 例子（各 5 个，种子 %d；从三个检索器在该格的题中去重后随机抽取）" % config.seed(), ""]
    for lv in ("没有", "全部"):
        pool = defaultdict(list)
        for rt in RT3:
            for q in wrong[rt]:
                if cov[q]["L3"] == lv and causes[(rt, q)]["cause"] == CAUSES[0]:
                    pool[q].append(PE.LABEL[rt])
        keys = sorted(pool)
        L += ["### L3 %s × KG 缺事实或事实错误（%d 题）" % (lv, len(keys)), ""]
        for i in sorted(rng.choice(len(keys), size=min(5, len(keys)), replace=False)) if keys else []:
            q = keys[i]
            b, c = bq[q], cov[q]
            near, how = cv.closest(b, c)
            tq = cv.tq[near]
            L += ["- `%s`（%s；%s）%s —— 标准答案「%s」" % (q, "、".join(pool[q]), b["type"], b["question"], b["answer"]),
                  "  - 支撑句：%s" % " / ".join("%s: %s" % tuple(ts) for ts in c["sents"]),
                  "  - 判定：%s" % " / ".join("%s：%s" % (PE.LABEL[rt], causes[(rt, q)]["verdict"]["reason"])
                                           for rt in RT3 if PE.LABEL[rt] in pool[q]),
                  "  - 最接近的 text_all 题（%s）：`%s` %s —— 「%s」；依据句：%s" % (
                      how, near, tq["query"], tq["answer"],
                      " / ".join(x for x in cv.quotes.get(near, []))[:300] or "—"),
                  "  - refine 改动（text_all）：%s" % ("；".join(c["L4"]["text_all"]["examples"]) or "无"),
                  "  - refine 改动（V2-all）：%s" % ("；".join(c["L4"]["V2-all"]["examples"]) or "无")]
        L.append("")
    # cost
    pin, pout = TG._price("QCOVER_JUDGE")
    L += ["## 费用", "", "| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"]
    tot = 0.0
    for lab, d in (("等价判定（equiv-v1）", OUT / "equiv"), ("答错原因判定（miss-v1）", OUT / "cause")):
        t = attempt_totals(d / "attempts.jsonl")
        cst = (t["prompt_tokens"] * pin + t["completion_tokens"] * pout) / 1e6
        tot += cst
        L.append("| %s | %d | %d | %.4f |" % (lab, t["calls"], t["cached"], cst))
    L += ["| 合计 | | | %.4f |" % tot, "", "DeepSeek V4.1 Flash，按 .env 价格，只计未命中缓存的调用；覆盖四层为离线计算。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "report"])
    args = ap.parse_args(argv)
    run_all() if args.stage == "all" else report()


if __name__ == "__main__":
    main()
