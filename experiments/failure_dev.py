"""Failure analysis of batch refine on 2wiki dev 500 (offline, no LLM / embedding call). Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/failure_dev.py     # reports/failure/dev.md, examples_dev.md

KGs: (F) (batch_full F, results after the fix rerun: batch_nq.f_fixed), (F)-defect (defect_q 2wiki Fd), N3 (batch_n3 2wiki).
Results: topN 10, five retrievers, final rule (reader correction + equiv-v1; right = EM or equiv-v1), dev 500 only.
Matching: chain_check_v2 (relation keywords, word-boundary approximate names, dates, positional bridges).

1. Per (question, retriever): right before (original KG) -> right after. For the wrong-after pairs, the question's
   evidence state on the refined KG (q_state). For complete-but-wrong pairs, the stored retrieval (<rt>_passages):
   triple retrievers -- an evidence is retrieved when a stored triple carries the names of a node pair that holds it;
   HippoRAG / HippoRAG2 retrieve passages -- the evidence's passage (by title) among the stored passages.
2. Every distinct evidence fact of dev 500 missing (or with another relation) on the refined KG and missing on the
   original KG: where it stopped (trace), the furthest step reached:
   e  a related edit accepted, written with another relation name (strong related) or another entity name (weak related)
   d  a related edit proposed and rejected (status: bad_evidence / old_fact / over_limit / endpoints_changed / other),
      or accepted with every check passed and still not on the KG (other)
   c  a question of a batch holding the fact's passage points to it, no related edit
   b  the passage in a batch, no question of the batch points to it (N3 has no questions: b is not used)
   a  the passage in no batch
   related edit: strong = its two ends match the fact's subject and object (either order); weak = one end matches the
   subject, the other does not match the object but shares a word with it (stop words left out).
   points to: the question's answer matches the object and its text holds the subject's words in order.
3. Edits: accepted ones by what they did, rejected ones by reason; 20 random endpoints_changed per KG; changes around
   the evidence entities of the right -> wrong pairs.
4. 30 random (F) questions with a wrong-after pair: the whole chain (reports/failure/examples_dev.md).
"""
from __future__ import annotations

import ast
import json
import os
import pickle
import re
import sys
from collections import Counter, defaultdict

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import chain_check as C  # noqa: E402
import chain_check_v2 as V  # noqa: E402

REP = config.reports_dir() / "failure"
SEED = config.seed()
TOPN = 10
KG_LABELS = ("(F)", "(F)-缺陷", "N3")
STATES = ("complete", "missing_fact", "missing_bridge_edge", "wrong_relation", "split", "undecidable")
SLAB = {"complete": "完整", "missing_fact": "缺事实", "missing_bridge_edge": "缺桥边", "wrong_relation": "有边但关系不对", "split": "拆分",
        "undecidable": "无法判定"}
TRANS = ("对→对", "错→对", "对→错", "错→错")
TRACE = ("a", "b", "c", "d", "e")
TLAB = {"a": "a. 所需段落不在任何批次", "b": "b. 在批次中，该批没有题目指向它", "c": "c. 有题指向，refiner 没有提出相关改动",
        "d": "d. 提出了相关改动，但被拒", "e": "e. 改动被接受，但关系名 / 实体名与 evidence 不匹配"}
TDIR = {"a": "批次构造", "b": "出题", "c": "refiner prompt / 模型", "d": "规则与 action space", "e": "action space"}
REJECT = {"bad_evidence": "证据不符", "old_fact": "old_fact 判定", "over_limit": "超过改动上限", "endpoints_changed": "端点被改"}
DSUB = ("证据不符", "old_fact 判定", "超过改动上限", "端点被改", "其他")
PASSAGE_RT = ("HippoRAGRetriever", "HippoRAG2Retriever")


# ---------------------------------------------------------------- matching (chain_check_v2's rules)
def name_match(a, b):
    """chain_check_v2's node rule between two names: equal after normalising, the shorter's words consecutive words of the
    longer (at least 2 words or half of the longer's), or the same parsed date."""
    x, y = C.norm(a), C.norm(b)
    if not x or not y:
        return False
    if x == y:
        return True
    xw, yw = x.split(), y.split()
    short, long_ = (xw, yw) if len(xw) <= len(yw) else (yw, xw)
    if (len(short) >= 2 or len(short) / len(long_) >= 0.5) and V.contains(short, long_):
        return True
    d1, d2 = V.parse_date(x), V.parse_date(y)
    return d1 is not None and d1 == d2


def mentions(text, name):
    """text holds name's words (normalised) in order."""
    w = C.norm(name).split()
    return bool(w) and V.contains(w, C.norm(text).split())


def points_to(question, answer, ev):
    """A question points to the evidence fact [s, r, o]: its answer matches o and it mentions s."""
    s, _r, o = ev
    return name_match(answer, o) and mentions(question, s)


STOP = {"the", "a", "an", "of", "and", "in", "on", "at", "to", "for", "by", "de", "la", "le", "von", "van", "der", "du", "st"}


def overlap(a, b):
    """Two names share a word outside STOP (a date's year counts as its word)."""
    wa, wb = set(C.norm(a).split()) - STOP, set(C.norm(b).split()) - STOP
    return bool(wa & wb)


def related(triple, ev):
    """'strong' / 'weak' / None: an edit's triple against the evidence fact [s, r, o]. strong: its two ends match s and o
    (either order); weak: one end matches s, the other does not match o but shares a word with it (overlap)."""
    ts, _tr, to = triple
    s, _r, o = ev
    if (name_match(ts, s) and name_match(to, o)) or (name_match(ts, o) and name_match(to, s)):
        return "strong"
    if (name_match(ts, s) and overlap(to, o)) or (name_match(to, s) and overlap(ts, o)):
        return "weak"
    return None


# ---------------------------------------------------------------- evidence state
def ev_state(x):
    """chain_check_v2.evidence2's dict -> exists / wrong_relation / no_edge / missing_end."""
    if x["status"] == "exists":
        return "exists"
    if x["status"] == "missing_end":
        return "missing_end"
    return "wrong_relation" if x["other_relation"] else "no_edge"


def q_state(q, idx):
    """-> (state, [evidence dicts]): chain_check_v2.classify2 (relation-aware), with the questions whose evidences not
    holding all have an edge of another relation set apart as wrong_relation."""
    c, st, _meet = V.classify2(q, idx)
    if c in ("complete", "split", "undecidable"):
        return c, st
    bad = [ev_state(x) for x in st if x["status"] != "exists"]
    if bad and all(b == "wrong_relation" for b in bad):
        return "wrong_relation", st
    return c, st


def transition(before, after):
    return ("对" if before else "错") + "→" + ("对" if after else "错")


# ---------------------------------------------------------------- trace
def edit_effect(e):
    """What an accepted edit did: added / replace / merge / noop (relation already there or pair already linked)."""
    if "added" in (e.get("write_outcomes") or []):
        return "added"
    modes = [u["mode"] for u in e.get("relation_updates") or []]
    for m in ("replace", "merge"):
        if m in modes:
            return m
    return "noop"


def reject_reason(status):
    return REJECT.get(status, "其他")


def trace(ev, passage, batches_with_passage, batch_questions, edits, has_questions=True):
    """Where a missing evidence fact stopped. ev [s, r, o]; passage its passage id or None; batches_with_passage: batch
    keys holding the passage; batch_questions {batch key: [(question, answer)]}; edits: [dict(triple, status, ...)] of the
    run in order, accepted ones with write_outcomes / relation_updates. -> (class, detail dict)."""
    rel = [(e, related(e["triple"], ev)) for e in edits if e.get("triple")]
    rel = [(e, k) for e, k in rel if k]
    acc = [(e, k) for e, k in rel if e["status"] == "ok"]
    rej = [(e, k) for e, k in rel if e["status"] != "ok"]
    strong_acc = [e for e, k in acc if k == "strong"]
    if strong_acc:
        wrong_rel = [e for e in strong_acc if not V.rel_ok(ev[1], e["triple"][1])]
        if len(wrong_rel) == len(strong_acc):
            return "e", dict(sub="关系名不匹配", edits=wrong_rel)
        ok = [e for e in strong_acc if V.rel_ok(ev[1], e["triple"][1])]
        eff = Counter(edit_effect(e) for e in ok)
        return "d", dict(sub="其他", why="通过校验、关系匹配，写入后仍不在 KG（写入结果：%s）" % "，".join("%s %d" % kv for kv in sorted(eff.items())),
                         edits=ok)
    if acc:
        return "e", dict(sub="实体名不匹配", edits=[e for e, _k in acc])
    if rej:
        first = rej[0][0]
        return "d", dict(sub=reject_reason(first["status"]), edits=[e for e, _k in rej])
    if has_questions:
        ptr = [(b, q, a) for b in batches_with_passage for q, a in batch_questions.get(b, []) if points_to(q, a, ev)]
        if ptr:
            return "c", dict(questions=ptr)
        if batches_with_passage:
            return "b", dict(batches=sorted(batches_with_passage))
        return "a", dict(why="段落无法对应" if passage is None else "段落不在任何批次")
    if batches_with_passage:
        return "c", dict(batches=sorted(batches_with_passage))
    return "a", dict(why="段落无法对应" if passage is None else "段落不在任何批次")


def ev_passage(ev, sf_titles, by_title, by_norm=None):
    """The passage of an evidence: the supporting passage titled as its subject, else one whose title matches the subject
    (chain_check_v2's rule), else one titled as its object; None when no supporting title maps to a passage. A title is
    looked up lowercased (by_title), then normalised (by_norm: chain_check.norm)."""
    s, _r, o = ev
    by_norm = by_norm or {}
    cands = [(t, by_title.get(str(t).strip().lower()) or by_norm.get(C.norm(t))) for t in sf_titles]
    cands = [(t, p) for t, p in cands if p is not None]
    for test in (lambda t: C.norm(t) == C.norm(s), lambda t: name_match(t, s), lambda t: name_match(t, o)):
        for t, p in cands:
            if test(t):
                return p
    return None


# ---------------------------------------------------------------- retrieval
def parse_list(x):
    if isinstance(x, list):
        return [str(v) for v in x]
    if not x:
        return []
    for f in (json.loads, ast.literal_eval):
        try:
            v = f(x)
            return [str(y) for y in v] if isinstance(v, (list, tuple)) else [str(v)]
        except Exception:  # noqa: BLE001
            continue
    return [str(x)]


def plain(s):
    """NFKC, lowercase, punctuation to spaces, spaces collapsed -- no bracket removal (a stored triple is "(s, r, o)")."""
    import unicodedata
    return re.sub(r"[^\w\s]|_", " ", unicodedata.normalize("NFKC", str(s)).lower()).split()


def triple_retrieved(stored, names_pairs):
    """Some stored triple string holds both names of one pair (plain words, in order)."""
    toks = [plain(t) for t in stored]
    for a, b in names_pairs:
        aw, bw = plain(a), plain(b)
        if aw and bw and any(V.contains(aw, t) and V.contains(bw, t) for t in toks):
            return True
    return False


def passage_retrieved(stored, title):
    t = C.norm(title)
    return any(C.norm(p.split(":", 1)[0]) == t for p in stored)


# ---------------------------------------------------------------- inputs
def dev_questions():
    import bench_driven as BD
    S3 = BD.patch_s3()
    ids = {x.strip() for x in open(S3.ids_file("dev"), encoding="utf-8") if x.strip()}
    qs = [q for q in C.bench() if q["_id"] in ids]
    assert len(qs) == 500, len(qs)
    return qs


def _jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def runs():
    """{label: dict(rdir, items, answers {qid: answer}, has_questions)}."""
    os.environ["DQ_SETTING"] = "2wiki"
    import batch_full as BF
    import batch_n3 as N3
    import defect_full as DF
    import defect_q as DQ
    assert DQ.SETTING == "2wiki"
    out = {}
    fa = {r["qid"]: r["answer"] for r in _jsonl(BF.OUT / "questions.jsonl")}
    out["(F)"] = dict(rdir=BF.OUT / "runs" / "F", items=BF.items(BF.setup(), "F"), answers=fa, has_questions=True)
    da = {r["qid"]: r["answer"] for r in _jsonl(DQ.base() / "Fd" / "questions.jsonl")}
    out["(F)-缺陷"] = dict(rdir=DF.fd_rdir(), items=DQ.items("Fd"), answers=da, has_questions=True)
    out["N3"] = dict(rdir=N3.rdir("2wiki"), items=N3.full_items("2wiki")[1], answers={}, has_questions=False)
    for lab, R in out.items():
        recs = _jsonl(R["rdir"] / "queries.jsonl")
        keys = [it["key"] for it in R["items"]]
        assert [r["qid"] for r in sorted(recs, key=lambda r: r["index"])] == keys, lab
        R["recs"] = sorted(recs, key=lambda r: r["index"])
        R["edits"] = [dict(e, batch=r["qid"], order=(r["index"], k)) for r in R["recs"] for k, e in enumerate(r["edits"])]
        R["passages"] = {it["key"]: {t for t, _x in it["passages"]} for it in R["items"]}
        R["bq"] = {it["key"]: [(q, R["answers"].get(qid, "")) for qid, q in zip(it["qids"], it["questions"])] for it in R["items"]}
        R["kg"] = pickle.load(open(R["rdir"] / "kg_after" / "kg.pkl", "rb"))
    return out


class EditIndex:
    """Edits by the words of their ends, for the related() candidates of a fact (related needs the subject at an end)."""

    def __init__(self, edits):
        self.edits = edits
        self.post = defaultdict(set)
        for i, e in enumerate(edits):
            if not e.get("triple"):
                continue
            for x in (e["triple"][0], e["triple"][2]):
                for w in set(C.norm(x).split()):
                    self.post[w].add(i)
                d = V.parse_date(C.norm(x))
                if d:
                    self.post[("date", d)].add(i)

    def candidates(self, s):
        ks = set(C.norm(s).split())
        d = V.parse_date(C.norm(s))
        if d:
            ks.add(("date", d))
        ids = set().union(*(self.post.get(k, set()) for k in ks)) if ks else set()
        return [self.edits[i] for i in sorted(ids)]


# ---------------------------------------------------------------- run
def pct(a, b):
    return "%d（%.1f%%）" % (a, 100 * a / b) if b else "0"


def run():
    import fix_report  # noqa: F401  (Ctx via pooled)
    import pooled as P
    import refine_downstream_paper_eval as PE
    from qcover.generate import text_grounded as T
    from qcover.io import data as qdata
    rng = np.random.default_rng(SEED)
    RTS = list(PE.RETRIEVERS)
    RL = {rt: PE.LABEL[rt].replace("（补充）", "") for rt in RTS}
    qs = dev_questions()
    byid = {q["_id"]: q for q in qs}
    types = sorted({q["type"] for q in qs})
    data = qdata.load_retrieval_data("2wiki", verify=False)
    text = data["text_dict"]
    by_title = C.title_ids(text)
    ptitle = {k: T.title(v) for k, v in text.items()}
    by_norm = {}
    for k, v in ptitle.items():
        by_norm.setdefault(C.norm(v), k)
    idx0 = V.Index2(data["KG"])
    cx = P.ctx()
    rows, skipped = P.kg_rows("2wiki", cx, ("dev",), TOPN)
    right = cx.right(TOPN)
    R = runs()
    for lab in KG_LABELS:
        assert lab in rows, (lab, skipped)
    IX = {lab: V.Index2(R[lab]["kg"]) for lab in KG_LABELS}
    EI = {lab: EditIndex(R[lab]["edits"]) for lab in KG_LABELS}
    # per question: states, transitions
    st0 = {q["_id"]: q_state(q, idx0) for q in qs}
    st = {lab: {q["_id"]: q_state(q, IX[lab]) for q in qs} for lab in KG_LABELS}
    rt_ok = {}
    for lab in ("original",) + KG_LABELS:
        rt_ok[lab] = {q["_id"]: {rt: right(rows[lab].get(q["_id"]), q["_id"], rt) for rt in RTS} for q in qs}
    tr = {lab: {(qid, rt): transition(rt_ok["original"][qid][rt], rt_ok[lab][qid][rt]) for qid in byid for rt in RTS
                if rt_ok["original"][qid][rt] is not None and rt_ok[lab][qid][rt] is not None} for lab in KG_LABELS}
    L = ["# Failure 分析：批量 refine（2wiki dev 500）", "",
         "代码：`experiments/failure_dev.py`（离线）。**API 调用 0、费用 $0**（运行时拦截并计数全部联网连接，见文末）。只列数字，不作结论。"
         "只用 bench 中 dev 的 500 题；test 500 与 ext 不参与。", "",
         "- KG：(F) = batch_full F（按区域批量 refine；评测为修复后口径 `batch_nq.f_fixed`）；(F)-缺陷 = defect_q 2wiki Fd；N3 = batch_n3 2wiki（穷尽比对，无题）。",
         "- 对错：topN 10，五个检索器，最终口径（读者修正 + equiv-v1；对 = EM 或 equiv-v1 判对）。refine 前 = original KG。",
         "- 匹配：断链检查 v2（`chain_check_v2`：关系感知、词边界近似匹配、日期、按位置识别桥接实体）。",
         "- 证据状态（按题）：v2 关系感知分类；不存在的 evidence 全部是「两端有边、但关系名不含关键词」的题单列为「有边但关系不对」。", ""]
    # ------------------------------------------------ 2. trace (first table)
    facts = {}
    for q in qs:
        for ev in q["evidences"]:
            k = (C.norm(ev[0]), ev[1].strip().lower(), C.norm(ev[2]))
            if k not in facts:
                facts[k] = dict(ev=list(ev), qid=q["_id"], passage=ev_passage(ev, [t for t, _n in q["supporting_facts"]], by_title, by_norm))
    f0 = {k: ev_state(V.evidence2(idx0, f["ev"])) for k, f in facts.items()}
    traces = {}
    newly = {}
    for lab in KG_LABELS:
        Rr = R[lab]
        p2b = defaultdict(set)
        for b, ps in Rr["passages"].items():
            for t in ps:
                p2b[t].add(b)
        out, nw = {}, {}
        for k, f in facts.items():
            s1 = ev_state(V.evidence2(IX[lab], f["ev"]))
            if s1 == "exists":
                continue
            if f0[k] == "exists":
                nw[k] = s1
                continue
            bs = p2b.get(f["passage"], set()) if f["passage"] else set()
            c, det = trace(f["ev"], f["passage"], bs, Rr["bq"], EI[lab].candidates(f["ev"][0]), Rr["has_questions"])
            out[k] = (c, det, s1)
        traces[lab], newly[lab] = out, nw
    nf = len(facts)
    miss0 = sum(1 for v in f0.values() if v != "exists")
    L += ["## 汇总：缺失证据卡在哪一步（第 2 项 a–e）", "",
          "对象：dev 500 题的 evidence 事实（按规范化的 主语 / 关系 / 宾语 去重）共 %d 条；原始 KG 上不存在（含关系不对）%d 条。"
          "下表为 refine 后仍不存在（或关系不对）的事实，按「走得最远的一步」归类。" % (nf, miss0), "",
          "| 类别 | 对应优化方向 | %s |" % " | ".join(KG_LABELS), "|---|---|%s" % ("---|" * len(KG_LABELS))]
    for c in TRACE:
        cells = []
        for lab in KG_LABELS:
            n = len(traces[lab])
            m = sum(1 for v in traces[lab].values() if v[0] == c)
            cells.append("—（N3 无题，并入 c）" if c == "b" and not R[lab]["has_questions"] else pct(m, n))
        L.append("| %s | %s | %s |" % (TLAB[c], TDIR[c], " | ".join(cells)))
    L.append("| 合计（refine 后仍缺） | | %s |" % " | ".join(str(len(traces[lab])) for lab in KG_LABELS))
    L += ["", "d 的被拒原因（各 KG 的 d 类事实数）：", "", "| d 子类 | %s |" % " | ".join(KG_LABELS), "|---|%s" % ("---|" * len(KG_LABELS))]
    for s in DSUB:
        L.append("| %s | %s |" % (s, " | ".join(str(sum(1 for v in traces[lab].values() if v[0] == "d" and v[1]["sub"] == s)) for lab in KG_LABELS)))
    L += ["", "e 的子类：", "", "| e 子类 | %s |" % " | ".join(KG_LABELS), "|---|%s" % ("---|" * len(KG_LABELS))]
    for s in ("关系名不匹配", "实体名不匹配"):
        L.append("| %s | %s |" % (s, " | ".join(str(sum(1 for v in traces[lab].values() if v[0] == "e" and v[1]["sub"] == s)) for lab in KG_LABELS)))
    L += ["", "a 的子类：", "", "| a 子类 | %s |" % " | ".join(KG_LABELS), "|---|%s" % ("---|" * len(KG_LABELS))]
    for s in ("段落不在任何批次", "段落无法对应"):
        L.append("| %s | %s |" % (s, " | ".join(str(sum(1 for v in traces[lab].values() if v[0] == "a" and v[1]["why"] == s)) for lab in KG_LABELS)))
    L += ["", "| 其他计数 | %s |" % " | ".join(KG_LABELS), "|---|%s" % ("---|" * len(KG_LABELS)),
          "| 原始缺、refine 后存在 | %s |" % " | ".join(str(sum(1 for k in facts if f0[k] != "exists" and k not in traces[lab])) for lab in KG_LABELS),
          "| 原始存在、refine 后不存在（不计入 a–e） | %s |" % " | ".join(str(len(newly[lab])) for lab in KG_LABELS),
          "| 仍缺事实在 refine 后 KG 上：两端在但无边 / 有边但关系不对 / 缺端点 | %s |" % " | ".join(
              " / ".join(str(sum(1 for v in traces[lab].values() if v[2] == s)) for s in ("no_edge", "wrong_relation", "missing_end")) for lab in KG_LABELS),
          "", "判定规则：",
          "- 事实的段落：supporting_facts 的标题按小写、再按规范化名称对到语料段落；取标题等于（再退到 v2 近似匹配）主语的段落，否则标题匹配宾语的段落；都没有则「段落无法对应」。",
          "- 相关改动：强相关 = 改动三元组两端分别匹配主语与宾语（任一顺序；v2 名称规则）；弱相关 = 一端匹配主语、另一端不匹配宾语但与宾语至少共有一个词（去掉冠词、介词等停用词）。"
          "改动来自该 run 的任何批次。",
          "- 题目指向：题目答案与宾语匹配（v2 名称规则），且题目文本按顺序含主语的词；只看含该段落的批次中的题目。",
          "- 归类取走得最远的一步：有被接受的强相关改动 → 关系名都不含关键词为 e（关系名不匹配），否则为 d-其他（通过校验、关系匹配，写入后仍不在 KG）；"
          "只有被接受的弱相关改动 → e（实体名不匹配）；只有被拒的相关改动 → d，子类按第一条相关改动的状态；否则有题指向 → c；段落在批次中 → b；否则 → a。"
          "N3 无题：段落在批次中、无相关改动记为 c。",
          "- old_fact 判定：本 action space 中 old_fact 只决定已有边的关系是替换还是合并（合并后关系名为「旧; 新」），不会拒绝写入，计数为 0。", ""]
    # ------------------------------------------------ 1. transitions
    L += ["## 1. 题目层面", "", "### 1.1 refine 前后对错转移（按检索器；(题, 检索器) 对数）", "",
          "| KG | 检索器 | 对数 | %s |" % " | ".join(TRANS), "|---|---|---|%s" % ("---|" * len(TRANS))]
    for lab in KG_LABELS:
        for rt in RTS + ["全部"]:
            c = Counter(v for (qid, r), v in tr[lab].items() if rt == "全部" or r == rt)
            n = sum(c.values())
            L.append("| %s | %s | %d | %s |" % (lab, RL.get(rt, rt), n, " | ".join(pct(c[t], n) for t in TRANS)))
    L += ["", "### 1.2 按题型（五个检索器合计）", "", "| KG | 题型 | 题数 | 对数 | %s |" % " | ".join(TRANS), "|---|---|---|---|%s" % ("---|" * len(TRANS))]
    for lab in KG_LABELS:
        for t in types:
            c = Counter(v for (qid, r), v in tr[lab].items() if byid[qid]["type"] == t)
            n = sum(c.values())
            L.append("| %s | %s | %d | %d | %s |" % (lab, t, sum(1 for q in qs if q["type"] == t), n, " | ".join(pct(c[x], n) for x in TRANS)))
    L += ["", "### 1.3 「错→错」「对→错」的 (题, 检索器) 对：refine 后 KG 的证据状态", "",
          "| KG | 转移 | 检索器 | 对数 | %s |" % " | ".join(SLAB[s] for s in STATES), "|---|---|---|---|%s" % ("---|" * len(STATES))]
    for lab in KG_LABELS:
        for t in ("错→错", "对→错"):
            for rt in RTS + ["全部"]:
                ks = [qid for (qid, r), v in tr[lab].items() if v == t and (rt == "全部" or r == rt)]
                c = Counter(st[lab][qid][0] for qid in ks)
                L.append("| %s | %s | %s | %d | %s |" % (lab, t, RL.get(rt, rt), len(ks), " | ".join(pct(c[s], len(ks)) for s in STATES)))
    L += ["", "按题（至少一个检索器为「错→错」或「对→错」的题；题数）：", "", "| KG | 题数 | %s |" % " | ".join(SLAB[s] for s in STATES), "|---|---|%s" % ("---|" * len(STATES))]
    for lab in KG_LABELS:
        ks = sorted({qid for (qid, r), v in tr[lab].items() if v in ("错→错", "对→错")})
        c = Counter(st[lab][qid][0] for qid in ks)
        L.append("| %s | %d | %s |" % (lab, len(ks), " | ".join(pct(c[s], len(ks)) for s in STATES)))
    L += ["", "参照：原始 KG 上 dev 500 的证据状态：%s。" % "，".join("%s %d" % (SLAB[s], n) for s, n in Counter(v[0] for v in st0.values()).most_common()), "",
          "### 1.4 证据「完整」但仍答错：证据是否在检索结果中", "",
          "评测输出存有检索结果（`<检索器>_passages`）。Subgraph / ToG / SimpleGraph 存三元组：某条存储三元组同时含该 evidence 在 refine 后 KG 上一对命中节点的名称，"
          "记为检索到；HippoRAG / HippoRAG2 存段落：该 evidence 的段落（按标题）在存储段落中，记为检索到。", "",
          "| KG | 检索器 | 完整且答错的对数 | 全部 evidence 检索到（阅读模型答错） | 部分检索到 | 都没检索到 |", "|---|---|---|---|---|---|"]

    def retrieved(lab, qid, rt):
        q = byid[qid]
        stored = parse_list((rows[lab].get(qid) or {}).get(rt + "_passages"))
        _s, evs = st[lab][qid]
        got = []
        for ev, x in zip(q["evidences"], evs):
            if rt in PASSAGE_RT:
                p = ev_passage(ev, [t for t, _n in q["supporting_facts"]], by_title, by_norm)
                got.append(bool(p) and passage_retrieved(stored, ptitle[p]))
            else:
                got.append(triple_retrieved(stored, [(IX[lab].name[u], IX[lab].name[v]) for u, v in x["pairs"]]))
        return got
    ret = {}
    for lab in KG_LABELS:
        for rt in RTS + ["全部"]:
            ks = [(qid, r) for (qid, r), v in tr[lab].items() if v in ("错→错", "对→错") and st[lab][qid][0] == "complete" and (rt == "全部" or r == rt)]
            c = Counter()
            for qid, r in ks:
                g = ret.setdefault((lab, qid, r), retrieved(lab, qid, r))
                c["all" if g and all(g) else "none" if not any(g) else "some"] += 1
            L.append("| %s | %s | %d | %s | %s | %s |" % (lab, RL.get(rt, rt), len(ks), pct(c["all"], len(ks)), pct(c["some"], len(ks)), pct(c["none"], len(ks))))
    # ------------------------------------------------ 2. examples per class
    L += ["", "## 2. 缺失证据的流程追溯：各类随机 5 例（种子 %d）" % SEED, ""]
    for lab in KG_LABELS:
        L += ["### %s" % lab, ""]
        for c in TRACE:
            ks = sorted(k for k, v in traces[lab].items() if v[0] == c)
            if not ks:
                continue
            pick = sorted(rng.choice(len(ks), size=min(5, len(ks)), replace=False).tolist())
            L += ["**%s**（%d 条）" % (TLAB[c], len(ks)), ""]
            for j in pick:
                k = ks[j]
                f = facts[k]
                _c, det, s1 = traces[lab][k]
                L.append("- (%s)；题 %s；段落：%s；refine 后：%s" % (" | ".join(f["ev"]), f["qid"], ptitle.get(f["passage"], "—") if f["passage"] else "无法对应",
                                                                {"no_edge": "两端在但无边", "wrong_relation": "有边但关系不对", "missing_end": "缺端点"}[s1]))
                L += ["  - " + x for x in _detail(det, c)]
            L.append("")
    # ------------------------------------------------ 3. edits
    L += ["## 3. 改动层面（action space）", "", "### 3.1 改动类型", "",
          "本 action space 只有 insert 与 fix_relation 两种操作（`qcover.refine.batch`），二者都经 `_insert_edge` 写入：实体对原本无边 → 新增边；已有边 → "
          "关系替换（old_fact 判旧关系错）/ 关系合并（否则）/ 无变化（提议的关系已在边上，或该对已有反向边）。删除与节点替换不在 action space 中。", "",
          "| KG | 提出 | 被接受 | 新增边 | 关系替换 | 关系合并 | 删除 | 节点替换 | 接受但无变化 | 被拒 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for lab in KG_LABELS:
        es = R[lab]["edits"]
        acc = [e for e in es if e["status"] == "ok"]
        ef = Counter(edit_effect(e) for e in acc)
        L.append("| %s | %d | %d | %d | %d | %d | 0 | 0 | %d | %d |" % (lab, len(es), len(acc), ef["added"], ef["replace"], ef["merge"], ef["noop"], len(es) - len(acc)))
    L += ["", "按操作：", "", "| KG | 操作 | 提出 | 新增边 | 关系替换 | 关系合并 | 无变化 | 证据不符 | 超过改动上限 | 端点被改 | 其他被拒 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab in KG_LABELS:
        for op in ("insert", "fix_relation"):
            es = [e for e in R[lab]["edits"] if e.get("op") == op]
            ef = Counter(edit_effect(e) for e in es if e["status"] == "ok")
            rj = Counter(reject_reason(e["status"]) for e in es if e["status"] != "ok")
            L.append("| %s | %s | %d | %d | %d | %d | %d | %d | %d | %d | %d |" % (lab, op, len(es), ef["added"], ef["replace"], ef["merge"], ef["noop"], rj["证据不符"],
                                                                              rj["超过改动上限"], rj["端点被改"], rj["其他"]))
    L += ["", "其他被拒的状态：%s。" % "；".join("%s %s" % (lab, "，".join("%s %d" % kv for kv in Counter(e["status"] for e in R[lab]["edits"]
                                                                                                if e["status"] != "ok" and reject_reason(e["status"]) == "其他").most_common()) or "无")
                                                for lab in KG_LABELS), "",
          "### 3.2 「端点被改」被拒：各 KG 随机 20 条（种子 %d）" % SEED, ""]
    for lab in KG_LABELS:
        es = [e for e in R[lab]["edits"] if e["status"] == "endpoints_changed"]
        pick = sorted(rng.choice(len(es), size=min(20, len(es)), replace=False).tolist()) if es else []
        L += ["%s（共 %d 条）：" % (lab, len(es)), "", "| # | 批次 | 原三元组（target） | 提出的三元组 |", "|---|---|---|---|"]
        for n, j in enumerate(pick, 1):
            e = es[j]
            L.append("| %d | %s | %s | %s |" % (n, e["batch"], _esc(" \\| ".join(e.get("old") or ["—"])), _esc(" \\| ".join(e["triple"]))))
        L.append("")
    # 3.3 right -> wrong
    L += ["### 3.3 「对→错」的 (题, 检索器) 对：与该题 evidence 实体相关的被接受改动", "",
          "相关 = 改动三元组的一端与该题某条 evidence 的主语或宾语匹配（v2 名称规则）。挤进 top-k：Subgraph / ToG / SimpleGraph 的存储三元组中有一条同时含该改动两端名称；"
          "HippoRAG / HippoRAG2 存段落，不判。", "",
          "| KG | 对→错 对数 | 有相关改动的对 | 新增边（条次） | 其中在 top-k | 关系替换（条次） | 其中在 top-k | 关系合并（条次） | 其中在 top-k | 删除 | 节点替换 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    rw_lists = {}
    for lab in KG_LABELS:
        acc = [e for e in R[lab]["edits"] if e["status"] == "ok" and edit_effect(e) != "noop"]
        aix = EditIndex(acc)
        pairs = [(qid, r) for (qid, r), v in tr[lab].items() if v == "对→错"]
        cnt, topk, with_rel = Counter(), Counter(), 0
        lst = {}
        for qid, r in pairs:
            q = byid[qid]
            ents = {x for ev in q["evidences"] for x in (ev[0], ev[2])}
            rel_e = []
            for ent in ents:
                for e in aix.candidates(ent):
                    if (name_match(e["triple"][0], ent) or name_match(e["triple"][2], ent)) and e not in rel_e:
                        rel_e.append(e)
            stored = parse_list((rows[lab].get(qid) or {}).get(r + "_passages")) if r not in PASSAGE_RT else None
            with_rel += bool(rel_e)
            items = []
            for e in rel_e:
                kind = edit_effect(e)
                cnt[kind] += 1
                ink = None
                if stored is not None:
                    ink = triple_retrieved(stored, [(e["triple"][0], e["triple"][2])])
                    topk[kind] += ink
                items.append((e, kind, ink))
            lst[(qid, r)] = items
        rw_lists[lab] = lst
        L.append("| %s | %d | %d | %d | %d | %d | %d | %d | %d | 0 | 0 |" % (lab, len(pairs), with_rel, cnt["added"], topk["added"], cnt["replace"], topk["replace"],
                                                                         cnt["merge"], topk["merge"]))
    L += ["", "（各对的改动列表见 `examples_dev.md` 附录。）", ""]
    # ------------------------------------------------ 4. examples
    E = _examples(qs, byid, rng, R, IX, idx0, st, st0, tr, rows, rt_ok, RTS, RL, traces, facts, by_title, ptitle, rw_lists, EI)
    return L, E


def _esc(s):
    return str(s).replace("\n", " ")


def _tri(e):
    return "(%s)" % " | ".join(e["triple"])


def _edit_line(e):
    if e["status"] != "ok":
        return "%s %s [%s] → 被拒：%s（%s）" % (e["batch"], e.get("op"), _tri(e), reject_reason(e["status"]), e["status"])
    ups = "；".join("%s：%s → %s" % (u["mode"], u["old"], u["new"]) for u in e.get("relation_updates") or [])
    return "%s %s [%s] → 接受：%s%s" % (e["batch"], e.get("op"), _tri(e), edit_effect(e), "（%s）" % ups if ups else "")


def _detail(det, c):
    out = []
    if c in ("d", "e"):
        out.append("%s%s" % (det["sub"], "：" + det["why"] if det.get("why") else ""))
        out += [_edit_line(e) for e in det["edits"][:3]]
    elif c == "c" and det.get("questions"):
        out += ["指向的题（%s）：%s（答案：%s）" % (b, q, a) for b, q, a in det["questions"][:2]]
    elif c in ("b", "c"):
        out.append("含该段落的批次：%s" % "、".join(det["batches"][:4]))
    else:
        out.append(det["why"])
    return out


def _kg_triples(ix, x, k=5):
    ps = x["pairs"] or x["loose_pairs"]
    return [ix.relation(u, v) for u, v in ps[:k]]


def _examples(qs, byid, rng, R, IX, idx0, st, st0, tr, rows, rt_ok, RTS, RL, traces, facts, by_title, ptitle, rw_lists, EI):
    lab = "(F)"
    pool = sorted({qid for (qid, r), v in tr[lab].items() if v in ("错→错", "对→错")})
    pick = sorted(rng.choice(len(pool), size=min(30, len(pool)), replace=False).tolist())
    Rr = R[lab]
    p2b = defaultdict(set)
    for b, ps in Rr["passages"].items():
        for t in ps:
            p2b[t].add(b)
    E = ["# Failure 分析：人工核对材料（2wiki dev，(F)）", "",
         "从 (F) 上至少一个检索器为「错→错」或「对→错」的 %d 题中随机 30 题（种子 %d）。代码：`experiments/failure_dev.py`。" % (len(pool), SEED),
         "对错为最终口径（读者修正 + equiv-v1）；KG 中的相关三元组 = evidence 两端命中节点之间的边（关系感知优先，无则任意关系；最多 5 条）。", ""]
    for n, j in enumerate(pick, 1):
        qid = pool[j]
        q = byid[qid]
        E += ["## %d. %s（%s）" % (n, qid, q["type"]), "", "- 题目：%s" % q["question"], "- 答案：%s" % q["answer"],
              "- 证据状态：原始 KG %s → (F) %s" % (SLAB[st0[qid][0]], SLAB[st[lab][qid][0]])]
        for ev, x0, x1 in zip(q["evidences"], st0[qid][1], st[lab][qid][1]):
            k = (C.norm(ev[0]), ev[1].strip().lower(), C.norm(ev[2]))
            f = facts[k]
            E.append("- evidence (%s)：原始 %s → (F) %s；段落：%s" % (" | ".join(ev), ev_state(x0), ev_state(x1),
                                                                ptitle.get(f["passage"], "—") if f["passage"] else "无法对应"))
            E += ["  - 原始 KG：%s" % t for t in _kg_triples(idx0, x0)] or ["  - 原始 KG：无"]
            E += ["  - (F) KG：%s" % t for t in _kg_triples(IX[lab], x1)] or ["  - (F) KG：无"]
            if k in traces[lab]:
                c, det, _s1 = traces[lab][k]
                E.append("  - 追溯：%s" % TLAB[c])
                E += ["    - " + y for y in _detail(det, c)]
            bs = sorted(p2b.get(f["passage"], set())) if f["passage"] else []
            for b in bs[:2]:
                E.append("  - 所在批次 %s 的题目（%d 道）：" % (b, len(Rr["bq"].get(b, []))))
                E += ["    - %s（答案：%s）" % (qq, a) for qq, a in Rr["bq"].get(b, [])[:12]]
                rel = [e for e in EI[lab].candidates(ev[0]) if e["batch"] == b and related(e["triple"], ev)]
                E += ["    - 相关改动：" + _edit_line(e) for e in rel] or ["    - 相关改动：无"]
            if not bs:
                E.append("  - 所在批次：无")
        E += ["- 各检索器回答（原始 → (F)）："]
        for rt in RTS:
            a0 = (rows["original"].get(qid) or {}).get(rt + "short_answer", "")
            a1 = (rows[lab].get(qid) or {}).get(rt + "short_answer", "")
            E.append("  - %s：%s「%s」 → %s「%s」" % (RL[rt], _ok(rt_ok["original"][qid][rt]), _esc(str(a0).strip())[:120], _ok(rt_ok[lab][qid][rt]),
                                                    _esc(str(a1).strip())[:120]))
        E.append("")
    E += ["## 附录：「对→错」(题, 检索器) 对的相关改动列表", ""]
    for kg in ("(F)", "(F)-缺陷", "N3"):
        E += ["### %s" % kg, ""]
        for (qid, r), items in sorted(rw_lists[kg].items()):
            E.append("- %s %s（%s）：%s" % (qid, RL[r], byid[qid]["question"], "无相关改动" if not items else ""))
            for e, kind, ink in items[:8]:
                E.append("  - %s %s；%s" % (kind, _tri(e), "top-k 不判" if ink is None else ("在 top-k" if ink else "不在 top-k")))
            if len(items) > 8:
                E.append("  - …… 另 %d 条" % (len(items) - 8))
        E.append("")
    return E


def _ok(x):
    return "—" if x is None else ("对" if x else "错")


def main():
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with C.NetGuard() as g:
        L, E = run()
    L += ["## 运行", "", "联网连接尝试（LLM / embedding / 其他）：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "dev.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "examples_dev.md").write_text("\n".join(E) + "\n", encoding="utf-8")
    print("\n".join(L[:80]))
    print("API calls: %d" % g.calls)


if __name__ == "__main__":
    main()
