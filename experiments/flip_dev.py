"""Right -> wrong diagnosis of batch refine on 2wiki dev 500 (items 1-3 offline, no LLM / embedding call; item 4 a cost
estimate only). Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/flip_dev.py     # reports/failure/flip_dev.md, examples_flip_dev.md

KGs (F), (F)-defect, N3 as failure_dev (topN 10, final rule, chain_check_v2 matching). A (question, retriever) pair compares
the stored retrieval (<rt>_passages) on the original KG with the one on the refined KG.
- Triple retrievers (Subgraph, ToG, SimpleGraph): every stored entry is a KG edge rendered "(s, r, o)" / "s  r  o"; it is
  mapped back to the edge of its KG (edge_maps). An entry new after refine comes from an added edge (not an edge of the
  original KG), an edge whose relation was merged / replaced (relation differs from the original's), or an unchanged edge.
  An evidence is in the top-k when an entry's edge joins a node pair holding it (relation-aware, chain_check_v2) on the
  original or the refined KG (ev_pairs). Evidence edge rewritten: such an edge in the refined top-k whose relation differs
  from the original's.
- Passage retrievers (HippoRAG, HippoRAG2): entries are passages; an evidence is in the top-k when its passage (title) is.
Classes (classify, in order): right -> wrong -- A an evidence in the top-k before is not after (by what entered: added edge
/ rewritten edge / unchanged edge / nothing entered); B an evidence edge in the top-k after was rewritten; C the evidence
entries the same, other entries changed (an added edge touching an evidence entity among the new entries / none / no new
entry: order or length only); D the top-k identical (same entries, same order); E otherwise (an evidence entered).
wrong -> right: A an evidence entered the top-k (by the source of the entering evidence entry); B, C, D as above; E
otherwise (an evidence left).
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import chain_check as C  # noqa: E402
import chain_check_v2 as V  # noqa: E402
import failure_dev as FD  # noqa: E402

REP = FD.REP
SEED = config.seed()
KG_LABELS = FD.KG_LABELS
TRANS = FD.TRANS
TRIPLE_RT = ("SubgraphRetriever", "TogV3Retriever", "SimpleGraphRetriever")
SRC = ("added", "changed", "original")
SLAB = {"added": "新增边", "changed": "合并或替换过的边", "original": "未改动的原有边", "none": "无新条目", "unknown": "无法对应"}
CLS = ("A", "B", "C", "D", "E")
CLAB = {"对→错": {"A": "A. 证据被挤出", "B": "B. 证据边被改写", "C": "C. 证据不变、上下文变了", "D": "D. top-k 完全相同", "E": "E. 其他（证据新进入）"},
        "错→对": {"A": "A. 证据新进入 top-k", "B": "B. 证据边被改写", "C": "C. 证据不变、上下文变了", "D": "D. top-k 完全相同", "E": "E. 其他（证据被挤出）"}}
CSUB = {"rel_added": "新进入条目含与题目实体相关的新增边", "no_rel_added": "新进入条目不含与题目实体相关的新增边", "order": "无新条目（只有顺序或条数变化）"}


# ---------------------------------------------------------------- entries -> edges
def node_name(kg, n):
    return str(kg.nodes[n].get("id", n))


def edge_maps(kg):
    """{rendered entry: {(u, v)}} for the two renderings the retrievers store."""
    m = defaultdict(set)
    for u, v, a in kg.edges(data=True):
        s, o, r = node_name(kg, u), node_name(kg, v), str(a.get("relation", ""))
        m["(%s, %s, %s)" % (s, r, o)].add((u, v))
        m["%s  %s  %s" % (s, r, o)].add((u, v))
    return m


def edge_source(e, kg0, kg1):
    """added / changed / original for an edge (u, v) of the refined KG."""
    u, v = e
    if not kg0.has_edge(u, v):
        return "added"
    return "changed" if str(kg0.edges[u, v].get("relation", "")) != str(kg1.edges[u, v].get("relation", "")) else "original"


def entry_source(entry, m1, kg0, kg1):
    """The source of an entry of the refined top-k: the strongest of its edges (added > changed > original)."""
    es = m1.get(entry)
    if not es:
        return "unknown"
    ss = {edge_source(e, kg0, kg1) for e in es}
    return next(s for s in SRC if s in ss)


def entry_pairs(entry, m):
    return {frozenset(e) for e in m.get(entry, ())}


def ev_pairs(x0, x1):
    """Node pairs holding an evidence: relation-aware pairs on the original (x0) or the refined KG (x1)."""
    return {frozenset(p) for p in x0["pairs"]} | {frozenset(p) for p in x1["pairs"]}


def rewritten(pairs, kg0, kg1):
    """Some original edge joining a pair (either direction) has another relation on the refined KG."""
    for p in pairs:
        if len(p) != 2:
            continue
        u, v = tuple(p)
        for a, b in ((u, v), (v, u)):
            if kg0.has_edge(a, b) and kg1.has_edge(a, b) and str(kg0.edges[a, b].get("relation", "")) != str(kg1.edges[a, b].get("relation", "")):
                return True
    return False


def ev_in(entries, m, E):
    """Indices of the entries whose edge joins a pair of E."""
    return [i for i, x in enumerate(entries) if entry_pairs(x, m) & E]


# ---------------------------------------------------------------- classes
def strongest(srcs):
    s = set(srcs)
    return next((x for x in SRC if x in s), "none" if not s else "unknown")


def classify(trans, ev_before, ev_after, before, after, new_sources, rewritten, rel_added_new, gained_sources=(), passages=False):
    """-> (class, sub). ev_before / ev_after: per evidence, in the top-k; before / after: the entries (lists);
    new_sources: the sources of the entries new after; rewritten: rewritten evidence edges in the top-k after;
    rel_added_new: an added edge touching an evidence entity among the new entries; gained_sources: the sources of the
    evidence entries that entered."""
    lost = any(b and not a for b, a in zip(ev_before, ev_after))
    gained = any(a and not b for b, a in zip(ev_before, ev_after))
    first, other = (lost, gained) if trans == "对→错" else (gained, lost)
    if first:
        if passages:
            return "A", None
        return "A", strongest(new_sources) if trans == "对→错" else strongest(gained_sources)
    if rewritten and not passages:
        return "B", None
    if before == after:
        return "D", None
    if not other:
        if passages:
            return "C", None
        if not new_sources:
            return "C", "order"
        return "C", "rel_added" if rel_added_new else "no_rel_added"
    return "E", None


# ---------------------------------------------------------------- report helpers
def pct(a, b):
    return FD.pct(a, b)


def dist_line(xs, bins):
    """'mean m; share per bin' for counts xs; bins [(label, lo, hi)] (hi inclusive, None open)."""
    xs = list(xs)
    if not xs:
        return "—", ["—"] * len(bins)
    a = np.asarray(xs, dtype=float)
    return "%.2f" % a.mean(), ["%.1f%%" % (100 * np.mean([(lo <= x and (hi is None or x <= hi)) for x in xs])) for _l, lo, hi in bins]


def pair_records(byid, RTS, right, rows0, rows1, kg0, m0, kg1, m1, E, ents, evp, ptitle):
    """{(qid, retriever): record} of one refined KG against the original: transition, stored top-k before / after,
    entries gone / new, evidence in the top-k (eb / ea), new entries' sources, rewritten evidence edges, class."""
    out = {}
    for qid in byid:
        for rt in RTS:
            ra, rb = right(rows0.get(qid), qid, rt), right(rows1.get(qid), qid, rt)
            if ra is None or rb is None:
                continue
            tr = FD.transition(ra, rb)
            before = FD.parse_list((rows0.get(qid) or {}).get(rt + "_passages"))
            after = FD.parse_list((rows1.get(qid) or {}).get(rt + "_passages"))
            sb, sa = set(before), set(after)
            new = [x for x in after if x not in sb]
            gone = [x for x in before if x not in sa]
            rec = dict(tr=tr, before=before, after=after, new=new, gone=gone)
            if rt in TRIPLE_RT:
                eb = [bool(ev_in(before, m0, e)) for e in E[qid]]
                ea = [bool(ev_in(after, m1, e)) for e in E[qid]]
                nsrc = [entry_source(x, m1, kg0, kg1) for x in new]
                rw = []
                for e in E[qid]:
                    for i in ev_in(after, m1, e):
                        for (u, v) in m1[after[i]]:
                            if frozenset((u, v)) in e and edge_source((u, v), kg0, kg1) == "changed":
                                rw.append((after[i], str(kg0.edges[u, v].get("relation", "")), str(kg1.edges[u, v].get("relation", ""))))
                gsrc = [entry_source(after[i], m1, kg0, kg1) for k, e in enumerate(E[qid]) if ea[k] and not eb[k]
                        for i in ev_in(after, m1, e) if after[i] in new] if tr == "错→对" else []
                rel_add = any(s == "added" and any(FD.name_match(node_name(kg1, u), x) or FD.name_match(node_name(kg1, v), x)
                                                   for (u, v) in m1[n] for x in ents[qid]) for n, s in zip(new, nsrc))
                c, sub = classify(tr, eb, ea, before, after, nsrc, rw, rel_add, gsrc)
                rec.update(eb=eb, ea=ea, nsrc=nsrc, rw=rw, cls=c, sub=sub)
            else:
                tb = [C.norm(p.split(":", 1)[0]) for p in before]
                ta = [C.norm(p.split(":", 1)[0]) for p in after]
                eb = [C.norm(ptitle[p]) in tb for p in evp[qid]]
                ea = [C.norm(ptitle[p]) in ta for p in evp[qid]]
                c, sub = classify(tr, eb, ea, before, after, [], [], False, passages=True)
                rec.update(eb=eb, ea=ea, nsrc=[], rw=[], cls=c, sub=sub)
            out[(qid, rt)] = rec
    return out


def run():
    import pickle  # noqa: F401
    import pooled as P
    import refine_downstream_paper_eval as PE
    from qcover.generate import text_grounded as T
    from qcover.io import data as qdata
    rng = np.random.default_rng(SEED)
    RTS = list(PE.RETRIEVERS)
    RL = {rt: PE.LABEL[rt].replace("（补充）", "") for rt in RTS}
    qs = FD.dev_questions()
    byid = {q["_id"]: q for q in qs}
    data = qdata.load_retrieval_data("2wiki", verify=False)
    kg0 = data["KG"]
    text = data["text_dict"]
    by_title = C.title_ids(text)
    ptitle = {k: T.title(v) for k, v in text.items()}
    by_norm = {}
    for k, v in ptitle.items():
        by_norm.setdefault(C.norm(v), k)
    idx0 = V.Index2(kg0)
    m0 = edge_maps(kg0)
    cx = P.ctx()
    rows, skipped = P.kg_rows("2wiki", cx, ("dev",), FD.TOPN)
    right = cx.right(FD.TOPN)
    R = FD.runs()
    st0 = {q["_id"]: FD.q_state(q, idx0)[1] for q in qs}
    evp = {q["_id"]: list(dict.fromkeys(p for p in (FD.ev_passage(ev, [t for t, _n in q["supporting_facts"]], by_title, by_norm) for ev in q["evidences"])
                                        if p)) for q in qs}
    ents = {q["_id"]: {x for ev in q["evidences"] for x in (ev[0], ev[2])} for q in qs}
    res = {}
    rel_counts = {}
    for lab in KG_LABELS:
        kg1 = R[lab]["kg"]
        ix1 = V.Index2(kg1)
        m1 = edge_maps(kg1)
        st1 = {q["_id"]: FD.q_state(q, ix1)[1] for q in qs}
        E = {qid: [ev_pairs(a, b) for a, b in zip(st0[qid], st1[qid])] for qid in byid}
        # item 3: accepted edits touching the evidence entities, evidence edges rewritten
        acc = [e for e in R[lab]["edits"] if e["status"] == "ok" and FD.edit_effect(e) != "noop"]
        aix = FD.EditIndex(acc)
        rc = {}
        for qid in byid:
            seen, c = set(), Counter()
            for ent in ents[qid]:
                for e in aix.candidates(ent):
                    if id(e) in seen:
                        continue
                    if FD.name_match(e["triple"][0], ent) or FD.name_match(e["triple"][2], ent):
                        seen.add(id(e))
                        c[FD.edit_effect(e)] += 1
            c["ev_rewritten"] = int(rewritten(set().union(*E[qid]) if E[qid] else set(), kg0, kg1))
            rc[qid] = c
        rel_counts[lab] = rc
        res[lab] = pair_records(byid, RTS, right, rows["original"], rows[lab], kg0, m0, kg1, m1, E, ents, evp, ptitle)
    # ------------------------------------------------ report
    L = ["# 对→错成因诊断（2wiki dev 500）", "",
         "代码：`experiments/flip_dev.py`（离线）。**API 调用 0、费用 $0**（运行时拦截并计数全部联网连接，见文末；第 4 项只给费用估计）。只列数字，不作结论。", "",
         "- KG：(F)（评测为修复后口径 `batch_nq.f_fixed`）、(F)-缺陷、N3；对错与匹配口径同 `failure_dev`（topN 10，读者修正 + equiv-v1，断链检查 v2）。",
         "- top-k = 评测输出存储的检索结果（`<检索器>_passages`）。Subgraph / ToG / SimpleGraph 的每个条目都能按渲染格式对回其 KG 的边（original 与 refine 后全部对上）；"
         "新进入的条目按边的来源分：新增边（original KG 中没有这条边）、合并或替换过的边（关系名与 original 不同）、未改动的原有边。"
         "同一条边关系名被改后渲染文字不同，算一次换出加一次换入。",
         "- 证据在 top-k：某个条目的边连接该 evidence 的命中节点对（v2 关系感知；original 与 refine 后 KG 上的命中节点对取并集）。"
         "HippoRAG / HippoRAG2 存段落：evidence 的段落（按标题）在存储段落中；证据段落按题去重。", ""]
    bins_r = [("0", 0, 0), ("1–2", 1, 2), ("3–5", 3, 5), ("6–10", 6, 10), ("11+", 11, None)]
    bins_e = [("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3+", 3, None)]
    L += ["## 1. 检索结果的前后对比", "", "### 1.1 三元组检索器（Subgraph、ToG、SimpleGraph 合计；按检索器分列见 1.3）", "",
          "| KG | 转移 | 对数 | 被换掉条数 均值 | %s | 新进入：新增边 均值 | 合并 / 替换过的边 均值 | 原有边 均值 | 证据数 前 均值 | 证据数 后 均值 |" % " | ".join("换掉 " + b[0] for b in bins_r),
          "|---|---|---|---|%s---|---|---|---|---|" % ("---|" * len(bins_r))]
    for lab in KG_LABELS:
        for t in TRANS:
            ks = [v for (qid, rt), v in res[lab].items() if rt in TRIPLE_RT and v["tr"] == t]
            m, d = dist_line([len(v["gone"]) for v in ks], bins_r)
            src = lambda s: "%.2f" % np.mean([v["nsrc"].count(s) for v in ks]) if ks else "—"  # noqa: E731
            L.append("| %s | %s | %d | %s | %s | %s | %s | %s | %.2f | %.2f |" % (lab, t, len(ks), m, " | ".join(d), src("added"), src("changed"), src("original"),
                                                                            np.mean([sum(v["eb"]) for v in ks]) if ks else 0, np.mean([sum(v["ea"]) for v in ks]) if ks else 0))
    L += ["", "证据数（前 → 后）分布，三元组检索器：", "", "| KG | 转移 | %s | %s |" % (" | ".join("前 " + b[0] for b in bins_e), " | ".join("后 " + b[0] for b in bins_e)),
          "|---|---|%s" % ("---|" * (2 * len(bins_e)))]
    for lab in KG_LABELS:
        for t in TRANS:
            ks = [v for (qid, rt), v in res[lab].items() if rt in TRIPLE_RT and v["tr"] == t]
            L.append("| %s | %s | %s | %s |" % (lab, t, " | ".join(dist_line([sum(v["eb"]) for v in ks], bins_e)[1]), " | ".join(dist_line([sum(v["ea"]) for v in ks], bins_e)[1])))
    L += ["", "### 1.2 段落检索器（HippoRAG、HippoRAG2 合计）", "",
          "| KG | 转移 | 对数 | 被换掉段落数 均值 | %s | 证据段落数 前 均值 | 证据段落数 后 均值 | %s | %s |" % (
              " | ".join("换掉 " + b[0] for b in bins_r), " | ".join("前 " + b[0] for b in bins_e), " | ".join("后 " + b[0] for b in bins_e)),
          "|---|---|---|---|%s---|---|%s" % ("---|" * len(bins_r), "---|" * (2 * len(bins_e)))]
    for lab in KG_LABELS:
        for t in TRANS:
            ks = [v for (qid, rt), v in res[lab].items() if rt not in TRIPLE_RT and v["tr"] == t]
            m, d = dist_line([len(v["gone"]) for v in ks], bins_r)
            L.append("| %s | %s | %d | %s | %s | %.2f | %.2f | %s | %s |" % (lab, t, len(ks), m, " | ".join(d), np.mean([sum(v["eb"]) for v in ks]) if ks else 0,
                                                                          np.mean([sum(v["ea"]) for v in ks]) if ks else 0,
                                                                          " | ".join(dist_line([sum(v["eb"]) for v in ks], bins_e)[1]),
                                                                          " | ".join(dist_line([sum(v["ea"]) for v in ks], bins_e)[1])))
    L += ["", "### 1.3 按检索器（均值）", "", "| KG | 检索器 | 转移 | 对数 | 被换掉 | 新进入：新增边 | 合并 / 替换过 | 原有边 | 证据数 前 | 证据数 后 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for lab in KG_LABELS:
        for rt in RTS:
            for t in TRANS:
                ks = [v for (qid, r), v in res[lab].items() if r == rt and v["tr"] == t]
                if not ks:
                    continue
                f = lambda g: "%.2f" % np.mean([g(v) for v in ks])  # noqa: E731
                tri = rt in TRIPLE_RT
                L.append("| %s | %s | %s | %d | %s | %s | %s | %s | %s | %s |" % (lab, RL[rt], t, len(ks), f(lambda v: len(v["gone"])),
                                                                             f(lambda v: v["nsrc"].count("added")) if tri else "—",
                                                                             f(lambda v: v["nsrc"].count("changed")) if tri else "—",
                                                                             f(lambda v: v["nsrc"].count("original")) if tri else "—",
                                                                             f(lambda v: sum(v["eb"])), f(lambda v: sum(v["ea"]))))
    # 2. classes
    L += ["", "## 2. 对→错与错→对的归类", "",
          "每对按顺序归入一类（规则见文首代码说明）：对→错 —— A 证据被挤出（refine 前在 top-k 的某条证据 refine 后不在；再按新进入条目中最强的来源分：新增边 > 合并或替换过的边 > 原有边）；"
          "B 证据边被改写（refine 后 top-k 中的证据边关系名与 original 不同）；C 证据不变、其他条目变化（再分：新进入条目里有 / 没有 一端匹配该题 evidence 实体的新增边；"
          "或没有新条目、只有顺序或条数变化）；D top-k 完全相同（条目与顺序都相同）；E 其他（只有证据新进入）。"
          "错→对 —— A 证据新进入 top-k（按新进入的证据条目来源分）；B、C、D 同上；E 其他（只有证据被挤出）。段落检索器不分 B 与子类。", ""]
    for t in ("对→错", "错→对"):
        L += ["### %s" % t, "", "| KG | 检索器 | 对数 | %s |" % " | ".join(CLAB[t][c] for c in CLS), "|---|---|---|%s" % ("---|" * len(CLS))]
        for lab in KG_LABELS:
            for rt in RTS + ["全部"]:
                ks = [v for (qid, r), v in res[lab].items() if v["tr"] == t and (rt == "全部" or r == rt)]
                c = Counter(v["cls"] for v in ks)
                L.append("| %s | %s | %d | %s |" % (lab, RL.get(rt, rt), len(ks), " | ".join(pct(c[x], len(ks)) for x in CLS)))
        L += ["", "子类（三元组检索器合计）：", "", "| KG | 类 | 子类 | 对数 |", "|---|---|---|---|"]
        for lab in KG_LABELS:
            ks = [v for (qid, r), v in res[lab].items() if v["tr"] == t and r in TRIPLE_RT]
            for c in ("A", "C"):
                sc = Counter(v["sub"] for v in ks if v["cls"] == c)
                for s, n in sorted(sc.items(), key=lambda kv: -kv[1]):
                    L.append("| %s | %s | %s | %d |" % (lab, CLAB[t][c], (("取代它的是" if t == "对→错" else "进入的证据条目来自") + SLAB[s]) if c == "A" else CSUB[s], n))
        L.append("")
        bs = [(lab, qid, r, v) for lab in KG_LABELS for (qid, r), v in sorted(res[lab].items()) if v["tr"] == t and v["cls"] == "B"]
        if bs:
            L += ["%s B 类的证据边改写（改写前 → 后的关系名）：" % t, "", "| KG | 题 | 检索器 | 关系名（前 → 后） |", "|---|---|---|---|"]
            for lab, qid, r, v in bs:
                L.append("| %s | %s | %s | %s |" % (lab, qid, RL[r], "；".join(sorted({"%s → %s" % (a, b) for _x, a, b in v["rw"]}))))
            L.append("")
        ds = [(lab, qid, r) for lab in KG_LABELS for (qid, r), v in sorted(res[lab].items()) if v["tr"] == t and v["cls"] == "D"]
        L += ["%s D 类（top-k 完全相同）：%s。" % (t, "；".join("%s %s %s" % x for x in ds) if ds else "无"), ""]
    # 3. edits
    L += ["## 3. 改动类型与翻转的关联", "",
          "每道题：与其 evidence 实体相关的被接受改动数（改动三元组一端与 evidence 的主语或宾语匹配，v2 名称规则；新增边、关系合并、关系替换分开；"
          "「无变化」不计）。按 (题, 检索器) 对的转移汇总（同一题在各检索器上各计一次）。单词实体（如 American）会匹配大量改动。", "",
          "| KG | 转移 | 对数 | 新增边 均值 | 中位数 | 为 0 的占比 | 关系合并 均值 | 中位数 | 为 0 的占比 | 关系替换 均值 | 为 0 的占比 | 证据边本身被合并或替换的占比 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab in KG_LABELS:
        for t in TRANS:
            ks = [rel_counts[lab][qid] for (qid, r), v in res[lab].items() if v["tr"] == t]
            g = lambda k: np.asarray([c[k] for c in ks], dtype=float)  # noqa: E731
            L.append("| %s | %s | %d | %.2f | %.0f | %.1f%% | %.2f | %.0f | %.1f%% | %.2f | %.1f%% | %.1f%% |" % (
                lab, t, len(ks), g("added").mean(), np.median(g("added")), 100 * np.mean(g("added") == 0), g("merge").mean(), np.median(g("merge")),
                100 * np.mean(g("merge") == 0), g("replace").mean(), 100 * np.mean(g("replace") == 0), 100 * np.mean(g("ev_rewritten") > 0)))
    L += ["", "按题（每题一次；题的转移按五个检索器中「对→错」/「错→对」是否出现分组：只有对→错、只有错→对、两者都有、都没有）：", "",
          "| KG | 组 | 题数 | 新增边 均值 | 关系合并 均值 | 关系替换 均值 | 证据边本身被合并或替换的题数 |", "|---|---|---|---|---|---|---|"]
    for lab in KG_LABELS:
        grp = {}
        for qid in byid:
            ts = {res[lab][(qid, r)]["tr"] for r in RTS if (qid, r) in res[lab]}
            grp[qid] = "两者都有" if {"对→错", "错→对"} <= ts else "只有对→错" if "对→错" in ts else "只有错→对" if "错→对" in ts else "都没有"
        for gname in ("只有对→错", "只有错→对", "两者都有", "都没有"):
            ids = [q for q in byid if grp[q] == gname]
            g = lambda k: np.mean([rel_counts[lab][q][k] for q in ids]) if ids else 0  # noqa: E731
            L.append("| %s | %s | %d | %.2f | %.2f | %.2f | %s |" % (lab, gname, len(ids), g("added"), g("merge"), g("replace"),
                                                                 pct(sum(1 for q in ids if rel_counts[lab][q]["ev_rewritten"]), len(ids))))
    # 4. estimate
    L += ["", "## 4. 反事实评测：费用估计（未运行）", ""] + estimate_lines(R, rows)
    E = examples(res, byid, rng, RL, RTS, rows)
    return L, E


def estimate_lines(R, rows):
    """Item 4: two KGs on dev 500, final protocol; from the N3 dev evaluation's records (same protocol, five retrievers)."""
    import batch_full as BF
    import batch_n3 as N3
    import refine_downstream_paper_eval as PE
    import text_grounded_generate as TG
    d = N3.eval_dir("2wiki", "dev", FD.TOPN)
    att = d / "attempts.jsonl"
    n = cached = pin = pout = 0
    for line in open(att, encoding="utf-8"):
        a = json.loads(line)
        n += 1
        cached += bool(a.get("cached"))
        u = a.get("usage") or {}
        pin += int(u.get("prompt_tokens") or 0)
        pout += int(u.get("completion_tokens") or 0)
    actual = BF.cost_of([(att, PE.READER_ENV)])
    pi, po = TG._price(PE.READER_ENV)
    full = (pin * pi + pout * po) / 1e6
    import defect_full as DF
    out = DF.BASE                                   # (F)-defect: 2wiki only, dev + ext + test (2447 questions)
    post = BF.cost_of([(p, PE.READER_ENV) for p in out.glob("post10/reader_fix*/attempts.jsonl")] + [(p, "QCOVER_JUDGE") for p in out.glob("post10/equiv*/attempts.jsonl")])
    acc = [e for e in R["(F)"]["edits"] if e["status"] == "ok"]
    ef = Counter(FD.edit_effect(e) for e in acc)
    share = 500 / 2447
    return ["- 两张 KG：从 original 出发，按 (F) 的批次顺序重放被接受改动：① 只新增边 —— 只写 write 结果为「新增边」的改动（%d 条），不做合并与替换；"
            "② 只合并与替换 —— 只写关系合并（%d）与替换（%d）的结果，不新增边。边向量：新增边与改写后关系的文本与 (F) 相同，走缓存。" % (ef["added"], ef["merge"], ef["replace"]),
            "- 参照：N3 在 dev 500 上的同口径评测（五个检索器，topN 10）记录：调用 %d 次，其中缓存命中 %d 次（%.1f%%）；实际花费 $%.4f；"
            "若全部不命中缓存（记录的全部 token × 阅读模型单价）$%.4f。读者修正 + equiv-v1 参照 (F)-缺陷（dev + ext + test 共 2447 题）$%.4f，按题数折到 dev 500 约 $%.4f。" % (
                n, cached, 100 * cached / max(n, 1), actual, full, post, post * share),
            "- 估计（每张 KG）：评测 $%.4f（按 N3 dev 的实际缓存命中）至 $%.4f（不命中缓存）；读者修正 + equiv-v1 约 $%.4f。" % (actual, full, post * share),
            "- **两张合计：约 $%.4f，上限 $%.4f**；构图与向量离线（缓存），不另计。按「一次一个评测、48 workers」运行。" % (2 * (actual + post * share), 2 * (full + post * share)), ""]


def _short(row, rt):
    return FD._esc(str((row or {}).get(rt + "short_answer", "")).strip())[:100]


def examples(res, byid, rng, RL, RTS, rows):
    E = ["# 对→错成因诊断：各类随机 5 例（2wiki dev，种子 %d）" % SEED, "",
         "代码：`experiments/flip_dev.py`。每例列出题目、refine 前后 top-k 的差异（换出 / 换入的条目，换入条目标出来源；最多各 8 条）、证据在 top-k 的情况、前后回答。", ""]
    for lab in KG_LABELS:
        E += ["## %s" % lab, ""]
        for t in ("对→错", "错→对"):
            for c in CLS:
                ks = sorted(k for k, v in res[lab].items() if v["tr"] == t and v["cls"] == c)
                if not ks:
                    continue
                pick = sorted(rng.choice(len(ks), size=min(5, len(ks)), replace=False).tolist())
                E += ["### %s · %s（%d 对）" % (t, CLAB[t][c], len(ks)), ""]
                for j in pick:
                    qid, rt = ks[j]
                    v = res[lab][(qid, rt)]
                    q = byid[qid]
                    E += ["- **%s · %s**（%s）：%s（答案：%s）" % (qid, RL[rt], q["type"], q["question"], q["answer"]),
                          "  - 子类：%s；证据在 top-k：前 %s → 后 %s；top-k 条数 %d → %d" % (
                              (SLAB.get(v["sub"]) or CSUB.get(v["sub"]) or "—") if v["sub"] else "—", v["eb"], v["ea"], len(v["before"]), len(v["after"]))]
                    E += ["  - 换出：%s" % FD._esc(x)[:200] for x in v["gone"][:8]]
                    if len(v["gone"]) > 8:
                        E.append("  - 换出另 %d 条" % (len(v["gone"]) - 8))
                    srcs = v["nsrc"] or [None] * len(v["new"])
                    E += ["  - 换入%s：%s" % ("（%s）" % SLAB[s] if s else "", FD._esc(x)[:200]) for x, s in list(zip(v["new"], srcs))[:8]]
                    if len(v["new"]) > 8:
                        E.append("  - 换入另 %d 条" % (len(v["new"]) - 8))
                    for x, a, b in v["rw"][:3]:
                        E.append("  - 证据边改写：%s → %s（%s）" % (a, b, FD._esc(x)[:150]))
                    E.append("  - 回答：original「%s」 → %s「%s」" % (_short(rows["original"].get(qid), rt), lab, _short(rows[lab].get(qid), rt)))
                E.append("")
    return E


def main():
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with C.NetGuard() as g:
        L, E = run()
    L += ["## 运行", "", "联网连接尝试（LLM / embedding / 其他）：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "flip_dev.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "examples_flip_dev.md").write_text("\n".join(E) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("API calls: %d" % g.calls)


if __name__ == "__main__":
    main()
