"""Chain check v2 (2wiki bench 1000; offline, no LLM / embedding call). Numbers only.

    PYTHONPATH=src:third_party python experiments/chain_check_v2.py       # reports/chain_check/2wiki_v2.md, examples_v2.md

The v1 classifier (chain_check) corrected:
a. relation-aware: an edge counts for an evidence only when its relation name has one of the keywords of the evidence's
   relation (REL_KEYWORDS; a keyword matches at the start of a word of the normalised relation name); the any-relation
   reading is reported beside it.
b. approximate names on word boundaries: the shorter name's words are consecutive words of the longer one, and the
   shorter has at least 2 words or at least half the longer one's words.
c. the approximate candidates are kept beside exact matches (edges are looked for from both; which kind hit is kept).
d. compositional / inference: the bridge is positional (the object of an evidence and the subject of the next), the
   names may differ; the chain compares the nodes the two sides matched. bridge_comparison keeps v1's name rule.
e. dates: an entity that parses to (year, month, day) also matches the nodes whose names parse to the same.
f. the v1 -> v2 class transitions.
Then v1's steps 2-5 with v2, the fixed / batch placement cross, why needed passages are in no N1 batch, a title-entity
assignment of the passages to the B* regions, and the duplicate entity names of the KG.
"""
from __future__ import annotations

import json
import os
import pickle
import re
import sys
from collections import Counter

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import chain_check as C  # noqa: E402

REP = C.REP
SEED = C.SEED
BROKEN = C.BROKEN
CLASSES = C.CLASSES
LAB = C.LAB
POSITIONAL = ("compositional", "inference")
MAX_PASSAGES, MAX_WORDS = 6, 1500                         # the B* question contexts' (check.select_passages)

# keywords per 2wiki evidence relation (a keyword matches at the start of a word of the edge's relation name)
REL_KEYWORDS = {
    "director": ["direct"],
    "date of birth": ["born", "birth"],
    "date of death": ["died", "death", "dead", "passed away"],
    "father": ["father", "son of", "daughter of", "born to", "child of", "sired"],
    "mother": ["mother", "son of", "daughter of", "born to", "child of", "parent"],
    "spouse": ["marri", "marry", "spouse", "wife", "husband", "consort", "wed"],
    "child": ["son", "daughter", "child", "father", "mother", "parent"],
    "sibling": ["brother", "sister", "sibling"],
    "place of birth": ["born", "birth", "native"],
    "place of death": ["died", "death"],
    "place of burial": ["buried", "burial", "interred", "grave", "tomb"],
    "country of citizenship": ["citizen", "nationality", "national"],
    "country of origin": ["origin", "country", "nationality"],
    "country": ["located", "country", "situated", "part of"],
    "publication date": ["release", "publish", "premier", "aired", "debut", "issued"],
    "inception": ["found", "establish", "launch", "creat", "start", "incept", "form"],
    "composer": ["compos", "score", "music"],
    "performer": ["perform", "sung", "sing", "song by", "record", "artist"],
    "educated at": ["educat", "studied", "graduat", "attend", "alumn", "degree"],
    "employer": ["work", "employ", "taught", "teach", "professor"],
    "award received": ["award", "won", "win", "prize", "honor", "honour", "receiv"],
    "cause of death": ["died", "death", "cause"],
    "producer": ["produc"],
    "founded by": ["found", "establish", "creat"],
    "publisher": ["publish"],
    "place of detention": ["detain", "imprison", "prison", "jail"],
    "editor": ["edit"],
}
MONTHS = {m: i + 1 for i, m in enumerate(("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
                                          "november", "december"))}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})


# ---------------------------------------------------------------- matching v2
def words(s):
    return C.norm(s).split()


def rel_norm(r):
    return " ".join(re.sub(r"[^\w\s]|_", " ", str(r).lower()).split())


def keywords(rel):
    return REL_KEYWORDS.get(rel.strip().lower()) or words(rel)


def rel_ok(rel, kg_rel):
    """Does a KG relation name carry one of the evidence relation's keywords (at a word start)?"""
    r = " " + rel_norm(kg_rel)
    return any(" " + k in r for k in keywords(rel))


def parse_date(s):
    """(year, month, day) with None for a missing part, or None: "20 March 851", "March 20, 851", "1955", "1955-03-20"."""
    t = C.norm(s)
    m = re.fullmatch(r"(\d{3,4}) (\d{1,2}) (\d{1,2})", t)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    ws = t.split()
    if not ws or len(ws) > 4:
        return None
    y = mo = d = None
    for w in ws:
        if w in MONTHS and mo is None:
            mo = MONTHS[w]
        elif w.isdigit() and len(w) in (3, 4) and y is None:
            y = int(w)
        elif w.isdigit() and len(w) <= 2 and d is None:
            d = int(w)
        elif w in ("ad", "ce", "bc", "bce", "c", "circa"):
            continue
        else:
            return None
    return (y, mo, d) if y is not None else None


def contains(short, long_):
    """short's words are consecutive words of long_."""
    n = len(short)
    return any(long_[i:i + n] == short for i in range(len(long_) - n + 1))


class Index2(C.Index):
    """C.Index with word-boundary approximate matching, exact and approximate kept together, and date matching."""

    def __init__(self, kg):
        super().__init__(kg)
        self.toks = {k: k.split() for k, _n in self.names}
        self.post = {}
        for k in self.toks:
            for w in set(self.toks[k]):
                self.post.setdefault(w, set()).add(k)
        self.dates = {}
        for k, nodes in self.names:
            d = parse_date(k)
            if d:
                self.dates.setdefault(d, []).extend(nodes)
        self._c2 = {}

    def match2(self, ent):
        """{exact: [..], approx: [..], date: [..]} (nodes; a node in one list only, exact first)."""
        k = C.norm(ent)
        if k in self._c2:
            return self._c2[k]
        out = dict(exact=list(self.exact.get(k, [])) if k else [], approx=[], date=[])
        tw = k.split()
        seen = set(out["exact"])
        if tw:
            cands = set().union(*(self.post.get(w, set()) for w in set(tw)))
            for nm in cands:
                if nm == k:
                    continue
                nw = self.toks[nm]
                short, long_ = (tw, nw) if len(tw) <= len(nw) else (nw, tw)
                if (len(short) >= 2 or len(short) / len(long_) >= 0.5) and contains(short, long_):
                    for n in self.exact[nm]:
                        if n not in seen:
                            seen.add(n)
                            out["approx"].append(n)
        d = parse_date(k)
        if d:
            for n in self.dates.get(d, []):
                if n not in seen:
                    seen.add(n)
                    out["date"].append(n)
        self._c2[k] = out
        return out

    def rel(self, u, v):
        kg = self.kg
        return kg.edges[u, v].get("relation", "") if kg.has_edge(u, v) else kg.edges[v, u].get("relation", "")


def kind_of(m, n):
    return "exact" if n in m["exact"] else "approx" if n in m["approx"] else "date"


def evidence2(idx, ev):
    """dict(status: exists / no_edge / missing_end under the relation-aware rule, loose: the same for any relation,
    pairs (relation-aware), loose_pairs, the matches, hit kinds of the pairs)."""
    s, r, o = ev
    ms, mo = idx.match2(s), idx.match2(o)
    sn = ms["exact"] + ms["approx"] + ms["date"]
    on = mo["exact"] + mo["approx"] + mo["date"]
    ons = set(on)
    loose = [(u, v) for u in sn for v in idx.adj.get(u, ()) if v in ons]
    pairs = [(u, v) for u, v in loose if rel_ok(r, idx.rel(u, v))]
    end = not sn or not on
    return dict(status="missing_end" if end else "exists" if pairs else "no_edge",
                loose="missing_end" if end else "exists" if loose else "no_edge", other_relation=bool(loose) and not pairs,
                s_m=ms, o_m=mo, s_nodes=sn, o_nodes=on, pairs=pairs, loose_pairs=loose,
                hits=Counter((kind_of(ms, u), kind_of(mo, v)) for u, v in pairs))


def bridges2(q):
    """[(evidence index on the object side, evidence index on the subject side)]: positional for compositional /
    inference, v1's name rule otherwise."""
    evs = q.get("evidences") or []
    if q.get("type") in POSITIONAL:
        return [(i, i + 1) for i in range(len(evs) - 1)]
    out = []
    for _b, (oi, si) in C.bridges([list(e) for e in evs]).items():
        out += [(i, j) for i in oi for j in si if i != j]
    return out


def classify2(q, idx, loose=False):
    """-> (class, [evidence dicts], {(i, j): nodes in common or None})."""
    evs = [list(e) for e in q.get("evidences") or []]
    st = [evidence2(idx, e) for e in evs]
    key, pk = ("loose", "loose_pairs") if loose else ("status", "pairs")
    meet = {}
    if not st or all(not x["s_nodes"] and not x["o_nodes"] for x in st):
        return "undecidable", st, meet
    ok = [x[key] == "exists" for x in st]
    if q.get("type") == "comparison":
        return ("complete" if all(ok) else "missing_fact"), st, meet
    br = bridges2(q)
    for i, j in br:
        if ok[i] and ok[j]:
            meet[(i, j)] = {v for _u, v in st[i][pk]} & {u for u, _v in st[j][pk]}
        else:
            meet[(i, j)] = None
    if all(ok):
        return ("split" if any(m is not None and not m for m in meet.values()) else "complete"), st, meet
    bad = [i for i, x in enumerate(ok) if not x]
    linked = all(any((i == a and ok[b]) or (i == b and ok[a]) for a, b in br) for i in bad)
    if any(ok) and all(st[i][key] == "no_edge" for i in bad) and linked:
        return "missing_bridge_edge", st, meet
    return "missing_fact", st, meet


# ---------------------------------------------------------------- regions, sources, title entities
def region_ctx():
    """B* regions (batch_full.setup) with what steps 3-4 need."""
    import batch_full as BF
    from qcover.refine.passages import TripleSources
    S = BF.setup()
    data = S["data"]
    src = TripleSources(data, dataset=BF.DATASET).sources   # 2wiki; hotpotqa under hotpot_full.patch
    edge_reg = {}
    for r, es in S["tri"].items():
        for e in es:
            edge_reg.setdefault(e, set()).add(r)
    by_pass = {}
    for e, ts in enumerate(src):
        for t in ts:
            by_pass.setdefault(t, []).append(e)
    over = set()
    text = data["text_dict"]
    for r, es in S["tri"].items():
        ps = {t for e in es for t in src[e] if t in text}
        if len(ps) > MAX_PASSAGES or sum(len(text[t].split()) for t in ps) > MAX_WORDS:
            over.add(r)
    items = [dict(it, key="N1" + it["key"][1:]) for it in BF.items(S, "F")]
    return dict(S=S, src=src, edge_reg=edge_reg, by_pass=by_pass, over=over, items=items,
                with_batch={it["meta"]["region"] for it in items})


def why_outside(t, R, text):
    """Why a needed passage is in no N1 batch."""
    if t is None:
        return "a_title_missing"
    es = R["by_pass"].get(t, [])
    if not es:
        return "c_no_source"
    regs = set().union(*(R["edge_reg"].get(e, set()) for e in es))
    if not regs:
        return "b_hub_or_cut"
    if regs & R["over"]:
        return "b_over_cap"
    if not regs & R["with_batch"]:
        return "b_other_region_no_batch"
    return "b_other_not_focus"


def title_regions(R, text, idx):
    """{passage id: region / 'hub' / 'no_match' / 'no_region'} by the passage's title entity (an entity node named as the
    title, the one whose file_id is the passage first)."""
    from qcover.generate import text_grounded as T
    S = R["S"]
    pos, lab, H = S["pos"], S["lab"], S["G"]["H"]
    out = {}
    for t, x in text.items():
        nodes = idx.exact.get(C.norm(T.title(x)), [])
        if not nodes:
            out[t] = "no_match"
            continue
        nodes = sorted(nodes, key=lambda n: idx.kg.nodes[n].get("file_id") != t)
        i = pos.get(nodes[0])
        if i is None:
            out[t] = "no_region"
        elif H[i]:
            out[t] = "hub"
        elif lab[i] >= 0:
            out[t] = int(lab[i])
        else:
            out[t] = "no_region"
    return out


def dup_groups(kg):
    """Entity nodes whose names are equal after lowercase / punctuation to spaces / spaces collapsed (no bracket rule)."""
    g = {}
    for n, a in kg.nodes(data=True):
        if a.get("type", "entity") == "passage":
            continue
        k = " ".join(re.sub(r"[^\w\s]|_", " ", str(a.get("id", n)).lower()).split())
        g.setdefault(k, []).append(n)
    return [v for k, v in g.items() if k and len(v) > 1]


# ---------------------------------------------------------------- report
def dist(a):
    a = np.asarray(a, dtype=float)
    return "均值 %.1f，中位数 %.0f，p90 %.0f，最大 %.0f" % (a.mean(), np.median(a), np.percentile(a, 90), a.max()) if len(a) else "—"


def run():
    from qcover.io import data as qdata
    pct = C.pct
    qs = C.bench()
    byid = {q["_id"]: q for q in qs}
    data = qdata.load_retrieval_data("2wiki", verify=False)
    text = data["text_dict"]
    idx1, idx = C.Index(data["KG"]), Index2(data["KG"])
    v1 = {q["_id"]: C.classify(q, idx1)[0] for q in qs}
    res = {q["_id"]: classify2(q, idx) for q in qs}
    v2 = {i: r[0] for i, r in res.items()}
    v2l = {q["_id"]: classify2(q, idx, loose=True)[0] for q in qs}
    types = sorted({q["type"] for q in qs})
    L = ["# 断链检查 v2（2wiki bench 1000：dev 500 + test 500）", "",
         "代码：`experiments/chain_check_v2.py`（离线；v1 为 `experiments/chain_check.py`，结果见 `2wiki.md`）。**API 调用 0、费用 $0**（运行时拦截并计数全部联网连接，见文末）。"
         "只列数字，不作结论。", "",
         "## 0. 分类器修正", "",
         "- a. 关系感知：KG 边的关系名（小写、标点与下划线改空格）在某个词的开头命中该 evidence 关系的一个关键词，才算「存在」；「任意关系」为宽松口径，并列报告。",
         "- b. 近似匹配：按词边界——较短一方的词是较长一方中连续的词；较短一方至少 2 个词，或至少占较长一方词数的 50%。",
         "- c. 有精确匹配时也保留近似候选：找边时用 精确 ∪ 近似 ∪ 日期，记录命中的是哪一种。",
         "- d. 桥接实体：compositional / inference 按位置（前一条 evidence 的宾语与后一条的主语，名字不同也视为同一桥接实体），比较两侧在各自边上落到的节点；"
         "bridge_comparison 仍按名字（同 v1）。",
         "- e. 日期：能解析成（年, 月, 日）的实体，也匹配解析结果相同的节点（缺的部分记为空，须完全一致）。",
         "- 名称规范化同 v1（小写、去末尾括号、标点改空格、合并空格）；类别定义同 v1，「存在」按 a。", "",
         "关键词表（关系 → 关键词；不在表中的关系用关系名本身的词）：", "", "| evidence 关系 | 关键词 |", "|---|---|"]
    for r, ks in REL_KEYWORDS.items():
        L.append("| %s | %s |" % (r, "、".join(ks)))
    hits = Counter()
    evst = Counter()
    for q in qs:
        for x in res[q["_id"]][1]:
            hits.update(x["hits"])
            evst[(q["type"], x["status"], x["loose"], x["other_relation"])] += 1
    L += ["", "「存在」的边命中的匹配方式（s, o；按边计）：%s。" % "；".join("%s/%s %d" % (a, b, n) for (a, b), n in sorted(hits.items())), "",
          "| 题型 | evidence 条数 | 存在（关系感知） | 存在（任意关系） | 有边但关系不符 | 两端在但无边（任意关系） | 缺端点 |", "|---|---|---|---|---|---|---|"]
    for t in types:
        n = sum(v for k, v in evst.items() if k[0] == t)
        g = lambda f: sum(v for k, v in evst.items() if k[0] == t and f(k))  # noqa: E731
        L.append("| %s | %d | %s | %s | %s | %s | %s |" % (t, n, pct(g(lambda k: k[1] == "exists"), n), pct(g(lambda k: k[2] == "exists"), n),
                                                         pct(g(lambda k: k[3]), n), pct(g(lambda k: k[2] == "no_edge"), n), pct(g(lambda k: k[1] == "missing_end"), n)))
    # f. transitions
    L += ["", "### f. v1 → v2（关系感知）类别转移", "", "| v1 \\ v2 | %s | 合计 |" % " | ".join(LAB[c] for c in CLASSES), "|---|%s---|" % ("---|" * len(CLASSES))]
    for a in CLASSES:
        row = [sum(1 for i in v1 if v1[i] == a and v2[i] == b) for b in CLASSES]
        L.append("| %s | %s | %d |" % (LAB[a], " | ".join(str(x) for x in row), sum(row)))
    # 1. classes
    L += ["", "## 1. v2 重做", "", "### 1.1 题目分类（原始 KG）", "",
          "| 题型 | 题数 | 口径 | %s |" % " | ".join(LAB[c] for c in CLASSES), "|---|---|---|%s" % ("---|" * len(CLASSES))]
    for t in types + ["全部"]:
        sub = [q["_id"] for q in qs if t == "全部" or q["type"] == t]
        for lab_, m in (("v1", v1), ("v2 关系感知", v2), ("v2 任意关系", v2l)):
            c = Counter(m[i] for i in sub)
            L.append("| %s | %d | %s | %s |" % (t, len(sub), lab_, " | ".join("—" if t == "comparison" and k in BROKEN else pct(c[k], len(sub)) for k in CLASSES)))
    ds, rts = C.downstream(qs)
    L += ["", "### 1.2 与原始 KG 下游对错交叉（topN 10，读者修正 + equiv-v1；v2 关系感知）", "",
          "| 题型 | 类别 | 题数 | 五个都答错 | 至少一个答错 |", "|---|---|---|---|---|"]
    allwrong = {i: bool([x for x in ds[i] if x is not None]) and not any(x for x in ds[i] if x is not None) for i in ds}
    for t in types + ["全部"]:
        for k in CLASSES:
            sub = [q["_id"] for q in qs if (t == "全部" or q["type"] == t) and v2[q["_id"]] == k]
            if not sub:
                continue
            rr = [[x for x in ds[i] if x is not None] for i in sub]
            L.append("| %s | %s | %d | %s | %s |" % (t, LAB[k], len(sub), pct(sum(1 for i in sub if allwrong[i]), len(sub)),
                                                       pct(sum(1 for r in rr if r and not all(r)), len(sub))))
    broken = [q for q in qs if v2[q["_id"]] in BROKEN]
    after = {}
    for k, p in C.KGS.items():
        ix = Index2(pickle.load(open(p, "rb")))
        after[k] = {q["_id"]: classify2(q, ix)[0] for q in broken}
    L += ["", "### 1.3 v2 断链题在 refine 后的 KG 上（%d 题）" % len(broken), "", "| 原始类别 | 题数 | %s |" % " | ".join("%s 上变为完整" % k for k in C.KGS),
          "|---|---|%s" % ("---|" * len(C.KGS))]
    for c in BROKEN + ("合计",):
        sub = [q["_id"] for q in broken if c == "合计" or v2[q["_id"]] == c]
        L.append("| %s | %d | %s |" % (LAB.get(c, c), len(sub), " | ".join(pct(sum(1 for i in sub if after[k][i] == "complete"), len(sub)) for k in C.KGS)))
    for k in C.KGS:
        L += ["", "%s 上的类别分布：%s。" % (k, "，".join("%s %d" % (LAB[c], n) for c, n in Counter(after[k].values()).most_common()))]
    R = region_ctx()
    where = {}
    for it in R["items"]:
        for t, _x in it["passages"]:
            where.setdefault(t, []).append(it["key"])
    by_title = C.title_ids(text)
    place = {q["_id"]: C.batch_place(q, by_title, where) for q in broken}
    PL = {"same": "全在同一 N1 批", "different": "分在不同批", "outside": "有段落不在任何批"}
    L += ["", "### 1.4 v2 断链题所需段落与 N1 批次", "", "| 原始类别 | 题数 | 全在同一批 | 分在不同批 | 有段落不在任何批 |", "|---|---|---|---|---|"]
    for c in BROKEN + ("合计",):
        sub = [q["_id"] for q in broken if c == "合计" or v2[q["_id"]] == c]
        pc = Counter(place[i][0] for i in sub)
        L.append("| %s | %d | %s | %s | %s |" % (LAB.get(c, c), len(sub), pct(pc["same"], len(sub)), pct(pc["different"], len(sub)), pct(pc["outside"], len(sub))))
    # 2. fixed x placement
    mb = [q["_id"] for q in broken if v2[q["_id"]] == "missing_bridge_edge"]
    L += ["", "## 2. 修复情况 × 段落位置（v2 断链-缺桥边，%d 题）" % len(mb), "",
          "| 段落位置 | 题数 | N1 修好（变为完整） | (F) 修好 | 五个检索器都答错 |", "|---|---|---|---|---|"]
    for k in ("same", "different", "outside"):
        sub = [i for i in mb if place[i][0] == k]
        L.append("| %s | %d | %s | %s | %s |" % (PL[k], len(sub), pct(sum(1 for i in sub if after["N1"][i] == "complete"), len(sub)),
                                                 pct(sum(1 for i in sub if after["(F)"][i] == "complete"), len(sub)), pct(sum(1 for i in sub if allwrong[i]), len(sub))))
    # 3. why outside
    need = {}
    for i in (q["_id"] for q in broken):
        kind, tids, _bs = place[i]
        if kind == "outside":
            for (title, _n), t in zip(byid[i]["supporting_facts"], [by_title.get(str(t_).strip().lower()) for t_, _n in byid[i]["supporting_facts"]]):
                if t is None or t not in where:
                    need[(title.strip().lower(), t)] = i
    why = Counter(why_outside(t, R, text) for (_title, t) in need)
    WHY = [("a_title_missing", "(a) 标题在语料中找不到"), ("b_over_cap", "(b) 有三元组出处：所在区域的出题上下文超过 6 段 / 1500 词"),
           ("b_hub_or_cut", "(b) 有三元组出处：三元组只连中枢或在被切断的边上（不属于任何区域）"),
           ("b_other_region_no_batch", "(b) 有三元组出处：其他——所在区域没有题（无 N1 批）"),
           ("b_other_not_focus", "(b) 有三元组出处：其他——所在区域有批，但不是任何题的焦点段落"), ("c_no_source", "(c) 没有任何三元组出处")]
    in_batch = sum(1 for t in text if t in where)
    L += ["", "## 3. 不在任何 N1 批次的段落：归因", "",
          "v2 断链题中「有段落不在任何批」的题所缺的段落（按标题与段落去重），共 %d 个。N1 批次只含各批题目的焦点段落。" % len(need), "",
          "| 原因 | 段落数 |", "|---|---|"]
    for k, lab_ in WHY:
        L.append("| %s | %s |" % (lab_, pct(why[k], len(need))))
    L += ["", "2wiki 语料 %d 个段落中，出现在任何 N1 批次里的：%s。" % (len(text), pct(in_batch, len(text)))]
    # 4. title-entity assignment
    tr = title_regions(R, text, idx)
    cat = Counter(v if isinstance(v, str) else "region" for v in tr.values())
    per = {}
    for t, v in tr.items():
        if not isinstance(v, str):
            per.setdefault(v, []).append(t)
    nreg = len(R["S"]["regs"])
    np_ = [len(v) for v in per.values()]
    nw = [sum(len(text[t].split()) for t in v) for v in per.values()]
    L += ["", "## 4. 模拟：按标题实体把段落分到 B* 区域", "",
          "标题实体 = 名称（规范化）等于段落标题的实体节点，优先取 file_id 是该段落的那个；分到该节点所在的区域。", "",
          "| | 段落数 |", "|---|---|", "| 分到区域 | %s |" % pct(cat["region"], len(text)), "| 标题实体是中枢 | %s |" % pct(cat["hub"], len(text)),
          "| 匹配不到标题实体 | %s |" % pct(cat["no_match"], len(text)), "| 标题实体不在任何区域 | %s |" % pct(cat["no_region"], len(text)), "",
          "B* 区域共 %d 个，分到段落的 %d 个。每区域段落数：%s；超过 %d 段的区域 %d 个。每区域词数：%s；超过 %d 词的区域 %d 个。" % (
              nreg, len(per), dist(np_), MAX_PASSAGES, sum(1 for x in np_ if x > MAX_PASSAGES), dist(nw), MAX_WORDS, sum(1 for x in nw if x > MAX_WORDS)), ""]
    tc = Counter()
    for i in mb:
        ts = [by_title.get(str(t).strip().lower()) for t, _n in byid[i]["supporting_facts"]]
        rs = [tr.get(t) if t is not None else None for t in ts]
        if any(r is None or isinstance(r, str) for r in rs):
            tc["unassigned"] += 1
        else:
            tc["same" if len(set(rs)) == 1 else "different"] += 1
    L += ["v2 断链-缺桥边 %d 题的所需段落：全在同一区域 %d，分在不同区域 %d，有段落未分配 %d。" % (len(mb), tc["same"], tc["different"], tc["unassigned"]), ""]
    # 5. duplicates
    dg = dup_groups(data["KG"])
    L += ["## 5. 全图重复节点", "", "原始 KG 实体节点按名称规范化（小写、标点改空格、合并空格；不去括号）后相同的：%d 组，涉及 %d 个节点（最大一组 %d 个）。" % (
        len(dg), sum(len(g) for g in dg), max((len(g) for g in dg), default=0)), ""]
    # 6. examples
    rng = np.random.default_rng(SEED)
    E = ["# 断链检查 v2：各类随机 5 题（种子 %d）" % SEED, "",
         "原始 KG，v2 关系感知。节点后标匹配方式（精确 / 近似 / 日期）；「存在」的边列出关系名与命中的关键词（最多 3 条）。", ""]
    for c in CLASSES:
        ids = [q["_id"] for q in qs if v2[q["_id"]] == c]
        pick = sorted(rng.choice(len(ids), size=min(5, len(ids)), replace=False).tolist()) if ids else []
        E += ["## %s（%d 题）" % (LAB[c], len(ids)), ""]
        for j in pick:
            q = byid[ids[j]]
            _c, st, meet = res[q["_id"]]
            E += ["### %s（%s；v1：%s）" % (q["_id"], q["type"], LAB[v1[q["_id"]]]), "", "- 题目：%s（答案：%s）" % (q["question"], q["answer"])]
            for ev, x in zip(q["evidences"], st):
                E.append("- evidence (%s)：**%s**（任意关系：%s）；s → %s；o → %s" % (", ".join(ev), x["status"], x["loose"], _nodes2(idx, x["s_m"]), _nodes2(idx, x["o_m"])))
                for u, v in (x["pairs"] or x["loose_pairs"])[:3]:
                    rel = idx.rel(u, v)
                    kw = [k for k in keywords(ev[1]) if (" " + k) in " " + rel_norm(rel)]
                    E.append("  - 边：%s；关键词：%s" % (idx.relation(u, v), "、".join(kw) or "无（关系不符）"))
            for (a, b), m in meet.items():
                E.append("- 桥接 e%d 宾语 / e%d 主语：共同节点 %s" % (a + 1, b + 1, "—" if m is None else "无" if not m else "、".join(idx.name[n] for n in list(m)[:3])))
            if c in BROKEN:
                kind, tids, bs = place[q["_id"]]
                E.append("- 所需段落 %d 个；N1 批次：%s（%s）；N1 上：%s；(F) 上：%s" % (len(tids), PL[kind], "、".join(bs[:4]) or "—", LAB[after["N1"][q["_id"]]],
                                                                     LAB[after["(F)"][q["_id"]]]))
            E.append("")
    return L, E


def _nodes2(idx, m):
    parts = ["%s（%s）" % ("、".join(idx.name[n] for n in m[k][:3]) + ("等 %d 个" % len(m[k]) if len(m[k]) > 3 else ""), lab)
             for k, lab in (("exact", "精确"), ("approx", "近似"), ("date", "日期")) if m[k]]
    return "；".join(parts) or "无匹配"


def main():
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with C.NetGuard() as g:
        L, E = run()
    L += ["## 运行", "", "联网连接尝试（LLM / embedding / 其他）：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "2wiki_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "examples_v2.md").write_text("\n".join(E) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("API calls: %d" % g.calls)


if __name__ == "__main__":
    main()
