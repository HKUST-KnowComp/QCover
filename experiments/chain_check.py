"""Chain check (2wiki bench 1000 = dev 500 + test 500; offline, no LLM / embedding call). Numbers only.

    PYTHONPATH=src:third_party python experiments/chain_check.py          # reports/chain_check/2wiki.md, examples.md

0. The bench questions carry 2wiki's type / evidences / supporting_facts (data/benchmarks/2wikimultihopqa.json, by _id).
1. Evidence [s, r, o] against a KG's entity nodes (passage nodes left out). Names normalised: lowercase, a trailing
   bracketed suffix removed, punctuation to spaces, spaces collapsed. Exact: the normalised names are equal. Otherwise
   approximate candidates: one name contains the other (the contained one at least MIN_CONTAINED characters). A side
   with exact matches uses only those. An evidence exists when an s node and an o node share an edge (either
   direction, any relation). Status: exists / both ends, no edge / an end missing.
2. Classes. Bridge entity: a (normalised) entity that is the object of one evidence and the subject of another.
   complete: every evidence exists and each bridge's nodes on its edges meet (one node in common over its evidences);
   split: every evidence exists, a bridge's nodes do not meet; missing bridge edge: an evidence exists and every other
   one has both ends but no edge, sharing a bridge with an existing one; missing fact: any other with an evidence not
   existing; undecidable: no entity of the question matches a node. comparison: complete / missing fact / undecidable.
3. Against the original KG's downstream results, topN 10, final rule (reader correction + equiv-v1): per class, the
   questions all five retrievers answer wrong and those at least one does.
4. The two broken classes of the original KG checked again on N1's and (F)'s refined KG (kg_after).
5. The two broken classes: the supporting_facts titles -> passage ids, against N1's batches (the passages of each batch).
6. Five random questions per class (seed 2026): reports/chain_check/examples.md.
"""
from __future__ import annotations

import json
import os
import pickle
import re
import socket
import sys
import unicodedata
from collections import Counter

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))

REP = config.reports_dir() / "chain_check"
SEED = config.seed()
MIN_CONTAINED = 3
BENCH = config.data_root() / "benchmarks" / "2wikimultihopqa.json"
CLASSES = ("complete", "split", "missing_bridge_edge", "missing_fact", "undecidable")
LAB = {"complete": "完整", "split": "断链-拆分", "missing_bridge_edge": "断链-缺桥边", "missing_fact": "缺事实", "undecidable": "无法判定"}
BROKEN = ("split", "missing_bridge_edge")
KGS = {"N1": REPO / "runs" / "batch_nq" / "2wiki" / "runs" / "N1" / "kg_after" / "kg.pkl",
       "(F)": REPO / "runs" / "batch_full" / "runs" / "F" / "kg_after" / "kg.pkl"}


# ---------------------------------------------------------------- matching
def norm(s):
    s = unicodedata.normalize("NFKC", str(s)).lower().strip()
    s = re.sub(r"\s*\([^()]*\)\s*$", "", s)
    s = re.sub(r"[^\w\s]|_", " ", s)
    return " ".join(s.split())


class Index:
    """A KG's entity nodes: names, exact / approximate lookup, undirected neighbours."""

    def __init__(self, kg):
        ent = [n for n, a in kg.nodes(data=True) if a.get("type", "entity") != "passage"]
        es = set(ent)
        self.kg = kg
        self.name = {n: str(kg.nodes[n].get("id", n)) for n in ent}
        self.exact = {}
        for n in ent:
            self.exact.setdefault(norm(self.name[n]), []).append(n)
        self.names = [(k, v) for k, v in self.exact.items() if k]
        self.adj = {n: set() for n in ent}
        for u, v in kg.edges():
            if u in es and v in es and u != v:
                self.adj[u].add(v)
                self.adj[v].add(u)
        self._cache = {}

    def match(self, ent):
        """-> (kind exact / approx / none, [nodes])."""
        k = norm(ent)
        if k in self._cache:
            return self._cache[k]
        if not k:
            out = ("none", [])
        elif k in self.exact:
            out = ("exact", list(self.exact[k]))
        else:
            ns = [n for nm, nodes in self.names if (len(nm) >= MIN_CONTAINED and nm in k) or (len(k) >= MIN_CONTAINED and k in nm) for n in nodes]
            out = ("approx", ns) if ns else ("none", [])
        self._cache[k] = out
        return out

    def relation(self, u, v):
        kg = self.kg
        if kg.has_edge(u, v):
            return "%s -[%s]-> %s" % (self.name[u], kg.edges[u, v].get("relation", ""), self.name[v])
        return "%s <-[%s]- %s" % (self.name[u], kg.edges[v, u].get("relation", ""), self.name[v])


def evidence(idx, ev):
    """dict(status, s / o match kinds and nodes, pairs [(s node, o node)])."""
    s, _r, o = ev
    ks, ms = idx.match(s)
    ko, mo = idx.match(o)
    mos = set(mo)
    pairs = [(u, v) for u in ms for v in idx.adj.get(u, ()) if v in mos]
    status = "missing_end" if not ms or not mo else "exists" if pairs else "no_edge"
    return dict(status=status, s_kind=ks, o_kind=ko, s_nodes=ms, o_nodes=mo, pairs=pairs)


def bridges(evs):
    """{normalised entity: (indices where it is the object, indices where it is the subject)} for the bridge entities."""
    obj, sub = {}, {}
    for i, (s, _r, o) in enumerate(evs):
        obj.setdefault(norm(o), []).append(i)
        sub.setdefault(norm(s), []).append(i)
    return {b: (obj[b], sub[b]) for b in obj if b and b in sub and set(obj[b]) != set(sub[b])}


def classify(q, idx):
    """-> (class, [evidence dicts], {bridge: nodes in common or None})."""
    evs = [list(e) for e in q.get("evidences") or []]
    st = [evidence(idx, e) for e in evs]
    meet = {}
    if not st or all(not x["s_nodes"] and not x["o_nodes"] for x in st):
        return "undecidable", st, meet
    ok = [x["status"] == "exists" for x in st]
    if q.get("type") == "comparison":
        return ("complete" if all(ok) else "missing_fact"), st, meet
    br = bridges(evs)
    for b, (oi, si) in br.items():
        sets = [{v for _u, v in st[i]["pairs"]} for i in oi if ok[i]] + [{u for u, _v in st[i]["pairs"]} for i in si if ok[i]]
        meet[b] = set.intersection(*sets) if sets else None
    if all(ok):
        return ("split" if any(m is not None and not m for m in meet.values()) else "complete"), st, meet
    bad = [i for i, x in enumerate(ok) if not x]
    linked = all(any(i in oi + si and any(ok[j] for j in oi + si if j != i) for oi, si in br.values()) for i in bad)
    if any(ok) and all(st[i]["status"] == "no_edge" for i in bad) and linked:
        return "missing_bridge_edge", st, meet
    return "missing_fact", st, meet


# ---------------------------------------------------------------- inputs
def bench():
    """[question] of bench 1000 (dev, test ids), with type / evidences / supporting_facts."""
    import bench_driven as BD
    S3 = BD.patch_s3()
    ids = [x.strip() for sp in ("dev", "test") for x in open(S3.ids_file(sp), encoding="utf-8") if x.strip()]
    by = {r["_id"]: r for r in json.load(open(BENCH, encoding="utf-8"))}
    miss = [i for i in ids if i not in by or not all(by[i].get(k) for k in ("type", "evidences", "supporting_facts"))]
    if miss:
        raise SystemExit("%d bench questions without 2wiki's type / evidences / supporting_facts (e.g. %s): stopped" % (len(miss), miss[:3]))
    return [by[i] for i in ids]


def downstream(qs):
    """{qid: [right or None per retriever]} on the original KG, topN 10, reader correction + equiv-v1."""
    import fix_report as FRP
    import refine_downstream_paper_eval as PE
    cx = FRP.Ctx()
    rows = cx.union(cx.old, "2wiki", "original", ("dev", "test"), 10)
    right = cx.right(10)
    return {q["_id"]: [right(rows.get(q["_id"]), q["_id"], rt) for rt in PE.RETRIEVERS] for q in qs}, list(PE.RETRIEVERS)


def n1_batches():
    """{passage id: [N1 batch keys]} (2wiki full run's items)."""
    import batch_nq as N
    out = {}
    for it in N.items("2wiki"):
        for t, _x in it["passages"]:
            out.setdefault(t, []).append(it["key"])
    return out


def title_ids(text):
    from qcover.generate import text_grounded as T
    by = {}
    for k, v in text.items():
        by.setdefault(T.title(v).strip().lower(), k)
    return by


def batch_place(q, by_title, where):
    """same / different / outside: the supporting passages in one N1 batch, in several, or one in none."""
    tids = [by_title.get(str(t).strip().lower()) for t, _i in q["supporting_facts"]]
    tids = list(dict.fromkeys(tids))
    if any(t is None or t not in where for t in tids):
        return "outside", tids, []
    common = set.intersection(*(set(where[t]) for t in tids))
    return ("same" if common else "different"), tids, sorted(common) or sorted({b for t in tids for b in where[t]})


# ---------------------------------------------------------------- run
class NetGuard:
    """Counts (and refuses) every internet connection attempted while it is installed."""

    def __init__(self):
        self.calls = 0
        self._orig = socket.socket.connect

    def __enter__(self):
        guard = self

        def connect(sock, addr):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                guard.calls += 1
                raise OSError("chain_check: no network")
            return guard._orig(sock, addr)
        socket.socket.connect = connect
        return self

    def __exit__(self, *exc):
        socket.socket.connect = self._orig


def pct(a, b):
    return "%d（%.1f%%）" % (a, 100 * a / b) if b else "0"


def run():
    import numpy as np
    from qcover.io import data as qdata
    qs = bench()
    data = qdata.load_retrieval_data("2wiki", verify=False)
    idx = Index(data["KG"])
    res = {q["_id"]: classify(q, idx) for q in qs}
    types = sorted({q["type"] for q in qs})
    kinds = Counter()
    for q in qs:
        for x in res[q["_id"]][1]:
            kinds[(x["s_kind"], x["o_kind"])] += 1
    evst = Counter((q["type"], x["status"]) for q in qs for x in res[q["_id"]][1])
    L = ["# 断链检查（2wiki bench 1000：dev 500 + test 500）", "",
         "代码：`experiments/chain_check.py`（离线）。**API 调用 0、费用 $0**（运行时拦截并计数全部联网连接，见文末）。只列数字，不作结论。", "",
         "## 0. 题目字段", "", "bench 1000 题按 _id 在 `data/benchmarks/2wikimultihopqa.json`（2wiki 原始文件）中全部对上，均有 type、evidences、supporting_facts。"
         "题型：%s。" % "，".join("%s %d" % (t, sum(1 for q in qs if q["type"] == t)) for t in types), "",
         "## 1. 匹配规则", "",
         "- KG：实体节点（段落节点不计），边 = 实体之间的边。原始 KG：%d 个实体节点、%d 条实体间的边。" % (len(idx.name), sum(len(v) for v in idx.adj.values()) // 2),
         "- 名称规范化：转小写、去掉末尾括号部分、标点改为空格、合并空格（NFKC）。",
         "- 精确匹配：规范化后完全相等。否则近似候选：一方包含另一方（被包含的一方至少 %d 个字符）。有精确匹配时只用精确匹配。" % MIN_CONTAINED,
         "- evidence [s, r, o] 存在 = s 的某个匹配节点与 o 的某个匹配节点之间有边（任意方向、任意关系名）；否则两端都有匹配为「两端在但无边」，有一端无匹配为「缺端点」。",
         "- 桥接实体：在一条 evidence 作宾语、另一条作主语的实体（规范化后相同）。完整 = 全部 evidence 存在，且每个桥接实体在其各条 evidence 的边上落到同一节点；"
         "断链-拆分 = 全部存在，但某个桥接实体在不同 evidence 中是不同节点；断链-缺桥边 = 有 evidence 存在，其余都是「两端在但无边」且与存在的一跳共享桥接实体；"
         "缺事实 = 其他有 evidence 不存在的情况；无法判定 = 题目所有实体都匹配不到节点。comparison 题只分完整 / 缺事实 / 无法判定。", "",
         "evidence 匹配方式（s, o）：%s。" % "；".join("%s/%s %d" % (a, b, n) for (a, b), n in sorted(kinds.items())), "",
         "| 题型 | evidence 条数 | 存在 | 两端在但无边 | 缺端点 |", "|---|---|---|---|---|"]
    for t in types:
        n = sum(evst[(t, s)] for s in ("exists", "no_edge", "missing_end"))
        L.append("| %s | %d | %s | %s | %s |" % (t, n, pct(evst[(t, "exists")], n), pct(evst[(t, "no_edge")], n), pct(evst[(t, "missing_end")], n)))
    # 2. classes
    L += ["", "## 2. 题目分类（原始 KG）", "", "| 题型 | 题数 | %s |" % " | ".join(LAB[c] for c in CLASSES), "|---|---|%s" % ("---|" * len(CLASSES))]
    cls = {q["_id"]: res[q["_id"]][0] for q in qs}
    for t in types + ["全部"]:
        sub = [q for q in qs if t == "全部" or q["type"] == t]
        c = Counter(cls[q["_id"]] for q in sub)
        L.append("| %s | %d | %s |" % (t, len(sub), " | ".join(pct(c[k], len(sub)) if not (t == "comparison" and k in BROKEN) else "—" for k in CLASSES)))
    # 3. downstream
    ds, rts = downstream(qs)
    L += ["", "## 3. 与原始 KG 下游对错交叉（topN 10，读者修正 + equiv-v1）", "",
          "检索器：%s。「五个都答错」/「至少一个答错」按有结果的检索器计（缺结果的检索器不计入）。" % "、".join(rts), "",
          "| 题型 | 类别 | 题数 | 五个都答错 | 至少一个答错 |", "|---|---|---|---|---|"]
    for t in types + ["全部"]:
        for k in CLASSES:
            sub = [q["_id"] for q in qs if (t == "全部" or q["type"] == t) and cls[q["_id"]] == k]
            if not sub:
                continue
            rr = [[x for x in ds[i] if x is not None] for i in sub]
            L.append("| %s | %s | %d | %s | %s |" % (t, LAB[k], len(sub), pct(sum(1 for r in rr if r and not any(r)), len(sub)),
                                                       pct(sum(1 for r in rr if r and not all(r)), len(sub))))
    # 4. refined KGs
    broken = [q for q in qs if cls[q["_id"]] in BROKEN]
    L += ["", "## 4. 原始 KG 上断链的题在 refine 后的 KG 上（%d 题）" % len(broken), "",
          "同一规则在 N1、(F) 的 refine 后 KG（kg_after）上重做第 1–2 步。", "",
          "| 原始类别 | 题数 | %s |" % " | ".join("%s 上变为完整" % k for k in KGS), "|---|---|%s" % ("---|" * len(KGS))]
    after = {}
    for k, p in KGS.items():
        ix = Index(pickle.load(open(p, "rb")))
        after[k] = {q["_id"]: classify(q, ix)[0] for q in broken}
    for c in BROKEN + ("合计",):
        sub = [q["_id"] for q in broken if c == "合计" or cls[q["_id"]] == c]
        L.append("| %s | %d | %s |" % (LAB.get(c, c), len(sub), " | ".join(pct(sum(1 for i in sub if after[k][i] == "complete"), len(sub)) for k in KGS)))
    for k in KGS:
        L.append("")
        L.append("%s 上的类别分布：%s。" % (k, "，".join("%s %d" % (LAB[c], n) for c, n in Counter(after[k].values()).most_common())))
    # 5. batches
    where = n1_batches()
    by_title = title_ids(data["text_dict"])
    place = {q["_id"]: batch_place(q, by_title, where) for q in broken}
    L += ["", "## 5. 断链题所需段落与 N1 批次", "",
          "supporting_facts 的标题 → 段落 id（按段落标题）；N1 批次 = 2wiki 全量 N1 各批给模型的段落（即 (F) 各批题目的焦点段落）。", "",
          "| 原始类别 | 题数 | 全在同一批 | 分在不同批 | 有段落不在任何批 |", "|---|---|---|---|---|"]
    for c in BROKEN + ("合计",):
        sub = [q["_id"] for q in broken if c == "合计" or cls[q["_id"]] == c]
        pc = Counter(place[i][0] for i in sub)
        L.append("| %s | %d | %s | %s | %s |" % (LAB.get(c, c), len(sub), pct(pc["same"], len(sub)), pct(pc["different"], len(sub)), pct(pc["outside"], len(sub))))
    # 6. examples
    rng = np.random.default_rng(SEED)
    E = ["# 断链检查：各类随机 5 题（种子 %d）" % SEED, "", "原始 KG。节点后的「精确 / 近似」为匹配方式；边按 KG 中的方向与关系名列出（最多 3 条）。", ""]
    for c in CLASSES:
        ids = [q["_id"] for q in qs if cls[q["_id"]] == c]
        pick = sorted(rng.choice(len(ids), size=min(5, len(ids)), replace=False).tolist()) if ids else []
        E += ["## %s（%d 题）" % (LAB[c], len(ids)), ""]
        byid = {q["_id"]: q for q in qs}
        for i in pick:
            q = byid[ids[i]]
            _c, st, meet = res[q["_id"]]
            E += ["### %s（%s）" % (q["_id"], q["type"]), "", "- 题目：%s（答案：%s）" % (q["question"], q["answer"])]
            for ev, x in zip(q["evidences"], st):
                E.append("- evidence (%s)：**%s**；s → %s；o → %s" % (", ".join(ev), x["status"], _nodes(idx, x["s_nodes"], x["s_kind"]),
                                                                    _nodes(idx, x["o_nodes"], x["o_kind"])))
                for u, v in x["pairs"][:3]:
                    E.append("  - 边：%s" % idx.relation(u, v))
            for b, m in meet.items():
                E.append("- 桥接实体「%s」：共同节点 %s" % (b, "无" if m is not None and not m else "—" if m is None else "、".join(idx.name[n] for n in list(m)[:3])))
            if c in BROKEN:
                kind, tids, bs = place[q["_id"]]
                E.append("- 所需段落 %d 个；N1 批次：%s（%s）" % (len(tids), {"same": "全在同一批", "different": "分在不同批", "outside": "有段落不在任何批"}[kind],
                                                        "、".join(bs[:4]) or "—"))
            E.append("")
    return L, E


def _nodes(idx, nodes, kind):
    if not nodes:
        return "无匹配"
    return "%s（%s%s）" % ("、".join(idx.name[n] for n in nodes[:3]), {"exact": "精确", "approx": "近似"}[kind],
                          "，共 %d 个" % len(nodes) if len(nodes) > 3 else "")


def main():
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with NetGuard() as g:
        L, E = run()
    L += ["", "## 运行", "", "联网连接尝试（LLM / embedding / 其他）：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "2wiki.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "examples.md").write_text("\n".join(E) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("API calls: %d" % g.calls)


if __name__ == "__main__":
    main()
