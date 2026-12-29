"""Degree distributions of entity groups on the original 2wiki KG (offline, no API call).

    PYTHONPATH=src:third_party python experiments/two_level_degree.py

Degree = triple degree on the original KG's relation graph (qcover.io.graph, 口径 A: a node pair carries the
number of relations merged into it; self-loops dropped), i.e. the row sum of g.A. Hubs = H_rel+lit (hub_degree
15). Every group is reported with and without hub nodes.
Groups: (A) every KG node; (B) entities with a passage of their own (corpus passage titles matched to KG node
names, exact, else case-insensitive); (C) the gold-paragraph title entities of the 1000 benchmark questions
(dev + test); (D) B minus C; (E) the entities of the 244 recoverable missing facts (both ends of gap-v1's
missing fact, and the entity it names, matched by name); the foci of (b), (d), (r).
Concentration: triples whose provenance (TripleSources) is a gold paragraph of the 1000 questions, and those
whose provenance is a focus passage of (b) / (d) / (r), over |edge_list|.
Wikidata IDs: which data files carry them and how many entities they reach.
Report: reports/two_level/degree_dist.md. Numbers only.
"""
from __future__ import annotations

import ast
import json
import sys
from collections import Counter

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import ext_eval as X  # noqa: E402
import two_level as M  # noqa: E402

REP = M.REP
QS = (10, 25, 50, 75, 90, 99)


def _lit(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def load():
    from qcover import hubs
    from qcover.generate import text_grounded as T
    from qcover.io import data as qdata, datasets
    g, st = datasets.load("2wiki"), datasets.load_store("2wiki")
    H = hubs.hub_mask(g, st, datasets.spec("2wiki")["hub_degree"], "H_rel+lit")
    deg = np.asarray(g.A.sum(axis=1)).ravel()
    exact, lower = {}, {}
    for i, n in enumerate(g.names):
        exact.setdefault(n, i)
        lower.setdefault(n.strip().lower(), i)
    data = qdata.load_retrieval_data("2wiki")
    title_tid = {}
    for k, v in data["text_dict"].items():
        title_tid.setdefault(T.title(v).strip(), k)
    return dict(g=g, H=np.asarray(H, dtype=bool), deg=deg, exact=exact, lower=lower, data=data, title_tid=title_tid, T=T)


def match(ctx, name):
    """KG node index of an entity name (exact, else case-insensitive) or None."""
    if name is None:
        return None
    i = ctx["exact"].get(name)
    return i if i is not None else ctx["lower"].get(str(name).strip().lower())


def groups(ctx):
    bench = M.MA.bench()
    titles = [c["title"] for c in X.corpus()]
    B = {match(ctx, t) for t in titles} - {None}
    gold = sorted({t for q in bench for t, _i in _lit(q["supporting_facts"])})
    C = {match(ctx, t) for t in gold} - {None}
    E, e_names = set(), 0
    for f in M.facts():
        gp = f.get("gap") or {}
        mf = gp.get("missing_fact") or []
        for n in [mf[0], mf[2]] if len(mf) == 3 else []:
            e_names += 1
            i = match(ctx, n)
            if i is not None:
                E.add(i)
        if gp.get("entity"):
            i = match(ctx, gp["entity"])
            if i is not None:
                E.add(i)
    pos = {nid: i for i, nid in enumerate(ctx["g"].node_ids)}
    if any(f.get("node") for f in M.facts()):
        E |= {pos[f["node"]] for f in M.facts() if f.get("node") in pos}
    out = {"A": set(range(len(ctx["deg"]))), "B": B, "C": C, "D": B - C, "E": E}
    info = dict(titles=len(set(titles)), titles_matched=len(B), gold_titles=len(gold), gold_matched=len(C),
                facts=len(M.facts()), fact_end_names=e_names)
    return out, info, gold


def foci(ctx):
    """{design: set of focus node indices} from the questions (focus name within its region)."""
    names = {}
    pos = {nid: i for i, nid in enumerate(ctx["g"].node_ids)}
    for r in M._jsonl(ctx["T"].V2 / "regions.jsonl"):
        for nid in r["entity_node_ids"]:
            names.setdefault((r["region"], ctx["g"].names[pos[nid]]), pos[nid])
    out, miss = {}, Counter()
    for d in ("b", "d", "r"):
        F = set()
        for q in M._jsonl(M.S2 / ("questions_%s.jsonl" % d)):
            i = names.get((q["region"], q["focus"]))
            if i is None:
                miss[d] += 1
            else:
                F.add(i)
        out[d] = F
    return out, miss


def stats(deg, idx):
    x = np.asarray([deg[i] for i in idx], dtype=float)
    if not len(x):
        return dict(n=0)
    return dict(n=len(x), mean=float(x.mean()), q={p: float(np.percentile(x, p)) for p in QS}, x=x)


def log_bins(x):
    """0, 1, 2-3, 4-7, ... -> Counter of bucket labels."""
    out = Counter()
    for v in x:
        v = int(v)
        if v <= 0:
            out["0"] += 1
        else:
            k = int(np.floor(np.log2(v)))
            out["%d-%d" % (2 ** k, 2 ** (k + 1) - 1) if k else "1"] += 1
    return out


def concentration(ctx, gold):
    from qcover.refine.passages import TripleSources
    src = TripleSources(ctx["data"]).sources
    n = len(ctx["data"]["edge_list"])
    gold_tids = {ctx["title_tid"][t] for t in gold if t in ctx["title_tid"]}
    out = {"bench 1000 金标段落": (len(gold_tids), sum(1 for s in src if set(s) & gold_tids) / n)}
    for d in ("b", "d", "r"):
        tids = {q["focus_passage"] for q in M._jsonl(M.S2 / ("questions_%s.jsonl" % d))}
        out[M.S2_LABEL[d] + " 焦点段落"] = (len(tids), sum(1 for s in src if set(s) & tids) / n)
    return out, n, len(gold_tids)


def wikidata(ctx, G):
    bench = M.MA.bench()
    pairs = {}
    with_ids = 0
    for q in bench:
        if q.get("entity_ids"):
            with_ids += 1
        ev, evi = _lit(q.get("evidences") or "[]"), _lit(q.get("evidences_id") or "[]")
        for a, b in zip(ev, evi):
            for n, qid in ((a[0], b[0]), (a[2], b[2])):
                if isinstance(qid, str) and qid.startswith("Q"):
                    pairs.setdefault(n, qid)
    nodes = {match(ctx, n) for n in pairs} - {None}
    reach = {k: len(G[k] & nodes) for k in ("A", "B", "C", "D", "E")}
    return dict(questions=len(bench), with_entity_ids=with_ids, names_with_qid=len(pairs),
                qids=len(set(pairs.values())), kg_nodes_with_qid=len(nodes), reach=reach)


# ---------------------------------------------------------------- Wikipedia pageviews (network)
PV = M.OUT / "pageviews"
PV_START, PV_END = "2025010100", "2025123100"
PV_RATE = 8.0                                   # requests per second, all threads together
PV_THREADS = 4


class _Limiter:
    def __init__(self, rate):
        import threading
        self.gap, self.next, self.lock = 1.0 / rate, 0.0, threading.Lock()

    def wait(self):
        import time
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        time.sleep(max(0.0, t - now))


def _session():
    import requests
    email = config.env("QCOVER_CONTACT_EMAIL")
    if not email:
        raise SystemExit("set QCOVER_CONTACT_EMAIL in .env (the User-Agent contact)")
    s = requests.Session()
    s.headers["User-Agent"] = "qcover-research/0.1 (%s) python-requests" % email
    return s


def _get(s, lim, url, params=None):
    """GET with the rate limit; 429 / 5xx / connection errors retried with backoff -> (status, json or None)."""
    import time
    for k in range(6):
        lim.wait()
        try:
            r = s.get(url, params=params, timeout=30)
        except Exception:  # noqa: BLE001 -- connection error: retried
            time.sleep(2 ** k)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(float(r.headers.get("Retry-After") or 2 ** k))
            continue
        return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else None)
    return -1, None


def fetch_pageviews():
    """titles.jsonl: corpus title -> resolved title (normalization, redirects) or missing, via the MediaWiki API in
    batches of 50; views.jsonl: resolved title -> monthly user views 2025-01..2025-12 (REST per-article). Both are
    caches: titles already there are not asked again."""
    from concurrent.futures import ThreadPoolExecutor
    from urllib.parse import quote
    PV.mkdir(parents=True, exist_ok=True)
    s, lim = _session(), _Limiter(PV_RATE)
    titles = sorted({c["title"] for c in X.corpus()})
    tp = PV / "titles.jsonl"
    done = {r["title"] for r in M._jsonl(tp)} if tp.exists() else set()
    todo = [t for t in titles if t not in done]
    with open(tp, "a", encoding="utf-8") as fh:
        for i in range(0, len(todo), 50):
            batch = todo[i:i + 50]
            st, js = _get(s, lim, "https://en.wikipedia.org/w/api.php",
                          dict(action="query", titles="|".join(batch), redirects=1, format="json", formatversion=2))
            if st != 200 or not js:
                continue
            q = js.get("query", {})
            norm = {x["from"]: x["to"] for x in q.get("normalized", [])}
            redir = {x["from"]: x["to"] for x in q.get("redirects", [])}
            pages = {p["title"]: p for p in q.get("pages", [])}
            for t in batch:
                n = norm.get(t, t)
                f = redir.get(n, n)
                p = pages.get(f, {})
                fh.write(json.dumps(dict(title=t, normalized=n, resolved=f, redirect=n in redir, missing=bool(p.get("missing")) or
                                         bool(p.get("invalid")) or not p), ensure_ascii=False) + "\n")
            fh.flush()
    res = M._jsonl(tp)
    want = sorted({r["resolved"] for r in res if not r["missing"]})
    vp = PV / "views.jsonl"
    have = {r["resolved"] for r in M._jsonl(vp)} if vp.exists() else set()
    todo = [t for t in want if t not in have]
    url = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/%s/monthly/%s/%s"

    def one(t):
        st, js = _get(s, lim, url % (quote(t.replace(" ", "_"), safe=""), PV_START, PV_END))
        items = (js or {}).get("items", []) if st == 200 else []
        return dict(resolved=t, status=st, months=len(items), views=sum(int(x["views"]) for x in items))
    with open(vp, "a", encoding="utf-8") as fh, ThreadPoolExecutor(PV_THREADS) as ex:
        for k, r in enumerate(ex.map(one, todo), 1):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            if k % 200 == 0:
                fh.flush()
                print("%d / %d" % (k, len(todo)), flush=True)


def pageview_section(ctx, G, F, lab):
    from scipy.stats import mannwhitneyu, spearmanr
    tp, vp = PV / "titles.jsonl", PV / "views.jsonl"
    if not (tp.exists() and vp.exists()):
        return ["## 6. 维基百科浏览量", "", "未抓取。", ""]
    res = {r["title"]: r for r in M._jsonl(tp)}
    views = {r["resolved"]: r for r in M._jsonl(vp)}
    title_views = {}
    for t, r in res.items():
        v = views.get(r["resolved"]) if not r["missing"] else None
        title_views[t] = None if v is None or v["status"] not in (200, 404) else v["views"]
    node_views = {}
    for t, v in title_views.items():
        i = match(ctx, t)
        if i is not None and v is not None:
            node_views.setdefault(i, v)
    st_counts = Counter(v["status"] for v in views.values())
    n_titles = len(res)
    L = ["## 6. 维基百科浏览量（2025-01 至 2025-12，en.wikipedia，all-access，user，monthly，求和）", "",
         "来源：Wikimedia REST API per-article 接口；标题先经 MediaWiki API（action=query，redirects=1，每批 50 个）规范化并解析重定向，"
         "浏览量取解析后的条目。User-Agent 带联系邮箱，全局限速 %g 次 / 秒，结果缓存于 `runs/refine/two_level/pageviews/`。" % PV_RATE, "",
         "- 语料段落标题 %d 个（去重）：规范化后改名 %d；重定向 %d；查不到的页面 %d。" % (
             n_titles, sum(1 for r in res.values() if r["normalized"] != r["title"]), sum(1 for r in res.values() if r["redirect"]),
             sum(1 for r in res.values() if r["missing"])),
         "- 浏览量请求 %d 个（解析后去重的条目）：%s；404 计 0 次浏览（该期间无数据）。" % (
             len(views), "；".join("HTTP %s %d" % (k, v) for k, v in sorted(st_counts.items()))),
         "- 有浏览量的 KG 节点（段落标题对应到的节点）%d 个。下表每个群体只统计能对应到段落标题、且有浏览量的成员。" % len(node_views), "",
         "| 群体 | 有浏览量 / 群体大小 | 中位数 | " + " | ".join("p%d" % p for p in QS) + " |", "|---|---|---|" + "---|" * len(QS)]
    X_ = {}
    for k in ("B", "C", "D", "E", "fb", "fd", "fr"):
        members = G[k] if k in G else F[k[1]]
        x = np.asarray([node_views[i] for i in members if i in node_views], dtype=float)
        X_[k] = x
        if not len(x):
            L.append("| %s | 0 / %d | | %s |" % (lab[k], len(members), " | ".join("" for _ in QS)))
            continue
        L.append("| %s | %d / %d | %g | %s |" % (lab[k], len(x), len(members), float(np.median(x)),
                                                " | ".join("%g" % float(np.percentile(x, p)) for p in QS)))
    L += ["", "| 比较 | U | p | 各自中位数 |", "|---|---|---|---|"]
    for a, b in (("C", "D"), ("E", "D")):
        u = mannwhitneyu(X_[a], X_[b], alternative="two-sided")
        L.append("| %s vs %s | %.0f | %.3g | %g vs %g |" % (a, b, u.statistic, u.pvalue, np.median(X_[a]), np.median(X_[b])))
    bi = [i for i in G["B"] if i in node_views]
    rho = spearmanr([ctx["deg"][i] for i in bi], [node_views[i] for i in bi])
    L += ["", "B 群体中度数与浏览量的 Spearman 相关：ρ = %.3f，p = %.3g，n = %d。" % (rho.correlation, rho.pvalue, len(bi)), ""]
    return L


TRIG_DESIGNS = ("b", "c", "d", "r")
MIN_SAMPLE = 10


def focus_nodes(ctx, d):
    """{qid: focus node index} of design d's questions (focus name within its region)."""
    pos = {nid: i for i, nid in enumerate(ctx["g"].node_ids)}
    names = {}
    for r in M._jsonl(ctx["T"].V2 / "regions.jsonl"):
        for nid in r["entity_node_ids"]:
            names.setdefault((r["region"], ctx["g"].names[pos[nid]]), pos[nid])
    return {q["qid"]: names.get((q["region"], q["focus"])) for q in M._jsonl(M.S2 / ("questions_%s.jsonl" % d))}


def trigger_rows(ctx, d):
    """One row per refined question: focus degree, triggered (DeepRefine's first judgement: not answerable),
    KG changes it made (added edges + relation updates), and the edit-v1 sample verdicts of its changes."""
    rdir = M.S2 / "runs" / M.run_name(d, "deeprefine")
    fn = focus_nodes(ctx, d)
    ups = Counter()
    for n in M.relation_notes(rdir):
        ups[n["qid"]] += sum(1 for u in n["relation_updates"] if u["mode"] in ("replace", "merge"))
    ej = {}
    for r in M._jsonl(M.S2 / "edit_judge.jsonl"):
        if r["run"] == M.run_name(d, "deeprefine") and r["kind"] == "sample":
            ej.setdefault(r["qid"], []).append(r["verdict"])
    rows = []
    for r in M._jsonl(rdir / "queries.jsonl"):
        i = fn.get(r["qid"])
        added = sum(1 for w in r["writes"] if w["op"] == "insert_edge" and w.get("outcome") == "added")
        rows.append(dict(qid=r["qid"], deg=None if i is None else float(ctx["deg"][i]),
                         trig=bool(r["judgements"] and not r["judgements"][0]), changes=added + ups[r["qid"]],
                         verdicts=ej.get(r["qid"], [])))
    return rows


def trigger_section(ctx, xB):
    edges = [float(np.percentile(xB, p)) for p in (20, 40, 60, 80)]
    bounds = [(-np.inf, 1.0, "度数 = 1")]
    lo = 1.0
    for k, e in enumerate(edges + [np.inf]):
        bounds.append((lo, e, "(%g, %s]" % (lo, "∞" if e == np.inf else "%g" % e)))
        lo = e
    bounds = [b for b in bounds if b[1] > b[0]]

    def bucket(v):
        for a, b, lab in bounds:
            if a < v <= b:
                return lab
        return None
    L = ["## 5. 触发率按焦点度数分桶（离线）", "",
         "每道 refine 过的题按其焦点的度数（同第 1 节）分桶：度数 = 1 单列，其余按 B（不含中枢）度数的 20 / 40 / 60 / 80 分位数 %s 切成 5 桶"
         "（度数为整数，分位数相同的边界会使某些桶为空）。触发 = DeepRefine 第一步判为答不出；平均改动 = 该题写入的新增边与关系修正数（含未触发的题）；"
         "edit-v1 正确率 = step2 编辑精度抽样（每个设计 50 条改动）中落在该桶的改动判为 correct 的比例，少于 %d 条标「样本不足」。" % (
             " / ".join("%g" % e for e in edges), MIN_SAMPLE), "",
         "| 设计 | 桶 | 题数 | 触发 | 触发率 | 平均改动 | edit-v1 正确 / 已判 |", "|---|---|---|---|---|---|---|"]
    allrows = []
    for d in TRIG_DESIGNS + ("all",):
        rows = allrows if d == "all" else trigger_rows(ctx, d)
        if d != "all":
            allrows += rows
        lab = "全部方法合并" if d == "all" else M.S2_LABEL[d]
        miss = sum(1 for r in rows if r["deg"] is None)
        for _a, _b, bl in bounds:
            rs = [r for r in rows if r["deg"] is not None and bucket(r["deg"]) == bl]
            if not rs:
                continue
            v = [x for r in rs for x in r["verdicts"]]
            ok = sum(1 for x in v if x == "correct")
            L.append("| %s | %s | %d | %d | %.1f%% | %.3f | %s |" % (
                lab, bl, len(rs), sum(r["trig"] for r in rs), 100 * np.mean([r["trig"] for r in rs]),
                float(np.mean([r["changes"] for r in rs])), "%d / %d%s" % (ok, len(v), "（样本不足）" if len(v) < MIN_SAMPLE else "")))
        if miss:
            L.append("| %s | 焦点未对应到节点 | %d | | | | |" % (lab, miss))
    L.append("")
    return L


def main():
    from scipy.stats import mannwhitneyu, percentileofscore
    ctx = load()
    deg, H = ctx["deg"], ctx["H"]
    G, info, gold = groups(ctx)
    F, miss = foci(ctx)
    lab = {"A": "(A) KG 全部节点", "B": "(B) 有自己段落的实体", "C": "(C) bench 1000 金标段落标题实体", "D": "(D) 干扰段落标题实体（B − C）",
           "E": "(E) 244 个可恢复缺失事实的实体", "fb": M.S2_LABEL["b"] + " 的焦点", "fd": M.S2_LABEL["d"] + " 的焦点",
           "fr": M.S2_LABEL["r"] + " 的焦点"}
    allg = dict(G, fb=F["b"], fd=F["d"], fr=F["r"])
    L = ["# 实体度数分布（original KG，离线）", "",
         "代码：`experiments/two_level_degree.py`。只列数字，不作结论，无 API 调用。", "",
         "度数 = original KG 关系图（`qcover.io.graph`，口径 A：一对节点的权重为合并的关系数，去掉自环）上的三元组度数，即 g.A 的行和。"
         "中枢 = H_rel+lit（hub_degree 15，%d 个节点）。每个群体分「含中枢」与「不含中枢」两种口径。" % int(H.sum()), "",
         "群体对应：(B) 语料 %d 个段落标题中对应到 KG 节点名的 %d 个（先精确、后忽略大小写）；(C) bench 1000 题（dev + test）金标段落标题 %d 个，"
         "对应到节点 %d 个；(D) = B − C；(E) %d 个可恢复缺失事实（dev 122 + test 122）gap-v1 缺失事实两端（%d 个名字）及其指明的实体，按名字对应到节点；"
         "焦点：(b) (d) (r) 各 11382 道题的焦点实体（按大组内节点名对应，未对应：%s）。" % (
             info["titles"], info["titles_matched"], info["gold_titles"], info["gold_matched"], info["facts"], info["fact_end_names"],
             "；".join("%s %d" % (d, miss[d]) for d in ("b", "d", "r"))), ""]
    S = {}
    for tag, hub in (("含中枢", True), ("不含中枢", False)):
        L += ["## 1. 度数统计（%s）" % tag, "", "| 群体 | 数量 | 均值 | " + " | ".join("p%d" % p for p in QS) + " |",
              "|---|---|---|" + "---|" * len(QS)]
        for k in ("A", "B", "C", "D", "E", "fb", "fd", "fr"):
            idx = [i for i in allg[k] if hub or not H[i]]
            s = stats(deg, idx)
            S[(tag, k)] = s
            if not s["n"]:
                L.append("| %s | 0 | | %s |" % (lab[k], " | ".join("" for _ in QS)))
                continue
            L.append("| %s | %d | %.2f | %s |" % (lab[k], s["n"], s["mean"], " | ".join("%g" % s["q"][p] for p in QS)))
        bins = ["0", "1"] + ["%d-%d" % (2 ** k, 2 ** (k + 1) - 1) for k in range(1, 13)]
        hist = {k: log_bins(S[(tag, k)].get("x", [])) for k in ("A", "B", "C", "D", "E", "fb", "fd", "fr")}
        used = [b for b in bins if any(hist[k][b] for k in hist)]
        L += ["", "对数分桶直方图（节点数）：", "", "| 群体 | " + " | ".join(used) + " |", "|---|" + "---|" * len(used)]
        for k in hist:
            L.append("| %s | %s |" % (lab[k], " | ".join(str(hist[k][b]) for b in used)))
        xB, xC, xD, xE = (S[(tag, k)]["x"] for k in ("B", "C", "D", "E"))
        L += ["", "Mann–Whitney U（双侧）与 B 内百分位：", "", "| 比较 | U | p | 各自中位数 |", "|---|---|---|---|"]
        for a, b, xa, xb in (("C", "D", xC, xD), ("E", "D", xE, xD)):
            u = mannwhitneyu(xa, xb, alternative="two-sided")
            L.append("| %s vs %s | %.0f | %.3g | %g vs %g |" % (a, b, u.statistic, u.pvalue, np.median(xa), np.median(xb)))
        L += ["", "| 群体 | 在 B 中的度数百分位（中位数；percentileofscore, kind=mean） |", "|---|---|"]
        for k, x in (("C", xC), ("E", xE), ("fb", S[(tag, "fb")]["x"]), ("fd", S[(tag, "fd")]["x"]), ("fr", S[(tag, "fr")]["x"])):
            L.append("| %s | %.1f |" % (lab[k], float(np.median([percentileofscore(xB, v, kind="mean") for v in x]))))
        L.append("")
    # foci: long tail and overlaps
    medB = S[("不含中枢", "B")]["q"][50]
    L += ["## 2. 各方法焦点", "",
          "长尾 = 度数低于 B（不含中枢）的中位数 %g；焦点都不是中枢节点。" % medB, "",
          "| 焦点 | 唯一焦点数 | 度数 < B 中位数的占比 | 与 C 重合 | 与 E 重合 |", "|---|---|---|---|---|"]
    for d in ("b", "d", "r"):
        x = np.asarray([deg[i] for i in F[d]])
        L.append("| %s | %d | %.1f%% | %d | %d |" % (lab["f" + d], len(F[d]), 100 * float((x < medB).mean()), len(F[d] & G["C"]), len(F[d] & G["E"])))
    L.append("")
    # concentration
    conc, n_edges, n_gold = concentration(ctx, gold)
    L += ["## 3. 集中程度", "",
          "三元组出处 = TripleSources（每条三元组抽取自哪些段落）；占比 = 出处含所列段落的三元组 / |edge_list| = %d。"
          "金标段落 = bench 1000 题金标标题对应的语料段落（%d 个金标标题中，与语料段落标题逐字相同的 %d 个）；焦点段落 = 各题出题时的焦点段落（去重）。" % (
              n_edges, info["gold_titles"], n_gold), "",
          "| 段落集合 | 段落数 | 出处在其中的三元组占比 |", "|---|---|---|"]
    for k, (n, share) in conc.items():
        L.append("| %s | %d | %.4f |" % (k, n, share))
    L.append("")
    # wikidata
    w = wikidata(ctx, G)
    L += ["## 4. Wikidata ID 可用性（不联网）", "",
          "- 基准文件 `data/benchmarks/2wikimultihopqa.json`：每题有 `entity_ids`（问题证据实体的 Q 号，以 `_` 连接）与 `evidences_id`（证据三元组的 Q 号形式，"
          "与 `evidences` 逐条对应）。%d 题中有 `entity_ids` 的 %d 题。" % (w["questions"], w["with_entity_ids"]),
          "- 由 `evidences` / `evidences_id` 对齐得到「实体名 → Q 号」%d 对（%d 个不同 Q 号），对应到 KG 节点 %d 个。" % (
              w["names_with_qid"], w["qids"], w["kg_nodes_with_qid"]),
          "- 各群体中有 Q 号的节点数：" + "；".join("%s %d / %d" % (lab[k], w["reach"][k], len(G[k])) for k in ("A", "B", "C", "D", "E")) + "。",
          "- 语料 `2wikimultihopqa_corpus.json`（字段 title、text）、KG 节点属性（id、type、file_id）、HF 2WikiMultihopQA parquet（id、question、answer、"
          "type、evidences、supporting_facts、context）中没有 Wikidata ID 字段。", ""]
    L += trigger_section(ctx, S[("不含中枢", "B")]["x"])
    L += pageview_section(ctx, G, F, lab)
    (REP / "degree_dist.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        fetch_pageviews()
    else:
        main()
