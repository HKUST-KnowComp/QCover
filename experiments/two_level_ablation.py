"""Two-level ablation: retrieval coverage, design coverage and the spread of refine edits, (b) vs (d) ((r) when
its refine is done).

    PYTHONPATH=src:third_party python experiments/two_level_ablation.py retrieve   # embed (cache) + retrieve
    PYTHONPATH=src:third_party python experiments/two_level_ablation.py report     # offline

1. Retrieval coverage, with exp6's setting (experiments/retrieval_coverage_retrieve.py, 2026-10-05, report
   reports/retrieval_coverage/report.md): qcover.retrievers.retrieve_one on the original 2wiki KG, retrievers
   F (DeepRefine stepwise, base_top_k 10, max_hops 3, caps 10/30/50), E100 (retrieve_topk 10, one-hop sample
   100) and D (SimpleGraph top-30), mention rule fuzzy, R_X(q) = the edge_list_idx of the final context; the
   query vectors are put in the call cache in batches of 32, retrieval runs with QCOVER_OFFLINE=1. Each
   question is scored without a region (exp6's bench questions), as only R_X(q) is used here.
   Per design and retriever: |union R| / |edge_list|, overlap = sum |R(q)| / |union R|, the share of the
   B = 30 regions (two_level's, query_set_v2_onepr) with a triple (triples + hub_triples) in the union.
3. Refine spread: every accepted KG change (added edge, relation change) is counted in the B = 30 region of
   each endpoint (two regions when the ends lie in different regions); an endpoint outside every region
   (a hub, a node the refine added, ...) is skipped in favour of the other end; with neither end in a
   region the change is listed apart. Reach, the triple-weighted Gini of edit density (changes / region
   triples), the Lorenz curve, the share of the top 10% regions.
Report: reports/two_level/ablation_coverage.md (+ ablation_lorenz.png). Numbers only.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import retrieval_coverage_retrieve as RC  # noqa: E402
import two_level as M  # noqa: E402

OUT = M.OUT / "ablation"
REP = M.REP
DESIGNS = ("b", "d", "r")
LAB = {"b": "(b) b = 5 小组锚点", "d": "(d) 度数最高的实体", "r": "(r) 随机实体"}
WORKERS = 4


def _jsonl(p):
    return M._jsonl(p)


def regions():
    from qcover.generate import text_grounded as T
    return _jsonl(T.V2 / "regions.jsonl")


def refined(d):
    return (M.S2 / "runs" / M.run_name(d, "deeprefine") / "summary.json").exists()


# ---------------------------------------------------------------- 1. retrieval coverage
def retrieve():
    """questions.jsonl in exp6's format (no region), then exp6's embed and retrieve stages into OUT / retrieval."""
    rdir = OUT / "retrieval"
    rdir.mkdir(parents=True, exist_ok=True)
    RC.OUT = rdir
    rows = [dict(set=d, qid=q["qid"], question=q["question"], region=None)
            for d in DESIGNS for q in _jsonl(M.S2 / ("questions_%s.jsonl" % d))]
    with open(rdir / "questions.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    RC.cmd_embed(argparse.Namespace(batch=RC.BATCH))
    RC.cmd_retrieve(argparse.Namespace(workers=WORKERS, limit=0))


def retrieval_numbers():
    from qcover.io import data as qdata
    rdir = OUT / "retrieval"
    n_edges = len(qdata.load_retrieval_data("2wiki")["edge_list"])
    reg_edges = {r["region"]: {t["edge_list_idx"] for t in r["triples"] + r["hub_triples"]} for r in regions()}
    edge_reg = {}
    for rid, es in reg_edges.items():
        for e in es:
            edge_reg.setdefault(e, set()).add(rid)
    R = {}
    for line in open(rdir / "records.jsonl", encoding="utf-8"):
        x = json.loads(line)
        R.setdefault((x["set"], x["retriever"]), {})[x["qid"]] = x["R"]
    out = []
    for (s, rt), qs in sorted(R.items()):
        union = set().union(*(set(v) for v in qs.values()))
        tot = sum(len(v) for v in qs.values())
        reached = {rid for e in union for rid in edge_reg.get(e, ())}
        out.append(dict(design=s, retriever=rt, n_questions=len(qs), mean_R=tot / len(qs), union=len(union),
                        cov=len(union) / n_edges, overlap=tot / max(len(union), 1), regions_reached=len(reached),
                        regions=len(reg_edges), regions_with_triples=sum(1 for v in reg_edges.values() if v)))
    return out, n_edges


def embed_cost():
    """Embedding API calls of OUT / retrieval / attempts.jsonl (cache misses) and their texts."""
    p = OUT / "retrieval" / "attempts.jsonl"
    c = Counter()
    if p.exists():
        for line in open(p, encoding="utf-8"):
            a = json.loads(line)
            c["lines"] += 1
            if not a.get("cached") and a.get("status") == "ok":
                c["api_calls"] += 1
                c["texts_new"] += a["n_distinct"] - a["n_cached"]
            c["errors"] += a.get("status") == "error"
    return c


# ---------------------------------------------------------------- 3. refine spread
def node_regions():
    out = {}
    for r in regions():
        for n in r.get("entity_node_ids") or []:
            out.setdefault(n, r["region"])
    return out


def spread(d):
    """{region: changes counted there}, Counter of the changes whose ends lie in no region, by kind."""
    from qcover import hubs
    from qcover.io import datasets
    from qcover.refine import guard_eval as G
    g, st = datasets.load("2wiki"), datasets.load_store("2wiki")
    H = hubs.hub_mask(g, st, datasets.spec("2wiki")["hub_degree"], "H_rel+lit")
    hub = {nid for i, nid in enumerate(g.node_ids) if H[i]}
    nreg = node_regions()
    ch = G.load_changes(M.S2 / "runs" / M.run_name(d, "deeprefine"))
    added_nodes = {c.get("key", c.get("node_key")) for c in ch["added_nodes"]}
    per, apart, n = Counter(), Counter(), 0

    def kind(k):
        return "hub" if k in hub else ("added_node" if k in added_nodes else "other")
    for c in ch["added_edges"] + ch["relation_changed"]:
        n += 1
        ends = [c["head_key"], c["tail_key"]]
        rs = {nreg[k] for k in ends if k in nreg}
        if not rs:
            apart["+".join(sorted(kind(k) for k in ends))] += 1
        for r in rs:
            per[r] += 1
    return per, apart, n, dict(added=len(ch["added_edges"]), relation_changed=len(ch["relation_changed"]))


def lorenz(per, weight):
    """Regions with triples, by edit density ascending -> (x = cumulative triple share, y = cumulative change
    share, weighted Gini)."""
    rids = [r for r, w in weight.items() if w > 0]
    dens = np.array([per.get(r, 0) / weight[r] for r in rids])
    w = np.array([weight[r] for r in rids], dtype=float)
    c = np.array([per.get(r, 0) for r in rids], dtype=float)
    o = np.argsort(dens, kind="stable")
    x = np.concatenate([[0], np.cumsum(w[o]) / w.sum()])
    y = np.concatenate([[0], np.cumsum(c[o]) / max(c.sum(), 1)])
    gini = 1 - float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1])))
    return x, y, gini


def spread_numbers():
    weight = {r["region"]: len(r["triples"]) + len(r["hub_triples"]) for r in regions()}
    out = {}
    for d in DESIGNS:
        if not refined(d):
            continue
        per, apart, n, kinds = spread(d)
        x, y, gini = lorenz(per, weight)
        counts = sorted(per.values(), reverse=True)
        top = int(np.ceil(0.1 * len(weight)))
        out[d] = dict(n=n, kinds=kinds, apart=dict(apart), reached=len(per), regions=len(weight),
                      regions_with_triples=sum(1 for w in weight.values() if w), gini=gini, x=x, y=y,
                      counted=sum(per.values()), top10=sum(counts[:top]) / max(sum(per.values()), 1), top_n=top,
                      reached_zero_triple=sum(1 for r in per if weight.get(r, 0) == 0))
    return out


def plot_lorenz(sp, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"b": "#2a78d6", "d": "#eb6834", "r": "#1baf7a"}
    names = {"b": "(b) sub-group anchors", "d": "(d) top-degree entities", "r": "(r) random entities"}
    ink, muted = "#1f2328", "#5f6368"
    fig, ax = plt.subplots(figsize=(5.2, 5.0), dpi=150)
    ax.plot([0, 1], [0, 1], color="#9aa0a6", lw=1, ls="--", label="equal density")
    for d, s in sp.items():
        ax.plot(s["x"], s["y"], color=colors[d], lw=2, label="%s, Gini %.3f" % (names[d], s["gini"]))
    ax.set_xlabel("cumulative share of region triples (regions by edit density, ascending)", color=ink, fontsize=8.5)
    ax.set_ylabel("cumulative share of KG changes", color=ink, fontsize=8.5)
    ax.set_title("Refine edits over the B = 30 regions (Lorenz curve)", fontsize=10, color=ink)
    ax.tick_params(colors=muted)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(color="#e3e5e8", lw=0.6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- 2. design coverage
B_SUB = 5


def design_coverage():
    """Partition coverage of (b)'s two levels with Theorem 1' bounds, and focus coverage (r = 0) of (b) (d) (r).

    Weights are CERT's (口径 A; a vertex's hub triples are one item of weight h(x)); m' as CERT's.
    Level 1: the B = 30 regions (run_cert, B = 30), C30 = 1 - w(Cut30) / m'.
    Level 2: inside each region the b = 5 partition two_level uses (hybrid_partition, tree solver dp, hub charge
    capped at b); per region Theorem 1' gives T_R <= cut5_R <= T_R + w(E(C_R)), so
    1 - (w(Cut30) + sum (T_R + w(E(C_R)))) / m' <= C2 = 1 - (w(Cut30) + sum cut5_R) / m' <= 1 - (w(Cut30) + sum T_R) / m'.
    Groups with a question: the groups whose anchor got a valid single-v3 question.
    Focus coverage: a region item (an induced edge of the region, or a vertex's hub bundle) whose endpoint is a
    focus with a valid question in that region (r = 0), weight / m'."""
    from qcover import hubs
    from qcover.generate import text_grounded as T
    from qcover.io import datasets
    from qcover.io.graph import internal_weight
    from qcover.partition import run_cert
    from qcover.partition.cert import hybrid_partition
    import scipy.sparse as sp
    g, st = datasets.load("2wiki"), datasets.load_store("2wiki")
    H = hubs.hub_mask(g, st, datasets.spec("2wiki")["hub_degree"], "H_rel+lit")
    A = g.A
    run = run_cert(A, g.meta, H, M.B_REGION, names=g.names)
    s30 = run.stats
    m = run.m_effective
    h = hubs.hub_charge(A, H)
    N = hubs.build_N(g, st)[0]
    pos = {nid: i for i, nid in enumerate(g.node_ids)}
    regs = regions()
    verts = {r["region"]: np.sort(np.asarray([pos[n] for n in r["entity_node_ids"]], dtype=np.int64)) for r in regs}
    # the regions two_level uses are this CERT run's
    mine = {frozenset(v.tolist()) for v in verts.values()}
    theirs = {frozenset(np.asarray(x).tolist()) for x in run.regions}
    same_partition = mine == theirs
    W = {rid: internal_weight(A, v) + float(h[v].sum()) for rid, v in verts.items()}
    cut30 = m - sum(W.values())
    # level 2
    qb = _jsonl(M.S2 / "questions_b.jsonl")
    with_q = {(q["region"], q["qid"].split("-")[3]) for q in qb}               # tl2-b-r<region>-g<k>-q<j>
    T_sum = EC_sum = cut5 = kept_q = capped = groups_n = no_anchor = w_noanc = w_anc = 0.0
    anchors_all, anchors_q = {}, {}
    gmap, n_groups_all, rinfo = {}, 0, {}                 # vertex -> (region, group index); per region (b) facts
    triple_groups = set()
    for rid, v in verts.items():
        hc = np.minimum(h, B_SUB)
        capped += int((h[v] > B_SUB).sum())
        hy = hybrid_partition(A, v, B_SUB, hc, tree_solver="dp")
        T_sum += hy["peri_cut_weight"]
        EC_sum += hy["core_triples"]
        groups = [np.sort(np.asarray(x, dtype=np.int64)) for x in hy["regions"]]
        n_groups_all += len(groups)
        info = rinfo.setdefault(rid, Counter())
        kept = 0.0
        k = 0
        for gi, grp in enumerate(groups):
            for i in grp.tolist():
                gmap[i] = (rid, gi)
            w_g = internal_weight(A, grp) + float(h[grp].sum())
            kept += w_g
            if internal_weight(A, grp) + float(hc[grp].sum()) <= 0:            # focus_sets' rule (capped charge)
                continue
            groups_n += 1
            info["groups"] += 1
            triple_groups.add((rid, gi))
            anc, _tied = M.group_anchor(A, grp, h, N)
            key = "g%d" % k
            k += 1
            if anc is None:
                no_anchor += 1
                w_noanc += w_g
                continue
            info["anchors"] += 1
            if (rid, key) in with_q:
                info["anchors_q"] += 1
            w_anc += w_g
            anchors_all.setdefault(rid, set()).add(anc)
            if (rid, key) in with_q:
                anchors_q.setdefault(rid, set()).add(anc)
                kept_q += w_g
        cut5 += W[rid] - kept
    C30 = 1 - cut30 / m
    C2 = 1 - (cut30 + cut5) / m
    part = dict(m=m, same_partition=same_partition, regions=len(verts), cut30=cut30, C30=C30, s30=s30,
                cut5=cut5, T_sum=T_sum, EC_sum=EC_sum, C2=C2, C2_lower=1 - (cut30 + T_sum + EC_sum) / m,
                C2_upper=1 - (cut30 + T_sum) / m, groups=groups_n, no_anchor=no_anchor, capped=capped,
                groups_with_q=sum(len(v) for v in anchors_q.values()), C2_with_q=kept_q / m,
                C2_anchored=w_anc / m, C2_no_anchor=w_noanc / m)
    # focus coverage
    up = sp.triu(A, k=1).tocsr()

    def covered(foci):
        """weight of region items with an endpoint in foci[region] (r = 0)."""
        tot = 0.0
        for rid, F in foci.items():
            v = verts[rid]
            inR = np.zeros(A.shape[0], dtype=bool)
            inR[v] = True
            fm = np.zeros(A.shape[0], dtype=bool)
            fm[list(F)] = True
            sub = up[v][:, v].tocoo()
            vv = v
            tot += float(sub.data[fm[vv[sub.row]] | fm[vv[sub.col]]].sum()) + float(h[list(F)].sum())
        return tot
    foci = {"b": anchors_q, "b_all": anchors_all}
    names = {}
    for rid, v in verts.items():
        for i in v.tolist():
            names.setdefault((rid, g.names[i]), i)
    for d in ("d", "r"):
        F = {}
        for q in _jsonl(M.S2 / ("questions_%s.jsonl" % d)):
            i = names.get((q["region"], q["focus"]))
            if i is not None:
                F.setdefault(q["region"], set()).add(i)
        foci[d] = F
    gens = _jsonl(M.S2 / "generations.jsonl")
    st_b = Counter(x["status"] for x in gens if "b" in x["in_sets"])
    focus = {k: dict(foci=sum(len(v) for v in F.values()), regions=len(F), cov=covered(F) / m) for k, F in foci.items()}
    hub_names = {g.names[i] for i in np.flatnonzero(H)}
    part.update(gmap=gmap, n_groups_all=n_groups_all, rinfo=rinfo, names=names, hub_names=hub_names, triple_groups=triple_groups,
                zero_triple_regions={rid for rid, w in W.items() if w <= 0})
    return part, focus, st_b


_DC = []


def design_cached():
    if not _DC:
        _DC.append(design_coverage())
    return _DC[0]


# ---------------------------------------------------------------- 4. questions over the regions
def region_questions(part):
    """Per design: each valid question's focus -> its B = 30 region (the focus's own vertex; a focus that is a
    hub is counted apart) and its (b) b = 5 group; region / group coverage, questions per region."""
    out = {}
    regs = sorted(part["rinfo"])
    for d in DESIGNS:
        p = M.S2 / ("questions_%s.jsonl" % d)
        if not p.exists():
            continue
        per_r, per_g, c = Counter(), Counter(), Counter()
        for q in _jsonl(p):
            c["questions"] += 1
            i = part["names"].get((q["region"], q["focus"]))
            if i is None:
                c["hub" if q["focus"] in part["hub_names"] else "unmatched"] += 1
                continue
            rid, gi = part["gmap"][i]
            per_r[rid] += 1
            per_g[(rid, gi)] += 1
        counts = np.array([per_r.get(r, 0) for r in regs])
        top = int(np.ceil(0.1 * len(regs)))
        out[d] = dict(c=c, regions_with=len(per_r), regions=len(regs), groups_with=len(per_g),
                      groups_with_triples=sum(1 for k in per_g if k in part["triple_groups"]),
                      zero=int((counts == 0).sum()), min=int(counts.min()), median=float(np.median(counts)), max=int(counts.max()),
                      top10=float(np.sort(counts)[::-1][:top].sum() / max(counts.sum(), 1)), top_n=top,
                      median_nonzero=float(np.median(counts[counts > 0])) if (counts > 0).any() else 0.0, per_r=per_r)
    # (b): regions without a valid question, by reason
    if "b" in out:
        why = Counter()
        for rid, info in part["rinfo"].items():
            if out["b"]["per_r"].get(rid):
                continue
            if rid in part["zero_triple_regions"] or not info["groups"]:
                why["zero_triple"] += 1
            elif not info["anchors"]:
                why["no_anchor"] += 1
            elif not info["anchors_q"]:
                why["all_failed"] += 1
            else:
                why["other"] += 1
        out["b"]["why"] = why
    return out


def section4(part):
    rq = region_questions(part)
    L = ["## 4. 题目层面的区域覆盖（离线）", "",
         "每道合格题按其焦点实体归属 B = 30 大组（焦点节点所在的大组）与 b = 5 小组（小组以 (b) 的划分为准，三组用同一划分）；"
         "焦点是中枢节点（不在任何大组）的单列。小组：b = 5 再划分得到的全部 %d 个小组（含零三元组小组），其中有三元组的 %d 个。"
         "(r) 用已出的题（refine 未完成不影响本节）。" % (part["n_groups_all"], part["groups"]), "",
         "| 设计 | 题数 | 焦点为中枢 / 未对应到节点 | 有题的大组（/ 3963） | 有题的小组（/ %d） | 其中有三元组的（/ %d） | 0 题大组 | 每大组题数 最小 / 中位数 / 最大（有题大组的中位数） | 题数最多的前 10%% 大组（%d 个）占全部题 |" % (
             part["n_groups_all"], part["groups"], int(np.ceil(0.1 * 3963))), "|---|---|---|---|---|---|---|---|---|"]
    for d, x in rq.items():
        L.append("| %s | %d | %d / %d | %d（%.1f%%） | %d（%.1f%%） | %d（%.1f%%） | %d | %d / %g / %d（%g） | %.1f%% |" % (
            LAB[d], x["c"]["questions"], x["c"]["hub"], x["c"]["unmatched"], x["regions_with"], 100 * x["regions_with"] / x["regions"],
            x["groups_with"], 100 * x["groups_with"] / part["n_groups_all"], x["groups_with_triples"],
            100 * x["groups_with_triples"] / part["groups"], x["zero"], x["min"], x["median"], x["max"], x["median_nonzero"], 100 * x["top10"]))
    if "b" in rq:
        w = rq["b"]["why"]
        L += ["", "(b) 中没有任何合格题的大组：%d 个。原因：零三元组大组（没有有三元组的小组，因而没有锚点）%d；有三元组的小组都没有可选锚点 %d；"
              "有锚点但锚点全部出题失败（无合格题）%d%s。" % (
                  sum(w.values()), w["zero_triple"], w["no_anchor"], w["all_failed"], "；其他 %d" % w["other"] if w["other"] else "")]
    L.append("")
    return L


# ---------------------------------------------------------------- report
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["retrieve", "report", "design"])
    args = ap.parse_args(argv)
    {"retrieve": retrieve, "report": report, "design": _print_design}[args.stage]()


def _print_design():
    part, focus, st_b = design_cached()
    skip = ("s30", "gmap", "rinfo", "names", "hub_names", "zero_triple_regions", "triple_groups")
    print(json.dumps(dict(part={k: v for k, v in part.items() if k not in skip}, s30=part["s30"], focus=focus, st_b=st_b),
                     indent=1, default=float))


RT_LABEL = {"F": "F（DeepRefine 逐步，10/30/50）", "E100": "E100", "D": "D（SimpleGraph top-30）"}


def report():
    L = ["# 两层划分消融：覆盖与 refine 分布（(b) vs (d)，(r)）", "",
         "代码：`experiments/two_level_ablation.py`；结果在 `runs/refine/two_level/ablation/`（git 忽略）。只列数字，不作结论。", ""]
    # 1
    L += ["## 1. 检索覆盖（题目层面）", "",
          "设置沿用 10 月第二周的检索覆盖率实验（实验 6，`experiments/retrieval_coverage_retrieve.py`，提交 7a8b49e，2026-10-05；"
          "报告 `reports/retrieval_coverage/report.md`）：`qcover.retrievers.retrieve_one` 在 original 2wiki KG 上检索，"
          "检索器 F（DeepRefine 逐步检索、去掉 LLM 判断：base_top_k 10、max_hops 3、每步上限 10/30/50）、E100（retrieve_topk 10、"
          "一跳采样 100）、D（SimpleGraph top-30）；提及规则 fuzzy；R_X(q) = 最终上下文的 edge_list_idx。问题向量先按 32 条一批写入调用缓存，"
          "检索在 QCOVER_OFFLINE=1 下进行。每道题不带区域检索（同实验 6 的 bench 题），只用 R_X(q)。", "",
          "覆盖 = |∪R| / |edge_list|；重叠度 = Σ|R(q)| / |∪R|；触达大组 = B = 30 的 3963 个大组中，至少一条大组三元组（triples + hub_triples）在 ∪R 中的大组。", ""]
    rdir = OUT / "retrieval"
    n_q = sum(1 for _ in open(rdir / "questions.jsonl", encoding="utf-8")) if (rdir / "questions.jsonl").exists() else 0
    n_rec = sum(1 for _ in open(rdir / "records.jsonl", encoding="utf-8")) if (rdir / "records.jsonl").exists() else 0
    if n_q and n_rec >= n_q * len(RC.RETRIEVERS):
        rows, n_edges = retrieval_numbers()
        L += ["|edge_list| = %d。" % n_edges, "",
              "| 设计 | 检索器 | 题数 | 平均每题检索数 | ∪R | 覆盖 | 重叠度 | 触达大组（/ 3963；/ 有三元组的 %d） |" % rows[0]["regions_with_triples"],
              "|---|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda x: (DESIGNS.index(x["design"]), ("F", "E100", "D").index(x["retriever"]))):
            L.append("| %s | %s | %d | %.1f | %d | %.4f | %.2f | %d（%.1f%%；%.1f%%） |" % (
                LAB[r["design"]], RT_LABEL[r["retriever"]], r["n_questions"], r["mean_R"], r["union"], r["cov"], r["overlap"],
                r["regions_reached"], 100 * r["regions_reached"] / r["regions"], 100 * r["regions_reached"] / r["regions_with_triples"]))
        L.append("")
    else:
        L += ["检索未完成（%d / %d 条记录）。" % (n_rec, n_q * len(RC.RETRIEVERS)), ""]
    # 2
    part, focus, st_b = design_cached()
    s = part["s30"]
    L += ["## 2. 设计覆盖与理论界", "",
          "权重为 CERT 的口径 A（一对节点的权重 = 合并的关系数；一个顶点进入中枢 H 的全部三元组为一项，权重 h(x)），"
          "m′ = m − w(H, H) = %d。" % part["m"], "",
          "### 2.1 划分覆盖（CERT 定义：落在区域内的三元组权重 / m′）", "",
          "B = 30 层：`qcover.partition.run_cert`（tree solver dp，H_rel+lit），与 two_level 使用的 3963 个大组%s。"
          "Theorem 1′：下界 1 − (T_tot + w(E(C)))/m′ ≤ Cov = 1 − w(Cut)/m′ ≤ 上界 1 − T_tot/m′（上界对任何合法划分成立）。" % (
              "逐个相同" if part["same_partition"] else "**不一致**"), "",
          "b = 5 层（(b)）：每个大组内用 two_level 的再划分（hybrid_partition，tree solver dp，中枢负荷截断到 b；截断的顶点 %d 个，"
          "P2′ 对它们不成立），对每个大组的子图用 Theorem 1′：T_R ≤ cut5_R ≤ T_R + w(E(C_R))。两层合成（以 B = 30 层的实际划分为条件）："
          "1 − (w(Cut30) + Σ(T_R + w(E(C_R))))/m′ ≤ C2 = 1 − (w(Cut30) + Σ cut5_R)/m′ ≤ 1 − (w(Cut30) + Σ T_R)/m′。" % part["capped"], "",
          "| 层 | 实测覆盖 | 下界 | 上界 | 割（实测） | T_tot / Σ T_R | w(E(C)) / Σ w(E(C_R)) |", "|---|---|---|---|---|---|---|",
          "| B = 30（大组） | %.4f | %.4f | %.4f | %d | %d | %d |" % (s["coverage"], s["lower_bound_coverage"], s["upper_bound_coverage"],
                                                            s["cut_weight"], s["t_tot"], s["w_core_edges"]),
          "| B = 30 + b = 5（(b) 的小组） | %.4f | %.4f | %.4f | %d + %d | %d | %d |" % (part["C2"], part["C2_lower"], part["C2_upper"],
                                                                                part["cut30"], part["cut5"], part["T_sum"], part["EC_sum"]), "",
          "(b) 的小组：有三元组的 %d 个；其中无可选锚点 %d 个（权重占 m′ 的 %.4f）；有锚点 %d 个（%.4f）；锚点出到合格题 %d 个（%.4f）。"
          "因焦点无合格题（%d 个）造成的划分覆盖损失：%.4f。" % (
              part["groups"], part["no_anchor"], part["C2_no_anchor"], part["groups"] - part["no_anchor"], part["C2_anchored"],
              part["groups_with_q"], part["C2_with_q"], st_b["no_valid_question"], part["C2_anchored"] - part["C2_with_q"]), "",
          "### 2.2 焦点覆盖（三组同一定义，r = 0）", "",
          "大组三元组（大组诱导边，及大组内顶点的中枢三元组）中，至少一端是该大组内「出过合格题的焦点」的权重 / m′。"
          "(b) 的焦点是小组锚点；(d) (r) 的焦点是出过题的实体（(r) 用已出的 11382 道题的焦点）；一个节点只属于一个大组。无理论界。", "",
          "| 设计 | 焦点数 | 有焦点的大组 | 焦点覆盖 |", "|---|---|---|---|"]
    for k, lab in (("b", LAB["b"]), ("b_all", "(b) 若 6383 个锚点都出到合格题"), ("d", LAB["d"]), ("r", LAB["r"])):
        f = focus[k]
        L.append("| %s | %d | %d | %.4f |" % (lab, f["foci"], f["regions"], f["cov"]))
    L += ["", "(b) 因焦点无合格题（%d 个）造成的焦点覆盖损失：%.4f。" % (st_b["no_valid_question"], focus["b_all"]["cov"] - focus["b"]["cov"]), ""]
    # 3
    sp = spread_numbers()
    L += ["## 3. refine 分布", "",
          "改动 = refine 前后 KG 的净差（`changes/`）：新增边与关系变更的边（一条边多次关系修正只计一次）；只接受插入，没有删除。"
          "每条改动计入其端点所在的 B = 30 大组（两端在不同大组时两个大组各计一次）；端点不在任何大组（中枢节点、refine 新建的节点）时按另一端计；"
          "两端都不在大组的单列。编辑密度 = 大组计入的改动数 / 大组三元组数（triples + hub_triples）；Gini 按大组三元组数加权，"
          "只含有三元组的大组（落在零三元组大组的改动不计入 Gini 与洛伦兹曲线，单列）。", "",
          "| 设计 | 改动（新增边 / 关系变更） | 计入大组的次数 | 两端都不在大组 | 区域触达（/ 3963；/ 有三元组的 3729） | 落在零三元组大组的大组数 | 加权 Gini | 前 10%% 大组（%d 个）改动占比 |" % (
              int(np.ceil(0.1 * 3963))), "|---|---|---|---|---|---|---|---|"]
    for d in DESIGNS:
        if d not in sp:
            L.append("| %s | refine 未完成，待补 | | | | | | |" % LAB[d])
            continue
        x = sp[d]
        L.append("| %s | %d（%d / %d） | %d | %s | %d（%.1f%%；%.1f%%） | %d | %.3f | %.1f%% |" % (
            LAB[d], x["n"], x["kinds"]["added"], x["kinds"]["relation_changed"], x["counted"],
            "；".join("%s %d" % (k, v) for k, v in sorted(x["apart"].items())) or "0", x["reached"], 100 * x["reached"] / x["regions"],
            100 * (x["reached"] - x["reached_zero_triple"]) / x["regions_with_triples"], x["reached_zero_triple"], x["gini"], 100 * x["top10"]))
    plot_lorenz(sp, REP / "ablation_lorenz.png")
    L += ["", "两端都不在大组：hub = 中枢节点，added_node = refine 新建的节点。", "", "![Lorenz](ablation_lorenz.png)", "",
          "洛伦兹曲线数据（每 10% 三元组一个点）：", "", "| 设计 | " + " | ".join("%d%%" % p for p in range(10, 101, 10)) + " |",
          "|---|" + "---|" * 10]
    for d, x in sp.items():
        ys = [float(np.interp(p / 100, x["x"], x["y"])) for p in range(10, 101, 10)]
        L.append("| %s | %s |" % (LAB[d], " | ".join("%.3f" % v for v in ys)))
    L.append("")
    L += section4(part)
    # cost
    c = embed_cost()
    qs = [json.loads(x)["question"] for x in open(rdir / "questions.jsonl", encoding="utf-8")] if (rdir / "questions.jsonl").exists() else []
    avg_chars = float(np.mean([len(q) for q in qs])) if qs else 0.0
    L += ["## 费用", "",
          "第 2、3 项离线，无调用。第 1 项：嵌入（%s）attempts %d 行，其中 API 调用 %d 次、新嵌入的问题文本 %d 条（其余命中缓存），失败 %d 次；检索离线。"
          "按平均 %.0f 字符 / 题（约 %.0f token）估计新嵌入约 %.2f M token；.env 未配置嵌入单价，按 $0.02 / M token（假设）计约 $%.4f。" % (
              config.env("QCOVER_EMB_MODEL", "Qwen3-Embedding"), c["lines"], c["api_calls"], c["texts_new"], c["errors"], avg_chars,
              avg_chars / 4, c["texts_new"] * avg_chars / 4 / 1e6, 0.02 * c["texts_new"] * avg_chars / 4 / 1e6), ""]
    (REP / "ablation_coverage.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
