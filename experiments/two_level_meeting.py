"""Two-level partition: material for the meeting (offline, no API call).

    PYTHONPATH=src:third_party python experiments/two_level_meeting.py extra     # items 1-5 -> meeting_extra.md
    PYTHONPATH=src:third_party python experiments/two_level_meeting.py summary   # summary_for_meeting.md + figures/

extra   1. SimpleGraph / ToG at topN 10 / 20 / 30, the questions whose EM (reader correction protocol) went 1 -> 0
           against original: does the context given to the reader contain the gold answer string (normalized)?
        2. the crowding baseline (two_level_s4.crowd_base, now with (r)) -> step4_crowd.md, summarised here
        3. the full KG (hubs included) ranked by triple degree: hubs among the top 1000 / 3000 / 5817, the top 30
        4. the triples retriever F leaves out of (b)'s retrieval union: their regions, endpoint degrees, examples
        5. the 234 zero-triple B = 30 regions: where they come from, node kinds, examples
summary the committed reports' numbers, condensed (tables parsed from the .md files, so they are those reports'
        numbers exactly), and four figures.
Numbers only.
"""
from __future__ import annotations

import re
import sys
from collections import Counter

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import two_level as M  # noqa: E402

REP = M.REP
FIG = REP / "figures"
COLORS = {"b": "#2a78d6", "c": "#eb6834", "d": "#1baf7a", "r": "#eda100"}       # reference palette, slots 1-4
INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e1"
DLAB = {"b": "(b) sub-group anchors", "c": "(c) entities with a passage", "d": "(d) top-degree entities", "r": "(r) random entities"}


def _jsonl(p):
    return M._jsonl(p)


# ---------------------------------------------------------------- extra
def wrong_with_answer():
    """Item 1: per topN, retriever, KG: EM 1 -> 0 questions; contexts holding the gold answer string."""
    import two_level_s3 as S3
    from qcover.generate.checks import norm
    sp = {t: tuple("%s@%d" % (s, t) for s in ("dev", "ext", "test")) for t in (20, 30)}
    res_c, _n = S3.corrected3(("dev", "ext", "test") + sp[20] + sp[30])
    qs = S3.questions3()
    out = []
    for t in (10, 20, 30):
        splits = ("dev", "ext", "test") if t == 10 else sp[t]
        res = {}
        for kg in ("original", "b", "c", "d", "r"):
            if all((kg, s) in res_c for s in splits):
                d = {}
                for s in splits:
                    d.update(res_c[(kg, s)])
                res[kg] = d
        base = res["original"]
        for rt in S3.TOPN_RETRIEVERS:
            for kg in ("b", "c", "d", "r"):
                if kg not in res:
                    continue
                new = res[kg]
                broken = [q for q in base if base[q].get(rt + "_em") == 1 and new.get(q, {}).get(rt + "_em") == 0]
                has = 0
                for q in broken:
                    g = norm(qs[q]["answer"])
                    ctx = norm(" ".join(str(x) for x in (new[q].get(rt + "_passages") or [])))
                    has += bool(g) and g in ctx
                out.append(dict(topn=t, rt=rt, kg=kg, n=len(broken), has=has, n_q=len(base)))
    return out


def top_degree():
    import two_level_degree as DG
    ctx = DG.load()
    deg, H, names = ctx["deg"], ctx["H"], ctx["g"].names
    order = sorted(range(len(deg)), key=lambda i: (-deg[i], i))
    cuts = {k: int(sum(H[i] for i in order[:k])) for k in (1000, 3000, 5817)}
    top = [(names[i], float(deg[i]), bool(H[i])) for i in order[:30]]
    return cuts, top, int(H.sum()), len(deg)


def uncovered_b():
    """Item 4: triples outside (b)'s retrieval union under F."""
    import json
    import two_level_ablation as AB
    import two_level_degree as DG
    from qcover.generate import text_grounded as T
    ctx = DG.load()
    data, deg, H = ctx["data"], ctx["deg"], ctx["H"]
    pos = {nid: i for i, nid in enumerate(ctx["g"].node_ids)}
    union = set()
    for line in open(AB.OUT / "retrieval" / "records.jsonl", encoding="utf-8"):
        x = json.loads(line)
        if x["set"] == "b" and x["retriever"] == "F":
            union.update(x["R"])
    el = data["edge_list"]
    unc = [e for e in range(len(el)) if e not in union]
    regs = _jsonl(T.V2 / "regions.jsonl")
    edge_reg = {}
    node_reg = {}
    for r in regs:
        for t in r["triples"] + r["hub_triples"]:
            edge_reg.setdefault(t["edge_list_idx"], set()).add(r["region"])
        for n in r["entity_node_ids"]:
            node_reg.setdefault(n, r["region"])
    with_tri = {r["region"] for r in regs if r["triples"] or r["hub_triples"]}
    has_q = {q["region"] for q in _jsonl(M.S2 / "questions_b.jsonl")}
    no_q = with_tri - has_q
    kind, in_noq, ends = Counter(), 0, []
    rows = []
    for e in unc:
        s, o = el[e]
        rs = edge_reg.get(e, set())
        if s == o:
            k = "自环"
        elif rs:
            k = "大组三元组"
        elif s in pos and o in pos and H[pos[s]] and H[pos[o]]:
            k = "两端都是中枢"
        else:
            k = "大组间割边"
        kind[k] += 1
        in_noq += bool(rs & no_q)
        for n in (s, o):
            if n in pos:
                ends.append(deg[pos[n]])
        rel = data["KG"].edges[el[e]].get("relation", "") if data["KG"].has_edge(*el[e]) else ""
        nm = lambda n: data["KG"].nodes[n].get("id", n) if n in data["KG"].nodes else n  # noqa: E731
        rows.append(dict(e=e, head=nm(s), rel=rel, tail=nm(o), kind=k, regions=sorted(rs),
                         deg=(deg[pos[s]] if s in pos else None, deg[pos[o]] if o in pos else None)))
    ends = np.asarray(ends, dtype=float)
    return dict(n=len(unc), total=len(el), kind=kind, in_noq=in_noq, no_q=len(no_q), regions=len({r for x in rows for r in x["regions"]}),
                ends=ends, rows=rows)


def zero_regions():
    """Item 5: the B = 30 regions without triples."""
    import two_level_degree as DG
    from qcover.generate import text_grounded as T
    ctx = DG.load()
    data, deg = ctx["data"], ctx["deg"]
    pos = {nid: i for i, nid in enumerate(ctx["g"].node_ids)}
    kg = data["KG"]
    self_loop = {s for s, o in data["edge_list"] if s == o}
    regs = [r for r in _jsonl(T.V2 / "regions.jsonl") if not (r["triples"] or r["hub_triples"])]
    sizes = Counter(len(r["entity_node_ids"]) for r in regs)
    kinds, typ, rows = Counter(), Counter(), []
    A, names = ctx["g"].A.tocsr(), ctx["g"].names
    nbr, degs = Counter(), Counter()
    for r in regs:
        for n in r["entity_node_ids"]:
            d = float(deg[pos[n]])
            degs[int(d)] += 1
            i = pos[n]
            for j in A.indices[A.indptr[i]:A.indptr[i + 1]].tolist():
                nbr[names[j]] += 1
            k = ("关系图中无边（度数 0）" + ("，只有自环" if n in self_loop else "")) if d == 0 else "只有大组间割边"
            kinds[k] += 1
            typ[kg.nodes[n].get("type", "?") if n in kg.nodes else "不在 KG"] += 1
            if len(rows) < 10:
                ps = sum(1 for _ in kg.neighbors(n)) if n in kg.nodes else 0
                rows.append(dict(region=r["region"], name=kg.nodes[n].get("id", n) if n in kg.nodes else n, deg=d, self_loop=n in self_loop,
                                 kg_neighbors=ps, type=kg.nodes[n].get("type", "?") if n in kg.nodes else "?"))
    return dict(n=len(regs), sizes=sizes, kinds=kinds, typ=typ, rows=rows, degs=degs, nbr=nbr)


def extra():
    import two_level_s3 as S3
    import two_level_s4 as S4
    L = ["# 两层划分：会前补充（离线）", "",
         "代码：`experiments/two_level_meeting.py extra`。只列数字，不作结论，无 API 调用。", ""]
    # 1
    w = wrong_with_answer()
    L += ["## 1. EM 变错的题：上下文是否含金标答案", "",
          "SimpleGraph、ToG；topN = 10 / 20 / 30；题集 dev 500 + ext_1447 + test 500（2447 题）；阅读修正协议下 EM 1 → 0（相对同一 topN 的 original）。"
          "含答案 = 交给阅读模型的上下文（该检索器的 top-N 项拼接）规范化后包含规范化的金标答案字符串（`qcover.generate.checks.norm`）。(r) 只评测了 topN 10 / 20。", "",
          "| topN | 检索器 | KG | EM 变错 | 含答案仍答错 | 不含答案 |", "|---|---|---|---|---|---|"]
    for x in w:
        L.append("| %d | %s | %s | %d | %d（%.1f%%） | %d（%.1f%%） |" % (
            x["topn"], S3.PE.LABEL[x["rt"]], M.S2_LABEL[x["kg"]], x["n"], x["has"], 100 * x["has"] / max(x["n"], 1),
            x["n"] - x["has"], 100 * (x["n"] - x["has"]) / max(x["n"], 1)))
    L.append("")
    # 2
    S4.crowd_base()
    cb = _jsonl(S4.OUT / "crowd_base.jsonl")
    L += ["## 2. 挤占基线（dev，topN = 10；定义同 step3；完整表见 `step4_crowd.md`，本次重新生成并加入 (r)）", "",
          "| 检索器 | KG | 变对 | 答对 → 答对 | 答错 → 答错 | 变错 |", "|---|---|---|---|---|---|"]
    for rt in S3.TOPN_RETRIEVERS:
        for kg in ("b", "c", "d", "r"):
            cells = []
            for a, b in ((0, 1), (1, 1), (0, 0), (1, 0)):
                rs = [r for r in cb if r["rt"] == rt and r["kg"] == kg and r["em0"] == a and r["em1"] == b]
                both = sum(1 for r in rs if r["pushed"] and r["entered_changed"])
                cells.append("%d / %d（%.1f%%）" % (both, len(rs), 100 * both / max(len(rs), 1)))
            L.append("| %s | %s | %s |" % (S3.PE.LABEL[rt], M.S2_LABEL[kg], " | ".join(cells)))
    L += ["", "单元格 = 挤占题数 / 该类题数（挤占占比）。", ""]
    # 3
    cuts, top, nh, nn = top_degree()
    L += ["## 3. 含中枢的完整 KG 按度数排序", "",
          "度数同 degree_dist.md（三元组度数，口径 A）；全部 %d 个节点，其中中枢（H_rel+lit）%d 个；同度数按节点序号。" % (nn, nh), "",
          "| 前 N 个 | 其中中枢 | 占比 |", "|---|---|---|"]
    for k, v in cuts.items():
        L.append("| %d | %d | %.1f%% |" % (k, v, 100 * v / k))
    L += ["", "度数最高的 30 个节点：", "", "| 名次 | 节点名 | 度数 | 中枢 |", "|---|---|---|---|"]
    for i, (n, d, hb) in enumerate(top, 1):
        L.append("| %d | %s | %g | %s |" % (i, n.replace("|", "/"), d, "是" if hb else "否"))
    L.append("")
    # 4
    u = uncovered_b()
    e = u["ends"]
    L += ["## 4. 检索器 F 下 (b) 未覆盖的三元组", "",
          "(b) 的 11382 道题在 original KG 上用检索器 F 检索（`ablation_coverage.md` 第 1 节），未进入检索并集的三元组：%d / %d。" % (u["n"], u["total"]), "",
          "| 类别 | 数量 |", "|---|---|"] + ["| %s | %d |" % (k, v) for k, v in u["kind"].items()] + [
          "", "- 落在 %d 个大组（大组三元组 = 大组诱导边与中枢三元组）；其中落在 (b) 没有合格题的 %d 个有三元组大组里的：%d 条。" % (
              u["regions"], u["no_q"], u["in_noq"]),
          "- 端点度数（每条三元组两个端点，%d 个）：均值 %.2f，p10 / p25 / p50 / p75 / p90 = %s；度数 = 1 的端点 %d 个。" % (
              len(e), e.mean(), " / ".join("%g" % np.percentile(e, p) for p in (10, 25, 50, 75, 90)), int((e == 1).sum())), "",
          "例子（前 10 条，按 edge_list 序号）：", "", "| 序号 | 头 | 关系 | 尾 | 类别 | 大组 | 端点度数 |", "|---|---|---|---|---|---|---|"]
    for x in u["rows"][:10]:
        L.append("| %d | %s | %s | %s | %s | %s | %s |" % (x["e"], x["head"], x["rel"], x["tail"], x["kind"],
                                                       ", ".join(map(str, x["regions"])) or "—", " / ".join("%g" % d for d in x["deg"] if d is not None)))
    L.append("")
    # 5
    z = zero_regions()
    L += ["## 5. 零三元组大组", "",
          "B = 30 划分中没有任何三元组（大组诱导边与中枢三元组都为空）的大组：%d 个。大组节点数分布：%s。" % (
              z["n"], "；".join("%d 个节点 %d 个" % kv for kv in sorted(z["sizes"].items()))), "",
          "| 节点情况（关系图，口径 A） | 节点数 |", "|---|---|"] + ["| %s | %d |" % kv for kv in z["kinds"].items()] + [
          "", "节点类型（KG 节点 type 属性）：" + "；".join("%s %d" % kv for kv in z["typ"].items()) + "。",
          "节点度数（关系图）：" + "；".join("度数 %d：%d 个" % kv for kv in sorted(z["degs"].items())) + "。",
          "这些节点的邻居（关系图，按出现次数，前 10）：" + "；".join("%s %d" % (n.replace("|", "/"), c) for n, c in z["nbr"].most_common(10)) +
          "（邻居共 %d 个不同节点）。" % len(z["nbr"]), "",
          "例子：", "", "| 大组 | 节点名 | 关系图度数 | 有自环 | KG 中的邻居数（含段落节点） | type |", "|---|---|---|---|---|---|"]
    for x in z["rows"]:
        L.append("| %d | %s | %g | %s | %d | %s |" % (x["region"], x["name"], x["deg"], "是" if x["self_loop"] else "否", x["kg_neighbors"], x["type"]))
    L.append("")
    (REP / "meeting_extra.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---------------------------------------------------------------- summary: parsing the reports
def sections(path):
    """{heading text: [lines under it]} of a markdown report (## and ### headings)."""
    out, cur = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            cur = line.lstrip("#").strip()
            out[cur] = []
        elif cur is not None:
            out[cur].append(line)
    return out


def table(lines):
    """Rows (lists of cells) of the first markdown table in lines (header included)."""
    rows, started = [], False
    for x in lines:
        if x.startswith("|") and x.rstrip().endswith("|"):
            started = True
            if set(x.replace("|", "").strip()) <= set("-: "):
                continue
            rows.append([c.strip() for c in x.strip().strip("|").split("|")])
        elif started:
            break
    return rows


def find(secs, prefix):
    for k, v in secs.items():
        if k.startswith(prefix):
            return v
    raise KeyError(prefix)


CI = re.compile(r"([+-]?\d+\.\d+) \[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\]")


def dcell(rows, rt, kg):
    """ΔF1 cell of a step3 / step4 style table for retriever label rt and KG label kg."""
    for r in rows[1:]:
        if r[0] == rt and r[1] == kg:
            return r[5]
    return "—"


def cost_total(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("| 合计"):
            return float(line.strip().strip("|").split("|")[-1])
    return None


# ---------------------------------------------------------------- figures
def _ax_style(ax):
    ax.set_facecolor(SURF)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(colors=INK2, labelsize=8)


def fig_topn(topn_secs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rts = [("SimpleGraph（补充）", "SimpleGraph"), ("ToG", "ToG")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150, sharey=True)
    fig.patch.set_facecolor(SURF)
    for ax, (rlab, title) in zip(axes, rts):
        _ax_style(ax)
        ax.axhline(0, color=INK2, lw=0.8)
        for k, kg in enumerate(("b", "c", "d", "r")):
            xs, ys, lo, hi = [], [], [], []
            for t in (10, 20, 30):
                rows = table(find(topn_secs, "topN = %d" % t))
                m = CI.search(dcell(rows, rlab, M.S2_LABEL[kg]) or "")
                if m:
                    xs.append(t + (k - 1.5) * 0.6)
                    ys.append(float(m.group(1)))
                    lo.append(float(m.group(1)) - float(m.group(2)))
                    hi.append(float(m.group(3)) - float(m.group(1)))
            ax.errorbar(xs, ys, yerr=[lo, hi], color=COLORS[kg], lw=2, marker="o", ms=5, capsize=3, label=DLAB[kg])
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xticks([10, 20, 30])
        ax.set_xlabel("topN", color=INK2, fontsize=9)
    axes[0].set_ylabel("ΔF1 vs original (points, 95% CI)", color=INK2, fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, labelcolor=INK, loc="lower center", ncol=4)
    fig.suptitle("topN sensitivity, 2447 questions (dev + ext + test)", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, facecolor=SURF)
    plt.close(fig)


def fig_trigger(deg_secs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = table(find(deg_secs, "5. 触发率"))
    buckets = list(dict.fromkeys(r[1] for r in rows[1:]))
    lab = {"度数 = 1": "1"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150)
    fig.patch.set_facecolor(SURF)
    for ax, col, ylab in ((axes[0], 4, "trigger rate (%)"), (axes[1], 5, "mean KG changes per question")):
        _ax_style(ax)
        for kg in ("b", "c", "d", "r"):
            pts = [(buckets.index(r[1]), float(r[col].rstrip("%"))) for r in rows[1:] if r[0] == M.S2_LABEL[kg]]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS[kg], lw=2, marker="o", ms=5, label=DLAB[kg])
        ax.set_xticks(range(len(buckets)))
        ax.set_xticklabels([lab.get(b, b.replace("∞", "inf")) for b in buckets], fontsize=8)
        ax.set_xlabel("focus degree bucket", color=INK2, fontsize=9)
        ax.set_ylabel(ylab, color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("Refine trigger rate and changes by focus degree", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURF)
    plt.close(fig)


def fig_degree_views(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import two_level_degree as DG
    ctx = DG.load()
    G, _i, _g = DG.groups(ctx)
    res = {r["title"]: r for r in _jsonl(DG.PV / "titles.jsonl")}
    views = {r["resolved"]: r for r in _jsonl(DG.PV / "views.jsonl")}
    nv = {}
    for t, r in res.items():
        v = views.get(r["resolved"]) if not r["missing"] else None
        i = DG.match(ctx, t)
        if i is not None and v is not None and v["status"] in (200, 404):
            nv.setdefault(i, v["views"])
    # palette slots 5-7: these groups are not designs, so they do not reuse the designs' slots 1-4
    groups = [("C", "C: gold-paragraph titles", "#e87ba4"), ("D", "D: distractor titles", "#008300"), ("E", "E: missing-fact entities", "#6250d6")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150)
    fig.patch.set_facecolor(SURF)
    for ax, (getx, xlab) in zip(axes, ((lambda i: ctx["deg"][i], "triple degree (log)"), (lambda i: nv.get(i), "2025 user pageviews (log)"))):
        _ax_style(ax)
        for k, name, col in groups:
            x = np.sort(np.asarray([v for v in (getx(i) for i in G[k]) if v is not None and v > 0], dtype=float))
            if len(x):
                ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=col, lw=2, label="%s (n = %d)" % (name, len(x)))
        ax.set_xscale("log")
        ax.set_xlabel(xlab, color=INK2, fontsize=9)
        ax.set_ylabel("cumulative share", color=INK2, fontsize=9)
    axes[1].legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    fig.suptitle("Degree and pageviews of C / D / E (empirical CDF)", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURF)
    plt.close(fig)


def fig_lorenz(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import two_level_ablation as AB
    sp = AB.spread_numbers()
    fig, ax = plt.subplots(figsize=(5.2, 5.0), dpi=150)
    fig.patch.set_facecolor(SURF)
    _ax_style(ax)
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="equal density")
    for d, s in sp.items():
        ax.plot(s["x"], s["y"], color=COLORS[d], lw=2, label="%s, Gini %.3f" % (DLAB[d], s["gini"]))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("cumulative share of region triples (by edit density)", color=INK2, fontsize=8.5)
    ax.set_ylabel("cumulative share of KG changes", color=INK2, fontsize=8.5)
    ax.set_title("Refine edits over the B = 30 regions", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, facecolor=SURF)
    plt.close(fig)


# ---------------------------------------------------------------- summary
def summary():
    FIG.mkdir(parents=True, exist_ok=True)
    t4 = sections(REP / "step4_test.md")
    tn = sections(REP / "step4_topn.md")
    s3 = sections(REP / "step3.md")
    ab = sections(REP / "ablation_coverage.md")
    dg = sections(REP / "degree_dist.md")
    pc = sections(REP / "partition_compare.md")
    ex = sections(REP / "meeting_extra.md")
    RT = [("Subgraph", "Subgraph"), ("ToG", "ToG"), ("HippoRAG", "HippoRAG"), ("HippoRAG2", "HippoRAG2"), ("SimpleGraph（补充）", "SimpleGraph")]
    KGL = [M.S2_LABEL[k] for k in ("b", "c", "d", "r")]
    L = ["# 两层划分：会前汇总", "",
         "本文件只汇总已提交报告中的数字（表格由各报告直接读出）和图，不写结论。生成：`experiments/two_level_meating.py summary`。".replace("meating", "meeting"),
         "设计：(b) b = 5 小组锚点；(c) 有原文段落的实体；(d) 度数最高的实体（题数同 (b)）；(r) 随机实体（题数同 (b)）。均为 single-v3 k = 2、"
         "DeepRefine 原版流程、只接受插入、开启关系修正，从 original KG 出发。", ""]
    # (a)
    g1, g2, g3 = (table(find(t4, p)) for p in ("ext_1447 + test 500", "bench 1000", "合并（dev 500 + ext_1447 + test 500）"))
    hyp = table(find(t4, "预注册假设"))
    L += ["## (a) 下游主结果（topN = 10；阅读修正协议；ΔF1 相对 original，百分点，95% 配对 bootstrap 区间）", "",
          "来源：`step4_test.md`。留出 = ext_1447 + test 500（1947 题，不含 dev）；bench 1000 = dev 500 + test 500；合并 = dev + ext + test（2447 题）。", "",
          "| 检索器 | KG | 留出 1947 | bench 1000 | 合并 2447 |", "|---|---|---|---|---|"]
    for rlab, short in RT:
        for kg in KGL:
            L.append("| %s | %s | %s | %s | %s |" % (short, kg, dcell(g1, rlab, kg), dcell(g2, rlab, kg), dcell(g3, rlab, kg)))
    L += ["", "预注册假设（test 500，判定：区间下界 > 0）：", ""] + ["| " + " | ".join(r) + " |" for r in hyp[:1]] + \
        ["|" + "---|" * len(hyp[0])] + ["| " + " | ".join(r) + " |" for r in hyp[1:]] + [""]
    # (b)
    fig_topn(tn, FIG / "topn_delta_f1.png")
    L += ["## (b) topN 敏感性（SimpleGraph、ToG；2447 题；EM 口径的变对 / 变错；ΔF1 [95% 区间]）", "",
          "来源：`step4_topn.md`。(r) 只评测了 topN 10 / 20。", "", "| 检索器 | KG | topN = 10 | topN = 20 | topN = 30 |", "|---|---|---|---|---|"]
    tabs = {t: table(find(tn, "topN = %d" % t)) for t in (10, 20, 30)}
    for rlab, short in (RT[4], RT[1]):
        for kg in KGL:
            L.append("| %s | %s | %s |" % (short, kg, " | ".join(dcell(tabs[t], rlab, kg) for t in (10, 20, 30))))
    L += ["", "![topN](figures/topn_delta_f1.png)", ""]
    # (c)
    crowd = table(find(s3, "3. 挤占检查"))
    L += ["## (c) 挤占检查", "", "dev 上 EM 变错的题中挤占（同时有挤出与改动进入）的占比（来源：`step3.md` 第 3 节）：", ""] + \
        ["| " + " | ".join(r) + " |" for r in crowd[:1]] + ["|" + "---|" * len(crowd[0])] + ["| " + " | ".join(r) + " |" for r in crowd[1:]] + [""]
    base = table(find(ex, "2. 挤占基线"))
    L += ["挤占基线：各类题中挤占的占比（来源：`meeting_extra.md` 第 2 节）：", ""] + ["| " + " | ".join(r) + " |" for r in base[:1]] + \
        ["|" + "---|" * len(base[0])] + ["| " + " | ".join(r) + " |" for r in base[1:]] + [""]
    ww = table(find(ex, "1. EM 变错的题"))
    L += ["EM 变错的题中上下文含金标答案的占比（来源：`meeting_extra.md` 第 1 节）：", ""] + ["| " + " | ".join(r) + " |" for r in ww[:1]] + \
        ["|" + "---|" * len(ww[0])] + ["| " + " | ".join(r) + " |" for r in ww[1:]] + [""]
    # (d)
    L += ["## (d) 覆盖消融（来源：`ablation_coverage.md`）", ""]
    for head, cap in (("2.1 划分覆盖", "划分覆盖与 Theorem 1′ 的界："), ("2.2 焦点覆盖", "焦点覆盖（r = 0）："),
                      ("4. 题目层面的区域覆盖", "题目层面的区域覆盖："), ("1. 检索覆盖", "检索覆盖（original KG，实验 6 的设置）："),
                      ("3. refine 分布", "refine 分布：")):
        t = table(find(ab, head))
        if t:
            L += [cap, "", "| " + " | ".join(t[0]) + " |", "|" + "---|" * len(t[0])] + ["| " + " | ".join(r) + " |" for r in t[1:]] + [""]
    fig_lorenz(FIG / "lorenz.png")
    L += ["![Lorenz](figures/lorenz.png)", ""]
    # (e)
    fig_trigger(dg, FIG / "trigger_by_degree.png")
    fig_degree_views(FIG / "degree_pageviews.png")
    L += ["## (e) 度数与浏览量、触发率按度数分桶（来源：`degree_dist.md`）", ""]
    for head, cap in (("1. 度数统计（含中枢）", "度数（含中枢）："), ("6. 维基百科浏览量", "维基百科浏览量（2025 年，user）：")):
        t = table(find(dg, head))
        L += [cap, "", "| " + " | ".join(t[0]) + " |", "|" + "---|" * len(t[0])] + ["| " + " | ".join(r) + " |" for r in t[1:]] + [""]
    trig = [r for r in table(find(dg, "5. 触发率")) if r[0] in ("设计", "全部方法合并")]
    L += ["触发率按焦点度数分桶（全部方法合并；分设计见 degree_dist.md）：", "", "| " + " | ".join(trig[0]) + " |", "|" + "---|" * len(trig[0])] + \
        ["| " + " | ".join(r) + " |" for r in trig[1:]] + ["", "![trigger](figures/trigger_by_degree.png)", "",
                                                           "![degree](figures/degree_pageviews.png)", "",
                                                           "图中横轴为对数刻度，度数或浏览量为 0 的成员不在图中（浏览量图的 n 因此小于上表的「有浏览量」数）。", ""]
    # (f)
    L += ["## (f) 划分算法对比（来源：`partition_compare.md`）", ""]
    for head, cap in (("1. 理论层面", "理论层面（B = 30）："), ("2. 实践层面", "实践层面（b = 5）：")):
        t = table(find(pc, head))
        L += [cap, "", "| " + " | ".join(t[0]) + " |", "|" + "---|" * len(t[0])] + ["| " + " | ".join(r) + " |" for r in t[1:]] + [""]
    # (g)
    costs = [(p, cost_total(REP / p)) for p in ("step1.md", "step2.md", "step3.md", "step4_test.md", "step4_topn.md")]
    L += ["## (g) 费用汇总（各报告「合计」行，按 .env 价格，只计未命中缓存的调用）", "", "| 报告 | 合计 $ |", "|---|---|"] + \
        ["| %s | %.4f |" % (p, c) for p, c in costs if c is not None] + \
        ["| 合计 | %.4f |" % sum(c for _p, c in costs if c is not None), "",
         "未列入：消融第 1 项的嵌入（约 0.04 M token，.env 未配置单价）；维基百科浏览量（Wikimedia 公共接口，无费用）；其余离线分析无调用。"
         "step2 的合计含 (r) 的 refine；step3 / step4 的合计含 (r) 的评测。", ""]
    # (h) appendix: the other pre-meeting items
    L += ["## (h) 附：会前补充第 3–5 项（来源：`meeting_extra.md`）", ""]
    for head, cap in (("3. 含中枢的完整 KG 按度数排序", "含中枢的完整 KG 按度数排序，前 N 个中的中枢："),
                      ("4. 检索器 F 下 (b) 未覆盖的三元组", "检索器 F 下 (b) 未覆盖的三元组（94 / 38667）："),
                      ("5. 零三元组大组", "234 个零三元组大组的节点情况：")):
        sec = find(ex, head)
        t = table(sec)
        L += [cap, "", "| " + " | ".join(t[0]) + " |", "|" + "---|" * len(t[0])] + ["| " + " | ".join(r) + " |" for r in t[1:]] + [""]
        L += [x for x in sec if x.startswith("- ") or x.startswith("节点度数") or x.startswith("这些节点的邻居")] + [""]
    (REP / "summary_for_meeting.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    {"extra": extra, "summary": summary}[sys.argv[1]]()
