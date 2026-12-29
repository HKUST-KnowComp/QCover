"""LoCoMo coverage analysis on the shipped KG (offline, no API call). Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/locomo_coverage.py [run|report]

Graph, hubs and partition as experiments/locomo_data.py §5 (qcover.io.graph 口径 A; H = H_rel+lit with the hub threshold
= the 99th percentile of the weighted degree; batch_refine.packed_regions; partition_ablation_cov.measure).
1. Region curve: B from max h(x) over the non-hubs up -- every B to 60, then steps of 2 to 200, 5 to 1000, 25 beyond,
   until fewer than 40 regions with load; for each target N in TARGETS the grid bracket around it is filled with every
   integer B and the B whose regions with load are closest to N is taken (ties: the smaller B). Per B: regions with load,
   Cov = 1 - w(Cut)/m', mean triples per region with load = (m' - w(Cut)) / N, largest load.
2. Speakers as hubs: the speakers of the 10 conversations (locomo10.json conversation.speaker_a / speaker_b); the entity
   nodes whose name equals a speaker name join H (the rest unchanged; h recomputed with qcover.hubs.hub_charge); the
   curve of 1 again. Speaker triples: non-self-loop relation edges with a speaker entity at either end, against w(E).
3. Degree rule: H_deg = weighted degree >= the dataset's hub threshold (configs/datasets: 2wiki 15, HotpotQA 10; LoCoMo
   its 99th percentile, 6), any relation; also the top-k by weighted degree (k = 20, 50). LoCoMo: the entities chosen;
   2wiki / HotpotQA: the entities the rule adds to the current H_rel+lit (top 20 by weighted degree).
Output: runs/locomo/coverage.json, reports/locomo/coverage.md.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import batch_refine as BR  # noqa: E402
import locomo_data as LD  # noqa: E402
import partition_ablation_cov as PAC  # noqa: E402

OUT = REPO / "runs" / "locomo"
REP = config.reports_dir() / "locomo" / "coverage.md"
TARGETS = (500, 300, 200, 100, 50)
TOPK = (20, 50)


def make_G(g, H):
    """batch_refine.graph's dict for a given hub mask."""
    from qcover import hubs
    from qcover.io.graph import components, internal_weight
    H = np.asarray(H, dtype=bool)
    h = hubs.hub_charge(g.A, H)
    keep = np.flatnonzero(~H).astype(np.int32)
    comps = [np.sort(np.asarray(c, dtype=np.int64)) for c in components(g.A, keep)]
    comps.sort(key=lambda c: int(c[0]))
    loads = [internal_weight(g.A, c) + float(h[c].sum()) for c in comps]
    return dict(g=g, H=H, h=h, comps=comps, loads=loads)


def point(G, B):
    g = G["g"]
    regs = BR.packed_regions(G, B)
    r = PAC.measure(g.A, G["H"], G["h"], float(g.meta["m_weighted"]), regs, groups=False)
    return dict(B=B, regions=r["regions"], N=r["nonempty"], cov=r["cov"], cut=r["cut"], m_prime=r["m_prime"],
                mean_triples=(r["m_prime"] - r["cut"]) / r["nonempty"] if r["nonempty"] else 0.0, load_max=r["load_max"])


def curve(G, label):
    hmax = int(np.ceil(G["h"][~G["H"]].max()))
    seen = {}

    def f(B):
        if B not in seen:
            seen[B] = point(G, B)
        return seen[B]
    B, t0 = max(hmax, 1), time.time()
    while True:
        p = f(B)
        if p["N"] < 40 or B > 20000:
            break
        B += 1 if B < 60 else 2 if B < 200 else 5 if B < 1000 else 25
    grid = sorted(seen)
    picks = {}
    for t in TARGETS:
        # fill the bracket: the last grid B with N >= t and the next grid B
        lo = max([b for b in grid if seen[b]["N"] >= t], default=grid[0])
        hi = min([b for b in grid if b > lo], default=lo)
        for b in range(lo, hi + 1):
            f(b)
        best = min(seen, key=lambda b: (abs(seen[b]["N"] - t), b))
        picks[str(t)] = seen[best]
    print("%s: %d B values, %.0f s" % (label, len(seen), time.time() - t0), flush=True)
    return dict(h_max=hmax, points=[seen[b] for b in sorted(seen)], picks=picks)


def speakers():
    raw = json.loads((LD.DATA / "benchmarks" / "locomo10.json").read_text(encoding="utf-8"))
    return [(s["sample_id"], s["conversation"]["speaker_a"], s["conversation"]["speaker_b"]) for s in raw]


def locomo():
    from qcover import hubs
    from qcover.io import datasets
    LD.patch_specs()
    g, st = datasets.load("locomo"), datasets.load_store("locomo")
    deg = np.asarray(g.A.sum(axis=1)).ravel()
    p99 = float(np.percentile(deg, 99))
    LD.EXTRA["locomo"]["hub_degree"] = p99
    BR.DATASET = "locomo"
    G0 = BR.graph()
    H0 = G0["H"]
    m = float(g.meta["m_weighted"])
    out = dict(hub_degree=p99, H=int(H0.sum()), m=m, curve=curve(G0, "H_rel+lit"))
    # 2. speakers
    sp = speakers()
    names = sorted({n for _c, a, b in sp for n in (a, b)})
    exact = {n: [i for i, x in enumerate(g.names) if str(x) == n] for n in names}
    ci = {n: [str(g.names[i]) for i in range(len(g.names)) if str(g.names[i]).strip().lower() == n.lower() and str(g.names[i]) != n] for n in names}
    S = np.zeros(len(deg), dtype=bool)
    for n, ix in exact.items():
        S[ix] = True
    H1 = H0 | S
    G1 = make_G(g, H1)
    import scipy.sparse as sp_
    c = sp_.triu(g.A, k=1).tocoo()
    w = c.data
    sp_edges = float(w[S[c.row] | S[c.col]].sum())
    between = float(w[S[c.row] & S[c.col]].sum())
    hub_hub0 = float(w[H0[c.row] & H0[c.col]].sum())
    hub_hub1 = float(w[H1[c.row] & H1[c.col]].sum())
    out["speakers"] = dict(conversations=[list(x) for x in sp], names=names, matched={n: len(ix) for n, ix in exact.items()},
                           degree={n: float(deg[ix].sum()) for n, ix in exact.items()}, was_hub={n: bool(H0[ix].any()) for n, ix in exact.items()},
                           case_variants={n: v for n, v in ci.items() if v}, entities=int(S.sum()),
                           triples=sp_edges, share=sp_edges / m, between=between,
                           H_after=int(H1.sum()), m_prime_before=m - hub_hub0, m_prime_after=m - hub_hub1,
                           h_max_before=float(G0["h"][~H0].max()), h_max_after=float(G1["h"][~H1].max()),
                           h_max_node_after=str(g.names[int(np.flatnonzero(~H1)[np.argmax(G1["h"][~H1])])]),
                           components_before=len(G0["comps"]), components_after=len(G1["comps"]))
    out["speakers"]["curve"] = curve(G1, "H_rel+lit + speakers")
    # 3. degree rule on LoCoMo
    lit = hubs.literal_mask(g.names)[0]
    order = np.argsort(-deg, kind="stable")
    spk = set(np.flatnonzero(S).tolist())

    def row(i):
        return [str(g.names[i]), float(deg[i]), bool(H0[i]), i in spk, bool(lit[i])]
    hd = np.flatnonzero(deg >= p99)
    hd = hd[np.argsort(-deg[hd], kind="stable")]
    out["degree_rule"] = dict(threshold=p99, H_deg=int(len(hd)), H_deg_rows=[row(i) for i in hd],
                              topk={str(k): [row(i) for i in order[:k]] for k in TOPK},
                              H_deg_speakers=int(sum(1 for i in hd if i in spk)), H_deg_in_H=int(sum(1 for i in hd if H0[i])))
    return out


def reference(ds):
    from qcover import hubs
    from qcover.io import datasets
    g, st = datasets.load(ds), datasets.load_store(ds)
    t = float(datasets.spec(ds)["hub_degree"])
    deg = np.asarray(g.A.sum(axis=1)).ravel()
    H = hubs.hub_mask(g, st, t, "H_rel+lit")
    lit = hubs.literal_mask(g.names)[0]
    hd = deg >= t
    extra = np.flatnonzero(hd & ~H)
    extra = extra[np.argsort(-deg[extra], kind="stable")]
    order = np.argsort(-deg, kind="stable")
    out = dict(threshold=t, p99=float(np.percentile(deg, 99)), n=int(len(deg)), H=int(H.sum()), H_rel=int(hubs.hub_sets(g, st, t)["H_rel"].sum()),
               literals=int(lit.sum()), H_deg=int(hd.sum()), H_deg_in_H=int((hd & H).sum()), extra=int(len(extra)),
               extra_top=[[str(g.names[i]), float(deg[i])] for i in extra[:20]],
               extra_triples=float(sum(deg[i] for i in extra)), m=float(g.meta["m_weighted"]))
    for k in TOPK:
        top = order[:k]
        add = [i for i in top if not H[i]]
        out["top%d" % k] = dict(in_H=int(sum(1 for i in top if H[i])), extra=len(add), extra_top=[[str(g.names[i]), float(deg[i])] for i in add[:20]])
    return out


def run():
    import chain_check as C
    t0 = time.time()
    with C.NetGuard() as g:
        res = dict(locomo=locomo(), ref={ds: reference(ds) for ds in ("2wiki", "hotpotqa")})
        res["net"] = g.calls
    res["seconds"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coverage.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def report():
    R = json.loads((OUT / "coverage.json").read_text(encoding="utf-8"))
    L0 = R["locomo"]
    S = L0["speakers"]
    L = ["# LoCoMo 覆盖率分析", "",
         "代码：`experiments/locomo_coverage.py`（只读 + 本地计算，不调用 API）；结果在 `runs/locomo/coverage.json`（git 忽略）。只列数字，不作结论。", "",
         "- 图：原 KG（`data/kg/kg_locomo.pkl`，复制的 graphml，不用只用全量运行的重建版），qcover.io.graph（口径 A）；w(E) = %.0f。" % L0["m"],
         "- 中枢 H = H_rel+lit，阈值 = 加权度第 99 百分位 = %.0f（|H| = %d）；h(x) = x 连向 H 的三元组数；第一层 batch_refine.packed_regions；Cov = 1 − w(Cut)/m′，m′ = w(E) − w(H, H)"
         "（partition_ablation_cov.measure）；每区域平均三元组 = (m′ − w(Cut)) / N（N = 有负载的区域数）。" % (L0["hub_degree"], L0["H"]),
         "- B 网格：从非中枢节点的最大中枢负载 max h(x) 起，60 以内逐个、200 以内步长 2、1000 以内步长 5、之后步长 25，直到有负载区域少于 40；"
         "每个目标 N 在网格交界处补齐其间的每个整数 B，取 N 最接近者（同距取较小 B）。", ""]

    def picks_table(cv):
        T = ["| 目标 N | B | 区域 / **N**（有负载） | m′ | w(Cut) | **Cov** | **每区域平均三元组** | 最大负载 |", "|---|---|---|---|---|---|---|---|"]
        for t in map(str, (500, 300, 200, 100, 50)):
            p = cv["picks"][t]
            T.append("| %s | %d | %d / %d | %.0f | %.0f | %.4f | %.2f | %.0f |" % (t, p["B"], p["regions"], p["N"], p["m_prime"], p["cut"], p["cov"], p["mean_triples"], p["load_max"]))
        return T

    def curve_line(cv):
        pts = cv["points"]
        sel = [p for p in pts if p["B"] <= 30 or p["B"] in (40, 50, 60, 80, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000)
               or p is pts[-1]]
        return "，".join("%d：%d / %.3f" % (p["B"], p["N"], p["cov"]) for p in sel)
    cv = L0["curve"]
    L += ["## 1. 区域数曲线（现有中枢 H_rel+lit）", "",
          "max h(x) = %d；计算的 B 共 %d 个。" % (cv["h_max"], len(cv["points"])), ""] + picks_table(cv) + [
        "", "曲线（B：N / Cov，摘选）：%s。" % curve_line(cv), ""]
    L += ["## 2. 说话人作为中枢", "",
          "说话人 = `locomo10.json` 各对话的 `speaker_a` / `speaker_b`：10 个对话、%d 个不同名字。图中与说话人名完全相同的实体加入 H，其余规则不变（h 重算）。" % len(S["names"]), "",
          "| 对话 | speaker_a | speaker_b |", "|---|---|---|"]
    for c_, a, b in S["conversations"]:
        L.append("| %s | %s | %s |" % (c_, a, b))
    L += ["", "| 说话人 | 匹配的实体数 | 加权度 | 原本是否中枢 |", "|---|---|---|---|"]
    for n in S["names"]:
        L.append("| %s | %d | %.0f | %s |" % (n, S["matched"][n], S["degree"][n], "是" if S["was_hub"][n] else "否"))
    multi = {}
    for c_, a, b in S["conversations"]:
        for n in (a, b):
            multi.setdefault(n, []).append(c_)
    multi = {n: v for n, v in multi.items() if len(v) > 1}
    if multi:
        L += ["", "同名说话人出现在多个对话（各对话中为不同人物；按名字匹配时为图中同一实体）：" + "；".join("%s：%s" % (n, "、".join(v)) for n, v in multi.items()) + "。"]
    if S["case_variants"]:
        L += ["", "大小写或空白不同、未加入的同名实体：" + "；".join("%s：%s" % (n, "、".join(v)) for n, v in S["case_variants"].items()) + "。"]
    L += ["", "| 项 | 加入前 | 加入后 |", "|---|---|---|",
          "| 中枢数 \\|H\\| | %d | %d |" % (L0["H"], S["H_after"]),
          "| m′ | %.0f | %.0f |" % (S["m_prime_before"], S["m_prime_after"]),
          "| max h(x)（非中枢）| %.0f | %.0f（%s） |" % (S["h_max_before"], S["h_max_after"], S["h_max_node_after"]),
          "| G′ 连通分量 | %d | %d |" % (S["components_before"], S["components_after"]), "",
          "说话人实体 %d 个；说话人相关三元组（至少一端是说话人，非自环）%.0f，占 w(E) %.2f%%；两端都是说话人 %.0f。" % (
              S["entities"], S["triples"], 100 * S["share"], S["between"]), ""]
    cv1 = S["curve"]
    L += ["曲线（H_rel+lit + 说话人）：max h(x) = %d；计算的 B 共 %d 个。" % (cv1["h_max"], len(cv1["points"])), ""] + picks_table(cv1) + [
        "", "曲线（B：N / Cov，摘选）：%s。" % curve_line(cv1), ""]
    D = L0["degree_rule"]
    L += ["## 3. 按加权度判定中枢（不限关系类型）", "",
          "规则 (a)：加权度 ≥ 数据集的中枢阈值（LoCoMo %.0f、2wiki 15、HotpotQA 10，即现有阈值）；规则 (b)：加权度前 k 名（k = 20、50）。字面量节点照旧另算。" % D["threshold"], "",
          "### LoCoMo", "",
          "规则 (a) 选出 %d 个实体（其中已在现有 H 中 %d 个、说话人 %d 个）。按加权度排序：" % (D["H_deg"], D["H_deg_in_H"], D["H_deg_speakers"]), "",
          "| 名次 | 实体 | 加权度 | 现有 H | 说话人 | 字面量 |", "|---|---|---|---|---|---|"]
    for k, (n, d, h, s, lit) in enumerate(D["H_deg_rows"], 1):
        L.append("| %d | %s | %.0f | %s | %s | %s |" % (k, n.replace("|", "\\|"), d, "是" if h else "", "是" if s else "", "是" if lit else ""))
    for k in map(str, (20, 50)):
        rows = D["topk"][k]
        L += ["", "规则 (b) k = %s：其中现有 H %d 个、说话人 %d 个；第 %d 名加权度 %.0f。" % (k, sum(1 for r in rows if r[2]), sum(1 for r in rows if r[3]), len(rows), rows[-1][1])]
    L += ["", "### 2wiki / HotpotQA", "",
          "| 项 | 2wiki | HotpotQA |", "|---|---|---|"]
    A, B_ = R["ref"]["2wiki"], R["ref"]["hotpotqa"]
    for lab, f in (("实体 / w(E)", lambda x: "%d / %.0f" % (x["n"], x["m"])),
                   ("阈值（configs/datasets）/ 第 99 百分位", lambda x: "%.0f / %.1f" % (x["threshold"], x["p99"])),
                   ("现有 H_rel+lit（H_rel / 字面量）", lambda x: "%d（%d / %d）" % (x["H"], x["H_rel"], x["literals"])),
                   ("规则 (a) 选出 / 其中已在现有 H", lambda x: "%d / %d" % (x["H_deg"], x["H_deg_in_H"])),
                   ("**规则 (a) 比现有 H 多出的实体** / 其加权度之和", lambda x: "%d / %.0f" % (x["extra"], x["extra_triples"])),
                   ("规则 (b) k = 20：已在现有 H / 多出", lambda x: "%d / %d" % (x["top20"]["in_H"], x["top20"]["extra"])),
                   ("规则 (b) k = 50：已在现有 H / 多出", lambda x: "%d / %d" % (x["top50"]["in_H"], x["top50"]["extra"]))):
        L.append("| %s | %s | %s |" % (lab, f(A), f(B_)))
    for ds, x in (("2wiki", A), ("HotpotQA", B_)):
        L += ["", "%s：规则 (a) 多出的实体，加权度前 20：" % ds, "", "| 名次 | 实体 | 加权度 |", "|---|---|---|"]
        for k, (n, d) in enumerate(x["extra_top"], 1):
            L.append("| %d | %s | %.0f |" % (k, n.replace("|", "\\|"), d))
        L += ["", "%s：规则 (b) k = 50 中不在现有 H 的实体（按加权度，最多 20）：%s。" % (ds, "；".join("%s（%.0f）" % (n, d) for n, d in x["top50"]["extra_top"]))]
    L += ["", "## 4. 段落选取（决定记录）", "",
          "- LoCoMo：采用按来源段落（provenance）分配，即 `reports/locomo/stage1.md` §6 的方案（区域候选段落 = 区域三元组的 σ(e) 并集）。",
          "- 2wiki / HotpotQA：保持现有规则（dense_v4.region_passages：锚点焦点段落在前，再接按标题实体分配的段落，1500 词截断）。",
          "- 本次只记录决定，未改代码。", "",
          "本次计算用时 %.0f 秒；联网连接尝试：%d 次。" % (R["seconds"], R["net"])]
    REP.parent.mkdir(parents=True, exist_ok=True)
    REP.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run()
        report()
    elif cmd == "report":
        report()
    else:
        raise SystemExit("usage: locomo_coverage.py [run|report]")


if __name__ == "__main__":
    main()
