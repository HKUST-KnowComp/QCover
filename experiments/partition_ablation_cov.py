"""Coverage of alternative first-level partitions at the final configuration's size (offline, no API call).

    PYTHONPATH=src:third_party:experiments python experiments/partition_ablation_cov.py [run|report]

Graph: qcover.io.graph (口径 A weights); hubs H_rel+lit, h(x) = x's triples into H (batch_refine.graph). Per dataset:
1. ours: batch_refine.packed_regions (HYB: CERT with tree solver dp inside every G' component whose load exceeds B,
   first-fit packing of the rest) at the final configuration's B (2wiki V4-500 B = 123, HotpotQA V4-472 B = 111;
   reports/heldout/2wiki.md §1, reports/heldout/hotpotqa.md §1), 500 / 473 regions with load.
2. random connected: on G', a seed drawn at random among the unassigned non-hub vertices grows a region breadth-first
   (the neighbours of a popped vertex in random order); a vertex joins while the region's load stays <= B (a vertex that
   does not fit is skipped and stays free for later regions); repeated until every non-hub vertex is assigned. Same B as
   ours. Seed 2026, and seeds 2026-2030 for mean / standard deviation (ddof = 1). Also listed with ours' packing step:
   the regions that are whole G' components with load <= B (BFS always takes such a component whole) packed first-fit
   in the order of their smallest vertex, as packed_regions does; packing cuts nothing, so Cov and the groups are the same.
3. no hub removal: H = {}, h = 0, G' = G, m' = m; packed_regions on G with B searched so that the regions with load are
   closest to the target (ties: the smaller B).
4. degree greedy: as 2, the seed = the unassigned non-hub vertex of highest weighted degree in G' (ties: lower index),
   neighbours visited by the same order; deterministic.
Per partition: Cov = 1 - w(Cut)/m' (Cut = edges of G' between regions; m' = m - w(H, H); a hub triple belongs to its
non-hub end's region), region loads (w(E[S]) + sum h, over the regions with load: min / median / max), and the second
level's b = 5 groups with triples (dense_v4.region_groups: hybrid_partition with capacity 5 inside every connected
component of a region, h capped at 5; a group counts when w(E[g]) + sum min(h, 5) > 0).
Output: runs/paper/partition_ablation_cov/<dataset>.json, reports/paper/partition_ablation_cov.md. Numbers only.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import scipy.sparse as sp

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import batch_refine as BR  # noqa: E402

OUT = REPO / "runs" / "paper" / "partition_ablation_cov"
REP = config.reports_dir() / "paper" / "partition_ablation_cov.md"
CONFIGS = {"2wiki": (123, 500), "hotpotqa": (111, 473)}   # (final B, its regions with load)
TITLE = {"2wiki": "2wiki", "hotpotqa": "HotpotQA"}
SEED = config.seed()
SEEDS = tuple(range(SEED, SEED + 5))
B_GROUP = 5


# ---------------------------------------------------------------- measures
def triu(A):
    c = sp.triu(A, k=1).tocoo()
    return c.row, c.col, c.data


def n_groups(A, h, regs, b=B_GROUP):
    """dense_v4.region_groups' groups with triples, without the anchors."""
    from qcover.io.graph import components, internal_weight
    from qcover.partition.cert import hybrid_partition
    hc = np.minimum(h, b)
    n = 0
    for r in regs:
        if len(r) == 0:
            continue
        for comp in components(A, np.asarray(r, dtype=np.int32)):
            hy = hybrid_partition(A, np.asarray(comp, dtype=np.int32), b, hc, tree_solver="dp")
            for grp in hy["regions"]:
                grp = np.asarray(grp, dtype=np.int64)
                n += internal_weight(A, grp) + float(hc[grp].sum()) > 0
    return int(n)


def measure(A, H, h, m, regs, groups=True):
    from qcover.io.graph import internal_weight, labels_of
    u, v, w = triu(A)
    lab = labels_of(A, regs)
    assert (lab[~H] >= 0).all() and (lab[H] < 0).all(), "every non-hub vertex in exactly one region"
    assert sum(len(r) for r in regs) == int((~H).sum())
    gp = ~H[u] & ~H[v]
    cut = float(w[gp & (lab[u] != lab[v])].sum())
    mp = m - float(w[H[u] & H[v]].sum())
    loads = np.asarray([internal_weight(A, r) + float(h[r].sum()) for r in regs])
    assert abs(loads.sum() + cut - mp) < 1e-6, (loads.sum(), cut, mp)
    lo = loads[loads > 0]
    return dict(regions=len(regs), nonempty=int(len(lo)), m=m, w_HH=m - mp, m_prime=mp, cut=cut, cov=1 - cut / mp,
                load_min=float(lo.min()), load_median=float(np.median(lo)), load_max=float(lo.max()),
                groups=n_groups(A, h, regs) if groups else None)


# ---------------------------------------------------------------- partitions
def grow(A, H, h, B, seeds, nbr_order):
    """BFS region growing on G' = G - H: seeds in the given order (the next unassigned one starts a region), the
    neighbours of a popped vertex in nbr_order(list); a vertex joins while load <= B."""
    n = A.shape[0]
    owner = np.full(n, -1, dtype=np.int64)
    regions = []
    for s in seeds:
        if owner[s] >= 0:
            continue
        rid = len(regions)
        owner[s] = rid
        members, load = [s], float(h[s])
        queue, qi = [s], 0
        while qi < len(queue):
            x = queue[qi]
            qi += 1
            nb = [y for y in A.indices[A.indptr[x]:A.indptr[x + 1]].tolist() if not H[y] and owner[y] < 0]
            for y in nbr_order(nb):
                if owner[y] >= 0:
                    continue
                lo, hi = A.indptr[y], A.indptr[y + 1]
                add = float(h[y]) + float(A.data[lo:hi][owner[A.indices[lo:hi]] == rid].sum())
                if load + add <= B:
                    owner[y] = rid
                    members.append(y)
                    load += add
                    queue.append(y)
        regions.append(np.sort(np.asarray(members, dtype=np.int64)))
    assert (owner[~H] >= 0).all()
    return regions


def random_grow(G, B, seed):
    A, H, h = G["g"].A, G["H"], G["h"]
    rng = np.random.default_rng(seed)
    seeds = rng.permutation(np.flatnonzero(~H)).tolist()

    def order(nb):
        return [nb[i] for i in rng.permutation(len(nb))] if nb else nb
    return grow(A, H, h, B, seeds, order)


def degree_grow(G, B):
    A, H, h = G["g"].A, G["H"], G["h"]
    keep = (~H).astype(np.float64)
    deg = np.asarray(A @ keep).ravel() * keep                 # weighted degree in G'
    seeds = sorted(np.flatnonzero(~H).tolist(), key=lambda x: (-deg[x], x))
    return grow(A, H, h, B, seeds, lambda nb: sorted(nb, key=lambda x: (-deg[x], x)))


def pack_small(G, B, regs):
    """ours' packing step on BFS regions: the whole G' components with load <= B, first-fit by smallest vertex."""
    small = {int(c[0]): (c, w) for c, w in zip(G["comps"], G["loads"]) if w <= B}
    keep, items = [], []
    for r in regs:
        it = small.get(int(r[0]))
        if it is not None and len(it[0]) == len(r):
            items.append(it)
        else:
            keep.append(r)
    items.sort(key=lambda t: int(t[0][0]))
    bins = []
    for c, w in items:
        for b in bins:
            if b[0] + w <= B:
                b[0] += w
                b[1].append(c)
                break
        else:
            bins.append([w, [c]])
    return keep + [np.sort(np.concatenate(b[1])) for b in bins]


def nohub_graph(G):
    from qcover.io.graph import components, internal_weight
    A = G["g"].A
    n = A.shape[0]
    comps = [np.sort(np.asarray(c, dtype=np.int64)) for c in components(A, np.arange(n, dtype=np.int32))]
    comps.sort(key=lambda c: int(c[0]))
    return dict(g=G["g"], H=np.zeros(n, dtype=bool), h=np.zeros(n), comps=comps, loads=[internal_weight(A, c) for c in comps])


def nohub_search(G0, target, B0):
    """B with packed_regions' regions with load closest to target (ties: smaller B): bracket from B0 by doubling /
    halving, bisect, then scan +-5 around the crossing."""
    seen = {}

    def f(B):
        if B not in seen:
            t0 = time.time()
            lo = BR.region_loads(G0, BR.packed_regions(G0, B))
            seen[B] = int((lo > 0).sum())
            print("  no-hub B %d: %d regions with load (%.0f s)" % (B, seen[B], time.time() - t0), flush=True)
        return seen[B]
    lo, hi = B0, B0
    if f(B0) > target:
        while f(hi) > target:
            lo, hi = hi, hi * 2
    else:
        while lo > 1 and f(lo) <= target:
            hi, lo = lo, max(1, lo // 2)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if f(mid) > target:
            lo = mid
        else:
            hi = mid
    for B in range(max(1, lo - 5), hi + 6):
        f(B)
    best = min(seen, key=lambda B: (abs(seen[B] - target), B))
    return best, sorted(seen.items())


# ---------------------------------------------------------------- run / report
def run_ds(ds):
    BR.DATASET = ds
    B, target = CONFIGS[ds]
    G = BR.graph()
    A, H, h, m = G["g"].A, G["H"], G["h"], float(G["g"].meta["m_weighted"])
    out = dict(ds=ds, B=B, target=target, h_max=float(h[~H].max()), n=int(A.shape[0]), n_nonhub=int((~H).sum()),
               components=len(G["comps"]), large_components=int(sum(w > B for w in G["loads"])))
    t0 = time.time()
    out["ours"] = measure(A, H, h, m, BR.packed_regions(G, B))
    print(ds, "ours", out["ours"], "%.0f s" % (time.time() - t0), flush=True)
    assert out["ours"]["nonempty"] == target, out["ours"]["nonempty"]
    out["random"] = {}
    for s in SEEDS:
        t0 = time.time()
        regs = random_grow(G, B, s)
        out["random"][str(s)] = dict(raw=measure(A, H, h, m, regs), packed=measure(A, H, h, m, pack_small(G, B, regs), groups=False))
        print(ds, "random", s, out["random"][str(s)]["raw"]["cov"], "%.0f s" % (time.time() - t0), flush=True)
    regs = degree_grow(G, B)
    out["degree"] = dict(raw=measure(A, H, h, m, regs), packed=measure(A, H, h, m, pack_small(G, B, regs), groups=False))
    print(ds, "degree", out["degree"]["raw"]["cov"], flush=True)
    G0 = nohub_graph(G)
    Bn, grid = nohub_search(G0, target, B)
    out["nohub"] = dict(B=Bn, grid=grid, components=len(G0["comps"]),
                        **measure(A, G0["H"], G0["h"], m, BR.packed_regions(G0, Bn)))
    print(ds, "nohub", out["nohub"]["B"], out["nohub"]["cov"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("%s.json" % ds)).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def report():
    D = {ds: json.loads((OUT / ("%s.json" % ds)).read_text(encoding="utf-8")) for ds in CONFIGS}
    L = ["# 替代划分的第一层覆盖率对比", "",
         "代码：`experiments/partition_ablation_cov.py`（只读 + 本地计算，不调用 API）；结果在 `runs/paper/partition_ablation_cov/`（git 忽略）。只列数字，不作结论。", "",
         "- 图：qcover.io.graph（口径 A 权重）；中枢 H_rel+lit，h(x) = x 连向 H 的三元组数（batch_refine.graph）。负载 load(S) = w(E[S]) + Σ_{x∈S} h(x)。",
         "- Cov = 1 − w(Cut)/m′（§4.1）：Cut = G′ 中两端在不同区域的边；m′ = m − w(H, H)；中枢三元组归非中枢端所在区域（计入负载，不会被切）。不去中枢时 H = ∅，m′ = m（全部三元组）。",
         "- 负载分布只取有负载（非空）的区域；b = 5 小组 = 第二层有三元组的小组（同 dense_v4.region_groups：每个区域的每个连通分量内 hybrid_partition，容量 5，h 截到 5；w(E[g]) + Σ min(h, 5) > 0 计一组）。",
         "- 我们的划分：batch_refine.packed_regions（HYB：负载超过 B 的 G′ 连通分量内用 CERT（tree solver dp），其余分量整体按最小节点序首次适应打包），B = 最终配置的 B（2wiki V4-500 B = 123，HotpotQA V4-472 B = 111）。",
         "- 随机连通：在 G′ 上从未分配的非中枢节点中随机取种子，BFS 生长（弹出节点的邻居随机排序）；加入后负载 ≤ B 才加入，放不下的节点跳过、留给后面的区域；直到所有非中枢节点都被分配。B 同最终配置。"
         "种子 2026，另报种子 2026–2030 的均值 ± 标准差（ddof = 1）。区域都连通，故区域数不少于 G′ 的连通分量数；另列「+ 小分量打包」：把整个是负载 ≤ B 的 G′ 分量的区域按我们的划分的打包规则首次适应合并（打包不切边，Cov 与小组数不变，只改区域数与负载分布）。",
         "- 按度数贪心：同随机连通，种子 = 未分配非中枢节点中 G′ 加权度数最高者（同度按节点序），邻居也按此序访问；确定性，单次。",
         "- 随机连通与按度数贪心按要求取与最终配置相同的 B，其非空区域数不等于目标 500 / 473（见表）；任何不切边的合并（打包）都不改变 Cov 与 b = 5 小组数，只改变区域数与负载分布。",
         "- 不去中枢：H = ∅、h = 0、G′ = G；在全图 G 上用我们的划分（packed_regions），B 从最终配置的 B 起倍增 / 减半夹逼、二分，再在交界 ±5 内逐个计算，取有负载区域数最接近目标者（同距取较小 B）。", ""]

    def fmt_load(r):
        return "%.0f / %.1f / %.0f" % (r["load_min"], r["load_median"], r["load_max"])

    def ms(xs, f="%.4f"):
        xs = np.asarray(xs, dtype=float)
        return (f + " ± " + f) % (xs.mean(), xs.std(ddof=1))
    for ds, d in D.items():
        r26 = d["random"][str(SEED)]
        rs = list(d["random"].values())
        L += ["## %s" % TITLE[ds], "",
              "节点 %d，非中枢 %d；G′ 连通分量 %d（负载 > B 的 %d）；非中枢节点最大中枢负载 max h(x) = %.0f；目标非空区域数 %d。" % (
                  d["n"], d["n_nonhub"], d["components"], d["large_components"], d["h_max"], d["target"]), "",
              "| 划分 | B | 区域 / 非空区域 | m′ | w(Cut) | Cov | 负载（最小 / 中位数 / 最大，非空区域） | b = 5 小组 |",
              "|---|---|---|---|---|---|---|---|"]

        def row(name, B, r, groups=None):
            g = r["groups"] if r.get("groups") is not None else groups
            return "| %s | %d | %d / %d | %.0f | %.0f | %.4f | %s | %s |" % (name, B, r["regions"], r["nonempty"], r["m_prime"], r["cut"], r["cov"], fmt_load(r),
                                                                         "%d" % g if g is not None else "—")
        L.append(row("1. 我们的划分（最终配置）", d["B"], d["ours"]))
        L.append(row("2. 随机连通（种子 %d）" % SEED, d["B"], r26["raw"]))
        L.append(row("2. 随机连通（种子 %d）+ 小分量打包" % SEED, d["B"], r26["packed"], r26["raw"]["groups"]))
        L.append("| 2. 随机连通（种子 %d–%d，均值 ± 标准差） | %d | %s / %s | %.0f | %s | %s | %s / %s / %s | %s |" % (
            SEEDS[0], SEEDS[-1], d["B"], ms([x["raw"]["regions"] for x in rs], "%.1f"), ms([x["raw"]["nonempty"] for x in rs], "%.1f"), r26["raw"]["m_prime"],
            ms([x["raw"]["cut"] for x in rs], "%.1f"), ms([x["raw"]["cov"] for x in rs]),
            ms([x["raw"]["load_min"] for x in rs], "%.1f"), ms([x["raw"]["load_median"] for x in rs], "%.1f"), ms([x["raw"]["load_max"] for x in rs], "%.1f"),
            ms([x["raw"]["groups"] for x in rs], "%.1f")))
        L.append("| 2. 随机连通 + 小分量打包（种子 %d–%d，均值 ± 标准差） | %d | %s / %s | %.0f | %s | %s | %s / %s / %s | %s |" % (
            SEEDS[0], SEEDS[-1], d["B"], ms([x["packed"]["regions"] for x in rs], "%.1f"), ms([x["packed"]["nonempty"] for x in rs], "%.1f"), r26["raw"]["m_prime"],
            ms([x["packed"]["cut"] for x in rs], "%.1f"), ms([x["packed"]["cov"] for x in rs]),
            ms([x["packed"]["load_min"] for x in rs], "%.1f"), ms([x["packed"]["load_median"] for x in rs], "%.1f"), ms([x["packed"]["load_max"] for x in rs], "%.1f"),
            ms([x["raw"]["groups"] for x in rs], "%.1f")))
        L.append(row("3. 不去中枢（全图 G，分母 m）", d["nohub"]["B"], d["nohub"]))
        L.append(row("4. 按度数贪心", d["B"], d["degree"]["raw"]))
        L.append(row("4. 按度数贪心 + 小分量打包", d["B"], d["degree"]["packed"], d["degree"]["raw"]["groups"]))
        L += ["", "随机连通各种子（BFS 区域原样）：", "", "| 种子 | 区域 / 非空区域 | w(Cut) | Cov | 负载（最小 / 中位数 / 最大） | b = 5 小组 | 打包后 区域 / 非空区域 |", "|---|---|---|---|---|---|---|"]
        for s, x in d["random"].items():
            r = x["raw"]
            L.append("| %s | %d / %d | %.0f | %.4f | %s | %d | %d / %d |" % (s, r["regions"], r["nonempty"], r["cut"], r["cov"], fmt_load(r), r["groups"], x["packed"]["regions"], x["packed"]["nonempty"]))
        L += ["", "不去中枢的 B 搜索（B：有负载区域数）：%s；取 B = %d；G 的连通分量 %d。" % (
            "，".join("%d：%d" % (b, n) for b, n in d["nohub"]["grid"]), d["nohub"]["B"], d["nohub"]["components"]), ""]
    REP.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        for ds in CONFIGS:
            run_ds(ds)
        report()
    elif cmd == "run_ds":
        run_ds(sys.argv[2])
    elif cmd == "report":
        report()
    else:
        raise SystemExit("usage: partition_ablation_cov.py [run|run_ds <ds>|report]")


if __name__ == "__main__":
    main()
