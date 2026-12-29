"""Coverage guarantees at the paper's final configuration (2wiki, HotpotQA). Offline, no API call. Numbers only.

    PYTHONPATH=src:third_party:experiments DQ_SETTING=2wiki    python experiments/coverage_bounds.py ds 2wiki
    PYTHONPATH=src:third_party:experiments DQ_SETTING=hotpotqa python experiments/coverage_bounds.py ds hotpotqa
    PYTHONPATH=src:third_party:experiments python experiments/coverage_bounds.py report

Final configuration (the samples of Ours: runs/heldout/2wiki/V4-500/sample.json, runs/heldout/hotpotqa/V4-472/sample.json):
hubs H = H_rel+lit (hub_degree 15 / 10); first level HYB = batch_refine.packed_regions (CERT inside every component of
G' = G - H whose load exceeds B, first-fit packing of the rest by smallest node index) at B = 123 / 111; second level =
every component of every region on its own, hybrid_partition with b = 5, hub charge capped at b (dense_v4.region_groups).

Coverage ("Algorithms and theorems" v0.5.1): Cov(P) = 1 - w(Cut(P)) / m', m' = m - w(H, H).
  first level: Theorem 1'' [1 - (T_tot + w(E(C))) / m', 1 - T_tot / m'] and Theorem 1''' (HYB: only the cores C_L of the
  components with load > B can be cut) [1 - (T_tot + w(E(C_L))) / m', 1 - T_tot / m']; additive gap w(E(C_L)) / m'.
  second level (Theorem 2, Remark A): Cov_2 = 1 - (w(Cut_1) + w(Cut_2) + U_b) / m', U_b = sum over non-hubs of
  max(0, h(x) - b); bounds [1 - (w(Cut_1) + T^(1) + w(E(C^(1))) + U_b) / m', 1 - (w(Cut_1) + T^(1) + U_b) / m'] and the
  §5.13 lower bound with w(E(C^(1)_L)) (components whose capped load exceeds b).
The computation follows experiments/theory_check_v05.py (which ran it at B = 56 / 55), rewritten here for the final B.
Also: w(E(C_L)) / m' against B (to place the 0.0934 / 0.0388 figures), the design / question coverage of the groups
(sample.json, gen_groups.jsonl, questions*.jsonl, the refine batches), and the hub rule's facts.
Output: runs/paper/coverage_bounds/<ds>.json (git-ignored), reports/paper/coverage_bounds.md.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[1]
from qcover import config  # noqa: E402
sys.path.insert(0, str(REPO / "experiments"))

RUNS = REPO / "runs"
OUT = RUNS / "paper" / "coverage_bounds"
REP = config.reports_dir() / "paper" / "coverage_bounds.md"
DATASETS = ("2wiki", "hotpotqa")
TITLE = {"2wiki": "2wiki", "hotpotqa": "HotpotQA"}
B_GROUP = 5
OLD_B = {"2wiki": 56, "hotpotqa": 55}               # reports/theory_check/v05.md (B* of reports/batch/full.md, reports/hotpot/full.md)
SETUP = {
    "2wiki": dict(B=123, n_nonempty=500, sample=RUNS / "heldout" / "2wiki" / "V4-500" / "sample.json",
                  dense=RUNS / "heldout" / "2wiki" / "V4-500" / "dense", refine=RUNS / "v4cap" / "2wiki" / "V4c" / "runs" / "V4c",
                  label="V4-500-cap（出题 V4-500）"),
    "hotpotqa": dict(B=111, n_nonempty=473, sample=RUNS / "heldout" / "hotpotqa" / "V4-472" / "sample.json",
                     dense=RUNS / "heldout" / "hotpotqa" / "V4-472" / "dense",
                     refine=RUNS / "heldout" / "hotpotqa" / "V4-472" / "V4d" / "runs" / "V4d", label="V4-472"),
}


def _jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


# ---------------------------------------------------------------- hub rule
def hub_facts(G, ds):
    from qcover import hubs
    from qcover.hubs.relations import families, normalise_relation, type_relation_objects
    from qcover.io import datasets
    g, H = G["g"], G["H"]
    st = datasets.load_store(ds)
    t = datasets.spec(ds)["hub_degree"]
    deg = np.asarray(g.A.sum(axis=1)).ravel()
    h_rel = hubs.hub_sets(g, st, t)["H_rel"]
    lit, kinds = hubs.literal_mask(g.names)
    pos = {nid: i for i, nid in enumerate(g.node_ids)}
    tobj = np.zeros(len(deg), dtype=bool)
    for nid in type_relation_objects(st):
        if nid in pos:
            tobj[pos[nid]] = True
    N, per_family, _m = hubs.build_N(g, st)
    rxs = families()["type"]
    fam_hub = Counter()
    for _h, rel, o in st.relations:
        i = pos.get(o)
        if i is None or not h_rel[i]:
            continue
        r = normalise_relation(rel)
        for name, rx in rxs:
            if rx.search(r):
                fam_hub[name] += 1
    lit_kinds = Counter(k for k, x in zip(kinds, lit) if x)
    return dict(hub_degree=t, n_nodes=len(deg), H=int(H.sum()), H_rel=int(h_rel.sum()), H_lit=int(lit.sum()),
                H_rel_and_lit=int((h_rel & lit).sum()), H_equals=bool(np.array_equal(H, h_rel | lit)),
                type_objects=int(tobj.sum()), type_objects_below_t=int((tobj & (deg < t)).sum()),
                lit_below_t=int((lit & (deg < t)).sum()), lit_kinds=dict(lit_kinds),
                N=int(N.sum()), N_and_H=int((N & H).sum()), N_nonhub=int((N & ~H).sum()),
                N_families={k: dict(n_spellings=v["n_spellings"], n_edges=v["n_edges"], n_objects=v["n_objects"]) for k, v in per_family.items()},
                h_rel_edges_by_family=dict(fam_hub))


# ---------------------------------------------------------------- core sizes, forest share, max hub charge
def core_facts(G, ds):
    """w(E(C)) without hubs (H = {}: G' = G, m' = m, C = the 2-core of G) and with H = H_rel+lit; the forest's share; the
    non-hub vertex with the largest hub charge h(x) and why it is not a hub."""
    from qcover import hubs
    from qcover.hubs.relations import type_relation_objects
    from qcover.io import datasets
    from qcover.io.graph import internal_weight
    from qcover.partition.kcore import k_core
    g, H, h = G["g"], G["H"], G["h"]
    A = g.A
    u, v, w = edge_arrays(A)
    m = float(g.meta["m_weighted"])
    mp = m - float(w[H[u] & H[v]].sum())
    allv = np.arange(A.shape[0], dtype=np.int32)
    ec_noH = float(internal_weight(A, allv[k_core(A, allv, 2)]))
    keep = np.flatnonzero(~H).astype(np.int32)
    ec_H = float(internal_weight(A, keep[k_core(A, keep, 2)]))
    w_Gp = float(w[~H[u] & ~H[v]].sum())
    st = datasets.load_store(ds)
    t = datasets.spec(ds)["hub_degree"]
    deg = np.asarray(A.sum(axis=1)).ravel()
    pos = {nid: i for i, nid in enumerate(g.node_ids)}
    tobj = np.zeros(A.shape[0], dtype=bool)
    for nid in type_relation_objects(st):
        if nid in pos:
            tobj[pos[nid]] = True
    N = hubs.build_N(g, st)[0]
    nh = np.flatnonzero(~H)
    hmax = float(h[nh].max())
    top = [int(i) for i in nh if h[i] == hmax]
    x = top[0]
    return dict(m=m, m_prime=mp, w_EC_noH=ec_noH, w_EC_H=ec_H, w_Gp=w_Gp, hub_load=float(h[~H].sum()),
                forest=w_Gp - ec_H, forest_over_Gp=(w_Gp - ec_H) / w_Gp, forest_over_mp=(w_Gp - ec_H) / mp,
                core_noH_over_m=ec_noH / m, core_H_over_mp=ec_H / mp, hub_degree=t,
                hmax=hmax, hmax_nodes=len(top),
                hmax_node=dict(name=str(g.names[x]), weighted_degree=float(deg[x]), type_relation_object=bool(tobj[x]),
                               literal_kind=hubs.literal_kind(g.names[x]), in_N=bool(N[x]), deg_ge_t=bool(deg[x] >= t)),
                nonhub_h_gt_b=int((h[nh] > B_GROUP).sum()), nonhub_h_gt_t=int((h[nh] > t).sum()))


# ---------------------------------------------------------------- first level
def edge_arrays(A):
    coo = sp.triu(A, k=1).tocoo()
    return coo.row, coo.col, coo.data


def comp_cores(G):
    """Per component of G': (load, w(E(core)))."""
    from qcover.io.graph import internal_weight
    from qcover.partition.kcore import k_core
    A = G["g"].A
    out = []
    for c, w in zip(G["comps"], G["loads"]):
        ec = 0.0
        if len(c) >= 3:
            core = c[k_core(A, c.astype(np.int32), 2)]
            if len(core):
                ec = float(internal_weight(A, core))
        out.append((float(w), ec))
    return out


def first_level(G, B, cores):
    import batch_refine as BR
    from qcover.io.graph import internal_weight, labels_of
    from qcover.partition import run_cert
    from qcover.partition.cert import hybrid_partition
    g, H, h = G["g"], G["H"], G["h"]
    A = g.A
    u, v, w = edge_arrays(A)
    m = float(g.meta["m_weighted"])
    w_HH = float(w[H[u] & H[v]].sum())
    mp = m - w_HH
    kinds = []
    regs = BR.packed_regions(G, B, kinds)
    loads = BR.region_loads(G, regs)
    internal = np.asarray([internal_weight(A, r) for r in regs])
    lab = labels_of(A, regs)
    gp = ~H[u] & ~H[v]
    cut_direct = float(w[gp & (lab[u] != lab[v])].sum())
    cut = mp - float(loads.sum())
    s = run_cert(A, g.meta, H, B, names=g.names).stats
    T_tot, w_EC = float(s["t_tot"]), float(s["w_core_edges"])
    large = [x > B for x, _e in cores]
    w_EC_L = sum(e for (x, e), big in zip(cores, large) if big)
    T_L = sum(hybrid_partition(A, c.astype(np.int32), B, h, tree_solver="dp")["peri_cut_weight"]
              for c, big in zip(G["comps"], large) if big)
    nonempty = loads > 0
    return dict(B=B, m=m, w_HH=w_HH, m_prime=mp, m_prime_run_cert=float(s["m_effective"]),
                regions=len(regs), nonempty=int(nonempty.sum()), nonempty_hub_only=int((nonempty & (internal <= 0)).sum()),
                cert_regions=kinds.count("cert"), packed_regions=kinds.count("packed"), load_sum=float(loads.sum()),
                cut=cut, cut_direct=cut_direct, cov=1 - cut / mp, loads_over_m=float(loads.sum()) / m,
                comps=len(G["comps"]), comps_large=int(sum(large)), T_tot=T_tot, T_tot_large=float(T_L), w_EC=w_EC, w_EC_L=w_EC_L,
                thm1pp=dict(lower=1 - (T_tot + w_EC) / mp, upper=1 - T_tot / mp, gap=w_EC / mp),
                thm1ppp=dict(lower=1 - (T_tot + w_EC_L) / mp, upper=1 - T_tot / mp, gap=w_EC_L / mp),
                cert_cov=float(s["coverage"]), cert_regions_pure=int(s["k_regions"]),
                _regs=regs)


def gap_scan(cores, mp, b_lo=5, b_hi=400):
    """w(E(C_L)) / m' for every integer B in [b_lo, b_hi] -> [[B, w(E(C_L)), share]]."""
    return [[B, float(sum(e for x, e in cores if x > B)), float(sum(e for x, e in cores if x > B)) / mp] for B in range(b_lo, b_hi + 1)]


# ---------------------------------------------------------------- second level
def second_level(G, regs, cut1, mp, b=B_GROUP):
    from qcover.io.graph import components, internal_weight
    from qcover.partition.cert import hybrid_partition
    A, h, H = G["g"].A, G["h"], G["H"]
    hc = np.minimum(h, b)
    U_b = float(np.maximum(h[~H] - b, 0).sum())
    capped = int((h[~H] > b).sum())
    groups_nonempty = groups_all = n_comp = 0
    cut2 = T1 = EC1 = EC1_L = 0.0
    for v in regs:
        for comp in components(A, v.astype(np.int32)):
            comp = np.sort(np.asarray(comp, dtype=np.int64))
            n_comp += 1
            hy = hybrid_partition(A, comp.astype(np.int32), b, hc, tree_solver="dp")
            iw = internal_weight(A, comp)
            kept = 0.0
            for grp in hy["regions"]:
                grp = np.asarray(grp, dtype=np.int64)
                gi = internal_weight(A, grp)
                kept += gi
                groups_all += 1
                groups_nonempty += int(gi + float(hc[grp].sum()) > 0)
            cut2 += iw - kept
            T1 += hy["peri_cut_weight"]
            EC1 += hy["core_triples"]
            if iw + float(hc[comp].sum()) > b:
                EC1_L += hy["core_triples"]
    tot = cut1 + cut2
    return dict(b=b, U_b=U_b, capped_nodes=capped, components=n_comp, groups_all=groups_all, groups_nonempty=groups_nonempty,
                cut2=cut2, T1=T1, EC1=EC1, EC1_L=EC1_L,
                thm2=dict(cov=1 - (tot + U_b) / mp, lower=1 - (cut1 + T1 + EC1 + U_b) / mp,
                          lower_tight=1 - (cut1 + T1 + EC1_L + U_b) / mp, upper=1 - (cut1 + T1 + U_b) / mp,
                          gap=EC1 / mp, gap_tight=EC1_L / mp),
                no_U=dict(cov=1 - tot / mp, lower=1 - (cut1 + T1 + EC1) / mp, upper=1 - (cut1 + T1) / mp))


# ---------------------------------------------------------------- design / question coverage
def question_coverage(ds):
    s = SETUP[ds]
    smp = json.loads(s["sample"].read_text(encoding="utf-8"))
    anchored = sum(len(r["groups"]) for r in smp["reg"].values())
    gg = _jsonl(s["dense"] / "gen_groups.jsonl")
    gen_status = Counter(r.get("status") for r in gg)
    q_all = {(q["region"], q["group"]) for q in _jsonl(s["dense"] / "questions.jsonl")}
    q_dd = _jsonl(s["dense"] / "questions_dedup.jsonl")
    g_dd = {(q["region"], q["group"]) for q in q_dd}
    by = {q["qid"]: (q["region"], q["group"]) for q in q_dd}
    recs = _jsonl(s["refine"] / "queries.jsonl")
    g_ref = {by[q] for r in recs for q in r["batch_qids"] if q in by}
    n_ref_q = sum(len(r["batch_qids"]) for r in recs)
    return dict(B=smp["B"], regions_with_group=len(smp["regions"]), anchored=anchored, skipped=len(smp["skipped"]),
                with_triples=anchored + len(smp["skipped"]), gen_calls=len(gg), gen_status=dict(gen_status),
                gen_zero=sum(1 for r in gg if not r.get("questions")), groups_q=len(q_all), groups_dedup=len(g_dd),
                groups_refine=len(g_ref), refine_batches=len(recs), refine_questions=n_ref_q, label=s["label"])


# ---------------------------------------------------------------- stages
def run_ds(ds):
    import chain_check as C
    if os.environ.get("DQ_SETTING") != ds:
        raise SystemExit("run with DQ_SETTING=%s" % ds)
    import defect_q  # noqa: F401  -- first: under DQ_SETTING=hotpotqa it patches batch_full / batch_refine
    import batch_refine as BR
    assert BR.DATASET == ds, (BR.DATASET, ds)
    t0 = time.time()
    with C.NetGuard() as g:
        G = BR.graph()
        cores = comp_cores(G)
        hf = hub_facts(G, ds)
        cf = core_facts(G, ds)
        f1 = first_level(G, SETUP[ds]["B"], cores)
        regs = f1.pop("_regs")
        assert f1["nonempty"] == SETUP[ds]["n_nonempty"], (f1["nonempty"], SETUP[ds]["n_nonempty"])
        f2 = second_level(G, regs, f1["cut"], f1["m_prime"])
        old = first_level(G, OLD_B[ds], cores)
        old.pop("_regs")
        scan = gap_scan(cores, f1["m_prime"])
        qc = question_coverage(ds)
        net = g.calls
    out = dict(ds=ds, hubs=hf, core=cf, first=f1, second=f2, old_first=old, scan=scan, questions=qc, net=net, seconds=round(time.time() - t0, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("%s.json" % ds)).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("%s: done in %.0f s, net %d" % (ds, out["seconds"], net), flush=True)


def f4(x):
    return "%.4f" % x


def ranges(scan, target, nd=4):
    """The B intervals where round(share, nd) == target."""
    hit = [B for B, _w, s in scan if round(s, nd) == target]
    out, start, prev = [], None, None
    for B in hit:
        if start is None:
            start = prev = B
        elif B == prev + 1:
            prev = B
        else:
            out.append((start, prev))
            start = prev = B
    if start is not None:
        out.append((start, prev))
    return out


# reports/theory_check/v05.md (§1 and §2 「核心占比」), as printed there
V05 = {"2wiki": dict(w_EC_noH=6497, w_EC_H=3926, forest_over_mp="0.7336", forest_over_Gp="0.8782", hmax=11, hmax_name="James Adam", hmax_deg=33),
       "hotpotqa": dict(w_EC_noH=4794, w_EC_H=1944, forest_over_mp="0.8003", forest_over_Gp="0.9451", hmax=16, hmax_name="Year", hmax_deg=20)}


def core_section(R, hdr, sep, row):
    yn = lambda b: "一致" if b else "**不一致**"  # noqa: E731
    L = ["## 5. 核心大小、森林占比与最大中枢负载（与 `reports/theory_check/v05.md` 对照）", "",
         "- 不做中枢处理：H = ∅，G′ = G，m′ = m，C 为 G 的 2-core；做中枢处理：H = H_rel+lit，G′ = G − H，C 为 G′ 的 2-core。w(E(C)) = 两端都在 C 中的边权。"
         "这些量与 B 无关。",
         "- 森林 = G′ 中核心以外的边：w(E(G′)) − w(E(C))；占比分别给出除以 w(E(G′))（G′ 边权）与除以 m′（v05.md 的「73.4% / 80.0%」用的分母）。",
         "- h(x) = 节点 x 连向中枢的三元组数（中枢负载，`qcover.hubs.charge.hub_charge`）；对非中枢节点取最大。", "",
         hdr, sep,
         row("不做中枢处理：w(E(C)) / m", lambda r: "%d / %d = %.4f" % (r["core"]["w_EC_noH"], r["core"]["m"], r["core"]["core_noH_over_m"])),
         row("做中枢处理：w(E(C)) / m′", lambda r: "%d / %d = %.4f" % (r["core"]["w_EC_H"], r["core"]["m_prime"], r["core"]["core_H_over_mp"])),
         row("w(E(G′)) / 中枢三元组 Σh(x)", lambda r: "%d / %d" % (r["core"]["w_Gp"], r["core"]["hub_load"])),
         row("**森林 / w(E(G′))**（核心以外的边占 G′ 边权）", lambda r: "**%d / %d = %.4f**" % (r["core"]["forest"], r["core"]["w_Gp"], r["core"]["forest_over_Gp"])),
         row("森林 / m′", lambda r: "%d / %d = %.4f" % (r["core"]["forest"], r["core"]["m_prime"], r["core"]["forest_over_mp"])),
         row("非中枢节点的 max h(x)（取到最大值的节点数）", lambda r: "%g（%d）" % (r["core"]["hmax"], r["core"]["hmax_nodes"])),
         row("取到 max h 的节点：名称 / 加权度", lambda r: "%s / %g" % (r["core"]["hmax_node"]["name"].replace("|", "\\|"), r["core"]["hmax_node"]["weighted_degree"])),
         row("它为什么不在 H 中：类型关系宾语？ / 匹配字面值模式？ / 加权度 ≥ hub_degree？", lambda r: "%s / %s / %s（%g vs %d）" % (
             "是" if r["core"]["hmax_node"]["type_relation_object"] else "否",
             ("是（%s）" % r["core"]["hmax_node"]["literal_kind"]) if r["core"]["hmax_node"]["literal_kind"] else "否",
             "是" if r["core"]["hmax_node"]["deg_ge_t"] else "否", r["core"]["hmax_node"]["weighted_degree"], r["core"]["hub_degree"])),
         row("该节点在排除集 N 中", lambda r: "是" if r["core"]["hmax_node"]["in_N"] else "否"),
         row("非中枢节点中 h(x) > b = 5 的 / h(x) > hub_degree 的", lambda r: "%d / %d" % (r["core"]["nonhub_h_gt_b"], r["core"]["nonhub_h_gt_t"])), "",
         "H_rel 要求同时满足「是类型关系宾语」与「加权度 ≥ hub_degree」，H_lit 要求名称整体匹配字面值模式（见 §4）；两者都不满足的节点不在 H 中，不论 h(x) 多大。", "",
         "### 与 v05.md 逐项对照", "",
         "| 项 | v05.md | 本次 | 是否一致 |", "|---|---|---|---|"]
    for ds in DATASETS:
        c, v = R[ds]["core"], V05[ds]
        T = TITLE[ds]
        L += ["| %s 不做中枢处理 w(E(C)) | %d | %d | %s |" % (T, v["w_EC_noH"], c["w_EC_noH"], yn(round(c["w_EC_noH"]) == v["w_EC_noH"])),
              "| %s 做中枢处理 w(E(C)) | %d | %d | %s |" % (T, v["w_EC_H"], c["w_EC_H"], yn(round(c["w_EC_H"]) == v["w_EC_H"])),
              "| %s 森林 / m′（v05「73.4%% / 80.0%%」所指） | %s | %.4f | %s |" % (T, v["forest_over_mp"], c["forest_over_mp"], yn("%.4f" % c["forest_over_mp"] == v["forest_over_mp"])),
              "| %s 森林 / w(E(G′)) | %s | %.4f | %s |" % (T, v["forest_over_Gp"], c["forest_over_Gp"], yn("%.4f" % c["forest_over_Gp"] == v["forest_over_Gp"])),
              "| %s 非中枢 max h(x) / 节点 / 加权度 | %d / %s / %d | %g / %s / %g | %s |" % (
                  T, v["hmax"], v["hmax_name"], v["hmax_deg"], c["hmax"], c["hmax_node"]["name"], c["hmax_node"]["weighted_degree"],
                  yn(c["hmax"] == v["hmax"] and c["hmax_node"]["name"] == v["hmax_name"] and c["hmax_node"]["weighted_degree"] == v["hmax_deg"]))]
    L += ["", "注：「73.4% / 80.0%」在 v05.md 中是森林 / m′（0.7336 / 0.8003）；按「占 G′ 边权」的口径（除以 w(E(G′))）是 0.8782 / 0.9451，两种口径都列在上表。", ""]
    return L


def report():
    R = {ds: json.loads((OUT / ("%s.json" % ds)).read_text(encoding="utf-8")) for ds in DATASETS}
    hdr = "| 量 | " + " | ".join(TITLE[ds] for ds in DATASETS) + " |"
    sep = "|---|" + "---|" * len(DATASETS)

    def row(lab, fn):
        return "| %s | %s |" % (lab, " | ".join(fn(R[ds]) for ds in DATASETS))

    L = ["# 覆盖保证：论文最终配置下的数字（2wiki、HotpotQA）", "",
         "代码：`experiments/coverage_bounds.py`（离线，不调用 API）；结果 `runs/paper/coverage_bounds/<数据集>.json`（git 忽略）。只列数字，不作结论。", "",
         "- 中枢 H = H_rel+lit（hub_degree：2wiki 15，HotpotQA 10）；第一层 HYB（`batch_refine.packed_regions`：G′ = G − H 中负载超过 B 的连通分量用 CERT，"
         "其余按最小节点序号首次适配装箱），B = 123（2wiki）/ 111（HotpotQA）；第二层 b = 5（每个区域的每个连通分量各自 `hybrid_partition`，中枢负荷截断到 b，"
         "即 `dense_v4.region_groups`）。与 Ours 的 sample.json（`runs/heldout/2wiki/V4-500/`、`runs/heldout/hotpotqa/V4-472/`）同一配置。",
         "- 覆盖率按《算法与定理》v0.5.1：Cov = 1 − w(Cut)/m′，m′ = m − w(H, H)。第一层：定理 1″ [1 − (T_tot + w(E(C)))/m′, 1 − T_tot/m′]；"
         "定理 1‴（HYB 只会切大分量的核心 C_L）[1 − (T_tot + w(E(C_L)))/m′, 1 − T_tot/m′]，加性间隙 = w(E(C_L))/m′。"
         "第二层（定理 2，附注 A）：Cov₂ = 1 − (w(Cut₁) + w(Cut₂) + U_b)/m′，U_b = Σ_{x∉H} max(0, h(x) − b)；"
         "界 [1 − (w(Cut₁) + T⁽¹⁾ + w(E(C⁽¹⁾)) + U_b)/m′, 1 − (w(Cut₁) + T⁽¹⁾ + U_b)/m′]，§5.13 收紧的下界把 w(E(C⁽¹⁾)) 换成截断负载 > b 的分量的 w(E(C⁽¹⁾_L))。",
         "- 计算方法同 `experiments/theory_check_v05.py`（其结果 `reports/theory_check/v05.md` 用的是 B = 56 / 55），此处按最终 B 重算。", ""]
    L += ["## 1. 两层覆盖", "", "### 第一层（HYB）", "", hdr, sep,
          row("B", lambda r: str(r["first"]["B"])),
          row("m / w(H, H) / m′", lambda r: "%d / %d / %d" % (r["first"]["m"], r["first"]["w_HH"], r["first"]["m_prime"])),
          row("区域数 / 有负载的区域（负载 > 0）", lambda r: "%d / %d" % (r["first"]["regions"], r["first"]["nonempty"])),
          row("其中只含中枢三元组的有负载区域", lambda r: str(r["first"]["nonempty_hub_only"])),
          row("大分量的连通区域（CERT）/ 小分量拼成的区域", lambda r: "%d / %d" % (r["first"]["cert_regions"], r["first"]["packed_regions"])),
          row("w(Cut)（m′ − Σ负载 / 逐边直接计算）", lambda r: "%d / %d" % (r["first"]["cut"], r["first"]["cut_direct"])),
          row("连通分量：全部 / 大（负载 > B）", lambda r: "%d / %d" % (r["first"]["comps"], r["first"]["comps_large"])),
          row("T_tot（全部分量）/ 只算大分量", lambda r: "%d / %d" % (r["first"]["T_tot"], r["first"]["T_tot_large"])),
          row("w(E(C)) / w(E(C_L))", lambda r: "%d / %d" % (r["first"]["w_EC"], r["first"]["w_EC_L"])),
          row("**下界（定理 1‴）**", lambda r: "**%s**" % f4(r["first"]["thm1ppp"]["lower"])),
          row("**实测 Cov = 1 − w(Cut)/m′**", lambda r: "**%s**" % f4(r["first"]["cov"])),
          row("**上界 1 − T_tot/m′**", lambda r: "**%s**" % f4(r["first"]["thm1ppp"]["upper"])),
          row("**加性间隙 w(E(C_L))/m′**", lambda r: "**%d / %d = %s**" % (r["first"]["w_EC_L"], r["first"]["m_prime"], f4(r["first"]["thm1ppp"]["gap"]))),
          row("定理 1″ 下界（全部核心）/ 间隙 w(E(C))/m′", lambda r: "%s / %s" % (f4(r["first"]["thm1pp"]["lower"]), f4(r["first"]["thm1pp"]["gap"]))),
          row("Σ区域负载 / m（B 搜索记录的口径）", lambda r: "%.6f" % r["first"]["loads_over_m"]),
          row("同一 B 的纯 CERT：区域数 / Cov", lambda r: "%d / %s" % (r["first"]["cert_regions_pure"], f4(r["first"]["cert_cov"]))),
          "", "### 第二层（b = 5，定理 2，扣除 U_b）", "", hdr, sep,
          row("截断的节点（h(x) > b）/ **U_b**", lambda r: "%d / **%d**" % (r["second"]["capped_nodes"], r["second"]["U_b"])),
          row("G′₁ 的连通分量 / 小组（全部 / 截断后负载 > 0）", lambda r: "%d / %d / %d" % (
              r["second"]["components"], r["second"]["groups_all"], r["second"]["groups_nonempty"])),
          row("w(Cut₁) / w(Cut₂) / T⁽¹⁾ / w(E(C⁽¹⁾)) / w(E(C⁽¹⁾_L))", lambda r: "%d / %d / %d / %d / %d" % (
              r["first"]["cut"], r["second"]["cut2"], r["second"]["T1"], r["second"]["EC1"], r["second"]["EC1_L"])),
          row("**下界（定理 2）**", lambda r: "**%s**" % f4(r["second"]["thm2"]["lower"])),
          row("§5.13 收紧的下界", lambda r: f4(r["second"]["thm2"]["lower_tight"])),
          row("**实测 Cov₂**", lambda r: "**%s**" % f4(r["second"]["thm2"]["cov"])),
          row("**上界**", lambda r: "**%s**" % f4(r["second"]["thm2"]["upper"])),
          row("加性间隙 w(E(C⁽¹⁾))/m′ / 收紧 w(E(C⁽¹⁾_L))/m′", lambda r: "%s / %s" % (f4(r["second"]["thm2"]["gap"]), f4(r["second"]["thm2"]["gap_tight"]))),
          row("不扣 U_b 的口径：Cov₂ [下界, 上界]", lambda r: "%s [%s, %s]" % (
              f4(r["second"]["no_U"]["cov"]), f4(r["second"]["no_U"]["lower"]), f4(r["second"]["no_U"]["upper"]))), ""]
    L += ["## 2. 「0.0934 / 0.0388」的出处", "",
          "这两个数是 `reports/theory_check/v05.md`「核心占比」表中的「做中枢处理：w(E(C_L)) / m′」：2wiki 3606 / 38598 = 0.0934，HotpotQA 1626 / 41858 = 0.0388，"
          "即第一层定理 1‴ 的加性间隙，B 取当时的 B*（2wiki 56，HotpotQA 55）。本脚本在同一 B 下复算与在最终 B 下的值：", "", hdr, sep,
          row("旧 B 下 w(E(C_L))/m′（复算）", lambda r: "B = %d：%d / %d = %s" % (
              r["old_first"]["B"], r["old_first"]["w_EC_L"], r["old_first"]["m_prime"], f4(r["old_first"]["thm1ppp"]["gap"]))),
          row("旧 B 下：下界 / Cov / 上界", lambda r: "%s / %s / %s" % (
              f4(r["old_first"]["thm1ppp"]["lower"]), f4(r["old_first"]["cov"]), f4(r["old_first"]["thm1ppp"]["upper"]))),
          row("**最终 B 下 w(E(C_L))/m′**", lambda r: "**B = %d：%d / %d = %s**" % (
              r["first"]["B"], r["first"]["w_EC_L"], r["first"]["m_prime"], f4(r["first"]["thm1ppp"]["gap"]))),
          row("w(E(C))/m′（不随 B 变，定理 1″ 间隙）", lambda r: "%d / %d = %s" % (r["first"]["w_EC"], r["first"]["m_prime"], f4(r["first"]["thm1pp"]["gap"]))),
          row("B ∈ [5, 400] 中 w(E(C_L))/m′ 四舍五入等于 0.0934（2wiki）/ 0.0388（HotpotQA）的 B", lambda r: "、".join(
              "%d–%d" % x if x[0] != x[1] else "%d" % x[0] for x in ranges(r["scan"], 0.0934 if r["ds"] == "2wiki" else 0.0388)) or "无"), ""]
    sc = ["", "w(E(C_L))/m′ 随 B 的变化（只列取值改变处，B ∈ [5, 400]）：", ""]
    for ds in DATASETS:
        prev, pts = None, []
        for B, w, s in R[ds]["scan"]:
            if w != prev:
                pts.append("B ≥ %d：%s" % (B, f4(s)))
                prev = w
        sc.append("- %s：%s" % (TITLE[ds], "；".join(pts)))
    L += sc + [""]
    L += ["## 3. 设计覆盖与实际出题覆盖（最终配置）", "",
          "- 有三元组的小组 = 第二层中（截断后）负载 > 0 的小组；无可选锚点 = `two_level.group_anchor` 返回 None（小组成员全在排除集 N 中；有三元组的小组负载 > 0），即 sample.json 的 skipped；"
          "出到题 = 出题（defect-gen-dense-v2）至少产出一道题的小组；再按组内去重后与交给 refine 的批（Ours 的 refine 运行 queries.jsonl 的 batch_qids）计。", "",
          hdr, sep,
          row("Ours 运行", lambda r: r["questions"]["label"]),
          row("sample.json 的 B / 含有锚点小组的区域", lambda r: "%d / %d" % (r["questions"]["B"], r["questions"]["regions_with_group"])),
          row("**有三元组的小组**（第二层计数）", lambda r: "**%d**（%d）" % (r["questions"]["with_triples"], r["second"]["groups_nonempty"])),
          row("**无可选锚点的小组**", lambda r: "**%d**" % r["questions"]["skipped"]),
          row("有锚点、出题调用的小组 / 调用状态", lambda r: "%d / %s" % (r["questions"]["gen_calls"], "，".join("%s %d" % kv for kv in sorted(r["questions"]["gen_status"].items())))),
          row("出题产出 0 道题的小组", lambda r: str(r["questions"]["gen_zero"])),
          row("**出到题的小组**", lambda r: "**%d**" % r["questions"]["groups_q"]),
          row("组内去重后仍有题的小组", lambda r: str(r["questions"]["groups_dedup"])),
          row("交给 refine 的批 / 题 / 涉及小组", lambda r: "%d / %d / %d" % (
              r["questions"]["refine_batches"], r["questions"]["refine_questions"], r["questions"]["groups_refine"])),
          row("出到题的小组 / 有三元组的小组", lambda r: "%d / %d（%.2f%%）" % (
              r["questions"]["groups_q"], r["questions"]["with_triples"], 100.0 * r["questions"]["groups_q"] / r["questions"]["with_triples"])), ""]
    H = {ds: R[ds]["hubs"] for ds in DATASETS}
    L += ["## 4. 中枢规则的精确定义", "",
          "- **H_rel**（`src/qcover/hubs/relations.py`：`type_relation_objects` L38–46，`hub_sets` L49–61）：store 中任一关系三元组 (h, r, t)，"
          "r 经 `.strip().lower()` 后用 `re.search` 匹配四个类型关系族之一（`resources/relation_families.yaml` 的 `type_families`）时，t 为类型关系宾语；"
          "H_rel = 类型关系宾语中加权度（邻接矩阵行和）≥ hub_degree 的节点。**阈值只作用于 H_rel 的候选（类型关系宾语）**。四个族的模式：",
          "  - is-a family：`^(is|are|was|were)[ -]?an?$|^is-a$|^isa$|^instance of$|^type of$|^a$`",
          "  - occupation family：`occupation|profession|worked as|works as|career|job`",
          "  - genre family：`^genre$|genres`",
          "  - role family：`served as|acts as|role|position|title held`",
          "- **hub_degree**：`configs/datasets/2wiki.yaml` L21–23（15）、`configs/datasets/hotpotqa.yaml` L18（10）；规则为实体加权度的 99 分位。",
          "- **H_lit**（`src/qcover/hubs/literals.py`：`literal_kind` L29–37，`literal_mask` L40–43；模式 `resources/literal_patterns.yaml`）：节点名 `strip()` 后**整体**匹配"
          "（`re.match` 且模式带 `^…$`）任一字面值模式即为字面值，**不设度数阈值**。模式按顺序：year `^(?:ca\\.?|c\\.?|circa)?\\s*\\d{3,4}s?$`；"
          "date_dmy `^\\d{1,2}\\s+{MONTH}\\.?\\s+\\d{3,4}$`；date_mdy `^{MONTH}\\.?\\s+\\d{1,2},?\\s+\\d{3,4}$`；month_year `^{MONTH}\\.?\\s+\\d{3,4}$`；"
          "date_iso `^\\d{4}[-/]\\d{1,2}[-/]\\d{1,2}$`；date_slash `^\\d{1,2}[-/]\\d{1,2}[-/]\\d{2,4}$`；year_range `^\\d{3,4}\\s*(?:and|to|until|[-–—~])\\s*\\d{3,4}$`；"
          "number `^\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?$|^\\d+(?:\\.\\d+)?$`（{MONTH} = 英文月份全称与缩写；year、date_dmy、date_mdy、month_year、year_range 忽略大小写）。"
          "只含数字的名称（如 \"Apollo 11\"）不算字面值。",
          "- **H = H_rel ∪ H_lit**：`src/qcover/hubs/__init__.py` `hub_mask` L18–25（kind \"H_rel+lit\"）；划分里用 `experiments/batch_refine.py` `graph()` L44–55。",
          "- **排除集 N**（`src/qcover/hubs/non_anchor.py` `build_N` L17–55）：只看两端都是实体的关系边；N = 四个类型关系族的宾语（**不设度数阈值**）∪ 国籍族的宾语"
          "（模式 `nationalit|citizen|ethnic|^is from$|^hails from$|country of origin|country of birth`，关系串长度 ≤ 40，排除 \"country of release\"、"
          "\"country of residence\" 与一条句子片段）。N 中的实体留在划分与区域里，只是不能做锚点（`experiments/two_level.py` `group_anchor` L103–114：允许的锚点 = S \\ N；"
          "小组无负载或允许集合为空时无锚点）。", "",
          hdr, sep,
          row("hub_degree", lambda r: str(r["hubs"]["hub_degree"])),
          row("类型关系宾语（H_rel 候选）/ 其中加权度 < 阈值的", lambda r: "%d / %d" % (r["hubs"]["type_objects"], r["hubs"]["type_objects_below_t"])),
          row("\\|H\\|（H_rel / H_lit / 交集）", lambda r: "%d（%d / %d / %d）" % (r["hubs"]["H"], r["hubs"]["H_rel"], r["hubs"]["H_lit"], r["hubs"]["H_rel_and_lit"])),
          row("H 与 H_rel ∪ H_lit 逐点相同", lambda r: "是" if r["hubs"]["H_equals"] else "否"),
          row("H_lit 中加权度 < 阈值的", lambda r: str(r["hubs"]["lit_below_t"])),
          row("H_lit 按模式", lambda r: "，".join("%s %d" % kv for kv in sorted(r["hubs"]["lit_kinds"].items(), key=lambda x: -x[1]))),
          row("指向 H_rel 节点的类型关系三元组按族", lambda r: "，".join("%s %d" % kv for kv in sorted(r["hubs"]["h_rel_edges_by_family"].items()))),
          row("\\|N\\| / 其中也在 H 中 / 非中枢", lambda r: "%d / %d / %d" % (r["hubs"]["N"], r["hubs"]["N_and_H"], r["hubs"]["N_nonhub"])),
          row("N 按族：拼写数 / 边数 / 宾语数", lambda r: "；".join("%s %d / %d / %d" % (k, v["n_spellings"], v["n_edges"], v["n_objects"])
                                                         for k, v in r["hubs"]["N_families"].items())), ""]
    L += core_section(R, hdr, sep, row)
    L += ["## 6. 调用、费用、时间", "", "| 项 | 调用 | 费用 | 时间 |", "|---|---|---|---|"]
    for ds in DATASETS:
        L.append("| %s（离线） | 0（联网连接尝试 %d 次） | $0 | %.0f 秒 |" % (TITLE[ds], R[ds]["net"], R[ds]["seconds"]))
    L += ["| 合计 | 0 | $0 | |", ""]
    REP.write_text("\n".join(L), encoding="utf-8")
    print("wrote", REP.relative_to(REPO))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "ds":
        run_ds(sys.argv[2])
    elif cmd == "report":
        report()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
