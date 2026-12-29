"""Two-level partition pilot: sub-groups inside the B = 30 regions.

    PYTHONPATH=src:third_party python experiments/two_level.py step0      # offline partition + gap-v1 for the dev split

Facts: the recoverable missing facts of oracle_query's pool (recover-v1 recoverable), each with its
gap-v1 classification (entity holding the missing fact; the 100 sampled questions reuse
oracle_query's, the rest are asked with the same prompt and input), split in halves by a seeded
permutation (seed 2026): dev / test.
Step 0: inside every region of the B = 30 CERT partition (query_set_v2_onepr regions.jsonl, its
entity_node_ids), the same partition (qcover.partition.cert.hybrid_partition, tree solver dp,
hub charge h of H_rel+lit) with capacity b in B_SMALL. A vertex whose hub charge alone exceeds b
violates P2' (h <= b); its charge is capped at b for the partition (it then forms a group of its
own) and counted. A group's anchor: the k = 1, r = 0 best anchor of qcover.anchors.RegionCoverage
over the group (the rule of the stored k1_r0 anchors), allowed anchors S \\ N. b = 30: the region
itself, its anchor by the same rule. For each dev fact: is its entity's KG node the anchor of the
group holding it (also: one of the tied best anchors).
Report: reports/two_level/step0.md. Numbers only.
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
import miss_attrib as MA  # noqa: E402
import oracle_query as OQ  # noqa: E402
import refine_downstream_paper_eval as PE  # noqa: E402
import text_full as TF  # noqa: E402
import text_full_analysis as A  # noqa: E402
import text_grounded_generate as TG  # noqa: E402

OUT = REPO / "runs" / "refine" / "two_level"
REP = config.reports_dir() / "two_level"
B_SMALL = (3, 5, 10)
B_REGION = 30


def _jsonl(p):
    return A._jsonl(p)


# ---------------------------------------------------------------- facts and the dev split
def facts():
    """The recoverable facts with their gap-v1 classification, entity node, region and split."""
    from qcover.generate import text_grounded as T
    p = OUT / "facts.jsonl"
    if p.exists():
        return _jsonl(p)
    bq = {q["_id"]: q for q in MA.bench()}
    cov = json.loads((MA.OUT / "cover.json").read_text(encoding="utf-8"))
    rec = [r for r in _jsonl(OQ.OUT / "recover.jsonl") if r["verdict"] and r["verdict"]["recoverable"]]
    done = {it["qid"]: it for it in _jsonl(OQ.OUT / "items.jsonl")}
    cv = MA.Cover()
    client, model, extra, att = TG.judge_client(OUT / "gap_judge")

    def gap(q):
        if q in done and done[q].get("gap"):
            return done[q]["gap"]
        c = cov[q]
        support = "\n".join("[S%d] %s: %s" % (k + 1, t, s) for k, (t, s) in enumerate(c["sents"])) or "(none)"
        triples = "\n".join("[T%d] %s | %s | %s" % (k + 1, cv.name(cv.edge_list[e][0]), cv.kg.edges[cv.edge_list[e]].get("relation", ""),
                                                    cv.name(cv.edge_list[e][1])) for k, e in enumerate(c["edges"])) or "(none)"
        return A.run_prompt(client, model, extra, "gap-v1", dict(QUESTION=bq[q]["question"], ANSWER=bq[q]["answer"], SUPPORT=support,
                                                                 TRIPLES=triples), "gap|" + q, OQ.parse_gap)[0]
    qs = sorted(r["qid"] for r in rec)
    gaps = A._pool(gap, qs)
    att.close()
    index = {}
    for n in cv.kg.nodes:
        index.setdefault(cv.norm(cv.name(n)), n)
    node_region = {}
    for r in _jsonl(T.V2 / "regions.jsonl"):
        for n in r.get("entity_node_ids") or []:
            node_region.setdefault(n, r["region"])
    perm = np.random.default_rng(config.seed()).permutation(len(qs))
    dev = {qs[i] for i in perm[: len(qs) // 2]}
    by = {r["qid"]: r for r in rec}
    rows = []
    for q, g in zip(qs, gaps):
        key, how = OQ.find_node(g["entity"], index, cv.norm) if g else (None, None)
        c = cov[q]
        si = OQ.support_index(g["support"], len(c["sents"])) if g else None
        title = c["sents"][si][0] if si is not None else None
        tids = [t for tt, t in zip(c["titles"], c["tids"]) if t and (title is None or tt == title)] or [t for t in c["tids"] if t]
        rows.append(dict(qid=q, split="dev" if q in dev else "test", L3=by[q]["L3"], retrievers=by[q]["retrievers"], gap=g,
                         node=key, node_match=how, region=node_region.get(key) if key else None,
                         sentence=c["sents"][si][1] if si is not None else " ".join(s for _t, s in c["sents"]),
                         passage_ids=tids))
    OUT.mkdir(parents=True, exist_ok=True)
    TF._write_jsonl(p, rows)
    return rows


# ---------------------------------------------------------------- step 0
def group_anchor(A_, verts, h, N):
    """(anchor global index or None, set of tied best anchors) by the k = 1, r = 0 rule over S \\ N."""
    from qcover.anchors.coverage import RegionCoverage
    rc = RegionCoverage(A_, verts, h, max_r=0)
    allowed = [i for i, v in enumerate(rc.verts) if not N[int(v)]]
    if rc.total <= 0 or not allowed:
        return None, set()
    _rho, anch, _bb = rc.best(1, 0, allowed=allowed)
    w = {i: rc.weight_of(rc.masks[0][i]) for i in allowed}
    top = max(w.values())
    # best() returns global vertex ids (as anchors.export uses them)
    return (int(anch[0]) if anch else None), {int(rc.verts[i]) for i, x in w.items() if x == top}


def sub_partition(A_, verts, b, h):
    """hybrid_partition of one region with capacity b; h capped at b (P2'). -> (groups, n capped)."""
    from qcover.partition.cert import hybrid_partition
    hc = np.minimum(h, b)
    capped = int((h[verts] > b).sum())
    hy = hybrid_partition(A_, verts, b, hc, tree_solver="dp")
    return [np.sort(np.asarray(r, dtype=np.int64)) for r in hy["regions"]], capped


def step0():
    from qcover import hubs
    from qcover.generate import text_grounded as T
    from qcover.io import datasets
    from qcover.io.graph import internal_weight
    g, st = datasets.load("2wiki"), datasets.load_store("2wiki")
    H = hubs.hub_mask(g, st, datasets.spec("2wiki")["hub_degree"], "H_rel+lit")
    h = hubs.hub_charge(g.A, H)
    N = hubs.build_N(g, st)[0]
    pos = {nid: i for i, nid in enumerate(g.node_ids)}
    regions = _jsonl(T.V2 / "regions.jsonl")
    fs = facts()
    dev = [f for f in fs if f["split"] == "dev"]
    want = {pos[f["node"]] for f in dev if f["node"] in pos}
    stats, where = {}, {}
    for b in (B_REGION,) + B_SMALL:
        n_groups = n_pos = capped = 0
        loads = []
        for r in regions:
            verts = np.sort(np.asarray([pos[n] for n in r["entity_node_ids"]], dtype=np.int64))
            if b == B_REGION:
                groups, cap = [verts], 0
            else:
                groups, cap = sub_partition(g.A, verts, b, h)
            capped += cap
            for grp in groups:
                load = internal_weight(g.A, grp) + float(h[grp].sum())
                n_groups += 1
                if load > 0:
                    n_pos += 1
                    loads.append(load)
                hit = [int(v) for v in grp if int(v) in want]
                if hit:
                    anc, tied = group_anchor(g.A, grp, h, N)
                    for v in hit:
                        where[(b, v)] = dict(region=r["region"], group_size=len(grp), load=load, anchor=anc == v, tied=v in tied,
                                             anchor_node=g.node_ids[anc] if anc is not None else None)
        stats[b] = dict(groups=n_groups, groups_with_triples=n_pos, mean_triples=float(np.mean(loads)) if loads else 0.0,
                        median_triples=float(np.median(loads)) if loads else 0.0, capped=capped)
    rows = []
    for f in dev:
        v = pos.get(f["node"]) if f["node"] else None
        rows.append(dict(qid=f["qid"], node=f["node"], category=(f["gap"] or {}).get("category"),
                         **{"b%d" % b: where.get((b, v)) for b in (B_REGION,) + B_SMALL}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step0.json").write_text(json.dumps(dict(stats={str(k): v for k, v in stats.items()}, dev=rows), ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    report0()


def best_b():
    d = json.loads((OUT / "step0.json").read_text(encoding="utf-8"))
    share = {b: sum(1 for r in d["dev"] if (r["b%d" % b] or {}).get("anchor")) for b in B_SMALL}
    return max(B_SMALL, key=lambda b: (share[b], b))         # a tie goes to the larger b (fewer, larger groups)


def report0():
    from qcover.refine.rag_eval import attempt_totals
    d = json.loads((OUT / "step0.json").read_text(encoding="utf-8"))
    fs = facts()
    dev = d["dev"]
    n_split = Counter(f["split"] for f in fs)
    L = ["# 两层划分：第 0 步（区域内再划分）", "", "代码：`experiments/two_level.py step0`。只列数字，不作结论。", "",
         "可恢复缺失事实：oracle_query 池中 recover-v1 判为可恢复的 %d 题（gap-v1 取缺失事实所在实体；oracle_query 抽样的 100 题沿用其判定，"
         "其余用同一 prompt 补判）；按种子 %d 的随机排列对半分为 dev %d / test %d。下表只用 dev。" % (
             len(fs), config.seed(), n_split["dev"], n_split["test"]), "",
         "再划分：在 B = 30 的每个区域内，用同一 CERT 划分（hybrid_partition，树部分为 DP，hub 负载 h 计入容量）以容量 b 再划分；"
         "hub 负载单独超过 b 的实体不满足 P2'，其负载按 b 截断（自成一组），表中计数。小组锚点：小组内 k = 1、r = 0 的最佳锚点"
         "（与区域 k1_r0 锚点同一规则，锚点限于非 N 实体）；「并列最佳」= 该实体的覆盖与最佳锚点相同。b = 30 为区域本身。", "",
         "| b | 小组数 | 有三元组的小组 | 平均三元组数 | 中位三元组数 | hub 负载截断的实体 | dev 实体在区域内 | 是所在小组锚点 | 并列最佳 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for b in (B_REGION,) + B_SMALL:
        s = d["stats"][str(b)]
        rs = [r["b%d" % b] for r in dev]
        inr = [x for x in rs if x]
        L.append("| %d | %d | %d | %.2f | %.1f | %d | %d / %d | %d（%.1f%%） | %d（%.1f%%） |" % (
            b, s["groups"], s["groups_with_triples"], s["mean_triples"], s["median_triples"], s["capped"], len(inr), len(dev),
            sum(x["anchor"] for x in inr), 100 * sum(x["anchor"] for x in inr) / max(len(dev), 1),
            sum(x["tied"] for x in inr), 100 * sum(x["tied"] for x in inr) / max(len(dev), 1)))
    L += ["", "dev 实体不在任何区域（实体为 hub 或未匹配到 KG 节点）：%d；未匹配到 KG 节点：%d。" % (
        sum(1 for r in dev if not r["b30"]), sum(1 for r in dev if not r["node"])), "",
          "按类别（是所在小组锚点的 dev 实体数 / 该类 dev 题数）：", "",
          "| 类别 | dev 题数 | " + " | ".join("b = %d" % b for b in (B_REGION,) + B_SMALL) + " |", "|---|---|" + "---|" * (1 + len(B_SMALL))]
    for c in OQ.CATS:
        rs = [r for r in dev if r["category"] == c]
        if rs:
            L.append("| %s | %d | %s |" % (OQ.CAT_LABEL[c], len(rs), " | ".join(
                str(sum(1 for r in rs if (r["b%d" % b] or {}).get("anchor"))) for b in (B_REGION,) + B_SMALL)))
    pin, pout = TG._price("QCOVER_JUDGE")
    t = attempt_totals(OUT / "gap_judge" / "attempts.jsonl")
    L += ["", "锚点比例最高的 b（并列取较大，即小组更少、更大）：%d。" % best_b(), "",
          "费用：gap-v1 补判 %d 次调用（来自缓存 %d），$%.4f；划分与锚点为离线计算。" % (
              t["calls"], t["cached"], (t["prompt_tokens"] * pin + t["completion_tokens"] * pout) / 1e6), ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "step0.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---------------------------------------------------------------- step 1
S1 = OUT / "step1"
DESIGNS = ("a", "a2", "b", "c")
DESIGN_LABEL = {"a": "(a) 现有 text_all 题（qwen3.6-27b，参考）", "a2": "(a') text-v1 重新出题（DeepSeek）",
                "b": "(b) 两层划分（小组锚点单事实题，DeepSeek）", "c": "(c) 按实体枚举（单事实题，DeepSeek）"}
GEN_SAMPLES = (0, 1, 2)                 # (a') like text_full: a failing region is asked again with cache sample 1, then 2
V3_SETS = {"b5": "(b) b = 5 小组锚点", "b10": "(b) b = 10 小组锚点", "c": "(c) 有原文段落的实体"}
V3_K = (1, 2, 3)
# the refine pilot (single-v3): (a'), (b) b = 5 k = 2, (c) k = 2; DeepRefine's own flow, insert only + relation fix
RUN_DESIGNS = ("a2", "b5v3k2", "cv3k2")
RUN_METHODS = ("deeprefine",)
DESIGN_LABEL.update({"b5v3k2": "(b) b = 5，single-v3，k = 2", "cv3k2": "(c) single-v3，k = 2"})
METHODS = ("deeprefine", "check")
METHOD_LABEL = {"deeprefine": "原版 DeepRefine 流程", "check": "给大组三元组与原文（核对方式）"}
PARALLEL = 3
EDIT_SAMPLE = 50
DATASET = "2wiki"                       # refine_one's KG (experiments/hotpot_full.py sets "hotpotqa")


def run_name(d, m):
    return "%s_%s" % (d, m)


def pilot():
    """(pilot region ids, dev facts in them)."""
    dev = [f for f in facts() if f["split"] == "dev" and f["region"] is not None]
    return sorted({f["region"] for f in dev}), dev


def _context(regs=None):
    """Everything the inputs need: regions (default the pilot's), partition inputs, passages, region_ctx()."""
    from qcover import hubs
    from qcover.generate import text_grounded as T
    from qcover.io import data as qdata, datasets
    from qcover.refine.check import select_passages
    from qcover.refine.passages import TripleSources
    regs = pilot()[0] if regs is None else regs
    g, st = datasets.load("2wiki"), datasets.load_store("2wiki")
    H = hubs.hub_mask(g, st, datasets.spec("2wiki")["hub_degree"], "H_rel+lit")
    data = qdata.load_retrieval_data("2wiki")
    sources = TripleSources(data)
    edge_list, kg, text = data["edge_list"], data["KG"], data["text_dict"]
    R = {r["region"]: r for r in _jsonl(T.V2 / "regions.jsonl")}
    by_title = {}
    for k, v in text.items():
        by_title.setdefault(T.title(v).strip().lower(), k)
    name = lambda n: kg.nodes[n].get("id", n)  # noqa: E731

    def region_ctx(r, first):
        idx = [t["edge_list_idx"] for t in R[r]["triples"] + R[r]["hub_triples"]]
        weight = Counter(t for e in idx for t in sources.sources[e])
        cands = [(t, x, weight[t]) for t, x in sources.passages_for_edges(idx)]
        chosen, _dropped, _cut = select_passages(cands, first)
        lines = ["%s | %s | %s" % (name(edge_list[e][0]), kg.edges[edge_list[e]].get("relation", ""), name(edge_list[e][1])) for e in idx]
        return [list(edge_list[e]) for e in idx], [list(p) for p in chosen], lines
    return dict(regs=regs, g=g, h=hubs.hub_charge(g.A, H), N=hubs.build_N(g, st)[0], pos={nid: i for i, nid in enumerate(g.node_ids)},
                text=text, R=R, by_title=by_title, region_ctx=region_ctx, mains=T.main_questions(), data=data, sources=sources)


def single_jobs(ctx):
    """(design, region, key, focus) of (b) (one per sub-group with triples, focus = its anchor) and
    (c) (one per region entity with a passage of its own)."""
    from qcover.io.graph import internal_weight
    g, h, N, pos, R = ctx["g"], ctx["h"], ctx["N"], ctx["pos"], ctx["R"]
    jobs = []
    for r in ctx["regs"]:
        verts = np.sort(np.asarray([pos[n] for n in R[r]["entity_node_ids"]], dtype=np.int64))
        groups, _cap = sub_partition(g.A, verts, best_b(), h)
        k = 0
        for grp in groups:
            if internal_weight(g.A, grp) + float(h[grp].sum()) <= 0:
                continue
            anc, _tied = group_anchor(g.A, grp, h, N)
            if anc is not None:
                jobs.append(("b", r, "g%d" % k, g.names[anc]))
            k += 1
        for e in R[r]["entities"]:
            if e.strip().lower() in ctx["by_title"]:
                jobs.append(("c", r, "e:" + e, e))
    return jobs


SINGLE_TAG = {"single-v1": "", "single-v2": "2"}       # design suffix of each prompt version


def single_questions(ctx, jobs, version, client, model, extra):
    """Generate (b) / (c) with prompt `version`. single-v2 also lists the triples the KG has at the focus
    entity and requires the question to name the focus (OQ-1 mention). -> generation records."""
    from qcover.generate.checks import question_mentions_anchor
    from qcover.generate.llm import chat_request
    from qcover.generate.prompts import load_prompt
    from qcover.refine.check import evidence_ok, norm_text
    s = config.default()["generate"]
    p = load_prompt(version)
    text, by_title = ctx["text"], ctx["by_title"]
    v2 = version != "single-v1"

    def gen(job):
        d, r, key, focus = job
        tid = by_title.get(focus.strip().lower())
        edges, passages, lines = ctx["region_ctx"](r, [focus])
        if tid is None:                                  # no own passage: the first passage of the region context
            tid = passages[0][0] if passages else None
        if tid is None:
            return dict(design=d, region=r, key=key, focus=focus, status="no_passage", version=version)
        focus_text = text[tid]
        others = [x for t, x in passages if t != tid]
        fmt = dict(FOCUS=focus, FOCUS_PASSAGE=focus_text, TRIPLES="\n".join(lines) or "(none)", PASSAGES="\n\n".join(others) or "(none)")
        if v2:
            f = norm_text(focus)
            known = [x for x in lines if f and any(norm_text(part) == f for part in (x.split(" | ")[0], x.split(" | ")[-1]))]
            fmt["KNOWN"] = "\n".join(known) or "(none)"
        body = chat_request(model, [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"].format(**fmt)}],
                            0.0, int(s["max_new_tokens"]), extra_body=extra or None)
        parse = A._json_parser({"question": "str", "answer": "str", "evidence": "str"})
        fail = "check_failed"
        for draw in range(int(s["parse_retries"]) + 1):
            res = client.complete(body, {"phase": version, "key": "%s|%s" % (r, key)}, draw=draw, parse=parse)
            if res["status"] != "ok":
                return dict(design=d, region=r, key=key, focus=focus, status=res["status"], version=version)
            q = res.get("parsed") if res.get("parse_status") == "ok" else None
            if not (q and q["question"].strip() and q["answer"].strip() and evidence_ok(q["evidence"], norm_text(focus_text))
                    and norm_text(q["answer"]) in norm_text(q["evidence"])):
                fail = "check_failed"
                continue
            if v2 and question_mentions_anchor(focus, q["question"], fuzz_min=s["anchor_fuzz_min"])["status"] == "missing":
                fail = "focus_not_named"
                continue
            return dict(design=d, region=r, key=key, focus=focus, status="ok", draw=draw, version=version, question=q["question"].strip(),
                        answer=q["answer"].strip(), evidence=q["evidence"], focus_passage=tid, original_chunk=[focus_text] + others,
                        edges=edges, passages=[[tid, focus_text]] + [[t, x] for t, x in passages if t != tid])
        return dict(design=d, region=r, key=key, focus=focus, status=fail, version=version)
    return A._pool(gen, jobs, workers=8)


def _write_single(recs, version):
    tag = SINGLE_TAG[version]
    for d in ("b", "c"):
        TF._write_jsonl(S1 / ("questions_%s%s.jsonl" % (d, tag)), [
            dict(qid="tl-%s%s-r%d-%s" % (d, tag, x["region"], x["key"]), region=x["region"], focus=x["focus"], question=x["question"],
                 answer=x["answer"], original_chunk=x["original_chunk"], edges=x["edges"], passages=x["passages"])
            for x in recs if x["design"] == d and x["status"] == "ok"])


def inputs():
    """questions_<design>.jsonl: qid, region, focus, question, answer, original_chunk (passage texts),
    edges / passages for the check method. (a) existing text_all; (a') text-v1 with DeepSeek;
    (b) / (c) single-v1 with DeepSeek (generations.jsonl)."""
    S1.mkdir(parents=True, exist_ok=True)
    if all((S1 / ("questions_%s.jsonl" % d)).exists() for d in ("a", "a2", "b", "c")):
        return
    ctx = _context()
    tq = {q["region"]: q for q in _jsonl(TF.RUN / "queries_text_all.jsonl")}
    out_a = []
    for r in ctx["regs"]:
        if r in tq:
            edges, passages, _l = ctx["region_ctx"](r, [ctx["mains"][r]["anchors"][0]])
            out_a.append(dict(qid=tq[r]["qid"], region=r, focus=None, question=tq[r]["query"], answer=tq[r]["answer"],
                              original_chunk=tq[r]["original_chunk"], edges=edges, passages=passages))
    # DeepSeek V4.1 Flash for every generated design ; no
    # qwen "/no_think" suffix, temperature 0
    client, model, extra, att = TG.judge_client(S1 / "gen")
    recs = single_questions(ctx, single_jobs(ctx), "single-v1", client, model, extra)
    out_a2 = text_v1_deepseek(ctx["regs"], ctx["region_ctx"], client, model, extra)
    att.close()
    TF._write_jsonl(S1 / "generations.jsonl", recs)
    _write_single(recs, "single-v1")
    TF._write_jsonl(S1 / "questions_a.jsonl", out_a)
    TF._write_jsonl(S1 / "questions_a2.jsonl", out_a2)


def inputs_v2():
    """(b) / (c) again with single-v2 (generations_v2.jsonl, questions_b2 / questions_c2)."""
    if all((S1 / ("questions_%s2.jsonl" % d)).exists() for d in ("b", "c")):
        return
    ctx = _context()
    client, model, extra, att = TG.judge_client(S1 / "gen")
    recs = single_questions(ctx, single_jobs(ctx), "single-v2", client, model, extra)
    att.close()
    TF._write_jsonl(S1 / "generations_v2.jsonl", recs)
    _write_single(recs, "single-v2")


def focus_sets(ctx):
    """{set: [(region, key, focus)]}: b5 / b10 = the anchors of the sub-groups with triples at that b,
    c = the region entities with a passage of their own."""
    from qcover.io.graph import internal_weight
    g, h, N, pos, R = ctx["g"], ctx["h"], ctx["N"], ctx["pos"], ctx["R"]
    out = {"b5": [], "b10": [], "c": []}
    for r in ctx["regs"]:
        verts = np.sort(np.asarray([pos[n] for n in R[r]["entity_node_ids"]], dtype=np.int64))
        for b in (5, 10):
            groups, _cap = sub_partition(g.A, verts, b, h)
            k = 0
            for grp in groups:
                if internal_weight(g.A, grp) + float(h[grp].sum()) <= 0:
                    continue
                anc, _tied = group_anchor(g.A, grp, h, N)
                if anc is not None:
                    out["b%d" % b].append((r, "g%d" % k, g.names[anc]))
                k += 1
        for e in R[r]["entities"]:
            if e.strip().lower() in ctx["by_title"]:
                out["c"].append((r, "e:" + e, e))
    return out


def v3_parse(raw):
    import json_repair
    if raw is None or not str(raw).strip():
        return "empty", None, None
    try:
        d = json_repair.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return "parse_error", None, str(exc)
    qs = d.get("questions") if isinstance(d, dict) else d
    if not isinstance(qs, list):
        return "parse_error", None, "no questions list"
    return "ok", [q for q in qs if isinstance(q, dict)], None


def v3_valid(qs, focus, focus_text, norm_text, evidence_ok, mentions, joined, fuzz_min):
    """The generated questions that pass, in order: evidence in the focus passage, answer in the evidence,
    the focus named (OQ-1), not joined, an answer not already taken. -> (kept, reasons of the rest)."""
    kept, why, seen = [], Counter(), set()
    for q in qs:
        qq, aa, ev = (str(q.get(k) or "").strip() for k in ("question", "answer", "evidence"))
        if not (qq and aa and evidence_ok(ev, norm_text(focus_text)) and norm_text(aa) in norm_text(ev)):
            why["evidence_or_answer"] += 1
        elif mentions(focus, qq, fuzz_min=fuzz_min)["status"] == "missing":
            why["focus_not_named"] += 1
        elif not joined(qq, aa)["check_not_joined"]:
            why["joined"] += 1
        elif norm_text(aa) in seen:
            why["duplicate_answer"] += 1
        else:
            seen.add(norm_text(aa))
            kept.append(dict(question=qq, answer=aa, evidence=ev))
    return kept, why


def v3_generator(ctx, client, model, extra):
    """gen((region, focus[, focus passage id])) -> single-v3 generation record: one call asking max(V3_K)
    questions, the passing ones in order. Without a passage id the focus passage is the one titled
    by the focus (else the first of the region context). A call with no passing question is asked
    again (draw + 1, at most generate.parse_retries times)."""
    from qcover.generate.checks import joined_question, question_mentions_anchor
    from qcover.generate.llm import chat_request
    from qcover.generate.prompts import load_prompt
    from qcover.refine.check import evidence_ok, norm_text
    s = config.default()["generate"]
    p = load_prompt("single-v3")
    text, by_title = ctx["text"], ctx["by_title"]

    def gen(job):
        r, focus = job[0], job[1]
        tid = job[2] if len(job) > 2 else by_title.get(focus.strip().lower())
        edges, passages, _lines = ctx["region_ctx"](r, [focus])
        if tid is None:
            tid = passages[0][0] if passages else None
        if tid is None:
            return dict(region=r, focus=focus, status="no_passage", questions=[])
        focus_text = text[tid]
        others = [x for t, x in passages if t != tid]
        user = p["user"].format(FOCUS=focus, FOCUS_PASSAGE=focus_text, PASSAGES="\n\n".join(others) or "(none)", K=max(V3_K))
        body = chat_request(model, [{"role": "system", "content": p["system"]}, {"role": "user", "content": user}],
                            0.0, int(s["max_new_tokens"]), extra_body=extra or None)
        why = Counter()
        for draw in range(int(s["parse_retries"]) + 1):
            res = client.complete(body, {"phase": "single-v3", "key": "%s|%s" % (r, focus)}, draw=draw, parse=v3_parse)
            if res["status"] != "ok":
                return dict(region=r, focus=focus, status=res["status"], questions=[])
            if res.get("parse_status") != "ok":
                why["parse"] += 1
                continue
            kept, why2 = v3_valid(res["parsed"], focus, focus_text, norm_text, evidence_ok, question_mentions_anchor, joined_question,
                                  s["anchor_fuzz_min"])
            why.update(why2)
            if kept:
                return dict(region=r, focus=focus, status="ok", draw=draw, generated=len(res["parsed"]), questions=kept,
                            rejected=dict(why2), focus_passage=tid, original_chunk=[focus_text] + others, edges=edges,
                            passages=[[tid, focus_text]] + [[t, x] for t, x in passages if t != tid])
        return dict(region=r, focus=focus, status="no_valid_question", questions=[], rejected=dict(why))
    return gen


def inputs_v3():
    """single-v3: one call per (region, focus) asking max(V3_K) questions; the first k that pass make
    questions_<set>v3k<k>.jsonl."""
    if all((S1 / ("questions_%sv3k%d.jsonl" % (st, k))).exists() for st in V3_SETS for k in V3_K):
        return
    ctx = _context()
    sets = focus_sets(ctx)
    uniq = sorted({(r, f) for v in sets.values() for r, _k, f in v})
    client, model, extra, att = TG.judge_client(S1 / "gen")
    recs = A._pool(v3_generator(ctx, client, model, extra), uniq, workers=8)
    att.close()
    TF._write_jsonl(S1 / "generations_v3.jsonl", recs)
    by = {(x["region"], x["focus"]): x for x in recs}
    for st, foci in sets.items():
        for k in V3_K:
            rows = []
            for r, key, focus in foci:
                x = by[(r, focus)]
                for j, q in enumerate(x["questions"][:k]):
                    rows.append(dict(qid="tl-%sv3-r%d-%s-q%d" % (st, r, key, j), region=r, focus=focus, question=q["question"],
                                     answer=q["answer"], evidence=q["evidence"], original_chunk=x["original_chunk"], edges=x["edges"],
                                     passages=x["passages"]))
            TF._write_jsonl(S1 / ("questions_%sv3k%d.jsonl" % (st, k)), rows)


def cover_numbers(qs, dev, oracle_items):
    """(facts with a focused / naming question, with an answer match, with both, answer matches by category)."""
    from qcover.generate.checks import norm, question_mentions_anchor
    fuzz = config.default()["generate"]["anchor_fuzz_min"]
    fit = lambda x, y: bool(x) and bool(y) and (x in y or y in x)  # noqa: E731
    by_region = {}
    for q in qs:
        by_region.setdefault(q["region"], []).append(q)
    foc = ans = both = 0
    by_cat = Counter()
    for f in dev:
        ent = f["gap"]["entity"]
        cand = by_region.get(f["region"], [])
        fq = {id(q) for q in cand if fit(norm(q.get("focus") or ""), norm(ent))
              or question_mentions_anchor(ent, q["question"], fuzz_min=fuzz)["status"] != "missing"}
        aq = {id(q) for q in cand if any(answers_match(q["answer"], a, norm) for a in fact_answers(f, oracle_items, norm))}
        foc += bool(fq)
        ans += bool(aq)
        both += bool(fq & aq)
        by_cat[f["gap"]["category"]] += bool(aq)
    return foc, ans, both, by_cat


def coverage_v3():
    """Question count and answer-match share of the dev missing facts for every focus set and k; the curve."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _regs, dev = pilot()
    oracle_items = {it["qid"]: it for it in _jsonl(OQ.OUT / "items.jsonl")}
    recs = _jsonl(S1 / "generations_v3.jsonl")
    st_c = Counter(x["status"] for x in recs)
    rej = Counter()
    for x in recs:
        rej.update(x.get("rejected") or {})
    n_q = Counter(len(x["questions"]) for x in recs)
    cats = Counter(f["gap"]["category"] for f in dev)
    n = len(dev)
    L = ["# 两层划分：single-v3（中立版）的题数与缺失事实覆盖（离线统计）", "", "代码：`experiments/two_level.py inputs_v3 / coverage_v3`。只列数字，不作结论。", "",
         "single-v3：不给 KG 三元组，不要求问缺的或错的；每个焦点一次调用要 %d 道题（单跳、一题一个事实、答案是焦点段落一句中的片段、点名焦点、"
         "答案互不重复），按顺序取通过校验（依据句逐字在焦点段落、答案在依据句、OQ-1 点名焦点、非拼接、答案不重复）的前 k 道；"
         "一题都不过的焦点重采样至多 2 次。DeepSeek V4.1 Flash，temperature 0。" % max(V3_K), "",
         "调用（按 (大组, 焦点) 去重，三个焦点集合共用）：%d 个焦点；通过 %d / 无合格题 %d / 其他 %d。每个焦点通过的题数分布：%s。"
         "被拒的题：%s。" % (len(recs), st_c["ok"], st_c["no_valid_question"],
                         sum(v for k_, v in st_c.items() if k_ not in ("ok", "no_valid_question")),
                         "，".join("%d 道 %d 个" % kv for kv in sorted(n_q.items())), "，".join("%s %d" % kv for kv in rej.most_common())), "",
         "覆盖口径同 coverage.md：试点 %d 个大组中 dev 题的可恢复缺失事实 %d 个，只看同一大组内的题。" % (len(_regs), n), "",
         "| 焦点集合 | k | 题数 | 有题以该实体为焦点或点名 | 有题答案匹配 | 焦点且答案匹配 | A 类 | B 类 | C 类 | 平均每题命中 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    curve = {}
    for st, lab in V3_SETS.items():
        for k in V3_K:
            qs = _jsonl(S1 / ("questions_%sv3k%d.jsonl" % (st, k)))
            foc, ans, both, by_cat = cover_numbers(qs, dev, oracle_items)
            curve.setdefault(st, []).append((len(qs), 100 * ans / n, k))
            L.append("| %s | %d | %d | %d（%.0f%%） | %d（%.0f%%） | %d（%.0f%%） | %s | %.3f |" % (
                lab, k, len(qs), foc, 100 * foc / n, ans, 100 * ans / n, both, 100 * both / n,
                " | ".join("%d / %d" % (by_cat[c], cats[c]) for c in ("A", "B", "C")), ans / max(len(qs), 1)))
    L.append("")
    ref = {}
    for d in ("b2", "c2"):
        qs = _jsonl(S1 / ("questions_%s.jsonl" % d))
        _f, ans, _b, _c = cover_numbers(qs, dev, oracle_items)
        ref[d] = (len(qs), 100 * ans / n)
    L += ["对照（single-v2，挑缺失事实，不进入方法）：(b) b = 5 %d 题、答案匹配 %.0f%%；(c) %d 题、答案匹配 %.0f%%。" % (
        ref["b2"][0], ref["b2"][1], ref["c2"][0], ref["c2"][1]), ""]
    # reference palette categorical slots 1-3 (light surface), distinct markers as the second encoding
    colors = {"b5": "#2a78d6", "b10": "#eb6834", "c": "#1baf7a"}
    markers = {"b5": "o", "b10": "s", "c": "^"}
    names = {"b5": "sub-group anchors, b = 5", "b10": "sub-group anchors, b = 10", "c": "entities with a passage"}
    ink, muted, surface = "#1f1f1e", "#6b6a63", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150, facecolor=surface)
    ax.set_facecolor(surface)
    for st, pts in curve.items():
        xs, ys, ks = zip(*pts)
        ax.plot(xs, ys, marker=markers[st], markersize=6, linewidth=2, color=colors[st], label=names[st],
                markeredgecolor=surface, markeredgewidth=1.5)
        x, y, _k = pts[-1]
        ax.annotate(names[st], (x, y), textcoords="offset points", xytext=(6, 0), fontsize=7.5, color=ink, va="center")
        for x, y, k in pts:
            ax.annotate("k=%d" % k, (x, y), textcoords="offset points", xytext=(0, 7), fontsize=7, color=muted, ha="center")
    for d, (x, y) in ref.items():
        ax.scatter([x], [y], marker="x", color=muted, zorder=3, s=28)
        ax.annotate("single-v2 (%s)" % ("b = 5" if d == "b2" else "entities"), (x, y), textcoords="offset points", xytext=(5, -10),
                    fontsize=7, color=muted)
    ax.set_xlabel("questions", color=ink)
    ax.set_ylabel("dev missing facts with an answer-matching question (%)", color=ink, fontsize=8.5)
    ax.set_title("single-v3: questions vs. hit rate (%d dev facts, %d regions)" % (n, len(_regs)), fontsize=10, color=ink)
    ax.grid(True, color="#e6e5df", linewidth=0.6)
    ax.tick_params(colors=muted, labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c9c8c0")
    ax.margins(x=0.25)
    ax.legend(frameon=False, fontsize=8, labelcolor=ink, loc="lower right")
    fig.tight_layout()
    REP.mkdir(parents=True, exist_ok=True)
    fig.savefig(REP / "v3_curve.png")
    from qcover.refine.rag_eval import attempt_totals
    pin, pout = TG._price("QCOVER_JUDGE")
    t = attempt_totals(S1 / "gen" / "attempts.jsonl")
    L += ["曲线：`reports/two_level/v3_curve.png`（横轴题数，纵轴答案匹配的缺失事实比例；每条线 k = 1, 2, 3；灰色叉为 single-v2 对照）。", "",
          "费用：DeepSeek 出题累计（含先前的 single-v1、text-v1、single-v2）%d 次调用（来自缓存 %d），$%.4f。" % (
              t["calls"], t["cached"], (t["prompt_tokens"] * pin + t["completion_tokens"] * pout) / 1e6), ""]
    (REP / "coverage_v3.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def text_v1_deepseek(regs, region_ctx, client, model, extra):
    """(a'): text-v1 on the pilot regions with the DeepSeek client, the text_full rounds (samples 0, 1, 2
    for the regions whose question fails a premise check); generate_text_one without the qwen user suffix."""
    import copy
    from qcover.generate import text_grounded as T
    orig = T.config.default

    def no_suffix():
        d = copy.deepcopy(orig())
        d["generate"]["user_suffix"] = ""
        return d
    T.config.default = no_suffix                       # this process only: generate_text_one reads the suffix from it
    try:
        jobs = {j["meta"]["region"]: j for j in TG.region_jobs(regs)}
        pending, final, rounds = list(jobs), {}, []
        for smp in GEN_SAMPLES:
            recs = A._pool(lambda r: dict(T.generate_text_one(client, jobs[r], model, extra, sample_idx=smp), sample_idx=smp,
                                          region=r), pending, workers=8)
            ok = [x for x in recs if x["status"] == "ok" and x.get("all_checks_pass_text")]
            final.update({x["region"]: x for x in ok})
            pending = [x["region"] for x in recs if x["region"] not in final]
            rounds.append(dict(sample_idx=smp, asked=len(recs), passed=len(ok), failing=len(pending)))
            TF._write_jsonl(S1 / ("a2_generations_s%d.jsonl" % smp), recs)
    finally:
        T.config.default = orig
    (S1 / "a2_rounds.json").write_text(json.dumps(rounds, indent=1), encoding="utf-8")
    out = []
    for r in regs:
        if r in final:
            x = final[r]
            edges, passages, _l = region_ctx(r, [jobs[r]["anchor"]])
            out.append(dict(qid="tl-a2-r%d" % r, region=r, focus=jobs[r]["anchor"], question=x["question"], answer=x["answer"],
                            evidence=x.get("evidence"), original_chunk=[t for _f, t in jobs[r]["passages"]], edges=edges,
                            passages=passages))
    return out


N_SAMPLE_REVIEW = 20


def answer_in_kg(q, kg, norm):
    """The answer is already an endpoint of a region triple at the focus entity (normalised containment)."""
    a, f = norm(q["answer"]), norm(q.get("focus") or "")
    fit = lambda x, y: bool(x) and bool(y) and (x in y or y in x)  # noqa: E731
    for u, v in q["edges"]:
        if u in kg and v in kg:
            s, o = norm(kg.nodes[u].get("id", u)), norm(kg.nodes[v].get("id", v))
            if (fit(f, s) and fit(a, o)) or (fit(f, o) and fit(a, s)):
                return True
    return False


def samples():
    """Quality numbers of every design and 20 questions each for review (reports/two_level/samples_*.csv):
    (a) qwen and (a') DeepSeek on the same 20 regions side by side; (b), (c) 20 each. Seed 2026."""
    import pandas as pd
    from qcover.generate import text_grounded as T
    from qcover.generate.checks import joined_question, norm
    from qcover.io import data as qdata
    from qcover.refine.rag_eval import attempt_totals
    from review_sheet import write_blank_sheet
    kg = qdata.load_retrieval_data("2wiki")["KG"]
    mains = T.main_questions()
    qs = {d: _jsonl(S1 / ("questions_%s.jsonl" % d)) for d in DESIGNS}
    for q in qs["a"]:
        q["focus"] = mains[q["region"]]["anchors"][0]
    gens = _jsonl(S1 / "generations.jsonl")
    gc = Counter((x["design"], x["status"]) for x in gens)
    rounds = json.loads((S1 / "a2_rounds.json").read_text(encoding="utf-8"))
    regs, _dev = pilot()
    L = ["# 两层划分：第 1 步出题样例", "", "代码：`experiments/two_level.py samples`。只列数字，不作结论。", "",
         "试点 %d 个大组。(a) 为现有 text_all 题（qwen3.6-27b，text-v1）；(a') 为同一批大组用 DeepSeek V4.1 Flash 与 text-v1 重新出题（同样的前提校验，"
         "不过者用 sample 1、2 重采样）；(b)(c) 为 DeepSeek V4.1 Flash 与 single-v1。DeepSeek 出题 temperature 0，不加 qwen 的 /no_think 后缀。" % len(regs), "",
         "(a') 各轮：%s。(b) 通过 %d / 依据句或答案校验不过 %d / 其他 %d；(c) 通过 %d / 依据句或答案校验不过 %d / 其他 %d。" % (
             "；".join("sample %(sample_idx)d 问 %(asked)d 过 %(passed)d 剩 %(failing)d" % r for r in rounds),
             gc[("b", "ok")], gc[("b", "check_failed")], sum(v for (d, s), v in gc.items() if d == "b" and s not in ("ok", "check_failed")),
             gc[("c", "ok")], gc[("c", "check_failed")], sum(v for (d, s), v in gc.items() if d == "c" and s not in ("ok", "check_failed"))), "",
         "| 设计 | 题数 | 问题平均词数 | 答案平均词数 | 拼接题（joined） | 答案已是焦点实体在 KG 中的三元组端点 |", "|---|---|---|---|---|---|"]
    for d in DESIGNS:
        rs = qs[d]
        if not rs:
            continue
        L.append("| %s | %d | %.1f | %.1f | %d（%.0f%%） | %d（%.0f%%） |" % (
            DESIGN_LABEL[d], len(rs), np.mean([len(q["question"].split()) for q in rs]), np.mean([len(q["answer"].split()) for q in rs]),
            sum(1 for q in rs if not joined_question(q["question"], q["answer"])["check_not_joined"]), 100 * np.mean([not joined_question(q["question"], q["answer"])["check_not_joined"] for q in rs]),
            sum(1 for q in rs if answer_in_kg(q, kg, norm)), 100 * np.mean([answer_in_kg(q, kg, norm) for q in rs])))
    rng = np.random.default_rng(config.seed())
    labels = ["问题是否通顺", "是否单一事实", "答案是否被原文支持", "是否问到 KG 缺的事实", "备注"]
    both = sorted({q["region"] for q in qs["a"]} & {q["region"] for q in qs["a2"]})
    pick = sorted(rng.choice(len(both), size=min(N_SAMPLE_REVIEW, len(both)), replace=False)) if both else []
    a_by, a2_by = {q["region"]: q for q in qs["a"]}, {q["region"]: q for q in qs["a2"]}
    rows = []
    for i in pick:
        r = both[i]
        x, y = a_by[r], a2_by[r]
        rows.append({"编号": len(rows) + 1, "区域": r, "锚点": x["focus"], "(a) qwen 问题": x["question"], "(a) qwen 答案": x["answer"],
                     "(a') DeepSeek 问题": y["question"], "(a') DeepSeek 答案": y["answer"],
                     "(a) 答案已在 KG": answer_in_kg(x, kg, norm), "(a') 答案已在 KG": answer_in_kg(y, kg, norm),
                     "出题段落": "\n\n".join(y["original_chunk"]), **{"(a) " + c: "" for c in labels}, **{"(a') " + c: "" for c in labels}})
    REP.mkdir(parents=True, exist_ok=True)
    write_blank_sheet(pd.DataFrame(rows), REP / "samples_a_vs_a2.csv", ["(a) " + c for c in labels] + ["(a') " + c for c in labels])
    for d in ("b", "c"):
        rs = qs[d]
        pk = sorted(rng.choice(len(rs), size=min(N_SAMPLE_REVIEW, len(rs)), replace=False)) if rs else []
        sheet = [{"编号": k + 1, "区域": rs[i]["region"], "焦点实体": rs[i]["focus"], "问题": rs[i]["question"], "答案": rs[i]["answer"],
                  "答案已在 KG": answer_in_kg(rs[i], kg, norm), "焦点段落": rs[i]["original_chunk"][0],
                  "大组其他段落": "\n\n".join(rs[i]["original_chunk"][1:]), **{c: "" for c in labels}} for k, i in enumerate(pk)]
        write_blank_sheet(pd.DataFrame(sheet), REP / ("samples_%s.csv" % d), labels)
    pin, pout = TG._price("QCOVER_JUDGE")
    t = attempt_totals(S1 / "gen" / "attempts.jsonl")
    L += ["", "样例（各 %d 道，种子 %d，标注列留空）：`reports/two_level/samples_a_vs_a2.csv`（同一批区域上 (a) 与 (a') 并排）、"
          "`samples_b.csv`、`samples_c.csv`。" % (N_SAMPLE_REVIEW, config.seed()), "",
          "费用：DeepSeek 出题 %d 次调用（来自缓存 %d），$%.4f。" % (t["calls"], t["cached"], (t["prompt_tokens"] * pin + t["completion_tokens"] * pout) / 1e6), ""]
    (REP / "samples.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


COVER_DESIGNS = ("a", "a2", "b", "b2", "c", "c2")
COVER_LABEL = {"a": "(a) qwen text-v1", "a2": "(a') DeepSeek text-v1", "b": "(b) single-v1", "b2": "(b) single-v2",
               "c": "(c) single-v1", "c2": "(c) single-v2"}
MIN_MATCH = 3                 # characters of the shorter string for an answer containment match


def fact_answers(f, oracle_items, norm):
    """The missing fact's answer: the end of gap-v1's missing_fact that is not the entity; plus the
    ideal question's answer where oracle_query wrote one."""
    fit = lambda x, y: bool(x) and bool(y) and (x in y or y in x)  # noqa: E731
    s, _r, o = f["gap"]["missing_fact"]
    e = norm(f["gap"]["entity"])
    out = {o} if fit(e, norm(s)) or not fit(e, norm(o)) else {s}
    it = oracle_items.get(f["qid"])
    if it and it.get("oracle"):
        out.add(it["oracle"]["answer"])
    return out


def answers_match(a, b, norm, min_len=MIN_MATCH):
    a, b = norm(a), norm(b)
    short, long_ = sorted((a, b), key=len)
    return len(short) >= min_len and short in long_


def coverage():
    """Offline: how the pilot's dev missing facts are covered by each design's questions (same region only)."""
    from qcover.generate import text_grounded as T
    from qcover.generate.checks import norm, question_mentions_anchor
    s = config.default()["generate"]
    _regs, dev = pilot()
    mains = T.main_questions()
    oracle_items = {it["qid"]: it for it in _jsonl(OQ.OUT / "items.jsonl")}
    qs = {d: _jsonl(S1 / ("questions_%s.jsonl" % d)) for d in COVER_DESIGNS}
    for q in qs["a"]:
        q["focus"] = mains[q["region"]]["anchors"][0]
    fit = lambda x, y: bool(x) and bool(y) and (x in y or y in x)  # noqa: E731
    gv2 = Counter((x["design"], x["status"]) for x in _jsonl(S1 / "generations_v2.jsonl"))
    L = ["# 两层划分：缺失事实覆盖（离线，无新调用）", "", "代码：`experiments/two_level.py coverage`。只列数字，不作结论。", "",
         "对象：试点 %d 个大组中 dev 题的可恢复缺失事实（gap-v1 标注的实体与缺失事实）。只看同一大组内的题。"
         "焦点 / 点名 = 题的焦点实体与该实体名归一化后互相包含，或题目按 OQ-1 点名该实体；答案匹配 = 题的答案与缺失事实的答案"
         "（missing_fact 中实体以外的一端；oracle_query 写过理想题的另加其答案）归一化后互相包含（较短者 ≥ %d 字符）。" % (len(pilot()[0]), MIN_MATCH), "",
         "single-v2 = single-v1 加两点：prompt 列出 KG 中焦点实体已有的三元组并要求问其中没有（或写错）的事实；题目须点名焦点（OQ-1），"
         "不合格重采样至多 2 次。single-v2 出题：(b) 通过 %d / 依据句或答案不过 %d / 未点名焦点 %d；(c) 通过 %d / 依据句或答案不过 %d / 未点名焦点 %d。" % (
             gv2[("b", "ok")], gv2[("b", "check_failed")], gv2[("b", "focus_not_named")],
             gv2[("c", "ok")], gv2[("c", "check_failed")], gv2[("c", "focus_not_named")]), "",
         "| 设计 | 题数 | 缺失事实 | 有题以该实体为焦点或点名 | 有题答案匹配 | 焦点且答案匹配 | A 类答案匹配 | B 类答案匹配 | C 类答案匹配 | 平均每题命中的缺失事实 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    cats = Counter(f["gap"]["category"] for f in dev)
    for d in COVER_DESIGNS:
        rs = qs[d]
        by_region = {}
        for q in rs:
            by_region.setdefault(q["region"], []).append(q)
        foc = ans = both = 0
        by_cat = Counter()
        for f in dev:
            ent = f["gap"]["entity"]
            cand = by_region.get(f["region"], [])
            fq = [q for q in cand if fit(norm(q.get("focus") or ""), norm(ent))
                  or question_mentions_anchor(ent, q["question"], fuzz_min=s["anchor_fuzz_min"])["status"] != "missing"]
            aq = [q for q in cand if any(answers_match(q["answer"], a, norm) for a in fact_answers(f, oracle_items, norm))]
            foc += bool(fq)
            ans += bool(aq)
            both += bool(set(map(id, fq)) & set(map(id, aq)))
            by_cat[f["gap"]["category"]] += bool(aq)
        n = len(dev)
        L.append("| %s | %d | %d | %d（%.0f%%） | %d（%.0f%%） | %d（%.0f%%） | %s | %.3f |" % (
            COVER_LABEL[d], len(rs), n, foc, 100 * foc / n, ans, 100 * ans / n, both, 100 * both / n,
            " | ".join("%d / %d" % (by_cat[c], cats[c]) for c in ("A", "B", "C")), ans / max(len(rs), 1)))
    # step 0, for these facts
    d0 = json.loads((OUT / "step0.json").read_text(encoding="utf-8"))
    pq = {f["qid"] for f in dev}
    rows = [r for r in d0["dev"] if r["qid"] in pq]
    L += ["", "第 0 步补报（这 %d 个缺失事实所在实体是所在小组锚点的比例；k = 1、r = 0 规则）：" % len(rows), "",
          "| b | 是小组锚点 | 并列最佳 |", "|---|---|---|"]
    for b in (B_REGION,) + B_SMALL:
        xs = [r["b%d" % b] for r in rows if r["b%d" % b]]
        L.append("| %d%s | %d / %d（%.1f%%） | %d（%.1f%%） |" % (b, "（区域本身）" if b == B_REGION else "", sum(x["anchor"] for x in xs), len(rows),
                                                          100 * sum(x["anchor"] for x in xs) / max(len(rows), 1), sum(x["tied"] for x in xs),
                                                          100 * sum(x["tied"] for x in xs) / max(len(rows), 1)))
    from qcover.refine.rag_eval import attempt_totals
    pin, pout = TG._price("QCOVER_JUDGE")
    t = attempt_totals(S1 / "gen" / "attempts.jsonl")
    L += ["", "费用：本统计无调用；DeepSeek 出题累计（single-v1、text-v1、single-v2）%d 次调用（来自缓存 %d），$%.4f。" % (
        t["calls"], t["cached"], (t["prompt_tokens"] * pin + t["completion_tokens"] * pout) / 1e6), ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "coverage.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def relation_judge(out_dir):
    """is_wrong for single_edge (rule old_fact): edit-v1 on "Insert the fact: (s, old, o)", replace unless correct."""
    from qcover.refine import edit_judge as E
    client, model, extra, att = TG.judge_client(out_dir)
    log = open(out_dir / "relation_verdicts.jsonl", "a", encoding="utf-8")

    def is_wrong(question, triple, chunk):
        v = E.judge_edit(client, model, extra, dict(key="rel|%s|%s|%s" % tuple(triple), question=question,
                                                    edit="Insert the fact: (%s, %s, %s)" % tuple(triple), passages=chunk))
        log.write(json.dumps(dict(triple=list(triple), verdict=v["verdict"], reason=v["reason"]), ensure_ascii=False) + "\n")
        log.flush()
        return v["verdict"] != "correct"
    return is_wrong


def refine_one(d, m, step=1):
    """One design x method from its own copy of the original KG, the questions in their file order (cumulative). A rerun
    resumes from the newest checkpoint. method deeprefine: DeepRefine's own actions (insert_edge, a no-op on a pair that has
    an edge; delete_edge; replace_node). Its runs before 2026-12-13 dropped delete_edge / replace_node and rewrote the
    relation of an existing pair (reports/edit_quality/deeprefine_noop.md), as the other methods here still do."""
    import refine_downstream as D
    from qcover.refine import runner as RR
    from qcover.refine import single_edge as SEB
    from qcover.refine.check import CheckRun
    from qcover.retrievers.encoders import cached_sentence_encoder
    S = S1 if step == 1 else S2
    name = run_name(d, m)
    rdir = S / "runs" / name
    if (rdir / "summary.json").exists():
        return
    rdir.mkdir(parents=True, exist_ok=True)
    is_wrong = relation_judge(rdir)
    RR.build_deeprefine = lambda data, enc, llm, settings: SEB.build(data, enc, llm, settings, is_wrong, insert_only=m != "deeprefine", rewrite_existing=m != "deeprefine",
                                                                              context_sources=m == "deeprefine")
    qs = _jsonl(S / ("questions_%s.jsonl" % d))
    settings = RR.refine_settings(checkpoint_every=100)
    notes = open(rdir / "relation_updates.jsonl", "a", encoding="utf-8")

    def note(run, i, qid):
        ups = getattr(run.dr, "relation_updates", [])
        drops = getattr(run.dr, "dropped_writes", [])
        n0, d0 = run.__dict__.get("_seen", (0, 0))
        notes.write(json.dumps(dict(index=i, qid=qid, relation_updates=ups[n0:], dropped=drops[d0:]), ensure_ascii=False) + "\n")
        notes.flush()
        run._seen = (len(ups), len(drops))
    if m == "deeprefine":
        class Run(RR.RefineRun):
            def refine_one(self, i):
                rec = super().refine_one(i)
                note(self, i, self.queries[i]["qid"])
                return rec
        att = open(rdir / "llm_attempts.jsonl", "a", encoding="utf-8")
        llm, model, extra = D.make_llm(att, 0, dict(run=name))
        run = Run(name, [dict(qid=q["qid"], query=q["question"], original_chunk=q["original_chunk"]) for q in qs],
                  root=S / "runs", settings=settings)
        run.start(cached_sentence_encoder(), llm, dataset=DATASET, run_info=dict(design=d, method=m))
    else:
        import check_mode as CMX

        class Run(CheckRun):
            def _apply(self, edit):                          # insert only: a delete is dropped, a replace keeps its insert
                if edit["op"] == "delete":
                    return [], False, "dropped (insert only)"
                if edit["op"] == "replace":
                    edit = dict(edit, op="insert")
                return super()._apply(edit)

            def _record(self, i, prop, lines, tmap, plines, reproposed):
                rec = super()._record(i, prop, lines, tmap, plines, reproposed)
                note(self, i, self.items[i]["key"])
                return rec
        client, model, extra, att = CMX.refine_client(rdir)
        items = [dict(key=q["qid"], question=q["question"], edges=[tuple(e) for e in q["edges"]],
                      passages=[tuple(p) for p in q["passages"]], meta=dict(region=q["region"])) for q in qs]
        run = Run(name, items, client, model, extra, root=S / "runs", settings=settings, workers=8)
        run.start(cached_sentence_encoder(), None, dataset=DATASET, run_info=dict(design=d, method=m))
    run.refine_all()
    from qcover.io import datasets
    run.finish(export=True, kg_name=datasets.spec(DATASET)["kg_name"])
    att.close()
    notes.close()


def eval_one(d, m):
    _regs, dev = pilot()
    name = run_name(d, m)
    out = S1 / "eval" / name
    if (out / "summary.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    (S1 / "dev_qids.txt").write_text("".join(f["qid"] + "\n" for f in dev), encoding="utf-8")
    cmd = [sys.executable, "-m", "qcover.refine.rag_eval", "--data", str(S1 / "runs" / name / "export"), "--out", str(out),
           "--qids", str(S1 / "dev_qids.txt"), "--reader-env", "QCOVER_PAPER_READER", "--retrievers", "TogV3Retriever",
           "--workers", "8"]
    import subprocess
    with open(out / "stdout.log", "a", encoding="utf-8") as fh:
        subprocess.run(cmd, cwd=REPO, env=OQ._env(), stdout=fh, stderr=subprocess.STDOUT, check=True)


def run_step1():
    import subprocess
    import time
    inputs()
    me = str(Path(__file__).resolve())
    jobs = [(d, m) for d in RUN_DESIGNS for m in RUN_METHODS]
    log = open(S1 / "run.log", "a", encoding="utf-8")
    t0 = time.time()
    for stage in ("refine_one", "eval_one"):
        pending, running = list(jobs), {}
        while pending or running:
            for j, p in list(running.items()):
                if p.poll() is not None:
                    log.write(json.dumps(dict(time=time.strftime("%H:%M:%S"), stage=stage, job=run_name(*j), rc=p.returncode,
                                              hours=round((time.time() - t0) / 3600, 2))) + "\n")
                    log.flush()
                    del running[j]
            while pending and len(running) < PARALLEL:
                j = pending.pop(0)
                running[j] = subprocess.Popen([sys.executable, me, stage, "--design", j[0], "--method", j[1]], cwd=REPO, env=OQ._env(),
                                              stdout=open(S1 / ("%s_%s.log" % (stage, run_name(*j))), "a", encoding="utf-8"),
                                              stderr=subprocess.STDOUT)
            time.sleep(15)
    judge1()
    report1()


# ---------------------------------------------------------------- step 1: judgements and report
def relation_notes(rdir):
    """relation_updates.jsonl, one note per query index (a resumed run notes the queries after its
    checkpoint again: the last note is kept)."""
    by = {}
    for n in _jsonl(rdir / "relation_updates.jsonl"):
        by[n["index"]] = n
    return [by[i] for i in sorted(by)]


def effective_writes(d, m, S=None):
    """(qid, description, passages, question) of every KG change: added inserts and relation updates."""
    S = S or S1
    rdir = S / "runs" / run_name(d, m)
    qs = {q["qid"]: q for q in _jsonl(S / ("questions_%s.jsonl" % d))}
    out = []
    for r in _jsonl(rdir / "queries.jsonl"):
        q = qs[r["qid"]]
        chunk = q["original_chunk"] if m == "deeprefine" else [t for _i, t in q["passages"]]
        for w in r["writes"]:
            if w["op"] == "insert_edge" and w.get("outcome") == "added":
                out.append((r["qid"], "Insert the fact: (%s, %s, %s)" % tuple(w["args"]), chunk, q["question"]))
    for n in relation_notes(rdir):
        q = qs[n["qid"]]
        chunk = q["original_chunk"] if m == "deeprefine" else [t for _i, t in q["passages"]]
        for u in n["relation_updates"]:
            if u["mode"] in ("replace", "merge"):
                out.append((n["qid"], "Insert the fact: (%s, %s, %s)" % (u["sub"], u["proposed"], u["obj"]), chunk, q["question"]))
    return out


def fact_hits(d, m, norm, S=None, dev=None):
    """{fact qid: [written triples matching the missing fact's endpoints]} from the run's KG changes
    (default: the pilot's dev facts)."""
    from qcover.refine import guard_eval as G
    dev = pilot()[1] if dev is None else dev
    ch = G.load_changes((S or S1) / "runs" / run_name(d, m))
    rows = [(c["head"], c["relation"], c["tail"]) for c in ch["added_edges"]] + \
           [(c["head"], c["after"], c["tail"]) for c in ch["relation_changed"]]
    fit = lambda x, y: bool(x) and bool(y) and (x in y or y in x)  # noqa: E731
    out = {}
    for f in dev:
        ms, _mr, mo = (norm(x) for x in f["gap"]["missing_fact"])
        out[f["qid"]] = [t for t in rows if (fit(ms, norm(t[0])) and fit(mo, norm(t[2]))) or (fit(ms, norm(t[2])) and fit(mo, norm(t[0])))]
    return out


def judge1():
    from qcover.generate.checks import norm
    from qcover.io import data as qdata
    from qcover.refine import edit_judge as E
    text = qdata.load_retrieval_data("2wiki")["text_dict"]
    client, model, extra, att = TG.judge_client(S1 / "edit_judge")
    rng = np.random.default_rng(config.seed())
    _regs, dev = pilot()
    fq = {f["qid"]: f for f in dev}
    rows = []
    for d in RUN_DESIGNS:
        for m in RUN_METHODS:
            ws = effective_writes(d, m)
            pick = sorted(rng.choice(len(ws), size=min(EDIT_SAMPLE, len(ws)), replace=False)) if ws else []
            items = [dict(key="%s|%s|%d" % (run_name(d, m), ws[i][0], i), kind="sample", run=run_name(d, m), qid=ws[i][0],
                          edit=ws[i][1], passages=ws[i][2], question=ws[i][3]) for i in pick]
            for q, tris in fact_hits(d, m, norm).items():
                for t in tris:
                    items.append(dict(key="%s|hit|%s|%s" % (run_name(d, m), q, "|".join(t)), kind="hit", run=run_name(d, m), qid=q,
                                      edit="Insert the fact: (%s, %s, %s)" % t, question=fq[q]["sentence"],
                                      passages=[text[t_] for t_ in fq[q]["passage_ids"] if t_ in text]))
            vs = A._pool(lambda it: E.judge_edit(client, model, extra, it), items)
            rows += [dict({k: v for k, v in it.items() if k != "passages"}, **v) for it, v in zip(items, vs)]
    att.close()
    TF._write_jsonl(S1 / "edit_judge.jsonl", rows)
    # equiv-v1 on the ToG answers that are not EM-right
    from qcover.refine import guard_eval as G
    bq = {q["_id"]: q for q in MA.bench()}
    eq = {}
    for d in RUN_DESIGNS:
        for m in RUN_METHODS:
            res = G.read_results(S1 / "eval" / run_name(d, m) / "results.jsonl")
            for q, row in res.items():
                if row.get("TogV3Retriever_em") == 0:
                    cand = MA.answer(row, "TogV3Retriever")
                    s = bq[q]
                    eq.setdefault((q, cand), dict(key="%s|%s" % (q, cand), qid=q, question=s["question"], reference=s["answer"],
                                                  candidate=cand, passages=[(t, "%s: %s" % (t, " ".join(ss))) for t, ss in s["context"]]))
    TF.judge_items(eq, S1 / "equiv")


def report1():
    from qcover.generate.checks import norm
    from qcover.refine import guard_eval as G
    from qcover.refine.rag_eval import attempt_totals
    regs, dev = pilot()
    ej = _jsonl(S1 / "edit_judge.jsonl")
    jd = {}
    for p in (MA.OUT / "equiv" / "judgments.jsonl", S1 / "equiv" / "judgments.jsonl"):
        if p.exists():
            jd.update({(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(p) if r["equivalent"] is not None})
    base = G.read_results(TF.EVS / "original" / "results.jsonl")
    rt = "TogV3Retriever"

    def right(row, q):
        if not row or row.get(rt + "_em") is None:
            return None
        return row[rt + "_em"] == 1 or bool(jd.get((q, MA.answer(row, rt))))
    wrong0 = [f["qid"] for f in dev if right(base.get(f["qid"]), f["qid"]) is False]
    right0 = [f["qid"] for f in dev if right(base.get(f["qid"]), f["qid"]) is True]
    wrong_kg = [f["qid"] for f in dev if f["qid"] in wrong0 and rt in f["retrievers"]]
    turned, cross = [], []
    gens = _jsonl(S1 / "generations.jsonl")
    gc = Counter((x["design"], x["status"]) for x in gens)
    L = ["# 两层划分：第 1 步（试点）", "",
         "代码：`experiments/two_level.py step1`、`qcover.refine.single_edge`（insert_only）、`qcover.refine.check`；结果在 `runs/refine/two_level/step1/`（git 忽略）。"
         "只列数字，不作结论。", "",
         "范围：dev 可恢复缺失事实所在的 %d 个大组（B = 30 区域），其中 dev 事实 %d 个。" % (len(regs), len(dev)), "",
         "设计（均由 DeepSeek V4.1 Flash 出题）：(a') 这些大组用 text-v1 重新出题；(b) 大组按 b = 5 再划分，每个有三元组的小组的锚点为焦点，single-v3（中立版）"
         "每个焦点取前 k = 2 道；(c) 大组内每个有自己段落的实体为焦点，single-v3 取前 k = 2 道。single-v3 见 `coverage_v3.md`。", "",
         "refine：每个设计从 original KG 副本出发，DeepRefine 原版流程（refine()，original_chunk = 出题段落），按区域顺序累积写入；只接受插入"
         "（delete_edge、replace_node 不执行），开启关系修正（单边限制新规则：(s, o) 已有边且关系不同时，edit-v1 判「插入 (s, 旧关系, o)」为 correct 则合并，"
         "否则替换）。", "",
         "指标：触发 = 原版流程第一步判为答不出 / 核对方式至少提出一条通过校验的修改；插入 = 新增边；关系修正 = 替换 / 合并；编辑精度 = edit-v1 在全部 KG 改动"
         "（新增边与关系修正）中随机 %d 条上的判定（种子 %d）；命中 = KG 改动中有一条边两端对应 dev 缺失事实的两端，且 edit-v1 对照该事实的出处段落判为 correct；"
         "ToG 变对 = 对应 dev 题在 refine 后的 KG 上 ToG 答对（EM 为 1 或 equiv-v1 等价），分母为 original 上 ToG 答错的 dev 题。" % (EDIT_SAMPLE, config.seed()), "",
         "| 设计 | 方式 | 题数 | 触发 | 插入 | 关系修正：替换 / 合并 | 丢弃的删除 / 替换节点 | 编辑精度：正确 / 错误 / 无法判断 | 命中：写入 / 写入且正确（共 %d） | "
         "ToG 变对（原本答错 %d） | 其中缺事实题变对（%d） |" % (len(dev), len(wrong0), len(wrong_kg)),
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in RUN_DESIGNS:
        for m in RUN_METHODS:
            name = run_name(d, m)
            rdir = S1 / "runs" / name
            if not (rdir / "summary.json").exists():
                continue
            recs = _jsonl(rdir / "queries.jsonl")
            trig = sum(1 for r in recs if (r["judgements"] and not r["judgements"][0])) if m == "deeprefine" else \
                sum(1 for r in recs if any(e["status"] == "ok" for e in r["edits"]))
            ins = sum(1 for r in recs for w in r["writes"] if w["op"] == "insert_edge" and w.get("outcome") == "added")
            notes = relation_notes(rdir)
            modes = Counter(u["mode"] for n in notes for u in n["relation_updates"])
            drops = Counter(x["op"] for n in notes for x in n["dropped"])
            if m == "check":
                drops["delete_edge"] += sum(1 for r in recs for e in r["edits"] if e["op"] == "delete" and e["status"] == "ok")
            sv = Counter(r["verdict"] for r in ej if r["run"] == name and r["kind"] == "sample")
            hits = [r for r in ej if r["run"] == name and r["kind"] == "hit"]
            written = {r["qid"] for r in hits}
            correct = {r["qid"] for r in hits if r["verdict"] == "correct"}
            res = G.read_results(S1 / "eval" / name / "results.jsonl")
            fixed = [q for q in wrong0 if right(res.get(q), q)]
            broken = [q for q in right0 if right(res.get(q), q) is False]
            L.append("| %s | %s | %d | %d | %d | %d / %d | %d / %d | %d / %d / %d | %d / %d | %d | %d |" % (
                DESIGN_LABEL[d], METHOD_LABEL[m], len(recs), trig, ins, modes["replace"], modes["merge"], drops["delete_edge"],
                drops["replace_node"], sv["correct"], sv["incorrect"], sv["unknown"], len(written), len(correct), len(fixed),
                sum(1 for q in fixed if q in wrong_kg)))
            turned.append("| %s | %d | %d | %+d |" % (DESIGN_LABEL[d], len(fixed), len(broken), len(fixed) - len(broken)))
            hit = lambda q: q in correct  # noqa: E731
            cross.append("| %s | %d | %d | %d | %d |" % (
                DESIGN_LABEL[d], sum(1 for q in fixed if hit(q)), sum(1 for q in fixed if not hit(q)),
                sum(1 for q in wrong0 if q not in fixed and hit(q)), sum(1 for q in wrong0 if q not in fixed and not hit(q))))
    L += ["", "ToG 变对 / 变错（同一批 %d 个 dev 题；变对分母 = original 上答错的 %d 题，变错分母 = original 上答对的 %d 题；对 = EM 为 1 或 equiv-v1 等价；"
          "原阅读协议）：" % (len(dev), len(wrong0), len(right0)), "",
          "| 设计 | 变对 | 变错 | 净变化 |", "|---|---|---|---|"] + turned
    L += ["", "交叉表（original 上 ToG 答错的 %d 题；命中 = 该题缺失事实被写入且 edit-v1 判正确）：" % len(wrong0), "",
          "| 设计 | 变对且命中 | 变对未命中 | 未变对但命中 | 未变对未命中 |", "|---|---|---|---|---|"] + cross
    L.append("")
    rin, rout = TG._price("QCOVER_REFINE")
    jin, jout = TG._price("QCOVER_JUDGE")
    qin, qout = TG._price(PE.READER_ENV)
    L += ["## 费用", "", "| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"]
    tot = 0.0
    # S1 / gen_attempts.jsonl holds only the refused qwen requests (403, nothing billed)
    parts = [("出题（DeepSeek：single-v1 / text-v1 / single-v2 / single-v3 累计）", [S1 / "gen" / "attempts.jsonl"], jin, jout)]
    for d in RUN_DESIGNS:
        for m in RUN_METHODS:
            rd = S1 / "runs" / run_name(d, m)
            parts += [("refine %s" % run_name(d, m), [rd / "llm_attempts.jsonl"], rin, rout),
                      ("关系修正判定 %s" % run_name(d, m), [rd / "attempts.jsonl"], jin, jout),
                      ("ToG 重答 %s" % run_name(d, m), [S1 / "eval" / run_name(d, m) / "attempts.jsonl"], qin, qout)]
    parts += [("edit-v1（精度与命中）", [S1 / "edit_judge" / "attempts.jsonl"], jin, jout), ("equiv-v1", [S1 / "equiv" / "attempts.jsonl"], jin, jout)]
    for lab, paths, a, b in parts:
        t = Counter()
        for p in paths:
            t.update(attempt_totals(p))
        if not t["calls"]:
            continue
        c = (t["prompt_tokens"] * a + t["completion_tokens"] * b) / 1e6
        tot += c
        L.append("| %s | %d | %d | %.4f |" % (lab, t["calls"], t["cached"], c))
    L += ["| 合计 | | | %.4f |" % tot, "", "refine / 判定：DeepSeek V4.1 Flash；ToG 阅读：Llama-3.1-8B-Instruct-Turbo；按 .env 价格，只计未命中缓存的调用。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "step1.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---------------------------------------------------------------- step 2: every B = 30 region
S2 = OUT / "step2"
S2_DESIGNS = ("b", "c", "r", "d")
S2_LABEL = {"b": "(b) b = 5 小组锚点", "c": "(c) 有原文段落的实体", "r": "(r) 随机实体（题数同 (b)）", "d": "(d) 度数最高的实体（题数同 (b)）"}
S2_K = 2
S2_PARALLEL_EVAL = 2
S2_GEN_WORKERS = 16
S2_RETRIES = 2                       # a refine / eval process that fails is started again (it resumes) this many times


def bench_split():
    """{"dev": [500 _id], "test": [500 _id]} of the 1000 benchmark questions: the facts' dev / test
    questions stay in their half, the rest are permuted (seed 2026) and fill the dev half to 500 first."""
    p = OUT / "bench_split.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    ids = [q["_id"] for q in MA.bench()]
    fs = facts()
    dev = [f["qid"] for f in fs if f["split"] == "dev"]
    test = [f["qid"] for f in fs if f["split"] == "test"]
    rest = sorted(set(ids) - set(dev) - set(test))
    perm = np.random.default_rng(config.seed()).permutation(len(rest))
    need = len(ids) // 2 - len(dev)
    out = dict(dev=sorted(dev + [rest[i] for i in perm[:need]]), test=sorted(test + [rest[i] for i in perm[need:]]))
    p.write_text(json.dumps(out), encoding="utf-8")
    return out


def entity_pool(ctx):
    """[(region, node, name, focus passage id, degree)] of every region entity (a node counts in its first
    region) with a TripleSources passage: the source of most of its KG edges (ties: the smaller id);
    degree = its KG edges."""
    from collections import defaultdict
    inc = defaultdict(set)
    for e, (s, o) in enumerate(ctx["data"]["edge_list"]):
        inc[s].add(e)
        inc[o].add(e)
    src, text, names, pos = ctx["sources"].sources, ctx["text"], ctx["g"].names, ctx["pos"]
    seen, out = set(), []
    for r in ctx["regs"]:
        for n in ctx["R"][r]["entity_node_ids"]:
            if n in seen:
                continue
            seen.add(n)
            w = Counter(t for e in inc.get(n, ()) for t in src[e] if t in text)
            if w:
                out.append((r, n, names[pos[n]], min(w, key=lambda t: (-w[t], str(t))), len(inc[n])))
    return out


def fill(cands, n, run, rate):
    """The first n questions (at most S2_K per candidate) in candidate order. run(chunk) -> generation
    records; the candidates are asked chunk by chunk, about as many as the questions still needed at
    `rate` questions per candidate. -> ([(candidate, j, question, record)], records)."""
    import math
    out, recs, i = [], [], 0
    while len(out) < n and i < len(cands):
        chunk = cands[i: i + int(math.ceil((n - len(out)) / rate * 1.05)) + 20]
        i += len(chunk)
        got = run(chunk)
        recs += got
        for c, x in zip(chunk, got):
            for j, q in enumerate(x["questions"][:S2_K]):
                if len(out) < n:
                    out.append((c, j, q, x))
    return out, recs


def _row(qid, x, q):
    return dict(qid=qid, region=x["region"], focus=x["focus"], question=q["question"], answer=q["answer"], evidence=q["evidence"],
                focus_passage=x["focus_passage"], original_chunk=x["original_chunk"])


def inputs2(regs=None):
    """questions_<b|c|r|d>.jsonl over every B = 30 region (single-v3, the first S2_K questions per focus).
    (b) / (c) as in the pilot, in region order; (r) region entities in a seeded random order (seed 2026),
    (d) by degree (ties: node id), each until it has as many questions as (b), then in region order;
    their focus passage is entity_pool's."""
    from qcover.generate import text_grounded as T
    if all((S2 / ("questions_%s.jsonl" % d)).exists() for d in S2_DESIGNS):
        return
    S2.mkdir(parents=True, exist_ok=True)
    regs = regs or [r["region"] for r in _jsonl(T.V2 / "regions.jsonl")]
    order = {r: i for i, r in enumerate(regs)}
    ctx = _context(regs)
    sets = focus_sets(ctx)
    client, model, extra, att = TG.judge_client(S2 / "gen")
    gen = v3_generator(ctx, client, model, extra)
    jobs = sorted({(r, f) for st in ("b5", "c") for r, _k, f in sets[st]})
    recs = A._pool(gen, jobs, workers=S2_GEN_WORKERS)
    by = {(x["region"], x["focus"]): x for x in recs}
    rows = {d: [_row("tl2-%s-r%d-%s-q%d" % (d, r, key, j), by[(r, f)], q) for r, key, f in sets[st]
                for j, q in enumerate(by[(r, f)]["questions"][:S2_K])] for d, st in (("b", "b5"), ("c", "c"))}
    for d in ("b", "c"):                                    # their refines can start while (r) / (d) are generated
        _write_atomic(S2 / ("questions_%s.jsonl" % d), rows[d])
    n = len(rows["b"])
    rate = n / max(len(sets["b5"]), 1)
    pool = entity_pool(ctx)
    perm = np.random.default_rng(config.seed()).permutation(len(pool))
    cands = {"r": [pool[i] for i in perm], "d": sorted(pool, key=lambda c: (-c[4], str(c[1])))}
    in_sets = {}
    for d, st in (("b", "b5"), ("c", "c")):
        for r, _k, f in sets[st]:
            in_sets.setdefault((r, f), []).append(d)
    strip = lambda x: {k: v for k, v in x.items() if k not in ("edges", "passages", "original_chunk")}  # noqa: E731
    log = [dict(design="bc", in_sets=in_sets[(x["region"], x["focus"])], **strip(x)) for x in recs]
    for d in ("r", "d"):
        rank = {c[1]: i for i, c in enumerate(cands[d])}
        got, rr = fill(cands[d], n, lambda chunk: A._pool(gen, [(c[0], c[2], c[3]) for c in chunk], workers=S2_GEN_WORKERS), rate)
        got.sort(key=lambda t: (order[t[0][0]], rank[t[0][1]], t[1]))
        log += [dict(design=d, in_sets=[d], **strip(x)) for x in rr]
        _write_atomic(S2 / ("questions_%s.jsonl" % d), [_row("tl2-%s-%d-q%d" % (d, rank[c[1]], j), x, q) for c, j, q, x in got])
    att.close()
    TF._write_jsonl(S2 / "generations.jsonl", log)


def _write_atomic(path, rows):
    import os
    tmp = path.with_suffix(".tmp")
    TF._write_jsonl(tmp, rows)
    os.replace(tmp, path)


def eval2(d):
    """paper_eval of one step-2 KG on the dev 500 (all retrievers, PYTHONHASHSEED=0, resumable)."""
    import subprocess
    out = S2 / "eval" / d
    if (out / "summary.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    ids = S2 / "dev500_qids.txt"
    ids.write_text("".join(q + "\n" for q in bench_split()["dev"]), encoding="utf-8")
    cmd = [sys.executable, "-m", "qcover.refine.rag_eval", "--data", str(S2 / "runs" / run_name(d, "deeprefine") / "export"),
           "--out", str(out), "--qids", str(ids), "--reader-env", PE.READER_ENV, "--retrievers", ",".join(PE.RETRIEVERS),
           "--workers", "16", "--resume"]
    with open(out / "stdout.log", "a", encoding="utf-8") as fh:
        subprocess.run(cmd, cwd=REPO, env=OQ._env(), stdout=fh, stderr=subprocess.STDOUT, check=True)


def progress2(jobs, log):
    """runs/refine/two_level/step2/progress.md: queries refined per design, eval state."""
    from datetime import datetime
    L = ["# step 2 进度（%s）" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "", "| 设计 | refine | 评测 |", "|---|---|---|"]
    for d in S2_DESIGNS:
        rdir = S2 / "runs" / run_name(d, "deeprefine")
        qf = S2 / ("questions_%s.jsonl" % d)
        if not qf.exists():
            L.append("| %s | 出题中 | - |" % S2_LABEL[d])
            continue
        n = sum(1 for _ in open(qf, encoding="utf-8"))
        prog = json.loads((rdir / "progress.json").read_text(encoding="utf-8")) if (rdir / "progress.json").exists() else {}
        done = sum(1 for _ in open(rdir / "queries.jsonl", encoding="utf-8")) if (rdir / "queries.jsonl").exists() else 0
        ev = S2 / "eval" / d
        evs = "完成" if (ev / "summary.json").exists() else ("%d 行" % sum(1 for _ in open(ev / "results.jsonl", encoding="utf-8"))
                                                          if (ev / "results.jsonl").exists() else jobs.get(("eval2", d), "-"))
        L.append("| %s | %d / %d%s | %s |" % (S2_LABEL[d], done, n, "（完成）" if prog.get("finished") else "", evs))
    L += ["", "日志：`run.log`"] + ["- " + x for x in log[-12:]]
    (S2 / "progress.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def run_step2():
    """inputs2 in its own process; each design's refine as soon as its questions are written (all 4 at
    once); its eval as soon as its refine is done (at most S2_PARALLEL_EVAL at once); then the reader
    correction, judgements and report2."""
    import subprocess
    import time
    S2.mkdir(parents=True, exist_ok=True)
    bench_split()
    me = str(Path(__file__).resolve())
    logf = open(S2 / "run.log", "a", encoding="utf-8")
    lines, t0 = [], time.time()

    def note(**kw):
        s = json.dumps(dict(time=time.strftime("%m-%d %H:%M:%S"), hours=round((time.time() - t0) / 3600, 2), **kw), ensure_ascii=False)
        logf.write(s + "\n")
        logf.flush()
        lines.append(s)
    pending = [("inputs2", "-")] + [("refine2", d) for d in S2_DESIGNS]
    running, tries, state = {}, Counter(), {}
    while pending or running:
        if state.get(("inputs2", "-"), "").startswith("失败"):      # generation failed for good: no refine without questions
            pending = [j for j in pending if j[0] != "refine2" or (S2 / ("questions_%s.jsonl" % j[1])).exists()]
        for j, p in list(running.items()):
            if p.poll() is None:
                continue
            del running[j]
            note(stage=j[0], design=j[1], rc=p.returncode)
            if p.returncode != 0 and tries[j] < S2_RETRIES:
                tries[j] += 1
                pending.insert(0, j)
            elif p.returncode == 0 and j[0] == "refine2":
                pending.append(("eval2", j[1]))
            state[j] = "完成" if p.returncode == 0 else "失败（rc %d）" % p.returncode
        for j in list(pending):
            if j[0] == "eval2" and sum(1 for k in running if k[0] == "eval2") >= S2_PARALLEL_EVAL:
                continue
            if j[0] == "refine2" and not (S2 / ("questions_%s.jsonl" % j[1])).exists():
                continue
            pending.remove(j)
            args = [sys.executable, me, j[0]] + (["--design", j[1]] if j[1] != "-" else [])
            running[j] = subprocess.Popen(args, cwd=REPO, env=OQ._env(), stdout=open(S2 / ("%s_%s.log" % j), "a", encoding="utf-8"),
                                          stderr=subprocess.STDOUT)
            state[j] = "运行中"
            note(stage=j[0], design=j[1], start=True, attempt=tries[j] + 1)
        progress2(state, lines)
        time.sleep(30)
    post2()
    report2()


def results2():
    """{kg: {qid: row}} on the dev 500: original (eval_paper_seed0) and the step-2 KGs evaluated."""
    from qcover.refine import guard_eval as G
    dev = set(bench_split()["dev"])
    out = {"original": {q: r for q, r in G.read_results(TF.EVS / "original" / "results.jsonl").items() if q in dev}}
    for d in S2_DESIGNS:
        p = S2 / "eval" / d / "results.jsonl"
        if (S2 / "eval" / d / "summary.json").exists():
            out[d] = {q: r for q, r in G.read_results(p).items() if q in dev}
    return out


def corrected2():
    """results2 under the reader correction protocol (finalize-v1; reader_fix's replies and step 2's)."""
    import reader_fix as RX
    res = results2()
    fix = RX.corrections()
    p = S2 / "reader_fix" / "corrections.jsonl"
    if p.exists():
        fix.update({(r["question"], r["generated"]): r["reply"] for r in _jsonl(p)})
    judge, bq = RX.judger(), RX.bench()
    out, counts = {}, {}
    for kg, rows in res.items():
        out[kg], counts[kg] = RX.corrected(rows, PE.RETRIEVERS, fix, judge, bq)
    return res, out, counts


def judged2():
    import reader_fix as RX
    jd = RX.judged_all()
    for p in (S1 / "equiv" / "judgments.jsonl", S2 / "equiv" / "judgments.jsonl"):
        if p.exists():
            jd.update({(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(p) if r["equivalent"] is not None})
    return jd


def post2():
    """Reader correction of the new outputs, equiv-v1 on the EM-wrong corrected answers, edit-v1 (50
    sampled KG changes per design, and the dev facts' hits)."""
    import reader_fail as RF
    import reader_fix as RX
    from qcover.generate.checks import norm
    from qcover.io import data as qdata
    from qcover.refine import edit_judge as E
    res = results2()
    bq = RX.bench()
    have = RX.corrections()
    p = S2 / "reader_fix" / "corrections.jsonl"
    if p.exists():
        have.update({(r["question"], r["generated"]): r["reply"] for r in _jsonl(p)})
    todo = {}
    for rows in res.values():
        for q, row in rows.items():
            for rt in PE.RETRIEVERS:
                gen = row.get(rt + "_generated_answer", "")
                if row.get(rt + "_f1") is not None and RF.no_answer(gen, row.get(rt + "short_answer", "")):
                    key = (row.get("question") or bq[q]["question"], str(gen))
                    if key not in have:
                        todo.setdefault(key, None)
    if todo:                     # finalize() and judge_items() rewrite their files: new calls go beside, then are appended
        RX.finalize(list(todo), S2 / "reader_fix_new")
        _append_jsonl(S2 / "reader_fix_new" / "corrections.jsonl", S2 / "reader_fix" / "corrections.jsonl")
        _append_jsonl(S2 / "reader_fix_new" / "attempts.jsonl", S2 / "reader_fix" / "attempts.jsonl", remove=True)
    _res, res_c, _n = corrected2()
    jd = judged2()
    items = {}
    for rows in res_c.values():
        for q, row in rows.items():
            for rt in PE.RETRIEVERS:
                if row.get(rt + "_em") == 0:
                    cand = MA.answer(row, rt)
                    if (q, cand) in jd:
                        continue
                    s = bq[q]
                    items.setdefault((q, cand), dict(key="%s|%s" % (q, cand), qid=q, question=s["question"], reference=s["answer"],
                                                     candidate=cand, passages=[(t, "%s: %s" % (t, " ".join(ss))) for t, ss in s["context"]]))
    if items:
        TF.judge_items(items, S2 / "equiv_new")
        _append_jsonl(S2 / "equiv_new" / "judgments.jsonl", S2 / "equiv" / "judgments.jsonl")
        _append_jsonl(S2 / "equiv_new" / "attempts.jsonl", S2 / "equiv" / "attempts.jsonl", remove=True)
    # edit-v1; the designs in the order their refines finished, so that one shared rng gives every design the
    # sample it had when first judged ((b), (c), (d) on 2026-10-21, (r) after)
    text = qdata.load_retrieval_data("2wiki")["text_dict"]
    dev = [f for f in facts() if f["split"] == "dev"]
    fq = {f["qid"]: f for f in dev}
    client, model, extra, att = TG.judge_client(S2 / "edit_judge")
    rng = np.random.default_rng(config.seed())
    rows = []
    for d in EDIT_ORDER:
        name = run_name(d, "deeprefine")
        if not (S2 / "runs" / name / "summary.json").exists():          # refine not finished: no edit judgements
            continue
        ws = effective_writes(d, "deeprefine", S2)
        pick = sorted(rng.choice(len(ws), size=min(EDIT_SAMPLE, len(ws)), replace=False)) if ws else []
        its = [dict(key="%s|%s|%d" % (name, ws[i][0], i), kind="sample", run=name, qid=ws[i][0], edit=ws[i][1], passages=ws[i][2],
                    question=ws[i][3]) for i in pick]
        for q, tris in fact_hits(d, "deeprefine", norm, S2, dev).items():
            for t in tris:
                its.append(dict(key="%s|hit|%s|%s" % (name, q, "|".join(t)), kind="hit", run=name, qid=q,
                                edit="Insert the fact: (%s, %s, %s)" % t, question=fq[q]["sentence"],
                                passages=[text[t_] for t_ in fq[q]["passage_ids"] if t_ in text]))
        vs = A._pool(lambda it: E.judge_edit(client, model, extra, it), its)
        rows += [dict({k: v for k, v in it.items() if k != "passages"}, **v) for it, v in zip(its, vs)]
    att.close()
    TF._write_jsonl(S2 / "edit_judge.jsonl", rows)


EDIT_ORDER = ("b", "c", "d", "r")


def _append_jsonl(src, dst, remove=False):
    """Append the lines of src to dst (created if missing); src removed afterwards if `remove`."""
    import shutil
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "a", encoding="utf-8") as fh, open(src, encoding="utf-8") as fi:
        shutil.copyfileobj(fi, fh)
    if remove:
        src.unlink()


def turned(base, new, rt, ids, right):
    """(turned right, turned wrong) over ids: right(row, qid, rt) on both sides, None skipped."""
    up = down = 0
    for q in ids:
        a, b = right(base.get(q), q, rt), right(new.get(q), q, rt)
        if a is None or b is None:
            continue
        up += a is False and b is True
        down += a is True and b is False
    return up, down


def report2():
    from qcover.refine import guard_eval as G
    from qcover.refine.rag_eval import attempt_totals
    from qcover.generate import text_grounded as T
    split = bench_split()
    dev = [f for f in facts() if f["split"] == "dev"]
    ej = _jsonl(S2 / "edit_judge.jsonl") if (S2 / "edit_judge.jsonl").exists() else []
    gens = _jsonl(S2 / "generations.jsonl")
    n_regions = sum(1 for _ in open(T.V2 / "regions.jsonl", encoding="utf-8"))
    L = ["# 两层划分：第 2 步（全部 B = 30 大组）", "",
         "代码：`experiments/two_level.py step2`；结果在 `runs/refine/two_level/step2/`（git 忽略）。只列数字，不作结论。", "",
         "范围：B = 30 CERT 划分的全部 %d 个大组（不按 dev 筛选）。出题均为 single-v3（DeepSeek V4.1 Flash，temperature 0，一次要 %d 道，"
         "取通过校验的前 %d 道）：" % (n_regions, max(V3_K), S2_K), "",
         "- (b) 每个大组按 b = 5 再划分，有三元组的小组的锚点为焦点，焦点段落 = 以焦点为标题的段落（无则为大组上下文第一段）；",
         "- (c) 大组内每个有自己段落的实体为焦点；",
         "- (r) 全部大组实体（一个节点只算它的第一个大组）中有 TripleSources 出处段落的，按种子 %d 随机排列，依次出题直到题数与 (b) 相同；"
         "焦点段落 = 该实体的 KG 边出处中出现最多的段落；" % config.seed(),
         "- (d) 同一实体池按 KG 度数从高到低（同度数按节点 id），题数与 (b) 相同，焦点段落同 (r)。", "",
         "(r) (d) 取满题数后与 (b) (c) 一样按大组顺序排列。refine 与第 1 步相同：每个设计从 original KG 副本出发，DeepRefine 原版流程，"
         "按顺序累积写入，只接受插入，开启关系修正（单边限制 old_fact 规则）。", "",
         "| 设计 | 出题的焦点：有合格题 / 无合格题 / 其他 | 用到的焦点 | 题数 |", "|---|---|---|---|"]
    for d in S2_DESIGNS:
        g = [x for x in gens if d in x["in_sets"]]
        qs = _jsonl(S2 / ("questions_%s.jsonl" % d))
        st = Counter(x["status"] for x in g)
        L.append("| %s | %d / %d / %d | %d | %d |" % (S2_LABEL[d], st["ok"], st["no_valid_question"], len(g) - st["ok"] - st["no_valid_question"],
                                                  len({(q["region"], q["focus"]) for q in qs}), len(qs)))
    L += ["", "(b) (c) 共用（大组，焦点）相同的调用：唯一 %d 个。(r) (d) 按块出题，最后一块中排在第 %d 题之后的焦点不用。" % (
        sum(1 for x in gens if x["design"] == "bc"), sum(1 for _ in open(S2 / "questions_b.jsonl", encoding="utf-8"))), ""]
    # refine table
    L += ["## 1. refine", "",
          "指标同第 1 步：编辑精度 = edit-v1 在全部 KG 改动中随机 %d 条（种子 %d）；命中 = KG 改动中有一条边两端对应 dev 缺失事实的两端"
          "（全部 %d 个 dev 可恢复事实），且 edit-v1 对照该事实出处判为 correct。" % (EDIT_SAMPLE, config.seed(), len(dev)), "",
          "| 设计 | 题数 | 触发 | 插入 | 关系修正：替换 / 合并 | 丢弃的删除 / 替换节点 | 编辑精度：正确 / 错误 / 无法判断 | 命中：写入 / 写入且正确 |",
          "|---|---|---|---|---|---|---|---|"]
    for d in S2_DESIGNS:
        name = run_name(d, "deeprefine")
        rdir = S2 / "runs" / name
        if not (rdir / "summary.json").exists():
            L.append("| %s | 未完成 | | | | | | |" % S2_LABEL[d])
            continue
        recs = _jsonl(rdir / "queries.jsonl")
        trig = sum(1 for r in recs if r["judgements"] and not r["judgements"][0])
        ins = sum(1 for r in recs for w in r["writes"] if w["op"] == "insert_edge" and w.get("outcome") == "added")
        notes = relation_notes(rdir)
        modes = Counter(u["mode"] for n in notes for u in n["relation_updates"])
        drops = Counter(x["op"] for n in notes for x in n["dropped"])
        sv = Counter(r["verdict"] for r in ej if r["run"] == name and r["kind"] == "sample")
        hits = [r for r in ej if r["run"] == name and r["kind"] == "hit"]
        L.append("| %s | %d | %d（%.1f%%） | %d | %d / %d | %d / %d | %d / %d / %d | %d / %d |" % (
            S2_LABEL[d], len(recs), trig, 100 * trig / max(len(recs), 1), ins, modes["replace"], modes["merge"], drops["delete_edge"],
            drops["replace_node"], sv["correct"], sv["incorrect"], sv["unknown"], len({r["qid"] for r in hits}),
            len({r["qid"] for r in hits if r["verdict"] == "correct"})))
    L.append("")
    # evaluation
    res, res_c, counts = corrected2()
    kgs = [d for d in S2_DESIGNS if d in res_c]
    jd = judged2()

    def right(row, q, rt):
        if not row or row.get(rt + "_em") is None:
            return None
        return row[rt + "_em"] == 1 or bool(jd.get((q, MA.answer(row, rt))))
    sig = {(r["retriever"], r["kg"]): r for r in A.significance_rows(res_c, kgs)} if kgs else {}
    n_h = next((r["n"] for r in sig.values() if r["retriever"] == "HippoRAGRetriever"), 0)
    L += ["## 2. 评测（dev %d 题）" % len(split["dev"]), "",
          "dev / test：基准 1000 题中，可恢复缺失事实的 dev / test 题（各 %d）留在各自一半，其余 %d 题按种子 %d 随机排列补满 dev 500，剩下为 test 500（未评测）。" % (
              len(dev), 1000 - 2 * len(dev), config.seed()),
          "paper_eval 五个检索器，阅读模型 Llama-3.1-8B-Instruct-Turbo，PYTHONHASHSEED=0；original 用 `eval_paper_seed0` 的结果（同一设置）。"
          "阅读修正协议（finalize-v1，见 `reports/reader_fix/report.md`）对所有 KG 同等应用。", "",
          "ΔF1 / ΔEM：相对 original，百分点；95%% 区间为逐题配对 bootstrap 10000 次（种子 %d）；p 为 F1 符号检验；F1 变好 / 变差为逐题 F1 的升降；"
          "变对 / 变错：对 = EM 为 1 或 equiv-v1 等价（original 答错 → 答对 / 答对 → 答错）；HippoRAG 只用所有 KG 都有分数的 %d 题。" % (config.seed(), n_h), "",
          "| 检索器 | KG | 题数 | F1 | EM | ΔF1 [95% 区间] | p | F1 变好 / 变差 | ΔEM [95% 区间] | 变对 / 变错（净） |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(config.seed())
    base = res_c["original"]
    for rt in PE.RETRIEVERS:
        ids_all = [q for q in base if all(res_c[k].get(q, {}).get(rt + "_f1") is not None for k in res_c)]
        f0 = G.flips(base, base, rt)
        L.append("| %s | original | %d | %.2f | %.2f | | | | | |" % (PE.LABEL[rt], sum(1 for r in base.values() if r.get(rt + "_f1") is not None),
                                                                 100 * f0["f1"], 100 * f0["em"]))
        for k in kgs:
            s = sig[(rt, k)]
            ids = ids_all if rt == "HippoRAGRetriever" else \
                [q for q in base if base[q].get(rt + "_f1") is not None and res_c[k].get(q, {}).get(rt + "_f1") is not None]
            e = A.paired_stats([(res_c[k][q][rt + "_em"] - base[q][rt + "_em"]) * 100 for q in ids], rng)
            f = G.flips(res_c[k], res_c[k], rt)
            up, down = turned(base, res_c[k], rt, ids, right)
            L.append("| %s | %s | %d | %.2f | %.2f | %+.2f [%+.2f, %+.2f] | %.3g | %d / %d | %+.2f [%+.2f, %+.2f] | %d / %d（%+d） |" % (
                PE.LABEL[rt], S2_LABEL[k], s["n"], 100 * f["f1"], 100 * f["em"], s["mean"], s["lo"], s["hi"], s["p_sign"], s["up"],
                s["down"], e["mean"], e["lo"], e["hi"], up, down, up - down))
    L += ["", "阅读修正改动的输出数：" + "；".join("%s %d" % (k if k == "original" else S2_LABEL[k], sum(v for x, v in counts[k].items()
                                                                                         if x != "missing")) for k in counts), ""]
    # cost
    rin, rout = TG._price("QCOVER_REFINE")
    jin, jout = TG._price("QCOVER_JUDGE")
    qin, qout = TG._price(PE.READER_ENV)
    parts = [("出题（single-v3）", [S2 / "gen" / "attempts.jsonl"], jin, jout)]
    for d in S2_DESIGNS:
        rd = S2 / "runs" / run_name(d, "deeprefine")
        parts += [("refine %s" % S2_LABEL[d], [rd / "llm_attempts.jsonl"], rin, rout),
                  ("关系修正判定 %s" % S2_LABEL[d], [rd / "attempts.jsonl"], jin, jout),
                  ("评测 %s" % S2_LABEL[d], [S2 / "eval" / d / "attempts.jsonl"], qin, qout)]
    parts += [("阅读修正（finalize-v1）", [S2 / "reader_fix" / "attempts.jsonl"], qin, qout),
              ("equiv-v1", [S2 / "equiv" / "attempts.jsonl"], jin, jout), ("edit-v1（精度与命中）", [S2 / "edit_judge" / "attempts.jsonl"], jin, jout)]
    L += ["## 费用", "", "| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"]
    tot = 0.0
    for lab, paths, a, b in parts:
        t = Counter()
        for p in paths:
            if p.exists():
                t.update(attempt_totals(p))
        if not t["calls"]:
            continue
        c = (t["prompt_tokens"] * a + t["completion_tokens"] * b) / 1e6
        tot += c
        L.append("| %s | %d | %d | %.4f |" % (lab, t["calls"], t["cached"], c))
    L += ["| 合计 | | | %.4f |" % tot, "", "出题 / refine / 判定：DeepSeek V4.1 Flash；阅读：Llama-3.1-8B-Instruct-Turbo；按 .env 价格，只计未命中缓存的调用。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "step2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["step0", "report0", "inputs", "inputs_v2", "inputs_v3", "samples", "coverage", "coverage_v3",
                                      "step1", "refine_one", "eval_one", "judge1", "report1",
                                      "step2", "inputs2", "refine2", "eval2", "post2", "report2"])
    ap.add_argument("--design", choices=sorted(set(DESIGNS) | set(RUN_DESIGNS) | set(S2_DESIGNS)))
    ap.add_argument("--method", choices=METHODS)
    args = ap.parse_args(argv)
    if args.stage in ("refine_one", "eval_one"):
        return (refine_one if args.stage == "refine_one" else eval_one)(args.design, args.method)
    if args.stage == "refine2":
        return refine_one(args.design, "deeprefine", step=2)
    if args.stage == "eval2":
        return eval2(args.design)
    if args.stage in ("step2", "inputs2", "post2", "report2"):
        return {"step2": run_step2, "inputs2": inputs2, "post2": post2, "report2": report2}[args.stage]()
    {"step0": step0, "report0": report0, "inputs": inputs, "inputs_v2": inputs_v2, "inputs_v3": inputs_v3, "samples": samples,
     "coverage": coverage, "coverage_v3": coverage_v3, "step1": run_step1, "judge1": judge1, "report1": report1}[args.stage]()


if __name__ == "__main__":
    main()
