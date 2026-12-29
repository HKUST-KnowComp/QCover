"""Batch refine quality check: one call refines a batch of questions of one region (prompt batch-v1 / batch-v1-direct).

    PYTHONPATH=src:third_party python experiments/batch_refine.py plan        # offline: B*, sample, batches, estimate

0. Regions: G' = the 2wiki relation graph without the hubs H_rel+lit (CERT's). G' has 2467 connected components, so
   connected regions cannot be fewer; first-level regions here: every component whose load exceeds B is partitioned
   by CERT (hybrid_partition, tree solver dp); the other components are kept whole and packed first-fit, in the order
   of their smallest node index, into bins of load <= B (a bin = one region, possibly several components; no triple
   lies between components, so packing cuts nothing). Load = CERT's (internal triples + hub charge). B* = the B whose
   regions with triples are closest to 1000. (b)'s questions go to the B* region of their focus.
2. Sample: 100 B* regions with (b) questions: 50 holding a dev recoverable missing fact (its entity node), 50 drawn
   from the others at random (seed 2026); their (b) questions in region order.
Report: reports/batch/quality.md. Numbers only.
"""
from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import two_level as M  # noqa: E402

OUT = REPO / "runs" / "refine" / "batch"
REP = config.reports_dir() / "batch"
B_FIRST = (60, 90, 120, 150, 200)           # the values asked first (connected CERT regions)
B_GRID = tuple(range(20, 81))               # the packed regions' search grid
TARGET = 1000
SAMPLE_FACT, SAMPLE_RANDOM = 50, 50
SEED = config.seed()
DATASET = "2wiki"                           # qcover dataset (experiments/hotpot_full.py sets "hotpotqa")


def _jsonl(p):
    return M._jsonl(p)


# ---------------------------------------------------------------- 0. regions
def graph():
    from qcover import hubs
    from qcover.io import datasets
    from qcover.io.graph import components, internal_weight
    g, st = datasets.load(DATASET), datasets.load_store(DATASET)
    H = hubs.hub_mask(g, st, datasets.spec(DATASET)["hub_degree"], "H_rel+lit")
    h = hubs.hub_charge(g.A, H)
    keep = np.flatnonzero(~H).astype(np.int32)
    comps = [np.sort(np.asarray(c, dtype=np.int64)) for c in components(g.A, keep)]
    comps.sort(key=lambda c: int(c[0]))
    loads = [internal_weight(g.A, c) + float(h[c].sum()) for c in comps]
    return dict(g=g, H=np.asarray(H, dtype=bool), h=h, comps=comps, loads=loads)


PACK_CERT = False                           # True: CERT's pieces are packed too, with the small components (pack_pieces)


def pack_pieces(G, pieces, B):
    """First-fit packing of whole pieces (vertex arrays without hubs), in the given order, up to load B. A bin's load is its
    region's: the pieces' loads plus the weight of the edges between them, which are inside the region again. No piece is
    split, so no further edge is cut. -> [piece indices] per bin."""
    A, lo = G["g"].A.tocsr(), region_loads(G, pieces)
    where = np.full(A.shape[0], -1, dtype=np.int64)
    load, bins = [], []
    for i, r in enumerate(pieces):
        sub = A[r]
        w = where[sub.indices]
        cross = np.bincount(w[w >= 0], weights=sub.data[w >= 0], minlength=len(bins)) if bins else np.zeros(0)
        fit = np.flatnonzero(np.asarray(load) + lo[i] + cross <= B) if bins else []
        if len(fit):
            b = int(fit[0])
            load[b] += lo[i] + cross[b]
            bins[b].append(i)
        else:
            b = len(bins)
            load.append(float(lo[i]))
            bins.append([i])
        where[r] = b
    return bins


def packed_regions(G, B, kinds=None, decreasing=False):
    """CERT inside every component over capacity, first-fit packing of the rest (components in the order of their
    smallest node index; `decreasing`: First-Fit Decreasing, by load descending, ties by that order). -> list of vertex
    arrays; `kinds` (a list, if given) receives "cert" (a connected region of a component over capacity) or "packed"."""
    from qcover.partition.cert import hybrid_partition
    regions, bins = [], []                        # bins: [load, [arrays]]
    small = []
    for c, w in zip(G["comps"], G["loads"]):
        if w > B:
            hy = hybrid_partition(G["g"].A, c.astype(np.int32), B, G["h"], tree_solver="dp")
            regions += [np.sort(np.asarray(r, dtype=np.int64)) for r in hy["regions"]]
        else:
            small.append((c, w))
    if PACK_CERT:
        pieces = regions + [np.asarray(c, dtype=np.int64) for c, _w in small]
        bins = pack_pieces(G, pieces, B)
        if kinds is not None:
            kinds += ["packed"] * len(bins)
        return [np.sort(np.concatenate([pieces[i] for i in b])) for b in bins]
    if decreasing:
        small = [x for _k, x in sorted(enumerate(small), key=lambda t: (-t[1][1], t[0]))]
    for c, w in small:
        for b in bins:
            if b[0] + w <= B:
                b[0] += w
                b[1].append(c)
                break
        else:
            bins.append([w, [c]])
    n_cert = len(regions)
    regions += [np.sort(np.concatenate(b[1])) for b in bins]
    if kinds is not None:
        kinds += ["cert"] * n_cert + ["packed"] * (len(regions) - n_cert)
    return regions


def region_loads(G, regions):
    from qcover.io.graph import internal_weight
    return np.asarray([internal_weight(G["g"].A, r) + float(G["h"][r].sum()) for r in regions])


def choose_b(G):
    from qcover.partition import run_cert
    first = []
    for B in B_FIRST:
        run = run_cert(G["g"].A, G["g"].meta, G["H"], B, names=G["g"].names)
        lo = region_loads(G, [np.asarray(r) for r in run.regions])
        first.append(dict(B=B, regions=len(run.regions), with_triples=int((lo > 0).sum()), coverage=run.stats["coverage"]))
    grid = []
    for B in B_GRID:
        regs = packed_regions(G, B)
        lo = region_loads(G, regs)
        grid.append(dict(B=B, regions=len(regs), with_triples=int((lo > 0).sum()), coverage=float(lo.sum()) / G["g"].meta["m_weighted"]))
    best = min(grid, key=lambda r: (abs(r["with_triples"] - TARGET), r["B"]))
    return first, grid, best["B"]


# ---------------------------------------------------------------- questions, region triples, sample
def setup(B):
    """B* regions with their triples (edge_list indices: induced edges and hub triples), (b)'s questions by region."""
    from qcover.generate import text_grounded as T
    from qcover.io import data as qdata
    G = graph()
    kinds = []
    regs = packed_regions(G, B, kinds)
    g = G["g"]
    lab = np.full(g.A.shape[0], -1, dtype=np.int64)
    for k, r in enumerate(regs):
        lab[r] = k
    pos = {nid: i for i, nid in enumerate(g.node_ids)}
    data = qdata.load_retrieval_data(DATASET)
    tri = {}
    for e, (s, o) in enumerate(data["edge_list"]):
        if s == o or s not in pos or o not in pos:
            continue
        a, b = pos[s], pos[o]
        if lab[a] >= 0 and lab[a] == lab[b]:
            tri.setdefault(int(lab[a]), []).append(e)
        elif lab[a] >= 0 and G["H"][b]:
            tri.setdefault(int(lab[a]), []).append(e)
        elif lab[b] >= 0 and G["H"][a]:
            tri.setdefault(int(lab[b]), []).append(e)
    # (b)'s questions -> the B* region of their focus (the focus node of the B = 30 region named in the question)
    names = {}
    for r in (_jsonl(T.V2 / "regions.jsonl") if DATASET == "2wiki" else []):
        for nid in r["entity_node_ids"]:
            names.setdefault((r["region"], g.names[pos[nid]]), pos[nid])
    qs = {}
    for q in (_jsonl(M.S2 / "questions_b.jsonl") if DATASET == "2wiki" else []):
        i = names.get((q["region"], q["focus"]))
        if i is not None and lab[i] >= 0:
            qs.setdefault(int(lab[i]), []).append(dict(q, focus_node=int(i)))
    return dict(G=G, regs=regs, kinds=kinds, lab=lab, pos=pos, data=data, tri=tri, qs=qs, B=B)


def sample(S):
    """50 regions with (b) questions holding a dev recoverable fact's entity, 50 random others (seed 2026)."""
    dev = [f for f in M.facts() if f["split"] == "dev"]
    fact_reg = {}
    for f in dev:
        if f.get("node") in S["pos"]:
            r = int(S["lab"][S["pos"][f["node"]]])
            if r >= 0:
                fact_reg.setdefault(r, []).append(f["qid"])
    rng = np.random.default_rng(SEED)
    with_q = sorted(S["qs"])
    fact_side = [r for r in with_q if r in fact_reg]
    a = sorted(rng.choice(fact_side, size=min(SAMPLE_FACT, len(fact_side)), replace=False).tolist())
    rest = [r for r in with_q if r not in set(a)]
    b = sorted(rng.choice(rest, size=min(SAMPLE_RANDOM, len(rest)), replace=False).tolist())
    return dict(fact=a, random=b, regions=sorted(a + b), fact_reg=fact_reg, fact_side=len(fact_side), with_q=len(with_q))


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    G = graph()
    first, grid, B = choose_b(G)
    S = setup(B)
    smp = sample(S)
    nq = np.asarray([len(S["qs"].get(k, [])) for k in range(len(S["regs"]))])
    lo = region_loads(S["G"], S["regs"])
    info = dict(B=B, first=first, grid=grid, regions=len(S["regs"]), with_triples=int((lo > 0).sum()), sample=smp,
                q_per_region=dict(zero=int((nq == 0).sum()), min=int(nq.min()), median=float(np.median(nq)), max=int(nq.max()),
                                  q=[float(np.percentile(nq, p)) for p in (10, 25, 50, 75, 90, 99)], total=int(nq.sum())),
                sample_questions=sum(len(S["qs"][r]) for r in smp["regions"]),
                sample_triples=sum(len(S["tri"].get(r, [])) for r in smp["regions"]))
    (OUT / "plan.json").write_text(json.dumps(info, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "grid"}, indent=1, default=float))
    print([(r["B"], r["with_triples"]) for r in grid])


# ---------------------------------------------------------------- 3. groups
GROUPS = {"B": ("batch-v1", 1), "C": ("batch-v1", 3), "D": ("batch-v1", 5), "E": ("batch-v1", "all"), "F": ("batch-v1-direct", "all"),
          "G": ("batch-v1", "d"), "H": ("batch-v1", "shuffled")}
GLAB = {"A": "(A) 原版 DeepRefine 单条（step2 (b) 已有结果）", "B": "(B) batch-v1，每批 1 条", "C": "(C) batch-v1，每批 3 条",
        "D": "(D) batch-v1，每批 5 条", "E": "(E) batch-v1，每批 = 区域全部题", "F": "(F) batch-v1-direct，每批 = 区域全部题",
        "G": "(G) batch-v1，(d) 的题按度数顺序成批（批大小同 (E)）",
        "H": "(H) batch-v1，(E) 的题打乱后成批（批大小同 (E)）"}
PARALLEL = 3


def _ctx():
    if "S" not in _CTX:
        info = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
        S = setup(info["B"])
        S["sample"] = info["sample"]
        _CTX["S"] = S
    return _CTX["S"]


_CTX = {}


def _passages(S, qs):
    text = S["data"]["text_dict"]
    seen = {}
    for q in qs:
        t = q.get("focus_passage")
        if t in text and t not in seen:
            seen[t] = text[t]
    return list(seen.items())


def _edges(S, regions):
    el = S["data"]["edge_list"]
    out = []
    for r in regions:
        out += [tuple(el[e]) for e in S["tri"].get(r, [])]
    return list(dict.fromkeys(out))


def d_questions(S):
    """(d)'s questions whose focus lies in a sample region, by focus degree (descending; ties: node index, file order)."""
    from qcover.generate import text_grounded as T
    g = S["G"]["g"]
    pos = S["pos"]
    names = {}
    for r in _jsonl(T.V2 / "regions.jsonl"):
        for nid in r["entity_node_ids"]:
            names.setdefault((r["region"], g.names[pos[nid]]), pos[nid])
    deg = np.asarray(g.A.sum(axis=1)).ravel()
    want = set(S["sample"]["regions"])
    out = []
    for k, q in enumerate(_jsonl(M.S2 / "questions_d.jsonl")):
        i = names.get((q["region"], q["focus"]))
        if i is not None and int(S["lab"][i]) in want:
            out.append((-float(deg[i]), int(i), k, dict(q, focus_node=int(i), bstar=int(S["lab"][i]))))
    return [x[3] for x in sorted(out, key=lambda x: x[:3])]


def items(group):
    S = _ctx()
    version, size = GROUPS[group]
    regs = S["sample"]["regions"]
    out = []
    if size == "shuffled":
        sizes = [len(S["qs"][r]) for r in regs]
        allq = [dict(q, bstar=r) for r in regs for q in S["qs"][r]]
        order = np.random.default_rng(SEED).permutation(len(allq))
        allq = [allq[i] for i in order]
        i = 0
        for k, n in enumerate(sizes, 1):
            batch = allq[i:i + n]
            i += n
            out.append(dict(key="H-%d" % k, qids=[q["qid"] for q in batch], questions=[q["question"] for q in batch],
                            edges=_edges(S, sorted({q["bstar"] for q in batch})), passages=_passages(S, batch),
                            meta=dict(regions=sorted({q["bstar"] for q in batch}))))
        return out
    if size == "d":
        sizes = [len(S["qs"][r]) for r in regs]
        dq = d_questions(S)
        i = k = 0
        while i < len(dq):
            batch = dq[i:i + sizes[k % len(sizes)]]
            i += len(batch)
            k += 1
            out.append(dict(key="G-%d" % k, qids=[q["qid"] for q in batch], questions=[q["question"] for q in batch],
                            edges=_edges(S, sorted({q["bstar"] for q in batch})), passages=_passages(S, batch),
                            meta=dict(regions=sorted({q["bstar"] for q in batch}))))
        return out
    for r in regs:
        qs = S["qs"][r]
        step = len(qs) if size == "all" else size
        for j in range(0, len(qs), step):
            batch = qs[j:j + step]
            out.append(dict(key="%s-r%d-%d" % (group, r, j // step), qids=[q["qid"] for q in batch], questions=[q["question"] for q in batch],
                            edges=_edges(S, [r]), passages=_passages(S, batch), meta=dict(region=r)))
    return out


# ---------------------------------------------------------------- 5. estimate
EST_OUT_PER_Q = {"batch-v1": 75, "batch-v1-direct": 35}      # completion tokens per question (judgement + edits)
EST_OUT_PER_CALL = 30
CHARS_PER_TOKEN = 3.5


def estimate():
    from qcover.refine import batch as BR
    import text_grounded_generate as TG
    S = _ctx()
    kg = S["data"]["KG"]
    rin, rout = TG._price("QCOVER_REFINE")
    rows = []
    for gname, (version, _size) in GROUPS.items():
        its = items(gname)
        pin = pout = 0.0
        for it in its:
            lines, _t, plines = BR.render(kg, it["edges"], it["passages"])
            msg = BR.messages(version, lines, plines, it["questions"], BR.max_edits_for(len(it["qids"])))
            pin += sum(len(m["content"]) for m in msg) / CHARS_PER_TOKEN
            pout += EST_OUT_PER_Q[version] * len(it["qids"]) + EST_OUT_PER_CALL
        rows.append(dict(group=gname, calls=len(its), questions=sum(len(it["qids"]) for it in its), prompt=pin, completion=pout,
                         cost=(pin * rin + pout * rout) / 1e6))
    (OUT / "estimate.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for r in rows:
        print("%s calls %d questions %d prompt %.2fM completion %.2fM cost $%.3f" % (r["group"], r["calls"], r["questions"], r["prompt"] / 1e6,
                                                                                     r["completion"] / 1e6, r["cost"]))
    print("total $%.3f" % sum(r["cost"] for r in rows))


# ---------------------------------------------------------------- 3. runs
def run_group(gname):
    """One group from its own copy of the original KG: BatchRun with single_edge's insert-only subclass (relation fixes
    judged as in step 2: edit-v1 on the old fact, with the edit's question and the batch's passages)."""
    import check_mode as CMX
    from qcover.refine import batch as BR
    from qcover.refine import runner as RR
    from qcover.refine import single_edge as SEB
    from qcover.retrievers.encoders import cached_sentence_encoder
    version, _size = GROUPS[gname]
    rdir = OUT / "runs" / gname
    if (rdir / "summary.json").exists():
        return
    rdir.mkdir(parents=True, exist_ok=True)
    is_wrong = M.relation_judge(rdir)
    RR.build_deeprefine = lambda data, enc, llm, settings: SEB.build(data, enc, llm, settings, is_wrong, insert_only=True)
    client, model, extra, att = CMX.refine_client(rdir)
    run = BR.BatchRun(gname, items(gname), client, model, extra, version=version, root=OUT / "runs",
                      settings=RR.refine_settings(checkpoint_every=50), workers=8)
    run.start(cached_sentence_encoder(), None, dataset="2wiki", run_info=dict(group=gname, version=version))
    run.refine_all()
    run.finish(export=False)
    att.close()


def run_all():
    import subprocess
    import time
    me = str(REPO / "experiments" / "batch_refine.py")
    logf = open(OUT / "run.log", "a", encoding="utf-8")
    pending, running = [g for g in GROUPS if not (OUT / "runs" / g / "summary.json").exists()], {}
    t0 = time.time()
    while pending or running:
        for g, p in list(running.items()):
            if p.poll() is not None:
                logf.write(json.dumps(dict(time=time.strftime("%m-%d %H:%M:%S"), group=g, rc=p.returncode,
                                           hours=round((time.time() - t0) / 3600, 2))) + "\n")
                logf.flush()
                del running[g]
        while pending and len(running) < PARALLEL:
            g = pending.pop(0)
            running[g] = subprocess.Popen([sys.executable, me, "run_one", g], cwd=REPO, env=M.OQ._env(),
                                          stdout=open(OUT / ("run_%s.log" % g), "a", encoding="utf-8"), stderr=subprocess.STDOUT)
            logf.write(json.dumps(dict(time=time.strftime("%m-%d %H:%M:%S"), group=g, start=True)) + "\n")
            logf.flush()
        time.sleep(20)
    judge()
    report()


# ---------------------------------------------------------------- 4. measures
def sample_qids():
    S = _ctx()
    return [q["qid"] for r in S["sample"]["regions"] for q in S["qs"][r]]


def changes(gname):
    """KG changes a group made: [(qid, (s, r, o), kind, question, passages)]; kind = insert / relation (replace or merge).
    (A): step 2's (b) run, only the writes of the sample's questions."""
    out = []
    if gname == "A":
        want = set(sample_qids())
        qs = {q["qid"]: q for q in _jsonl(M.S2 / "questions_b.jsonl")}
        rdir = M.S2 / "runs" / M.run_name("b", "deeprefine")
        for r in _jsonl(rdir / "queries.jsonl"):
            if r["qid"] not in want:
                continue
            for w in r["writes"]:
                if w["op"] == "insert_edge" and w.get("outcome") == "added":
                    out.append((r["qid"], tuple(w["args"]), "insert", qs[r["qid"]]["question"], qs[r["qid"]]["original_chunk"]))
        for n in M.relation_notes(rdir):
            if n["qid"] in want:
                for u in n["relation_updates"]:
                    if u["mode"] in ("replace", "merge"):
                        out.append((n["qid"], (u["sub"], u["proposed"], u["obj"]), "relation", qs[n["qid"]]["question"],
                                    qs[n["qid"]]["original_chunk"]))
        return out
    rdir = OUT / "runs" / gname
    for r in _jsonl(rdir / "queries.jsonl"):
        qtext = dict(zip(r["batch_qids"], r["questions"]))
        passages = _batch_passages(r)
        for e in r["edits"]:
            if e["status"] != "ok":
                continue
            outcomes = e.get("write_outcomes") or []
            if "added" in outcomes:
                out.append((e["qid"], tuple(e["triple"]), "insert", qtext[e["qid"]], passages))
            for u in e.get("relation_updates") or []:
                if u["mode"] in ("replace", "merge"):
                    out.append((e["qid"], (u["sub"], u["proposed"], u["obj"]), "relation", qtext[e["qid"]], passages))
    return out


def _batch_passages(rec):
    """The batch's passages, rebuilt from the group's items (the record keeps only their count)."""
    if "_items" not in _CTX:
        _CTX["_items"] = {}
    g = rec["set"]
    if g not in _CTX["_items"]:
        _CTX["_items"][g] = {it["key"]: it for it in items(g)}
    return [t for _tid, t in _CTX["_items"][g][rec["qid"]]["passages"]]


def judge():
    """edit-v1 on 50 random changes per group (seed 2026) and on every change hitting a dev fact of the sample."""
    from qcover.generate.checks import norm
    from qcover.io import data as qdata
    from qcover.refine import edit_judge as E
    import text_grounded_generate as TG
    S = _ctx()
    text = qdata.load_retrieval_data("2wiki")["text_dict"]
    dev = {f["qid"]: f for f in M.facts() if f["split"] == "dev"}
    facts_in = [dev[q] for r in S["sample"]["regions"] for q in S["sample"]["fact_reg"].get(str(r), S["sample"]["fact_reg"].get(r, []))]
    fit = lambda x, y: bool(x) and bool(y) and (x in y or y in x)  # noqa: E731
    client, model, extra, att = TG.judge_client(OUT / "edit_judge")
    rows = []
    for gname in ("A",) + tuple(GROUPS):
        if gname != "A" and not (OUT / "runs" / gname / "summary.json").exists():
            continue
        ch = changes(gname)
        rng = np.random.default_rng(SEED)
        pick = sorted(rng.choice(len(ch), size=min(50, len(ch)), replace=False).tolist()) if ch else []
        its = [dict(key="%s|%d|%s" % (gname, i, "|".join(ch[i][1])), kind="sample", group=gname, qid=ch[i][0], change=ch[i][2],
                    edit="Insert the fact: (%s, %s, %s)" % ch[i][1], question=ch[i][3], passages=ch[i][4]) for i in pick]
        for f in facts_in:
            ms, _mr, mo = (norm(x) for x in f["gap"]["missing_fact"])
            for (qid, t, kind, _q, _p) in ch:
                a, b = norm(t[0]), norm(t[2])
                if (fit(ms, a) and fit(mo, b)) or (fit(ms, b) and fit(mo, a)):
                    its.append(dict(key="%s|hit|%s|%s" % (gname, f["qid"], "|".join(t)), kind="hit", group=gname, qid=f["qid"], change=kind,
                                    edit="Insert the fact: (%s, %s, %s)" % t, question=f["sentence"],
                                    passages=[text[t_] for t_ in f["passage_ids"] if t_ in text]))
        vs = M.A._pool(lambda it: E.judge_edit(client, model, extra, it), its)
        rows += [dict({k: v for k, v in it.items() if k != "passages"}, **v) for it, v in zip(its, vs)]
    att.close()
    M.TF._write_jsonl(OUT / "edit_judge.jsonl", rows)


def report():
    from qcover.refine.rag_eval import attempt_totals
    import text_grounded_generate as TG
    S = _ctx()
    info = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
    want = sample_qids()
    ej = _jsonl(OUT / "edit_judge.jsonl") if (OUT / "edit_judge.jsonl").exists() else []
    rin, rout = TG._price("QCOVER_REFINE")
    jin, jout = TG._price("QCOVER_JUDGE")
    smp = info["sample"]
    L = ["# 批量 refine 质量验证", "",
         "代码：`experiments/batch_refine.py`、`qcover.refine.batch`（prompt batch-v1 / batch-v1-direct）；结果在 `runs/refine/batch/`（git 忽略）。"
         "不修改 DeepRefine。只列数字，不作结论。", "",
         "## 0. 第一层区域与 B*", "",
         "先按要求计算连通的 CERT 区域（H_rel+lit，tree solver dp）：", "", "| B | 区域数 | 有三元组的 | 覆盖 |", "|---|---|---|---|"] + \
        ["| %d | %d | %d | %.4f |" % (r["B"], r["regions"], r["with_triples"], r["coverage"]) for r in info["first"]] + \
        ["", "去掉中枢后的图 G′ 有 2467 个连通分量（负荷 ≤ 30 的 2423 个，最大的一个负荷 22843），连通区域不可能少于 2467 个。"
         "因此第一层区域改为：负荷超过 B 的连通分量用 CERT（hybrid_partition，tree solver dp）划分，其余分量整个保留，按最小节点序号依次首次适配装入"
         "负荷 ≤ B 的箱子（一个箱子 = 一个区域，可由几个互不相连的分量组成；分量之间没有三元组，装箱不切断三元组）。B 在 20–80 中搜索，"
         "取有三元组的区域数最接近 1000 的：B* = %d（区域 %d 个，有三元组的 %d 个）。" % (info["B"], info["regions"], info["with_triples"]), "",
         "装箱后各 B 的有三元组区域数：" + "；".join("%d → %d" % (r["B"], r["with_triples"]) for r in info["grid"] if r["B"] % 5 == 0 or r["B"] == info["B"]) + "。", "",
         "(b) 的 11382 道题按焦点归入 B* 区域：每区域题数 最小 / 中位数 / 最大 = %d / %g / %d；分位数 p10 / p25 / p50 / p75 / p90 / p99 = %s；0 题区域 %d 个。" % (
             info["q_per_region"]["min"], info["q_per_region"]["median"], info["q_per_region"]["max"],
             " / ".join("%g" % x for x in info["q_per_region"]["q"]), info["q_per_region"]["zero"]), "",
         "## 2. 样本", "",
         "B* 区域中有 (b) 题的 %d 个；其中含 dev 可恢复缺失事实（事实所在实体节点）的 %d 个。样本 = 后者随机 %d 个 + 其余随机 %d 个（种子 %d），"
         "共 %d 道 (b) 题、%d 条区域三元组；样本区域中的 dev 可恢复缺失事实 %d 个。" % (
             smp["with_q"], smp["fact_side"], len(smp["fact"]), len(smp["random"]), SEED, info["sample_questions"], info["sample_triples"],
             sum(len(smp["fact_reg"].get(str(r), smp["fact_reg"].get(r, []))) for r in smp["regions"])), "",
         "## 3–4. 各组结果", "",
         "各组从 original KG 副本出发，按区域顺序累积写入；只接受插入与关系修正（单边限制 old_fact 规则，判定输入为该修改对应的题与该批段落）。"
         "(A) 取 step2 (b) 的已有结果中样本题的部分（其 KG 是全部 11382 题累积 refine 的结果）。"
         "判为不可答：batch 组为逐条判断中 answerable = false 的题占有判断的题；(A) 为 DeepRefine 第一步判为答不出（触发）。"
         "编辑精度：edit-v1 在该组全部改动（新增边与关系修正）中随机 50 条（种子 %d）。命中：改动中有一条边两端对应样本区域 dev 缺失事实的两端，"
         "且 edit-v1 对照该事实出处判为 correct。" % SEED, "",
         "调用（含重问）= 实际请求数：解析失败后的重问（同一输入换 draw）与「输入已变」的重问（同一区域前面的批写入后本批渲染出的输入变了，按新输入再问，"
         "同 check 模式）都计入。JSON 解析失败：调用级 = 解析失败的调用 / 调用；批级 = 重问用尽仍失败的批。", "",
         "| 组 | 批数 | 调用（含重问） | 输入已变而重问的批 | 输入 / 输出 token | JSON 解析失败：调用级 / 批级 | 逐条判断覆盖率 | 判为不可答 | 新增边 | 关系修正（替换 / 合并） | 编辑精度 正确 / 错误 / 无法判断 | 命中（写入 / 写入且正确） | 费用 $ |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    total_cost = 0.0
    for gname in ("A",) + tuple(GROUPS):
        sv = Counter(r["verdict"] for r in ej if r["group"] == gname and r["kind"] == "sample")
        hits = [r for r in ej if r["group"] == gname and r["kind"] == "hit"]
        hw, hc = len({r["qid"] for r in hits}), len({r["qid"] for r in hits if r["verdict"] == "correct"})
        if gname == "A":
            rdir = M.S2 / "runs" / M.run_name("b", "deeprefine")
            recs = [r for r in _jsonl(rdir / "queries.jsonl") if r["qid"] in set(want)]
            trig = sum(1 for r in recs if r["judgements"] and not r["judgements"][0])
            ch = changes("A")
            modes = Counter(c[2] for c in ch)
            rel = Counter(u["mode"] for n in M.relation_notes(rdir) if n["qid"] in set(want) for u in n["relation_updates"])
            cost = (sum(r["prompt_tokens"] for r in recs) * rin + sum(r["completion_tokens"] for r in recs) * rout) / 1e6
            L.append("| %s | %d 题 | %d | — | %.2fM / %.2fM | — | — | %d / %d（%.1f%%） | %d | %d / %d | %d / %d / %d | %d / %d | %.4f（step2 已付） |" % (
                GLAB[gname], len(recs), sum(r["llm_calls"] for r in recs), sum(r["prompt_tokens"] for r in recs) / 1e6,
                sum(r["completion_tokens"] for r in recs) / 1e6, trig, len(recs), 100 * trig / max(len(recs), 1), modes["insert"],
                rel["replace"], rel["merge"], sv["correct"], sv["incorrect"], sv["unknown"], hw, hc, cost))
            continue
        rdir = OUT / "runs" / gname
        if not (rdir / "summary.json").exists():
            L.append("| %s | 未运行 | | | | | | | | | | | |" % GLAB[gname])
            continue
        recs = _jsonl(rdir / "queries.jsonl")
        nq = sum(len(r["batch_qids"]) for r in recs)
        js = [j for r in recs for j in r["judgements"]]
        judged = [j for j in js if j]
        unans = sum(1 for j in judged if j["answerable"] is False)
        ch = changes(gname)
        modes = Counter(c[2] for c in ch)
        rel = Counter(u["mode"] for r in recs for u in r["relation_updates"])
        t = Counter()
        for p in (rdir / "llm_attempts.jsonl",):
            t.update(attempt_totals(p))
        tj = attempt_totals(rdir / "attempts.jsonl") if (rdir / "attempts.jsonl").exists() else Counter()
        cost = (t["prompt_tokens"] * rin + t["completion_tokens"] * rout + tj["prompt_tokens"] * jin + tj["completion_tokens"] * jout) / 1e6
        total_cost += cost
        direct = GROUPS[gname][0] == "batch-v1-direct"
        pf = sum(r.get("llm_parse_failed", 0) for r in recs)
        ncalls = sum(r["llm_calls"] for r in recs)
        L.append("| %s | %d | %d | %d | %.2fM / %.2fM | %d / %d（%.1f%%）；%d / %d | %s | %s | %d | %d / %d | %d / %d / %d | %d / %d | %.4f |" % (
            GLAB[gname], len(recs), t["calls"], sum(1 for r in recs if r.get("reproposed")), t["prompt_tokens"] / 1e6, t["completion_tokens"] / 1e6,
            pf, ncalls, 100 * pf / max(ncalls, 1), sum(1 for r in recs if r["parse_status"] != "ok"), len(recs),
            "不适用" if direct else "%d / %d（%.1f%%）" % (len(judged), nq, 100 * len(judged) / max(nq, 1)),
            "不适用" if direct else "%d / %d（%.1f%%）" % (unans, len(judged), 100 * unans / max(len(judged), 1)),
            modes["insert"], rel["replace"], rel["merge"], sv["correct"], sv["incorrect"], sv["unknown"], hw, hc, cost))
    L += batch_shape_section() + strata_section(ej, want)
    te = attempt_totals(OUT / "edit_judge" / "attempts.jsonl") if (OUT / "edit_judge" / "attempts.jsonl").exists() else Counter()
    ce = (te["prompt_tokens"] * jin + te["completion_tokens"] * jout) / 1e6
    L += ["", "edit-v1（精度与命中）：调用 %d，费用 $%.4f。本次合计（(B)–(H) 与 edit-v1；(A) 在 step2 中已付）：$%.4f。"
          "批量组的费用含 refine 调用与关系修正判定；DeepSeek V4.1 Flash，按 .env 价格，只计未命中缓存的调用。" % (te["calls"], ce, total_cost + ce), ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "quality.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


KIND_LAB = {"cert": "大分量的连通区域", "packed": "小分量拼成的区域"}


def batch_shape_section():
    """(E) vs (H) (and (G)): regions, input triples and passages per batch."""
    L = ["", "## 每批的输入：(E)、(G)、(H)", "", "| 组 | 批数 | 每批区域数 均值 / 中位数 / 最大 | 每批输入三元组 均值 / 中位数 / 最大 | 每批段落 均值 / 中位数 / 最大 |",
         "|---|---|---|---|---|"]
    for g in ("E", "G", "H"):
        its = items(g)
        nr = np.asarray([len(it["meta"].get("regions", [it["meta"].get("region")])) for it in its])
        ne = np.asarray([len(it["edges"]) for it in its])
        npg = np.asarray([len(it["passages"]) for it in its])
        f = lambda x: "%.1f / %g / %d" % (x.mean(), np.median(x), x.max())  # noqa: E731
        L.append("| %s | %d | %s | %s | %s |" % (GLAB[g], len(its), f(nr), f(ne), f(npg)))
    return L + [""]


def qid_kinds():
    """qid -> region kind of its focus (the (b) questions of the sample, the (d) questions of (G)); fact qid -> kind."""
    S = _ctx()
    out = {}
    for r in S["sample"]["regions"]:
        for q in S["qs"][r]:
            out[q["qid"]] = S["kinds"][r]
    for q in d_questions(S):
        out[q["qid"]] = S["kinds"][q["bstar"]]
    fr = S["sample"]["fact_reg"]
    for r in S["sample"]["regions"]:
        for f in fr.get(str(r), fr.get(r, [])):
            out[f] = S["kinds"][r]
    return out


def strata_section(ej, want):
    """Every group's measures by the region kind of the question (edits: of their question; hits: of the fact)."""
    S = _ctx()
    kind = qid_kinds()
    L = ["## 分层：大分量的连通区域 / 小分量拼成的区域", "",
         "样本 100 个区域中：大分量的连通区域 %d 个，小分量拼成的区域 %d 个。题、逐条判断、改动按其题目焦点所在区域分层，命中按缺失事实所在区域；"
         "调用、token、解析失败按批计，批内全部题在同一类区域时计入该类，跨两类的批计入「混合」（(G)(H) 的批可能跨区域）。" % (
             sum(1 for r in S["sample"]["regions"] if S["kinds"][r] == "cert"), sum(1 for r in S["sample"]["regions"] if S["kinds"][r] == "packed")), "",
         "| 组 | 区域类型 | 题数 | 批数（调用 / 输入 / 输出 token；解析失败批） | 逐条判断覆盖率 | 判为不可答 | 新增边 | 关系修正（替换 / 合并） | 编辑精度 正确 / 错误 / 无法判断 | 命中（写入 / 写入且正确） |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for gname in ("A",) + tuple(GROUPS):
        if gname != "A" and not (OUT / "runs" / gname / "summary.json").exists():
            continue
        ch = changes(gname)
        if gname == "A":
            rdir = M.S2 / "runs" / M.run_name("b", "deeprefine")
            recs = [r for r in _jsonl(rdir / "queries.jsonl") if r["qid"] in set(want)]
            notes = [n for n in M.relation_notes(rdir) if n["qid"] in set(want)]
        else:
            recs = _jsonl(OUT / "runs" / gname / "queries.jsonl")
        for k in ("cert", "packed", "mixed"):
            if gname == "A":
                if k == "mixed":
                    continue
                rs = [r for r in recs if kind.get(r["qid"]) == k]
                nq = len(rs)
                trig = sum(1 for r in rs if r["judgements"] and not r["judgements"][0])
                cov, una = "—", "%d / %d（%.1f%%，触发）" % (trig, nq, 100 * trig / max(nq, 1))
                batches = "%d 题（%d / %.2fM / %.2fM）" % (nq, sum(r["llm_calls"] for r in rs), sum(r["prompt_tokens"] for r in rs) / 1e6,
                                                        sum(r["completion_tokens"] for r in rs) / 1e6)
                rel = Counter(u["mode"] for n in notes if kind.get(n["qid"]) == k for u in n["relation_updates"])
            else:
                bk = []
                for r in recs:
                    ks = {kind.get(q) for q in r["batch_qids"]}
                    bk.append(ks.pop() if len(ks) == 1 else "mixed")
                rs = [r for r, b in zip(recs, bk) if b == k]
                if k == "mixed" and not rs:
                    continue
                qids = [q for r in recs for q in r["batch_qids"] if kind.get(q) == k] if k != "mixed" else []
                nq = len(qids)
                batches = "%d（%d / %.2fM / %.2fM；%d）" % (len(rs), sum(r["llm_calls"] for r in rs), sum(r["prompt_tokens"] for r in rs) / 1e6,
                                                         sum(r["completion_tokens"] for r in rs) / 1e6, sum(1 for r in rs if r["parse_status"] != "ok"))
                if k == "mixed":
                    L.append("| %s | 混合 | — | %s | | | | | | |" % (GLAB[gname], batches))
                    continue
                js = [j for r in recs for j in r["judgements"] if j and kind.get(j["qid"]) == k]
                direct = GROUPS[gname][0] == "batch-v1-direct"
                cov = "不适用" if direct else "%d / %d（%.1f%%）" % (len(js), nq, 100 * len(js) / max(nq, 1))
                una = "不适用" if direct else "%d / %d（%.1f%%）" % (sum(1 for j in js if j["answerable"] is False), len(js),
                                                                  100 * sum(1 for j in js if j["answerable"] is False) / max(len(js), 1))
                rel = Counter(u["mode"] for r in recs for u in r["relation_updates"] if kind.get(u.get("qid")) == k)
            ins = sum(1 for c in ch if c[2] == "insert" and kind.get(c[0]) == k)
            sv = Counter(r["verdict"] for r in ej if r["group"] == gname and r["kind"] == "sample" and kind.get(r["qid"]) == k)
            hits = [r for r in ej if r["group"] == gname and r["kind"] == "hit" and kind.get(r["qid"]) == k]
            L.append("| %s | %s | %d | %s | %s | %s | %d | %d / %d | %d / %d / %d | %d / %d |" % (
                GLAB[gname], KIND_LAB[k], nq, batches, cov, una, ins, rel["replace"], rel["merge"], sv["correct"], sv["incorrect"],
                sv["unknown"], len({r["qid"] for r in hits}), len({r["qid"] for r in hits if r["verdict"] == "correct"})))
    return L + ["", "编辑精度为每组 50 条抽样按区域类型拆开的结果，各层样本数不同。", ""]


if __name__ == "__main__":
    arg = sys.argv[1]
    if arg == "run_one":
        run_group(sys.argv[2])
    else:
        {"plan": plan, "estimate": estimate, "run": run_all, "judge": judge, "report": report}[arg]()
