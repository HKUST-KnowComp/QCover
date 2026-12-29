"""The finished refined graphs with the source passages of their new nodes corrected (qcover.refine.node_source): QCover,
DeepRefine and GraphRefine on the four datasets, and QCover on HotpotQA's re-extracted KG (the B = 111 pilot). Offline: no
refinement is run again and no edit changes.

    PYTHONPATH=src:third_party:experiments python experiments/node_source_fix.py graphs           # -> runs/node_source_fix/<method>/<dataset>/export
    ... node_source_fix.py check | validate                                                       # every graph against its source export; DeepRefine's rule on QCover's edits
    QCOVER_OFFLINE=1 DQ_SETTING=locomo ... node_source_fix.py replay <temporary directory>        # the fixed write-back code against the corrected graph (LoCoMo)
    ... node_source_fix.py eval | post | stats | report                                           # the pilot's HippoRAG / HippoRAG2 again

graphs: which edit created a node is read from the run's records (the first write that added it). Only kg.pkl is written
(file_id of new nodes, their Source edges); the lists, vectors and indexes are hard links to the source export's files.
eval: the pilot's job command on the corrected graph, one job at a time; its reader correction and equiv-v1 in an own store.
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
from qcover.refine import node_source as NS  # noqa: E402

RUNS = REPO / "runs"
OUT, REP = RUNS / "node_source_fix", config.reports_dir() / "paper" / "node_source_fix.md"
ENC = "Qwen/Qwen3-Embedding-0.6B"
DS = ("2wiki", "hotpotqa", "musique", "locomo")
KG = {"2wiki": "2wikimultihopqa", "hotpotqa": "hotpotqa", "musique": "musique", "locomo": "locomo", "hotpotqa_rx": "hotpotqa"}
RX = RUNS / "reextract_hotpotqa" / "V4-B111"
V = {"2wiki": (RUNS / "heldout/2wiki/V4-500/sample.json", RUNS / "v4cap/2wiki/V4c", "V4c"), "hotpotqa": (RUNS / "heldout/hotpotqa/V4-472/sample.json", RUNS / "heldout/hotpotqa/V4-472/V4d", "V4d"),
     "musique": (RUNS / "musique/full/V4-500/sample.json", RUNS / "musique/full/V4-500/V4d", "V4d"), "locomo": (RUNS / "locomo/planB/V4-500B/sample.json", RUNS / "locomo/planB/V4-500B/V4d", "V4d"),
     "hotpotqa_rx": (RX / "sample.json", RX / "V4d", "V4d")}
GR = {"2wiki": RUNS / "graphrefine/2wiki/full", "hotpotqa": RUNS / "graphrefine/hotpotqa/full", "musique": RUNS / "musique/full/graphrefine/musique/full", "locomo": RUNS / "locomo/full/graphrefine/locomo/full"}
DR = {ds: RUNS / "deeprefine_full" / ds / "q" for ds in DS}
JOBS = [("qcover", ds) for ds in DS] + [(m, ds) for m in ("deeprefine", "graphrefine") for ds in DS]   # the re-extracted pilot graph (Appendix O) is not part of this release


def jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def source_export(method, ds):
    return {"qcover": lambda: V[ds][1] / "export_fixed", "deeprefine": lambda: DR[ds] / "runs/bench_deeprefine/export_clean", "graphrefine": lambda: GR[ds] / "export_fixed"}[method]()


def out_dir(method, ds):
    return OUT / method / ds / "export"


def original(ds):
    """The graph the method started from (its nodes are not new)."""
    import locomo_full  # noqa: F401  -- registers locomo (with its extraction record)
    import musique_full  # noqa: F401  -- registers musique
    from qcover.io import data as qdata
    from qcover.refine import export as EX
    if ds == "hotpotqa_rx":
        return EX.load_export(RUNS / "reextract/hotpotqa/export", kg_name=KG[ds], encoder_model=ENC)
    return qdata.load_retrieval_data(ds, verify=False)


def last_records(p):
    out = {}
    for r in jsonl(p):
        out[r["qid"]] = r
    return list(out.values())


# ---------------------------------------------------------------- {new node: file_id}, by the method's rule
def qcover_sources(ds, text, new):
    """new: {name: node}. The first added write that names the node; the passage its edit cites."""
    reg = json.loads(V[ds][0].read_text(encoding="utf-8"))["reg"]
    out, how = {}, Counter()
    for r in last_records(V[ds][1] / "runs" / V[ds][2] / "queries.jsonl"):
        ps = None
        for w in r["writes"]:
            if w["op"] != "insert_edge" or w.get("outcome") != "added":
                continue
            for name in (str(w["args"][0]), str(w["args"][2])):
                if name in new and new[name] not in out:
                    ps = ps or [(t, text[t]) for t in reg[str(r["meta"]["region"])]["passages"]]
                    out[new[name]] = NS.evidence_source(r["edits"][w["edit"]], ps)
                    how["cited passage" if out[new[name]] else "none"] += 1
    return out, how


def deeprefine_sources(ds, text, new, kg0):
    chunk = {q["qid"]: q["original_chunk"] for q in jsonl(DR[ds] / "questions_bench.jsonl")}
    index = NS.text_index(text)
    file0 = {str(a["id"]): a.get("file_id") for _n, a in kg0.nodes(data=True) if a.get("type") != "passage"}
    out, how, names = {}, Counter(), {}
    for r in last_records(DR[ds] / "runs/bench_deeprefine/queries.jsonl"):
        ids = None
        for w in r["writes"]:
            for e in [w] if w["op"] == "insert_edge" else w.get("effects") or []:
                if e["op"] != "insert_edge" or e.get("outcome") != "added":
                    continue
                s, rel, o = map(str, e["args"])
                for a, b in ((s, o), (o, s)):
                    if a in file0 or a in names:
                        continue
                    f = None
                    if w["op"] == "replace_node":                               # a renamed node: the replaced node's passages
                        old = str(w["args"][0])
                        f, tier = file0.get(old) or names.get(old), "replaced node's"
                    if not f:
                        ids = NS.context_passages(chunk[r["qid"]], index) if ids is None else ids
                        f, tier = NS.context_source(a, rel, b, ids, text)
                    names[a] = f
                    if a in new:
                        out[new[a]] = f
                        how[tier] += 1
    return out, how


def graphrefine_sources(ds, new_nodes):
    import graphrefine as G
    inp = G.kg_inputs(ds)
    last = {}
    for r in jsonl(GR[ds] / "calls.jsonl"):
        last[r["key"]] = r
    dec = {}
    for i, *_x in inp["rows"]:
        r = last.get("e%d" % i)
        dec[i] = G.parse(r["raw"])[1] if r and r["status"] == "ok" else None
    final, new, _c = G.assemble(inp, dec)
    assert set(new) == set(new_nodes), (ds, len(new), len(new_nodes))
    src = G.new_node_sources(inp, final, new)
    first = {}
    for i, _op, a, _r, b in final:
        for x in (a, b):
            if x in new:
                first.setdefault(x, i)
    return src, Counter("judged triple's" if inp["sources"][first[n]] else "no source record" for n in new)


def validate():
    """DeepRefine's rule (context_source) on QCover's new nodes, whose edits cite a passage: how often it picks that one."""
    res = {}
    for ds in DS:
        d0 = original(ds)
        text, old = d0["text_dict"], set(d0["node_list"])
        with open(source_export("qcover", ds) / "kg.pkl", "rb") as fh:
            kg = pickle.load(fh)
        new = {str(a["id"]) for n, a in kg.nodes(data=True) if a.get("type") != "passage" and n not in old}
        reg = json.loads(V[ds][0].read_text(encoding="utf-8"))["reg"]
        c, done = Counter(), set()
        for r in last_records(V[ds][1] / "runs" / V[ds][2] / "queries.jsonl"):
            ps = reg[str(r["meta"]["region"])]["passages"]
            for w in r["writes"]:
                if w["op"] != "insert_edge" or w.get("outcome") != "added":
                    continue
                s_, rel, o_ = map(str, w["args"])
                for a, b in ((s_, o_), (o_, s_)):
                    if a in new and a not in done:
                        done.add(a)
                        want = NS.evidence_source(r["edits"][w["edit"]], [(t, text[t]) for t in ps])
                        c[NS.context_source(a, rel, b, ps, text)[0] == want] += 1
        res[ds] = dict(right=c[True], n=sum(c.values()))
        print(ds, res[ds], "%.1f%%" % (100 * c[True] / sum(c.values())), flush=True)
    (OUT / "validate.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- corrected graphs
def correct(method, ds):
    from qcover.refine import state as S
    src, out = source_export(method, ds), out_dir(method, ds)
    if (out / "MANIFEST.json").exists():
        print(method, ds, "exists")
        return
    d0 = original(ds)
    kg0, old = d0["KG"], set(d0["node_list"])
    with open(src / "kg.pkl", "rb") as fh:
        kg = pickle.load(fh)
    new = {n: str(a["id"]) for n, a in kg.nodes(data=True) if a.get("type") != "passage" and n not in old}
    by = {v: k for k, v in new.items()}
    assert len(by) == len(new)
    text = d0["text_dict"]
    sources, how = {"qcover": lambda: qcover_sources(ds, text, by), "deeprefine": lambda: deeprefine_sources(ds, text, by, kg0), "graphrefine": lambda: graphrefine_sources(ds, new)}[method]()
    assert set(sources) == set(new), (method, ds, len(set(new) - set(sources)))
    was = Counter("none" if not kg.nodes[n].get("file_id") else "same" if kg.nodes[n]["file_id"] == sources[n] else "other" for n in new)
    changed = NS.set_sources(kg, sources)
    tmp = out.with_name("export.tmp")
    subprocess.run(["rm", "-rf", str(tmp)], check=True)
    (tmp / "precompute").mkdir(parents=True)
    for f in (src / "precompute").iterdir():
        os.link(f, tmp / "precompute" / f.name)
    with open(tmp / "kg.pkl", "wb") as fh:
        pickle.dump(kg, fh, protocol=pickle.HIGHEST_PROTOCOL)
    info = dict(json.loads((src / "export.json").read_text(encoding="utf-8")), source_passages_of=str(src), new_nodes=len(new), new_nodes_changed=changed, rule=dict(how), before=dict(was))
    (tmp / "export.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    S.write_manifest(tmp, ["kg.pkl", "export.json"] + ["precompute/" + f.name for f in sorted((tmp / "precompute").iterdir())])
    tmp.rename(out)
    print(method, ds, "new %d, changed %d," % (len(new), changed), "rule", dict(how), "| before", dict(was), flush=True)


def check():
    """Nodes, relation edges, lists, vectors and indexes as the source export's; only new nodes' file_id and Source edges differ."""
    from qcover.refine import export as EX
    res = {}
    for m, ds in JOBS:
        src, out = source_export(m, ds), out_dir(m, ds)
        d0 = original(ds)
        old = set(d0["node_list"])
        a, b = (EX.load_export(p, kg_name=KG[ds], encoder_model=ENC) for p in (src, out))
        A, B = a["KG"], b["KG"]
        rel = lambda g: {(u, v): tuple(sorted(x.items())) for u, v, x in g.edges(data=True) if x.get("type") != "Source"}  # noqa: E731
        sou = lambda g, new: {(u, v): tuple(sorted(x.items())) for u, v, x in g.edges(data=True) if x.get("type") == "Source" and (u not in old and g.nodes[u]["type"] != "passage") == new}  # noqa: E731, B023
        strip = lambda g: {n: {k: v for k, v in x.items() if k != "file_id" or n in old or x["type"] == "passage"} for n, x in g.nodes(data=True)}  # noqa: E731, B023
        pa = {p.name: p.stat().st_ino for p in (src / "precompute").iterdir()}
        pb = {p.name: p.stat().st_ino for p in (out / "precompute").iterdir()}
        new = [n for n in b["node_list"] if n not in old]
        res["%s|%s" % (m, ds)] = r = dict(
            nodes_equal=strip(A) == strip(B), node_order_equal=list(A.nodes) == list(B.nodes), relation_edges_equal=rel(A) == rel(B), old_source_edges_equal=sou(A, False) == sou(B, False),
            precompute_same_files=pa == pb, problems=EX.validate(b),
            new_sources_match=all({v for _u, v, x in B.out_edges(n, data=True) if x["type"] == "Source"} == set(NS.split_ids(B.nodes[n].get("file_id"))) for n in new),
            passages_known=all(t in b["text_dict"] for n in new for t in NS.split_ids(B.nodes[n].get("file_id"))),
            new=len(new), changed=sum(A.nodes[n].get("file_id") != B.nodes[n].get("file_id") for n in new), no_passage=(sum(not A.nodes[n].get("file_id") for n in new), sum(not B.nodes[n].get("file_id") for n in new)),
            several=sum(len(NS.split_ids(B.nodes[n].get("file_id"))) > 1 for n in new))
        ok = all(r[k] for k in ("nodes_equal", "node_order_equal", "relation_edges_equal", "old_source_edges_equal", "precompute_same_files", "new_sources_match", "passages_known")) and not r["problems"]
        print(m, ds, "OK" if ok else "FAILED", json.dumps(r), flush=True)
        assert ok
    (OUT / "check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- the fixed code, run again from the call cache (LoCoMo)
def replay(tmp):
    """QCover's and DeepRefine's LoCoMo refinement with the current code, offline: same edits and graph as the stored runs,
    and the file_id of every node as in the corrected graphs."""
    import chain_check as C
    tmp = Path(tmp)
    assert not tmp.exists() and os.environ.get("QCOVER_OFFLINE") and os.environ.get("DQ_SETTING") == "locomo"
    tmp.mkdir(parents=True)
    import locomo_b  # noqa: F401  -- plan B
    import locomo_full as LF

    def compare(name, run, method, stored):
        with open(run / "export" / "kg.pkl", "rb") as fh:
            a = pickle.load(fh)
        with open(out_dir(method, "locomo") / "kg.pkl", "rb") as fh:
            b = pickle.load(fh)
        fid = lambda g: {n: x.get("file_id") for n, x in g.nodes(data=True)}  # noqa: E731
        kind = lambda g, t: {(u, v): x.get("relation") for u, v, x in g.edges(data=True) if (x.get("type") == "Source") == t}  # noqa: E731
        fa, fb = fid(a), fid(b)
        key = ("qid", "writes") if method == "deeprefine" else ("qid", "edits", "relation_updates")
        drop = lambda r: json.dumps([r[k] if k != "writes" else [(w["op"], w["args"], w["outcome"]) for w in r[k]] for k in key], sort_keys=True)  # noqa: E731
        x, y = ([drop(r) for r in last_records(p / "queries.jsonl")] for p in (stored, run))
        print(name, "records equal", x == y, len(x), "| relation edges equal", kind(a, False) == kind(b, False), "| file_id equal", fa == fb, "differ", sum(fa.get(n) != fb.get(n) for n in set(fa) | set(fb)), "of", len(fb),
              "| Source edges equal", kind(a, True) == kind(b, True), flush=True)
    with C.NetGuard() as g:
        A = LF.v4_patch()
        stored = LF.rdir("V4-100")
        A.OUT, A.spent = tmp / "qcover", lambda sc="v2": 0.0
        compare("QCover", A.stage_refine(LF.G), "qcover", stored)
        _HF, M = LF.q_setup()
        import shutil
        S2 = tmp / "deeprefine"
        S2.mkdir()
        shutil.copy2(DR["locomo"] / "questions_bench.jsonl", S2 / "questions_bench.jsonl")
        M.S2 = S2
        M.DATASET = "locomo"
        M.refine_one("bench", "deeprefine", step=2)
        compare("DeepRefine", S2 / "runs" / "bench_deeprefine", "deeprefine", DR["locomo"] / "runs/bench_deeprefine")
    print("network attempts", g.calls)


# ---------------------------------------------------------------- the pilot's HippoRAG / HippoRAG2 on the corrected graph
HIPPO = ("HippoRAGRetriever", "HippoRAG2Retriever")
PILOT = OUT / "pilot_eval"


def pilot_dir(rt):
    return PILOT / ("bench@10_%s" % rt)


def evaluate():
    import batch_nq as N
    import ext_eval as X
    try:
        import reextract_hotpotqa as RH
    except ImportError:
        raise SystemExit("the DeepSeek-V4.1-Flash re-extraction experiments (Appendix O) are not part of this release")
    import retrieval_budget as RB
    for rt in HIPPO:
        d, t0 = pilot_dir(rt), time.time()
        cmd = RH.job_cmd("rxq", "@10", 10, rt)
        cmd[cmd.index("--data") + 1], cmd[cmd.index("--out") + 1] = str(out_dir("qcover", "hotpotqa_rx")), str(d)
        while True:
            if not N.eval_ok(d):
                d.mkdir(parents=True, exist_ok=True)
                with open(d / "stdout.log", "a", encoding="utf-8") as fh:
                    rc = subprocess.run(cmd, cwd=REPO, env=X._env(), stdout=fh, stderr=subprocess.STDOUT).returncode
                if not N.eval_ok(d):
                    raise SystemExit("evaluation %s: errors or a 402 (rc %s); see %s" % (rt, rc, d))
            if not RB.needs_rerun(d, (rt,)):
                break
            print("rerun", rt, RB.strip_failed(d, (rt,)), flush=True)
        print("eval %s %.0f s" % (rt, time.time() - t0), flush=True)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "post"], cwd=REPO, check=True, env=dict(os.environ, DQ_SETTING="hotpotqa"))
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "stats"], cwd=REPO, check=True, env=dict(os.environ, DQ_SETTING="hotpotqa", QCOVER_OFFLINE="1"))


def post():
    import batch_nq as N
    import pooled as P
    from qcover.refine import guard_eval as GE
    N.stage_post(("hotpotqa",), root=PILOT / "post", sets=[(10, (rt,), P.drop_failed(GE.read_results(pilot_dir(rt) / "results.jsonl"), [rt])[0]) for rt in HIPPO])


def stats():
    """Re-extracted + QCover before and after the correction (Subgraph and ToG: the pilot's outputs, not affected), against
    the re-extracted KG; seen / unseen / all, aggregates only."""
    import batch_nq as N
    import chain_check as C
    import four_retrievers as FR
    import heldout_hotpot as HP
    import numpy as np
    import pooled as P
    try:
        import reextract_hotpotqa as RH
    except ImportError:
        raise SystemExit("the DeepSeek-V4.1-Flash re-extraction experiments (Appendix O) are not part of this release")
    from qcover.refine import guard_eval as GE
    from qcover.refine.rag_eval import attempt_totals
    rts = list(RH.RTS4)
    with C.NetGuard() as g:
        cx, _get = FR.rows_hotpot()
        for root in (RH.POST, PILOT / "post"):
            cx.fix.update(N.n1_fixes(root))
            cx.jd.update(N.n1_judged(root))
        rows = {"rx": RH.rows("rx", "@10", rts, cx), "old": RH.rows("rxq", "@10", rts, cx)}
        parts = [GE.read_results((pilot_dir(rt) if rt in HIPPO else RH.eval_dir("rxq", "@10", rt)) / "results.jsonl") for rt in rts]
        rows["new"] = cx.corr({q: {k: v for p in reversed(parts) for k, v in p[q].items()} for q in parts[0]}, "rxq corrected @10")
        sc_all = {k: P.scores_dropped(v, rts, cx.right(10))[0] for k, v in rows.items()}
        sp = HP.split()
        ids = {"seen": set(sp["A"]), "unseen": set(sp["B"])}
        ids["all"] = ids["seen"] | ids["unseen"]
        res = {}
        for f, qs in ids.items():
            sc = {k: {q: v for q, v in s.items() if q in qs} for k, s in sc_all.items()}
            res[f] = dict(kgs={k: dict(n=len(x), f1=100 * float(np.mean(list(P.pooled(x, "f1").values()))), per=[100 * float(np.mean([v[rt]["f1"] for v in x.values()])) for rt in rts]) for k, x in sc.items()}, cmp={})
            for a, b in (("new", "old"), ("new", "rx"), ("old", "rx")):
                c = FR.stats(sc, a, b, rts)
                c["by_rt"] = {rt: FR.stats({k: {q: {rt: v[rt]} for q, v in sc[k].items()} for k in (a, b)}, a, b, [rt]) for rt in rts}
                res[f]["cmp"]["%s - %s" % (a, b)] = c
    cost = {}
    for p in sorted(PILOT.rglob("attempts.jsonl")):
        t = attempt_totals(p)
        pr = (0.20, 0.60) if "equiv" in str(p) else (0.02, 0.04)
        cost[str(p.relative_to(PILOT))] = dict(calls=t["calls"], cached=t.get("cached", 0), inp=t["prompt_tokens"], out=t["completion_tokens"], usd=(t["prompt_tokens"] * pr[0] + t["completion_tokens"] * pr[1]) / 1e6)
    (OUT / "pilot_stats.json").write_text(json.dumps(dict(res=res, rts=rts, missing={k: v for k, v in cx.missing.items() if v}, cost=cost, net=g.calls), indent=1), encoding="utf-8")
    for f, r in res.items():
        print(f, {k: (v["n"], round(v["f1"], 2), [round(x, 2) for x in v["per"]]) for k, v in r["kgs"].items()})
        for k, c in r["cmp"].items():
            print("  ", k, "%+.2f [%+.2f, %+.2f] p %.4f" % (c["mean"], c["lo"], c["hi"], c["perm"]), {rt: ("%+.2f" % x["mean"], round(x["perm"], 4)) for rt, x in c["by_rt"].items()})
    print("cost", {k: round(v["usd"], 4) for k, v in cost.items()}, "missing", {k: v for k, v in cx.missing.items() if v})


def report():
    C, P = json.loads((OUT / "check.json").read_text(encoding="utf-8")), json.loads((OUT / "pilot_stats.json").read_text(encoding="utf-8"))
    A = json.loads((OUT / "validate.json").read_text(encoding="utf-8"))
    T = {"2wiki": "2Wiki", "hotpotqa": "HotpotQA", "musique": "MuSiQue", "locomo": "LoCoMo", "hotpotqa_rx": "HotpotQA 重抽 KG（pilot，B = 111）"}
    M = {"qcover": "QCover", "deeprefine": "DeepRefine", "graphrefine": "GraphRefine"}
    pv = lambda p: "p < 0.001" if p < 0.001 else "p = %.3f" % p  # noqa: E731
    L = ["# 新节点来源段落的修复", "", "代码：`src/qcover/refine/node_source.py`（规则）、`experiments/node_source_fix.py`（修正已有的图、核对、重评）。修正后的图在 `runs/node_source_fix/`（不入库）。", "",
         "**问题**：编辑新建节点时，来源段落（`file_id`）照抄边另一端的节点，不管证据在哪里。HippoRAG 按它给段落打分，HippoRAG2 使用由它生成的 Source 边，两者都受影响；Subgraph 和 ToG 不受影响。原因分析见 `reports/paper/review_checks.md`。", "",
         "**现状**：代码已修复，13 张图已离线修正并核对。没有重跑 refinement，编辑内容没有变。主表四个数据集的 HippoRAG / HippoRAG2 还没有重评，所以 **Table 1 和显著性检验仍是修复前的数字**。", "",
         "## 1. 规则", "", "| 方法 | 新节点的来源段落 |", "|---|---|", "| QCover | 该编辑引用的证据段落 |",
         "| DeepRefine：插入 | 该题上下文中提到这个实体的段落（优先同时提到边另一端的；没有整名匹配时，取用词重合最多的）。一个词都匹配不到时，记该题的全部上下文段落 |", "| DeepRefine：replace_node | 沿用被替换节点的来源段落 |",
         "| GraphRefine | 被判断三元组的来源段落（有多段时取提到该实体的）。三元组没有来源记录的，保持照抄另一端 |", "",
         "- DeepRefine 的规则用 QCover 的编辑检验过（它们有真实的引用段落；`node_source_fix.py validate`）：选对段落的比例为 %s。" % "、".join("%s %.1f%%" % (T[d], 100 * A[d]["right"] / A[d]["n"]) for d in DS),
         "- 一个节点可以有多个来源：`file_id` 用逗号分隔，导出时每个来源各建一条 Source 边。", "", "**可直接放进论文附录的说明**", "",
         "> When an edit creates a new entity, we record its source passage using the best information each method provides: for QCover, the passage cited by the edit; for DeepRefine, whose edits cite no passage, the passage in the question's context that mentions the entity (or all context passages if none does); and for GraphRefine, the source passage of the judged triple.", "",
         "## 2. 代码位置", "", "| 文件 | 改动 |", "|---|---|", "| `src/qcover/refine/node_source.py` | 新增：三种规则，以及修改已导出图的函数 |",
         "| `src/qcover/refine/single_edge.py` | `_insert_edge` 写入后，把新节点的来源改为调用方给出的段落；`_replace_node` 沿用旧节点的来源。DeepRefine 的原代码（`third_party`）没有改 |",
         "| `src/qcover/refine/batch.py` | QCover 每次写入前，传入该编辑引用的段落 |", "| `src/qcover/refine/export.py` | 支持一个节点有多个来源 |", "| `experiments/two_level.py` | DeepRefine 运行时启用上下文规则 |", "| `experiments/graphrefine.py` | `write_back` 改用 `new_node_sources`（GraphRefine 有自己的写回代码） |",
         "| `tests/unit/test_node_source.py` | 新增测试 |", "", "QCover 和 DeepRefine 共用 `single_edge.py` 这一套写回，GraphRefine 是单独的一套。", "",
         "## 3. 修正后的图", "", "| 方法 | 数据集 | 新节点 | 来源被改正 | 原来没有来源 → 现在 | 有多个来源 |", "|---|---|---|---|---|---|"]
    for m, ds in JOBS:
        r = C["%s|%s" % (m, ds)]
        L.append("| %s | %s | %s | %s（%.0f%%） | %s → %d | %d |" % (M[m], T[ds], "{:,}".format(r["new"]), "{:,}".format(r["changed"]), 100 * r["changed"] / r["new"], "{:,}".format(r["no_passage"][0]), r["no_passage"][1], r["several"]))
    L += ["", "LoCoMo 上，DeepRefine 有 87 个新节点在上下文里一个词都匹配不到；其中多数题只有一段上下文，所以记为多个来源的只有 17 个。GraphRefine 没有来源记录的三元组只涉及 1 个新节点，保持原样。", "",
          "**核对**（13 张图全部通过）", "", "- 节点、节点顺序、关系边、原有节点的来源和 Source 边，都与修正前相同；向量、索引、列表是同一份文件。", "- 变化只有新节点的 `file_id` 和对应的 Source 边。",
          "- 在 LoCoMo 上，用修复后的代码从调用缓存重放 QCover（499 批）和 DeepRefine（500 题）的精炼：编辑记录和关系边与原运行一致，所有节点的来源与离线修正的图一致。", "",
          "## 4. 重评：重抽 HotpotQA + QCover（B = 111）", "", "只重评 HippoRAG 和 HippoRAG2；Subgraph 和 ToG 沿用原结果。读者修正后 F1，topN 10。", "", "| 检索器 | 题集 | 重抽 KG | + QCover，修复前 | + QCover，修复后 | 修复后 − 修复前 | 修复后 − 重抽 KG |", "|---|---|---|---|---|---|---|"]
    for lab, i in (("HippoRAG", 2), ("HippoRAG2", 3), ("四检索器平均", None)):
        for f, fl in (("seen", "seen"), ("unseen", "unseen"), ("all", "全部")):
            r = P["res"][f]
            v = [r["kgs"][k]["f1"] if i is None else r["kgs"][k]["per"][i] for k in ("rx", "old", "new")]
            c = [r["cmp"][k] if i is None else r["cmp"][k]["by_rt"][P["rts"][i]] for k in ("new - old", "new - rx")]
            L.append("| %s | %s | %.2f | %.2f | %.2f | %+.2f（%s） | %+.2f（%s） |" % (lab, fl, *v, c[0]["mean"], pv(c[0]["perm"]), c[1]["mean"], pv(c[1]["perm"])))
    usd = sum(v["usd"] for v in P["cost"].values())
    r = C["qcover|hotpotqa_rx"]
    L += ["", "**修复对这次运行没有可检测的影响**，“重抽后再跑 QCover 没有提升”的结论不变。原因可能是这张图上本来就有 %.0f%% 的新节点指向正确段落，而 LoCoMo 只有 8%%。" % (100 * (1 - r["changed"] / r["new"])), "",
          "费用 $%.2f：读者按 `.env` 单价 $0.02 / $0.04 每百万 token（价格日期未记录），equiv-v1 按 DeepInfra 标价 $0.20 / $0.60（2026-12-13）。大部分调用来自缓存。" % usd, "",
          "## 5. 之后", "", "- 主表四个数据集的 HippoRAG / HippoRAG2 重评：等重抽 + refine 的配置定下来、HotpotQA 跑起来以后再做。", "- 之后所有“重抽 + QCover”的运行都必须使用修复后的代码。", "- `src/qcover/refine/kb_api.py`（kb-agent 试验，不在论文里）有同样的照抄逻辑，这次没有改。", ""]
    REP.write_text("\n".join(L), encoding="utf-8")
    print("wrote", REP)


def main():
    c = sys.argv[1]
    t0 = time.time()
    if c == "graphs":
        for m, ds in JOBS:
            correct(m, ds)
    elif c == "check":
        check()
    elif c == "validate":
        validate()
    elif c == "replay":
        replay(sys.argv[2])
    elif c in ("eval", "post", "stats", "report"):
        {"eval": evaluate, "post": post, "stats": stats, "report": report}[c]()
    else:
        raise SystemExit("unknown command %r" % c)
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
