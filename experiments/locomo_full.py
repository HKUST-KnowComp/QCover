"""LoCoMo end to end (plan A): V4-100, N1-100, (Q-A), GraphRefine and the main-table evaluation on the shipped KG. Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/locomo_full.py prepare    # offline: regions, groups, passages, questions file
    PYTHONPATH=src:third_party:experiments python experiments/locomo_full.py estimate   # offline: cost and time (ref rates from HotpotQA V4-472)
    PYTHONPATH=src:third_party:experiments python experiments/locomo_full.py run        # every stage, one at a time, guarded
    PYTHONPATH=src:third_party:experiments python experiments/locomo_full.py report     # offline: reports/locomo/full.md, reports/paper/main_table_locomo.csv

Data: the shipped KG (data/kg/kg_locomo.pkl, w(E) = 7619; experiments/locomo_data.py), its precompute, the full extraction
record (σ(e)). No dataset config is added: every process of this script patches qcover.io.datasets.spec for "locomo"
(locomo_data.patch_specs) at import; defect_q / weak_full / action_v2 / dense_v4 / batch_nq accept DQ_SETTING=locomo
and batch_nq._modules("locomo") calls patch() (batch_full / batch_refine / two_level on LoCoMo).
Questions: the first 1000 of locomo.json (data/benchmarks/locomo_1000.jsonl, _id = locomo-<index>), split A 500 / B 500
(runs/locomo/split.json).
Hubs: H_rel+lit, threshold 6 (the 99th percentile), 15 hubs; speakers not added. First level: batch_refine.packed_regions at
B = 870 (100 regions with load, Cov 0.9210; reports/locomo/coverage.md). Second level b = 5, anchors two_level.group_anchor.
Passages by provenance σ(e) (TripleSources, the full extraction record): per region, the source records of its triples
(induced and hub triples); the groups' anchors' records first (group order; an anchor's records = the sources of the region
triples it is an end of, corpus order), the rest in corpus order; 1500-word cap (multihop_pilot.cap: a passage that does
not fit is skipped). Triples without a source take no part in it. A group's focus passage = its anchor's first record.
V4-100: dense_v4's V4-cap1 stages (defect-gen-dense-v2, within-group dedup, defect-check-v1 on 30 + 30, batch-v3-direct,
V2m's write rules) on this sample; output limit 32768, edit limit min(240, max(30, n)); streamed refine calls (120 s
without data / 900 s in all). N1-100: the same items without the questions, batch-v3-direct-noq, the same limits.
(Q-A): HotpotQA's (Q) flow (two_level.refine_one, design "bench", DeepRefine one query at a time, cumulative from a copy of
the original KG, insert only, relation fix by old_fact) on A's 500 questions in file order, original_chunk = the
question's context; edit-v1 on 50 random changes (fix_rerun.stage_judge_q's rule).
GraphRefine: experiments/graphrefine.py unchanged (full_ds, judge_ds) on "locomo" under runs/locomo/full/graphrefine.
Evaluation: each KG on the 1000 questions (A and B are subsets): topN 10 the five retrievers, topN 20 SimpleGraph / ToG,
Subgraph at 2 hops (subgraph_2hop.rag); reader correction + equiv-v1 (batch_nq.stage_post, store under OUT/post).
Guard: every call under OUT against LIMIT_USD; a 401 / 402 / 403 in a log stops the run.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import locomo_data as LD  # noqa: E402

OUT = REPO / "runs" / "locomo" / "full"
REP = config.reports_dir() / "locomo" / "full.md"
CSV = config.reports_dir() / "paper" / "main_table_locomo.csv"
CSV_SRC = config.reports_dir() / "paper" / "main_table_locomo_sources.md"
V4OUT, N1OUT, QDIR, GROUT, POST = OUT / "V4-100", OUT / "N1-100", OUT / "QA", OUT / "graphrefine", OUT / "post"
G, G1 = "V4d", "N1"
VERSION, VERSION_NQ = "batch-v3-direct", "batch-v3-direct-noq"
B, TARGET_N, HUB = 870, 100, 6.0
CAP_HI, MAX_OUT = 240, 32768
REFINE_HTTP_TIMEOUT, REFINE_STREAM_IDLE = 900, 120
LIMIT_USD = 15.0
SEED = config.seed()
QFILE = LD.DATA / "benchmarks" / "locomo_1000.jsonl"
SPLIT = REPO / "runs" / "locomo" / "split.json"
REF = REPO / "runs" / "heldout" / "hotpotqa" / "V4-472"          # reference run for the estimate (same output / edit limits)
REF_Q = REPO / "runs" / "fix" / "q" / "hotpotqa"
KGS = ("original", "QA", "V4-100", "N1-100", "GraphRefine")
KLAB = {"original": "original", "QA": "(Q-A)", "V4-100": "V4-100", "N1-100": "N1-100", "GraphRefine": "GraphRefine"}
STAGES = ("gen", "dedup", "check", "refine", "rebuild", "judge", "n1refine", "n1rebuild", "n1judge", "qarefine", "qajudge", "grrefine", "grjudge")
STREAMED = ("refine", "n1refine", "grrefine")


def _jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def kg_sha256():
    """The KG cache's sha256 recorded at ingestion (data/kg/locomo_output/SOURCES.json), so that loaders verifying the
    dataset (load_retrieval_data's default, e.g. graphrefine.kg_inputs) check the file instead of failing on a None digest."""
    p = LD.TGT / "SOURCES.json"
    if not p.exists():
        return None
    for r in json.loads(p.read_text(encoding="utf-8"))["files"]:
        if r.get("target") == "kg/kg_locomo.pkl":
            return r.get("sha256")
    return None


def _spec():
    os.environ.setdefault("QCOVER_LOCOMO_KG_ROOT", str(LD.TGT))
    LD.patch_specs()
    LD.EXTRA["locomo"].update(hub_degree=HUB, extraction_record=dict(root="QCOVER_LOCOMO_KG_ROOT", path="kg_extraction/" + LD.FULL_REC),
                              sha256=kg_sha256())


_spec()


def patch():
    """batch_full / batch_refine / two_level on LoCoMo for the process (called by batch_nq._modules("locomo"))."""
    import batch_full as BF
    import batch_refine as BR
    import two_level as M
    if getattr(BF, "_locomo", False):
        return
    BR.DATASET = BF.DATASET = M.DATASET = "locomo"
    BF.OUT = OUT / "batch_full"
    BF.B_STAR = B
    M.S2 = QDIR / "q"
    BF._locomo = True


def limit(n):
    return min(CAP_HI, max(30, n))


# ---------------------------------------------------------------- questions, regions, sample (offline)
def split():
    return json.loads(SPLIT.read_text(encoding="utf-8"))


def questions_file():
    """The first 1000 of locomo.json with _id = the qid of runs/locomo/split.json (written once)."""
    if not QFILE.exists():
        qa = json.loads((LD.DATA / "benchmarks" / "locomo.json").read_text(encoding="utf-8"))[:LD.N_EVAL]
        with open(QFILE, "w", encoding="utf-8") as fh:
            for i, q in enumerate(qa):
                fh.write(json.dumps(dict(q, _id="locomo-%04d" % i), ensure_ascii=False) + "\n")
    return _jsonl(QFILE)


def qmeta():
    """{qid: (category, conversation)} from locomo_data's uid file."""
    rows = json.loads((LD.DATA / "benchmarks" / "locomo_qa_uid.json").read_text(encoding="utf-8"))
    return {r["qid"]: (r["category"], r["conversation"]) for r in rows}


def regions():
    import batch_refine as BR
    patch()
    Gr = BR.graph()
    return Gr, BR.packed_regions(Gr, B)


def sample():
    p = V4OUT / "sample.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    Gr, regs = regions()
    s = provenance_sample(Gr, regs)
    V4OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    return s


def provenance_sample(Gr, regs, tri=None, b=None):
    """The sample (groups, passages by provenance, triples) of the regions regs on the graph dict Gr; tri: {region:
    [edge_list indices]} (default LD.region_edges, i.e. batch_refine.setup's rule; overlapping regions pass their own);
    b: the sample's B (default the module's)."""
    import dense_v4 as D
    import multihop_pilot as MP
    from qcover import hubs
    from qcover.io import data as qdata
    from qcover.io import datasets
    from qcover.refine.passages import TripleSources
    g, h = Gr["g"], Gr["h"]
    Nh = hubs.build_N(g, datasets.load_store("locomo"))[0]
    hc = np.minimum(h, 5)
    data = qdata.load_retrieval_data("locomo", verify=False)
    text, el = data["text_dict"], data["edge_list"]
    ts = TripleSources(data, dataset="locomo")
    order = {t: k for k, t in enumerate(text)}
    tri = LD.region_edges(Gr, regs, el) if tri is None else tri
    reg, skipped, chk = {}, [], Counter()
    for rid, v in enumerate(regs):
        rg = D.region_groups(g.A, g.names, h, hc, Nh, v, 5)
        es = tri.get(rid, [])
        src = {}
        for _k, anc, _m in rg:
            if anc is not None:
                nid = g.node_ids[anc]
                src[g.names[anc]] = sorted(dict.fromkeys(t for e in es if nid in el[e] for t in ts.sources[e] if t in text), key=order.__getitem__)
        gs, sk = D.pick_groups(rid, rg, g.names, {}, lambda a, src=src: (src.get(a) or [None])[0], chk)
        skipped += sk
        if not gs:
            continue
        own = list(dict.fromkeys(t for x in gs for t in src.get(x["anchor"], [])))
        rest = sorted({t for e in es for t in ts.sources[e] if t in text} - set(own), key=order.__getitem__)
        kept, left = MP.cap(own + rest, text, LD.MAX_WORDS)
        reg[str(rid)] = dict(groups=gs, passages=kept, left_out=left, own=len(own), assigned=len(rest), edges=[list(el[e]) for e in es],
                             no_source=sum(1 for e in es if not ts.sources[e]))
    return dict(B=B if b is None else b, regions=sorted(int(r) for r in reg), reg=reg, skipped=skipped, checks=dict(chk), v3_regions=[], old_groups_v3=0)


def partition_info():
    p = OUT / "partition.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    import partition_ablation_cov as PAC
    Gr, regs = regions()
    g = Gr["g"]
    m = PAC.measure(g.A, Gr["H"], Gr["h"], float(g.meta["m_weighted"]), regs)
    out = dict(B=B, H=int(Gr["H"].sum()), h_max=float(Gr["h"][~Gr["H"]].max()), w_E=float(g.meta["m_weighted"]), **m)
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def prepare():
    import dense_v4 as D
    qs = questions_file()
    sp = split()
    assert len(qs) == 1000 and set(sp["A"]) | set(sp["B"]) == {q["_id"] for q in qs}
    pi = partition_info()
    s = sample()
    print(json.dumps(dict(partition={k: pi[k] for k in ("B", "regions", "nonempty", "cov", "groups", "H", "h_max")}, summary=D.summary(s)), indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- V4-100, N1-100
def v4():
    import defect_q  # noqa: F401  -- DQ_SETTING=locomo: batch_full / batch_refine patched
    import dense_v4 as D
    assert D.DS == "locomo", D.DS
    D.OUT, D.GROUPS = V4OUT, (G,)
    D.sample = sample
    D.guard = guard
    D.limit = lambda g, n: limit(n)
    return D


def v4_patch():
    import refine_guard as RG
    A = v4().patch(G)
    A.VERSION = VERSION
    A.REFINE_MAX_TOKENS = MAX_OUT
    RG.stop_on_api_error()
    return A


def n1_items():
    D = v4()
    out = []
    for it in D.items(sample(), None, G):
        n = len(it["qids"])
        assert it["max_edits"] == limit(n), (it["key"], it["max_edits"], n)
        out.append(dict(it, key="%s-r%d" % (G1, it["meta"]["region"]), qids=[], questions=[], meta=dict(it["meta"], v4_questions=n)))
    return out


def n1_patch():
    import action_v2 as A
    import refine_guard as RG
    v4()
    assert A.DS == "locomo", A.DS
    A.OUT = N1OUT
    A.VERSION = VERSION_NQ
    A.DENSE = {G1: "merge"}
    A.MODES = dict(A.GROUPS, **A.DENSE)
    A.GLAB[G1] = "N1-100"
    A.LIMITS["dense"] = LIMIT_USD
    A.dense_items = lambda gg, s=None, text=None: n1_items()
    A.spent = lambda sc="v2": guard()[0]
    A.REFINE_MAX_TOKENS = MAX_OUT
    RG.stop_on_api_error()
    return A


def rdir(kg):
    return {"V4-100": V4OUT / G / "runs" / G, "N1-100": N1OUT / G1 / "runs" / G1}[kg]


def gen_dir():
    return V4OUT / "dense"


# ---------------------------------------------------------------- (Q-A)
def q_rdir():
    import two_level as M
    return QDIR / "q" / "runs" / M.run_name("bench", "deeprefine")


def q_setup():
    """hotpot_full's (Q) helpers pointed at QDIR (without its HotpotQA patch), A's queries written once."""
    import hotpot_full as HF
    import two_level as M
    patch()
    HF.OUT, HF.QDIR = QDIR, QDIR / "q"
    M.S2 = QDIR / "q"
    p = QDIR / "q" / "questions_bench.jsonl"
    if not p.exists():
        A = set(split()["A"])
        rows = [dict(qid=q["_id"], question=q["question"], original_chunk=q["context"], answer=q["answer"]) for q in questions_file() if q["_id"] in A]
        assert len(rows) == 500
        p.parent.mkdir(parents=True, exist_ok=True)
        M.TF._write_jsonl(p, rows)
    assert HF.q_rdir() == q_rdir() and len(HF.q_queries()) == 500
    return HF, M


def stage_qarefine():
    _HF, M = q_setup()
    if not (q_rdir() / "summary.json").exists():
        M.refine_one("bench", "deeprefine", step=2)


def stage_qajudge():
    """fix_rerun.stage_judge_q's rule (edit-v1 on 50 random changes) on (Q-A)."""
    import text_grounded_generate as TG
    import two_level as M
    from qcover.refine import edit_judge as E
    HF, _M = q_setup()
    if (QDIR / "edit_judge.jsonl").exists():
        return
    ch = HF.q_changes()
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(ch), size=min(HF.EDIT_SAMPLE, len(ch)), replace=False).tolist()) if ch else []
    its = [dict(key="%s|%d|%s" % (HF.KG, i, "|".join(ch[i][1])), kind="sample", group=HF.KG, qid=ch[i][0], change=ch[i][2],
                edit="Insert the fact: (%s, %s, %s)" % ch[i][1], question=ch[i][3], passages=ch[i][4]) for i in pick]
    client, model, extra, att = TG.judge_client(QDIR / "edit_judge")
    vs = M.A._pool(lambda it: E.judge_edit(client, model, extra, it), its)
    att.close()
    M.TF._write_jsonl(QDIR / "edit_judge.jsonl", [dict({k: v for k, v in it.items() if k != "passages"}, **v) for it, v in zip(its, vs)])


# ---------------------------------------------------------------- GraphRefine
def gr():
    import graphrefine as GR
    GR.OUT = GROUT
    return GR


# ---------------------------------------------------------------- evaluation, post
def export(kg):
    return {"original": "original", "QA": q_rdir() / "export", "V4-100": V4OUT / G / "export_fixed", "N1-100": N1OUT / G1 / "export_fixed",
            "GraphRefine": GROUT / "locomo" / "full" / "export_fixed"}[kg]


def jobs():
    """[(KG, job name, topN, retrievers)]: topN 10 the five retrievers, topN 20 SimpleGraph / ToG, Subgraph at 2 hops."""
    import refine_downstream_paper_eval as PE
    import two_level_s3 as S3
    return [(kg, n, t, tuple(r)) for kg in KGS for n, t, r in (("@10", 10, PE.RETRIEVERS), ("@20", 20, S3.TOPN_RETRIEVERS), ("@10_2hop", 10, ("SubgraphRetriever",)))]


def eval_dir(kg, n):
    return OUT / "eval" / kg / ("bench" + n)


def job_cmd(kg, n, t, rts):
    import batch_nq as N
    import refine_downstream_paper_eval as PE
    args = ["--data", str(export(kg)), "--dataset", "locomo", "--questions", str(QFILE), "--n", "1000000", "--out", str(eval_dir(kg, n)),
            "--workers", str(N.EVAL_WORKERS), "--backoff-min", str(N.NO_BACKOFF), "--reader-env", PE.READER_ENV, "--retrievers", ",".join(rts),
            "--hipporag-empty-fallback", "--resume", "--topn", str(t)]
    return [sys.executable, str(Path(__file__).resolve()), "rag2hop" if "2hop" in n else "rag"] + args


def qindex_patch():
    """fix_rerun.qindex (the questions of every run, for the reader correction / equiv-v1) with LoCoMo's 1000."""
    import fix_rerun as FR
    if getattr(FR, "_locomo_q", False):
        return
    orig = FR.qindex
    lq = {q["_id"]: q for q in questions_file()}
    FR.qindex = lambda: {**orig(), **lq}
    FR._locomo_q = True


def stage_post():
    import batch_nq as N
    import pooled as P
    from qcover.refine import guard_eval as GE
    qindex_patch()
    sets = [(t, r, P.drop_failed(GE.read_results(eval_dir(kg, n) / "results.jsonl"), list(r))[0]) for kg, n, t, r in jobs()]
    N.stage_post(("locomo",), root=POST, sets=sets)


def post_done():
    import pooled as P
    return P.done_post(POST, [eval_dir(kg, n) for kg, n, _t, _r in jobs()])


# ---------------------------------------------------------------- money
def cost_parts():
    import refine_downstream_paper_eval as PE
    parts = [("V4-100 出题", gen_dir() / "gen" / "attempts.jsonl", "QCOVER_JUDGE"),
             ("V4-100 defect-check-v1 抽查", gen_dir() / "check" / "attempts.jsonl", "QCOVER_JUDGE")]
    for kg, d, g in (("V4-100", V4OUT, G), ("N1-100", N1OUT, G1)):
        parts += [("%s refine" % kg, rdir(kg) / "llm_attempts.jsonl", "QCOVER_REFINE"), ("%s old_fact 判定" % kg, rdir(kg) / "attempts.jsonl", "QCOVER_JUDGE"),
                  ("%s 编辑判定（edit-v1-nq，50 条）" % kg, d / g / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]
    parts += [("(Q-A) refine", q_rdir() / "llm_attempts.jsonl", "QCOVER_REFINE"), ("(Q-A) 关系修正判定（old_fact）", q_rdir() / "attempts.jsonl", "QCOVER_JUDGE"),
              ("(Q-A) 编辑判定（edit-v1）", QDIR / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]
    parts += [("GraphRefine refine", GROUT / "locomo" / "full" / "llm_attempts.jsonl", "QCOVER_REFINE"),
              ("GraphRefine 编辑判定（分层）", GROUT / "locomo" / "edit_judge" / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]
    parts += [("评测 %s bench%s" % (KLAB[kg], n), eval_dir(kg, n) / "attempts.jsonl", PE.READER_ENV) for kg, n, _t, _r in jobs()]
    # an evaluation with errors (e.g. transient empty replies) is moved to eval/_invalid/<time>/ and done again; its calls still count
    parts += [("作废的评测 %s" % a.parent.relative_to(OUT / "eval" / "_invalid"), a, PE.READER_ENV)
              for a in sorted((OUT / "eval" / "_invalid").glob("*/*/*/attempts.jsonl"))]
    parts += [("读者修正", a, PE.READER_ENV) for a in sorted(POST.glob("post*/reader_fix*/attempts.jsonl"))]
    parts += [("equiv-v1", a, "QCOVER_JUDGE") for a in sorted(POST.glob("post*/equiv*/attempts.jsonl"))]
    return parts


def costs():
    import heldout_half as H
    return H.costs(cost_parts())


def guard():
    return sum(costs().values()), LIMIT_USD


# ---------------------------------------------------------------- estimate (offline)
def ref_rates():
    """In a DQ_SETTING=hotpotqa process: HotpotQA V4-472's unit rates (heldout_half.v4_estimate's quantities)."""
    import batch_full as BF
    import defect_q as DQ
    import dense_v4 as D
    import heldout_half as H
    import heldout_hotpot as HH
    assert DQ.DATASET == "hotpotqa"
    s0 = json.loads((REF / "sample.json").read_text(encoding="utf-8"))
    text, graph = DQ.text_dict(), DQ.kg()
    gk0 = H.prompt_keys(s0, text, graph)
    ga = REF / "dense" / "gen" / "attempts.jsonl"
    u = D.usage(ga)
    gh, gc = D.span_hours(ga)
    q0 = _jsonl(REF / "dense" / "questions_dedup.jsonl")
    recs = _jsonl(REF / G / "runs" / G / "queries.jsonl")
    nq0 = Counter(int(q["region"]) for q in q0)
    kr = [r for r in recs if not r.get("llm_truncated")]
    kappa = sum(r["completion_tokens"] for r in kr) / sum(HH.limit(nq0.get(int(r["qid"].split("-r")[1]), 0)) for r in kr)
    in_rate = sum(r["prompt_tokens"] for r in recs) / (D.ctx_chars(s0, text, graph) + sum(len(q["question"]) + 1 for q in q0))
    out_all = sum(r["completion_tokens"] for r in recs)
    fresh = [r for r in recs if r["llm_calls"] > r["llm_cached"] and r["time"] >= "2026-11-18T13:50"]
    q_in, q_out = D.BB_price("QCOVER_REFINE")
    j_in, j_out = D.BB_price("QCOVER_JUDGE")
    q = H.q_estimate(REF_Q / "q" / "runs" / "bench_deeprefine", q_in, q_out, j_in, j_out)
    out = dict(gen_in_per_char=sum(x[0] for x in u) / sum(len(v) for v in gk0.values()), gen_out_per_call=float(np.mean([x[1] for x in u])),
               gen_calls_per_hour=gc / gh, per_group=len(q0) / sum(len(s0["reg"][str(r)]["groups"]) for r in s0["regions"]),
               qchars=float(np.mean([len(x["question"]) + 1 for x in q0])), kappa=kappa, in_rate=in_rate,
               oldfact_usd_per_out=BF.cost_of([(REF / G / "runs" / G / "attempts.jsonl", "QCOVER_JUDGE")]) / out_all,
               batch_seconds=float(np.mean([r["latency_s"] for r in fresh])), batch_out=float(np.mean([r["completion_tokens"] for r in fresh])),
               judge_usd=BF.cost_of([(REF / G / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]),
               check_usd=BF.cost_of([(REF / "dense" / "check" / "attempts.jsonl", "QCOVER_JUDGE")]),
               q_usd_per_question=q["refine_usd"] / 472, q_hours_per_question=q["hours"] / 472,
               q_judge_usd=BF.cost_of([(REF_Q / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]),
               prices=dict(q_in=q_in, q_out=q_out, j_in=j_in, j_out=j_out))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ref_rates.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def estimate():
    import defect_q as DQ
    import dense_v4 as D
    import heldout_half as H
    v4()
    rr = json.loads((OUT / "ref_rates.json").read_text(encoding="utf-8"))
    pr = rr["prices"]
    s = sample()
    text, graph = DQ.text_dict(), DQ.kg()
    gk = H.prompt_keys(s, text, graph)
    gin = rr["gen_in_per_char"] * sum(len(v) for v in gk.values())
    gout = rr["gen_out_per_call"] * len(gk)
    gen = dict(groups=len(gk), tokens_in=gin, tokens_out=gout, usd=(gin * pr["j_in"] + gout * pr["j_out"]) / 1e6, hours=len(gk) / rr["gen_calls_per_hour"])
    nb = {r: rr["per_group"] * len(s["reg"][str(r)]["groups"]) for r in s["regions"]}
    cch = D.ctx_chars(s, text, graph)
    rin = rr["in_rate"] * (cch + sum(nb.values()) * rr["qchars"])
    outs = [min(float(MAX_OUT), rr["kappa"] * limit(int(round(n)))) for n in nb.values()]
    rout = sum(outs)
    hours = sum(rr["batch_seconds"] * o / rr["batch_out"] for o in outs) / 8 / 3600
    share = cch / (cch + sum(nb.values()) * rr["qchars"])
    refine = dict(batches=len(nb), questions_est=sum(nb.values()), tokens_in=rin, tokens_out=rout, usd=(rin * pr["q_in"] + rout * pr["q_out"]) / 1e6,
                  hours=hours, context_share=share)
    oldf = rr["oldfact_usd_per_out"] * rout
    n1 = (rin * share * pr["q_in"] + rout * pr["q_out"]) / 1e6
    chk = json.loads((REPO / "runs" / "locomo" / "check.json").read_text(encoding="utf-8"))["estimate"]
    gr_ = chk["gr"]
    ev = chk["eval"]
    ev_usd, ev_h = max(ev["per_kg_usd"]), max(ev["per_kg_hours"])
    rows = [("V4-100 出题", gen["usd"], gen["hours"]), ("V4-100 defect-check-v1 抽查", rr["check_usd"], 0.02),
            ("V4-100 refine", refine["usd"], refine["hours"]), ("V4-100 old_fact 判定", oldf, 0.0), ("V4-100 编辑判定（edit-v1-nq，50 条）", rr["judge_usd"], 0.01),
            ("N1-100 refine", n1, refine["hours"]), ("N1-100 old_fact 判定", oldf, 0.0), ("N1-100 编辑判定（edit-v1-nq，50 条）", rr["judge_usd"], 0.01),
            ("(Q-A) refine（含关系修正判定）", 500 * rr["q_usd_per_question"], 500 * rr["q_hours_per_question"]), ("(Q-A) 编辑判定（edit-v1）", rr["q_judge_usd"], 0.05),
            ("GraphRefine refine", gr_["usd"], gr_["hours"]), ("GraphRefine 编辑判定（分层 90 条）", 0.01, 0.02)]
    rows += [("评测 %s（topN 10 / 20 / 2 跳，读者修正 + equiv-v1）" % KLAB[k], ev_usd, ev_h) for k in KGS]
    out = dict(gen=gen, refine=refine, old_fact=oldf, n1_usd=n1, gr=gr_, eval_per_kg=(ev_usd, ev_h), rates=rr, rows=rows,
               total=sum(r[1] for r in rows), hours=sum(r[2] for r in rows), limit=LIMIT_USD)
    out["upper"], out["hours_upper"] = out["total"] * 1.3, out["hours"] * 1.3
    (OUT / "estimate.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    for r in rows:
        print("%-52s $%.4f %.2f h" % r)
    print("total $%.2f (upper $%.2f), %.1f h (upper %.1f h); guard $%.2f" % (out["total"], out["upper"], out["hours"], out["hours_upper"], LIMIT_USD))
    return out


# ---------------------------------------------------------------- stages and run
def stage(st):
    if st in ("gen", "dedup", "check"):
        getattr(v4(), "stage_" + st)()
    elif st in ("refine", "rebuild", "judge"):
        getattr(v4_patch(), "stage_" + st)(G)
    elif st in ("n1refine", "n1rebuild", "n1judge"):
        getattr(n1_patch(), "stage_" + st[2:])(G1)
    elif st == "qarefine":
        stage_qarefine()
    elif st == "qajudge":
        stage_qajudge()
    elif st == "grrefine":
        gr().full_ds("locomo")
    elif st == "grjudge":
        gr().judge_ds("locomo")
    elif st == "post":
        stage_post()


def judge_file(st):
    return {"judge": V4OUT / G / "edit_judge.jsonl", "n1judge": N1OUT / G1 / "edit_judge.jsonl", "qajudge": QDIR / "edit_judge.jsonl",
            "grjudge": GROUT / "locomo" / "edit_judge" / "edit_judge.jsonl"}.get(st)


def _aligned(p):
    return p.exists() and json.loads(p.read_text(encoding="utf-8"))["ok"]


def done(st):
    import refine_guard as RG
    if st in ("judge", "n1judge", "qajudge"):
        return RG.done_judge(judge_file(st))
    return {"gen": (gen_dir() / "questions.jsonl").exists(), "dedup": (gen_dir() / "questions_dedup.jsonl").exists(),
            "check": (gen_dir() / "check.jsonl").exists(),
            "refine": (rdir("V4-100") / "summary.json").exists(), "rebuild": _aligned(V4OUT / G / "alignment.json"),
            "n1refine": (rdir("N1-100") / "summary.json").exists(), "n1rebuild": _aligned(N1OUT / G1 / "alignment.json"),
            "qarefine": (q_rdir() / "summary.json").exists(), "grrefine": (GROUT / "locomo" / "full" / "done.json").exists(),
            "grjudge": judge_file("grjudge").exists()}[st]


def log_paths():
    return [p for _n, p, _pr in cost_parts()] + [OUT / "run.log", GROUT / "run.log"] + \
        [rdir(k) / f for k in ("V4-100", "N1-100") for f in ("run.log", "embed_attempts.jsonl")]


def log(msg):
    OUT.mkdir(parents=True, exist_ok=True)
    line = "%s %s" % (time.strftime("%F %T"), msg)
    with open(OUT / "run.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(line, flush=True)


def _watch(p, what, mark):
    import refine_guard as RG
    t_guard = 0.0
    while p.poll() is None:
        time.sleep(5)
        why = None
        err = RG.new_auth_error(log_paths(), mark)
        if err:
            why = "a call got %s" % err
        elif time.time() - t_guard > 30:
            t_guard = time.time()
            s, lim = guard()
            (OUT / "spent.txt").write_text("%.4f\n" % s, encoding="utf-8")
            why = "spent $%.4f > $%.2f" % (s, lim) if s > lim else None
        if why:
            p.terminate()
            (OUT / "STOPPED").write_text("%s in %s\n" % (why, what), encoding="utf-8")
            log("STOPPED: %s in %s" % (why, what))
            raise SystemExit("stopped: %s in %s" % (why, what))
    err = RG.new_auth_error(log_paths(), mark)
    if err:
        (OUT / "STOPPED").write_text("a call got %s in %s\n" % (err, what), encoding="utf-8")
        log("STOPPED: a call got %s in %s" % (err, what))
        raise SystemExit("stopped: a call got %s in %s" % (err, what))


def _timing(st, t0):
    with open(OUT / "timing.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(stage=st, seconds=round(time.time() - t0, 1), end=time.strftime("%F %T"))) + "\n")


def _env(locomo=True, streamed=False):
    import ext_eval as X
    env = X._env()
    env.pop("DQ_SETTING", None)
    if locomo:
        env["DQ_SETTING"] = "locomo"
    if streamed:
        env["QCOVER_HTTP_TIMEOUT"] = str(REFINE_HTTP_TIMEOUT)
        env["QCOVER_HTTP_STREAM_IDLE"] = str(REFINE_STREAM_IDLE)
    else:
        env.pop("QCOVER_HTTP_STREAM_IDLE", None)
    return env


def run():
    import batch_nq as N
    import refine_guard as RG
    import retrieval_budget as RB
    e = json.loads((OUT / "estimate.json").read_text(encoding="utf-8"))
    if e["total"] > LIMIT_USD:
        raise SystemExit("estimate $%.2f over the guard $%.2f" % (e["total"], LIMIT_USD))
    (OUT / "STOPPED").unlink(missing_ok=True)
    me = str(Path(__file__).resolve())
    log("== run start")
    for st in STAGES:                                  # one stage at a time (no two DeepInfra jobs at once)
        if done(st):
            continue
        RG.aside(judge_file(st))
        log(st)
        t0, mark = time.time(), RG.log_sizes(log_paths())
        p = subprocess.Popen([sys.executable, me, st], cwd=REPO, env=_env(True, st in STREAMED))
        _watch(p, st, mark)
        if p.returncode or not done(st):
            log("stage %s failed (rc %s)" % (st, p.returncode))
            raise SystemExit("stage %s failed (rc %s)" % (st, p.returncode))
        _timing(st, t0)
        log("%s done, spent $%.4f" % (st, guard()[0]))
    for kg, n, t, r in jobs():                         # one evaluation job at a time
        d, job = eval_dir(kg, n), "%s bench%s" % (KLAB[kg], n)
        t0 = time.time()
        while True:
            if not N.eval_ok(d):
                d.mkdir(parents=True, exist_ok=True)
                log("eval " + job)
                mark = RG.log_sizes(log_paths())
                p = subprocess.Popen(job_cmd(kg, n, t, r), cwd=REPO, env=_env(False), stdout=open(d / "stdout.log", "a", encoding="utf-8"),
                                     stderr=subprocess.STDOUT)
                _watch(p, "eval " + job, mark)
                if not N.eval_ok(d):
                    log("evaluation %s: errors or a 402" % job)
                    raise SystemExit("evaluation %s: errors or a 402; see %s" % (job, d))
            if not RB.needs_rerun(d, r):
                break
            pairs, nq = RB.strip_failed(d, r)
            log("rerun %s round %d: %d failed pairs in %d questions" % (job, len(RB.rerun_state(d)["rounds"]), pairs, nq))
        if time.time() - t0 > 30:
            _timing("eval " + job, t0)
            log("eval %s done, spent $%.4f" % (job, guard()[0]))
    if not post_done():
        log("post")
        t0, mark = time.time(), RG.log_sizes(log_paths())
        p = subprocess.Popen([sys.executable, me, "post"], cwd=REPO, env=_env(False))
        _watch(p, "post", mark)
        if p.returncode:
            raise SystemExit("post failed (rc %d)" % p.returncode)
        _timing("post", t0)
    log("== run done, spent $%.4f of $%.2f" % guard())


def status():
    import batch_nq as N
    print(json.dumps(dict(stages={s: done(s) for s in STAGES}, eval={"%s %s" % (kg, n): N.eval_ok(eval_dir(kg, n)) for kg, n, _t, _r in jobs()},
                          post=post_done(), guard=guard()), indent=1, ensure_ascii=False, default=float))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "rag":
        from qcover.refine import rag_eval as RE
        return RE.main(sys.argv[2:])
    if cmd == "rag2hop":
        import subgraph_2hop as S2
        return S2.rag(sys.argv[2:])
    if cmd == "refrates":
        return ref_rates()
    if cmd in STAGES + ("post",):
        return stage(cmd)
    {"prepare": prepare, "estimate": estimate, "run": run, "status": status,
     "report": lambda: __import__("locomo_report").report()}[cmd]()


if __name__ == "__main__":
    main()
