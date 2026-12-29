"""Rerun after the edge-encoding fix (reports/hipporag2_diag.md section 2): rebuilt vectors, (Q) refined again, dose and
order controls. Every result goes under runs/fix; the runs before the fix are not touched.

    PYTHONPATH=src:third_party python experiments/fix_rerun.py run            # every stage, resumable
    python experiments/progress.py --dir runs/fix                             # live progress

1. Rebuild: 2wiki (b), (E), (F) and HotpotQA (F): export.reencode_edges, the KG contents unchanged.
2. Evaluate them: SimpleGraph, HippoRAG, HippoRAG2 at topN 10 and SimpleGraph at topN 20 (Subgraph and ToG read no stored
   edge vector; their results before the fix stay valid and are merged in the tables).
3. (Q) refined again with the fixed code (bench_driven / hotpot_full unchanged, new directories), edit-v1 on 50 random
   changes, all five retrievers at topN 10, SimpleGraph and ToG at topN 20.
4. Dose on HotpotQA, HippoRAG2 only: 25% / 50% of the regions of (F) (one permutation, seed 2026, so 25% is inside 50%;
   batch refine again, the LLM calls replayed from the cache), and "new edges only" (rebuilt (F) with the relations of
   existing edges restored). 100% is the rebuilt (F). Order control: original KG, the recorded HippoRAG2 top-10 shuffled
   (seeded per question), answers only.
5. Reader correction, equiv-v1 at topN 10 (reports' protocol).
Stops, keeping everything, when the money spent under runs/fix passes LIMIT_USD, and when a provider answers 402 (no
balance). A result directory a 402 reached is moved to runs/fix/_invalid_402 when the run starts and done again: its
calls that went through replay from the cache.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import batch_full as BF  # noqa: E402
import bench_driven as BD  # noqa: E402
import hotpot_full as HF  # noqa: E402
import progress as PG  # noqa: E402
import two_level as M  # noqa: E402

OUT = REPO / "runs" / "fix"
REP = config.reports_dir() / "fix"
SEED = config.seed()
LIMIT_USD = 6.5
PAR = 3
THREE = ("SimpleGraphRetriever", "HippoRAGRetriever", "HippoRAG2Retriever")
V2 = "HippoRAG2Retriever"
SG = "SimpleGraphRetriever"
OLD = {("2wiki", "b"): "runs/refine/two_level/step2/runs/b_deeprefine/export", ("2wiki", "E"): "runs/batch_full/runs/E/export",
       ("2wiki", "F"): "runs/batch_full/runs/F/export", ("hotpotqa", "F"): "runs/hotpot/full/runs/F/export"}
SPLITS = {"2wiki": ("dev", "ext", "test"), "hotpotqa": ("bench", "ext")}
DOSES = {"d25": 0.25, "d50": 0.5}
SEQ = {"rebuild": 1, "refine": 2, "judge": 3, "eval": 50, "dose": 60, "shuffle": 70, "post": 90}


def _jsonl(p):
    return M._jsonl(p)


def progress(stage, total, cost=None):
    return BF.Progress(stage, total, cost=cost, out=OUT, seq=SEQ.get(stage.split(":")[0], 50))


def merge_progress():
    PG.merged(OUT, PG.load(OUT))


def spec(ds):
    from qcover.io import datasets
    return datasets.spec(ds)


# ---------------------------------------------------------------- paths
def qdir(ds):
    return OUT / "q" / ds


def q_rdir(ds):
    return (qdir(ds) if ds == "2wiki" else qdir(ds) / "q") / "runs" / M.run_name("bench", "deeprefine")


def export_of(ds, kg):
    if kg == "original":
        return "original"
    if kg == "Q":
        return str(q_rdir(ds) / "export")
    if kg in DOSES:
        return str(OUT / "dose" / kg / "runs" / "F" / "export")
    if kg == "edges":
        return str(OUT / "dose" / "edges" / "export")
    return str(OUT / "exports" / ds / kg)


def eval_dir(ds, kg, split, t):
    return OUT / "eval" / ds / kg / ("%s@%d" % (split, t))


def jobs_a():
    return [(ds, kg, s, t, THREE if t == 10 else (SG,)) for ds, kg in OLD for t in (10, 20) for s in SPLITS[ds]]


def jobs_q():
    import refine_downstream_paper_eval as PE
    import two_level_s3 as S3
    return [(ds, "Q", s, t, tuple(PE.RETRIEVERS) if t == 10 else tuple(S3.TOPN_RETRIEVERS)) for ds in SPLITS for t in (10, 20) for s in SPLITS[ds]]


def jobs_dose():
    return [("hotpotqa", kg, s, 10, (V2,)) for kg in tuple(DOSES) + ("edges",) for s in SPLITS["hotpotqa"]]


def job_cmd(ds, kg, split, t, rts):
    """rag_eval as the runs before the fix: two_level_s3.job_cmd (2wiki), hotpot_full.job_cmd (HotpotQA)."""
    import ext_eval as X
    import refine_downstream_paper_eval as PE
    S3 = BD.patch_s3()
    cmd = [sys.executable, "-m", "qcover.refine.rag_eval", "--data", export_of(ds, kg), "--out", str(eval_dir(ds, kg, split, t)), "--workers", "16",
           "--reader-env", PE.READER_ENV, "--retrievers", ",".join(rts), "--hipporag-empty-fallback", "--resume", "--topn", str(t)]
    if ds == "2wiki":
        cmd += ["--qids", str(S3.ids_file(split))]
        return cmd + (["--questions", str(X.questions_jsonl())] if split == "ext" else [])
    return cmd + ["--dataset", ds, "--questions", str(HF.questions_jsonl(split)), "--n", "1000000"]


# ---------------------------------------------------------------- money
def spent():
    """$ of the uncached calls under runs/fix (the embeddings of the refines are about $0.01)."""
    import refine_downstream_paper_eval as PE
    parts = [(p, PE.READER_ENV) for p in OUT.glob("eval/*/*/*/attempts.jsonl")]
    parts += [(p, PE.READER_ENV) for p in OUT.glob("post*/reader_fix*/attempts.jsonl")] + [(p, "QCOVER_JUDGE") for p in OUT.glob("post*/equiv*/attempts.jsonl")]
    parts += [(p, PE.READER_ENV) for p in OUT.glob("shuffle/attempts.jsonl")]
    for root in ("q/*/runs/*", "q/*/q/runs/*", "dose/*/runs/*"):
        parts += [(p, "QCOVER_REFINE") for p in OUT.glob(root + "/llm_attempts.jsonl")] + [(p, "QCOVER_JUDGE") for p in OUT.glob(root + "/attempts.jsonl")]
    parts += [(p, "QCOVER_JUDGE") for p in OUT.glob("q/*/edit_judge/attempts.jsonl")]
    return BF.cost_of(parts)


NO_BALANCE = "Error code: 402"


def has_402(d):
    """Did a call under directory `d` (its *attempts.jsonl) get a 402?"""
    for p in Path(d).rglob("*attempts.jsonl"):
        with open(p, encoding="utf-8", errors="replace") as fh:
            if any(NO_BALANCE in line for line in fh):
                return True
    return False


def invalid_dirs():
    """Result directories a 402 reached, and what was built from them; the refine runs of the dose groups included."""
    out = [d for d in sorted(OUT.glob("eval/*/*/*")) if has_402(d)]
    for g in DOSES:
        d = OUT / "dose" / g / "runs"
        if d.exists() and has_402(d):
            out.append(d)
            out += [e for e in sorted(OUT.glob("eval/hotpotqa/%s/*" % g)) if e not in out]
    for d in [OUT / "shuffle", OUT / "post10", OUT / "post20"]:
        if d.exists() and has_402(d):
            out.append(d)
    if out:
        out += [d for d in (OUT / "post10", OUT / "post20") if d.exists() and d not in out]   # built from the rows redone
    return out


def purge_402():
    """Moves the directories a 402 reached to OUT/_invalid_402/<time>/ (kept, not deleted)."""
    bad = invalid_dirs()
    if not bad:
        return []
    dest = OUT / "_invalid_402" / time.strftime("%Y%m%d-%H%M%S")
    for d in bad:
        t = dest / d.relative_to(OUT)
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d), str(t))
    (dest / "moved.json").write_text(json.dumps([str(d.relative_to(OUT)) for d in bad], indent=1), encoding="utf-8")
    print("moved %d directories a 402 reached to %s" % (len(bad), dest), flush=True)
    return bad


class Guard:
    """Stops the run when spent() passes LIMIT_USD (checked at most every 5 minutes) or a call gets a 402 (the attempts
    files written since the last call are read on each call)."""
    last = 0.0
    seen = {}

    @classmethod
    def no_balance(cls):
        hit = None
        for p in OUT.rglob("*attempts.jsonl"):
            if "_invalid_402" in p.parts:
                continue
            size = p.stat().st_size
            at = cls.seen.get(p, 0)
            if size <= at:
                continue
            with open(p, "rb") as fh:
                fh.seek(at)
                chunk = fh.read()
            cls.seen[p] = at + chunk.rfind(b"\n") + 1 if b"\n" in chunk else at
            if NO_BALANCE.encode() in chunk:
                hit = hit or p
        return hit

    @classmethod
    def check(cls, procs=()):
        hit = cls.no_balance()
        if hit is not None:
            for p in procs:
                p.terminate()
            (OUT / "STOPPED_NO_BALANCE").write_text("402 in %s\n" % hit, encoding="utf-8")
            raise SystemExit("a call got a 402 (no balance) in %s: stopped; top up, then rerun" % hit)
        if time.time() - cls.last < 300:
            return
        cls.last = time.time()
        s = spent()
        (OUT / "spent.txt").write_text("%.4f\n" % s, encoding="utf-8")
        if s > LIMIT_USD:
            for p in procs:
                p.terminate()
            (OUT / "STOPPED_AT_LIMIT").write_text("%.4f > %.2f\n" % (s, LIMIT_USD), encoding="utf-8")
            raise SystemExit("spent $%.4f, above the limit $%.2f: stopped; rerun to continue" % (s, LIMIT_USD))


# ---------------------------------------------------------------- 1. rebuild
def stage_rebuild():
    from qcover.io import data as qdata
    from qcover.refine import export as EX
    from qcover.retrievers.encoders import cached_sentence_encoder
    enc = cached_sentence_encoder()
    pg = progress("rebuild", len(OLD))
    orig = {}
    for (ds, kg), src in OLD.items():
        out = Path(export_of(ds, kg))
        if not (out / "MANIFEST.json").exists():
            d = orig.setdefault(ds, qdata.load_retrieval_data(ds, verify=False))
            s = spec(ds)
            EX.reencode_edges(REPO / src, out, d, enc, kg_name=s["kg_name"], encoder_model=s["encoder_model"])
        pg.tick()
    pg.close()


def verify_vectors(ds, kg, n=200):
    """New and changed edges of an export vs a local re-encoding without the prefix (no API): mean / min cosine."""
    import hipporag2_diag as D
    from qcover.io import data as qdata
    from qcover.refine.export import changed_edges, load_export
    s = spec(ds)
    data = load_export(export_of(ds, kg), kg_name=s["kg_name"], encoder_model=s["encoder_model"])
    pos = changed_edges(qdata.load_retrieval_data(ds, verify=False), data)
    rng = np.random.default_rng(SEED)
    pick = [int(i) for i in rng.choice(pos, min(n, len(pos)), replace=False)]
    enc = D.LocalEncoder()
    t = [D.edge_text(data["KG"], data["edge_list"][i]) for i in pick]
    rows = D.unit(np.stack([np.asarray(data["edge_embeddings"][i]) for i in pick]))
    c = (rows * enc.encode(t)).sum(1)
    c2 = (rows * enc.encode([D.EDGE_PREFIX + x for x in t])).sum(1)
    return dict(ds=ds, kg=kg, changed=len(pos), n=len(pick), no_prefix_mean=float(c.mean()), no_prefix_min=float(c.min()), prefix_mean=float(c2.mean()))


def stage_verify(pairs):
    """Stops the run unless the rows are the document-side vectors; in its own process (the GPU encoder is released)."""
    p = OUT / "verify_vectors.jsonl"
    done = {(r["ds"], r["kg"]) for r in _jsonl(p)} if p.exists() else set()
    with open(p, "a", encoding="utf-8") as fh:
        for ds, kg in pairs:
            if (ds, kg) in done:
                continue
            r = verify_vectors(ds, kg)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(r, flush=True)
            if r["no_prefix_mean"] < 0.995:
                raise SystemExit("vectors of %s %s are not document-side: %s" % (ds, kg, r))


# ---------------------------------------------------------------- 2-4. evaluation
def stage_eval(jobs, also=()):
    """The jobs, at most PAR at once, a failed one started again (it resumes) twice. `also`: processes to watch for the guard."""
    import ext_eval as X
    import refine_downstream_paper_eval as PE
    pending = [j for j in jobs if not (eval_dir(*j[:4]) / "summary.json").exists()]
    running, tries, pgs = {}, Counter(), {}

    def nq(j):
        return {"dev": 500, "test": 500, "ext": 1447 if j[0] == "2wiki" else 536, "bench": 944}[j[2]]

    def show(j):
        out, pg = eval_dir(*j[:4]), pgs[j]
        rows = _jsonl(out / "results.jsonl") if (out / "results.jsonl").exists() else []
        pg.done = len(rows)
        pg.failures = sum(1 for r in rows if r.get("error"))
        errs = [r["error"] for r in rows if r.get("error")]
        if errs:
            pg.last_error = errs[-1][:200]
        pg.write(force=True)
    while pending or running:
        for j, p in list(running.items()):
            if p.poll() is None:
                continue
            del running[j]
            if p.returncode != 0 and tries[j] < 2:
                tries[j] += 1
                pending.insert(0, j)
                pgs[j].last_error = "rc %d, retry %d" % (p.returncode, tries[j])
            else:
                show(j)
                pgs[j].close("done" if p.returncode == 0 else "failed")
        while pending and len(running) < PAR:
            j = pending.pop(0)
            out = eval_dir(*j[:4])
            out.mkdir(parents=True, exist_ok=True)
            if j not in pgs:
                pgs[j] = progress("eval:%s:%s:%s@%d" % j[:4], nq(j), cost=lambda o=out: BF.cost_of([(o / "attempts.jsonl", PE.READER_ENV)]))
            running[j] = subprocess.Popen(job_cmd(*j), cwd=REPO, env=X._env(), stdout=open(out / "stdout.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT)
        for j in running:
            show(j)
        merge_progress()
        Guard.check(list(running.values()) + list(also))
        time.sleep(30)
    bad = [j[:4] for j in jobs if not (eval_dir(*j[:4]) / "summary.json").exists()]
    if bad:
        raise SystemExit("evaluation jobs failed: %s" % bad)


# ---------------------------------------------------------------- 3. (Q)
def setup_q(ds):
    if ds == "2wiki":
        BD.OUT = qdir(ds)
        BD.OUT.mkdir(parents=True, exist_ok=True)
    else:
        HF.OUT, HF.QDIR = qdir(ds), qdir(ds) / "q"
        HF.OUT.mkdir(parents=True, exist_ok=True)
        if not (HF.OUT / "b_star.json").exists():
            shutil.copyfile(REPO / "runs" / "hotpot" / "full" / "b_star.json", HF.OUT / "b_star.json")
        HF.patch()


def stage_refine_q(ds):
    """In its own process."""
    setup_q(ds)
    if (q_rdir(ds) / "summary.json").exists():
        return
    if ds == "2wiki":
        BD.stage_refine()
    else:
        HF.stage_refine_q()


def stage_judge_q(ds):
    """edit-v1 on 50 random changes (and, 2wiki, every change hitting a dev recoverable fact), in its own process."""
    setup_q(ds)
    if ds == "2wiki":
        return BD.stage_judge()
    from qcover.refine import edit_judge as E
    import text_grounded_generate as TG
    if (HF.OUT / "edit_judge.jsonl").exists():
        return
    ch = HF.q_changes()
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(ch), size=min(HF.EDIT_SAMPLE, len(ch)), replace=False).tolist()) if ch else []
    its = [dict(key="%s|%d|%s" % (HF.KG, i, "|".join(ch[i][1])), kind="sample", group=HF.KG, qid=ch[i][0], change=ch[i][2],
                edit="Insert the fact: (%s, %s, %s)" % ch[i][1], question=ch[i][3], passages=ch[i][4]) for i in pick]
    client, model, extra, att = TG.judge_client(HF.OUT / "edit_judge")
    vs = M.A._pool(lambda it: E.judge_edit(client, model, extra, it), its)
    att.close()
    M.TF._write_jsonl(HF.OUT / "edit_judge.jsonl", [dict({k: v for k, v in it.items() if k != "passages"}, **v) for it, v in zip(its, vs)])


def watch_refines(procs):
    """{ds: process}: progress from queries.jsonl until they end; a failed one is started again twice (refine resumes)."""
    pgs = {ds: progress("refine:%s" % ds, 1000 if ds == "2wiki" else 944,
                        cost=lambda d=ds: BF.cost_of([(q_rdir(d) / "llm_attempts.jsonl", "QCOVER_REFINE"), (q_rdir(d) / "attempts.jsonl", "QCOVER_JUDGE")])) for ds in procs}
    tries = Counter()
    while procs:
        for ds, p in list(procs.items()):
            f = q_rdir(ds) / "queries.jsonl"
            recs = _jsonl(f) if f.exists() else []
            pgs[ds].done = len(recs)
            pgs[ds].failures = sum(1 for r in recs if r.get("error"))
            pgs[ds].write(force=True)
            if p.poll() is None:
                continue
            if p.returncode != 0 and tries[ds] < 2:
                tries[ds] += 1
                procs[ds] = spawn(["refine", ds], OUT / ("refine_%s.log" % ds))
            else:
                pgs[ds].close("done" if p.returncode == 0 else "failed")
                del procs[ds]
        merge_progress()
        Guard.check(list(procs.values()))
        time.sleep(30)


def spawn(args, log):
    import ext_eval as X
    return subprocess.Popen([sys.executable, str(Path(__file__).resolve())] + args, cwd=REPO, env=X._env(), stdout=open(log, "a", encoding="utf-8"),
                            stderr=subprocess.STDOUT)


def in_proc(args, log):
    """A step in its own process; a failure stops the run."""
    log = OUT / log
    p = spawn(args, log)
    while p.poll() is None:
        Guard.check([p])
        time.sleep(10)
    if p.returncode != 0:
        raise SystemExit("%s failed, see %s" % (args, log))


# ---------------------------------------------------------------- 4. dose, order control
def region_order():
    """The regions of (F) with questions, one permutation (seed 2026)."""
    recs = _jsonl(REPO / "runs" / "hotpot" / "full" / "runs" / "F" / "queries.jsonl")
    keys = sorted(r["qid"] for r in recs)
    rng = np.random.default_rng(SEED)
    return [keys[i] for i in rng.permutation(len(keys))]


def stage_dose_refine(group):
    """(F)'s batch refine on a share of its regions, in its own process: the fixed code, its LLM calls replayed."""
    d = OUT / "dose" / group
    d.mkdir(parents=True, exist_ok=True)
    src = REPO / "runs" / "hotpot" / "full"
    for f in ("b_star.json", "questions.jsonl", "groups.jsonl", "generations.jsonl"):
        if not (d / f).exists():
            shutil.copyfile(src / f, d / f)
    HF.OUT = d
    HF.patch()
    order = region_order()
    keep = set(order[:round(DOSES[group] * len(order))])
    items = BF.items
    BF.items = lambda S, g: [it for it in items(S, g) if it["key"] in keep]
    BF.stage_refine(HF.GROUP)


def stage_edges_only():
    """Rebuilt (F) with the relations and rows of the edges the original has restored; on a new edge, only its first
    relation. In its own process."""
    from qcover.io import data as qdata
    from qcover.refine import export as EX
    from qcover.retrievers.encoders import cached_sentence_encoder
    out = OUT / "dose" / "edges" / "export"
    if (out / "MANIFEST.json").exists():
        return
    ds, s = "hotpotqa", spec("hotpotqa")
    orig = qdata.load_retrieval_data(ds, verify=False)
    data = EX.load_export(export_of(ds, "F"), kg_name=s["kg_name"], encoder_model=s["encoder_model"])
    kg, kg0 = data["KG"], orig["KG"]
    pos0 = {tuple(e): i for i, e in enumerate(orig["edge_list"])}
    rows = list(data["edge_embeddings"])
    restored, split, fix = 0, 0, []
    for i, e in enumerate(data["edge_list"]):
        rel = kg.edges[e]["relation"]
        if kg0.has_edge(*e):
            if kg0.edges[e]["relation"] != rel:
                kg.edges[e]["relation"] = kg0.edges[e]["relation"]
                rows[i] = np.asarray(orig["edge_embeddings"][pos0[tuple(e)]])
                restored += 1
        elif "; " in str(rel):
            kg.edges[e]["relation"] = str(rel).split("; ")[0]
            split += 1
            fix.append(i)
    enc = cached_sentence_encoder()
    texts = ["%s %s %s" % (kg.nodes[u]["id"], kg.edges[u, v]["relation"], kg.nodes[v]["id"]) for u, v in (data["edge_list"][i] for i in fix)]
    for at in range(0, len(fix), 256):
        for i, v in zip(fix[at:at + 256], np.asarray(enc.encode(texts[at:at + 256], normalize_embeddings=False))):
            rows[i] = v
    data["edge_embeddings"] = rows
    EX._write(data, kg, out, s["kg_name"], s["encoder_model"], dict(source_export=export_of(ds, "F"), relations_restored=restored, new_edges_merge_undone=split))


def reader_and_judge(out, keyword, bench_file, n):
    """rag_eval's reader, judge and benchmark object; attempts logged in `out`."""
    import refine_downstream_paper_eval as PE
    from qcover.refine.rag_eval import AUTOSCHEMAKG, CountingTransport, qcover_openai_client, reader_endpoint
    sys.path.insert(0, str(AUTOSCHEMAKG))
    from atlas_rag.evaluation import BenchMarkConfig, RAGBenchmark
    from atlas_rag.evaluation.evaluation import QAJudger
    from atlas_rag.llm_generator import LLMGenerator
    from atlas_rag.llm_generator.generation_config import GenerationConfig

    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient
    from qcover.refine.llm import openai_transport
    model, base_url, api_key, extra = reader_endpoint(PE.READER_ENV)
    att = open(out / "attempts.jsonl", "a", encoding="utf-8")
    client = LLMClient(CountingTransport(openai_transport(base_url, api_key)), CallCache(), att)
    cfg = GenerationConfig()
    cfg.chat_template_kwargs = {"enable_thinking": False}          # as rag_eval
    reader = LLMGenerator(client=qcover_openai_client(client, extra, Counter(), threading.local(), 0), model_name=model, default_config=cfg)
    bench = RAGBenchmark(config=BenchMarkConfig(dataset_name=keyword, question_file=str(bench_file), reader_model_name=model, topN=10,
                                                number_of_samples=n, result_dir=str(out)), logger=None)
    return reader, QAJudger(), bench, att.close


def stage_shuffle():
    """The original HippoRAG2 top-10 of each HotpotQA question in a random order (seeded per question), answers only."""
    out = OUT / "shuffle"
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "results.jsonl"
    done = {r["_id"] for r in _jsonl(rows_path)} if rows_path.exists() else set()
    want = []
    for s in SPLITS["hotpotqa"]:
        ev = {r["_id"]: r for r in _jsonl(HF.eval_dir("original", s, 10) / "results.jsonl")}
        want += [dict(q, _split=s, _passages=ev[q["_id"]][V2 + "_passages"], _pids=ev[q["_id"]][V2 + "_id"]) for q in HF.questions(s) if q["_id"] not in done]
    reader, judge, bench, close = reader_and_judge(out, keyword=spec("hotpotqa")["label"], bench_file=HF.questions_jsonl("bench"), n=len(want) + len(done))
    from atlas_rag.retriever.base import BasePassageRetriever

    class HippoRAG2Retriever(BasePassageRetriever):
        """Recorded passages, shuffled; named as the real one so the result fields keep their names."""

        def __init__(self):
            self.by = {}

        def retrieve(self, query, topN=10, **kw):
            return self.by[query]

    ret = HippoRAG2Retriever()
    for q in want:
        rng = np.random.default_rng([SEED, zlib.crc32(q["_id"].encode("utf-8"))])
        o = rng.permutation(len(q["_passages"]))
        ret.by[q["question"]] = ([q["_passages"][i] for i in o], [q["_pids"][i] for i in o])
    pg = progress("shuffle", len(want), cost=lambda: BF.cost_of([(out / "attempts.jsonl", "QCOVER_PAPER_READER")]))
    lock = threading.Lock()
    fh = open(rows_path, "a", encoding="utf-8")

    def one(q):
        r = bench._process_single_sample(q, [ret], reader, judge)
        with lock:
            fh.write(json.dumps(dict(r, _id=q["_id"], _split=q["_split"]), ensure_ascii=False, default=str) + "\n")
            fh.flush()
        pg.tick()
    M.A._pool(one, want)
    fh.close()
    close()
    pg.close()


# ---------------------------------------------------------------- 5. correction, equiv-v1
def fix_all():
    S3 = BD.patch_s3()
    out = dict(S3.fix_replies())
    out.update(HF.fix_replies())
    for st in ("post10", "post20"):
        p = OUT / st / "reader_fix" / "corrections.jsonl"
        if p.exists():
            out.update({(r["question"], r["generated"]): r["reply"] for r in _jsonl(p) if r.get("reply") is not None})
    return out


def judged_all():
    S3 = BD.patch_s3()
    out = dict(S3.judged3())
    out.update(HF.judged())
    p = OUT / "post10" / "equiv" / "judgments.jsonl"
    if p.exists():
        out.update({(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(p) if r["equivalent"] is not None})
    return out


def qindex():
    q = dict(BD.patch_s3().questions3())
    q.update(HF.qindex())
    return q


def new_rows():
    """[(topN, retrievers, {qid: row})] of everything rerun, the shuffle control included."""
    from qcover.refine import guard_eval as G
    out = []
    for ds, kg, s, t, rts in jobs_a() + jobs_q() + jobs_dose():
        out.append((t, rts, G.read_results(eval_dir(ds, kg, s, t) / "results.jsonl")))
    p = OUT / "shuffle" / "results.jsonl"
    if p.exists():
        out.append((10, (V2,), {r["_id"]: r for r in _jsonl(p)}))
    return out


def stage_post():
    import reader_fail as RF
    import reader_fix as RX
    import two_level_s3 as S3
    sets = new_rows()
    qs, have = qindex(), fix_all()
    pg = progress("post", 3, cost=lambda: spent())
    for t in (10, 20):
        store, todo = OUT / ("post%d" % t), {}
        for tt, rts, rows in sets:
            if tt != t:
                continue
            for q, row in rows.items():
                for rt in rts:
                    gen = row.get(rt + "_generated_answer", "")
                    if row.get(rt + "_f1") is not None and RF.no_answer(gen, row.get(rt + "short_answer", "")):
                        key = (row.get("question") or qs[q]["question"], str(gen))
                        if key not in have:
                            todo.setdefault(key, None)
        if todo:
            RX.finalize(list(todo), store / "reader_fix_new")
            Guard.check()
            S3._merge_corrections(store)
        pg.tick()
    fix, judge, jd, items = fix_all(), RX.judger(), judged_all(), {}
    hot = set(HF.qindex())
    for tt, rts, rows in sets:
        if tt != 10:
            continue
        for q, row in RX.corrected(rows, list(rts), fix, judge, qs)[0].items():
            for rt in rts:
                if row.get(rt + "_em") == 0:
                    cand = M.MA.answer(row, rt)
                    if (q, cand) not in jd:
                        s = qs[q]
                        sep = "" if q in hot else " "
                        items.setdefault((q, cand), dict(key="%s|%s" % (q, cand), qid=q, question=s["question"], reference=s["answer"], candidate=cand,
                                                         passages=[(ti, "%s: %s" % (ti, sep.join(ss).strip())) for ti, ss in s["context"]]))
    print("equiv items", len(items), flush=True)
    Guard.check()
    if items:
        M.TF.judge_items(items, OUT / "post10" / "equiv_new")
        S3._merge_judgments(OUT / "post10")
    pg.tick()
    pg.close()


# ---------------------------------------------------------------- orchestration
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "progress").mkdir(exist_ok=True)
    (OUT / "STOPPED_AT_LIMIT").unlink(missing_ok=True)
    (OUT / "STOPPED_NO_BALANCE").unlink(missing_ok=True)
    purge_402()
    Guard.no_balance()                                              # what is on disk now is clean: start reading after it
    stage_rebuild()
    in_proc(["verify"] + ["%s/%s" % k for k in OLD], "verify.log")
    refs = {ds: spawn(["refine", ds], OUT / ("refine_%s.log" % ds)) for ds in SPLITS if not (q_rdir(ds) / "summary.json").exists()}
    stage_eval(jobs_a(), also=refs.values())
    watch_refines(refs)
    in_proc(["verify", "2wiki/Q", "hotpotqa/Q"], "verify.log")
    for ds in SPLITS:
        in_proc(["judge", ds], "judge_%s.log" % ds)
    stage_eval(jobs_q())
    dose = {g: spawn(["dose", g], OUT / ("dose_%s.log" % g)) for g in DOSES if not (Path(export_of("hotpotqa", g)) / "MANIFEST.json").exists()}
    while dose:
        for g, p in list(dose.items()):
            if p.poll() is not None:
                if p.returncode != 0:
                    raise SystemExit("dose %s failed" % g)
                del dose[g]
        Guard.check(list(dose.values()))
        time.sleep(15)
    in_proc(["edges"], "edges.log")
    stage_eval(jobs_dose())
    in_proc(["shuffle"], "shuffle.log")
    stage_post()
    Guard.last = 0.0
    Guard.check()
    if invalid_dirs():
        raise SystemExit("a 402 reached the results: rerun to redo them")
    merge_progress()
    print("all stages done, spent $%.4f" % spent(), flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run()
    elif cmd == "rebuild":
        stage_rebuild()
    elif cmd == "verify":
        stage_verify([tuple(x.split("/")) for x in sys.argv[2:]])
    elif cmd == "refine":
        stage_refine_q(sys.argv[2])
    elif cmd == "judge":
        stage_judge_q(sys.argv[2])
    elif cmd == "dose":
        stage_dose_refine(sys.argv[2])
    elif cmd == "edges":
        stage_edges_only()
    elif cmd == "shuffle":
        stage_shuffle()
    elif cmd == "post":
        stage_post()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
