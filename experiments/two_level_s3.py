"""Two-level partition, step 3: HippoRAG missing scores, wider evaluation, crowding, topN.

    PYTHONPATH=src:third_party python experiments/two_level_s3.py hippo_diag    # offline (call cache only)

1. hippo_diag   every question without a HippoRAG score on the dev 500 (original, (b), (c), (d)) and on
                ext_1447 (original): the recorded error, and a replay of HippoRAGRetriever.query2edge on
                the call cache (QCOVER_OFFLINE): the 10 candidate edges, the reader's triple filter output
                and the personalization it leaves -> cause per question.
Report: reports/two_level/step3.md. Numbers only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import ext_eval as X  # noqa: E402
import refine_downstream_paper_eval as PE  # noqa: E402
import text_full as TF  # noqa: E402
import two_level as M  # noqa: E402

OUT = M.OUT / "step3"
REP = M.REP
HR = "HippoRAGRetriever"
DIAG_KGS = ("original", "b", "c", "d")
N_EXAMPLES = 3


def _jsonl(p):
    return M._jsonl(p)


def export_of(kg):
    return "original" if kg == "original" else str(M.S2 / "runs" / M.run_name(kg, "deeprefine") / "export")


def dev_results(kg):
    from qcover.refine import guard_eval as G
    dev = set(M.bench_split()["dev"])
    p = TF.EVS / "original" / "results.jsonl" if kg == "original" else M.S2 / "eval" / kg / "results.jsonl"
    return {q: r for q, r in G.read_results(p).items() if q in dev}


def ext_results(kg):
    from qcover.refine import guard_eval as G
    p = X.out_dir(kg) / "results.jsonl" if kg == "original" else OUT / "ext" / kg / "results.jsonl"
    return G.read_results(p) if p.exists() else {}


def error_kind(row, rt):
    """'ok' (scored), else the error type recorded for the retriever (or 'no_score')."""
    if row.get(rt + "_f1") is not None:
        return "ok"
    e = row.get(rt + "_error")
    return e.split(":")[0] if e else "no_score"


# ---------------------------------------------------------------- 1. HippoRAG replay
def hippo_retriever(kg):
    """HippoRAGRetriever on the KG as rag_eval builds it (DeepRefine's atlas_rag), its reader on the call
    cache only."""
    from qcover.refine.rag_eval import AUTOSCHEMAKG
    sys.path.insert(0, str(AUTOSCHEMAKG))
    import atlas_rag
    from pathlib import Path
    if not Path(atlas_rag.__file__).is_relative_to(AUTOSCHEMAKG):
        raise SystemExit("atlas_rag resolved to %s, not DeepRefine's copy" % atlas_rag.__file__)
    from atlas_rag.llm_generator import LLMGenerator
    from atlas_rag.llm_generator.generation_config import GenerationConfig
    from atlas_rag.retriever.hipporag import HippoRAGRetriever
    from atlas_rag.retriever.inference_config import InferenceConfig
    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient
    from qcover.refine import rag_eval as RE
    from qcover.retrievers.encoders import cached_sentence_encoder
    s = config.default()["rag_eval"]
    model, _base, _key, extra = RE.reader_endpoint(PE.READER_ENV)
    stats = Counter()
    client = LLMClient(None, CallCache(), None)                     # no transport: a cache miss fails
    cfg = GenerationConfig()
    cfg.chat_template_kwargs = {"enable_thinking": False}
    reader = LLMGenerator(client=RE.qcover_openai_client(client, extra, stats), model_name=model, default_config=cfg)
    data = RE.load_data(export_of(kg))
    r = HippoRAGRetriever(reader, cached_sentence_encoder(), data, inference_config=InferenceConfig(keyword=s["dataset"]))
    if not hasattr(r, "edge_faiss_index"):
        r.edge_faiss_index = data["edge_faiss_index"]
    return r, stats


def candidates(r, question):
    """query2edge's candidate facts before the filter (topk_nodes of them: retrieve() calls
    q2kg_fn(query, topN=topk_nodes) with the filter on) -> (facts [[head, relation, tail]], scores)."""
    import numpy as np
    from atlas_rag.retriever.hipporag import min_max_normalize
    q = r.sentence_encoder.encode([question], query_type="edge")
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    scores = min_max_normalize(r.edge_embeddings @ q[0].T)
    cands = []
    for i in np.argsort(scores)[-r.inference_config.topk_nodes:][::-1]:
        e = r.edge_list[i]
        if e[0] in r.KG.nodes and e[1] in r.KG.nodes and e in r.KG.edges:
            cands.append([r.KG.nodes[e[0]]["id"], r.KG.edges[e]["relation"], r.KG.nodes[e[1]]["id"]])
    return cands, scores


def replay(r, stats, question):
    """query2edge's steps for one question -> dict(candidates, filter_raw, kept, personalization_sum, cause)."""
    import json_repair
    cands, scores = candidates(r, question)
    before = json.dumps(dict(fact=cands), ensure_ascii=False)
    failed0 = stats["failed"]
    raw = r.llm_generator.filter_triples_with_entity_event(question, before)
    miss = stats["failed"] > failed0
    try:
        kept = json_repair.loads(raw)["fact"]
    except Exception:  # noqa: BLE001 -- query2edge then keeps the candidates
        kept = cands
    from qcover.cache import MissingRecording
    psum, n_nodes = 0.0, 0
    if kept:
        nodes = {}
        try:
            for f in kept:
                _d, ii = r.edge_faiss_index.search(r.sentence_encoder.encode(["%s %s %s" % tuple(f[:3])], query_type="search"), 1)
                e = r.edge_list[ii[0][0]]
                for n in (e[0], e[1]):
                    nodes.setdefault(n, []).append(float(scores[ii[0][0]]))
        except MissingRecording:
            miss = True
        n_nodes = len(nodes)
        psum = sum(sum(v) / len(v) for n, v in nodes.items() if n in r.KG.nodes)
    if miss:
        cause = "cache_miss"
    elif not kept:
        cause = "filter_kept_none"
    elif psum <= 0:
        cause = "zero_personalization"
    else:
        cause = "not_reproduced"
    return dict(candidates=cands, filter_raw=raw, kept=kept, nodes=n_nodes, personalization_sum=psum, cause=cause)


def hippo_diag():
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["QCOVER_OFFLINE"] = "1"
    bq = {q["_id"]: q for q in M.MA.bench()}
    eq = {q["_id"]: q for q in X.questions()}
    rows = []
    sets = [(kg, "dev", dev_results(kg), bq) for kg in DIAG_KGS] + [("original", "ext", ext_results("original"), eq)]
    errs = Counter()
    for kg, split, res, qs in sets:
        for rt in PE.RETRIEVERS:
            errs.update((kg, split, rt, error_kind(row, rt)) for row in res.values())
    by_kg = {}
    for kg, split, res, qs in sets:
        miss = [q for q, row in res.items() if row.get(HR + "_f1") is None]
        by_kg.setdefault(kg, []).append((split, miss, qs))
    for kg, parts in by_kg.items():
        r, stats = hippo_retriever(kg)
        for split, miss, qs in parts:
            for q in miss:
                d = replay(r, stats, qs[q]["question"])
                rows.append(dict(kg=kg, split=split, qid=q, question=qs[q]["question"], **d))
        del r
    TF._write_jsonl(OUT / "hippo_diag.jsonl", rows)
    (OUT / "errors.json").write_text(json.dumps([list(k) + [v] for k, v in sorted(errs.items())]), encoding="utf-8")
    c = Counter((x["kg"], x["split"], x["cause"]) for x in rows)
    for k, v in sorted(c.items()):
        print(k, v)


# ---------------------------------------------------------------- 2. evaluation (dev 500 + ext_1447)
WITH_R = True                        # (r): refine finished 2026-10-22, evaluated 2026-10-25 (its rows use their own rng stream)
KGS3 = ("original", "b", "c", "d") + (("r",) if WITH_R else ())
SPLITS = ("dev", "ext")
PAR = 3
RETRIES = 2


OUT4 = M.OUT / "step4"                # step 4: the test 500 and the topN variants
TOPN = 10
TOPN_RETRIEVERS = ("SimpleGraphRetriever", "TogV3Retriever")


def parse(split):
    """'dev' / 'ext' / 'test', or '<split>@<topN>' for a topN variant -> (split, topN)."""
    b, _, t = split.partition("@")
    return b, int(t) if t else TOPN


def base_dir(kg, split):
    """Where a KG's results on a split are: the earlier evaluations, else this step's."""
    b, t = parse(split)
    if t != TOPN:
        return OUT4 / ("topn%d" % t) / b / kg
    if b == "test":
        return TF.EVS / "original" if kg == "original" else OUT4 / "eval" / "test" / kg
    if split == "dev":
        return TF.EVS / "original" if kg == "original" else (OUT / "eval" / "dev" / "r" if kg == "r" else M.S2 / "eval" / kg)
    return X.out_dir("original") if kg == "original" else OUT / "eval" / "ext" / kg


def is_new(kg, split):
    b, t = parse(split)
    if t != TOPN:
        return True
    return (b in ("ext", "test") and kg != "original") or (b == "dev" and kg == "r")


def fix_dir(kg, split):
    return (OUT4 if parse(split)[0] == "test" else OUT) / "fix" / split / kg


def split_ids(split):
    """The question ids of a split (None for ext: all of ext_1447)."""
    b = parse(split)[0]
    return set(M.bench_split()[b]) if b in ("dev", "test") else None


def refined(kg):
    return kg == "original" or (M.S2 / "runs" / M.run_name(kg, "deeprefine") / "summary.json").exists()


def ids_file(split):
    b = parse(split)[0]
    p = (OUT if b in ("dev", "ext") else OUT4) / ("%s_qids.txt" % b)
    p.parent.mkdir(parents=True, exist_ok=True)
    ids = M.bench_split()[b] if b in ("dev", "test") else [q["_id"] for q in X.questions()]
    p.write_text("".join(q + "\n" for q in ids), encoding="utf-8")
    return p


def job_cmd(kind, kg, split):
    """rag_eval command: 'eval' = all retrievers with the HippoRAG fallback; 'fix' = HippoRAG alone with
    the fallback on the questions the earlier evaluation left without a HippoRAG score."""
    from qcover.refine import guard_eval as G
    b, t = parse(split)
    if kind == "eval":
        out, rts, qids = base_dir(kg, split), (PE.RETRIEVERS if t == TOPN else TOPN_RETRIEVERS), ids_file(split)
    else:
        out, rts = fix_dir(kg, split), [HR]
        out.mkdir(parents=True, exist_ok=True)
        rows = G.read_results(base_dir(kg, split) / "results.jsonl")
        want = split_ids(split)
        qids = out / "qids.txt"
        qids.write_text("".join(q + "\n" for q, r in rows.items() if (want is None or q in want) and r.get(HR + "_f1") is None),
                        encoding="utf-8")
    cmd = [sys.executable, "-m", "qcover.refine.rag_eval", "--data", export_of(kg), "--out", str(out), "--qids", str(qids),
           "--workers", "16", "--reader-env", PE.READER_ENV, "--retrievers", ",".join(rts), "--hipporag-empty-fallback", "--resume"]
    if b == "ext":
        cmd += ["--questions", str(X.questions_jsonl())]
    if t != TOPN:
        cmd += ["--topn", str(t)]
    return out, cmd


def jobs3():
    return [("fix", kg, s) for s in SPLITS for kg in KGS3 if not is_new(kg, s)] + \
        [("eval", kg, s) for s in SPLITS for kg in KGS3 if is_new(kg, s)]


def job_done(kind, kg, split):
    return (fix_dir(kg, split) if kind == "fix" else base_dir(kg, split)).joinpath("summary.json").exists()


def run_job(kind, kg, split):
    import subprocess
    out, cmd = job_cmd(kind, kg, split)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "stdout.log", "a", encoding="utf-8") as fh:
        subprocess.run(cmd, cwd=REPO, env=X._env(), stdout=fh, stderr=subprocess.STDOUT, check=True)


def progress3(state, lines):
    from datetime import datetime
    L = ["# step 3 进度（%s）" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "",
         "(r) refine：%s" % (_r_progress() if WITH_R else "暂停（本轮不评测）"), "", "| 任务 | KG | 题集 | 状态 | 已完成题数 |",
         "|---|---|---|---|---|"]
    for j in jobs3():
        out = fix_dir(j[1], j[2]) if j[0] == "fix" else base_dir(j[1], j[2])
        n = sum(1 for _ in open(out / "results.jsonl", encoding="utf-8")) if (out / "results.jsonl").exists() else 0
        L.append("| %s | %s | %s | %s | %d |" % (j[0], j[1], j[2], "完成" if job_done(*j) else state.get(j, "等待"), n))
    L += ["", "日志：`run.log`"] + ["- " + x for x in lines[-10:]]
    (OUT / "progress.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def _r_progress():
    rdir = M.S2 / "runs" / M.run_name("r", "deeprefine")
    if (rdir / "summary.json").exists():
        return "完成"
    n = sum(1 for _ in open(rdir / "queries.jsonl", encoding="utf-8")) if (rdir / "queries.jsonl").exists() else 0
    return "%d / %d" % (n, sum(1 for _ in open(M.S2 / "questions_r.jsonl", encoding="utf-8")))


def run3():
    """Every fix / eval job (at most PAR at once; (r)'s wait for its refine), then post3 and report3."""
    import subprocess
    import time
    OUT.mkdir(parents=True, exist_ok=True)
    me = str(Path(__file__).resolve())
    logf = open(OUT / "run.log", "a", encoding="utf-8")
    lines, t0 = [], time.time()

    def note(**kw):
        s = json.dumps(dict(time=time.strftime("%m-%d %H:%M:%S"), hours=round((time.time() - t0) / 3600, 2), **kw), ensure_ascii=False)
        logf.write(s + "\n")
        logf.flush()
        lines.append(s)
    pending = [j for j in jobs3() if not job_done(*j)]
    running, tries, state = {}, Counter(), {}
    while pending or running:
        for j, p in list(running.items()):
            if p.poll() is None:
                continue
            del running[j]
            note(job="/".join(j), rc=p.returncode)
            if p.returncode != 0 and tries[j] < RETRIES:
                tries[j] += 1
                pending.insert(0, j)
            state[j] = "完成" if p.returncode == 0 else "失败（rc %d）" % p.returncode
        for j in list(pending):
            if len(running) >= PAR:
                break
            if not refined(j[1]):
                continue
            pending.remove(j)
            running[j] = subprocess.Popen([sys.executable, me, "job", "--kind", j[0], "--kg", j[1], "--split", j[2]], cwd=REPO,
                                          env=X._env(), stdout=open(OUT / ("job_%s_%s_%s.log" % j), "a", encoding="utf-8"),
                                          stderr=subprocess.STDOUT)
            state[j] = "运行中"
            note(job="/".join(j), start=True, attempt=tries[j] + 1)
        if not running and pending and all(not refined(j[1]) for j in pending) and not _r_running():
            note(stop="(r) refine neither running nor finished: its jobs are left")
            break
        progress3(state, lines)
        time.sleep(30)
    progress3(state, lines)
    post3()
    crowd()
    report3()


def _r_running():
    import subprocess
    out = subprocess.run(["pgrep", "-f", "two_level.py refine2 --design r"], capture_output=True, text=True).stdout
    return bool(out.strip())


# ---------------------------------------------------------------- results under the protocol
def questions3():
    """{qid: question} of the benchmark and ext_1447."""
    out = {q["_id"]: q for q in M.MA.bench()}
    out.update({q["_id"]: q for q in X.questions()})
    return out


def results3(kg, split):
    """{qid: row}: the evaluation's rows, with HippoRAG's fields from the fix run where there is one."""
    from qcover.refine import guard_eval as G
    p = base_dir(kg, split) / "results.jsonl"
    if not (base_dir(kg, split) / "summary.json").exists():
        return {}
    rows = G.read_results(p)
    want = split_ids(split)
    if want is not None:
        rows = {q: r for q, r in rows.items() if q in want}
    fp = fix_dir(kg, split) / "results.jsonl"
    if not is_new(kg, split) and fp.exists():
        for q, f in G.read_results(fp).items():
            if q in rows:
                r = {k: v for k, v in rows[q].items() if not k.startswith(HR)}
                r.update({k: v for k, v in f.items() if k.startswith(HR)})
                rows[q] = r
    return rows


def fix_replies():
    import reader_fix as RX
    fix = RX.corrections()
    for p in (M.S2 / "reader_fix" / "corrections.jsonl", OUT / "reader_fix" / "corrections.jsonl",
              OUT4 / "reader_fix" / "corrections.jsonl", OUT4 / "topn_post" / "reader_fix" / "corrections.jsonl"):
        if p.exists():
            fix.update({(r["question"], r["generated"]): r["reply"] for r in _jsonl(p)})
    return fix


def corrected3(splits=SPLITS):
    """{(kg, split): rows} under the reader correction protocol, and the outputs corrected per (kg, split)."""
    import reader_fix as RX
    fix, judge, qs = fix_replies(), RX.judger(), questions3()
    out, counts = {}, {}
    for s in splits:
        for kg in KGS3:
            rows = results3(kg, s)
            if rows:
                out[(kg, s)], counts[(kg, s)] = RX.corrected(rows, PE.RETRIEVERS, fix, judge, qs)
    return out, counts


def judged3():
    jd = M.judged2()
    for p in (X.ROOT / "judge" / "judgments.jsonl", OUT / "equiv" / "judgments.jsonl", OUT4 / "equiv" / "judgments.jsonl"):
        if p.exists():
            jd.update({(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(p) if r["equivalent"] is not None})
    return jd


def post3(splits=SPLITS, store=OUT, equiv=True):
    """Reader correction of every output without an answer section not corrected yet; equiv-v1 on the
    EM-wrong corrected answers not judged yet (unless equiv is False); calls logged under `store`."""
    import reader_fail as RF
    import reader_fix as RX
    qs, have, todo = questions3(), fix_replies(), {}
    for s in splits:
        for kg in KGS3:
            for q, row in results3(kg, s).items():
                for rt in PE.RETRIEVERS:
                    gen = row.get(rt + "_generated_answer", "")
                    if row.get(rt + "_f1") is not None and RF.no_answer(gen, row.get(rt + "short_answer", "")):
                        key = (row.get("question") or qs[q]["question"], str(gen))
                        if key not in have:
                            todo.setdefault(key, None)
    if todo:
        RX.finalize(list(todo), store / "reader_fix_new")
        _merge_corrections(store)
    if not equiv:
        return
    res_c, _n = corrected3(splits)
    jd, items = judged3(), {}
    for rows in res_c.values():
        for q, row in rows.items():
            for rt in PE.RETRIEVERS:
                if row.get(rt + "_em") == 0:
                    cand = M.MA.answer(row, rt)
                    if (q, cand) not in jd:
                        s = qs[q]
                        items.setdefault((q, cand), dict(key="%s|%s" % (q, cand), qid=q, question=s["question"], reference=s["answer"],
                                                         candidate=cand, passages=[(t, "%s: %s" % (t, " ".join(ss))) for t, ss in s["context"]]))
    if items:
        TF.judge_items(items, store / "equiv_new")
        _merge_judgments(store)


def _merge_corrections(store=OUT):
    """reader_fix_new -> reader_fix/corrections.jsonl (finalize() rewrites its file on each call)."""
    p, new = store / "reader_fix" / "corrections.jsonl", store / "reader_fix_new" / "corrections.jsonl"
    rows = _jsonl(p) if p.exists() else []
    p.parent.mkdir(parents=True, exist_ok=True)
    TF._write_jsonl(p, rows + _jsonl(new))
    _append_attempts(store / "reader_fix_new", store / "reader_fix")


def _merge_judgments(store=OUT):
    p, new = store / "equiv" / "judgments.jsonl", store / "equiv_new" / "judgments.jsonl"
    rows = _jsonl(p) if p.exists() else []
    p.parent.mkdir(parents=True, exist_ok=True)
    TF._write_jsonl(p, rows + _jsonl(new))
    _append_attempts(store / "equiv_new", store / "equiv")


def _append_attempts(src, dst):
    import shutil
    a = src / "attempts.jsonl"
    if a.exists():
        with open(dst / "attempts.jsonl", "a", encoding="utf-8") as fh, open(a, encoding="utf-8") as fi:
            shutil.copyfileobj(fi, fh)
        a.unlink()


def strict_ext():
    """ext_1447 questions whose every gold paragraph, its sentences joined by spaces, is a corpus
    passage of that title character for character."""
    by = {}
    for c in X.corpus():
        by.setdefault(c["title"], set()).add(c["text"])
    out = set()
    for q in X.questions():
        ctx = {t: s for t, s in q["context"]}
        gold = list(dict.fromkeys(t for t, _i in q["supporting_facts"]))
        if gold and all(" ".join(ctx.get(t, [])) in by.get(t, ()) for t in gold):
            out.add(q["_id"])
    return out


# ---------------------------------------------------------------- 3. crowding
TOPN_RTS = ("SimpleGraphRetriever", "TogV3Retriever", "HippoRAGRetriever", "HippoRAG2Retriever")
REFINED_KGS = KGS3[1:]


def change_keys(kg):
    """The KG's added edges and relation changes (head, relation after, tail), in each retriever's
    context format: SimpleGraph 'h  r  t', ToG '(h, r, t)', HippoRAG's candidates (h, r, t)."""
    from qcover.refine import guard_eval as G
    ch = G.load_changes(M.S2 / "runs" / M.run_name(kg, "deeprefine"))
    tri = [(c["head"], c["relation"], c["tail"]) for c in ch["added_edges"]] + \
          [(c["head"], c["after"], c["tail"]) for c in ch["relation_changed"]]
    return {"SimpleGraphRetriever": {"%s  %s  %s" % t for t in tri}, "TogV3Retriever": {"(%s, %s, %s)" % t for t in tri},
            HR: {tuple(t) for t in tri}}


def displaced(a, b, changed):
    """a, b: original / refined top-N items -> (pushed out of a, entered in b, entered that is a KG change)."""
    sa, sb = set(a), set(b)
    entered = [x for x in dict.fromkeys(b) if x not in sa]
    return [x for x in dict.fromkeys(a) if x not in sb], entered, [x for x in entered if x in changed]


def crowd():
    """For the retrievers that use topN, the dev questions whose EM (correction protocol) went 1 -> 0:
    the top-N items of original and the refined KG (SimpleGraph / ToG: the triples given to the reader;
    HippoRAG2: the passages; HippoRAG: the passages, and its 10 candidate facts before the triple filter,
    replayed offline) -> OUT / crowd.json."""
    os.environ["QCOVER_OFFLINE"] = "1"
    res_c, _n = corrected3()
    base = res_c[("original", "dev")]
    qs = questions3()
    broken = {}
    for kg in REFINED_KGS:
        rows = res_c.get((kg, "dev"))
        if rows:
            for rt in TOPN_RTS:
                broken[(kg, rt)] = [q for q in base if base[q].get(rt + "_em") == 1 and rows.get(q, {}).get(rt + "_em") == 0]
    need = sorted({q for (kg, rt), v in broken.items() if rt == HR for q in v})
    cands = {}
    for kg in ("original",) + tuple(k for k in REFINED_KGS if (k, HR) in broken):
        want = need if kg == "original" else broken[(kg, HR)]
        if want:
            r, _stats = hippo_retriever(kg)
            cands[kg] = {q: [tuple(x) for x in candidates(r, qs[q]["question"])[0]] for q in want}
            del r
    out = []
    for (kg, rt), ids in broken.items():
        chg = change_keys(kg).get(rt, set())
        rows = res_c[(kg, "dev")]
        for q in ids:
            rec = dict(kg=kg, rt=rt, qid=q, question=qs[q]["question"], answer=qs[q]["answer"],
                       before=M.MA.answer(base[q], rt), after=M.MA.answer(rows[q], rt))
            p, e, ec = displaced(base[q].get(rt + "_passages") or [], rows[q].get(rt + "_passages") or [], chg)
            rec.update(pushed=p, entered=e, entered_changed=ec)
            if rt == HR:
                p2, e2, ec2 = displaced(cands["original"][q], cands[kg][q], chg)
                rec.update(cand_pushed=[list(x) for x in p2], cand_entered=[list(x) for x in e2], cand_entered_changed=[list(x) for x in ec2])
            out.append(rec)
    TF._write_jsonl(OUT / "crowd.jsonl", out)


# ---------------------------------------------------------------- report
def _sig_line(rt, kg, label, base, new, ids, right, rng):
    import numpy as np  # noqa: F401
    from qcover.refine import guard_eval as G
    A = M.A
    s = A.paired_stats([(new[q][rt + "_f1"] - base[q][rt + "_f1"]) * 100 for q in ids], rng)
    e = A.paired_stats([(new[q][rt + "_em"] - base[q][rt + "_em"]) * 100 for q in ids], rng)
    up, down = M.turned(base, new, rt, ids, right)
    f = G.flips({q: new[q] for q in ids}, {q: new[q] for q in ids}, rt)
    return "| %s | %s | %d | %.2f | %.2f | %+.2f [%+.2f, %+.2f] | %.3g | %d / %d | %+.2f [%+.2f, %+.2f] | %d / %d（%+d） |" % (
        PE.LABEL[rt], label, s["n"], 100 * f["f1"], 100 * f["em"], s["mean"], s["lo"], s["hi"], s["p_sign"], s["up"], s["down"],
        e["mean"], e["lo"], e["hi"], up, down, up - down)


def report3():
    import numpy as np
    from qcover.refine import guard_eval as G
    from qcover.refine.rag_eval import attempt_totals
    res_c, counts = corrected3()
    jd = judged3()

    def right(row, q, rt):
        if not row or row.get(rt + "_em") is None:
            return None
        return row[rt + "_em"] == 1 or bool(jd.get((q, M.MA.answer(row, rt))))
    lab = dict(original="original", **{k: M.S2_LABEL[k] for k in M.S2_DESIGNS})
    L = ["# 两层划分：第 3 步", "",
         "代码：`experiments/two_level_s3.py`（HippoRAG 回退：`qcover.refine.rag_eval.hipporag_empty_fallback`）；结果在 "
         "`runs/refine/two_level/step3/`（git 忽略）。预注册：`reports/two_level/prereg.md`（先于本步任何新评测提交）。只列数字，不作结论。", ""]
    # 1. HippoRAG
    diag = _jsonl(OUT / "hippo_diag.jsonl")
    errs = json.loads((OUT / "errors.json").read_text(encoding="utf-8"))
    L += ["## 1. HippoRAG 缺分", "",
          "诊断：对补分前每道没有 HippoRAG 分数的题，在调用缓存上离线重放 HippoRAGRetriever.query2edge（DeepRefine 的 atlas_rag，"
          "QCOVER_OFFLINE，不产生新调用）：过滤前的 10 条候选边、阅读模型三元组过滤的输出、剩下的 personalization。", "",
          "| KG | 题集 | 题数 | 缺分 | 报错（类型：题数） | 超时 | 检索为空（过滤后 0 条） | 其他 | 重放未复现 / 缓存缺失 |", "|---|---|---|---|---|---|---|---|---|"]
    for kg, split in [(k, "dev") for k in DIAG_KGS] + [("original", "ext")]:
        e = Counter({x[3]: x[4] for x in errs if x[0] == kg and x[1] == split and x[2] == HR})
        n = sum(e.values())
        d = Counter(x["cause"] for x in diag if x["kg"] == kg and x["split"] == split)
        other_rt = sum(x[4] for x in errs if x[0] == kg and x[1] == split and x[2] != HR and x[3] != "ok")
        L.append("| %s | %s | %d | %d | %s | %d | %d | %d | %d |" % (
            lab[kg], split, n, n - e["ok"], "；".join("%s：%d" % (k, v) for k, v in e.items() if k != "ok") or "0",
            sum(v for k, v in e.items() if "imeout" in k), d["filter_kept_none"], d["zero_personalization"],
            d["not_reproduced"] + d["cache_miss"]))
        if other_rt:
            L.append("| （其他检索器出错 %d） | | | | | | | | |" % other_rt)
    L += ["", "其他四个检索器在这些评测中没有出错的题。" if not any(x[2] != HR and x[3] != "ok" for x in errs) else "", "",
          "例子（检索为空；过滤前 10 条候选 → 过滤输出）：", ""]
    for x in diag[:N_EXAMPLES]:
        L.append("- %s / %s：%s 候选：%s → `%s`" % (lab[x["kg"]], x["split"], x["question"],
                                                 "；".join("(%s, %s, %s)" % tuple(c) for c in x["candidates"]), x["filter_raw"].strip()))
    L += ["", "修复（预注册第 4 节）：过滤后一条都不剩时，过滤前的 10 条候选按 query2edge 处理过滤结果的同一步骤计算节点分数；"
          "已有评测只对缺分题重跑 HippoRAG（其余题不变），本步新做的评测从头开启该规则。", "",
          "| KG | 题集 | 题数 | 回退触发 | 补分后有 HippoRAG 分数 |", "|---|---|---|---|---|"]
    for s in SPLITS:
        for kg in KGS3:
            rows = res_c.get((kg, s))
            if not rows:
                L.append("| %s | %s | 未完成 | | |" % (lab[kg], s))
                continue
            if is_new(kg, s):
                fb = sum(1 for r in G.read_results(base_dir(kg, s) / "results.jsonl").values() if r.get(HR + "_fallback"))
            else:
                fp = fix_dir(kg, s) / "results.jsonl"
                fb = sum(1 for r in G.read_results(fp).values() if r.get(HR + "_fallback")) if fp.exists() else 0
            L.append("| %s | %s | %d | %d | %d |" % (lab[kg], s, len(rows), fb, sum(1 for r in rows.values() if r.get(HR + "_f1") is not None)))
    L.append("")
    # 2. evaluation
    ext_ids = [q["_id"] for q in X.questions()]
    strict = strict_ext()
    groups = [("dev 500", "dev", None), ("ext_1447", "ext", None), ("合并（dev 500 + ext_1447）", "both", None),
              ("ext「金标段落全部在语料中」（忽略空白，= ext_1447 构建条件）", "ext", None),
              ("ext 严格子集（金标段落句子以空格拼接后与同标题语料段落逐字一致）", "ext", strict)]
    L += ["## 2. 评测", "",
          "协议见预注册第 3 节：paper_eval 五检索器、topN = 10、Llama-3.1-8B-Instruct-Turbo、PYTHONHASHSEED=0、阅读修正协议；"
          "original 的 dev 结果来自 `eval_paper_seed0`，ext 结果来自 `ext_eval`（同一设置），HippoRAG 缺分题按第 1 节补分。"
          "ΔF1 / ΔEM 为相对 original 的百分点，95%% 区间为逐题配对 bootstrap 10000 次（种子 %d），p 为 F1 符号检验；变对 / 变错：对 = EM 为 1 或 "
          "equiv-v1 等价。每个比较只用 original 与该 KG 都有分数的题（补分后应为全部）。" % config.seed(), ""]
    rng = np.random.default_rng(config.seed())
    rng_r = np.random.default_rng(config.seed())          # (r)'s rows: their own stream, so the others' are as first reported
    for title, split, subset in groups:
        if title.startswith("ext「"):
            L += ["### %s" % title, "", "与 ext_1447 相同（%d 题），不重复列出。" % len(ext_ids), ""]
            continue
        res = {}
        for kg in KGS3:
            if split == "both":
                if (kg, "dev") in res_c and (kg, "ext") in res_c:
                    res[kg] = dict(res_c[(kg, "dev")], **res_c[(kg, "ext")])
            elif (kg, split) in res_c:
                res[kg] = {q: r for q, r in res_c[(kg, split)].items() if subset is None or q in subset}
        if "original" not in res:
            continue
        base = res["original"]
        L += ["### %s（%d 题）" % (title, len(base)), "",
              "| 检索器 | KG | 题数 | F1 | EM | ΔF1 [95% 区间] | p | F1 变好 / 变差 | ΔEM [95% 区间] | 变对 / 变错（净） |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for rt in PE.RETRIEVERS:
            f0 = G.flips(base, base, rt)
            L.append("| %s | original | %d | %.2f | %.2f | | | | | |" % (PE.LABEL[rt], sum(1 for r in base.values() if r.get(rt + "_f1") is not None),
                                                                     100 * f0["f1"], 100 * f0["em"]))
            for kg in KGS3[1:]:
                if kg not in res:
                    L.append("| %s | %s | 未完成 | | | | | | | |" % (PE.LABEL[rt], lab[kg]))
                    continue
                ids = [q for q in base if base[q].get(rt + "_f1") is not None and res[kg].get(q, {}).get(rt + "_f1") is not None]
                L.append(_sig_line(rt, kg, lab[kg], base, res[kg], ids, right, rng_r if kg == "r" else rng))
        L.append("")
    # sensitivity: the 349
    from qcover.refine import guard_eval as G2
    raw = {kg: G2.read_results(base_dir(kg, "dev") / "results.jsonl") for kg in DIAG_KGS}
    s349 = [q for q in M.bench_split()["dev"] if all(raw[kg].get(q, {}).get(HR + "_f1") is not None for kg in DIAG_KGS)]
    L += ["### 敏感性：HippoRAG，dev 上第 2 步的共同有分题（补分前 original、(b)、(c)、(d) 都有分，%d 题）" % len(s349), "",
          "| 检索器 | KG | 题数 | F1 | EM | ΔF1 [95% 区间] | p | F1 变好 / 变差 | ΔEM [95% 区间] | 变对 / 变错（净） |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    base = res_c[("original", "dev")]
    for kg in KGS3[1:]:
        if (kg, "dev") in res_c:
            new = res_c[(kg, "dev")]
            ids = [q for q in s349 if base[q].get(HR + "_f1") is not None and new.get(q, {}).get(HR + "_f1") is not None]
            L.append(_sig_line(HR, kg, lab[kg], base, new, ids, right, rng_r if kg == "r" else rng))
    L.append("")
    L.append("阅读修正改动的输出数：" + "；".join("%s / %s %d" % (lab[k], s, sum(v for x, v in c.items() if x != "missing"))
                                          for (k, s), c in sorted(counts.items())))
    L.append("")
    # 3. crowding
    L += _crowd_section(lab)
    # cost
    rin, rout = TG_price("QCOVER_REFINE")
    jin, jout = TG_price("QCOVER_JUDGE")
    qin, qout = TG_price(PE.READER_ENV)
    parts = []                                             # (r)'s refine is costed in step2.md
    for s in SPLITS:
        for kg in KGS3:
            d = fix_dir(kg, s) if not is_new(kg, s) else base_dir(kg, s)
            parts.append(("%s %s / %s" % ("HippoRAG 补分" if not is_new(kg, s) else "评测", lab[kg], s), [d / "attempts.jsonl"], qin, qout))
    parts += [("阅读修正（finalize-v1）", [OUT / "reader_fix" / "attempts.jsonl"], qin, qout),
              ("equiv-v1", [OUT / "equiv" / "attempts.jsonl"], jin, jout)]
    L += ["## 费用", "", "| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"]
    tot = 0.0
    for name, paths, a, b in parts:
        t = Counter()
        for p in paths:
            if p.exists():
                t.update(attempt_totals(p))
        if not t["calls"]:
            continue
        c = (t["prompt_tokens"] * a + t["completion_tokens"] * b) / 1e6
        tot += c
        L.append("| %s | %d | %d | %.4f |" % (name, t["calls"], t["cached"], c))
    L += ["| 合计 | | | %.4f |" % tot, "", "第 1 项诊断与第 3 项挤占检查为离线（调用缓存），无费用。refine / 判定：DeepSeek V4.1 Flash；"
          "阅读：Llama-3.1-8B-Instruct-Turbo；按 .env 价格，只计未命中缓存的调用。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "step3.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def TG_price(prefix):
    import text_grounded_generate as TG
    return TG._price(prefix)


def _crowd_section(lab):
    p = OUT / "crowd.jsonl"
    if not p.exists():
        return ["## 3. 挤占检查", "", "未运行。", ""]
    rows = _jsonl(p)
    L = ["## 3. 挤占检查（dev，阅读修正协议下 EM 1 → 0 的题）", "",
         "代码核对（atlas_rag，rag_eval 传 topN = 10）：SimpleGraph 取 faiss 最近的 topN 条三元组；ToG 起始节点取 2 × topN 个、每轮剪枝保留 topN 条路径；"
         "HippoRAG / HippoRAG2 输出 topN 个段落（其内部候选边数取 InferenceConfig 的 topk，不随 topN 变）；Subgraph 的 retrieve 不读 topN（不在此列）。", "",
         "比较对象：SimpleGraph / ToG = 交给阅读模型的三元组；HippoRAG / HippoRAG2 = top-N 段落；HippoRAG 另比较其过滤前的 10 条候选边（离线重放）。"
         "挤出 = original 的 top-N 中有、refine 后没有；改动进入 = refine 后新进入 top-N 的项中有该 KG 的新增边或关系修正边（段落无法对应到边，不计）。"
         "挤占 = 同时有挤出与改动进入。", "",
         "| 检索器 | KG | EM 变错 | 有挤出 | 有改动进入 | 挤占（占变错 %） |", "|---|---|---|---|---|---|"]
    for rt in TOPN_RTS:
        for kg in REFINED_KGS:
            rs = [r for r in rows if r["rt"] == rt and r["kg"] == kg]
            if not rs and not any(r["kg"] == kg for r in rows):
                continue
            for tag, pk, ek in (("", "pushed", "entered_changed"),) + ((("（候选边）", "cand_pushed", "cand_entered_changed"),) if rt == HR else ()):
                n = len(rs)
                pu = sum(1 for r in rs if r[pk])
                en = sum(1 for r in rs if r[ek])
                both = sum(1 for r in rs if r[pk] and r[ek])
                L.append("| %s%s | %s | %d | %d | %d | %d（%.1f%%） |" % (PE.LABEL[rt], tag, lab[kg], n, pu, en, both, 100 * both / max(n, 1)))
    L += ["", "例子（每个检索器 3 个挤占题；HippoRAG 用候选边）：", ""]
    for rt in TOPN_RTS:
        pk, ek = ("cand_pushed", "cand_entered_changed") if rt == HR else ("pushed", "entered_changed")
        ex = [r for r in rows if r["rt"] == rt and r[pk] and r[ek]][:N_EXAMPLES]
        if not ex:
            L.append("- %s：无挤占题" % PE.LABEL[rt])
        for r in ex:
            fmt = (lambda x: "(%s, %s, %s)" % tuple(x)) if rt == HR else (lambda x: x[:160])
            L.append("- %s / %s：%s（答案 %s；original 答「%s」→ refine 后答「%s」）挤出：%s；改动进入：%s" % (
                PE.LABEL[rt], lab[r["kg"]], r["question"], r["answer"], r["before"], r["after"],
                "；".join(fmt(x) for x in r[pk][:3]), "；".join(fmt(x) for x in r[ek][:3])))
    L.append("")
    return L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["hippo_diag", "run", "job", "post", "report", "crowd"])
    ap.add_argument("--kind", choices=["fix", "eval"])
    ap.add_argument("--kg", choices=("original", "b", "c", "d", "r"))
    ap.add_argument("--split", choices=SPLITS)
    args = ap.parse_args(argv)
    if args.stage == "job":
        return run_job(args.kind, args.kg, args.split)
    {"hippo_diag": hippo_diag, "run": run3, "post": post3, "report": report3, "crowd": crowd}[args.stage]()


if __name__ == "__main__":
    main()
