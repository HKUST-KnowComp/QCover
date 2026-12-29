"""Batch refine, full run: questions over the B* = 56 regions, batch-v1 (E) / batch-v1-direct (F) over every region,
downstream evaluation, with live progress.

    PYTHONPATH=src:third_party python experiments/batch_full.py plan     # offline: regions, groups, foci
    PYTHONPATH=src:third_party python experiments/batch_full.py run      # every stage, resumable
    python experiments/progress.py                                       # live progress (see that script)

1. Regions: batch_refine's first level at B* = 56 (CERT inside every component over capacity; the other components
   packed first-fit in the order of their smallest node index -- the quality check's regions). Second level: inside
   every region, each connected component on its own, CERT's partition with b = 5 (hub charge capped at b, as
   two_level); one anchor per group with triples (two_level.group_anchor: k = 1, r = 0, allowed anchors S \\ N).
   Questions: single-v3 (two_level.v3_generator; DeepSeek V4.1 Flash, temperature 0, 3 asked, the first k = 2
   passing kept); the focus passage is the passage titled by the anchor (else the first of the context); the context
   is the anchor's B* region: the provenance passages of the region's triples (TripleSources), the anchor's own first,
   at most 6 passages / 1500 words (qcover.refine.check.select_passages, as two_level).
2. Refine: (E) batch-v1, (F) batch-v1-direct; a batch = one region's questions (regions without questions skipped),
   regions in order, each group from its own copy of the original KG, cumulative; settings as batch_refine (inserts
   and relation fixes only, single_edge's old_fact rule). edit-v1 on 50 random changes per group (seed 2026) and on
   every change hitting one of the 122 dev recoverable missing facts.
3. Evaluation, 2447 questions (dev 500 + ext_1447 + test 500): topN 10 with step 3's protocol (five retrievers,
   HippoRAG empty-filter fallback, reader correction, equiv-v1); topN 20 SimpleGraph / ToG, EM / F1 only; next to
   original and step 2's (b).
Progress: every stage writes runs/batch_full/progress/<stage>.json (atomic; every 10 units or 30 s); the run merges
them into progress.json / progress.md every 30 s.
Report: reports/batch/full.md. Numbers only.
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
import batch_refine as BR  # noqa: E402
import progress as PG  # noqa: E402
import two_level as M  # noqa: E402

OUT = REPO / "runs" / "batch_full"
REP = config.reports_dir() / "batch"
B_STAR, B_GROUP, K = 56, 5, 2
SEED = config.seed()
GROUPS = {"E": "batch-v1", "F": "batch-v1-direct"}
KLAB = {"original": "original", "b": "(b) step2 逐条 refine（11382 题）", "E": "(E) batch-v1，每批 = 区域", "F": "(F) batch-v1-direct，每批 = 区域"}
EVAL_SPLITS = ("dev", "ext", "test", "dev@20", "ext@20", "test@20")
PAR = 3
SEQ = {"gen": 1, "refine_E": 2, "refine_F": 3, "judge": 4, "post": 90, "report": 99}
DATASET = "2wiki"                           # qcover dataset (experiments/hotpot_full.py sets "hotpotqa")
MAX_TOKENS = 8192                           # a batch call's output limit (BatchRun's default)


def _jsonl(p):
    return M._jsonl(p)


# ---------------------------------------------------------------- progress
class Progress:
    """One stage's progress file, rewritten atomically every 10 ticks or 30 s."""

    def __init__(self, stage, total, cost=None, out=None, seq=None):
        self.stage, self.total, self.cost = stage, total, cost or (lambda: 0.0)
        self.out, self.seq = out or OUT, seq
        self.done = self.failures = self.retries = 0
        self.last_error, self.status = None, "running"
        self.t0, self.t_last, self.n_last = time.time(), 0.0, 0
        (self.out / "progress").mkdir(parents=True, exist_ok=True)
        self.write(force=True)

    def tick(self, n=1, failures=0, retries=0, error=None):
        self.done += n
        self.failures += failures
        self.retries += retries
        if error:
            self.last_error = error
        self.write()

    def write(self, force=False, status=None):
        if status:
            self.status = status
        now = time.time()
        if not force and self.done - self.n_last < 10 and now - self.t_last < 30:
            return
        self.t_last, self.n_last = now, self.done
        el = now - self.t0
        eta = el / self.done * (self.total - self.done) if self.done and self.total else None
        try:
            cost = float(self.cost())
        except Exception:  # noqa: BLE001 -- a partial attempts file: keep going
            cost = None
        seq = self.seq if self.seq is not None else SEQ.get(self.stage.split(":")[0], 50)
        row = dict(stage=self.stage, seq=seq, status=self.status, done=self.done, total=self.total,
                   elapsed_s=round(el, 1), eta_s=None if eta is None else round(eta, 1), cost_usd=cost, failures=self.failures,
                   retries=self.retries, last_error=self.last_error, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
        p = self.out / "progress" / (self.stage.replace(":", "_").replace("@", "_") + ".json")
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)

    def close(self, status="done"):
        self.write(force=True, status=status)


def cost_of(parts):
    """parts: [(attempts path, price prefix)] -> $ of the uncached calls."""
    from qcover.refine.rag_eval import attempt_totals
    import text_grounded_generate as TG
    c = 0.0
    for p, prefix in parts:
        if Path(p).exists():
            t = attempt_totals(p)
            a, b = TG._price(prefix)
            c += (t["prompt_tokens"] * a + t["completion_tokens"] * b) / 1e6
    return c


def merge_progress():
    PG.merged(OUT, PG.load(OUT))


def datasets_spec():
    from qcover.io import datasets
    return datasets.spec(DATASET)


# ---------------------------------------------------------------- 1. regions, groups, questions
def setup():
    S = BR.setup(B_STAR)                       # first-fit regions, their triples, (b)'s questions per region, kinds
    return S


def groups_and_anchors(S):
    """[(region, group key, anchor index or None)] for the groups with triples, components on their own."""
    from qcover import hubs
    from qcover.io import datasets
    from qcover.io.graph import components, internal_weight
    from qcover.partition.cert import hybrid_partition
    G = S["G"]
    st = datasets.load_store(DATASET)
    N = hubs.build_N(G["g"], st)[0]
    A, h = G["g"].A, G["h"]
    hc = np.minimum(h, B_GROUP)
    out = []
    for rid, v in enumerate(S["regs"]):
        k = 0
        for comp in sorted(components(A, v.astype(np.int32)), key=lambda c: int(min(c))):
            comp = np.sort(np.asarray(comp, dtype=np.int64))
            hy = hybrid_partition(A, comp.astype(np.int32), B_GROUP, hc, tree_solver="dp")
            for grp in hy["regions"]:
                grp = np.sort(np.asarray(grp, dtype=np.int64))
                if internal_weight(A, grp) + float(hc[grp].sum()) <= 0:
                    continue
                anc, _t = M.group_anchor(A, grp, h, N)
                out.append((rid, "g%d" % k, None if anc is None else int(anc)))
                k += 1
    return out


def gen_context(S):
    """two_level-style context over the B* regions: region_ctx(region, first titles), text, by_title."""
    from qcover.generate import text_grounded as T
    from qcover.refine.check import select_passages
    from qcover.refine.passages import TripleSources
    data = S["data"]
    sources = TripleSources(data, dataset=DATASET)
    text, kg, el = data["text_dict"], data["KG"], data["edge_list"]
    by_title = {}
    for k, v in text.items():
        by_title.setdefault(T.title(v).strip().lower(), k)
    name = lambda n: kg.nodes[n].get("id", n)  # noqa: E731

    def region_ctx(r, first):
        idx = S["tri"].get(r, [])
        weight = Counter(t for e in idx for t in sources.sources[e])
        cands = [(t, x, weight[t]) for t, x in sources.passages_for_edges(idx)]
        chosen, _d, _c = select_passages(cands, first)
        lines = ["%s | %s | %s" % (name(el[e][0]), kg.edges[el[e]].get("relation", ""), name(el[e][1])) for e in idx]
        return [list(el[e]) for e in idx], [list(p) for p in chosen], lines
    return dict(region_ctx=region_ctx, text=text, by_title=by_title)


def stage_gen(S):
    """single-v3 for every anchor; questions.jsonl (qid, region, kind, focus, question, answer, evidence, focus_passage)."""
    import text_grounded_generate as TG
    qp = OUT / "questions.jsonl"
    if qp.exists():
        return
    names = S["G"]["g"].names
    ga = groups_and_anchors(S)
    jobs = sorted({(rid, names[a]) for rid, _k, a in ga if a is not None})
    ctx = gen_context(S)
    client, model, extra, att = TG.judge_client(OUT / "gen")
    gen = M.v3_generator(ctx, client, model, extra)
    pg = Progress("gen", len(jobs), cost=lambda: cost_of([(OUT / "gen" / "attempts.jsonl", "QCOVER_JUDGE")]))

    def one(job):
        try:
            x = gen(job)
        except Exception as exc:  # noqa: BLE001 -- recorded, the stage goes on
            x = dict(region=job[0], focus=job[1], status="error", questions=[], error=type(exc).__name__ + ": " + str(exc))
        pg.tick(failures=int(x["status"] not in ("ok", "no_valid_question")), retries=int(x.get("draw") or 0),
                error=x.get("error") if x["status"] not in ("ok", "no_valid_question") else None)
        return x
    recs = M.A._pool(one, jobs, workers=16)
    att.close()
    by = {(x["region"], x["focus"]): x for x in recs}
    rows = []
    for rid, key, a in ga:
        if a is None:
            continue
        x = by[(rid, names[a])]
        for j, q in enumerate(x["questions"][:K]):
            rows.append(dict(qid="bf-r%d-%s-q%d" % (rid, key, j), region=rid, kind=S["kinds"][rid], focus=names[a], question=q["question"],
                             answer=q["answer"], evidence=q["evidence"], focus_passage=x["focus_passage"]))
    M.TF._write_jsonl(OUT / "generations.jsonl", [{k: v for k, v in x.items() if k not in ("edges", "passages", "original_chunk")}
                                                  for x in recs])
    M.TF._write_jsonl(OUT / "groups.jsonl", [dict(region=r, key=k, anchor=None if a is None else names[a]) for r, k, a in ga])
    tmp = qp.with_suffix(".tmp")
    M.TF._write_jsonl(tmp, rows)
    os.replace(tmp, qp)
    pg.close()


# ---------------------------------------------------------------- 2. refine
def items(S, gname):
    qs = _jsonl(OUT / "questions.jsonl")
    text = S["data"]["text_dict"]
    el = S["data"]["edge_list"]
    by = {}
    for q in qs:
        by.setdefault(q["region"], []).append(q)
    out = []
    for rid in sorted(by):
        batch = by[rid]
        pas = {}
        for q in batch:
            if q["focus_passage"] in text:
                pas.setdefault(q["focus_passage"], text[q["focus_passage"]])
        out.append(dict(key="%s-r%d" % (gname, rid), qids=[q["qid"] for q in batch], questions=[q["question"] for q in batch],
                        edges=[tuple(el[e]) for e in S["tri"].get(rid, [])], passages=list(pas.items()),
                        meta=dict(region=rid, kind=S["kinds"][rid])))
    return out


def stage_refine(gname):
    """One group in its own process."""
    import check_mode as CMX
    from qcover.refine import batch as BB
    from qcover.refine import runner as RR
    from qcover.refine import single_edge as SEB
    from qcover.retrievers.encoders import cached_sentence_encoder
    rdir = OUT / "runs" / gname
    if (rdir / "summary.json").exists():
        return
    S = setup()
    its = items(S, gname)
    rdir.mkdir(parents=True, exist_ok=True)
    pg = Progress("refine_%s" % gname, len(its), cost=lambda: cost_of([(rdir / "llm_attempts.jsonl", "QCOVER_REFINE"),
                                                                       (rdir / "attempts.jsonl", "QCOVER_JUDGE")]))
    is_wrong = M.relation_judge(rdir)
    RR.build_deeprefine = lambda data, enc, llm, settings: SEB.build(data, enc, llm, settings, is_wrong, insert_only=True)
    client, model, extra, att = CMX.refine_client(rdir)

    class Run(BB.BatchRun):
        def _record(self, i, prop, lines, tmap, plines, reproposed):
            rec = super()._record(i, prop, lines, tmap, plines, reproposed)
            pg.tick(failures=int(rec["parse_status"] != "ok"), retries=max(0, rec["llm_calls"] - 1) + int(bool(reproposed)),
                    error=None if rec["parse_status"] == "ok" else "batch %s: %s" % (rec["qid"], rec["parse_status"]))
            return rec
    run = Run(gname, its, client, model, extra, version=GROUPS[gname], root=OUT / "runs", settings=RR.refine_settings(checkpoint_every=50),
              workers=8, max_tokens=MAX_TOKENS)
    run.start(cached_sentence_encoder(), None, dataset=DATASET, run_info=dict(group=gname, version=GROUPS[gname], b_star=B_STAR,
                                                                               max_tokens=MAX_TOKENS))
    pg.done = run.done
    run.refine_all()
    run.finish(export=True, kg_name=datasets_spec()["kg_name"])
    att.close()
    pg.close()


def changes(S, gname):
    """[(qid, (s, r, o), kind, question, passages)] of a group's KG changes (added edges, relation replace / merge)."""
    its = {it["key"]: it for it in items(S, gname)}
    out = []
    for r in _jsonl(OUT / "runs" / gname / "queries.jsonl"):
        qtext = dict(zip(r["batch_qids"], r["questions"]))
        pas = [t for _tid, t in its[r["qid"]]["passages"]]
        for e in r["edits"]:
            if e["status"] != "ok":
                continue
            if "added" in (e.get("write_outcomes") or []):
                out.append((e["qid"], tuple(e["triple"]), "insert", qtext[e["qid"]], pas))
            for u in e.get("relation_updates") or []:
                if u["mode"] in ("replace", "merge"):
                    out.append((e["qid"], (u["sub"], u["proposed"], u["obj"]), "relation", qtext[e["qid"]], pas))
    return out


def stage_judge(S):
    from qcover.generate.checks import norm
    from qcover.refine import edit_judge as E
    import text_grounded_generate as TG
    if (OUT / "edit_judge.jsonl").exists():
        return
    text = S["data"]["text_dict"]
    dev = [f for f in M.facts() if f["split"] == "dev"]
    fit = lambda x, y: bool(x) and bool(y) and (x in y or y in x)  # noqa: E731
    client, model, extra, att = TG.judge_client(OUT / "edit_judge")
    its_all = []
    for gname in GROUPS:
        ch = changes(S, gname)
        rng = np.random.default_rng(SEED)
        pick = sorted(rng.choice(len(ch), size=min(50, len(ch)), replace=False).tolist()) if ch else []
        its = [dict(key="%s|%d|%s" % (gname, i, "|".join(ch[i][1])), kind="sample", group=gname, qid=ch[i][0], change=ch[i][2],
                    edit="Insert the fact: (%s, %s, %s)" % ch[i][1], question=ch[i][3], passages=ch[i][4]) for i in pick]
        for f in dev:
            ms, _mr, mo = (norm(x) for x in f["gap"]["missing_fact"])
            for (_q, t, kind, _qq, _p) in ch:
                a, b = norm(t[0]), norm(t[2])
                if (fit(ms, a) and fit(mo, b)) or (fit(ms, b) and fit(mo, a)):
                    its.append(dict(key="%s|hit|%s|%s" % (gname, f["qid"], "|".join(t)), kind="hit", group=gname, qid=f["qid"], change=kind,
                                    edit="Insert the fact: (%s, %s, %s)" % t, question=f["sentence"],
                                    passages=[text[t_] for t_ in f["passage_ids"] if t_ in text]))
        its_all += its
    pg = Progress("judge", len(its_all), cost=lambda: cost_of([(OUT / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]))

    def one(it):
        v = E.judge_edit(client, model, extra, it)
        pg.tick()
        return v
    vs = M.A._pool(one, its_all)
    att.close()
    M.TF._write_jsonl(OUT / "edit_judge.jsonl", [dict({k: v for k, v in it.items() if k != "passages"}, **v) for it, v in zip(its_all, vs)])
    pg.close()


# ---------------------------------------------------------------- 3. evaluation (two_level_s3's machinery, E / F added)
def patch_s3():
    import two_level_s3 as S3
    if getattr(S3, "_batch_full_patched", False):
        return S3
    base, exp, new, fix, jud = S3.base_dir, S3.export_of, S3.is_new, S3.fix_replies, S3.judged3

    def base_dir(kg, split):
        if kg in GROUPS:
            b, t = S3.parse(split)
            return OUT / "eval" / ("topn%d" % t) / b / kg
        return base(kg, split)

    def fix_replies():
        out = fix()
        for st in ("post10", "post20"):
            p = OUT / st / "reader_fix" / "corrections.jsonl"
            if p.exists():
                out.update({(r["question"], r["generated"]): r["reply"] for r in _jsonl(p)})
        return out

    def judged3():
        out = jud()
        p = OUT / "post10" / "equiv" / "judgments.jsonl"
        if p.exists():
            out.update({(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(p) if r["equivalent"] is not None})
        return out
    S3.base_dir = base_dir
    S3.export_of = lambda kg: str(OUT / "runs" / kg / "export") if kg in GROUPS else exp(kg)
    S3.is_new = lambda kg, split: True if kg in GROUPS else new(kg, split)
    S3.fix_replies = fix_replies
    S3.judged3 = judged3
    S3.KGS3 = ("original", "b") + tuple(GROUPS)
    S3._batch_full_patched = True
    return S3


def eval_jobs():
    return [(kg, s) for kg in GROUPS for s in EVAL_SPLITS]


def eval_total(split):
    S3 = patch_s3()
    b = S3.parse(split)[0]
    return 500 if b in ("dev", "test") else len(S3.X.questions())


def stage_eval():
    """Every eval job (at most PAR at once), progress from each job's results / attempts."""
    S3 = patch_s3()
    me = str(Path(__file__).resolve())
    pending = [j for j in eval_jobs() if not (S3.base_dir(*j) / "summary.json").exists()]
    running, tries, pgs = {}, Counter(), {}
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
                _eval_progress(S3, j, pgs[j])
                pgs[j].close("done" if p.returncode == 0 else "failed")
        while pending and len(running) < PAR:
            j = pending.pop(0)
            out = S3.base_dir(*j)
            out.mkdir(parents=True, exist_ok=True)
            if j not in pgs:
                pgs[j] = Progress("eval:%s:%s" % j, eval_total(j[1]), cost=lambda o=out: cost_of([(o / "attempts.jsonl", S3.PE.READER_ENV)]))
            running[j] = subprocess.Popen([sys.executable, me, "job", j[0], j[1]], cwd=REPO, env=S3.X._env(),
                                          stdout=open(out / "job.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT)
        for j in running:
            _eval_progress(S3, j, pgs[j])
        merge_progress()
        time.sleep(30)


def _eval_progress(S3, j, pg):
    out = S3.base_dir(*j)
    rows = _jsonl(out / "results.jsonl") if (out / "results.jsonl").exists() else []
    pg.done = len(rows)
    pg.failures = sum(1 for r in rows if r.get("error"))
    errs = [r["error"] for r in rows if r.get("error")]
    if errs:
        pg.last_error = errs[-1][:200]
    if (out / "attempts.jsonl").exists():
        pg.retries = sum(1 for line in open(out / "attempts.jsonl", encoding="utf-8") if '"status": "ok"' not in line)
    pg.write(force=True)


def run_job(kg, split):
    S3 = patch_s3()
    S3.run_job("eval", kg, split)


def stage_post():
    S3 = patch_s3()
    pg = Progress("post", 2, cost=lambda: cost_of([(OUT / "post10" / "reader_fix" / "attempts.jsonl", S3.PE.READER_ENV),
                                                    (OUT / "post10" / "equiv" / "attempts.jsonl", "QCOVER_JUDGE"),
                                                    (OUT / "post20" / "reader_fix" / "attempts.jsonl", S3.PE.READER_ENV)]))
    S3.post3(splits=("dev", "ext", "test"), store=OUT / "post10", equiv=True)
    pg.tick()
    S3.post3(splits=("dev@20", "ext@20", "test@20"), store=OUT / "post20", equiv=False)
    pg.tick()
    pg.close()


# ---------------------------------------------------------------- report
def table(res, kgs, rts, right, rng):
    import two_level_s3 as S3
    from qcover.refine import guard_eval as G
    base = res["original"]
    L = ["| 检索器 | KG | 题数 | F1 | EM | ΔF1 [95% 区间] | p | F1 变好 / 变差 | ΔEM [95% 区间] | 变对 / 变错（净） |", "|---|---|---|---|---|---|---|---|---|---|"]
    for rt in rts:
        f0 = G.flips(base, base, rt)
        L.append("| %s | original | %d | %.2f | %.2f | | | | | |" % (S3.PE.LABEL[rt], sum(1 for r in base.values() if r.get(rt + "_f1") is not None),
                                                                 100 * f0["f1"], 100 * f0["em"]))
        for kg in kgs:
            if kg not in res:
                L.append("| %s | %s | 未完成 | | | | | | | |" % (S3.PE.LABEL[rt], KLAB[kg]))
                continue
            ids = [q for q in base if base[q].get(rt + "_f1") is not None and res[kg].get(q, {}).get(rt + "_f1") is not None]
            L.append(S3._sig_line(rt, kg, KLAB[kg], base, res[kg], ids, right, rng))
    return L


def report():
    S3 = patch_s3()
    import two_level_s4 as S4
    from qcover.refine.rag_eval import attempt_totals
    S = setup()
    pg = Progress("report", 1)
    qs = _jsonl(OUT / "questions.jsonl")
    gens = _jsonl(OUT / "generations.jsonl")
    ga = _jsonl(OUT / "groups.jsonl")
    lo = BR.region_loads(S["G"], S["regs"])
    with_tri = [k for k in range(len(S["regs"])) if lo[k] > 0]
    nq = Counter(q["region"] for q in qs)
    per = np.asarray([nq.get(k, 0) for k in with_tri])
    att = _jsonl(OUT / "gen" / "attempts.jsonl") if (OUT / "gen" / "attempts.jsonl").exists() else []
    first = [a for a in att if a.get("draw", 0) == 0]
    st = Counter(x["status"] for x in gens)
    L = ["# 批量 refine 全量实验", "",
         "代码：`experiments/batch_full.py`（`qcover.refine.batch`，prompt batch-v1 / batch-v1-direct、single-v3）；结果在 `runs/batch_full/`（git 忽略）。"
         "只列数字，不作结论。", "",
         "## 1. 重新出题（B* = %d，b = %d，single-v3，k = %d）" % (B_STAR, B_GROUP, K), "",
         "第一层：质量验证的区域（负荷超过 B* 的连通分量用 CERT，其余小分量按最小节点序号首次适配装箱）；第二层：每个区域内各连通分量分别用 CERT 划分，b = 5"
         "（中枢负荷截断到 b），有三元组的小组按 two_level 规则选一个锚点。出题的段落上下文 = 焦点所在 B* 区域三元组的出处段落（焦点自己的段落在前，至多 6 段 / 1500 词）。", "",
         "| 量 | 数 |", "|---|---|",
         "| 区域（有三元组） | %d（%d；大分量的连通区域 %d，小分量拼成的区域 %d） |" % (len(S["regs"]), len(with_tri), sum(1 for k in S["kinds"] if k == "cert"),
                                                            sum(1 for k in S["kinds"] if k == "packed")),
         "| 有三元组的小组 | %d |" % len(ga),
         "| 焦点（有可选锚点的小组） | %d（无可选锚点 %d） |" % (sum(1 for x in ga if x["anchor"]), sum(1 for x in ga if not x["anchor"])),
         "| 出题请求（去重的焦点） | %d：有合格题 %d，无合格题 %d，其他 %d |" % (len(gens), st["ok"], st["no_valid_question"],
                                                               len(gens) - st["ok"] - st["no_valid_question"]),
         "| 首次请求命中 step2 缓存 / 新请求 | %d / %d |" % (sum(1 for a in first if a.get("cached")), sum(1 for a in first if not a.get("cached"))),
         "| 题数 | %d |" % len(qs),
         "| 有题的区域 / 有三元组的区域 | %d / %d（%.1f%%） |" % (sum(1 for k in with_tri if nq.get(k)), len(with_tri),
                                                         100 * sum(1 for k in with_tri if nq.get(k)) / max(len(with_tri), 1)),
         "| 每区域题数（有三元组的区域）最小 / 中位数 / 最大；p10 / p25 / p75 / p90 | %d / %g / %d；%s |" % (
             per.min(), np.median(per), per.max(), " / ".join("%g" % np.percentile(per, p) for p in (10, 25, 75, 90))), ""]
    # 2. refine
    ej = _jsonl(OUT / "edit_judge.jsonl") if (OUT / "edit_judge.jsonl").exists() else []
    kind_of = {q["qid"]: q["kind"] for q in qs}
    dev = {f["qid"]: f for f in M.facts() if f["split"] == "dev"}
    pos = S["pos"]
    for f in dev.values():
        if f.get("node") in pos and S["lab"][pos[f["node"]]] >= 0:
            kind_of[f["qid"]] = S["kinds"][int(S["lab"][pos[f["node"]]])]
    L += ["## 2. 批量 refine（每批 = 一个区域的全部题，0 题区域跳过；各从 original KG 副本出发，按区域顺序累积写入）", "",
          "设置同质量验证：只接受插入与关系修正（单边限制 old_fact 规则），修改须对应题号并逐字引用段落。编辑精度 = edit-v1 在该组全部改动中随机 50 条（种子 %d）；"
          "命中 = 改动中有一条边两端对应 dev 可恢复缺失事实（%d 个）的两端，且 edit-v1 对照该事实出处判为 correct。分层按题目焦点所在区域（命中按事实实体所在区域，"
          "实体不在任何 B* 区域的事实计入「其他」）。" % (SEED, len(dev)), "",
          "| 组 | 区域类型 | 批数 | 调用（含重问） | 输入 / 输出 token | 解析失败（调用 / 批） | 题数 | 逐条判断覆盖率 | 判为不可答 | 新增边 | 关系修正（替换 / 合并） | 编辑精度 正确 / 错误 / 无法判断 | 命中（写入 / 写入且正确） | 费用 $ |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for gname in GROUPS:
        rdir = OUT / "runs" / gname
        if not (rdir / "summary.json").exists():
            continue
        recs = _jsonl(rdir / "queries.jsonl")
        ch = changes(S, gname)
        for k in ("all", "cert", "packed"):
            rs = [r for r in recs if k == "all" or r["meta"]["kind"] == k]
            q = [x for r in rs for x in r["batch_qids"]]
            js = [j for r in rs for j in r["judgements"] if j]
            una = sum(1 for j in js if j["answerable"] is False)
            ins = sum(1 for c in ch if c[2] == "insert" and (k == "all" or kind_of.get(c[0]) == k))
            rel = Counter(u["mode"] for r in rs for u in r["relation_updates"])
            sv = Counter(r["verdict"] for r in ej if r["group"] == gname and r["kind"] == "sample" and (k == "all" or kind_of.get(r["qid"]) == k))
            hits = [r for r in ej if r["group"] == gname and r["kind"] == "hit" and (k == "all" or kind_of.get(r["qid"]) == k)]
            pf = sum(r.get("llm_parse_failed", 0) for r in rs)
            calls = sum(r["llm_calls"] for r in rs)
            cost = ""
            if k == "all":
                cost = "%.4f" % cost_of([(rdir / "llm_attempts.jsonl", "QCOVER_REFINE"), (rdir / "attempts.jsonl", "QCOVER_JUDGE")])
            direct = GROUPS[gname] == "batch-v1-direct"
            L.append("| %s | %s | %d | %d | %.2fM / %.2fM | %d / %d | %d | %s | %s | %d | %d / %d | %d / %d / %d | %d / %d | %s |" % (
                KLAB[gname], {"all": "全部", "cert": "大分量的连通区域", "packed": "小分量拼成的区域"}[k], len(rs), calls,
                sum(r["prompt_tokens"] for r in rs) / 1e6, sum(r["completion_tokens"] for r in rs) / 1e6, pf,
                sum(1 for r in rs if r["parse_status"] != "ok"), len(q),
                "不适用" if direct else "%d / %d（%.1f%%）" % (len(js), len(q), 100 * len(js) / max(len(q), 1)),
                "不适用" if direct else "%d / %d（%.1f%%）" % (una, len(js), 100 * una / max(len(js), 1)),
                ins, rel["replace"], rel["merge"], sv["correct"], sv["incorrect"], sv["unknown"], len({r["qid"] for r in hits}),
                len({r["qid"] for r in hits if r["verdict"] == "correct"}), cost))
    L.append("")
    # 3. evaluation
    sp20 = tuple("%s@20" % s for s in ("dev", "ext", "test"))
    res_c, _n = S3.corrected3(("dev", "ext", "test") + sp20)
    rng = np.random.default_rng(SEED)
    for t, splits, rts, right, title in ((10, ("dev", "ext", "test"), S3.PE.RETRIEVERS, S4.equiv_right(), "topN = 10，step3 协议"),
                                         (20, sp20, S3.TOPN_RETRIEVERS, S4.em_right, "topN = 20，SimpleGraph / ToG，只报 EM / F1（变对 / 变错按 EM）")):
        res = {}
        for kg in ("original", "b") + tuple(GROUPS):
            if all((kg, s) in res_c for s in splits):
                d = {}
                for s in splits:
                    d.update(res_c[(kg, s)])
                res[kg] = d
        L += ["## 3. 下游评测（%s；2447 题 = dev 500 + ext_1447 + test 500；ΔF1 / ΔEM 相对 original，配对 bootstrap 10000 次，种子 %d）" % (title, SEED), ""]
        if "original" in res:
            L += table(res, ("b",) + tuple(GROUPS), rts, right, rng)
        L.append("")
    # cost
    parts = [("出题（single-v3）", [(OUT / "gen" / "attempts.jsonl", "QCOVER_JUDGE")])] + \
        [("refine %s（含关系修正判定）" % KLAB[g], [(OUT / "runs" / g / "llm_attempts.jsonl", "QCOVER_REFINE"), (OUT / "runs" / g / "attempts.jsonl", "QCOVER_JUDGE")])
         for g in GROUPS] + [("edit-v1", [(OUT / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")])] + \
        [("评测 %s / %s" % (KLAB[kg], s), [(S3.base_dir(kg, s) / "attempts.jsonl", S3.PE.READER_ENV)]) for kg, s in eval_jobs()] + \
        [("阅读修正与 equiv-v1", [(OUT / "post10" / "reader_fix" / "attempts.jsonl", S3.PE.READER_ENV), (OUT / "post10" / "equiv" / "attempts.jsonl", "QCOVER_JUDGE"),
                               (OUT / "post20" / "reader_fix" / "attempts.jsonl", S3.PE.READER_ENV)])]
    L += ["## 费用", "", "| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"]
    tot = 0.0
    for name, ps in parts:
        c = cost_of(ps)
        t = Counter()
        for p, _pr in ps:
            if Path(p).exists():
                t.update(attempt_totals(p))
        if not t["calls"]:
            continue
        tot += c
        L.append("| %s | %d | %d | %.4f |" % (name, t["calls"], t["cached"], c))
    L += ["| 合计 | | | %.4f |" % tot, "", "出题 / refine / 判定：DeepSeek V4.1 Flash；阅读：Llama-3.1-8B-Instruct-Turbo；按 .env 价格，只计未命中缓存的调用。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "full.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    pg.tick()
    pg.close()


# ---------------------------------------------------------------- orchestration
def _wait(procs):
    while any(p.poll() is None for p in procs.values()):
        merge_progress()
        time.sleep(30)
    return {k: p.returncode for k, p in procs.items()}


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    for st in ("gen", "refine_E", "refine_F", "judge", "post", "report"):
        p = OUT / "progress" / (st + ".json")
        if not p.exists():
            (OUT / "progress").mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(dict(stage=st, seq=SEQ[st], status="pending", done=0, total=None)), encoding="utf-8")
    patch_s3()
    for kg, s in eval_jobs():
        p = OUT / "progress" / ("eval_%s_%s.json" % (kg, s.replace("@", "_")))
        if not p.exists():
            p.write_text(json.dumps(dict(stage="eval:%s:%s" % (kg, s), seq=50, status="pending", done=0, total=None)), encoding="utf-8")
    merge_progress()
    S = setup()
    stage_gen(S)
    merge_progress()
    me = str(Path(__file__).resolve())
    procs = {g: subprocess.Popen([sys.executable, me, "refine", g], cwd=REPO, env=M.OQ._env(),
                                 stdout=open(OUT / ("refine_%s.log" % g), "a", encoding="utf-8"), stderr=subprocess.STDOUT)
             for g in GROUPS if not (OUT / "runs" / g / "summary.json").exists()}
    rc = _wait(procs)
    if any(rc.values()):
        raise SystemExit("refine failed: %s" % rc)
    stage_judge(S)
    merge_progress()
    stage_eval()
    stage_post()
    merge_progress()
    report()
    merge_progress()


def plan():
    S = setup()
    ga = groups_and_anchors(S)
    print(dict(regions=len(S["regs"]), groups=len(ga), foci=sum(1 for x in ga if x[2] is not None)))


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "refine":
        stage_refine(sys.argv[2])
    elif a == "job":
        run_job(sys.argv[2], sys.argv[3])
    else:
        {"plan": plan, "run": run, "report": report, "post": stage_post, "eval": stage_eval}[a]()
