"""Subgraph retriever at two hops (num_hop = 2; max_subgraph_context_tokens stays 30000; everything else as the existing
evaluations), on 2wiki (original, (Q-dev), V4-500-cap, N1; dev 500 + test 500) and HotpotQA (original, (Q-A), V4-472,
N1-472; bench 944 = A 472 + B 472). Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/subgraph_2hop.py estimate   # offline: 2-hop context on a sample, cost
    PYTHONPATH=src:third_party:experiments python experiments/subgraph_2hop.py run        # guarded (LIMIT_USD), then the report
    PYTHONPATH=src:third_party:experiments python experiments/subgraph_2hop.py report     # offline: reports/paper/subgraph_2hop.md

Evaluation: batch_nq.job_cmd (the jobs of the held-out runs: rag_eval, reader QCOVER_PAPER_READER, topN 10, 48 workers, no
backoff; 2wiki per split with --qids, HotpotQA on bench 944) with --retrievers SubgraphRetriever only, run through this
script's "rag" command: rag_eval.main after DeepRefine's atlas_rag SubgraphRetriever.__init__ is wrapped to set
num_hop = NUM_HOP (third_party is not changed; the context cap stays InferenceConfig's 30000). The NER prompt does not
depend on the KG, so it replays from the call cache. Failed reader calls: retrieval_budget's rerun (at most 3 rounds),
then dropped (pooled.drop_failed). Reader correction + equiv-v1: batch_nq.stage_post on this run's rows (own post store),
read with the reports' corrections (v4cap.ctx / heldout_hotpot.ctx). One job at a time.
Guard: the money of every call under OUT against LIMIT_USD (checked every 30 s); a 401 / 402 / 403 in any log under OUT
stops the run at once; a stopped job has no summary.json (no completion marker; --resume redoes the rest).
Statistics: pooled.compare (10000 paired bootstrap resamples, seed 2026), refine_guard.perm_p (10000 sign flips, seed 2026).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
from qcover import config  # noqa: E402
sys.path.insert(0, str(REPO / "experiments"))
import deeprefine_runs as DRR  # noqa: E402

OUT = REPO / "runs" / "paper" / "subgraph_2hop"
STATS = DRR.out(OUT)                                   # stats.json of the report; the evaluations stay in OUT
REP = config.reports_dir() / "paper" / "subgraph_2hop.md"
NUM_HOP = 2
CAP = 30000
LIMIT_USD = 3.0
SEED = 2026
N_PERM = 10000
SG = "SubgraphRetriever"
SAMPLE = 50
SYS_TOKENS = 121          # atlas_rag cot_system_instruction_kg, len // 4
Q_TOKENS = 25
OUT_TOKENS = 190          # mean completion per uncached reader call, HotpotQA original bench@10
POST_PER_PAIR = 0.5116 / (3 * 944 * 7)   # reader correction + equiv-v1 per (question, retriever) pair, HotpotQA held-out run
DS = ("2wiki", "hotpotqa")
SPLITS = {"2wiki": ("dev", "test"), "hotpotqa": ("bench",)}
SLUG = {"original": "original", "(Q-dev)": "Qdev", "V4-500-cap": "V4c", "N1": "N1", "(Q-A)": "QA", "V4-472": "V4-472", "N1-472": "N1-472"}
ROLE = {"2wiki": {"base": "original", "q": "(Q-dev)", "ours": "V4-500-cap", "n1": "N1"},
        "hotpotqa": {"base": "original", "q": "(Q-A)", "ours": "V4-472", "n1": "N1-472"}}
SETS = {"2wiki": [("dev 500", ("dev",)), ("test 500", ("test",)), ("合并 1000", ("dev", "test"))],
        "hotpotqa": [("A 472", "A"), ("B 472", "B"), ("合并 944", "all")]}
TITLE = {"2wiki": "2wiki", "hotpotqa": "HotpotQA"}


def log(msg):
    OUT.mkdir(parents=True, exist_ok=True)
    line = "%s %s" % (time.strftime("%F %T"), msg)
    print(line, flush=True)
    with open(OUT / "run.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# ---------------------------------------------------------------- KGs and jobs (in a process with DQ_SETTING = ds)
def kgs(ds):
    """[(label, rag_eval --data)]."""
    if ds == "2wiki":
        import heldout_half as H
        import n1_v4 as N1
        import v4cap as VC
        return [("original", "original"), ("(Q-dev)", str(H.export("Qdev"))), ("V4-500-cap", str(VC.export())), ("N1", str(N1.export()))]
    import heldout_hotpot as HP
    return [("original", "original"), ("(Q-A)", str(HP.export("QA"))), ("V4-472", str(HP.export("V4-472"))), ("N1-472", str(HP.export("N1-472")))]


def eval_dir(ds, kg, sp):
    if DRR.NEW and kg in DRR.KG:
        return DRR.eval_dir(ds, sp, "@10_2hop")
    return OUT / ds / "eval" / SLUG[kg] / ("%s@10" % sp)


def post_root(ds):
    return OUT / ds / "post"


def job(ds, kg, data, sp):
    import batch_nq as N
    cmd = N.job_cmd(ds, sp, 10, (SG,), data=data, out=eval_dir(ds, kg, sp))
    assert cmd[1:3] == ["-m", "qcover.refine.rag_eval"], cmd[:3]
    return [sys.executable, str(Path(__file__).resolve()), "rag"] + cmd[3:]


def rag(argv):
    """rag_eval.main with DeepRefine's SubgraphRetriever at NUM_HOP hops (the cap and everything else unchanged)."""
    from qcover.refine import rag_eval as RE
    sys.path.insert(0, str(RE.AUTOSCHEMAKG))
    from atlas_rag.retriever import simple_retriever as SR
    orig = SR.SubgraphRetriever.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        self.num_hop = NUM_HOP
    SR.SubgraphRetriever.__init__ = init
    out = Path(argv[argv.index("--out") + 1])
    out.mkdir(parents=True, exist_ok=True)
    (out / "subgraph_setting.json").write_text(json.dumps(dict(num_hop=NUM_HOP, max_subgraph_context_tokens=SR.InferenceConfig().max_subgraph_context_tokens)), encoding="utf-8")
    RE.main(argv)


# ---------------------------------------------------------------- money and stops
def prices():
    import refine_downstream_paper_eval as PE
    import text_grounded_generate as TG
    return {"reader": TG._price(PE.READER_ENV), "judge": TG._price("QCOVER_JUDGE")}


def spent():
    from qcover.refine.rag_eval import attempt_totals
    pr, c = prices(), 0.0
    for p in OUT.rglob("attempts.jsonl"):
        a, b = pr["judge"] if "equiv" in p.parts[-2] else pr["reader"]
        t = attempt_totals(p)
        c += (t["prompt_tokens"] * a + t["completion_tokens"] * b) / 1e6
    return c


def log_paths():
    return list(OUT.rglob("attempts.jsonl")) + list(OUT.rglob("stdout.log"))


def watch(p, what, mark):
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
            s = spent()
            (OUT / "spent.txt").write_text("%.4f\n" % s, encoding="utf-8")
            why = "spent $%.4f > $%.2f" % (s, LIMIT_USD) if s > LIMIT_USD else None
        if why:
            p.terminate()
            (OUT / "STOPPED").write_text("%s in %s\n" % (why, what), encoding="utf-8")
            raise SystemExit("stopped: %s in %s" % (why, what))
    err = RG.new_auth_error(log_paths(), mark)
    if err:
        (OUT / "STOPPED").write_text("a call got %s in %s\n" % (err, what), encoding="utf-8")
        raise SystemExit("stopped: a call got %s in %s" % (err, what))


# ---------------------------------------------------------------- estimate (offline)
def all_questions(ds):
    if ds == "2wiki":
        sp = json.loads((REPO / "runs" / "refine" / "two_level" / "bench_split.json").read_text(encoding="utf-8"))
        qs = {q["_id"]: q["question"] for q in json.load(open(config.data_root() / "benchmarks" / "2wikimultihopqa.json", encoding="utf-8"))}
        return sp["dev"] + sp["test"], qs
    import heldout_hotpot as HP
    import hotpot_full as HF
    sp = HP.split()
    qs = {q["_id"]: q["question"] for q in map(json.loads, open(HF.questions_jsonl("bench"), encoding="utf-8"))}
    return sp["A"] + sp["B"], qs


def offline_retriever_parts():
    import threading
    from collections import Counter
    from qcover.refine import rag_eval as RE
    sys.path.insert(0, str(RE.AUTOSCHEMAKG))
    from atlas_rag.llm_generator import LLMGenerator
    from atlas_rag.llm_generator.generation_config import GenerationConfig
    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient
    import refine_downstream_paper_eval as PE
    model, _url, _key, extra = RE.reader_endpoint(PE.READER_ENV)
    stats = Counter()
    cfg = GenerationConfig()
    cfg.chat_template_kwargs = {"enable_thinking": False}                 # as rag_eval
    reader = LLMGenerator(client=RE.qcover_openai_client(LLMClient(None, CallCache(), open(os.devnull, "w")), extra, stats, threading.local(), 0),
                          model_name=model, default_config=cfg)
    return reader, stats


def dist(xs):
    xs = np.array(xs, dtype=float) if len(xs) else np.zeros(1)
    return dict(median=float(np.median(xs)), p90=float(np.percentile(xs, 90)), max=float(xs.max()))


def estimate_ds(ds):
    import chain_check as C
    from qcover.refine import rag_eval as RE
    from qcover.retrievers.encoders import cached_sentence_encoder
    with C.NetGuard() as g:
        ids, qs = all_questions(ds)
        pick = sorted(np.random.default_rng(SEED).choice(sorted(ids), SAMPLE, replace=False).tolist())
        reader, _st = offline_retriever_parts()
        from atlas_rag.retriever import SubgraphRetriever
        from atlas_rag.retriever import simple_retriever as SR
        enc = cached_sentence_encoder()
        res = {}
        for kg, data in kgs(ds):
            r = SubgraphRetriever(reader, enc, RE.load_data(data, "2wiki" if ds == "2wiki" else "hotpotqa"))
            r.num_hop = NUM_HOP
            trip, tok, miss = [], [], 0
            for q in pick:
                try:
                    nodes = r.retrieve_topk_nodes(qs[q])
                except Exception:  # noqa: BLE001 -- an NER call not in the cache
                    miss += 1
                    continue
                lines = ["(%s, %s, %s)" % (r.KG.nodes[u]["id"], d["relation"], r.KG.nodes[v]["id"]) for u, v, d in r.construct_subgraph(nodes).edges(data=True)]
                trip.append(len(lines))
                tok.append(SR._count_text_tokens("\n".join(lines)))
            res[kg] = dict(n_q=len(ids), sampled=len(tok), ner_miss=miss, triples=dist(trip), tokens=dist(tok),
                           over_cap=int(sum(t > CAP for t in tok)), mean_ctx=float(np.mean([min(t, CAP) for t in tok])) if tok else float(CAP))
            del r
    out = dict(ds=ds, kgs=res, net=g.calls)
    (OUT / ds).mkdir(parents=True, exist_ok=True)
    (OUT / ds / "estimate.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


def estimate():
    for ds in DS:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "estimate_ds", ds], check=True, env=dict(os.environ, DQ_SETTING=ds))
    pin, pout = prices()["reader"]
    rows, total = [], 0.0
    for ds in DS:
        e = json.loads((OUT / ds / "estimate.json").read_text(encoding="utf-8"))
        for kg, x in e["kgs"].items():
            n = x["n_q"]
            ans = n * ((SYS_TOKENS + x["mean_ctx"] + Q_TOKENS) * pin + OUT_TOKENS * pout) / 1e6
            ner = n * (x["ner_miss"] / max(x["sampled"] + x["ner_miss"], 1)) * (150 * pin + 60 * pout) / 1e6
            post = n * POST_PER_PAIR
            rows.append(dict(ds=ds, kg=kg, calls=n, mean_ctx=x["mean_ctx"], answer=ans, ner=ner, post=post, usd=ans + ner + post,
                             tokens=x["tokens"], triples=x["triples"], over_cap=x["over_cap"], sampled=x["sampled"], ner_miss=x["ner_miss"]))
            total += ans + ner + post
    est = dict(rows=rows, total=total, upper=1.3 * total, limit=LIMIT_USD, price_reader=[pin, pout],
               basis="sample %d questions per dataset (seed %d), 2-hop subgraph rebuilt offline (NER from the cache); answer call = "
                     "(%d system + context capped at %d + %d question) input tokens and %d output tokens; reader correction + equiv-v1 "
                     "$%.7f per pair" % (SAMPLE, SEED, SYS_TOKENS, CAP, Q_TOKENS, OUT_TOKENS, POST_PER_PAIR))
    (OUT / "estimate.json").write_text(json.dumps(est, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        print("%-8s %-11s calls %4d  mean ctx %6.0f  answer $%.4f  ner $%.4f  post $%.4f" % (r["ds"], r["kg"], r["calls"], r["mean_ctx"], r["answer"], r["ner"], r["post"]))
    print("total $%.4f (upper x1.3 $%.4f), guard $%.2f" % (total, 1.3 * total, LIMIT_USD))


# ---------------------------------------------------------------- run
def drive(ds):
    """Every job of the dataset, one at a time; reruns; then the reader correction + equiv-v1."""
    import batch_nq as N
    import ext_eval as X
    import pooled as P
    import refine_guard as RG
    import retrieval_budget as RB
    rts = (SG,)
    for kg, data in kgs(ds):
        for sp in SPLITS[ds]:
            d, name = eval_dir(ds, kg, sp), "%s %s %s@10" % (ds, kg, sp)
            t0 = time.time()
            while True:
                if not N.eval_ok(d):
                    d.mkdir(parents=True, exist_ok=True)
                    log("eval %s" % name)
                    mark = RG.log_sizes(log_paths())
                    p = subprocess.Popen(job(ds, kg, data, sp), cwd=REPO, env=X._env(), stdout=open(d / "stdout.log", "a", encoding="utf-8"),
                                         stderr=subprocess.STDOUT)
                    watch(p, "eval " + name, mark)
                    if not N.eval_ok(d):
                        raise SystemExit("evaluation %s: errors or a 402; see %s" % (name, d))
                if not RB.needs_rerun(d, rts):
                    break
                pairs, nq = RB.strip_failed(d, rts)
                log("rerun %s round %d: %d failed pairs in %d questions" % (name, len(RB.rerun_state(d)["rounds"]), pairs, nq))
            if time.time() - t0 > 30:
                log("eval %s done in %.0f s, spent $%.4f" % (name, time.time() - t0, spent()))
    dirs = [eval_dir(ds, kg, sp) for kg, _d in kgs(ds) for sp in SPLITS[ds]]
    if not P.done_post(post_root(ds), dirs):
        log("post %s" % ds)
        mark = RG.log_sizes(log_paths())
        p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "post", ds], cwd=REPO, env=dict(os.environ, DQ_SETTING=ds))
        watch(p, "post " + ds, mark)
        if p.returncode:
            raise SystemExit("post %s failed (rc %d)" % (ds, p.returncode))
    log("%s done, spent $%.4f" % (ds, spent()))


def stage_post(ds):
    import batch_nq as N
    import pooled as P
    from qcover.refine import guard_eval as GE
    sets = [(10, (SG,), P.drop_failed(GE.read_results(eval_dir(ds, kg, sp) / "results.jsonl"), [SG])[0]) for kg, _d in kgs(ds) for sp in SPLITS[ds]]
    N.stage_post((ds,), root=post_root(ds), sets=sets)


def run():
    e = json.loads((OUT / "estimate.json").read_text(encoding="utf-8")) if (OUT / "estimate.json").exists() else None
    if not e:
        raise SystemExit("estimate first")
    if e["total"] > LIMIT_USD:
        raise SystemExit("estimate $%.2f over the guard $%.2f" % (e["total"], LIMIT_USD))
    (OUT / "STOPPED").unlink(missing_ok=True)
    log("start (estimate $%.4f, guard $%.2f)" % (e["total"], LIMIT_USD))
    for ds in DS:
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "drive", ds], cwd=REPO, env=dict(os.environ, DQ_SETTING=ds))
        if r.returncode:
            log("stopped in %s (rc %d)" % (ds, r.returncode))
            raise SystemExit(r.returncode)
    log("done, spent $%.4f of $%.2f" % (spent(), LIMIT_USD))
    report()


# ---------------------------------------------------------------- statistics (offline, per dataset)
def _stats_ds(ds):
    import batch_nq as N
    import chain_check as C
    import four_retrievers as FR
    import pooled as P
    import refine_guard as RG
    from qcover.refine import guard_eval as GE
    from qcover.refine import rag_eval as RE
    sys.path.insert(0, str(RE.AUTOSCHEMAKG))
    from atlas_rag.retriever import simple_retriever as SR
    with C.NetGuard() as g:
        cx, get = FR.rows_2wiki() if ds == "2wiki" else FR.rows_hotpot()
        cx.fix.update(N.n1_fixes(post_root(ds)))
        cx.jd.update(N.n1_judged(post_root(ds)))
        right = cx.right(10)
        raw2, two = {}, {}
        for kg, _d in kgs(ds):
            raw2[kg] = {}
            for sp in SPLITS[ds]:
                raw2[kg].update(GE.read_results(eval_dir(ds, kg, sp) / "results.jsonl"))
            two[kg] = cx.corr(raw2[kg], "2hop %s %s" % (ds, kg))
        if ds == "hotpotqa":
            import heldout_hotpot as HP
            sp = HP.split()
            ids_of = {"A": set(sp["A"]), "B": set(sp["B"]), "all": set(sp["A"]) | set(sp["B"])}
        else:
            spl = json.loads((REPO / "runs" / "refine" / "two_level" / "bench_split.json").read_text(encoding="utf-8"))
            ids_of = {("dev",): set(spl["dev"]), ("test",): set(spl["test"]), ("dev", "test"): set(spl["dev"]) | set(spl["test"])}
        role = ROLE[ds]
        pairs2 = [(role["ours"], role["base"]), (role["ours"], role["q"]), (role["q"], role["base"]), (role["ours"], role["n1"])]
        res = []
        for name, key in SETS[ds]:
            one = get(key, 10)
            ids = ids_of[key]
            sc1 = {kg: P.scores_dropped(one[kg], [SG], right)[0] for kg, _d in kgs(ds) if kg in one}
            sc2 = {kg: P.scores_dropped({q: v for q, v in two[kg].items() if q in ids}, [SG], right)[0] for kg, _d in kgs(ds)}
            f1 = {kg: dict(one=(100 * float(np.mean([v[SG]["f1"] for v in sc1[kg].values()])), len(sc1[kg])) if kg in sc1 else None,
                           two=(100 * float(np.mean([v[SG]["f1"] for v in sc2[kg].values()])), len(sc2[kg]))) for kg, _d in kgs(ds)}

            def cmp(sc, a, b):
                c = P.compare(sc[a], sc[b], "f1", [SG], seed=SEED)
                return dict(n=c["n"], mean=c["mean"], lo=c["lo"], hi=c["hi"], perm=RG.perm_p(sc[a], sc[b], N_PERM, SEED), up=c["up"], down=c["down"])
            res.append(dict(set=name, f1=f1, cmp2={"%s − %s" % (a, b): cmp(sc2, a, b) for a, b in pairs2},
                            n1={"one": cmp(sc1, role["ours"], role["n1"]), "two": cmp(sc2, role["ours"], role["n1"])}))
        ctx = {}
        for kg, _d in kgs(ds):
            pas = [row.get(SG + "_passages") or [] for row in raw2[kg].values()]
            toks = [SR._count_text_tokens("\n".join(p)) for p in pas]
            ctx[kg] = dict(n=len(pas), triples=dist([len(p) for p in pas]), tokens=dist(toks), at_cap=int(sum(t >= CAP - 100 for t in toks)))
        try:
            import tiktoken
            tiktoken.get_encoding("cl100k_base")
            counter = "tiktoken cl100k_base"
        except Exception:  # noqa: BLE001
            counter = "len(text) // 4（离线时 tiktoken 无法取得 cl100k_base）"
        reruns = {}
        import retrieval_budget as RB
        for kg, _d in kgs(ds):
            reruns[kg] = {sp: RB.rerun_state(eval_dir(ds, kg, sp))["rounds"] for sp in SPLITS[ds]}
        settings = {kg: {sp: json.loads((eval_dir(ds, kg, sp) / "subgraph_setting.json").read_text(encoding="utf-8")) for sp in SPLITS[ds]} for kg, _d in kgs(ds)}
        summ = {kg: {sp: {k: v for k, v in json.loads((eval_dir(ds, kg, sp) / "summary.json").read_text(encoding="utf-8")).items()
                          if k in ("questions", "reader_calls", "reader_cached", "reader_failed", "reader_truncated", "seconds", "questions_with_errors", "questions_with_failures")}
                     for sp in SPLITS[ds]} for kg, _d in kgs(ds)}
        missing = {k: v for k, v in cx.missing.items() if v and not k.startswith("2hop ")}
        missing2 = sum(v for k, v in cx.missing.items() if k.startswith("2hop "))
        wall = {}
        for line in (OUT / "run.log").read_text(encoding="utf-8").splitlines():
            for kg, _d in kgs(ds):
                for sp in SPLITS[ds]:
                    head = " eval %s %s %s@10 done in " % (ds, kg, sp)
                    if head in line:
                        wall["%s|%s" % (kg, sp)] = int(line.split(head)[1].split()[0])
    out = dict(missing2=missing2, wall=wall,ds=ds, res=res, ctx=ctx, counter=counter, reruns=reruns, settings=settings, summary=summ, missing=missing, net=g.calls,
               dirs={kg: [str(eval_dir(ds, kg, sp).relative_to(REPO)) for sp in SPLITS[ds]] for kg, _d in kgs(ds)})
    (STATS / ds).mkdir(parents=True, exist_ok=True)
    (STATS / ds / "stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- report
def cells(c):
    return "%d | %+.2f | [%+.2f, %+.2f] | %.3g | %d / %d" % (c["n"], c["mean"], c["lo"], c["hi"], c["perm"], c["up"], c["down"])


def report():
    for ds in DS:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "stats_ds", ds], check=True, env=dict(os.environ, DQ_SETTING=ds))
    data = {ds: json.loads((STATS / ds / "stats.json").read_text(encoding="utf-8")) for ds in DS}
    e = json.loads((OUT / "estimate.json").read_text(encoding="utf-8"))
    pr = prices()
    L = ["# Subgraph 检索器 2 跳（num_hop = 2）补充评测", "",
         "代码：`experiments/subgraph_2hop.py`；结果在 `runs/paper/subgraph_2hop/`（git 忽略）。只列数字，不作结论。", "",
         "- " + (DRR.NOTE + "其 2 跳评测的费用不在本报告的费用表里。" if DRR.NEW else "DeepRefine：重跑之前的运行。"),
         "- 设置：DeepRefine 自带 atlas_rag 的 SubgraphRetriever，num_hop = 2（运行时包装 `__init__` 设定，third_party 未改），"
         "max_subgraph_context_tokens 保持 30000；其余与现有评测相同（batch_nq.job_cmd：rag_eval、读者 QCOVER_PAPER_READER、topN 10、48 并发、不降并发；"
         "2wiki 按 dev / test 分别评测，HotpotQA 在 bench 944 上评测一次再按 A / B 取子集）；只跑 Subgraph，NER 由调用缓存取回。",
         "- 1 跳 = 现有评测（与 `reports/paper/four_retrievers.md`、`main_table.csv` 同一套行）；2 跳 = 本次评测。读者修正 + equiv-v1 同现有口径（本次新输出由 batch_nq.stage_post 修正）。"
         "four_retrievers.md 的单检索器列取四检索器都有结果的题，本表只要求 Subgraph 有结果，"
         "故 HotpotQA 中有其他检索器失败的 KG（V4-472）1 跳数字与该报告差在小数位（如合并 V4-472 − N1-472：本表 942 题，该报告 940 题）；2wiki 两者相同。",
         "- tiktoken：第一个评测进程启动时（16:50:38）下载了 cl100k_base 词表文件（非 API 调用），评测中的 30000 截断与本报告上下文规模统计都用 tiktoken；"
         "运行前估计时词表尚不可得，估计中的 token 数用 len(text) // 4。",
         "- F1 为 Subgraph 单检索器读者修正后的 F1；一题进入统计 = Subgraph 有结果（失败调用重跑至多 3 轮，仍失败的剔除）。",
         "- 比较：ΔF1 = 逐题差均值（百分点，只取两边都有结果的题）；10000 次配对 bootstrap（种子 %d）95%% 区间；置换检验（逐题差随机变号 %d 次，种子 %d，双侧）；变好 / 变差 = 逐题差 > 0 / < 0 的题数。" % (SEED, N_PERM, SEED),
         "- Ours：2wiki V4-500-cap、HotpotQA V4-472；(Q)：2wiki (Q-dev)（只在 dev 上 refine）、HotpotQA (Q-A)（只在 A 上 refine）；N1：2wiki N1、HotpotQA N1-472。", "",
         "## 0. 运行前估计（守卫上限 $%.2f）" % LIMIT_USD, "",
         "| 数据集 | KG | 阅读调用 | 抽样 2 跳上下文均值（token，截至 30000） | 作答 | NER 未命中缓存 | 读者修正 + equiv-v1 |", "|---|---|---|---|---|---|---|"]
    for r in e["rows"]:
        L.append("| %s | %s | %d | %.0f | $%.4f | $%.4f | $%.4f |" % (TITLE[r["ds"]], r["kg"], r["calls"], r["mean_ctx"], r["answer"], r["ner"], r["post"]))
    L += ["| **合计** | | | | **$%.4f**（上界 ×1.3：$%.4f） | | |" % (e["total"], e["upper"]), "",
          "估计依据：%s；阅读单价 输入 $%.2f / 输出 $%.2f 每百万 token。" % (e["basis"], e["price_reader"][0], e["price_reader"][1]), ""]
    for ds in DS:
        d = data[ds]
        role = ROLE[ds]
        L += ["## %s" % TITLE[ds], "", "### 1 跳与 2 跳 F1（Subgraph，topN 10）", "",
              "| KG | %s |" % " | ".join("%s 1 跳 | %s 2 跳" % (r["set"], r["set"]) for r in d["res"]), "|---|%s" % ("---|" * (2 * len(d["res"])))]
        for kg in d["dirs"]:
            cs = []
            for r in d["res"]:
                one, two = r["f1"][kg]["one"], r["f1"][kg]["two"]
                cs += ["%.2f（%d）" % tuple(one) if one else "—", "%.2f（%d）" % tuple(two)]
            L.append("| %s | %s |" % (kg, " | ".join(cs)))
        L += ["", "括号内为题数。", "", "### 2 跳下的比较", "",
              "| 题集 | 比较 | 题数 | ΔF1（百分点） | 95% 区间（bootstrap） | p（置换检验） | 变好 / 变差 |", "|---|---|---|---|---|---|---|"]
        for r in d["res"]:
            for k, c in r["cmp2"].items():
                L.append("| %s | %s | %s |" % (r["set"], k, cells(c)))
        L += ["", "### %s − %s：1 跳与 2 跳对照" % (role["ours"], role["n1"]), "",
              "| 题集 | 跳数 | 题数 | ΔF1（百分点） | 95% 区间（bootstrap） | p（置换检验） | 变好 / 变差 |", "|---|---|---|---|---|---|---|"]
        for r in d["res"]:
            L.append("| %s | 1 跳 | %s |" % (r["set"], cells(r["n1"]["one"])))
            L.append("| %s | 2 跳 | %s |" % (r["set"], cells(r["n1"]["two"])))
        L += ["", "### 2 跳上下文规模（阅读模型实际收到的三元组，全部题）", "",
              "| KG | 题数 | 三元组（中位数 / p90 / 最大） | token（中位数 / p90 / 最大） | 达到 30000 上限的题（≥ 29900 token） |", "|---|---|---|---|---|"]
        for kg, c in d["ctx"].items():
            L.append("| %s | %d | %.0f / %.0f / %.0f | %.0f / %.0f / %.0f | %d |" % (kg, c["n"], c["triples"]["median"], c["triples"]["p90"], c["triples"]["max"],
                                                                         c["tokens"]["median"], c["tokens"]["p90"], c["tokens"]["max"], c["at_cap"]))
        L += ["", "token 计数：%s（同 atlas_rag 截断所用的计数函数）。" % d["counter"], "", "### 运行记录", ""]
        for kg in d["dirs"]:
            for sp, dd in zip(SPLITS[ds], d["dirs"][kg]):
                s, st, rr = d["summary"][kg][sp], d["settings"][kg][sp], d["reruns"][kg][sp]
                L.append("- %s %s：`%s`；num_hop %d、上限 %d；阅读调用 %d（命中缓存 %d），失败 %d，截断回复 %d（summary.json，按 attempts.jsonl 累计，含重跑前失败的调用）；"
                         "重跑后仍有失败调用的题 %d；墙钟 %s 秒（run.log，含重跑）；失败重跑：%s。" % (
                    kg, sp, dd, st["num_hop"], st["max_subgraph_context_tokens"], s.get("reader_calls", 0), s.get("reader_cached", 0),
                    s.get("reader_failed", 0), s.get("reader_truncated", 0), s.get("questions_with_failures", 0),
                    d["wall"].get("%s|%s" % (kg, sp), "—"),
                    "；".join("第 %d 轮 %d 对 / %d 题" % (x["round"], x["pairs"], x["questions"]) for x in rr) or "无"))
        L += ["", "- 读者修正时找不到修正回复的输出数：本次 2 跳行 %d；既有 1 跳行（各检索器合计，与既有报告相同）%s。" % (
                  d["missing2"], "；".join("%s %d" % kv for kv in sorted(d["missing"].items())) or "0"),
              "- 统计时的联网连接尝试：%d 次。" % d["net"], ""]
    from qcover.refine.rag_eval import attempt_totals
    L += ["## 费用", "", "| 项 | 调用（未命中缓存 / 命中缓存） | 输入 / 输出 token | 费用 |", "|---|---|---|---|"]
    tot = 0.0
    for ds in DS:
        for name, pat, key in (("评测", "eval/*/*/attempts.jsonl", "reader"), ("读者修正", "post/post*/reader_fix*/attempts.jsonl", "reader"),
                               ("equiv-v1", "post/post*/equiv*/attempts.jsonl", "judge")):
            t = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0}
            for p in sorted((OUT / ds).glob(pat)):
                a = attempt_totals(p)
                for k in t:
                    t[k] += a[k]
            a, b = pr[key]
            c = (t["prompt_tokens"] * a + t["completion_tokens"] * b) / 1e6
            tot += c
            L.append("| %s %s | %d / %d | %d / %d | $%.4f |" % (TITLE[ds], name, t["calls"] - t["cached"], t["cached"], t["prompt_tokens"], t["completion_tokens"], c))
    L += ["| **合计** | | | **$%.4f** |" % tot, "", "运行前估计 $%.4f（上界 $%.4f）。" % (e["total"], e["upper"])]
    if (OUT / "run.log").exists():
        L.append("运行日志：`runs/paper/subgraph_2hop/run.log`。")
    if (OUT / "STOPPED").exists():
        L.append("最近一次停止：%s" % (OUT / "STOPPED").read_text(encoding="utf-8").strip())
    L.append("")
    REP.parent.mkdir(parents=True, exist_ok=True)
    REP.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "rag":
        rag(sys.argv[2:])
        return
    sys.path.insert(0, str(REPO / "experiments"))
    if cmd in ("estimate_ds", "drive", "post", "stats_ds"):
        ds = sys.argv[2]
        if os.environ.get("DQ_SETTING") != ds:
            raise SystemExit("run with DQ_SETTING=%s" % ds)
        if cmd in ("estimate_ds", "stats_ds"):
            os.environ["QCOVER_OFFLINE"] = "1"
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        {"estimate_ds": estimate_ds, "drive": drive, "post": stage_post, "stats_ds": _stats_ds}[cmd](ds)
    elif cmd == "estimate":
        estimate()
    elif cmd == "run":
        run()
    elif cmd == "report":
        report()
    else:
        raise SystemExit("usage: subgraph_2hop.py estimate | run | report")


if __name__ == "__main__":
    main()
