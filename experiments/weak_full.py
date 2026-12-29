"""Weak refiners with defect questions, 2wiki full run (every (F) region). Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/weak_full.py estimate   # offline: cost
    PYTHONPATH=src:third_party:experiments python experiments/weak_full.py run        # every group in order, guarded
    PYTHONPATH=src:third_party:experiments python experiments/weak_full.py report     # reports/weak_defect/2wiki.md

Batches, passages and triples as (F)-defect's full run (defect_q with DQ_SETTING=2wiki: one batch a (F) region, the
region's (F) focus passages and the passages assigned to it by title entity, 1500-word cap). Refiners as query_value's
round (DeepInfra, Qwen/Qwen3.5-9B thinking off, google/gemma-3-4b-it; 16 workers; a batch fails after 3 timeouts in all;
output limit 8192). Groups, in this order (ORDER):
  gemma nq     batch-v2-nq, no questions
  gemma fd     batch-v2-direct, (F)-defect's 7632 questions, the question text only (as (F)-defect and the sample)
  gemma fa     batch-v2-direct, the same questions with every field: question, answer, evidence passage ids, defect type
               (in the prompt only; the old_fact judge gets the question text as in fd)
  qwen nq, qwen fd
  gemma dense  batch-v2-direct, dense questions (defect-gen-dense-v1, DeepSeek, one call a batch_full b = 5 group of every
               (F) anchor, as the sample); edit limit min(120, max(30, the batch's questions))
Other groups keep (F)'s edit limit max(10, 3n). old_fact (edit-v1 with the edit's question; nq: edit-v1-nq), edit
precision (50 random changes, edit-v1-nq), the 122 dev facts' hits (edit-v1) and equiv-v1: DeepSeek V4.1 Flash.
After a group's refine: parse failure rate > 20% or failed batches > 10% -> the group stops (recorded), the next starts.
Then judge, the final evaluation (batch_nq.stage_eval: topN 10 five retrievers, topN 20 SimpleGraph / ToG; dev, test,
ext; one job at a time, 48 workers, no backoff) and post (reader correction, equiv-v1), before the next group. A 402 or
the spending passing LIMIT_USD: STOPPED, nothing further, the report of what is there. No benchmark information reaches
generation or refine.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))

DS = config.env("DQ_SETTING") if config.env("DQ_SETTING") in ("hotpotqa", "locomo", "musique", "hotpotqa_rx", "2wiki_rx", "musique_rx", "locomo_rx") else "2wiki"   # hotpotqa: only the dense generation (dense_hotpot.py); locomo: locomo_full.py
OUT = REPO / "runs" / "weak_defect" / DS
SAMPLE_OUT = REPO / "runs" / "weak_defect"
FD = REPO / "runs" / "defect_q" / DS                     # (F)-defect full: sample.json, Fd/questions.jsonl
REP = config.reports_dir() / "weak_defect"
SEED = config.seed()
LIMIT_USD = 20.0
MAX_PARSE_FAIL, MAX_CALL_FAIL = 0.20, 0.10
WORKERS = 16
DENSE_MIN, DENSE_MAX = 30, 120
POLL_S = 120
ORDER = [("gemma", "nq"), ("gemma", "fd"), ("gemma", "fa"), ("qwen", "nq"), ("qwen", "fd"), ("gemma", "dense")]
VERSION = {"nq": "batch-v2-nq", "fd": "batch-v2-direct", "fa": "batch-v2-direct", "dense": "batch-v2-direct"}
QLAB = {"nq": "无题", "fd": "缺陷题", "fa": "全字段", "dense": "密集"}
QLONG = {"nq": "无题（batch-v2-nq）", "fd": "缺陷题，只给问题（batch-v2-direct）", "fa": "缺陷题全字段（batch-v2-direct）",
         "dense": "密集缺陷题（batch-v2-direct）"}
TAG = {"qwen": "Qwen3.5-9B", "gemma": "gemma-3-4b-it"}
KLAB = {"qwen": "Qwen", "gemma": "gemma"}
MODEL = {"qwen": "Qwen/Qwen3.5-9B", "gemma": "google/gemma-3-4b-it"}
# within one refiner: (a, b, label) on pooled-report labels
WITHIN = [("fd", "nq", "有题 − 无题"), ("fa", "nq", "全字段 − 无题"), ("fa", "fd", "全字段 − 只给问题"), ("dense", "fd", "密集 − 缺陷题")]


def label(key, q):
    return "%s %s" % (KLAB[key], QLAB[q])


PAIRS = [(label(k, a), label(k, b)) for k in ("gemma", "qwen") for a, b, _l in WITHIN if (k, a) in ORDER and (k, b) in ORDER]


# ---------------------------------------------------------------- paths
def rdir(key, q):
    return OUT / TAG[key] / "runs" / q


def jdir(key, q):
    return OUT / TAG[key] / q


def eval_dir(key, q, split, t):
    return jdir(key, q) / "eval" / ("%s@%d" % (split, t))


def _jsonl(p):
    import batch_nq as N
    return N._jsonl(p) if p.exists() else []


# ---------------------------------------------------------------- inputs
def sample():
    return json.loads((FD / "sample.json").read_text(encoding="utf-8"))


def by_region(rows):
    out = {}
    for r in rows:
        out.setdefault(str(r["region"]), []).append(r)
    return out


def fd_rows():
    return by_region(_jsonl(FD / "Fd" / "questions.jsonl"))


def dense_rows():
    return by_region(_jsonl(OUT / "dense" / "questions.jsonl"))


def text_dict():
    from qcover.io import data as qdata
    return qdata.load_retrieval_data(DS, verify=False)["text_dict"]


def dense_limit(n):
    return min(DENSE_MAX, max(DENSE_MIN, n))


def full_fields(q, passages):
    """The question with every field the generator gave: answer, evidence passage ids (the batch's [Pk]), defect type."""
    pid = {t: "P%d" % (k + 1) for k, t in enumerate(passages)}
    ev = ", ".join(pid[t] for t in q.get("passages") or [] if t in pid) or "none"
    return "%s (answer: %s; evidence: %s; defect: %s)" % (q["question"], q.get("answer") or "none", ev, q.get("defect") or "none")


def items(q, s=None, text=None):
    s, text = s or sample(), text or text_dict()
    gq = {} if q == "nq" else dense_rows() if q == "dense" else fd_rows()
    out = []
    for r in s["regions"]:
        x = s["reg"][str(r)]
        qq = gq.get(str(r), [])
        it = dict(key="%s-r%d" % (q, r), qids=[a["qid"] for a in qq], questions=[a["question"] for a in qq],
                  edges=[tuple(e) for e in x["edges"]], passages=[(t, text[t]) for t in x["passages"]],
                  max_edits=dense_limit(len(qq)) if q == "dense" else x["max_edits"], meta=dict(region=r))
        if q == "fa":
            it["prompt_questions"] = [full_fields(a, x["passages"]) for a in qq]
        out.append(it)
    return out


# ---------------------------------------------------------------- stages
def stage_groups():
    import weak_defect as W
    p = OUT / "groups.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else W.build_groups(sample(), p)


def stage_gen():
    import weak_defect as W
    W.stage_gen(sample(), stage_groups()["groups"], OUT / "dense")


def run_class():
    from qcover.refine import batch as BB

    class Run(BB.BatchRun):
        """prompt_questions (fa): what the prompt shows for the questions; records and the old_fact judge keep the text."""
        def _propose(self, item, lines, plines):
            pq = item.get("prompt_questions")
            return super()._propose(dict(item, questions=pq) if pq is not None else item, lines, plines)
    return Run


def refine(key, q):
    import batch_nq as N
    import query_value as QV
    import two_level as M
    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient
    from qcover.io import datasets
    from qcover.refine import runner as RR
    from qcover.refine import single_edge as SEB
    from qcover.refine.llm import openai_transport, refine_endpoint
    from qcover.retrievers.encoders import cached_sentence_encoder
    rd = rdir(key, q)
    if (rd / "summary.json").exists():
        return rd
    rd.mkdir(parents=True, exist_ok=True)
    is_wrong = N.relation_judge_nq(rd) if q == "nq" else M.relation_judge(rd)
    RR.build_deeprefine = lambda data, enc, llm, settings: SEB.build(data, enc, llm, settings, is_wrong, insert_only=True)
    _m, base_url, api_key, _x = refine_endpoint("QCOVER_REFINE")
    model, extra, _price = QV.WEAKS[key]
    prior = {}
    for a in _jsonl(rd / "llm_attempts.jsonl"):
        if a.get("status") == "timeout":
            prior[a["key"]] = prior.get(a["key"], 0) + 1
    att = open(rd / "llm_attempts.jsonl", "a", encoding="utf-8")
    transport, cache = None if config.env("QCOVER_OFFLINE") else openai_transport(base_url, api_key), CallCache()
    client = QV.capped(prior, lambda t: LLMClient(t, cache, att), transport)
    run = run_class()(q, items(q), client, model, extra, version=VERSION[q], root=rd.parent,
                      settings=RR.refine_settings(checkpoint_every=50), workers=WORKERS, max_tokens=QV.MAX_TOKENS)
    run.start(cached_sentence_encoder(), None, dataset="2wiki", run_info=dict(group=q, version=VERSION[q], refine_model=model, max_tokens=QV.MAX_TOKENS,
                                                                             workers=WORKERS, max_timeouts=QV.MAX_TIMEOUTS, setting="2wiki"))
    run.refine_all()
    run.finish(export=True, kg_name=datasets.spec("2wiki")["kg_name"])
    att.close()
    if hasattr(is_wrong, "close"):
        is_wrong.close()
    return rd


def judge(key, q):
    """edit-v1-nq on 50 random changes (seed 2026); the 122 dev facts' hits with edit-v1 (batch_nq's rule)."""
    import batch_nq as N
    rd, g = rdir(key, q), "%s/%s" % (TAG[key], q)
    text = text_dict()
    its = items(q, text=text)
    ch = N.changes("2wiki", rd=rd, its=its)
    todo = [(dict(key="%s|%d|%s" % (g, i, "|".join(ch[i][1])), kind="sample", group=g, qid=None, change=ch[i][2],
                  edit="Insert the fact: (%s, %s, %s)" % ch[i][1], question="", passages=ch[i][4]), N.JUDGE_NQ) for i in N.sample_pick(len(ch))]
    todo += [(it, "edit-v1") for it in N.hit_items(g, ch, N.dev_facts("2wiki"), text)]
    return N.stage_judge("2wiki", out=jdir(key, q), todo=todo)


def stage_eval(key, q):
    import batch_nq as N
    N.stage_eval("2wiki", ev=lambda _s, split, t: eval_dir(key, q, split, t), data=lambda _s: rdir(key, q) / "export", od=lambda _s: jdir(key, q))


def stage_post(key, q):
    import batch_nq as N
    N.stage_post(("2wiki",), ev=lambda _s, split, t: eval_dir(key, q, split, t), root=jdir(key, q))


# ---------------------------------------------------------------- spending
def eval_dirs(key, q):
    return [eval_dir(key, q, sp, t) for t in (10, 20) for sp in ("dev", "ext", "test")]


def costs(key, q):
    """$ of one group: refine (the weak model's list prices), old_fact, edit judge, evaluation, reader fix + equiv."""
    import batch_full as BF
    import query_value as QV
    import refine_downstream_paper_eval as PE
    rd, jd = rdir(key, q), jdir(key, q)
    return dict(refine=QV.weak_cost(rd / "llm_attempts.jsonl", key), relation_judge=BF.cost_of([(rd / "attempts.jsonl", "QCOVER_JUDGE")]),
                edit_judge=BF.cost_of([(jd / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]),
                eval=BF.cost_of([(d / "attempts.jsonl", PE.READER_ENV) for d in eval_dirs(key, q)]       # failed attempts moved aside count too
                                + [(p, PE.READER_ENV) for p in jd.glob("eval/_invalid/*/*@*/attempts.jsonl")]),
                post=BF.cost_of([(p, PE.READER_ENV) for p in jd.glob("post*/reader_fix*/attempts.jsonl")] +
                                [(p, "QCOVER_JUDGE") for p in jd.glob("post*/equiv*/attempts.jsonl")]))


def gen_cost():
    import batch_full as BF
    return BF.cost_of([(OUT / "dense" / "gen" / "attempts.jsonl", "QCOVER_JUDGE")])


def spent():
    return gen_cost() + sum(sum(costs(k, q).values()) for k, q in ORDER)


# ---------------------------------------------------------------- run (guarded)
class Stop(Exception):
    pass


def _stage(args, base):
    """One stage in its own process; the spending watched every POLL_S seconds. -> return code. Raises Stop."""
    env = dict(os.environ)
    if args[0] != "refine":
        env.pop("QCOVER_HTTP_TIMEOUT", None)                 # evaluation and judges as the earlier runs
    p = subprocess.Popen([sys.executable, str(REPO / "experiments" / "weak_full.py")] + list(args), env=env)
    while p.poll() is None:
        time.sleep(POLL_S)
        s = spent() - base
        (OUT / "spent.txt").write_text("%.4f\n" % s, encoding="utf-8")
        if s >= LIMIT_USD:
            p.terminate()
            p.wait()
            raise Stop("spent $%.4f >= $%.2f in %s" % (s, LIMIT_USD, " ".join(args)))
    return p.returncode


def _log(msg):
    print("%s %s" % (time.strftime("%F %T"), msg), flush=True)


def step(args, base, key=None, q=None):
    """A stage, retried once on failure. -> True when done; a 402 or the limit: Stop."""
    import batch_nq as N
    for attempt in (1, 2):
        _log("start %s (attempt %d)" % (" ".join(args), attempt))
        rc = _stage(args, base)
        dirs = [OUT / "dense"] if key is None else [rdir(key, q), jdir(key, q)]
        if any(d.exists() and N.has_402(d) for d in dirs):
            raise Stop("a 402 (no balance) in %s" % " ".join(args))
        if rc == 0:
            return True
        _log("%s failed (rc %d)" % (" ".join(args), rc))
    return False


def group_check(key, q):
    """-> None, or why the group stops after its refine."""
    import query_value as QV
    n, parse, call = QV.failures(rdir(key, q))
    if not n:
        return "no batch recorded"
    if parse / n > MAX_PARSE_FAIL:
        return "parse failure rate %d / %d > %.0f%%" % (parse, n, 100 * MAX_PARSE_FAIL)
    if call / n > MAX_CALL_FAIL:
        return "failed batches %d / %d > %.0f%%" % (call, n, 100 * MAX_CALL_FAIL)
    return None


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STOPPED").unlink(missing_ok=True)
    bp = OUT / "spent_base.txt"                          # kept across restarts: the limit covers the whole run
    base = float(bp.read_text()) if bp.exists() else spent()
    bp.write_text("%.4f\n" % base, encoding="utf-8")
    try:
        for key, q in ORDER:
            jd = jdir(key, q)
            jd.mkdir(parents=True, exist_ok=True)
            if (jd / "SKIPPED").exists():
                continue
            ok = True
            if q == "dense":
                ok = step(["groups"], base) and step(["gen"], base)
            ok = ok and step(["refine", key, q], base, key, q)
            if ok:
                why = group_check(key, q)
                if why:
                    (jd / "SKIPPED").write_text(why + "\n", encoding="utf-8")
                    _log("%s/%s stopped: %s" % (key, q, why))
                    _sub_report()
                    continue
            for st in ("judge", "eval", "post"):
                ok = ok and step([st, key, q], base, key, q)
            if not ok:
                (jd / "SKIPPED").write_text("a stage failed twice (see run.log)\n", encoding="utf-8")
            _log("%s/%s done" % (key, q))
            _sub_report()
    except Stop as e:
        (OUT / "STOPPED").write_text(str(e) + "\n", encoding="utf-8")
        _log("STOPPED: %s" % e)
    _sub_report()
    _log("done, spent $%.4f" % (spent() - base))


def _sub_report():
    env = dict(os.environ, QCOVER_OFFLINE="1")
    env.pop("QCOVER_HTTP_TIMEOUT", None)
    for args in (["report"], ["pooled"]):
        subprocess.run([sys.executable, str(REPO / "experiments" / "weak_full.py")] + args, env=env)


# ---------------------------------------------------------------- estimate (offline)
def estimate():
    """Each group = the sample's (weak_defect, 100 regions) cost of the same refiner and questions x (batches / 100)
    (fa: fd x 1.2; dense: x the ratio of the edit limits, new / the sample's); dense generation = the sample's cost a
    group x the groups; evaluation + post a KG = (F)-defect's."""
    import batch_full as BF
    import refine_downstream_paper_eval as PE
    import weak_defect as W
    s = sample()
    nb = len(s["regions"])
    groups = sum(len(s["reg"][str(r)]["anchors"]) for r in s["regions"])
    sg = _jsonl(SAMPLE_OUT / "dense" / "gen_groups.jsonl")
    gen = W.gen_cost()["gen"] / len(sg) * groups if sg else 0.0
    ev = BF.cost_of([(p, PE.READER_ENV) for p in FD.glob("eval/*@*/attempts.jsonl")] + [(p, PE.READER_ENV) for p in FD.glob("post*/reader_fix*/attempts.jsonl")]
                    + [(p, "QCOVER_JUDGE") for p in FD.glob("post*/equiv*/attempts.jsonl")])
    ss = json.loads((REPO / "runs" / "defect_q" / "sample.json").read_text(encoding="utf-8"))
    sd = Counter(r["region"] for r in W.dense_list())
    old_lim = sum(ss["reg"][str(r)]["max_edits"] for r in ss["regions"])
    new_lim = sum(dense_limit(sd.get(r, 0)) for r in ss["regions"])
    out = dict(batches=nb, groups=groups, dense_gen=gen, eval_post_per_kg=ev)
    for key, q in ORDER:
        c = W.costs(key, "fd" if q == "fa" else q)
        x = nb / 100 * (1.2 if q == "fa" else new_lim / old_lim if q == "dense" else 1.0)
        out["%s/%s" % (key, q)] = dict(refine=c["refine"] * x, relation_judge=c["relation_judge"] * x, edit_judge=c["edit_judge"] * 122 / 56, eval_post=ev)
    out["total"] = gen + sum(sum(v.values()) for k, v in out.items() if "/" in k)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "estimate.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- report
def _dist(a):
    a = np.asarray(a, dtype=float)
    return "最小 %d，中位数 %.0f，均值 %.2f，最大 %d" % (a.min(), np.median(a), a.mean(), a.max()) if len(a) else "—"


def at_limit(rd, limits):
    """Batches whose proposed edits reached their edit limit."""
    return sum(1 for r in _jsonl(rd / "queries.jsonl") if len(r.get("edits") or []) >= limits[r["qid"]])


def measure(rd, ej, limits=None):
    import batch_nq as N
    import query_value as QV
    import weak_defect as W
    st = N.refine_stats(rd)
    nb, parse, call = QV.failures(rd)
    nq, nr = W.realized(rd)
    return dict(st=st, batches=nb, parse=parse, call=call, empty=len(QV.empty_batches(rd)), v=N.verdicts([r for r in ej if r["kind"] in ("sample", "sample_nq")]),
                h=N.hits(ej), questions=nq, realized=nr, at_limit=at_limit(rd, limits) if limits else None)


def sample_dense_limits():
    """The sample's dense groups (weak_defect): batches whose proposed edits reached the limit (the original (F) one)."""
    import weak_defect as W
    ss = json.loads((REPO / "runs" / "defect_q" / "sample.json").read_text(encoding="utf-8"))
    lim = {"dense-r%d" % r: ss["reg"][str(r)]["max_edits"] for r in ss["regions"]}
    out = {}
    for key in ("qwen", "gemma"):
        rd = W.rdir(key, "dense")
        if (rd / "queries.jsonl").exists():
            out[key] = (at_limit(rd, lim), len(_jsonl(rd / "queries.jsonl")))
    sd = Counter(r["region"] for r in W.dense_list())
    out["new_limits"] = [dense_limit(sd.get(r, 0)) for r in ss["regions"]]
    out["old_limits"] = [ss["reg"][str(r)]["max_edits"] for r in ss["regions"]]
    return out


def status(key, q):
    """None when evaluated and post-processed, else why not."""
    import pooled as P
    if (jdir(key, q) / "SKIPPED").exists():
        return "停止：" + (jdir(key, q) / "SKIPPED").read_text(encoding="utf-8").strip()
    dirs = [eval_dir(key, q, sp, 10) for sp in ("dev", "test", "ext")]
    if not all((d / "summary.json").exists() for d in dirs) or not P.done_post(jdir(key, q), dirs):
        return "未完成"
    return None


def report():
    import batch_full as BF
    import batch_n3 as N3
    import batch_nq as N
    import defect_full as DF
    import matched as MT
    import pooled as P
    import query_value as QV
    import refine_downstream_paper_eval as PE
    import weak_defect as W
    pct = lambda a, b: "%d / %d（%.1f%%）" % (a, b, 100 * a / b) if b else "—"  # noqa: E731
    ci = lambda c: "%+.2f [%+.2f, %+.2f]" % (c["mean"], c["lo"], c["hi"])  # noqa: E731
    cx = P.ctx()
    S3 = cx.S3
    ds_lab = {"nq": "N3", "fd": "(F)-缺陷"}
    lab = {(k, q): label(k, q) for k, q in ORDER}
    # pooled scores
    sc = {}
    for t, rts in ((10, list(PE.RETRIEVERS)), (20, list(S3.TOPN_RETRIEVERS))):
        for gname, splits in (("bench", ("dev", "test")), ("ext", ("ext",))):
            rows, _sk = P.kg_rows("2wiki", cx, splits, t)
            sc[(gname, t)] = {k: P.scores(v, rts, cx.right(10) if t == 10 else None)[0] for k, v in rows.items()}
    ext = sc[("ext", 10)]
    rts10 = list(PE.RETRIEVERS)
    L = ["# 弱 refiner + 缺陷题：2wiki 全量", "",
         "代码：`experiments/weak_full.py`（样本见 `reports/weak_defect/sample.md`）；结果在 `runs/weak_defect/2wiki/`（git 忽略）。只列数字，不作结论。"
         "出题与 refine 都不使用任何 bench 信息；全部调用走缓存；种子 %d；评测一次一个任务、48 并发、不降并发。" % SEED, "",
         "全部设置的冻结清单：`configs/frozen_weak_defect_v1.yaml`（各组与 DeepSeek (F)-缺陷、N3；HotpotQA 按此运行）。"
         "组内补充比较与 refiner 间交互检验：`reports/pooled/interaction_2wiki.md`。", "",
         "弱 refiner：%s（关闭思考）、%s；设置同 query_value 那一轮（DeepInfra，并发 %d，一批累计超时 %d 次记失败批，输出上限 %d，HTTP 超时 600 秒）。"
         "old_fact、编辑判定、dev 命中、等价判定用 DeepSeek V4.1 Flash。段落、三元组、批次：与 (F)-缺陷 全量相同（每个 (F) 区域一批；区域原有的 (F) 焦点段落 + "
         "按标题实体分到该区域的段落，1500 词上限）。改动上限：密集组 min(%d, max(%d, 该批题数))，其余组同原 (F) 的 max(10, 3n)。" % (
             MODEL["qwen"], MODEL["gemma"], WORKERS, QV.MAX_TIMEOUTS, QV.MAX_TOKENS, DENSE_MAX, DENSE_MIN), "",
         "**题目的写法**：样本与「缺陷题」组（gemma、Qwen）都只给问题文本，不含答案（同 (F)-缺陷 全量）；「全字段」组每题给问题 + 答案 + 依据段落 id（本批的 [Pk]）"
         "+ 缺陷类型，写成「问题 (answer: …; evidence: P2; defect: missing)」，prompt 仍为 batch-v2-direct，old_fact 判定仍只带问题文本；密集组只给问题文本。", "",
         "DeepSeek 一行为已有结果，**条件不同**：无题 = N3（batch-v1-nq；N3 自己的批次，段落为区域三元组的全部出处段落），缺陷题 = (F)-缺陷（batch-v1-direct；段落与本轮相同）。", ""]
    # table 1
    L += ["## 表 1：ext 1447，topN 10，五检索器逐题合并 ΔF1（相对 original，百分点，95% 区间）", "",
          "| refiner | 无题 | 缺陷题（只给问题） | 缺陷题全字段 | 密集缺陷题 |", "|---|---|---|---|---|"]
    def cell(name, why=None):
        if why:
            return why
        if name not in ext or "original" not in ext:
            return "未完成"
        c = P.compare(ext[name], ext["original"], "f1", rts10)
        return "%s（%d 题）" % (ci(c), c["n"])
    L.append("| DeepSeek V4.1 Flash | %s | %s | 未跑 | 未跑 |" % ("N3：" + cell("N3"), "(F)-缺陷：" + cell("(F)-缺陷")))
    for key in ("qwen", "gemma"):
        L.append("| %s | %s |" % (MODEL[key], " | ".join(cell(lab[(key, q)], status(key, q)) if (key, q) in lab else "未跑" for q in ("nq", "fd", "fa", "dense"))))
    # table 2
    L += ["", "## 表 2：同一 refiner 内的比较（ext 1447，topN 10，逐题合并 ΔF1，百分点）", "",
          "| refiner | 比较 | 题数 | ΔF1 | 95% 区间 | p | 变好 / 变差 | 检索器 + / − |", "|---|---|---|---|---|---|---|---|"]
    def within(name, a, b, text):
        if a not in ext or b not in ext:
            return "| %s | %s | — | 未完成 | | | | |" % (name, text)
        c = P.compare(ext[a], ext[b], "f1", rts10)
        return "| %s | %s | %d | %+.2f | [%+.2f, %+.2f] | %.3g | %d / %d | %d / %d |" % (name, text, c["n"], c["mean"], c["lo"], c["hi"], c["p_sign"], c["up"], c["down"],
                                                                                    c["pos"], c["neg"])
    L.append(within("DeepSeek V4.1 Flash", "(F)-缺陷", "N3", "有题 − 无题（(F)-缺陷 − N3）"))
    for key in ("qwen", "gemma"):
        for a, b, text in WITHIN:
            if (key, a) in lab and (key, b) in lab:
                L.append(within(MODEL[key], lab[(key, a)], lab[(key, b)], text))
    L += ["", "口径同 `reports/pooled/2wiki.md`：读者修正 + equiv-v1；逐题合并 = 各检索器分数等权平均，只用所有检索器都有结果的题；配对 bootstrap 10000 次（种子 %d）；"
          "p 为逐题差非零的题上的符号检验。" % SEED, ""]
    # detailed downstream
    names = ["N3", "(F)-缺陷"] + [lab[x] for x in ORDER]
    pairs = [(n, "original") for n in names] + [("(F)-缺陷", "N3")] + PAIRS
    L += ["## 1. 下游评测详表", ""]
    sec = 0
    for t, rts, metrics in ((10, rts10, P.METRICS10), (20, list(S3.TOPN_RETRIEVERS), P.METRICS20)):
        for gname, glab in (("bench", "bench 1000（dev + test）"), ("ext", "ext 1447")):
            sec += 1
            s_ = sc[(gname, t)]
            L += ["### 1.%d %s，topN = %d" % (sec, glab, t), "", "| KG | 题数 | %s |" % " | ".join(P.MLAB[m] for m in metrics), "|---|---|%s" % ("---|" * len(metrics))]
            for n in ["original"] + names:
                if n in s_:
                    L.append("| %s | %d | %s |" % (n, len(s_[n]), " | ".join("%.2f" % (100 * np.mean(list(P.pooled(s_[n], m).values()))) if s_[n] else "—" for m in metrics)))
            L += ["", "| 比较 | 指标 | 题数 | Δ（百分点） | 95% 区间 | p | 变好 / 变差 | 检索器 + / − |", "|---|---|---|---|---|---|---|---|"]
            det = []
            for a, b in pairs:
                if a not in s_ or b not in s_:
                    continue
                for m in metrics:
                    c = P.compare(s_[a], s_[b], m, rts)
                    L.append("| %s − %s | %s | %d | %+.2f | [%+.2f, %+.2f] | %.3g | %d / %d | %d / %d |" % (a, b, P.MLAB[m], c["n"], c["mean"], c["lo"], c["hi"], c["p_sign"],
                                                                                                c["up"], c["down"], c["pos"], c["neg"]))
                    det.append("| %s − %s | %s | %s |" % (a, b, P.MLAB[m], " | ".join("%+.2f" % x for x in c["per"])))
            L += ["", "逐检索器 Δ：", "", "| 比较 | 指标 | %s |" % " | ".join(PE.LABEL[r] for r in rts), "|---|---|%s" % ("---|" * len(rts))] + det + [""]
    # refine
    fdj = _jsonl(DF.BASE / "Fd" / "edit_judge.jsonl")
    ej3 = _jsonl(N3.out_dir("2wiki") / "edit_judge.jsonl")
    fsamp = sample()
    fdlim = {"Fd-r%d" % r: fsamp["reg"][str(r)]["max_edits"] for r in fsamp["regions"]}
    rows = [("DeepSeek V4.1 Flash", "N3（已有，batch-v1-nq）", N3.rdir("2wiki"), measure(N3.rdir("2wiki"), [r for r in ej3 if r["group"] == "N3"])),
            ("DeepSeek V4.1 Flash", "(F)-缺陷（已有，batch-v1-direct）", DF.fd_rdir(), measure(DF.fd_rdir(), [r for r in fdj if r["group"] == "Fd"], fdlim))]
    text = None
    for key, q in ORDER:
        rd = rdir(key, q)
        if (rd / "queries.jsonl").exists():
            if text is None:
                text = text_dict()
            lim = {it["key"]: it["max_edits"] for it in items(q, fsamp, text)}
            rows.append((MODEL[key], QLONG[q], rd, measure(rd, _jsonl(jdir(key, q) / "edit_judge.jsonl"), lim)))
    nf = len(N.dev_facts("2wiki"))
    L += ["## 2. refine 与 dev 命中", "",
          "编辑精度：全部改动中随机 %d 条（种子 %d），edit-v1-nq。dev 命中：改动两端与缺失事实两端互相包含，且 edit-v1（以事实句为题）判为正确（batch_nq 的规则）。"
          "达上限的批 = 提出的改动数达到该批改动上限。题目被落实 = 至少有一条带该题编号、被接受且改变了 KG 的改动。" % (N.EDIT_SAMPLE, N.SEED), "",
          "| refiner | 题目 | 批数 | 解析失败率 | 失败批 | 空改动批 | 达上限的批 | 提出的改动 | 新增边 | 关系替换 / 合并 | 证据不符率 | 编辑精度 | "
          "dev 命中 / 命中且正确（%d） | 命中 / 新增边 | 题目被落实 |" % nf, "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for model, ql, rd, m in rows:
        st = m["st"]
        L.append("| %s | %s | %d | %s | %d | %d | %s | %d | %d | %d / %d | %s | %s | %d / %d | %s | %s |" % (
            model, ql, m["batches"], pct(m["parse"], m["batches"]), m["call"], m["empty"], "—" if m["at_limit"] is None else m["at_limit"], st["proposed"], st["added"],
            st["relation"].get("replace", 0), st["relation"].get("merge", 0), pct(st["status"].get("bad_evidence", 0), st["proposed"]), pct(m["v"]["correct"], m["v"]["n"]),
            m["h"]["facts_hit"], m["h"]["facts_hit_correct"], "%.4f" % (m["h"]["facts_hit_correct"] / st["added"]) if st["added"] else "—",
            pct(m["realized"], m["questions"]) if m["questions"] else "—"))
    cats = [c for c, _k in MT.QREL] + ["其他"]
    rel = {"%s %s" % (model.split("/")[-1], ql.split("（")[0]): MT.added_relations(rd) for model, ql, rd, _m in rows}
    L += ["", "## 3. 新增边的关系类型（同配平报告第 4 节）", "", "| 类别 | %s |" % " | ".join(rel), "|---|%s" % ("---|" * len(rel))]
    for c in cats:
        L.append("| %s | %s |" % (c, " | ".join(pct(rel[k][c], sum(rel[k].values())) for k in rel)))
    # dense
    sdl = sample_dense_limits()
    gm = json.loads((OUT / "groups.json").read_text(encoding="utf-8")) if (OUT / "groups.json").exists() else None
    dq = [q for qq in dense_rows().values() for q in qq]
    gg = _jsonl(OUT / "dense" / "gen_groups.jsonl")
    ug = W.DQ.usage([(OUT / "dense" / "gen" / "attempts.jsonl", "QCOVER_JUDGE")])
    L += ["", "## 4. 密集缺陷题", "",
          "样本（`reports/weak_defect/sample.md`）密集组改动达上限的批（上限为原 (F) 的 max(10, 3n)）：%s。按本轮上限 min(%d, max(%d, 题数)) 计，样本 100 批的上限：%s（原上限：%s）。" % (
              "；".join("%s %s" % (MODEL[k], pct(*sdl[k])) for k in ("qwen", "gemma") if k in sdl), DENSE_MAX, DENSE_MIN, _dist(sdl["new_limits"]), _dist(sdl["old_limits"]))]
    if gm:
        counts = Counter((q["region"], q["group"]) for q in dq)
        cs = [counts.get((r, k), 0) for r in fsamp["regions"] for k in range(len(gm["groups"][str(r)]))]
        hist = Counter("0" if c == 0 else "1" if c == 1 else "2" if c == 2 else "3" if c == 3 else "4–5" if c <= 5 else "6–10" if c <= 10 else ">10" for c in cs)
        kinds = Counter(g["kind"] for g in gg)
        L += ["",
              "全量出题：defect-gen-dense-v1（同样本），DeepSeek，每小组一次调用，输出上限 %d token。小组 = 全部 (F) 区域内 (b) 题的锚点（同 (F)-缺陷 全量）；"
              "小组实体取 batch_full 在该区域上的 b = 5 小组：锚点即该小组锚点 %d，锚点在另一小组成员里 %d，找不到 %d；每小组实体数：%s。" % (
                  W.GEN_MAX_TOKENS, gm["how"].get("anchor", 0), gm["how"].get("member", 0), gm["how"].get("alone", 0), _dist(gm["sizes"])),
              "调用 %d 次（小组数 %d；缓存 %d），token %d / %d，费用 $%.4f；回复解析失败 %d、调用失败 %d、输出截断 %d。" % (
                  ug[0], len(cs), ug[1], ug[2], ug[3], ug[4], sum(1 for g in gg if g["status"] == "parse_error"),
                  sum(1 for g in gg if g["status"] not in ("ok", "parse_error")), sum(1 for g in gg if g.get("finish_reason") == "length")),
              "题目 %d 道（缺失 %d、错误 %d、无缺陷 %d）；小组：有缺失题 %d、只有错误题 %d、无缺陷 %d、没有输出 %d。" % (
                  len(dq), sum(1 for q in dq if q["defect"] == "missing"), sum(1 for q in dq if q["defect"] == "wrong"), sum(1 for q in dq if q["defect"] == "none"),
                  kinds["missing"], kinds["wrong"], kinds["none"], kinds["no_output"]),
              "每小组题数：%s；分布：%s。" % (_dist(cs), "，".join("%s 题 %d 组" % (b, hist[b]) for b in ("0", "1", "2", "3", "4–5", "6–10", ">10") if hist[b]))]
        if dq:
            lims = [dense_limit(len(v)) for v in (dense_rows().get(str(r), []) for r in fsamp["regions"])]
            L.append("每批题数：%s；改动上限：%s（取 30 的批 %d、取 120 的批 %d）。" % (
                _dist([len(dense_rows().get(str(r), [])) for r in fsamp["regions"]]), _dist(lims), sum(1 for x in lims if x == DENSE_MIN), sum(1 for x in lims if x == DENSE_MAX)))
    # stops
    L += ["", "## 5. 运行记录", ""]
    if (OUT / "STOPPED").exists():
        L.append("**STOPPED**：%s" % (OUT / "STOPPED").read_text(encoding="utf-8").strip())
    for key, q in ORDER:
        L.append("- %s %s：%s" % (MODEL[key], QLONG[q], status(key, q) or "完成"))
    log = (OUT / "run.log").read_text(encoding="utf-8", errors="replace").splitlines() if (OUT / "run.log").exists() else []
    failed = [s.split(" ", 2)[2] for s in log if s.endswith(")") and " failed (rc " in s]
    L.append("- 失败后重试的阶段：%s。" % ("；".join(failed) or "无"))
    for jd in sorted({jdir(k, q) for k, q in ORDER}):
        for d in sorted(jd.glob("eval/_invalid/*/*@*")):
            from qcover.refine import guard_eval as G
            rows = G.read_results(d / "results.jsonl") if (d / "results.jsonl").exists() else {}
            errs = Counter(str(e).split(":")[0] for r in (rows.values() if isinstance(rows, dict) else rows) for k, e in r.items()
                           if k.endswith("_error") and e)
            L.append("  - 作废的评测 %s：有错误的检索器输出 %d（%s），已移到 `%s`，重跑后无错误；其费用计入评测。" % (
                d.name, sum(errs.values()), "、".join("%s %d" % kv for kv in errs.most_common()) or "—", d.relative_to(OUT)))
    # costs
    import fix_report as FRP
    L += ["", "## 6. 调用与费用（本轮）", "",
          "| refiner | 题目 | 出题 调用 / token / $ | refine 调用（缓存） / 输入 / 输出 token / $ | old_fact 调用 / $ | 编辑判定 调用 / $ | 评测 $ | 读者修正 + equiv $ | 合计 $ |",
          "|---|---|---|---|---|---|---|---|---|"]
    tot = gen_cost()
    for key, q in ORDER:
        rd, jd = rdir(key, q), jdir(key, q)
        if not (rd / "llm_attempts.jsonl").exists():
            continue
        c = costs(key, q)
        from qcover.refine.rag_eval import attempt_totals
        ra = attempt_totals(rd / "llm_attempts.jsonl")
        rj, ej = FRP.usage([(rd / "attempts.jsonl", "QCOVER_JUDGE")]), FRP.usage([(jd / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")])
        g = "%d / %d + %d / %.4f" % (ug[0], ug[2], ug[3], ug[4]) if q == "dense" else "（用已有题）" if q in ("fd", "fa") else "—"
        tot += sum(c.values())
        L.append("| %s | %s | %s | %d（%d） / %d / %d / %.4f | %d / %.4f | %d / %.4f | %.4f | %.4f | %.4f |" % (
            MODEL[key], QLONG[q], g, ra["calls"], ra["cached"], ra["prompt_tokens"], ra["completion_tokens"], c["refine"], rj[0], rj[4], ej[0], ej[4], c["eval"], c["post"],
            sum(c.values()) + (ug[4] if q == "dense" else 0.0)))
    base = float((OUT / "spent_base.txt").read_text()) if (OUT / "spent_base.txt").exists() else 0.0
    L += ["", "弱模型 refine 按列表价（Qwen $0.10 / $0.15，gemma $0.05 / $0.10 每百万输入 / 输出 token）计。本轮合计 $%.4f（守卫计数 $%.4f，上限 $%.2f）。"
          "阅读修正时找不到修正回复的输出数：%s。" % (tot, spent() - base, LIMIT_USD, "；".join("%s %d" % kv for kv in sorted(cx.missing.items()) if kv[1]) or "0"), ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "2wiki.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


def pooled_report():
    import pooled as P
    sys.argv = [sys.argv[0], "2wiki"]
    P.main()


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    cmd = sys.argv[1:] or [""]
    f = dict(estimate=estimate, groups=stage_groups, gen=stage_gen, run=run, report=report, pooled=pooled_report).get(cmd[0])
    if f and len(cmd) == 1:
        f()
    elif len(cmd) == 3 and cmd[0] in ("refine", "judge", "eval", "post"):
        dict(refine=refine, judge=judge, eval=stage_eval, post=stage_post)[cmd[0]](cmd[1], cmd[2])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
