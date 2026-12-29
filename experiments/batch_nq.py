"""Control N1: (F) batch-v1-direct without the questions (prompt batch-v1-nq). Does the refiner need the query?

    PYTHONPATH=src:third_party python experiments/batch_nq.py estimate          # offline: cost / time of (a) and (b)
    PYTHONPATH=src:third_party python experiments/batch_nq.py sample            # (a) 100 sample regions, 2wiki: refine, edit-v1, hits
    PYTHONPATH=src:third_party python experiments/batch_nq.py auto              # (b) both datasets: refine, edit-v1, evaluation,
                                                                                #     reader correction, equiv-v1, reports/batch_nq/full.md
    python experiments/progress.py --dir runs/batch_nq/<setting>                # live progress

N1 is (F) with one difference: the refiner gets no question. Same items as (F) of that setting -- the regions, their
order, the triples (rendered from the KG as it stands), the batch's focus passages --, same model, temperature 0,
output limit, parse retries, inserts and relation fixes only, single_edge's old_fact rule, the evidence check (a
quoted passage sentence, word for word) and the edit limit max(10, 3n) with n = (F)'s questions in the region.
Differences: the prompt (batch-v1-nq: no question list, no question or qid in the instructions), no qid check on an
edit, and no question reaches the relation update (_se_query ""; old_fact judged by edit-v1-nq, edit-v1 without its
question line). Edit precision: edit-v1-nq on 50 random changes (seed 2026); (F)'s own 50 judged again with
edit-v1-nq beside its edit-v1 verdicts, so both are on one judge. 2wiki: every change hitting a dev recoverable missing
fact judged as (F)'s (edit-v1, the fact's sentence as the question).
Settings: sample = batch_refine's 100 regions (2wiki, (F) = runs/refine/batch/runs/F); 2wiki = batch_full's B* regions
((F) = runs/batch_full/runs/F); hotpotqa = hotpot_full's ((F) = runs/hotpot/full/runs/F). (F)'s directories are only
read. Everything N1 writes is under runs/batch_nq/<setting>. The export encodes new and corrected edges as the original
ones (qcover.refine.single_edge, commit 09ad7f8).
Evaluation (2wiki, hotpotqa): step 3's protocol, as (F): topN 10 the five retrievers, HippoRAG empty-filter fallback,
reader correction, equiv-v1; topN 20 SimpleGraph and ToG. Stops on a 402 (no balance), on a question with an error
and when the money spent under runs/batch_nq passes LIMIT_USD; a job whose results hold errors is moved aside and done
again (its good calls replay from the cache); one job at a time, EVAL_WORKERS questions at once, no concurrency backoff.
Report: reports/batch_nq/full.md, N1 beside original and (F) after the fix rerun (f_fixed).
"""
from __future__ import annotations

import difflib
import json
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import two_level as M  # noqa: E402

OUT = REPO / "runs" / "batch_nq"
REP = config.reports_dir() / "batch_nq"
SEED = config.seed()
VERSION, F_VERSION = "batch-v1-nq", "batch-v1-direct"
JUDGE_NQ = "edit-v1-nq"
SETTINGS = ("sample", "2wiki", "hotpotqa")
DATASET = {"sample": "2wiki", "2wiki": "2wiki", "hotpotqa": "hotpotqa"}
EDIT_SAMPLE = 50
PAR = 1                                     # evaluation jobs at once
EVAL_WORKERS = 48                           # questions at once in a job
NO_BACKOFF = 1000000                        # rag_eval --backoff-min: never lower the workers
NO_BALANCE = "Error code: 402"


def _jsonl(p):
    return M._jsonl(p)


def out_dir(setting):
    return OUT / setting


def rdir(setting):
    return out_dir(setting) / "runs" / "N1"


# ---------------------------------------------------------------- (F) of each setting, read only
def f_root(setting):
    return {"sample": REPO / "runs" / "refine" / "batch", "2wiki": REPO / "runs" / "batch_full",
            "hotpotqa": REPO / "runs" / "hotpot" / "full"}[setting]


def f_rdir(setting):
    return f_root(setting) / "runs" / "F"


def _modules(setting):
    """batch_full / batch_refine as (F) of the setting used them. hotpot_full.patch() rewrites them for HotpotQA for the
    rest of the process, so a 2wiki setting in a process already patched is refused (one setting per process)."""
    import batch_full as BF
    import batch_refine as BR
    if setting == "hotpotqa":
        import hotpot_full as HF
        HF.patch()
    elif setting == "locomo":
        import locomo_full as LF
        LF.patch()
    elif setting == "musique":
        import musique_full as MF
        MF.patch()
    elif setting == "hotpotqa_rx":                   # HotpotQA's KG re-extracted with DeepSeek-V4.1-Flash (reextract_hotpotqa.py)
        try:
            import reextract_hotpotqa as RX
        except ImportError:
            raise SystemExit("the DeepSeek-V4.1-Flash re-extraction experiments (Appendix O) are not part of this release")
        RX.patch()
    elif setting == "2wiki_rx":                      # 2Wiki's KG re-extracted with DeepSeek-V4.1-Flash (reextract_2wiki_qcover.py)
        try:
            import reextract_2wiki_qcover as R2
        except ImportError:
            raise SystemExit("the DeepSeek-V4.1-Flash re-extraction experiments (Appendix O) are not part of this release")
        R2.patch()
    elif setting in ("musique_rx", "locomo_rx"):     # MuSiQue's / LoCoMo's KG re-extracted (reextract_more_qcover.py)
        try:
            import reextract_more_qcover as RQ
        except ImportError:
            raise SystemExit("the DeepSeek-V4.1-Flash re-extraction experiments (Appendix O) are not part of this release")
        RQ.patch()
    elif any(getattr(BF, f, False) for f in ("_hotpot", "_locomo", "_musique", "_hotpotqa_rx", "_2wiki_rx", "_more_rx")):
        raise RuntimeError("batch_full is patched for another dataset in this process: run the %s setting in its own process" % setting)
    return BF, BR


def max_tokens(setting):
    """(F)'s output limit: BatchRun's default 8192 (quality check), batch_full.MAX_TOKENS (hotpot_full's under its patch)."""
    BF, _BR = _modules(setting)
    return 8192 if setting == "sample" else BF.MAX_TOKENS


def f_items(setting):
    """(F)'s items of the setting, as its run built them."""
    BF, BR = _modules(setting)
    if setting == "sample":
        return BR.items("F")
    return BF.items(BF.setup(), "F")


def nq_items(f_its):
    """N1's items: (F)'s, key "F-..." renamed "N1-..."; questions and qids kept for the records and the edit limit."""
    out = []
    for it in f_its:
        k = it["key"]
        out.append(dict(it, key="N1" + k[1:] if k.startswith("F") else "N1-" + k))
    return out


def items(setting):
    return nq_items(f_items(setting))


def f_changes(setting):
    """(F)'s KG changes [(qid, (s, r, o), kind, question, passages)], as its judge stage listed them."""
    BF, BR = _modules(setting)
    if setting == "sample":
        return BR.changes("F")
    return BF.changes(BF.setup(), "F")


# ---------------------------------------------------------------- refine
def relation_judge_nq(out, client=None, model=None, extra=None):
    """is_wrong for single_edge without the question: edit-v1-nq on "Insert the fact: (s, old, o)" and the batch's
    passages, replace unless correct (two_level.relation_judge with the question line removed)."""
    from qcover.refine import edit_judge as E
    att = None
    if client is None:
        import text_grounded_generate as TG
        client, model, extra, att = TG.judge_client(out)
    log = open(out / "relation_verdicts.jsonl", "a", encoding="utf-8")

    def is_wrong(question, triple, chunk):
        v = E.judge_edit(client, model, extra, dict(key="rel|%s|%s|%s" % tuple(triple), question="",
                                                    edit="Insert the fact: (%s, %s, %s)" % tuple(triple), passages=chunk),
                         version=JUDGE_NQ)
        log.write(json.dumps(dict(triple=list(triple), question_given=bool(question), verdict=v["verdict"], reason=v["reason"]),
                             ensure_ascii=False) + "\n")
        log.flush()
        return v["verdict"] != "correct"
    is_wrong.close = lambda: (log.close(), att and att.close())
    return is_wrong


def stage_refine(setting, client=None, model=None, extra=None, judge=None, encoder=None, its=None, root=None, export=None, name="N1",
                 rd=None, version=VERSION):
    """N1 over the setting's items, from its own copy of the original KG, in (F)'s order; in its own process.
    client / judge / encoder / its / root: injected by the offline test (default: the real ones). name / rd / its: another
    no-query run on items of its own (batch_n3's N3), in rd."""
    import batch_full as BF
    from qcover.io import datasets
    from qcover.refine import batch as BB
    from qcover.refine import runner as RR
    from qcover.refine import single_edge as SEB
    rd = (Path(root) / name) if root else Path(rd) if rd else rdir(setting)
    if (rd / "summary.json").exists():
        return rd
    its = items(setting) if its is None else its
    rd.mkdir(parents=True, exist_ok=True)
    pg = BF.Progress("refine_%s" % name, len(its), cost=lambda: BF.cost_of([(rd / "llm_attempts.jsonl", "QCOVER_REFINE"),
                                                                     (rd / "attempts.jsonl", "QCOVER_JUDGE")]),
                     out=rd.parent.parent if not root else Path(root), seq=2)
    is_wrong = judge or relation_judge_nq(rd)
    RR.build_deeprefine = lambda data, enc, llm, settings: SEB.build(data, enc, llm, settings, is_wrong, insert_only=True)
    att = None
    if client is None:
        import check_mode as CMX
        client, model, extra, att = CMX.refine_client(rd)
    if encoder is None:
        from qcover.retrievers.encoders import cached_sentence_encoder
        encoder = cached_sentence_encoder()

    class Run(BB.BatchRun):
        def _record(self, i, prop, lines, tmap, plines, reproposed):
            rec = super()._record(i, prop, lines, tmap, plines, reproposed)
            pg.tick(failures=int(rec["parse_status"] != "ok"), retries=max(0, rec["llm_calls"] - 1) + int(bool(reproposed)),
                    error=None if rec["parse_status"] == "ok" else "batch %s: %s" % (rec["qid"], rec["parse_status"]))
            return rec
    run = Run(name, its, client, model, extra, version=version, root=rd.parent, settings=RR.refine_settings(checkpoint_every=50),
              workers=8, max_tokens=max_tokens(setting))
    ds = DATASET[setting]
    run.start(encoder, None, dataset=ds, run_info=dict(group=name, version=version, setting=setting, f_version=F_VERSION,
                                                        max_tokens=max_tokens(setting)))
    pg.done = run.done
    run.refine_all()
    if export is None:
        export = setting != "sample"                           # as (F): the quality check exported nothing
    run.finish(export=export, kg_name=datasets.spec(ds)["kg_name"])
    if att is not None:
        att.close()
    if hasattr(is_wrong, "close"):
        is_wrong.close()
    pg.close()
    return rd


# ---------------------------------------------------------------- measures
def changes(setting, rd=None, its=None):
    """N1's KG changes [(None, (s, r, o), kind, None, passages)]; kind insert (added) / relation (replace or merge)."""
    rd = rd or rdir(setting)
    its = {it["key"]: it for it in (its if its is not None else items(setting))}
    out = []
    for r in _jsonl(rd / "queries.jsonl"):
        pas = [t for _tid, t in its[r["qid"]]["passages"]]
        for e in r["edits"]:
            if e["status"] != "ok":
                continue
            if "added" in (e.get("write_outcomes") or []):
                out.append((None, tuple(e["triple"]), "insert", None, pas))
            for u in e.get("relation_updates") or []:
                if u["mode"] in ("replace", "merge"):
                    out.append((None, (u["sub"], u["proposed"], u["obj"]), "relation", None, pas))
    return out


def sample_pick(n):
    rng = np.random.default_rng(SEED)
    return sorted(rng.choice(n, size=min(EDIT_SAMPLE, n), replace=False).tolist()) if n else []


def dev_facts(setting):
    """The dev recoverable missing facts the setting's (F) hit counts were taken over (2wiki only)."""
    if DATASET[setting] != "2wiki":
        return []
    dev = [f for f in M.facts() if f["split"] == "dev"]
    if setting == "sample":
        import batch_refine as BR
        S = BR._ctx()
        devq = {f["qid"]: f for f in dev}
        fr = S["sample"]["fact_reg"]
        return [devq[q] for r in S["sample"]["regions"] for q in fr.get(str(r), fr.get(r, []))]
    return dev


def hit_items(group, ch, facts, text):
    """(F)'s hit rule: a change whose subject / object match the fact's (substring either way, normalised)."""
    from qcover.generate.checks import norm
    fit = lambda x, y: bool(x) and bool(y) and (x in y or y in x)  # noqa: E731
    out = []
    for f in facts:
        ms, _mr, mo = (norm(x) for x in f["gap"]["missing_fact"])
        for (_q, t, kind, _qq, _p) in ch:
            a, b = norm(t[0]), norm(t[2])
            if (fit(ms, a) and fit(mo, b)) or (fit(ms, b) and fit(mo, a)):
                out.append(dict(key="%s|hit|%s|%s" % (group, f["qid"], "|".join(t)), kind="hit", group=group, qid=f["qid"], change=kind,
                                edit="Insert the fact: (%s, %s, %s)" % t, question=f["sentence"],
                                passages=[text[t_] for t_ in f["passage_ids"] if t_ in text]))
    return out


def judge_items(setting, rd=None, its=None):
    """[(item, prompt version)]: N1's 50 (edit-v1-nq), (F)'s 50 again (edit-v1-nq), N1's hits (edit-v1)."""
    ch = changes(setting, rd=rd, its=its)
    out = [(dict(key="N1|%d|%s" % (i, "|".join(ch[i][1])), kind="sample", group="N1", qid=None, change=ch[i][2],
                 edit="Insert the fact: (%s, %s, %s)" % ch[i][1], question="", passages=ch[i][4]), JUDGE_NQ) for i in sample_pick(len(ch))]
    fch = f_changes(setting)
    out += [(dict(key="F|%d|%s" % (i, "|".join(fch[i][1])), kind="sample_nq", group="F", qid=fch[i][0], change=fch[i][2],
                  edit="Insert the fact: (%s, %s, %s)" % fch[i][1], question="", passages=fch[i][4]), JUDGE_NQ)
            for i in sample_pick(len(fch))]
    facts = dev_facts(setting)
    if facts:
        from qcover.io import data as qdata
        text = qdata.load_retrieval_data("2wiki", verify=False)["text_dict"]
        out += [(it, "edit-v1") for it in hit_items("N1", ch, facts, text)]
    return out


def stage_judge(setting, client=None, model=None, extra=None, rd=None, its=None, out=None, todo=None):
    import batch_full as BF
    from qcover.refine import edit_judge as E
    od = Path(out) if out else out_dir(setting)
    p = od / "edit_judge.jsonl"
    if p.exists():
        return p
    todo = judge_items(setting, rd=rd, its=its) if todo is None else todo
    att = None
    if client is None:
        import text_grounded_generate as TG
        client, model, extra, att = TG.judge_client(od / "edit_judge")
    pg = BF.Progress("judge", len(todo), cost=lambda: BF.cost_of([(od / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]), out=od, seq=4)
    lock = threading.Lock()                                   # Progress.write is not thread-safe (one .tmp file)

    def one(x):
        it, v = x
        r = E.judge_edit(client, model, extra, it, version=v)
        with lock:
            pg.tick(failures=int(r["verdict"] is None))
        return r
    vs = M.A._pool(one, todo)
    if att is not None:
        att.close()
    if any(v["verdict"] is None for v in vs):
        raise SystemExit("edit judge: %d calls without a verdict; rerun" % sum(1 for v in vs if v["verdict"] is None))
    M.TF._write_jsonl(p, [dict({k: v for k, v in it.items() if k != "passages"}, **r) for (it, _v), r in zip(todo, vs)])
    pg.close()
    return p


def f_judgments(setting):
    """(F)'s own edit-v1 rows (sample and hits) from its run's edit_judge.jsonl."""
    p = f_root(setting) / "edit_judge.jsonl"
    return [r for r in _jsonl(p) if r.get("group") == "F"] if p.exists() else []


def refine_stats(rd):
    """Numbers of one batch refine run (N1 or (F)) from its records."""
    recs = _jsonl(rd / "queries.jsonl")
    summ = json.loads((rd / "summary.json").read_text(encoding="utf-8")) if (rd / "summary.json").exists() else {}
    st, modes, outc = Counter(), Counter(), Counter()
    for r in recs:
        st.update(r.get("edit_status") or {})
        outc.update(r.get("write_outcomes") or {})
        for u in r.get("relation_updates") or []:
            modes[u["mode"]] += 1
    return dict(batches=len(recs), questions=sum(len(r["batch_qids"]) for r in recs), parse_failed=sum(1 for r in recs if r["parse_status"] != "ok"),
                llm_calls=sum(r["llm_calls"] for r in recs), parse_retries=sum(r.get("llm_parse_failed", 0) for r in recs),
                truncated=sum(r.get("llm_truncated", 0) for r in recs), proposed=sum(st.values()), status=dict(st),
                added=outc.get("insert_edge:added", 0), noop_existing=outc.get("insert_edge:noop_existing_edge", 0),
                relation=dict(modes), prompt_tokens=sum(r["prompt_tokens"] for r in recs), completion_tokens=sum(r["completion_tokens"] for r in recs),
                seconds=summ.get("seconds"), changes=summ.get("changes"))


def verdicts(rows):
    c = Counter(r["verdict"] for r in rows)
    n = sum(c.values())
    return dict(n=n, correct=c["correct"], incorrect=c["incorrect"], unknown=c["unknown"], precision=c["correct"] / n if n else None)


def hits(rows):
    hs = [r for r in rows if r["kind"] == "hit"]
    return dict(facts_hit=len({r["qid"] for r in hs}), facts_hit_correct=len({r["qid"] for r in hs if r["verdict"] == "correct"}),
                changes=len(hs))


def prompt_diff(a=F_VERSION, b=VERSION):
    """Line diff of two prompt files (unified, whole files)."""
    pa, pb = (REPO / "resources" / "prompts" / ("%s.yaml" % v) for v in (a, b))
    return list(difflib.unified_diff(pa.read_text(encoding="utf-8").splitlines(), pb.read_text(encoding="utf-8").splitlines(),
                                     fromfile=pa.name, tofile=pb.name, lineterm="", n=10 ** 6))


def cost(setting):
    import batch_full as BF
    rd, od = rdir(setting), out_dir(setting)
    return dict(refine=BF.cost_of([(rd / "llm_attempts.jsonl", "QCOVER_REFINE")]), relation_judge=BF.cost_of([(rd / "attempts.jsonl", "QCOVER_JUDGE")]),
                edit_judge=BF.cost_of([(od / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]),
                embed=sum(json.loads(x).get("texts", 0) for x in open(rd / "embed_attempts.jsonl", encoding="utf-8")) if (rd / "embed_attempts.jsonl").exists() else 0)


# ---------------------------------------------------------------- (a) report
def report_sample():
    s = "sample"
    rd, od = rdir(s), out_dir(s)
    n1, f = refine_stats(rd), refine_stats(f_rdir(s))
    ej = _jsonl(od / "edit_judge.jsonl")
    fj = f_judgments(s)
    c = cost(s)
    pin = lambda r: "%d / %d（%.1f%%）" % (r["correct"], r["n"], 100 * r["precision"]) if r["n"] else "—"  # noqa: E731
    v_n1 = verdicts([r for r in ej if r["group"] == "N1" and r["kind"] == "sample"])
    v_fnq = verdicts([r for r in ej if r["group"] == "F" and r["kind"] == "sample_nq"])
    v_f = verdicts([r for r in fj if r["kind"] == "sample"])
    h_n1, h_f = hits(ej), hits(fj)
    L = ["# 无 query 对照组 N1：质量验证（2wiki，100 个样本区域）", "",
         "代码：`experiments/batch_nq.py`、`qcover.refine.batch`（prompt %s）；结果在 `runs/batch_nq/sample/`（git 忽略）；(F) 为 `runs/refine/batch/runs/F`。"
         "只列数字，不作结论。" % VERSION, "",
         "N1 与 (F) 只差一处：refiner 拿不到 query（prompt 无题目列表、改动无题号、关系修正的 old_fact 判定也不给题目，用 %s）。" % JUDGE_NQ, "",
         "## 1. refine", "", "| | (F) batch-v1-direct | N1 batch-v1-nq |", "|---|---|---|"]
    rows = [("批数", "batches"), ("题数（只用于改动上限）", "questions"), ("解析失败的批", "parse_failed"), ("调用数", "llm_calls"),
            ("解析重问", "parse_retries"), ("输出截断", "truncated"), ("提出的改动", "proposed"), ("新增边（added）", "added"),
            ("插入落在已有边（noop_existing_edge）", "noop_existing")]
    for lab, k in rows:
        L.append("| %s | %s | %s |" % (lab, f[k], n1[k]))
    for k in sorted(set(f["status"]) | set(n1["status"])):
        L.append("| 改动状态 %s | %d | %d |" % (k, f["status"].get(k, 0), n1["status"].get(k, 0)))
    for k in ("replace", "merge", "noop"):
        L.append("| 关系更新 %s | %d | %d |" % (k, f["relation"].get(k, 0), n1["relation"].get(k, 0)))
    L += ["| 输入 / 输出 token | %.2fM / %.2fM | %.2fM / %.2fM |" % (f["prompt_tokens"] / 1e6, f["completion_tokens"] / 1e6, n1["prompt_tokens"] / 1e6,
                                                                    n1["completion_tokens"] / 1e6), "",
          "## 2. 编辑精度（随机 %d 条，种子 %d）与 dev 命中" % (EDIT_SAMPLE, SEED), "",
          "| | (F) edit-v1（原判定） | (F) %s（同一 50 条重判） | N1 %s |" % (JUDGE_NQ, JUDGE_NQ), "|---|---|---|---|",
          "| 正确 | %s | %s | %s |" % (pin(v_f), pin(v_fnq), pin(v_n1)),
          "| 错误 / 不确定 | %d / %d | %d / %d | %d / %d |" % (v_f["incorrect"], v_f["unknown"], v_fnq["incorrect"], v_fnq["unknown"], v_n1["incorrect"],
                                                          v_n1["unknown"]), "",
          "dev 可恢复缺失事实（样本区域内 %d 个）：命中的事实 (F) %d、N1 %d；其中至少一条命中改动被 edit-v1 判为正确的 (F) %d、N1 %d"
          "（命中规则与判定同 (F)：主语 / 宾语互相包含，edit-v1 以事实句为题）。" % (len(dev_facts(s)), h_f["facts_hit"], h_n1["facts_hit"],
                                                                     h_f["facts_hit_correct"], h_n1["facts_hit_correct"]), "",
          "## 3. 费用", "",
          "N1：refine $%.4f，old_fact 判定 $%.4f，edit-v1 $%.4f，向量 %d 条文本。" % (c["refine"], c["relation_judge"], c["edit_judge"], c["embed"]), "",
          "## 4. prompt diff（%s → %s）" % (F_VERSION, VERSION), "", "```diff"] + prompt_diff() + ["```", "",
          "old_fact 判定（%s → %s）：" % ("edit-v1", JUDGE_NQ), "", "```diff"] + prompt_diff("edit-v1", JUDGE_NQ) + ["```", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "sample.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---------------------------------------------------------------- (b) evaluation (step 3's protocol, as (F))
EVAL = {"2wiki": ("dev", "ext", "test"), "hotpotqa": ("bench", "ext")}


def eval_dir(setting, split, t):
    return out_dir(setting) / "eval" / ("%s@%d" % (split, t))


def eval_jobs(setting):
    import refine_downstream_paper_eval as PE
    import two_level_s3 as S3
    return [(setting, s, t, tuple(PE.RETRIEVERS) if t == 10 else tuple(S3.TOPN_RETRIEVERS)) for t in (10, 20) for s in EVAL[setting]]


def job_cmd(setting, split, t, rts, data=None, out=None):
    """rag_eval as (F)'s: two_level_s3's job (2wiki), hotpot_full's (HotpotQA); fix_rerun.job_cmd with N1's export (data /
    out: another run's export and directory). EVAL_WORKERS at once, no backoff (a reader timeout no longer halves them)."""
    import ext_eval as X
    import refine_downstream_paper_eval as PE
    cmd = [sys.executable, "-m", "qcover.refine.rag_eval", "--data", str(data or rdir(setting) / "export"),
           "--out", str(out or eval_dir(setting, split, t)), "--workers", str(EVAL_WORKERS), "--backoff-min", str(NO_BACKOFF),
           "--reader-env", PE.READER_ENV, "--retrievers", ",".join(rts), "--hipporag-empty-fallback", "--resume", "--topn", str(t)]
    if setting == "2wiki":
        import bench_driven as BD
        S3 = BD.patch_s3()
        cmd += ["--qids", str(S3.ids_file(split))]
        return cmd + (["--questions", str(X.questions_jsonl())] if split == "ext" else [])
    import hotpot_full as HF
    return cmd + ["--dataset", "hotpotqa", "--questions", str(HF.questions_jsonl(split)), "--n", "1000000"]


def has_402(d):
    return any(NO_BALANCE in line for p in Path(d).rglob("*attempts.jsonl") for line in open(p, encoding="utf-8", errors="replace"))


def eval_ok(d):
    s = d / "summary.json"
    return s.exists() and not json.loads(s.read_text(encoding="utf-8")).get("questions_with_errors") and not has_402(d)


def stage_eval(*settings, ev=None, data=None, od=None):
    """Every job of the settings, at most PAR at once in all (each loads its KG); a job with errors or a 402 is moved to
    eval/_invalid/<time>/ and done again. ev / data / od: another run's eval directory (setting, split, topN), export
    (setting) and directory (setting); default N1's."""
    import batch_full as BF
    import ext_eval as X
    import refine_downstream_paper_eval as PE
    ev, od = ev or eval_dir, od or out_dir
    jobs = [j for s in settings for j in eval_jobs(s)]
    for j in jobs:
        d = ev(*j[:3])
        if d.exists() and (d / "summary.json").exists() and not eval_ok(d):
            dest = od(j[0]) / "eval" / "_invalid" / time.strftime("%Y%m%d-%H%M%S") / d.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d), str(dest))
    pending = [j for j in jobs if not eval_ok(ev(*j[:3]))]
    nq = {"dev": 500, "test": 500, "bench": 944}
    pgs = {j: BF.Progress("eval:%s@%d" % j[1:3], nq.get(j[1], 1447 if j[0] == "2wiki" else 536), out=od(j[0]), seq=50,
                          cost=lambda d=ev(*j[:3]): BF.cost_of([(d / "attempts.jsonl", PE.READER_ENV)])) for j in pending}
    running = {}
    while pending or running:
        for j, p in list(running.items()):
            if p.poll() is None:
                continue
            del running[j]
            if not eval_ok(ev(*j[:3])):
                for q in running.values():
                    q.terminate()
                raise SystemExit("evaluation %s %s@%d: errors or a 402; see %s (rerun to redo it)" % (j[0], j[1], j[2], ev(*j[:3])))
            pgs[j].close("done")
        while pending and len(running) < PAR:
            j = pending.pop(0)
            d = ev(*j[:3])
            d.mkdir(parents=True, exist_ok=True)
            running[j] = subprocess.Popen(job_cmd(*j, data=data(j[0]) if data else None, out=d), cwd=REPO, env=X._env(), stdout=open(d / "stdout.log", "a", encoding="utf-8"),
                                          stderr=subprocess.STDOUT)
        for j in running:
            f = ev(*j[:3]) / "results.jsonl"
            pgs[j].done = sum(1 for _ in open(f, encoding="utf-8")) if f.exists() else 0
            pgs[j].write(force=True)
            if has_402(ev(*j[:3])):
                for q in running.values():
                    q.terminate()
                raise SystemExit("a call got a 402 (no balance) in %s: top up, then rerun" % ev(*j[:3]))
        time.sleep(30)


# ---------------------------------------------------------------- (b) reader correction, equiv-v1 (fix_rerun.stage_post)
def n1_fixes(root=None):
    root, out = root or OUT, {}
    for t in (10, 20):
        p = root / ("post%d" % t) / "reader_fix" / "corrections.jsonl"
        if p.exists():
            out.update({(r["question"], r["generated"]): r["reply"] for r in _jsonl(p) if r.get("reply") is not None})
    return out


def n1_judged(root=None):
    p = (root or OUT) / "post10" / "equiv" / "judgments.jsonl"
    return {(r["qid"], r["candidate"]): r["equivalent"] for r in _jsonl(p) if r["equivalent"] is not None} if p.exists() else {}


def eval_sets(settings, ev=None):
    """[(topN, retrievers, {qid: row})] of N1's evaluations (ev: another run's eval directories)."""
    from qcover.refine import guard_eval as G
    out = []
    for s in settings:
        for _s, split, t, rts in eval_jobs(s):
            d = (ev or eval_dir)(s, split, t)
            if not eval_ok(d):
                raise SystemExit("not evaluated: %s" % d)
            out.append((t, rts, G.read_results(d / "results.jsonl")))
    return out


def stage_post(settings=("2wiki", "hotpotqa"), ev=None, root=None, sets=None):
    """Reader correction of every output without an answer section (topN 10, 20), equiv-v1 on the EM-wrong corrected
    answers (topN 10); what an earlier run already corrected or judged is reused (N1's too). In its own process (no hotpot
    patch). ev / root: another run's eval directories and post stores (root/post10, root/post20); sets: [(topN,
    retrievers, rows)] in place of the settings' evaluations."""
    import fix_rerun as FR
    import hotpot_full as HF
    import reader_fail as RF
    import reader_fix as RX
    S3 = FR.BD.patch_s3()
    root = root or OUT
    sets, qs = (sets if sets is not None else eval_sets(settings, ev)), FR.qindex()
    have = {**FR.fix_all(), **n1_fixes(), **n1_fixes(root)}
    for t in (10, 20):
        store, todo = root / ("post%d" % t), {}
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
        print("reader correction topN %d: %d" % (t, len(todo)), flush=True)
        if todo:
            RX.finalize(list(todo), store / "reader_fix_new")
            if has_402(store / "reader_fix_new"):
                raise SystemExit("a call got a 402 (no balance) in %s: top up, then rerun" % store)
            S3._merge_corrections(store)
    fix, judge = {**FR.fix_all(), **n1_fixes(), **n1_fixes(root)}, RX.judger()
    jd, items = {**FR.judged_all(), **n1_judged(), **n1_judged(root)}, {}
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
    print("equiv items %d" % len(items), flush=True)
    if items:
        M.TF.judge_items(items, root / "post10" / "equiv_new")
        if has_402(root / "post10" / "equiv_new"):
            raise SystemExit("a call got a 402 (no balance) in equiv: top up, then rerun")
        S3._merge_judgments(root / "post10")


# ---------------------------------------------------------------- (b) report
F_FIXED_NOTE = ("(F) 一行用修复后的结果（`runs/fix`：SimpleGraph、HippoRAG、HippoRAG2 为重建边向量后的评测；Subgraph、ToG 不读存储的边向量，"
                "用原结果）。")


def f_fixed(cx, ds, splits, t):
    """(F) after the fix rerun: its rows with fix_rerun's SimpleGraph / HippoRAG / HippoRAG2 fields (topN 10) or
    SimpleGraph's (topN 20), evaluated on the rebuilt edge vectors; Subgraph and ToG do not read them."""
    import fix_rerun as FR
    fo, fn = cx.union(cx.old, ds, "F", splits, t), cx.union(cx.new, ds, "F", splits, t)
    own = (lambda k: any(k.startswith(rt) for rt in FR.THREE)) if t == 10 else (lambda k: k.startswith(FR.SG))
    return {q: dict({k: v for k, v in r.items() if not own(k)}, **{k: v for k, v in fn[q].items() if own(k)}) for q, r in fo.items() if q in fn}


def report_full(settings=("2wiki", "hotpotqa")):
    """reports/batch_nq/full.md (one setting alone: <setting>.md): N1 beside original and (F) after the fix rerun
    (f_fixed), refine numbers, edit precision, dev hits, costs."""
    import fix_report as FRP
    import refine_downstream_paper_eval as PE
    from qcover.refine import guard_eval as G
    cx = FRP.Ctx()
    cx.fix.update(n1_fixes())
    cx.jd.update(n1_judged())
    S3 = cx.S3
    pin = lambda r: "%d / %d（%.1f%%）" % (r["correct"], r["n"], 100 * r["precision"]) if r["n"] else "—"  # noqa: E731
    L = ["# 无 query 对照组 N1：全量（%s）" % "、".join(FRP.DSLAB[DATASET[s]] for s in settings), "",
         "代码：`experiments/batch_nq.py`（prompt %s，old_fact 判定 %s）；结果在 `runs/batch_nq/`（git 忽略）。只列数字，不作结论。" % (VERSION, JUDGE_NQ), "",
         "N1 与 (F) 只差一处：refiner 拿不到 query。区域、顺序、三元组、焦点段落、模型、输出上限、改动上限 max(10, 3n)、只接受插入与关系修正、"
         "证据句逐字检查都与 (F) 相同。导出时新增与修正边用无前缀编码（09ad7f8）。", "",
         "评测为 step3 协议：topN 10 五个检索器（HippoRAG 空过滤回退、阅读修正、equiv-v1 判变对 / 变错），topN 20 SimpleGraph、ToG（只按 EM）。"
         + F_FIXED_NOTE +
         "ΔF1 / ΔEM 为百分点，配对 bootstrap 10000 次（种子 %d），p 为 F1 符号检验；「N1 − (F)」一行相对 (F)。" % SEED, ""]
    sec = 0
    for s in settings:
        ds = DATASET[s]
        sec += 1
        rd, od = rdir(s), out_dir(s)
        n1, f = refine_stats(rd), refine_stats(f_rdir(s))
        n1c, fc = G.load_changes(rd), G.load_changes(f_rdir(s))
        ej, fj = _jsonl(od / "edit_judge.jsonl"), f_judgments(s)
        v_n1 = verdicts([r for r in ej if r["group"] == "N1" and r["kind"] == "sample"])
        v_fnq = verdicts([r for r in ej if r["group"] == "F" and r["kind"] == "sample_nq"])
        v_f = verdicts([r for r in fj if r["kind"] == "sample"])
        L += ["## %d. %s" % (sec, FRP.DSLAB[ds]), "", "### %d.1 refine" % sec, "", "| | (F) batch-v1-direct | N1 batch-v1-nq |", "|---|---|---|"]
        for lab, k in (("批数", "batches"), ("题数（只用于改动上限）", "questions"), ("解析失败的批", "parse_failed"), ("调用数", "llm_calls"),
                       ("解析重问", "parse_retries"), ("输出截断", "truncated"), ("提出的改动", "proposed"), ("新增边（added）", "added"),
                       ("插入落在已有边（noop_existing_edge）", "noop_existing")):
            L.append("| %s | %s | %s |" % (lab, f[k], n1[k]))
        for k in sorted(set(f["status"]) | set(n1["status"])):
            L.append("| 改动状态 %s | %d | %d |" % (k, f["status"].get(k, 0), n1["status"].get(k, 0)))
        for k in ("replace", "merge", "noop"):
            L.append("| 关系更新 %s | %d | %d |" % (k, f["relation"].get(k, 0), n1["relation"].get(k, 0)))
        L += ["| 导出 KG 新增边 / 关系变更 | %d / %d | %d / %d |" % (len(fc["added_edges"]), len(fc["relation_changed"]), len(n1c["added_edges"]),
                                                             len(n1c["relation_changed"])),
              "| 输入 / 输出 token | %.2fM / %.2fM | %.2fM / %.2fM |" % (f["prompt_tokens"] / 1e6, f["completion_tokens"] / 1e6, n1["prompt_tokens"] / 1e6,
                                                                n1["completion_tokens"] / 1e6), "",
              "编辑精度（全部改动中随机 %d 条，种子 %d）：" % (EDIT_SAMPLE, SEED), "",
              "| | (F) edit-v1（原判定） | (F) %s（同一 50 条重判） | N1 %s |" % (JUDGE_NQ, JUDGE_NQ), "|---|---|---|---|",
              "| 正确 | %s | %s | %s |" % (pin(v_f), pin(v_fnq), pin(v_n1)),
              "| 错误 / 不确定 | %d / %d | %d / %d | %d / %d |" % (v_f["incorrect"], v_f["unknown"], v_fnq["incorrect"], v_fnq["unknown"], v_n1["incorrect"],
                                                              v_n1["unknown"]), ""]
        if ds == "2wiki":
            h_n1, h_f = hits(ej), hits(fj)
            L += ["dev 可恢复缺失事实（%d 个）：命中的事实 (F) %d、N1 %d；其中至少一条命中改动被 edit-v1 判为正确的 (F) %d、N1 %d"
                  "（命中规则与判定同 (F)）。" % (len(dev_facts(s)), h_f["facts_hit"], h_n1["facts_hit"], h_f["facts_hit_correct"], h_n1["facts_hit_correct"]), ""]
        sub = 1
        for t, rts in ((10, PE.RETRIEVERS), (20, S3.TOPN_RETRIEVERS)):
            for gname, splits in FRP.GROUPS[ds]:
                sub += 1
                o = cx.union(cx.old, ds, "original", splits, t)
                fo = f_fixed(cx, ds, splits, t)
                nr = {}
                for sp in splits:
                    nr.update(cx.corr(G.read_results(eval_dir(s, sp, t) / "results.jsonl"), "N1 %s %s@%d" % (s, sp, t)))
                L += ["### %d.%d %s，topN = %d%s" % (sec, sub, gname, t, "" if t == 10 else "（只按 EM）"), ""] + \
                    FRP.compare(cx, o, [("(F)", fo, None), ("N1", nr, None), ("N1 − (F)", nr, fo)], rts, t, np.random.default_rng(SEED)) + [""]
    # cost
    est =json.loads((OUT / "estimate.json").read_text(encoding="utf-8")) if (OUT / "estimate.json").exists() else {}
    L += ["## 费用", "", "调用 = 请求次数（含来自缓存）；费用只计未命中缓存的调用，按 .env 价格。", "",
          "| 项 | 调用 | 来自缓存 | 费用 $ | 估计 $ |", "|---|---|---|---|---|"]
    tot = 0.0
    for name, ps, e in cost_parts(est):
        u = FRP.usage(ps)
        if not u[0]:
            continue
        tot += u[4]
        L.append("| %s | %d | %d | %.4f | %s |" % (name, u[0], u[1], u[4], "%.4f" % e if e is not None else ""))
    L += ["| 合计 | | | %.4f | |" % tot, "", "refine / 判定：DeepSeek V4.1 Flash；阅读：Llama-3.1-8B-Instruct-Turbo。阅读修正时找不到修正回复的输出数：%s。" % (
        "；".join("%s %d" % kv for kv in sorted(cx.missing.items()) if kv[1]) or "0"), ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / ("full.md" if len(settings) > 1 else "%s.md" % settings[0])).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def cost_parts(est=None):
    """[(name, [(attempts, price prefix)], estimate $ or None)] of everything under OUT."""
    import refine_downstream_paper_eval as PE
    est = est or {}
    out = []
    for s in SETTINGS:
        rd, od, e = rdir(s), out_dir(s), est.get(s, {})
        out += [("%s refine（batch-v1-nq）" % s, [(rd / "llm_attempts.jsonl", "QCOVER_REFINE")], e.get("n1_refine")),
                ("%s old_fact 判定（%s）" % (s, JUDGE_NQ), [(rd / "attempts.jsonl", "QCOVER_JUDGE")], e.get("relation_judge")),
                ("%s edit-v1 / edit-v1-nq" % s, [(od / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")], e.get("edit_judge")),
                ("%s 评测" % s, [(p, PE.READER_ENV) for p in sorted(od.glob("eval/*@*/attempts.jsonl"))], None)]
    out += [("阅读修正", [(p, PE.READER_ENV) for p in sorted(OUT.glob("post*/reader_fix*/attempts.jsonl"))], None),
            ("equiv-v1", [(p, "QCOVER_JUDGE") for p in sorted(OUT.glob("post*/equiv*/attempts.jsonl"))], None)]
    return [(n, [p for p in ps if p[0].exists()], e) for n, ps, e in out]


# ---------------------------------------------------------------- (b) driver
LIMIT_USD = 8.0


def spent():
    import batch_full as BF
    return BF.cost_of([p for _n, ps, _e in cost_parts() for p in ps])


class Guard:
    """Stops on a 402 in any attempts file under OUT (new bytes since the last look) and when spent() passes LIMIT_USD."""
    seen, last = {}, 0.0

    @classmethod
    def check(cls, procs):
        hit = None
        for p in OUT.rglob("*attempts.jsonl"):
            if "_invalid" in p.parts:
                continue
            size, at = p.stat().st_size, cls.seen.get(p, 0)
            if size <= at:
                continue
            with open(p, "rb") as fh:
                fh.seek(at)
                chunk = fh.read()
            cls.seen[p] = at + chunk.rfind(b"\n") + 1 if b"\n" in chunk else at
            if NO_BALANCE.encode() in chunk:
                hit = hit or p
        why = "402 (no balance) in %s" % hit if hit else None
        if why is None and time.time() - cls.last > 300:
            cls.last = time.time()
            s = spent()
            (OUT / "spent.txt").write_text("%.4f\n" % s, encoding="utf-8")
            if s > LIMIT_USD:
                why = "spent $%.4f > $%.2f" % (s, LIMIT_USD)
        if why:
            for q in procs:
                q.terminate()
            (OUT / "STOPPED").write_text(why + "\n", encoding="utf-8")
            raise SystemExit("stopped: " + why)


def spawn(args, log):
    import ext_eval as X
    return subprocess.Popen([sys.executable, str(Path(__file__).resolve())] + args, cwd=REPO, env=X._env(), stdout=open(log, "a", encoding="utf-8"),
                            stderr=subprocess.STDOUT)


class Adopted:
    """A running process this driver did not start (an earlier driver's child), watched by its pid; its exit code is
    unknown, so it counts as 0 and the next stage checks the outputs (eval_sets refuses an incomplete prep)."""
    returncode = 0

    def __init__(self, pid, proc=Path("/proc")):
        self.pid, self.proc = pid, proc

    def poll(self):
        st = self.proc / str(self.pid) / "stat"
        try:
            alive = st.read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except (OSError, IndexError):
            alive = False
        return None if alive else 0

    def terminate(self):
        import os
        import signal
        try:
            os.kill(self.pid, signal.SIGTERM)
        except OSError:
            pass


def running(args, proc=Path("/proc")):
    """The pid of a live `batch_nq.py <args>` process, else None."""
    import os
    want = [Path(__file__).name] + list(args)
    for d in proc.iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            argv = (d / "cmdline").read_bytes().decode("utf-8", "replace").split("\0")
        except OSError:
            continue
        argv = [a for a in argv if a]
        for i, a in enumerate(argv):
            if Path(a).name == want[0] and argv[i + 1:] == want[1:] and Adopted(int(d.name), proc).poll() is None:
                return int(d.name)
    return None


def start(args, log):
    """spawn, or adopt the same command when an earlier driver left it running."""
    pid = running(args)
    if pid:
        print("adopting pid %d: %s" % (pid, " ".join(args)), flush=True)
        return Adopted(pid)
    return spawn(args, log)


def watch(procs):
    """{name: process} until all end; a failure stops the others."""
    while procs:
        for k, p in list(procs.items()):
            if p.poll() is None:
                continue
            del procs[k]
            if p.returncode != 0:
                for q in procs.values():
                    q.terminate()
                raise SystemExit("%s failed (rc %d), see runs/batch_nq/%s.log" % (k, p.returncode, k))
        Guard.check(list(procs.values()))
        time.sleep(20)


def auto():
    """(b): refine + edit-v1 of 2wiki and HotpotQA in parallel (one process each: the hotpot patch is process-wide), then
    their evaluations (PAR at once in all), reader correction and equiv-v1, the report. Resumable; a stage an earlier
    driver left running is adopted, not started twice."""
    (OUT / "STOPPED").unlink(missing_ok=True)
    Guard.check([])                                                # what is on disk now: read from here on
    watch({"prep_%s" % s: start(["prep", s], OUT / ("prep_%s.log" % s)) for s in ("2wiki", "hotpotqa")})
    watch({"eval": start(["eval", "2wiki", "hotpotqa"], OUT / "eval.log")})
    watch({"post": start(["post"], OUT / "post.log")})
    watch({"report": start(["report_full"], OUT / "report.log")})
    Guard.last = 0.0
    Guard.check([])
    print("all done, spent $%.4f" % spent(), flush=True)


# ---------------------------------------------------------------- estimate (offline)
def _f_eval_dirs(setting):
    """(F)'s step-3 evaluation directories before the fix (all calls uncached then): their cost and time."""
    if setting == "2wiki":
        root = REPO / "runs" / "batch_full" / "eval"
        return [root / ("topn%d" % t) / s / "F" for t in (10, 20) for s in EVAL[setting]]
    root = REPO / "runs" / "hotpot" / "full" / "eval"
    return [root / ("topn%d" % t) / s / "F" for t in (10, 20) for s in EVAL[setting]]


def estimate():
    import batch_full as BF
    import refine_downstream_paper_eval as PE
    from qcover.refine import batch as BB
    from qcover.generate.prompts import load_prompt
    rows = {}
    for s in SETTINGS:
        fr = f_rdir(s)
        recs = _jsonl(fr / "queries.jsonl")
        # prompt length: N1's prompt is (F)'s without the question block and with the shorter instructions
        f_tmpl, n_tmpl = load_prompt(F_VERSION), load_prompt(VERSION)
        q_chars = sum(len("\n".join(BB.query_lines(r["questions"]))) for r in recs)
        fixed = (len(f_tmpl["system"]) + len(f_tmpl["user"])) - (len(n_tmpl["system"]) + len(n_tmpl["user"]))
        f_in, f_out = sum(r["prompt_tokens"] for r in recs), sum(r["completion_tokens"] for r in recs)
        calls = sum(r["llm_calls"] for r in recs)
        cut = (q_chars + fixed * calls) / 3.5
        refine = BF.cost_of([(fr / "llm_attempts.jsonl", "QCOVER_REFINE")])
        rin, rout = 0.14, 0.42
        n1_refine = ((f_in - cut) * rin + f_out * rout) / 1e6
        rel = BF.cost_of([(fr / "attempts.jsonl", "QCOVER_JUDGE")])
        summ = json.loads((fr / "summary.json").read_text(encoding="utf-8"))
        n_hits = len([r for r in f_judgments(s) if r["kind"] == "hit"])
        judge = (2 * EDIT_SAMPLE + n_hits) * 0.00024
        ev = ev_t = 0.0
        if s != "sample":
            dirs = _f_eval_dirs(s)
            ev = BF.cost_of([(d / "attempts.jsonl", PE.READER_ENV) for d in dirs])
            post = REPO / ("runs/batch_full" if s == "2wiki" else "runs/hotpot/full")
            ev += BF.cost_of([(post / st / "reader_fix" / "attempts.jsonl", PE.READER_ENV) for st in ("post10", "post20")])
            ev_eq = BF.cost_of([(post / "post10" / "equiv" / "attempts.jsonl", "QCOVER_JUDGE")])
            ev += ev_eq
            for d in dirs:
                sm = d / "summary.json"
                if sm.exists():
                    ev_t = max(ev_t, json.loads(sm.read_text(encoding="utf-8")).get("seconds") or 0)
        rows[s] = dict(f_refine=refine, f_in=f_in, f_out=f_out, prompt_cut_tokens=cut, n1_refine=n1_refine, relation_judge=rel, edit_judge=judge,
                       eval=ev, f_refine_s=summ.get("seconds"), eval_max_job_s=ev_t, batches=len(recs), calls=calls)
        print(s, json.dumps(rows[s], default=float))
    out_dir("sample").mkdir(parents=True, exist_ok=True)
    (OUT / "estimate.json").write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8")
    return rows


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "estimate":
        estimate()
    elif cmd == "sample":
        stage_refine("sample")
        stage_judge("sample")
        report_sample()
    elif cmd == "full":
        s = sys.argv[2]
        stage_refine(s)
        stage_judge(s)
        stage_eval(s)
    elif cmd == "prep":
        s = sys.argv[2]
        rd = stage_refine(s)
        if has_402(rd):
            raise SystemExit("a refine call got a 402 (no balance): top up, move %s aside, rerun" % rd)
        stage_judge(s)
    elif cmd == "eval":
        stage_eval(*sys.argv[2:])
    elif cmd == "post":
        stage_post(*([tuple(sys.argv[2:])] if sys.argv[2:] else []))
    elif cmd == "report_full":
        report_full(*([tuple(sys.argv[2:])] if sys.argv[2:] else []))
    elif cmd == "auto":
        auto()
    elif cmd == "refine":
        stage_refine(sys.argv[2])
    elif cmd == "judge":
        stage_judge(sys.argv[2])
    elif cmd == "report_sample":
        report_sample()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
