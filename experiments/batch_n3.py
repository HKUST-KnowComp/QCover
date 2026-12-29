"""Control N3: no regions and no questions. The corpus passages, shuffled (seed 2026), packed into batches; a batch = its
passages + every KG triple whose source passage is one of them. Prompt, edit rules, evidence check and old_fact judge
are N1's (batch-v1-nq, edit-v1-nq; experiments/batch_nq.py).

    PYTHONPATH=src:third_party python experiments/batch_n3.py plan            # offline: batches, inputs, cost estimate
    PYTHONPATH=src:third_party python experiments/batch_n3.py sample          # 2wiki sample: refine, edit judge, report
    PYTHONPATH=src:third_party python experiments/batch_n3.py plan_full <ds>  # offline: full batches, inputs, cost
    PYTHONPATH=src:third_party python experiments/batch_n3.py refine|judge|eval|post|report_full <ds>   # full run, one stage
    python experiments/progress.py --dir runs/batch_n3/<setting>               # live progress

Edit limit: max(10, 3 n) per batch, n = (F)'s mean questions per batch rounded up (2wiki 9540 / 1007 -> 10, HotpotQA
17026 / 939 -> 19), so the total limit is about N1's. Triple sources: qcover.refine.passages.TripleSources (the
extraction record; a triple with several sources is in every batch of one of them). Passage order: corpus order
(text_dict's, the extraction record's), then a permutation with seed 2026 -- the corpus order groups the passages by
benchmark question, so packing it would put one question's gold passages in one batch.
Sample (2wiki): the passages = the sources of the triples of batch_refine's 100 sample regions + the focus passages N1
used in them, shuffled, packed as the B* question contexts (at most 6 passages, 1500 words; a longer passage alone is cut, as
qcover.refine.check.select_passages). Measures as N1's sample: refine counts, edit precision (edit-v1-nq, 50 random
changes, seed 2026), the 56 dev recoverable missing facts of the sample (edit-v1, (F)'s hit rule); beside (F) and N1.
Everything N3 writes is under runs/batch_n3/<setting>; (F) and N1 are only read.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import batch_nq as N  # noqa: E402

OUT = REPO / "runs" / "batch_n3"
REP = config.reports_dir() / "batch_n3"
NAME = "N3"
F_QUESTIONS = {"2wiki": (9540, 1007), "hotpotqa": (17026, 939)}      # (F)'s questions / batches
MAX_PASSAGES, MAX_WORDS = 6, 1500                                     # the B* question contexts' (check.select_passages)


def out_dir(setting):
    return OUT / setting


def rdir(setting):
    return out_dir(setting) / "runs" / NAME


def n_bar(ds):
    q, b = F_QUESTIONS[ds]
    return math.ceil(q / b)


def max_edits(ds):
    from qcover.refine import batch as BB
    return BB.max_edits_for(n_bar(ds))


# ---------------------------------------------------------------- batches
def pack(tids, text, max_passages=MAX_PASSAGES, max_words=MAX_WORDS):
    """Passages in the given order -> batches [[(text_id, text)]]: a new batch when the current one holds max_passages or
    the next passage would pass max_words; a passage longer than max_words alone is cut to max_words."""
    out, cur, words = [], [], 0
    for t in tids:
        x = text[t]
        n = len(x.split())
        if cur and (len(cur) >= max_passages or words + n > max_words):
            out.append(cur)
            cur, words = [], 0
        if n > max_words:
            x, n = " ".join(x.split()[:max_words]), max_words
        cur.append((t, x))
        words += n
    if cur:
        out.append(cur)
    return out


def edges_by_passage(sources):
    """TripleSources.sources (edge_list index -> source passages) -> {text_id: [edge_list index]}."""
    by = {}
    for e, ts in enumerate(sources):
        for t in ts:
            by.setdefault(t, []).append(e)
    return by


def make_items(batches, by, edge_list, limit):
    """N3's items: a batch's passages and every triple with a source among them (edge_list order, no repeats)."""
    out = []
    for k, b in enumerate(batches):
        idx = sorted({e for t, _x in b for e in by.get(t, [])})
        edges = list(dict.fromkeys(tuple(edge_list[e]) for e in idx))
        out.append(dict(key="%s-b%d" % (NAME, k), qids=[], questions=[], edges=edges, passages=list(b), max_edits=limit,
                        meta=dict(batch=k, passages=len(b), triples=len(edges), words=sum(len(x.split()) for _t, x in b))))
    return out


def corpus_order(text, tids):
    pos = {t: i for i, t in enumerate(text)}
    return sorted(set(tids), key=pos.__getitem__)


def shuffled(text, tids, seed=N.SEED):
    """The passages in corpus order, then permuted (seed): N3's packing order."""
    base = corpus_order(text, tids)
    return [base[i] for i in np.random.default_rng(seed).permutation(len(base))]


def sample_passages(S, n1_items, sources):
    """The sources of the sample regions' triples + N1's focus passages there, in N3's order (shuffled)."""
    text = S["data"]["text_dict"]
    tids = [t for r in S["sample"]["regions"] for e in S["tri"].get(r, []) for t in sources[e] if t in text]
    tids += [t for it in n1_items for t, _x in it["passages"]]
    return shuffled(text, tids)


def full_pack(text, tids, target):
    """k passages a batch (word limit 1500 k / 6, at least 1500), k the one whose batch count is closest to target."""
    best = None
    for k in range(2, 41):
        bs = pack(tids, text, k, int(MAX_WORDS * max(1.0, k / MAX_PASSAGES)))
        if best is None or abs(len(bs) - target) < best[0]:
            best = (abs(len(bs) - target), k, bs)
    return best[1], best[2]


def full_items(ds):
    """Every passage of the dataset, shuffled, packed to about (F)'s batch count. -> (k, items)."""
    from qcover.io import data as qdata
    from qcover.refine.passages import TripleSources
    data = qdata.load_retrieval_data(ds)
    text = data["text_dict"]
    sources = TripleSources(data, dataset=ds).sources
    k, bs = full_pack(text, shuffled(text, list(text)), F_QUESTIONS[ds][1])
    return k, make_items(bs, edges_by_passage(sources), data["edge_list"], max_edits(ds)), data


def items(setting):
    from qcover.refine.passages import TripleSources
    if setting != "sample":
        return full_items(setting)[1]
    import batch_refine as BR
    S = BR._ctx()
    data = S["data"]
    sources = TripleSources(data, dataset="2wiki").sources
    tids = sample_passages(S, N.items("sample"), sources)
    return make_items(pack(tids, data["text_dict"]), edges_by_passage(sources), data["edge_list"], max_edits("2wiki"))


def input_stats(its):
    """Passages and triples given to the model: per batch (distribution), summed, distinct."""
    def dist(a):
        a = np.asarray(a)
        return dict(min=int(a.min()), median=float(np.median(a)), mean=float(a.mean()), max=int(a.max())) if len(a) else {}
    return dict(batches=len(its), passages=dist([len(it["passages"]) for it in its]), triples=dist([len(it["edges"]) for it in its]),
                passages_sum=sum(len(it["passages"]) for it in its), passages_distinct=len({t for it in its for t, _x in it["passages"]}),
                triples_sum=sum(len(it["edges"]) for it in its), triples_distinct=len({e for it in its for e in it["edges"]}),
                words_sum=sum(len(x.split()) for it in its for _t, x in it["passages"]),
                edit_limit_sum=sum(it.get("max_edits") or max(10, 3 * len(it["qids"])) for it in its))


# ---------------------------------------------------------------- estimate (offline)
def estimate(its, n1_rd):
    """Refine input tokens from N3's rendered prompts (characters / 3.5); output and old_fact judge calls scaled from N1
    on the same sample per edit limit (N1's output tokens / its summed limit)."""
    import text_grounded_generate as TG
    from qcover.refine import batch as BB
    import batch_refine as BR
    kg = BR._ctx()["data"]["KG"]
    chars = 0
    for it in its:
        lines, _t, plines = BB.render(kg, it["edges"], it["passages"])
        chars += sum(len(m["content"]) for m in BB.messages(N.VERSION, lines, plines, [], it["max_edits"]))
    rin, rout = TG._price("QCOVER_REFINE")
    n1 = N.refine_stats(n1_rd)
    n1_its = N.items("sample")
    n1_limit = sum(BB.max_edits_for(len(it["qids"])) for it in n1_its)
    ratio = sum(it["max_edits"] for it in its) / n1_limit
    tin, tout = chars / 3.5, n1["completion_tokens"] * ratio
    n1_rel = N.cost("sample")["relation_judge"]
    return dict(input_tokens=tin, output_tokens=tout, refine=(tin * rin + tout * rout) / 1e6, relation_judge=n1_rel * ratio,
                edit_judge=0.02, ratio_to_n1_limit=ratio)


def plan():
    its = items("sample")
    st = input_stats(its)
    n1 = input_stats(N.items("sample"))
    est = estimate(its, N.rdir("sample"))
    info = dict(sample=dict(n3=st, n1=n1, estimate=est, max_edits=max_edits("2wiki"), n_bar=n_bar("2wiki")),
                n_bar=dict((ds, n_bar(ds)) for ds in F_QUESTIONS), max_edits=dict((ds, max_edits(ds)) for ds in F_QUESTIONS))
    out_dir("sample").mkdir(parents=True, exist_ok=True)
    (out_dir("sample") / "plan.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


def estimate_full(ds):
    """Full N3 of one dataset, offline: batches, inputs, refine cost. Input tokens from the rendered prompts (characters /
    3.5); output tokens and old_fact judge cost scaled from N1's full run of the dataset by the summed edit limit."""
    import batch_full as BF
    import text_grounded_generate as TG
    from qcover.refine import batch as BB
    k, its, data = full_items(ds)
    kg = data["KG"]
    chars = sum(len(m["content"]) for it in its for m in BB.messages(N.VERSION, *BB.render(kg, it["edges"], it["passages"])[::2], [], it["max_edits"]))
    rin, rout = TG._price("QCOVER_REFINE")
    rd = N.rdir(ds)
    recs = N._jsonl(rd / "queries.jsonl")
    n1_limit = sum(BB.max_edits_for(len(r["batch_qids"])) for r in recs)
    st = input_stats(its)
    ratio = st["edit_limit_sum"] / n1_limit
    tout = sum(r["completion_tokens"] for r in recs) * ratio
    rel = BF.cost_of([(rd / "attempts.jsonl", "QCOVER_JUDGE")]) * ratio
    summ = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
    return dict(dataset=ds, passages=len(data["text_dict"]), passages_per_batch=k,
                word_limit=int(MAX_WORDS * max(1.0, k / MAX_PASSAGES)), max_edits=max_edits(ds), inputs=st,
                batches_without_triples=sum(1 for it in its if not it["edges"]),
                input_tokens=chars / 3.5, output_tokens=tout, refine=(chars / 3.5 * rin + tout * rout) / 1e6, relation_judge=rel,
                n1_limit_sum=n1_limit, ratio_to_n1_limit=ratio, n1_refine_seconds=summ.get("seconds"))


def plan_full(ds):
    info = estimate_full(ds)
    out_dir(ds).mkdir(parents=True, exist_ok=True)
    (out_dir(ds) / "plan.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


# ---------------------------------------------------------------- run
def stage_refine(setting, its=None):
    return N.stage_refine(setting, its=its if its is not None else items(setting), name=NAME, rd=rdir(setting))


def judge_items(setting, its, rd=None):
    """[(item, prompt version)]: N3's 50 (edit-v1-nq), N3's dev hits (edit-v1, (F)'s rule)."""
    rd = rd or rdir(setting)
    ch = N.changes(setting, rd=rd, its=its)
    out = [(dict(key="%s|%d|%s" % (NAME, i, "|".join(ch[i][1])), kind="sample", group=NAME, qid=None, change=ch[i][2],
                 edit="Insert the fact: (%s, %s, %s)" % ch[i][1], question="", passages=ch[i][4]), N.JUDGE_NQ) for i in N.sample_pick(len(ch))]
    facts = N.dev_facts(setting)
    if facts:
        from qcover.io import data as qdata
        text = qdata.load_retrieval_data("2wiki", verify=False)["text_dict"]
        out += [(it, "edit-v1") for it in N.hit_items(NAME, ch, facts, text)]
    return out


def stage_judge(setting, its):
    return N.stage_judge(setting, out=out_dir(setting), todo=judge_items(setting, its))


def cost(setting):
    import batch_full as BF
    rd, od = rdir(setting), out_dir(setting)
    return dict(refine=BF.cost_of([(rd / "llm_attempts.jsonl", "QCOVER_REFINE")]), relation_judge=BF.cost_of([(rd / "attempts.jsonl", "QCOVER_JUDGE")]),
                edit_judge=BF.cost_of([(od / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]))


# ---------------------------------------------------------------- sample report
def records_input(rd):
    """Passages / triples the model got, from a run's records (n_passages, n_triples: rendered lines)."""
    recs = N._jsonl(rd / "queries.jsonl")
    return dict(passages_sum=sum(r["n_passages"] for r in recs), triples_sum=sum(r["n_triples"] for r in recs))


def report_sample(its):
    s = "sample"
    f, n1, n3 = N.refine_stats(N.f_rdir(s)), N.refine_stats(N.rdir(s)), N.refine_stats(rdir(s))
    ej1, ej3, fj = N._jsonl(N.out_dir(s) / "edit_judge.jsonl"), N._jsonl(out_dir(s) / "edit_judge.jsonl"), N.f_judgments(s)
    n1_its = N.items(s)
    i1, i3 = input_stats(n1_its), input_stats(its)
    r1, r3 = records_input(N.rdir(s)), records_input(rdir(s))
    c3, c1 = cost(s), N.cost(s)
    pin = lambda r: "%d / %d（%.1f%%）" % (r["correct"], r["n"], 100 * r["precision"]) if r["n"] else "—"  # noqa: E731
    v_f = N.verdicts([r for r in fj if r["kind"] == "sample"])
    v_fnq = N.verdicts([r for r in ej1 if r["group"] == "F" and r["kind"] == "sample_nq"])
    v_n1 = N.verdicts([r for r in ej1 if r["group"] == "N1" and r["kind"] == "sample"])
    v_n3 = N.verdicts([r for r in ej3 if r["group"] == NAME and r["kind"] == "sample"])
    h_f, h_n1, h_n3 = N.hits(fj), N.hits(ej1), N.hits(ej3)
    dist = lambda d: "%d / %.1f / %.1f / %d" % (d["min"], d["median"], d["mean"], d["max"])  # noqa: E731
    L = ["# 无划分、无 query 对照组 N3：样本（2wiki）", "",
         "代码：`experiments/batch_n3.py`（prompt %s，old_fact 判定 %s，同 N1）；结果在 `runs/batch_n3/sample/`（git 忽略）。只列数字，不作结论。"
         % (N.VERSION, N.JUDGE_NQ), "",
         "N3：不用区域、不用题。段落 = batch_refine 的 100 个样本区域里三元组的出处段落 ∪ N1 在这些区域用到的焦点段落，随机打乱后打包成批"
         "（每批最多 %d 段、%d 词，同 B* 区域出题上下文）；每批输入 = 这些段落 + KG 中出处在这些段落里的全部三元组（出处：抽取记录，"
         "TripleSources）。段落顺序：先按语料顺序，再用种子 %d 随机打乱后打包（语料原始顺序按 benchmark 题目分组，会把同一题的金标段落放进同一批，构成隐性泄漏）。改动上限每批 max(10, 3 × n̄) = %d，n̄ = ⌈9540 / 1007⌉ = %d（(F) 2wiki 平均每批题数），"
         "N3 全部批的上限之和 %d，N1 %d。" % (MAX_PASSAGES, MAX_WORDS, N.SEED, max_edits("2wiki"), n_bar("2wiki"), i3["edit_limit_sum"], i1["edit_limit_sum"]), "",
         "**N3 看到的原文比 N1 多**：N1 每批只给焦点段落；N3 给样本区域三元组的全部出处段落（见第 2 节）。", "",
         "## 1. refine", "", "| | (F) batch-v1-direct | N1 batch-v1-nq | N3 batch-v1-nq |", "|---|---|---|---|"]
    for lab, k in (("批数", "batches"), ("解析失败的批", "parse_failed"), ("调用数", "llm_calls"), ("解析重问", "parse_retries"),
                   ("输出截断", "truncated"), ("提出的改动", "proposed"), ("新增边（added）", "added"),
                   ("插入落在已有边（noop_existing_edge）", "noop_existing")):
        L.append("| %s | %s | %s | %s |" % (lab, f[k], n1[k], n3[k]))
    for k in sorted(set(f["status"]) | set(n1["status"]) | set(n3["status"])):
        L.append("| 改动状态 %s | %d | %d | %d |" % (k, f["status"].get(k, 0), n1["status"].get(k, 0), n3["status"].get(k, 0)))
    for k in ("replace", "merge", "noop"):
        L.append("| 关系更新 %s | %d | %d | %d |" % (k, f["relation"].get(k, 0), n1["relation"].get(k, 0), n3["relation"].get(k, 0)))
    L += ["| 输入 / 输出 token | %.2fM / %.2fM | %.2fM / %.2fM | %.2fM / %.2fM |" % (
              f["prompt_tokens"] / 1e6, f["completion_tokens"] / 1e6, n1["prompt_tokens"] / 1e6, n1["completion_tokens"] / 1e6,
              n3["prompt_tokens"] / 1e6, n3["completion_tokens"] / 1e6), "",
          "## 2. 给模型的输入", "", "| | N1 | N3 |", "|---|---|---|",
          "| 批数 | %d | %d |" % (i1["batches"], i3["batches"]),
          "| 段落：不同段落数 | %d | %d |" % (i1["passages_distinct"], i3["passages_distinct"]),
          "| 段落：各批相加 | %d | %d |" % (r1["passages_sum"], r3["passages_sum"]),
          "| 段落词数（各批相加） | %d | %d |" % (i1["words_sum"], i3["words_sum"]),
          "| 每批段落数 最小 / 中位 / 平均 / 最大 | %s | %s |" % (dist(i1["passages"]), dist(i3["passages"])),
          "| 三元组：各批相加（渲染时仍在 KG 中） | %d | %d |" % (r1["triples_sum"], r3["triples_sum"]),
          "| 三元组：不同三元组数（批输入） | %d | %d |" % (i1["triples_distinct"], i3["triples_distinct"]),
          "| 每批三元组数 最小 / 中位 / 平均 / 最大 | %s | %s |" % (dist(i1["triples"]), dist(i3["triples"])),
          "| 改动上限之和 | %d | %d |" % (i1["edit_limit_sum"], i3["edit_limit_sum"]), "",
          "## 3. 编辑精度（随机 %d 条，种子 %d）与 dev 命中" % (N.EDIT_SAMPLE, N.SEED), "",
          "| | (F) edit-v1（原判定） | (F) %s | N1 %s | N3 %s |" % ((N.JUDGE_NQ,) * 3), "|---|---|---|---|---|",
          "| 正确 | %s | %s | %s | %s |" % (pin(v_f), pin(v_fnq), pin(v_n1), pin(v_n3)),
          "| 错误 / 不确定 | %d / %d | %d / %d | %d / %d | %d / %d |" % (v_f["incorrect"], v_f["unknown"], v_fnq["incorrect"], v_fnq["unknown"],
                                                                   v_n1["incorrect"], v_n1["unknown"], v_n3["incorrect"], v_n3["unknown"]), "",
          "dev 可恢复缺失事实（样本区域内 %d 个）：命中的事实 (F) %d、N1 %d、N3 %d；其中至少一条命中改动被 edit-v1 判为正确的 (F) %d、N1 %d、N3 %d"
          "（命中规则与判定同 (F)）。" % (len(N.dev_facts(s)), h_f["facts_hit"], h_n1["facts_hit"], h_n3["facts_hit"], h_f["facts_hit_correct"],
                                      h_n1["facts_hit_correct"], h_n3["facts_hit_correct"]), "",
          "## 4. 费用", "", "| | N1 | N3 |", "|---|---|---|",
          "| refine | %.4f | %.4f |" % (c1["refine"], c3["refine"]),
          "| old_fact 判定（%s） | %.4f | %.4f |" % (N.JUDGE_NQ, c1["relation_judge"], c3["relation_judge"]),
          "| edit-v1 / %s | %.4f | %.4f |" % (N.JUDGE_NQ, c1["edit_judge"], c3["edit_judge"]),
          "| 合计 $ | %.4f | %.4f |" % (sum(c1[k] for k in ("refine", "relation_judge", "edit_judge")), sum(c3.values())), ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "sample.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def sample():
    its = items("sample")
    rd = stage_refine("sample", its)
    if N.has_402(rd):
        raise SystemExit("a refine call got a 402 (no balance): top up, move %s aside, rerun" % rd)
    stage_judge("sample", its)
    report_sample(its)


# ---------------------------------------------------------------- full: evaluation, reader correction, equiv-v1
def eval_dir(setting, split, t):
    return out_dir(setting) / "eval" / ("%s@%d" % (split, t))


def stage_eval(setting):
    """N1's jobs (step 3's protocol) on N3's export: one job at a time, batch_nq.EVAL_WORKERS questions at once, no backoff."""
    N.stage_eval(setting, ev=eval_dir, data=lambda s: rdir(s) / "export", od=out_dir)


def stage_post(setting):
    """Reader correction and equiv-v1 as N1's; what (F), (Q), N1 or an earlier N3 pass already has is reused."""
    N.stage_post((setting,), ev=eval_dir, root=OUT)


def report_full(setting):
    """reports/batch_n3/<setting>.md: N3 beside original, (F) and (Q) after the fix rerun, N1; N3 − N1."""
    import fix_report as FRP
    import fix_rerun as FR
    import refine_downstream_paper_eval as PE
    from qcover.refine import guard_eval as G
    ds = N.DATASET[setting]
    cx = FRP.Ctx()
    for root in (N.OUT, OUT):
        cx.fix.update(N.n1_fixes(root))
        cx.jd.update(N.n1_judged(root))
    S3 = cx.S3
    its = items(setting)
    plan_ = json.loads((out_dir(setting) / "plan.json").read_text(encoding="utf-8"))
    f, n1, n3 = N.refine_stats(N.f_rdir(setting)), N.refine_stats(N.rdir(setting)), N.refine_stats(rdir(setting))
    fc, n1c, n3c = (G.load_changes(d) for d in (N.f_rdir(setting), N.rdir(setting), rdir(setting)))
    ej1, ej3, fj = N._jsonl(N.out_dir(setting) / "edit_judge.jsonl"), N._jsonl(out_dir(setting) / "edit_judge.jsonl"), N.f_judgments(setting)
    i3 = input_stats(its)
    pin = lambda r: "%d / %d（%.1f%%）" % (r["correct"], r["n"], 100 * r["precision"]) if r["n"] else "—"  # noqa: E731
    dist = lambda d: "%d / %.1f / %.1f / %d" % (d["min"], d["median"], d["mean"], d["max"])  # noqa: E731
    v = dict(f=N.verdicts([r for r in fj if r["kind"] == "sample"]),
             fnq=N.verdicts([r for r in ej1 if r["group"] == "F" and r["kind"] == "sample_nq"]),
             n1=N.verdicts([r for r in ej1 if r["group"] == "N1" and r["kind"] == "sample"]),
             n3=N.verdicts([r for r in ej3 if r["group"] == NAME and r["kind"] == "sample"]))
    L = ["# 无划分、无 query 对照组 N3：全量（%s）" % FRP.DSLAB[ds], "",
         "代码：`experiments/batch_n3.py`（prompt %s，old_fact 判定 %s，同 N1）；结果在 `runs/batch_n3/%s/`（git 忽略）。只列数字，不作结论。"
         % (N.VERSION, N.JUDGE_NQ, setting), "",
         "N3：不用区域、不用题。数据集全部 %d 个段落，先按语料顺序、再用种子 %d 随机打乱后打包（语料原始顺序按 benchmark 题目分组，会把同一题的金标段落"
         "放进同一批，构成隐性泄漏）；每批 %d 段、至多 %d 词（批数取最接近 (F) 的 %d 批）；每批输入 = 这些段落 + KG 中出处在这些段落里的全部三元组"
         "（出处：抽取记录，TripleSources）。改动上限每批 max(10, 3 × n̄) = %d，n̄ = ⌈%d / %d⌉ = %d（(F) 平均每批题数）；全部批的上限之和 N3 %d、"
         "N1 %d。N3 看到的原文是全部语料，N1 / (F) 只看各批题目的焦点段落。" % (
             plan_["passages"], N.SEED, plan_["passages_per_batch"], plan_["word_limit"], F_QUESTIONS[ds][1], max_edits(ds), F_QUESTIONS[ds][0],
             F_QUESTIONS[ds][1], n_bar(ds), i3["edit_limit_sum"], plan_["n1_limit_sum"]), "",
         "评测为 step3 协议：topN 10 五个检索器（HippoRAG 空过滤回退、阅读修正、equiv-v1 判变对 / 变错），topN 20 SimpleGraph、ToG（只按 EM）；"
         "一次一个任务、%d 并发、不降并发。" % N.EVAL_WORKERS + N.F_FIXED_NOTE +
         "(Q) 一行用重新 refine 后的评测（`runs/fix`）；(Q) 在 bench 的题上做过 refine（即其 query），ext 未见过。"
         "ΔF1 / ΔEM 为百分点，配对 bootstrap 10000 次（种子 %d），p 为 F1 符号检验；前四行相对 original，「N3 − N1」一行相对 N1。" % N.SEED, "",
         "## 1. refine", "", "| | (F) batch-v1-direct | N1 batch-v1-nq | N3 batch-v1-nq |", "|---|---|---|---|"]
    for lab, k in (("批数", "batches"), ("解析失败的批", "parse_failed"), ("调用数", "llm_calls"), ("解析重问", "parse_retries"),
                   ("输出截断", "truncated"), ("提出的改动", "proposed"), ("新增边（added）", "added"),
                   ("插入落在已有边（noop_existing_edge）", "noop_existing")):
        L.append("| %s | %s | %s | %s |" % (lab, f[k], n1[k], n3[k]))
    for k in sorted(set(f["status"]) | set(n1["status"]) | set(n3["status"])):
        L.append("| 改动状态 %s | %d | %d | %d |" % (k, f["status"].get(k, 0), n1["status"].get(k, 0), n3["status"].get(k, 0)))
    for k in ("replace", "merge", "noop"):
        L.append("| 关系更新 %s | %d | %d | %d |" % (k, f["relation"].get(k, 0), n1["relation"].get(k, 0), n3["relation"].get(k, 0)))
    L += ["| 导出 KG 新增边 / 关系变更 | %s |" % " | ".join("%d / %d" % (len(c["added_edges"]), len(c["relation_changed"])) for c in (fc, n1c, n3c)),
          "| 输入 / 输出 token | %s |" % " | ".join("%.2fM / %.2fM" % (x["prompt_tokens"] / 1e6, x["completion_tokens"] / 1e6) for x in (f, n1, n3)), "",
          "N3 每批段落数 最小 / 中位 / 平均 / 最大：%s；每批三元组数：%s；三元组各批相加 %d、不同 %d。" % (
              dist(i3["passages"]), dist(i3["triples"]), i3["triples_sum"], i3["triples_distinct"]), ""]
    qs = FRP.q_stats(FR.q_rdir(ds), FRP._jsonl(FR.qdir(ds) / "edit_judge.jsonl") if (FR.qdir(ds) / "edit_judge.jsonl").exists() else [], "Q")
    L += ["(Q)（重新 refine，单题 DeepRefine 流程，指标口径同修复报告）：题数 %d，新增边 %d，关系修正 替换 / 合并 %d / %d，编辑精度 %d / %d / %d"
          "（正确 / 错误 / 无法判断，edit-v1）。" % (qs["n"], qs["ins"], qs["replace"], qs["merge"], qs["correct"], qs["incorrect"], qs["unknown"]), "",
          "## 2. 编辑精度（全部改动中随机 %d 条，种子 %d）与 dev 命中" % (N.EDIT_SAMPLE, N.SEED), "",
          "| | (F) edit-v1（原判定） | (F) %s | N1 %s | N3 %s |" % ((N.JUDGE_NQ,) * 3), "|---|---|---|---|---|",
          "| 正确 | %s |" % " | ".join(pin(v[k]) for k in ("f", "fnq", "n1", "n3")),
          "| 错误 / 不确定 | %s |" % " | ".join("%d / %d" % (v[k]["incorrect"], v[k]["unknown"]) for k in ("f", "fnq", "n1", "n3")), ""]
    if ds == "2wiki":
        h = [N.hits(x) for x in (fj, ej1, ej3)]
        L += ["dev 可恢复缺失事实（%d 个）：命中的事实 (F) %d、N1 %d、N3 %d；其中至少一条命中改动被 edit-v1 判为正确的 (F) %d、N1 %d、N3 %d"
              "（命中规则与判定同 (F)）。" % ((len(N.dev_facts(setting)),) + tuple(x["facts_hit"] for x in h) + tuple(x["facts_hit_correct"] for x in h)), ""]
    sec, sub = 3, 0
    L += ["## %d. 下游评测" % sec, ""]
    for t, rts in ((10, PE.RETRIEVERS), (20, S3.TOPN_RETRIEVERS)):
        for gname, splits in FRP.GROUPS[ds]:
            sub += 1
            o = cx.union(cx.old, ds, "original", splits, t)
            fm = N.f_fixed(cx, ds, splits, t)
            q = cx.union(cx.new, ds, "Q", splits, t)
            r1, r3 = {}, {}
            for sp in splits:
                r1.update(cx.corr(G.read_results(N.eval_dir(setting, sp, t) / "results.jsonl"), "N1 %s@%d" % (sp, t)))
                r3.update(cx.corr(G.read_results(eval_dir(setting, sp, t) / "results.jsonl"), "N3 %s@%d" % (sp, t)))
            L += ["### %d.%d %s，topN = %d%s" % (sec, sub, gname, t, "" if t == 10 else "（只按 EM）"), ""] + \
                FRP.compare(cx, o, [("(F) 修复后", fm, None), ("(Q) 修复后", q, None), ("N1", r1, None), ("N3", r3, None), ("N3 − N1", r3, r1)], rts, t,
                            np.random.default_rng(N.SEED)) + [""]
    sec += 1
    L += ["## %d. 费用（N3）" % sec, "", "调用 = 请求次数（含来自缓存）；费用只计未命中缓存的调用，按 .env 价格。", "",
          "| 项 | 调用 | 来自缓存 | 费用 $ |", "|---|---|---|---|"]
    rd, od = rdir(setting), out_dir(setting)
    parts = [("refine（batch-v1-nq）", [(rd / "llm_attempts.jsonl", "QCOVER_REFINE")]), ("old_fact 判定（%s）" % N.JUDGE_NQ, [(rd / "attempts.jsonl", "QCOVER_JUDGE")]),
             ("edit-v1 / %s" % N.JUDGE_NQ, [(od / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]),
             ("评测", [(p, PE.READER_ENV) for p in sorted((od / "eval").glob("*@*/attempts.jsonl"))]),
             ("阅读修正", [(p, PE.READER_ENV) for p in sorted(OUT.glob("post*/reader_fix*/attempts.jsonl"))]),
             ("equiv-v1", [(p, "QCOVER_JUDGE") for p in sorted(OUT.glob("post*/equiv*/attempts.jsonl"))])]
    tot = 0.0
    for lab, ps in parts:
        u = FRP.usage([x for x in ps if x[0].exists()])
        tot += u[4]
        L.append("| %s | %d | %d | %.4f |" % (lab, u[0], u[1], u[4]))
    L += ["| 合计 | | | %.4f |" % tot, "",
          "估计（plan.json）：refine $%.4f，old_fact 判定 $%.4f。阅读修正时找不到修正回复的输出数：%s。" % (
              plan_["refine"], plan_["relation_judge"], "；".join("%s %d" % kv for kv in sorted(cx.missing.items()) if kv[1]) or "0"), ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / ("%s.md" % setting)).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    if cmd == "plan":
        plan()
    elif cmd == "sample":
        sample()
    elif cmd == "plan_full":
        plan_full(arg)
    elif cmd == "report_sample":
        report_sample(items("sample"))
    elif cmd == "refine":
        rd = stage_refine(arg)
        if N.has_402(rd):
            raise SystemExit("a refine call got a 402 (no balance): top up, move %s aside, rerun" % rd)
    elif cmd == "judge":
        stage_judge(arg, items(arg))
    elif cmd == "eval":
        stage_eval(arg)
    elif cmd == "post":
        stage_post(arg)
    elif cmd == "report_full":
        report_full(arg)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
