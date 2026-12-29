"""Query value and refiner strength, on batch_refine's 100 sample regions (2wiki). Numbers only.

    PYTHONPATH=src:third_party python experiments/query_value.py overlap        # offline: dev facts hit by (F), N1, N3
    PYTHONPATH=src:third_party python experiments/query_value.py estimate       # offline: cost of the weak-model runs
    PYTHONPATH=src:third_party python experiments/query_value.py weak           # (F), N1, N3 with the weak refiner, judges, report

0. Overlap: the 56 dev recoverable missing facts of the sample, hit by (F), N1 and N3 under DeepSeek (a hit = a change
   whose subject / object match the fact's, judged correct by edit-v1 with the fact's sentence; batch_nq's rule).
1. Weak refiner: (F) batch-v1-direct, N1 and N3 batch-v1-nq with an 8B instruct model as the refiner; prompts, batches,
   batch sizes, edit limits, output limit (8192) and parse retries as under DeepSeek. Wanted Qwen3-8B; the provider
   (the refine endpoint's, DeepInfra) does not serve it. Llama-3.1-8B-Instruct (Turbo) was tried first and stopped (about
   8 tokens/s there: (F) 41 of 100 batches in an hour); the weak refiner is Qwen3.5-9B with thinking off
   (chat_template_kwargs enable_thinking false; DeepSeek ran with reasoning_effort none), same provider (the refine
   endpoint's base URL and key). A 2B-4B one: gemma-3-4b-it (another model family), (F) / N1 / N3 with the v2 prompts.
   The weak refiner of a process: WEAKS[environment QV_WEAK] (default qwen).
   The old_fact judge of a relation fix stays DeepSeek's ((F): edit-v1 with the edit's question; N1 / N3: edit-v1-nq).
   A mode whose parse failure rate passes 20% stops the run (no other batch size is tried).
2. Measures per (model, mode): parse failure rate, new edges, bad-evidence rate, edit precision (edit-v1-nq on 50 random
   changes, seed 2026), the 56 dev facts hit; beside DeepSeek's (F), N1, N3. reports/query_value/report.md.
"""
from __future__ import annotations

import json
import subprocess
import sys

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import batch_n3 as N3  # noqa: E402
import batch_nq as N  # noqa: E402

OUT = REPO / "runs" / "query_value"
REP = config.reports_dir() / "query_value"
WEAKS = {"qwen": ("Qwen/Qwen3.5-9B", {"chat_template_kwargs": {"enable_thinking": False}}, (0.10, 0.15)),
         "gemma": ("google/gemma-3-4b-it", {}, (0.05, 0.10))}     # model, extra body, $ per M input / output (list prices)
WEAK = config.env("QV_WEAK") or "qwen"       # the weak refiner of this process
WEAK_MODEL, WEAK_EXTRA, WEAK_PRICE = WEAKS[WEAK]
MODES = {"F": "batch-v1-direct", "N1": N.VERSION, "N3": N.VERSION, "Fv2": "batch-v2-direct", "N1v2": "batch-v2-nq", "N3v2": "batch-v2-nq"}
LABEL = {"F": "(F)", "N1": "N1", "N3": "N3", "Fv2": "(F) batch-v2-direct", "N1v2": "N1 batch-v2-nq", "N3v2": "N3 batch-v2-nq"}
WORKERS = {"F": 8, "N1": 16, "N3": 16, "Fv2": 16, "N1v2": 16, "N3v2": 16}         # (F) ran at 8 (DeepSeek's); the others at 16 (asked for speed)
MAX_TIMEOUTS = 3                             # a batch with this many timeouts in all fails, no further retry
CALL_FAILED = ("timeout", "error", "rate_limited", "server_error", "missing_recording")
MAX_PARSE_FAIL = 0.20
MAX_TOKENS = 8192                            # the sample runs' output limit (BatchRun's default)


# ---------------------------------------------------------------- 0. overlap (DeepSeek)
def deepseek_hits():
    """{mode: {fact qid: [hit rows judged correct]}} of DeepSeek's sample runs."""
    rows = {"F": [r for r in N.f_judgments("sample") if r["kind"] == "hit"],
            "N1": [r for r in N._jsonl(N.out_dir("sample") / "edit_judge.jsonl") if r["kind"] == "hit"],
            "N3": [r for r in N._jsonl(N3.out_dir("sample") / "edit_judge.jsonl") if r["kind"] == "hit"]}
    return {m: _by_fact(rs) for m, rs in rows.items()}


def _by_fact(rows):
    out = {}
    for r in rows:
        if r["verdict"] == "correct":
            out.setdefault(r["qid"], []).append(r)
    return out


def overlap(hits):
    """Counts of the hit sets: each, pairwise intersections, only-one, all three."""
    s = {m: set(h) for m, h in hits.items()}
    ms = list(s)
    out = dict(each={m: len(s[m]) for m in ms}, all=len(set.intersection(*s.values())), union=len(set.union(*s.values())),
               pairs={"%s∩%s" % (a, b): len(s[a] & s[b]) for i, a in enumerate(ms) for b in ms[i + 1:]},
               only={m: sorted(s[m] - set.union(*(s[o] for o in ms if o != m))) for m in ms})
    return out


def f_only_examples(hits, k=None):
    """(F)'s hits no other mode has: the fact, its missing triple, (F)'s change and the question behind it."""
    facts = {f["qid"]: f for f in N.dev_facts("sample")}
    fq = {}
    for _q, t, _kind, question, _p in N.f_changes("sample"):
        fq.setdefault("Insert the fact: (%s, %s, %s)" % t, question)
    ov = overlap(hits)
    out = []
    for qid in ov["only"]["F"][:k]:
        f = facts[qid]
        ch = hits["F"][qid][0]
        out.append(dict(qid=qid, sentence=f["sentence"], missing=list(f["gap"]["missing_fact"]), change=ch["edit"], kind=ch.get("change"),
                        question=fq.get(ch["edit"])))
    return out


# ---------------------------------------------------------------- 1. weak refiner
def weak_model(key=None):
    return WEAKS[key or WEAK][0]


def weak_cost(path, key=None):
    from qcover.refine.rag_eval import attempt_totals
    if not path.exists():
        return 0.0
    t = attempt_totals(path)
    pin, pout = WEAKS[key or WEAK][2]
    return (t["prompt_tokens"] * pin + t["completion_tokens"] * pout) / 1e6


def tag(key=None):
    return weak_model(key).split("/")[-1]


def rdir(mode, key=None):
    return OUT / tag(key) / "runs" / mode


def mode_items(mode):
    if mode in ("F", "Fv2"):
        return N.f_items("sample")
    if mode in ("N1", "N1v2"):
        return N.items("sample")
    return N3.items("sample")


def capped(prior, make, transport):
    """An LLMClient-like object: complete() with at most MAX_TIMEOUTS timeouts a batch in all (prior: {batch key:
    timeouts already logged}, counted on); a batch at the cap fails at once (status timeout, nothing sent). make(t): a
    client on transport t (same cache and attempts file)."""
    import threading
    from qcover.generate.llm import classify
    lock = threading.Lock()
    base = make(transport)

    def complete(body, meta, **kw):
        k = meta["key"]
        with lock:
            left = MAX_TIMEOUTS - prior.get(k, 0)
        if left <= 0:
            return dict(status="timeout", text=None, parsed=None, parse_status=None, usage={}, cached=False, finish_reason=None)

        def counting(b):
            try:
                return transport(b)
            except Exception as exc:
                if classify(exc)[0] == "timeout":
                    with lock:
                        prior[k] = prior.get(k, 0) + 1
                raise
        c = make(counting if transport is not None else None)
        c.max_attempts = min(c.max_attempts, left)
        return c.complete(body, meta, **kw)
    base.complete = complete
    return base


def refine(mode):
    """One mode with the weak refiner, from its own copy of the original KG; in its own process. A batch fails after
    MAX_TIMEOUTS timeouts in all (those of earlier passes counted)."""
    import two_level as M
    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient
    from qcover.refine import batch as BB
    from qcover.refine import runner as RR
    from qcover.refine import single_edge as SEB
    from qcover.refine.llm import openai_transport, refine_endpoint
    from qcover.retrievers.encoders import cached_sentence_encoder
    rd = rdir(mode)
    if (rd / "summary.json").exists():
        return rd
    rd.mkdir(parents=True, exist_ok=True)
    is_wrong = M.relation_judge(rd) if mode in ("F", "Fv2") else N.relation_judge_nq(rd)
    RR.build_deeprefine = lambda data, enc, llm, settings: SEB.build(data, enc, llm, settings, is_wrong, insert_only=True)
    _m, base_url, api_key, _x = refine_endpoint("QCOVER_REFINE")             # the same provider
    model, extra = WEAK_MODEL, WEAK_EXTRA
    prior = {}
    for a in N._jsonl(rd / "llm_attempts.jsonl") if (rd / "llm_attempts.jsonl").exists() else []:
        if a.get("status") == "timeout":
            prior[a["key"]] = prior.get(a["key"], 0) + 1
    att = open(rd / "llm_attempts.jsonl", "a", encoding="utf-8")
    transport, cache = None if config.env("QCOVER_OFFLINE") else openai_transport(base_url, api_key), CallCache()
    client = capped(prior, lambda t: LLMClient(t, cache, att), transport)
    run = BB.BatchRun(mode, mode_items(mode), client, model, extra, version=MODES[mode], root=rd.parent,
                      settings=RR.refine_settings(checkpoint_every=50), workers=WORKERS[mode], max_tokens=MAX_TOKENS)
    run.start(cached_sentence_encoder(), None, dataset="2wiki", run_info=dict(group=mode, version=MODES[mode], refine_model=model,
                                                                             max_tokens=MAX_TOKENS, workers=WORKERS[mode], max_timeouts=MAX_TIMEOUTS))
    run.refine_all()
    run.finish(export=False)
    att.close()
    if hasattr(is_wrong, "close"):
        is_wrong.close()
    return rd


def failures(rd):
    """(batches, parse failures, failed calls): a parse failure = a reply that did not parse (parse_error / empty); a failed
    call = no reply (timeout after MAX_TIMEOUTS, a transport error)."""
    recs = N._jsonl(rd / "queries.jsonl")
    call = sum(1 for r in recs if r["parse_status"] in CALL_FAILED)
    return len(recs), sum(1 for r in recs if r["parse_status"] != "ok") - call, call


def parse_fail_rate(rd):
    n, parse, _call = failures(rd)
    return parse / n if n else 0.0


def judge_items(mode, its):
    """edit-v1-nq on 50 random changes (seed 2026); the dev hits with edit-v1 (batch_nq's rule)."""
    from qcover.io import data as qdata
    rd = rdir(mode)
    ch = N.changes("sample", rd=rd, its=its)
    g = "%s/%s" % (tag(), mode)
    out = [(dict(key="%s|%d|%s" % (g, i, "|".join(ch[i][1])), kind="sample", group=g, qid=None, change=ch[i][2],
                 edit="Insert the fact: (%s, %s, %s)" % ch[i][1], question="", passages=ch[i][4]), N.JUDGE_NQ) for i in N.sample_pick(len(ch))]
    text = qdata.load_retrieval_data("2wiki", verify=False)["text_dict"]
    return out + [(it, "edit-v1") for it in N.hit_items(g, ch, N.dev_facts("sample"), text)]


def judge(mode):
    its = mode_items(mode)
    return N.stage_judge("sample", out=rdir(mode).parent.parent / mode, todo=judge_items(mode, its))


def costs(mode, key=None):
    import batch_full as BF
    rd = rdir(mode, key)
    return dict(refine=weak_cost(rd / "llm_attempts.jsonl", key), relation_judge=BF.cost_of([(rd / "attempts.jsonl", "QCOVER_JUDGE")]),
                edit_judge=BF.cost_of([(rd.parent.parent / mode / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]))


def estimate():
    """Weak refiner: DeepSeek's sample token counts at the weak model's prices (input as rendered, output as DeepSeek's);
    the DeepSeek judges as the DeepSeek runs spent."""
    rin, rout = WEAK_PRICE
    dirs = {"F": N.f_rdir("sample"), "N1": N.rdir("sample"), "N3": N3.rdir("sample")}
    rel = {"F": __import__("batch_full").cost_of([(N.f_rdir("sample") / "attempts.jsonl", "QCOVER_JUDGE")]), "N1": N.cost("sample")["relation_judge"],
           "N3": N3.cost("sample")["relation_judge"]}
    out = {}
    for m, d in dirs.items():
        st = N.refine_stats(d)
        out[m] = dict(refine=(st["prompt_tokens"] * rin + st["completion_tokens"] * rout) / 1e6, relation_judge=rel[m], edit_judge=0.02)
    out["total"] = sum(sum(v.values()) for v in out.values())
    out["model"] = weak_model()
    print(json.dumps(out, indent=1))
    return out


def weak(modes=("F", "N1", "N3")):
    """Each mode in its own process (refine, then judge); stops when a mode's parse failure rate passes MAX_PARSE_FAIL."""
    me = str(REPO / "experiments" / "query_value.py")
    for mode in modes:
        subprocess.run([sys.executable, me, "refine", mode], check=True)
        r = parse_fail_rate(rdir(mode))
        print("%s parse failure rate %.3f" % (mode, r), flush=True)
        if r > MAX_PARSE_FAIL:
            (OUT / tag() / "STOPPED").write_text("%s: parse failure rate %.3f > %.2f\n" % (mode, r, MAX_PARSE_FAIL), encoding="utf-8")
            report()
            raise SystemExit("%s: parse failure rate %.3f > %.2f, stopped" % (mode, r, MAX_PARSE_FAIL))
        subprocess.run([sys.executable, me, "judge", mode], check=True)


# ---------------------------------------------------------------- 2. report
def weak_hits(key=None):
    """{mode: dev fact qids hit (judged correct)} of a weak refiner's judged modes, in MODES order."""
    out = {}
    for m in MODES:
        p = OUT / tag(key) / m / "edit_judge.jsonl"
        if p.exists():
            out[m] = set(_by_fact([r for r in N._jsonl(p) if r["kind"] == "hit"]))
    return out


def row(st, ej, group, rd=None):
    """Measures of one (model, mode)."""
    v = N.verdicts([r for r in ej if r["group"] == group and r["kind"] in ("sample", "sample_nq")])
    h = N.hits([r for r in ej if r["group"] == group])
    bad = st["status"].get("bad_evidence", 0)
    _n, parse, call = failures(rd) if rd is not None else (0, st["parse_failed"], 0)
    return dict(batches=st["batches"], parse_failed=parse, call_failed=call, empty=len(empty_batches(rd)) if rd is not None else None, added=st["added"], proposed=st["proposed"], bad_evidence=bad,
                v=v, hit=h["facts_hit"], hit_ok=h["facts_hit_correct"], relation=st["relation"], truncated=st["truncated"])


def report():
    pct = lambda a, b: "%d / %d（%.1f%%）" % (a, b, 100 * a / b) if b else "—"  # noqa: E731
    ds_ej1 = N._jsonl(N.out_dir("sample") / "edit_judge.jsonl")
    ds_ej3 = N._jsonl(N3.out_dir("sample") / "edit_judge.jsonl")
    fj = N.f_judgments("sample")
    rows = [("DeepSeek V4.1 Flash", "(F)", row(N.refine_stats(N.f_rdir("sample")), [r for r in ds_ej1 if r["group"] == "F"] + [r for r in fj if r["kind"] == "hit"],
                                                "F", N.f_rdir("sample"))),
            ("DeepSeek V4.1 Flash", "N1", row(N.refine_stats(N.rdir("sample")), ds_ej1, "N1", N.rdir("sample"))),
            ("DeepSeek V4.1 Flash", "N3", row(N.refine_stats(N3.rdir("sample")), ds_ej3, "N3", N3.rdir("sample")))]
    for key in WEAKS:
        for mode in MODES:
            rd = rdir(mode, key)
            if not (rd / "queries.jsonl").exists():
                continue
            ej = N._jsonl(rd.parent.parent / mode / "edit_judge.jsonl") if (rd.parent.parent / mode / "edit_judge.jsonl").exists() else []
            rows.append((weak_model(key), LABEL[mode], row(N.refine_stats(rd), ej, "%s/%s" % (tag(key), mode), rd)))
    ov = overlap(deepseek_hits())
    L = ["# query 价值与 refiner 强弱（2wiki，100 个样本区域）", "",
         "代码：`experiments/query_value.py`；结果在 `runs/query_value/`（git 忽略）。只列数字，不作结论。", "",
         "## 1. DeepSeek 下 (F)、N1、N3 命中的 dev 缺失事实（样本内 %d 个）" % len(N.dev_facts("sample")), "",
         "命中 = 有一条改动的主语 / 宾语与缺失事实两端互相包含，且 edit-v1（以事实句为题）判为正确（规则同 batch_nq）。", "",
         "| | 数量 |", "|---|---|"]
    for m, n in ov["each"].items():
        L.append("| %s 命中 | %d |" % (m, n))
    for p, n in ov["pairs"].items():
        L.append("| %s | %d |" % (p, n))
    L += ["| 三者共同 | %d |" % ov["all"], "| 三者并集 | %d |" % ov["union"]]
    for m, q in ov["only"].items():
        L.append("| 只有 %s 命中 | %d |" % (m, len(q)))
    L += ["", "(F) 独有命中的例子：", ""]
    for x in f_only_examples(deepseek_hits()):
        L += ["- %s：事实句「%s」；缺失三元组 (%s)；(F) 的改动 %s（%s）；驱动它的题：%s" % (
            x["qid"], x["sentence"], ", ".join(x["missing"]), x["change"], x["kind"], x["question"] or "—")]
    L += ["", "## 2. 弱 refiner", "",
          "弱模型：%s，关闭思考（chat_template_kwargs enable_thinking=false；DeepSeek 时 reasoning_effort=none）；%s（2B–4B 级，只跑 v2 的三种模式）。"
          "两者都用 refine 端点的提供方（DeepInfra）。**gemma 与 Qwen 属于不同模型家族，两者之间的规模对比混有家族差异。**"
          "Qwen3-8B 在该提供方上没有；先试的 Llama-3.1-8B-Instruct-Turbo 在该提供方约每秒 8 个 token，(F) 一小时只完成 41 / 100 批，已停止，不进表。"
          "prompt、批次划分、批大小、改动上限、输出上限 %d、解析重问都与 DeepSeek 时相同；关系修正的 old_fact 判定仍用 DeepSeek"
          "（(F)：edit-v1 带题；N1 / N3：edit-v1-nq）。HTTP 超时 %s 秒（DeepSeek 时 120 秒）。并发（同时在生成的批数）：(F) 8（同 DeepSeek），"
          "其余各组（Qwen 的 N1、N3、v2 三组；gemma 的 v2 三组）16（为提速；N1 先在 8 并发下做了 14 批，换 16 并发后从头续跑，已有的回复来自缓存）。"
          "一批累计超时 %d 次记为失败批（调用失败），不再重试，与解析失败分开计。编辑精度：全部改动中随机 %d 条（种子 %d），弱模型三组都用 %s；DeepSeek 一行 (F) 用同一判定的重判。"
          % (weak_model("qwen"), weak_model("gemma"), MAX_TOKENS, config.env("QCOVER_HTTP_TIMEOUT", "120"), MAX_TIMEOUTS, N.EDIT_SAMPLE, N.SEED,
             N.JUDGE_NQ), "",
          "(F) batch-v2-direct = batch-v1-direct 加一段（其余不变）：", "", "```diff"] + N.prompt_diff("batch-v1-direct", "batch-v2-direct") + ["```", "",
          "N1 / N3 batch-v2-nq = batch-v1-nq 加对应的一段（其余不变）：", "", "```diff"] + N.prompt_diff("batch-v1-nq", "batch-v2-nq") + ["```", ""]
    for key in WEAKS:
        stop = OUT / tag(key) / "STOPPED"
        if stop.exists():
            L += ["**停止**（%s）：%s" % (weak_model(key), stop.read_text(encoding="utf-8").strip()), ""]
    L += ["| 模型 | 模式 | 批数 | 解析失败率 | 调用失败（超时）的批 | 空改动的批 | 输出截断 | 提出的改动 | 新增边 | 证据不符率（占提出的改动） | 关系修正 替换 / 合并 | 编辑精度 | "
          "dev 命中 / 命中且正确（共 %d） |" % len(N.dev_facts("sample")), "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for model, mode, r in rows:
        L.append("| %s | %s | %d | %s | %d | %d | %d | %d | %d | %s | %d / %d | %s | %d / %d |" % (
            model, mode, r["batches"], pct(r["parse_failed"], r["batches"]), r["call_failed"], r["empty"], r["truncated"], r["proposed"], r["added"],
            pct(r["bad_evidence"], r["proposed"]),
            r["relation"].get("replace", 0), r["relation"].get("merge", 0),
            pct(r["v"]["correct"], r["v"]["n"]) if r["v"]["n"] else "—", r["hit"], r["hit_ok"]))
    for key in WEAKS:
        wh = weak_hits(key)
        if not wh:
            continue
        ms = list(wh)
        L += ["", "### %s 各模式命中事实的交集" % weak_model(key), "",
              "格中 = 两种模式都命中（且判为正确）的 dev 缺失事实数；对角线 = 各自命中数。", "",
              "| | %s |" % " | ".join(LABEL[m] for m in ms), "|---|%s" % ("---|" * len(ms))]
        for a in ms:
            L.append("| %s | %s |" % (LABEL[a], " | ".join(str(len(wh[a] & wh[b])) for b in ms)))
        allm = set.union(*wh.values())
        L += ["", "并集 %d；只被一种模式命中：%s。" % (len(allm), "，".join("%s %d" % (LABEL[a], len(wh[a] - set.union(set(), *(wh[b] for b in ms if b != a))))
                                                         for a in ms))]
    L += ["", "## 3. 费用（弱 refiner 这一轮）", "", "| 模型 | 模式 | refine $ | old_fact 判定 $ | 编辑判定 $ |", "|---|---|---|---|---|"]
    tot = 0.0
    for key in WEAKS:
        for mode in MODES:
            if (rdir(mode, key) / "queries.jsonl").exists():
                c = costs(mode, key)
                tot += sum(c.values())
                L.append("| %s | %s | %.4f | %.4f | %.4f |" % (weak_model(key), LABEL[mode], c["refine"], c["relation_judge"], c["edit_judge"]))
    L += ["| 合计 | | | | %.4f |" % tot, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---------------------------------------------------------------- 3. diagnosis of empty replies (offline)
DIAG_N = 10


def empty_batches(rd):
    """Records of a run whose reply parsed and held no edit."""
    return [r for r in N._jsonl(rd / "queries.jsonl") if r["parse_status"] == "ok" and not r["edits"]]


def last_attempts(rd):
    """{batch key: its last call's attempt row} (the reply the record kept)."""
    out = {}
    for a in N._jsonl(rd / "llm_attempts.jsonl"):
        out[a["key"]] = a
    return out


def diag():
    import numpy as np
    runs = [("DeepSeek V4.1 Flash", "(F)", N.f_rdir("sample")), ("DeepSeek V4.1 Flash", "N1", N.rdir("sample")),
            ("DeepSeek V4.1 Flash", "N3", N3.rdir("sample"))] + \
           [(weak_model(k), LABEL[m], rdir(m, k)) for k in WEAKS for m in MODES if (rdir(m, k) / "queries.jsonl").exists()]
    L = ["# 空改动诊断（2wiki，100 个样本区域）", "",
         "代码：`experiments/query_value.py diag`（离线）。空改动 = 回复解析成功且 edits 为空。只列数字，不作结论。", "",
         "## 1. 空改动的批数", "", "| 模型 | 模式 | 批数 | 空改动的批 | 解析失败的批 | 调用失败（超时）的批 | 输出截断（调用） | 回复带推理内容（调用） |",
         "|---|---|---|---|---|---|---|---|"]
    for model, mode, rd in runs:
        recs = N._jsonl(rd / "queries.jsonl")
        att = N._jsonl(rd / "llm_attempts.jsonl")
        ok = [a for a in att if a.get("status") == "ok"]
        _n, parse, call = failures(rd)
        L.append("| %s | %s | %d | %d | %d | %d | %d | %d |" % (model, mode, len(recs), len(empty_batches(rd)), parse, call,
                                                              sum(1 for a in ok if a.get("finish_reason") == "length"), sum(1 for a in ok if a.get("thinking"))))
    rd = rdir("F", "qwen")
    emp = empty_batches(rd)
    pick = sorted(np.random.default_rng(N.SEED).choice(len(emp), size=min(DIAG_N, len(emp)), replace=False).tolist())
    ds = {r["qid"]: r for r in N._jsonl(N.f_rdir("sample") / "queries.jsonl")}
    la = last_attempts(rd)
    L += ["", "## 2. %s (F) 空改动的批：随机 %d 个（种子 %d）" % (weak_model("qwen"), len(pick), N.SEED), "",
          "请求带 chat_template_kwargs enable_thinking=false（思考关闭）；「推理内容」= 回复里有 reasoning_content / <think> / reasoning_tokens > 0。", ""]
    for i in pick:
        r = emp[i]
        a = la.get(r["qid"], {})
        d = ds.get(r["qid"], {})
        L += ["### %s（%d 题，%d 条三元组，%d 段）" % (r["qid"], len(r["batch_qids"]), r["n_triples"], r["n_passages"]), "",
              "- 推理内容：%s；finish_reason：%s；输出 token：%s；调用次数：%d" % (
                  "有" if a.get("thinking") else "无", a.get("finish_reason"), (a.get("usage") or {}).get("completion_tokens"), r["llm_calls"]),
              "- 原始输出：`%s`" % (r["raw"] or "").replace("`", "'").replace("\n", " ")[:500],
              "- DeepSeek (F) 同一批：提出 %d 条，状态 %s" % (len(d.get("edits") or []), json.dumps(d.get("edit_status") or {}, ensure_ascii=False))]
        for e in (d.get("edits") or [])[:8]:
            L.append("  - %s %s (%s)%s，%s" % (e.get("qid") or "", e["op"], ", ".join(e["triple"] or []), " → " + e["target"] if e.get("target") else "", e["status"]))
        if len(d.get("edits") or []) > 8:
            L.append("  - ……另 %d 条" % (len(d["edits"]) - 8))
        L.append("")
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "diag.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "overlap":
        hits = deepseek_hits()
        print(json.dumps(overlap(hits), indent=1, ensure_ascii=False))
        print(json.dumps(f_only_examples(hits), indent=1, ensure_ascii=False))
    elif cmd == "estimate":
        estimate()
    elif cmd == "refine":
        refine(sys.argv[2])
    elif cmd == "judge":
        judge(sys.argv[2])
    elif cmd == "weak":
        weak(*([tuple(sys.argv[2:])] if sys.argv[2:] else []))
    elif cmd == "report":
        report()
    elif cmd == "diag":
        diag()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
