"""Material for the paper's appendix: the prompts as sent, the baselines' settings, what an insertion into a linked entity
pair does, the significance tests of Table 1, DeepRefine's triples / entities seen. Read only (logs, the call cache,
evaluation outputs), no API call.

    PYTHONPATH=src:third_party:experiments python experiments/appendix_handoff.py            # everything -> reports/paper/appendix_handoff.md
    DQ_SETTING=<ds> ... appendix_handoff.py scores <ds>                                      # one dataset's per-question F1
    ... appendix_handoff.py report

Prompts: the template files / constants the runs read. Every template is checked against the requests the main runs sent
(call cache, by the request_key of the run's log): the fixed text around the placeholders must be there, in order.
Tests: the rows, reader corrections and question rules of Table 1 (deeprefine_compare.rows_of; GraphRefine's evaluations
added); every cell is checked against reports/paper/main_table*.csv, QCover vs DeepRefine also against
runs/deeprefine_full/compare. refine_guard.perm_p: paired, 10000 random sign flips, two-sided, seed 2026. Pooled over the
datasets: the questions of the four datasets put together, each question one pair.
-> runs/paper/appendix_handoff/*.json, reports/paper/appendix_handoff.md
"""
from __future__ import annotations

import ast
import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
from qcover import config  # noqa: E402
sys.path.insert(0, str(REPO / "experiments"))
RUNS, PAPER = REPO / "runs", config.reports_dir() / "paper"
OUT, REP = RUNS / "paper" / "appendix_handoff", PAPER / "appendix_handoff.md"
DS = ("2wiki", "hotpotqa", "musique", "locomo")
TITLE = {"2wiki": "2Wiki", "hotpotqa": "HotpotQA", "musique": "MuSiQue", "locomo": "LoCoMo"}
TABLE = {"2wiki": ("main_table.csv", "wiki"), "hotpotqa": ("main_table.csv", "hotpot"), "musique": ("main_table_musique.csv", "musique"),
         "locomo": ("main_table_locomo.csv", "locomo")}
FOUR = ["SubgraphRetriever", "TogV3Retriever", "HippoRAGRetriever", "HippoRAG2Retriever"]
SETTINGS = ["Subgraph", "ToG", "HippoRAG", "HippoRAG2", "ToG (top-20)", "Subgraph (2-hop)"]
KEY = {"base": "base", "DeepRefine": "q", "QCover": "ours", "GraphRefine": "gr"}
QC = {"2wiki": RUNS / "v4cap/2wiki/V4c/runs/V4c", "hotpotqa": RUNS / "heldout/hotpotqa/V4-472/V4d/runs/V4d",
      "musique": RUNS / "musique/full/V4-500/V4d/runs/V4d", "locomo": RUNS / "locomo/planB/V4-500B/V4d/runs/V4d"}
GEN = {"2wiki": RUNS / "heldout/2wiki/V4-500/dense/gen", "hotpotqa": RUNS / "heldout/hotpotqa/V4-472/dense/gen",
       "musique": RUNS / "musique/full/V4-500/dense/gen", "locomo": RUNS / "locomo/planB/V4-500B/dense/gen"}
NF = {ds: RUNS / "noq_faithful" / ds / "NF/runs/NF" for ds in DS}
DR = {ds: RUNS / "deeprefine_full" / ds / "q/runs/bench_deeprefine" for ds in DS}
GR = {"2wiki": RUNS / "graphrefine/2wiki/full", "hotpotqa": RUNS / "graphrefine/hotpotqa/full",
      "musique": RUNS / "musique/full/graphrefine/musique/full", "locomo": RUNS / "locomo/full/graphrefine/locomo/full"}
DRP = REPO / "third_party/DeepRefine/autorefiner/src/rag_server/deeprefine_prompt.py"
DRC = REPO / "third_party/DeepRefine/autorefiner/src/deeprefine.py"
CHECK_N = 2000                                          # requests checked per run and prompt, evenly spaced


def jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


# ---------------------------------------------------------------- Table 1's per-question F1
def scores(ds):
    import batch_nq as N
    import chain_check as C
    import deeprefine_compare as DC
    import pooled as P
    from qcover.refine import guard_eval as GE
    read = lambda d: GE.read_results(d / "results.jsonl")  # noqa: E731
    with C.NetGuard() as net:
        cx, rows, _cat, ext = DC.rows_of(ds)
        if ds in ("2wiki", "hotpotqa"):
            import graphrefine as G
            cx.fix.update(N.n1_fixes(G.post_root(ds)))
            cx.jd.update(N.n1_judged(G.post_root(ds)))
            dirs = lambda n: [G.eval_dir(ds, sp + n) for sp in DC.F.SPLITS[ds]]  # noqa: E731
        else:
            FM = __import__("musique_full" if ds == "musique" else "locomo_full")
            dirs = lambda n: [FM.eval_dir("GraphRefine", n)]  # noqa: E731
        sets = [("@10", rows, FOUR, SETTINGS[:4], cx.right(10))] + [
            (DC.EXT[s][0], ext[s], [DC.EXT[s][1]], [s], None if DC.EXT[s][0] == "@20" else cx.right(10)) for s in SETTINGS[4:]]
        out = {s: {} for s in SETTINGS}
        for n, src, rts, labs, right in sets:
            gr = {}
            for d in dirs(n):
                gr.update(cx.corr(read(d), "GraphRefine %s" % n))
            for h in ("seen", "unseen"):
                ids = set(rows[h]["base"])
                assert ids <= set(gr), (ds, n, h)
                m = dict(base=src[h]["base"], DeepRefine=src[h]["new"], QCover=src[h]["QCover"], GraphRefine={q: v for q, v in gr.items() if q in ids})
                sc = {k: P.scores_dropped(r, rts, right)[0] for k, r in m.items()}
                for lab, rt in zip(labs, rts):
                    out[lab][h] = {k: {q: float(v[rt]["f1"]) for q, v in x.items()} for k, x in sc.items()}
        missing = {k: v for k, v in cx.missing.items() if v}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("%s.json" % ds)).write_text(json.dumps(dict(scores=out, missing=missing, net=net.calls), ensure_ascii=False), encoding="utf-8")
    print("%s: questions %s, missing corrections %s, net %d" % (ds, {h: {k: len(v) for k, v in out["ToG"][h].items()} for h in ("seen", "unseen")}, missing, net.calls))


def test(a, b):
    """a, b: {question: F1} -> (questions, mean difference x 100, p)."""
    import refine_guard as RG
    w = lambda x: {q: {"x": {"f1": v}} for q, v in x.items()}  # noqa: E731
    ids = [q for q in a if q in b]
    return len(ids), 100 * float(np.mean([a[q] - b[q] for q in ids])), RG.perm_p(w(a), w(b), 10000, 2026)


def tests():
    D = {ds: json.loads((OUT / ("%s.json" % ds)).read_text(encoding="utf-8"))["scores"] for ds in DS}
    cells = same = 0
    for ds in DS:                                           # Table 1's cells
        name, col = TABLE[ds]
        tab = {(r["retriever"], r["method"]): r for r in csv.DictReader(open(PAPER / name, encoding="utf-8"))}
        for s in SETTINGS:
            for h in ("seen", "unseen"):
                for k, m in KEY.items():
                    a, b = "%.2f" % (100 * np.mean(list(D[ds][s][h][k].values()))), tab[(s, m)]["%s_%s" % (col, h)]
                    assert a == b, (ds, s, h, k, a, b)
                    cells += 1
    res = {}
    for other in ("DeepRefine", "GraphRefine"):
        for h in ("unseen", "seen"):
            for s in SETTINGS:
                pool = {k: {"%s|%s" % (ds, q): v for ds in DS for q, v in D[ds][s][h][k].items()} for k in ("QCover", other)}
                res[(other, h, s, "pooled")] = test(pool["QCover"], pool[other])
                for ds in DS:
                    res[(other, h, s, ds)] = test(D[ds][s][h]["QCover"], D[ds][s][h][other])
    cmp = RUNS / "deeprefine_full" / "compare"
    short = {"ToG (top-20)": "ToG", "Subgraph (2-hop)": "Subgraph"}
    for ds in DS:                                           # the rerun report's QCover - DeepRefine tests
        c = json.loads((cmp / ("%s.json" % ds)).read_text(encoding="utf-8"))
        for s in SETTINGS:
            for h in ("seen", "unseen"):
                t = (c["ext"][s] if s in short else c["res"])[h]["tests"]["new|QCover-DR|%s" % short.get(s, s)]
                n, d, p = res[("DeepRefine", h, s, ds)]
                assert n == t["n"] and abs(d - t["mean"]) < 1e-6 and abs(p - t["perm"]) < 1e-9, (ds, s, h, (n, d, p), t)
                same += 1
    return res, cells, same


# ---------------------------------------------------------------- prompts
def yaml_prompt(v):
    from qcover.generate.prompts import load_prompt
    p = load_prompt(v)
    return p["system"], p["user"]


def constants(path, names):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    return {t.id: ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name) and t.id in names}


def rx(template, fields):
    """A template as a regex: its fixed text literally, every placeholder anything."""
    fmt = fields[0][0] == "{"                               # a str.format template: doubled braces are literal ones
    parts = re.split("(%s)" % "|".join(re.escape(f) for f in fields), template)
    return re.compile("".join(".*" if p in fields else re.escape(p.replace("{{", "{").replace("}}", "}") if fmt else p) for p in parts), re.S)


def cached(key):
    return json.loads((RUNS / "cache" / "chat" / key[:2] / (key + ".json")).read_text(encoding="utf-8"))["request"]["body"]


def keys_of(log, keep=lambda r: True):
    ks = list(dict.fromkeys(r["request_key"] for r in jsonl(log) if r["status"] == "ok" and keep(r)))
    return [ks[i] for i in sorted(set(np.linspace(0, len(ks) - 1, min(CHECK_N, len(ks))).astype(int).tolist()))]


def params(b):
    return "max_tokens %d，temperature %s，`%s`，模型 %s" % (b["max_tokens"], b["temperature"], json.dumps(b.get("extra_body"), sort_keys=True), b["model"])


def check_single(logs, system, user, fields, extra=None):
    """Every checked request is [system, user] of the template. -> (requests, {parameters: requests})."""
    pat, par, n = rx(user, fields), Counter(), 0
    for log, keep in logs:
        for k in keys_of(log, keep):
            b = cached(k)
            m = b["messages"]
            assert len(m) == (1 if system is None else 2) and (system is None or m[0]["content"] == system) and pat.fullmatch(m[-1]["content"]), (log, k)
            if extra:
                extra(m[-1]["content"])
            par[params(b)] += 1
            n += 1
    return n, par


def prompts():
    every = lambda r: True  # noqa: E731
    G = {}
    s, u = yaml_prompt("defect-gen-dense-v2")
    G["a"] = (s, u) + check_single([(GEN[d] / "attempts.jsonl", every) for d in DS], s, u, ["{TRIPLES}", "{PASSAGES}", "{ANCHOR}", "{ENTITIES}", "{GROUP_TRIPLES}"])
    lim = Counter()

    def cap(t):
        n = len(re.findall(r"^\[Q\d+\] ", t.split("\nQuestions:\n")[-1], re.M))
        m = int(re.findall(r"At\s+most (\d+) edits", t)[-1])
        lim[m == min(240, max(30, n))] += 1
    s, u = yaml_prompt("batch-v3-direct")
    G["b"] = (s, u) + check_single([(QC[d] / "llm_attempts.jsonl", every) for d in DS], s, u, ["{TRIPLES}", "{PASSAGES}", "{QUERIES}", "{MAX_EDITS}"], cap)
    s, u = yaml_prompt("edit-v1")
    ins = Counter()
    G["c"] = (s, u) + check_single([(QC[d] / "attempts.jsonl", lambda r: str(r.get("key")).startswith("rel|")) for d in DS], s, u, ["{QUESTION}", "{EDIT}", "{PASSAGES}"],
                                   lambda t: ins.update([bool(re.search(r"The edit:\nInsert the fact: \(", t))]))
    s, u = yaml_prompt("batch-v3-direct-noq2")
    G["d"] = (s, u) + check_single([(NF[d] / "llm_attempts.jsonl", every) for d in DS], s, u, ["{TRIPLES}", "{PASSAGES}", "{MAX_EDITS}"])
    import graphrefine as GF
    G["f"] = (None, GF.PROMPT) + check_single([(GR[d] / "llm_attempts.jsonl", every) for d in DS], None, GF.PROMPT, ["$TEXT$", "$TRIPLE$"])
    c = constants(DRP, ("REAFINER_JUDGEMENT_SYSTEM_PROMPT", "REAFINER_JUDGEMENT_USER_PROMPT", "REAFINER_EXPANDED_JUDGEMENT_USER_PROMPT", "REAFINER_ERROR_ABDUCTION_SYSTEM_PROMPT",
                        "REAFINER_ABDUCTION_USER_PROMPT", "REAFINER_KG_REFINEMENT_ACTION_SYSTEM_PROMPT", "REAFINER_ACTION_USER_PROMPT"))
    c["_FORMAT_RETRY_PROMPT"] = constants(DRC, ("_FORMAT_RETRY_PROMPT",))["_FORMAT_RETRY_PROMPT"]
    v = {k: x.strip() for k, x in c.items()}
    turns = [("judge", rx(v["REAFINER_JUDGEMENT_USER_PROMPT"], ["{question}", "{triples_string}"])),
             ("expand", rx(v["REAFINER_EXPANDED_JUDGEMENT_USER_PROMPT"], ["{triples_string}"])),
             ("abduct", re.compile(re.escape(v["REAFINER_ERROR_ABDUCTION_SYSTEM_PROMPT"] + "\n\n" + v["REAFINER_ABDUCTION_USER_PROMPT"]))),
             ("action", rx(v["REAFINER_KG_REFINEMENT_ACTION_SYSTEM_PROMPT"] + "\n\n" + v["REAFINER_ACTION_USER_PROMPT"], ["{original_text}"])),
             ("retry", re.compile(re.escape(c["_FORMAT_RETRY_PROMPT"])))]
    n, par, kinds = 0, Counter(), Counter()
    for d in DS:
        for k in keys_of(DR[d] / "llm_attempts.jsonl"):
            b = cached(k)
            m = b["messages"]
            assert m[0] == dict(role="system", content=v["REAFINER_JUDGEMENT_SYSTEM_PROMPT"]), (d, k)
            q = [next((t for t, p in turns if p.fullmatch(x["content"])), None) for x in m[1:] if x["role"] == "user"]
            assert None not in q and q[0] == "judge", (d, k, q)
            kinds[q[-1]] += 1
            par[params(b)] += 1
            n += 1
    G["e"] = (c, None, n, par)
    return G, dict(lim=lim, insert_text=ins, dr_kinds=kinds)


# ---------------------------------------------------------------- insertion into a linked pair; the baselines' run counts
def linked():
    out = {}
    for ds in DS:
        last, verdict = {}, {}
        for r in jsonl(QC[ds] / "queries.jsonl"):
            last[r["qid"]] = r
        for r in jsonl(QC[ds] / "relation_verdicts.jsonl"):
            verdict[tuple(r["triple"])] = r["verdict"]
        c, why = Counter(), Counter()
        for r in last.values():
            for e in r["edits"]:
                if e["op"] == "insert" and e["status"] == "ok":
                    c[e["outcome"]] += 1
            for u in r["relation_updates"]:
                if u["mode"] in ("merge", "replace") and r["edits"][u["edit"]]["op"] == "insert":
                    why[(u["mode"], str(verdict.get((u["sub"], u["old"], u["obj"]))))] += 1
        out[ds] = dict(c=c, why=why)
    return out


def dr_counts():
    out = {}
    for ds in DS:
        q = jsonl(DR[ds] / "queries.jsonl")
        src = jsonl(DR[ds].parents[1] / "questions_bench.jsonl")
        out[ds] = dict(q=len(q), w=Counter((w["op"], w["outcome"]) for r in q for w in r["writes"]), settings=json.loads((DR[ds] / "run.json").read_text(encoding="utf-8"))["settings"],
                       none=sum(not r["writes"] for r in q), chunks=Counter(len(x["original_chunk"]) for x in src),
                       gone=len(json.loads((DR[ds] / "export_clean" / "export.json").read_text(encoding="utf-8"))["dropped_edge_list_entries"]))
    return out


def gr_counts():
    import graphrefine as GF
    out = {}
    for ds in DS:
        d = json.loads((GR[ds] / "done.json").read_text(encoding="utf-8"))
        last = {}
        for r in jsonl(GR[ds] / "calls.jsonl"):
            last[r["key"]] = r
        ops = Counter()
        for r in last.values():
            p = GF.parse(r["raw"])[1] if r["status"] == "ok" else None
            ops[p["op"] if p else "unparsed"] += 1
        assert sum(ops.values()) == d["n"], (ds, ops, d["n"])
        out[ds] = dict(n=d["n"], loops=d["self_loops"], ops=ops, cut=sum(x["truncated"] for x in jsonl(GR[ds] / "items.jsonl")), wb=d["write_back"])
    return out


def loc(path, text):
    for i, x in enumerate((REPO / path).read_text(encoding="utf-8").splitlines(), 1):
        if text in x:
            return "`%s:%d`" % (path, i)
    raise AssertionError((path, text))


# ---------------------------------------------------------------- report
def p_(p):
    s = "%.3f" % p
    return "<.001" if p < 0.001 else (s if s != "0.050" else "%.4f" % p).lstrip("0")          # next to 0.05: one digit more


def md_cell(t):
    s = "%+.2f (%s)" % (t[1], p_(t[2]))
    return "**%s**" % s if t[2] < 0.05 else s


def tex_cell(t):
    s = "%s%.2f" % ("+" if t[1] >= 0 else "$-$", abs(t[1]))
    p = "$<$.001" if t[2] < 0.001 else p_(t[2])
    return "\\textbf{%s (%s)}" % (s, p) if t[2] < 0.05 else "%s (%s)" % (s, p)


def block(text):
    return ["````text", text.strip("\n"), "````", ""]


def par_lines(n, par):
    return ["核对请求 %d 个，参数：%s。" % (n, "；".join("%s（%d 次）" % kv for kv in sorted(par.items(), key=lambda x: -x[1]))), ""]


def ph(rows):
    return ["| 占位符 | 运行时填入 |", "|---|---|"] + ["| `%s` | %s |" % r for r in rows] + [""]


def section_prompts(G, X):
    M = ["## 1. Prompt 原文", "",
         "- 下面都是代码读取的模板原文。(a)–(d) 用 Python `str.format` 填充，所以模板里的 `{{`、`}}` 发送时是单个 `{`、`}`。",
         "- 每个模板都和主实验实际发出的请求核对过：每次运行均匀取最多 %d 个请求，模板的固定文字必须逐字、按顺序出现。全部通过。" % CHECK_N,
         "- 三元组行的格式是 `[T1] 主语 | 关系 | 宾语`，段落的格式是 `[P1] 段落文本`，段落之间空一行；没有内容时填 `(none)`。", ""]
    one = lambda k: ["System：", ""] + block(G[k][0]) + ["User：", ""] + block(G[k][1])  # noqa: E731
    M += ["### (a) Query 合成（`resources/prompts/defect-gen-dense-v2.yaml`）", "", "每个小组（第二层划分，b = 5）调用一次。", ""] + par_lines(*G["a"][2:]) + one("a")
    M += ph([("{TRIPLES}", "该小组所在 region 的全部三元组（region 内部的边，以及与中枢实体相连的边），带 `[Tk]` 编号"),
             ("{PASSAGES}", "该 region 的段落，上限 1500 词，带 `[Pk]` 编号。先放各小组 anchor 的焦点段落，再放归入该 region 的其余段落（LoCoMo 为该 region 三元组的其余来源段落）"),
             ("{ANCHOR}", "该小组的 anchor 实体名"), ("{ENTITIES}", "该小组的全部实体，anchor 在最前，每行 `- 实体名`"),
             ("{GROUP_TRIPLES}", "主语或宾语属于该小组的三元组，不带编号")])
    M += ["### (b) Region 批量 refine（`resources/prompts/batch-v3-direct.yaml`）", "", "每个 region 调用一次；回复无法解析时最多再问 2 次。", ""] + par_lines(*G["b"][2:]) + one("b")
    M += ph([("{TRIPLES}", "该 region 的全部三元组，关系取写到当前为止的图"), ("{PASSAGES}", "与 (a) 相同的 region 段落"),
             ("{QUERIES}", "该 region 去重后的全部合成问题，每行 `[Qk] 问题`；只给问题，不给答案和缺陷类型"),
             ("{MAX_EDITS}", "min(240, max(30, n))，n 是该 region 的问题数（对核对过的全部请求都成立）")])
    M += ["### (c) old_fact 判断（`resources/prompts/edit-v1.yaml`）", "",
          "用在两处，prompt 相同：replace 操作删除旧三元组之前；insert 落在已有边上、关系又不同的时候（第 3 节）。回复无法解析时最多再问 2 次。", ""] + par_lines(*G["c"][2:]) + one("c")
    M += ph([("{QUESTION}", "该改动对应的合成问题；QCover w/o Query Synthesis 中为空字符串"),
             ("{EDIT}", "`Insert the fact: (主语, 关系, 宾语)`，填的是图里**现有的旧三元组**，不是新三元组。也就是问：如果把旧事实插入图中，段落是否支持"),
             ("{PASSAGES}", "该 region 的全部段落，带 `[Pk]` 编号")])
    M += ["判定为 “correct” 表示旧事实成立；其余结果（“incorrect”、“unknown”、无法解析）都按旧事实不成立处理。", ""]
    M += ["### (d) QCover w/o Query Synthesis 的 refine（`resources/prompts/batch-v3-direct-noq2.yaml`）", "", "每个 region 调用一次。", ""] + par_lines(*G["d"][2:]) + one("d")
    M += ph([("{TRIPLES}", "同 (b)"), ("{PASSAGES}", "region 的段落，按区域内实体度数降序排列，上限 1500 词（与 (b) 的差别见 `wo_query_synthesis_setup.md`）"),
             ("{MAX_EDITS}", "与 QCover 同一 region 的上限相同")])
    c, k = G["e"][0], X["dr_kinds"]
    M += ["### (e) DeepRefine（prompt 版）", "",
          "来源：`third_party/DeepRefine/autorefiner/src/rag_server/deeprefine_prompt.py`（官方仓库 commit 41e6868，未修改）。每题是一个连续的多轮对话：一条 system 消息，之后各阶段的说明都放在 user 消息里。发送前去掉首尾空白。", ""] + par_lines(*G["e"][2:])
    M += ["按最后一轮分：首次判断 %d，扩展后再判断 %d，归因 %d，动作 %d，格式重试 %d（这里核对的是四次运行的全部请求，格式重试从未触发）。" % tuple(k[t] for t in ("judge", "expand", "abduct", "action", "retry")), ""]
    for title, names in (("**System 消息**（`REAFINER_JUDGEMENT_SYSTEM_PROMPT`）", ["REAFINER_JUDGEMENT_SYSTEM_PROMPT"]),
                         ("**第 1 轮：可答性判断**（`REAFINER_JUDGEMENT_USER_PROMPT`）", ["REAFINER_JUDGEMENT_USER_PROMPT"]),
                         ("**第 2、3 轮：扩展子图后再判断**（`REAFINER_EXPANDED_JUDGEMENT_USER_PROMPT`）", ["REAFINER_EXPANDED_JUDGEMENT_USER_PROMPT"]),
                         ("**归因**（一条 user 消息：`REAFINER_ERROR_ABDUCTION_SYSTEM_PROMPT` + 空行 + `REAFINER_ABDUCTION_USER_PROMPT`）", ["REAFINER_ERROR_ABDUCTION_SYSTEM_PROMPT", "REAFINER_ABDUCTION_USER_PROMPT"]),
                         ("**动作生成**（一条 user 消息：`REAFINER_KG_REFINEMENT_ACTION_SYSTEM_PROMPT` + 空行 + `REAFINER_ACTION_USER_PROMPT`）", ["REAFINER_KG_REFINEMENT_ACTION_SYSTEM_PROMPT", "REAFINER_ACTION_USER_PROMPT"]),
                         ("**格式重试**（回复无法解析时追加，最多 2 次；`deeprefine.py` 的 `_FORMAT_RETRY_PROMPT`）", ["_FORMAT_RETRY_PROMPT"])):
        M += [title, ""] + block("\n\n".join(c[x].strip() for x in names))
    M += ph([("{question}", "seen 一半中的一道 benchmark 问题"),
             ("{triples_string}", "第 1 轮：检索到的三元组（最多 10 条）；之后各轮：只填新增的三元组。每行 `主语  关系  宾语`，用两个空格分隔"),
             ("{original_text}", "该题自带的原文（见第 2.1 节），去掉标题，各句或各段之间空一行")])
    M += ["### (f) GraphRefine 复现（`experiments/graphrefine.py` 的 `PROMPT`）", "", "取自 GraphRefine 论文 Figure 10。每条三元组调用一次，只有一条 user 消息，没有 system 消息。", ""] + par_lines(*G["f"][2:]) + block(G["f"][1])
    M += ph([("$TEXT$", "抽出该三元组的来源段落（`标题: 正文`），多段按语料顺序用空行连接，最多 8000 字符"), ("$TRIPLE$", "`['头实体', '关系', '尾实体']`")])
    return M


def section_baselines(D, R):
    st = D["2wiki"]["settings"]
    assert all({k: v for k, v in D[d]["settings"].items()} == st for d in DS)
    op = lambda d, o, r: D[d]["w"][(o, r)]  # noqa: E731
    bar = "|---|---|---|---|---|"
    names = "| | %s |" % " | ".join(TITLE[d] for d in DS)
    M = ["## 2. Baseline 的复现设置", "", "### 2.1 DeepRefine（prompt 版）", "", "| 项 | 设置 |", "|---|---|",
         "| 代码 | 官方仓库 commit 41e6868 的 `DeepRefine` 类；运行脚本 `experiments/deeprefine_full.py` |",
         "| 模型 | DeepSeek-V4.1-Flash（DeepInfra），不微调 |",
         "| 解码 | temperature 0，关闭 reasoning（`reasoning_effort: none`） |",
         "| 输出上限 | 判断 256 token；归因 2048；动作 2048 |",
         "| 动作集合 | insert_edge(主语, 关系, 宾语)；delete_edge(主语, 关系, 宾语)，执行时只用主语和宾语；replace_node(旧实体, 新实体) |",
         "| 每题动作上限 | 最多执行前 %d 个（prompt 中写的是 10 个以内） |" % st["max_actions"],
         "| 检索与扩展 | 第 1 轮按向量相似度取 top-%d 条三元组；判断为不可答时扩展，连第 1 轮最多 %d 轮，累计上限依次为 %s 条。扩展时先加当前子图的 1 跳邻边，不足再从全图补，都按与问题的相似度排序 |" % (
             st["base_top_k"], st["max_hops"], " / ".join(map(str, st["max_triple_num_by_step"]))),
         "| 提前结束 | 第 1 轮就判断为可答时，不归因、不改图 |",
         "| 动作过滤 | 全部关闭（与官方评测脚本相同）：不要求实体出现在原文中，不跳过泛化宾语或冲突关系 |",
         "| 格式重试 | 最多 %d 次 |" % st["max_format_retry"],
         "| 处理的问题 | seen 一半的全部问题：%s。按文件顺序逐题处理，后一题在前一题改过的图上进行 |" % "，".join("%s %d" % (TITLE[d], D[d]["q"]) for d in DS),
         "| 每题的输入 | 问题；检索到的三元组；该题自带的原文：2Wiki、HotpotQA 为题目的候选段落（通常 10 段），MuSiQue 为 20 段，LoCoMo 为标注的证据对话轮次（%d / %d 题只有 1–2 轮）。不给答案 |" % (
             D["locomo"]["chunks"][1] + D["locomo"]["chunks"][2], D["locomo"]["q"]),
         "| 在已有边上插入 | 不做任何改动（DeepRefine 原有行为） |", "",
         "实际执行的动作：", "", names, bar,
         "| 插入：新增边 / 已有边，无改动 | %s |" % " | ".join("%d / %d" % (op(d, "insert_edge", "added"), op(d, "insert_edge", "noop_existing_edge")) for d in DS),
         "| 删除：成功 / 边不存在 | %s |" % " | ".join("%d / %d" % (op(d, "delete_edge", "deleted"), op(d, "delete_edge", "noop_missing_edge")) for d in DS),
         "| 节点替换：成功 / 节点不存在 | %s |" % " | ".join("%d / %d" % (op(d, "replace_node", "replaced"), op(d, "replace_node", "noop_missing_node")) for d in DS),
         "| 没有执行任何动作的题 | %s |" % " | ".join("%d" % D[d]["none"] for d in DS), "",
         "与原论文（arXiv 2605.10488 v2）和官方代码的差别：", "",
         "1. **模型**：原论文用 GRPO 训练的 DeepRefine-4B / 8B（基座 Qwen3-4B-Instruct、Qwen3-8B，奖励为精炼前后的 F1 之差）。我们用同一套 prompt 和流程，由未经训练的 DeepSeek-V4.1-Flash 执行。",
         "2. **用哪些问题精炼**：原论文用贪心最大覆盖从 benchmark 问题中选一个子集。我们用 seen 一半的全部问题，不做选择。",
         "3. **评测划分**：原论文的主结果在全部 benchmark 问题上评测，其中包含用来精炼的问题（另有一个留出问题的实验）。我们把精炼用过的 seen 和没用过的 unseen 分开报告。",
         "4. **新边的向量**：官方代码给新插入的边编码时用的是查询侧的编码方式，与原图的边不同。我们改用与原图的边相同的编码方式。",
         "5. **清理检索索引**：replace_node 删除旧节点后，官方代码有时把该节点的边留在边表和向量索引里。评测前我们删掉这些图中已不存在的条目（%s），图本身不变。" % "，".join("%s %d 条" % (TITLE[d], D[d]["gone"]) for d in DS),
         "6. **相同之处**：prompt、动作集合、top-10、3 轮、10 / 30 / 50 的上限、每题 5 个动作、动作过滤全部关闭，都与官方评测脚本 `benchmark/autograph/benchmarking_graph_refiner.py` 一致。"
         "原论文正文里没有找到轮数、每轮三元组数和动作上限的具体值，这里以官方脚本为准。", "",
         "原论文的信息来自其 arXiv HTML 版；附录 G、H 没有逐字核对，引用前请再看一眼原文。", "",
         "### 2.2 GraphRefine（prompt 版）", "", "| 项 | 设置 |", "|---|---|",
         "| 代码 | `experiments/graphrefine.py`，沿用 GraphJudge（commit 0ae5913）“每条三元组一个 prompt、一次调用”的流程 |",
         "| 模型 | DeepSeek-V4.1-Flash（DeepInfra），不微调 |", "| 解码 | temperature 0，关闭 reasoning（`reasoning_effort: none`） |", "| 输出上限 | 512 token |",
         "| 操作集合 | KEEP 保留；DELETE 删除；FIX 更正含义；REWRITE 改写表达。没有新增三元组的操作 |",
         "| 处理范围 | 原图中两端实体不同的每条关系三元组，各调用一次：%s。自环不处理，原样保留（依次 %s 条） |" % ("，".join("%s %d" % (TITLE[d], R[d]["n"]) for d in DS), " / ".join(str(R[d]["loops"]) for d in DS)),
         "| 每次调用的输入 | 一条三元组和抽出它的来源段落，最多 8000 字符（因超长被截断的三元组依次 %s 条）。不使用任何 benchmark 问题 |" % " / ".join(str(R[d]["cut"]) for d in DS),
         "| 写回 | 所有判断都基于原图，全部完成后一次写回。输出的实体名与已有实体完全相同就对应到该实体，否则新建实体 |",
         "| 冲突处理 | 图中每个有向实体对只存一条边。输出的实体对已被保留的三元组或更早的输出占用时，丢弃该输出（%s） |" % "，".join("%s %d 条" % (TITLE[d], R[d]["wb"]["counts"].get("dropped_pair_held", 0)) for d in DS),
         "| 无法解析的回复 | 该三元组保持不变（依次 %s 条） |" % " / ".join(str(R[d]["ops"]["unparsed"]) for d in DS), "",
         "各操作的数量：", "", names, bar]
    M += ["| %s | %s |" % (o, " | ".join("%d (%.1f%%)" % (R[d]["ops"][o], 100 * R[d]["ops"][o] / R[d]["n"]) for d in DS)) for o in ("KEEP", "DELETE", "FIX", "REWRITE")]
    M += ["", "与原论文（Kim et al., ACL 2026）的差别：", "",
          "1. **模型**：原论文用 LoRA 微调 Llama-2-7B，训练数据是按四种操作合成的三元组。我们只用它的 refiner prompt（Figure 10），由未经微调的 DeepSeek-V4.1-Flash 执行。",
          "2. **代码**：写回规则（公式 11–13）由我们实现，调用流程沿用 GraphJudge。",
          "3. **输入的图**：原论文精炼的图由 GraphJudge 的文本去噪模块配合 LLM 抽取，数据集为 GenWiki、DocRED、SciERC、CDR。我们精炼的是本文四个问答数据集的原图。",
          "4. **评测**：原论文直接评测三元组质量（G-BLEU、G-ROUGE、G-BERTScore、GenRES）。我们评测下游问答的 F1。",
          "5. **我们补充的规则**：来源段落的 8000 字符上限、实体名到节点的对应、实体对冲突时的处理、自环不处理。", ""]
    return M


def section_linked(K):
    BA, SE, A2 = "src/qcover/refine/batch.py", "src/qcover/refine/single_edge.py", "experiments/action_v2.py"
    W = lambda d, v: K[d]["why"][("replace", v)]  # noqa: E731
    allw = lambda d: sum(x for (a, _b), x in K[d]["why"].items() if a == "replace")  # noqa: E731
    tot = lambda d: K[d]["c"]["merge"] + K[d]["c"]["replace"]  # noqa: E731
    row = lambda name, f: "| %s | %s |" % (name, " | ".join(f(d) for d in DS))  # noqa: E731
    share = lambda d, o: "%d (%.1f%%)" % (K[d]["c"][o], 100 * K[d]["c"][o] / tot(d))  # noqa: E731
    return ["## 3. Insertion into a linked entity pair", "",
            "### 处理规则", "", "图中每个有向实体对（主语 → 宾语）只存一条边。insert 通过格式和证据句检查后，按下面的顺序处理：", "",
            "1. **关系相同**：任一方向上已有边，且新关系与其中一个旧关系相同，则不写入。比较前先归一化：转小写，下划线和连字符换成空格，去掉开头的 was / is / has 等，去掉结尾的介词，再做词干化。",
            "2. **同一方向已有边，关系不同**：用 1(c) 的 prompt 判断旧三元组是否有段落支持，给的是该改动对应的问题和该 region 的全部段落。",
            "   - 判定 “correct”：**合并**，关系改为 `旧关系; 新关系`。",
            "   - 其他判定（“incorrect”、“unknown” 或无法解析）：**覆盖**，关系改为新关系。",
            "3. **只有反方向有边，关系不同**：直接按新方向新增一条边，反方向的边不动，不做判断。",
            "4. **两个方向都没有边**：新增边。", "",
            "合并或覆盖之后，这条边的文本重新编码，并在原编号下更新边向量和索引。", "", "### 代码位置", "",
            "- 分支入口：%s（`_apply_v3`）；两个方向的检查：%s（`_pair_state`）。" % (loc(BA, 'if edit["op"] == "insert":'), loc(BA, "def _pair_state")),
            "- 关系归一化和比较：%s（`rel_strict`）、%s（`rel_loose`）、%s（`same_relation`）。" % tuple(loc(BA, "def %s(" % x) for x in ("rel_strict", "rel_loose", "same_relation")),
            "- 覆盖或合并：%s；写入关系并更新向量：%s（`_se_set_relation`）。" % (loc(SE, "rel2 = new if wrong"), loc(SE, "def _se_set_relation")),
            "- 判断条件（不是 “correct” 就算错）：%s。四个主实验都以 `existing_pair = \"merge\"` 运行（见各运行的 `run.json`）。" % loc(A2, 'return judge(question, triple, chunk) != "correct"'), "",
            "### 主实验中的数量", "", "| 通过检查的 insert | %s |" % " | ".join(TITLE[d] for d in DS), "|---|---|---|---|---|",
            row("新增边", lambda d: "%d" % K[d]["c"]["added"]), row("关系相同，不写入", lambda d: "%d" % K[d]["c"]["noop_synonym"]),
            row("已有边：合并", lambda d: share(d, "merge")), row("已有边：覆盖", lambda d: share(d, "replace")),
            row("覆盖的判定：incorrect / unknown / 其他", lambda d: "%d / %d / %d" % (W(d, "incorrect"), W(d, "unknown"), allw(d) - W(d, "incorrect") - W(d, "unknown"))), "",
            "百分比以合并与覆盖之和为分母。四个数据集合计，%.1f%% 的覆盖由 “unknown” 触发。" % (100 * sum(W(d, "unknown") for d in DS) / sum(allw(d) for d in DS))
            + "“其他”指判定无法解析，或同一旧三元组在日志中有多次判定、最后一次与触发覆盖的那次不同。", "",
            "### 可直接写进论文的描述", "",
            "> The graph stores at most one edge per ordered entity pair. An inserted triple is skipped if its two entities are already linked, in either direction, by the same relation after normalization. "
            "If the existing edge in the same direction carries a different relation, an LLM judge checks whether the source passages of the region support the existing triple. "
            "If they do, the two relations are merged into one label (“old; new”); otherwise, i.e., when the passages contradict the existing triple or are insufficient to verify it, the new relation overwrites the old one. "
            "In both cases, the embedding of the edge is recomputed.", ""]


def section_tests(res, cells, same):
    cols = ("pooled",) + DS
    head = "| %s | 四个数据集合并 | " + " | ".join(TITLE[d] for d in DS) + " |"
    bar = "|---|---|---|---|---|---|"
    M = ["## 4. 显著性检验（Table 1 的六个检索设置）", "",
         "- 方法与论文相同：逐题配对，10,000 次随机变号的置换检验，双侧，种子 2026。",
         "- 每格是 ΔF1（百分点），括号里是 p 值。ΔF1 = QCover − 对方，正数表示 QCover 更高；粗体表示 p < 0.05。p 值没有做多重比较校正。",
         "- “合并”把四个数据集的题放在一起检验，每题一个配对，所以 ΔF1 是按题平均。seen、unseen 分别有 %d、%d 题（topN 10 的四个设置；HotpotQA 有 4 题因读者调用失败按 Table 1 的规则剔除）。" % tuple(res[("DeepRefine", h, "ToG", "pooled")][0] for h in ("seen", "unseen")),
         "- 核对：用到的 F1 与 Table 1 的 csv 逐格一致（%d 格）；QCover vs DeepRefine 的各数据集结果与 DeepRefine 重跑报告中的检验一致（%d 项）。" % (cells, same), ""]
    for o in ("DeepRefine", "GraphRefine"):
        for h in ("unseen", "seen"):
            M += ["### QCover vs %s，%s" % (o, h), "", head % "检索设置", bar]
            M += ["| %s | %s |" % (s, " | ".join(md_cell(res[(o, h, s, d)]) for d in cols)) for s in SETTINGS] + [""]
    sg = lambda o, h, d, up: sum(res[(o, h, s, d)][2] < 0.05 and (res[(o, h, s, d)][1] > 0) == up for s in SETTINGS)  # noqa: E731
    M += ["六个设置中显著的个数（QCover 更高 / 对方更高）：", "", head % "比较", bar]
    M += ["| vs %s，%s | %s |" % (o, h, " | ".join("%d / %d" % (sg(o, h, d, True), sg(o, h, d, False)) for d in cols)) for o in ("DeepRefine", "GraphRefine") for h in ("unseen", "seen")]
    T = ["\\begin{table*}[t]", "\\centering", "\\small", "\\begin{tabular}{llccccc}", "\\toprule", "Split & Retrieval setting & Pooled & %s \\\\" % " & ".join(TITLE[d] for d in DS)]
    for o in ("DeepRefine", "GraphRefine"):
        T += ["\\midrule", "\\multicolumn{7}{l}{\\textit{QCover vs.\\ %s}} \\\\" % o]
        for h in ("unseen", "seen"):
            T += ["%s & %s & %s \\\\" % (h.capitalize() if i == 0 else "", s, " & ".join(tex_cell(res[(o, h, s, d)]) for d in cols)) for i, s in enumerate(SETTINGS)]
            T += ["\\addlinespace"] if h == "unseen" else []
    T += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Paired permutation tests (10,000 random sign flips, two-sided) for the six retrieval settings of Table~1. Each cell shows the F1 difference between QCover and the baseline in percentage points, with the $p$-value in parentheses. "
          "Positive values favor QCover; bold marks $p<0.05$. \\emph{Pooled} tests all questions of the four datasets together. The $p$-values are not corrected for multiple comparisons.}",
          "\\label{tab:significance}", "\\end{table*}"]
    return M + ["", "### 附录用的 LaTeX 表（需要 `booktabs`）", "", "```latex"] + T + ["```", ""]


def section_seen():
    M = ["## 5. Table 4 中 DeepRefine 的 triples seen 和 entities seen", "",
         "`reports/paper/insight3_coverage.md` 确实是从新的重跑 `runs/deeprefine_full/` 生成的，不需要重算。依据：统计结果里记录的运行目录就是新运行的目录，调用数也与新运行的日志一致。", "",
         "| | 2Wiki | HotpotQA |", "|---|---|---|"]
    I = {d: json.loads((RUNS / "paper" / "insight3_coverage_rerun" / ("%s.json" % d)).read_text(encoding="utf-8")) for d in ("2wiki", "hotpotqa")}
    doc = (PAPER / "insight3_coverage.md").read_text(encoding="utf-8")
    for d, x in I.items():
        assert REPO / x["q"]["run"] == DR[d] and x["q"]["run"] in doc, x["q"]["run"]
        assert x["q"]["seen"]["calls"] == len({r["request_key"] for r in jsonl(DR[d] / "llm_attempts.jsonl") if r["status"] == "ok"})

    def pc(a, b):
        s = "%.2f%%" % (100 * a / b)
        assert "%d / %d（%s）" % (a, b, s) in doc, (a, b, s)
        return "**%s**（%d / %d）" % (s, a, b)
    for name, f in (("DeepRefine triples seen", lambda x: pc(x["q"]["seen"]["triples"], x["m"])), ("DeepRefine entities seen", lambda x: pc(x["q"]["seen"]["entities"], x["entities"])),
                    ("对照：QCover triples seen", lambda x: pc(x["ours"]["seen"]["triples"], x["m"])), ("对照：QCover entities seen", lambda x: pc(x["ours"]["seen"]["entities"], x["entities"])),
                    ("DeepRefine 运行目录", lambda x: "`%s`" % x["q"]["run"])):
        M.append("| %s | %s |" % (name, " | ".join(f(x) for x in I.values())))
    return M + ["", "“seen” 指出现在该运行任一次调用的 prompt 里的原图三元组（去重）；实体是这些三元组的端点。分母是原图去掉自环后的关系三元组数和实体数。", ""]


def report():
    res, cells, same = tests()
    G, X = prompts()
    assert set(X["lim"]) == {True} and set(X["insert_text"]) == {True}, X
    assert X["dr_kinds"]["retry"] == 0 and G["e"][2] == sum(len({r["request_key"] for r in jsonl(DR[d] / "llm_attempts.jsonl") if r["status"] == "ok"}) for d in DS)
    assert 2 * 1972 - sum(res[("DeepRefine", h, "ToG", "pooled")][0] for h in ("seen", "unseen")) == 4
    M = ["# 论文附录材料", "",
         "生成：`experiments/appendix_handoff.py`（只读日志、调用缓存和评测输出，不调用 API，费用 $0）。", "",
         "内容：1. prompt 原文；2. 两个 baseline 的复现设置；3. 插入到已有边的实体对；4. 显著性检验；5. Table 4 的 DeepRefine 数字。", "",
         "**写论文前请先看这三点**", "",
         "1. 插入到已有边时，只要旧事实的判定不是 “correct” 就覆盖旧关系，**包括 “unknown”（段落信息不足）**。论文里不能只写“旧关系与段落矛盾时覆盖”。数字见第 3 节。",
         "2. DeepRefine 的 prompt 里写的是 “within 10 actions”，代码最多执行前 5 个。附录同时列出 prompt 和上限时要说明这一点。",
         "3. LoCoMo 上给 DeepRefine 的原文是该题标注的证据对话轮次，没有干扰内容；其余三个数据集给的是该题的全部候选段落。", ""]
    M += section_prompts(G, X) + section_baselines(dr_counts(), gr_counts()) + section_linked(linked()) + section_tests(res, cells, same) + section_seen()
    REP.write_text("\n".join(M), encoding="utf-8")
    (OUT / "tests.json").write_text(json.dumps({"|".join(k): v for k, v in res.items()}, indent=1), encoding="utf-8")
    print(REP, "cells", cells, "tests", same, dict(X["dr_kinds"]))


def main():
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    c = sys.argv[1] if len(sys.argv) > 1 else "all"
    if c == "scores":
        return scores(sys.argv[2])
    if c == "all":
        for ds in DS:
            subprocess.run([sys.executable, __file__, "scores", ds], check=True, env=dict(os.environ, DQ_SETTING=ds))
    report()


if __name__ == "__main__":
    main()
