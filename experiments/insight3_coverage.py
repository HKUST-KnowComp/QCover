"""Insight 3: how much of the corpus / KG the benchmark's gold passages cover, how much of the KG each refiner saw,
and where the accepted changes land (offline: run records, the call cache's stored requests, data files; no API call).

    PYTHONPATH=src:third_party:experiments python experiments/insight3_coverage.py [run|report]

Datasets: 2wiki (Q-Refine = (Q-dev), Ours = V4-500-cap), HotpotQA (Q-Refine = (Q-A), Ours = V4-472).
KG triples = the original KG's relation edges between entities, self-loops dropped, one per directed (head, tail)
pair (qcover.io.graph 口径 A; legacy DiGraph: one relation per pair): their number is w(E) of §3 (2wiki 38,600,
HotpotQA 42,248). Entities = the original KG's entity nodes.
1. Gold passages: corpus = the retrieval data's text_dict ("Title: text"); a bench question's gold paragraphs = the
   context paragraphs named by its supporting_facts; each is matched to the corpus passage equal to "title: sentences"
   (sentences joined by a space or by nothing; also the title with commas as spaces, as the KG input wrote it;
   whitespace-normalised), else to the passages whose text starts with "title:". Question sets: all bench questions,
   and the half refined by Q-Refine (2wiki dev 500, HotpotQA A 472). Triples from gold passages = KG triples whose
   provenance (qcover.refine.passages.TripleSources: the passages the AutoSchemaKG extraction record says the triple
   was extracted from) contains a gold passage.
2. What the refiner saw. Q-Refine: every call of the run (DeepRefine's judge / expansion / abduction / refinement
   conversation; the request read back from the call cache by its request_key); the KG context lines ("Knowledge Graph
   (KG) context:" and every "Additional Knowledge Graph (KG) context:" block, one "head  relation  tail" per line) of
   all its user messages; union over all refine questions and all hops. Ours: every refine call of the run (prompt
   batch-v3-direct; "[Tk] subject | relation | object" lines: the region's induced triples and hub triples); union over
   all batches. A line is matched to an original KG triple by (head name, relation, tail name), else by (head name, tail
   name) when the relation shown holds the original relation as one of its "; "-joined parts (a relation merged by an
   earlier refine), else by (head name, tail name) alone (one triple per directed pair; the relation shown can differ
   from the pickle's); a name holding a line break continues on the next prompt line (leading whitespace), joined back;
   lines matching no original triple (self-loops, triples added by earlier refines, ...) are counted apart. Entities =
   the endpoints of the matched triples. Units: questions (Q-Refine) / batches (Ours).
3. Accepted changes: the run's changes/*.jsonl (net difference of the refined KG from the original: added / removed
   edges, relation changes, removed nodes); entities = their endpoints' node keys that are original KG entities.
Output: runs/paper/insight3_coverage/<dataset>.json, reports/paper/insight3_coverage.md. Numbers only.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import deeprefine_runs as DRR  # noqa: E402

RUNS = REPO / "runs"
OUT = DRR.out(RUNS / "paper" / "insight3_coverage")
REP = config.reports_dir() / "paper" / "insight3_coverage.md"
CACHE = RUNS / "cache" / "chat"
TITLE = {"2wiki": "2wiki", "hotpotqa": "HotpotQA"}
SETUP = {
    "2wiki": dict(q_label="(Q-dev)", ours_label="V4-500-cap", half="dev 500", rest="test 500",
                  q_run=DRR.run_dir("2wiki"),
                  ours_run=RUNS / "v4cap" / "2wiki" / "V4c" / "runs" / "V4c"),
    "hotpotqa": dict(q_label="(Q-A)", ours_label="V4-472", half="A 472", rest="B 472",
                     q_run=DRR.run_dir("hotpotqa"),
                     ours_run=RUNS / "heldout" / "hotpotqa" / "V4-472" / "V4d" / "runs" / "V4d"),
}


def _lit(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def _jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def ws(s):
    return re.sub(r"\s+", " ", str(s)).strip()


# ---------------------------------------------------------------- data
def bench(ds):
    """-> (questions, ids of the refined half)."""
    if ds == "2wiki":
        qs = json.load(open(config.data_root() / "benchmarks" / "2wikimultihopqa.json", encoding="utf-8"))
        half = set(json.loads((RUNS / "refine" / "two_level" / "bench_split.json").read_text(encoding="utf-8"))["dev"])
    elif ds in ("musique", "locomo"):                     # the 1000-question files, A = the half (Q-A) refined
        qs = _jsonl(config.data_root() / "benchmarks" / ("%s_1000.jsonl" % ds))
        half = set(json.loads((RUNS / ds / "split.json").read_text(encoding="utf-8"))["A"])
    else:
        qs = json.load(open(config.data_root() / "benchmarks" / "hotpotqa_944.json", encoding="utf-8"))
        half = set(json.loads((RUNS / "heldout" / "hotpotqa" / "split.json").read_text(encoding="utf-8"))["A"])
    assert half <= {q["_id"] for q in qs}
    return qs, half


def kg_triples(ds):
    """Original KG: entities, names, and its triples {(head key, tail key): relation} (self-loops dropped)."""
    from qcover.io import datasets
    st = datasets.load_store(ds)
    ent = set(st.entity_ids)
    name = dict(zip(st.entity_ids, st.entity_names))
    tri = {}
    for h, r, t in st.relations:
        if h == t:
            continue
        assert h in ent and t in ent
        tri[(h, t)] = r
    m = float(datasets.load(ds).meta["m_weighted"])
    assert len(tri) == m, (len(tri), m)
    return dict(ent=ent, name=name, tri=tri, m=m)


# ---------------------------------------------------------------- 1. gold passages
def gold(ds, K):
    from qcover.generate import text_grounded as T
    from qcover.io import data as qdata
    from qcover.refine.passages import TripleSources
    data = qdata.load_retrieval_data(ds)
    text = data["text_dict"]
    by_text = {}
    for k, v in text.items():
        by_text.setdefault(ws(v), []).append(k)
    titled = sorted(((ws(v), k) for k, v in text.items()))
    qs, half = bench(ds)
    how = Counter()
    g_all, g_half = set(), set()

    def by_title(t):
        """corpus passages "t: ..." (title with or without the commas the KG input replaced by spaces)."""
        out = []
        for tt in dict.fromkeys((ws(t), ws(t.replace(",", " ")))):
            import bisect
            i = bisect.bisect_left(titled, (tt + ":", ""))
            while i < len(titled) and titled[i][0].startswith(tt + ":"):
                out.append(titled[i][1])
                i += 1
        return list(dict.fromkeys(out))
    for q in qs:
        ctx = {t: s for t, s in _lit(q["context"])}
        for t in dict.fromkeys(t for t, _i in _lit(q["supporting_facts"])):
            ss = ctx.get(t, [])
            c = []
            for tt in dict.fromkeys((t, t.replace(",", " "))):
                for body in dict.fromkeys((" ".join(ss), "".join(ss))):
                    c += by_text.get(ws("%s: %s" % (tt, body)), [])
            c = list(dict.fromkeys(c))
            if c:
                how["text_equal"] += 1
            else:
                c = by_title(t)
                how["title_only" if c else "unmatched"] += 1
                if len(c) > 1:
                    how["title_only_several"] += 1
            g_all.update(c)
            if q["_id"] in half:
                g_half.update(c)
    ts = TripleSources(data, dataset=ds)
    kg = data["KG"]
    src = {}
    for (u, v), s in zip(ts.edge_list, ts.sources):
        if u != v and (u, v) in K["tri"]:
            src[(u, v)] = set(s)
    no_src = sum(1 for k in K["tri"] if not src.get(k))
    assert set(src) == set(K["tri"]), (len(src), len(K["tri"]))
    del kg
    return dict(passages=len(text), gold_all=len(g_all), gold_half=len(g_half), match=dict(how),
                bench=len(qs), half=len(half),
                tri_gold_all=sum(1 for s in src.values() if s & g_all), tri_gold_half=sum(1 for s in src.values() if s & g_half),
                tri_no_source=no_src)


# ---------------------------------------------------------------- 2. what the refiner saw
class Matcher:
    def __init__(self, K):
        self.K = K
        self.by_name = {}
        for (h, t), r in K["tri"].items():
            self.by_name.setdefault((ws(K["name"][h]), ws(r), ws(K["name"][t])), set()).add((h, t))
        self.pair = {}
        for (h, t), r in K["tri"].items():
            self.pair.setdefault((ws(K["name"][h]), ws(K["name"][t])), set()).add((h, t))

    def match(self, parts_list):
        """parts_list: candidate (head, relation, tail) splits of one line -> (set of original triples, how) or
        (None, None); how = "full" (head, relation, tail names), "merged" (the original relation is one of the shown
        relation's "; " parts) or "pair" (head and tail names only)."""
        for h, r, t in parts_list:
            got = self.by_name.get((ws(h), ws(r), ws(t)))
            if got:
                return got, "full"
        for h, r, t in parts_list:
            cand = self.pair.get((ws(h), ws(t)))
            if cand:
                rs = {ws(x) for x in str(r).split(";")}
                got = {e for e in cand if ws(self.K["tri"][e]) in rs}
                if got:
                    return got, "merged"
        for h, r, t in parts_list:
            cand = self.pair.get((ws(h), ws(t)))
            if cand:
                return set(cand), "pair"
        return None, None


def splits(line, sep):
    """Every way to cut a line into (head, relation, tail) at `sep`."""
    p = line.split(sep)
    if len(p) < 3:
        return []
    out = []
    for i in range(1, len(p) - 1):
        for j in range(i + 1, len(p)):
            out.append((sep.join(p[:i]), sep.join(p[i:j]), sep.join(p[j:])))
    return out


def request(key):
    return json.loads((CACHE / key[:2] / (key + ".json")).read_text(encoding="utf-8"))["request"]


def q_lines(msgs):
    """DeepRefine KG context lines of a conversation's user messages."""
    out = []
    for m in msgs:
        if m["role"] != "user":
            continue
        on = False
        for line in m["content"].splitlines():
            if line.startswith("Knowledge Graph (KG) context:"):
                on = True
                line = line[len("Knowledge Graph (KG) context:"):].strip()
                if not line:
                    continue
            elif line.startswith("Additional Knowledge Graph (KG) context:"):
                on = True
                continue
            if on:
                if not line.strip() or line.startswith("Using the original question"):
                    on = False
                    continue
                if out and line[:1].isspace():           # a name holding a line break: continuation
                    out[-1] += " " + line
                else:
                    out.append(line)
    return out


TK = re.compile(r"^\[T\d+\] (.*)$")


def ours_lines(msgs):
    out = []
    for m in msgs:
        if m["role"] != "user":
            continue
        on = False
        for line in m["content"].splitlines():
            g = TK.match(line)
            if g:
                out.append(g.group(1))
                on = True
            elif on and line.strip() and line[:1].isspace():   # a name holding a line break: continuation
                out[-1] += " " + line
            else:
                on = False
    return out


def seen(run, kind, M):
    att = _jsonl(run / "llm_attempts.jsonl")
    keys = list(dict.fromkeys(a["request_key"] for a in att if a.get("status") == "ok"))
    lines = set()
    missing = 0
    for k in keys:
        try:
            msgs = request(k)["body"]["messages"]
        except FileNotFoundError:
            missing += 1
            continue
        lines.update(q_lines(msgs) if kind == "q" else ours_lines(msgs))
    sep = "  " if kind == "q" else " | "
    added = {(ws(r["head"]), ws(r["relation"]), ws(r["tail"])) for r in _jsonl(run / "changes" / "added_edges.jsonl")}
    added |= {(ws(r["head"]), ws(r["after"]), ws(r["tail"])) for r in _jsonl(run / "changes" / "relation_changed.jsonl")}
    tri, unmatched, how = set(), 0, Counter()
    for line in lines:
        cand = splits(line, sep)
        got, h = M.match(cand)
        if got:
            tri |= got
            how[h] += 1
        else:
            unmatched += 1
            if any(ws(a) == ws(c) for a, _b, c in cand):
                how["unmatched_self_loop"] += 1
            elif any((ws(a), ws(b), ws(c)) in added for a, b, c in cand):
                how["unmatched_added_by_run"] += 1
            else:
                how["unmatched_other"] += 1
    ents = {x for e in tri for x in e}
    queries = _jsonl(run / "queries.jsonl")
    return dict(units=len(queries), calls=len(keys), attempts=len(att), attempts_ok=sum(a.get("status") == "ok" for a in att),
                calls_in_queries=sum(int(q.get("llm_calls") or 0) for q in queries), cache_missing=missing, lines=len(lines),
                unmatched_lines=unmatched, match_how=dict(how), triples=len(tri), entities=len(ents), tri_set=tri)


# ---------------------------------------------------------------- 3. accepted changes
def changes(run, K):
    c = run / "changes"
    ents, new = set(), set()
    n = {}
    for f in ("added_edges", "removed_edges", "relation_changed"):
        rows = _jsonl(c / ("%s.jsonl" % f))
        n[f] = len(rows)
        for r in rows:
            for k in (r.get("head_key"), r.get("tail_key")):
                (ents if k in K["ent"] else new).add(k)
    rows = _jsonl(c / "removed_nodes.jsonl")
    n["removed_nodes"] = len(rows)
    for r in rows:
        (ents if r.get("key") in K["ent"] else new).add(r.get("key"))
    n["added_nodes"] = len(_jsonl(c / "added_nodes.jsonl"))
    return dict(counts=n, entities=len(ents), new_endpoints=len(new - {None}), ent_set=ents)


# ---------------------------------------------------------------- run / report
def run_ds(ds):
    from chain_check import NetGuard
    s = SETUP[ds]
    with NetGuard() as g:
        K = kg_triples(ds)
        out = dict(ds=ds, m=K["m"], entities=len(K["ent"]), gold=gold(ds, K))
        M = Matcher(K)
        for role, kind in (("q", "q"), ("ours", "ours")):
            sw = seen(s[role + "_run"], kind, M)
            ch = changes(s[role + "_run"], K)
            out[role] = dict(run=str(s[role + "_run"].relative_to(REPO)), seen={k: v for k, v in sw.items() if k != "tri_set"},
                             changes={k: v for k, v in ch.items() if k != "ent_set"})
            out[role]["changes"]["in_seen_entities"] = len(ch["ent_set"] & {x for e in sw["tri_set"] for x in e})
        out["net"] = g.calls
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("%s.json" % ds)).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False)[:3000], flush=True)


def pct(a, b):
    return "%d / %d（%.2f%%）" % (a, b, 100.0 * a / b)


def report():
    D = {ds: json.loads((OUT / ("%s.json" % ds)).read_text(encoding="utf-8")) for ds in SETUP}
    L = ["# Insight 3：gold 段落占比、refiner 看到的 KG 比例、改动位置", "",
         "代码：`experiments/insight3_coverage.py`（只读运行记录、调用缓存中保存的请求与数据文件，不调用 API）；结果在 `runs/paper/insight3_coverage/`（git 忽略）。只列数字，不作结论。", "",
         "- " + (DRR.NOTE if DRR.NEW else "DeepRefine：重跑之前的运行。"),
         "- 数据集与方法：2wiki 的 Q-Refine = (Q-dev)、Ours = V4-500-cap；HotpotQA 的 Q-Refine = (Q-A)、Ours = V4-472。",
         "- KG 三元组 = 原始 KG 实体之间的关系边，去掉自环，每个有向 (头, 尾) 对一条（qcover.io.graph 口径 A；legacy DiGraph 一对节点只有一个关系），条数即 §3 的 w(E)（2wiki 38,600，HotpotQA 42,248）；实体 = 原始 KG 的实体节点。",
         "- gold 段落：语料 = 检索数据的 text_dict（「标题: 正文」）；每道 bench 题的 gold 段落 = supporting_facts 所指的 context 段落，对应到「标题: 正文」与之相同的语料段落（句子以空格或直接连接；标题也试逗号换空格的写法，同 KG 输入；空白归一），对不上时取以「标题:」开头的语料段落。"
         "三元组来自 gold 段落 = 其出处（qcover.refine.passages.TripleSources：AutoSchemaKG 抽取记录中抽出该三元组的段落）含 gold 段落。",
         "- refiner 看到的三元组：Q-Refine = 该运行全部调用（DeepRefine 的判定 / 扩展 / 归因 / refine 多轮对话；请求按 request_key 从调用缓存取回）中所有用户消息的 KG 上下文行（「Knowledge Graph (KG) context:」与各个「Additional Knowledge Graph (KG) context:」块，每行「头  关系  尾」），对全部 refine 题、各跳取并集；"
         "Ours = 该运行全部 refine 调用（batch-v3-direct）中的「[Tk] 主语 | 关系 | 宾语」行（区域诱导边 + 中枢三元组），对全部批取并集。"
         "一行按 (头名, 关系, 尾名) 对应原始三元组；否则按 (头名, 尾名) 且所示关系以「; 」分隔的某一部分等于原始关系（先前 refine 合并过关系）；再否则只按 (头名, 尾名)（legacy DiGraph 一个有向对只有一条三元组；prompt 所示关系可能与原始 pickle 不同）。"
         "名字中含换行的三元组在 prompt 中跨行，续行（以空白开头）拼回上一行。对不上原始三元组的行（自环、先前 refine 新增的三元组等）另计。实体 = 对上的三元组的端点。",
         "- 被接受的改动：运行的 changes/*.jsonl（refine 后 KG 相对原始 KG 的净差异：新增 / 删除边、关系变更、删除节点）；所涉实体 = 这些记录端点中属于原始 KG 的节点。", ""]
    L += ["## 汇总", "", "| 指标 | 2wiki | HotpotQA |", "|---|---|---|"]

    def row(name, fn):
        L.append("| %s | %s | %s |" % (name, fn(D["2wiki"]), fn(D["hotpotqa"])))
    row("语料段落数", lambda d: "%d" % d["gold"]["passages"])
    row("gold 段落（全部 bench 题）/ 语料", lambda d: pct(d["gold"]["gold_all"], d["gold"]["passages"]) + "，%d 题" % d["gold"]["bench"])
    row("gold 段落（refine 那一半题）/ 语料", lambda d: pct(d["gold"]["gold_half"], d["gold"]["passages"]) + "，%d 题（%s）" % (d["gold"]["half"], SETUP[d["ds"]]["half"]))
    row("w(E)（原始 KG 三元组）", lambda d: "%d" % d["m"])
    row("出处含 gold 段落的三元组（全部 bench 题）/ w(E)", lambda d: pct(d["gold"]["tri_gold_all"], d["m"]))
    row("出处含 gold 段落的三元组（refine 那一半题）/ w(E)", lambda d: pct(d["gold"]["tri_gold_half"], d["m"]))
    row("原始 KG 实体数", lambda d: "%d" % d["entities"])
    row("Q-Refine refine 单元（题）", lambda d: "%d" % d["q"]["seen"]["units"])
    row("Ours refine 单元（批）", lambda d: "%d" % d["ours"]["seen"]["units"])
    row("Q-Refine 看到的三元组 / w(E)", lambda d: pct(d["q"]["seen"]["triples"], d["m"]))
    row("Ours 看到的三元组 / w(E)", lambda d: pct(d["ours"]["seen"]["triples"], d["m"]))
    row("Q-Refine 看到的实体 / 原始实体", lambda d: pct(d["q"]["seen"]["entities"], d["entities"]))
    row("Ours 看到的实体 / 原始实体", lambda d: pct(d["ours"]["seen"]["entities"], d["entities"]))
    row("Q-Refine 被接受改动所涉实体 / 原始实体", lambda d: pct(d["q"]["changes"]["entities"], d["entities"]))
    row("Ours 被接受改动所涉实体 / 原始实体", lambda d: pct(d["ours"]["changes"]["entities"], d["entities"]))
    for ds, d in D.items():
        s = SETUP[ds]
        gm = d["gold"]["match"]
        L += ["", "## %s 明细" % TITLE[ds], "",
              "gold 段落对应（按 (题, 标题) 计）：「标题: 正文」与语料段落相同（空白归一）%d，正文对不上、按标题前缀对上 %d（其中对上多个段落 %d），未对上 %d；出处为空的三元组 %d。" % (
                  gm.get("text_equal", 0), gm.get("title_only", 0), gm.get("title_only_several", 0), gm.get("unmatched", 0), d["gold"]["tri_no_source"]), "",
              "| 项 | %s（Q-Refine） | %s（Ours） |" % (s["q_label"], s["ours_label"]), "|---|---|---|"]
        q, o = d["q"], d["ours"]

        def r2(name, fn):
            L.append("| %s | %s | %s |" % (name, fn(q), fn(o)))
        r2("运行目录", lambda x: "`%s`" % x["run"])
        r2("refine 单元", lambda x: "%d %s" % (x["seen"]["units"], "题" if x is q else "批"))
        r2("调用（不同请求）/ 调用记录", lambda x: "%d / %d" % (x["seen"]["calls"], x["seen"]["attempts"]))
        r2("缓存中找不到请求的调用", lambda x: "%d" % x["seen"]["cache_missing"])
        r2("queries.jsonl 记录的调用次数", lambda x: "%d" % x["seen"]["calls_in_queries"])
        r2("prompt 中不同的三元组行", lambda x: "%d" % x["seen"]["lines"])
        r2("对上原始三元组：(头, 关系, 尾) 名 / 关系为合并后关系之一 / 仅 (头, 尾) 名", lambda x: "%d / %d / %d" % tuple(
            x["seen"]["match_how"].get(k, 0) for k in ("full", "merged", "pair")))
        r2("对不上原始三元组的行：自环 / 本运行最终 KG 中新增或改关系的边 / 其他", lambda x: "%d / %d / %d（共 %d）" % (
            x["seen"]["match_how"].get("unmatched_self_loop", 0), x["seen"]["match_how"].get("unmatched_added_by_run", 0),
            x["seen"]["match_how"].get("unmatched_other", 0), x["seen"]["unmatched_lines"]))
        r2("看到的原始三元组 / w(E)", lambda x: pct(x["seen"]["triples"], d["m"]))
        r2("看到的实体 / 原始实体", lambda x: pct(x["seen"]["entities"], d["entities"]))
        r2("changes：新增边 / 删除边 / 关系变更 / 新增节点 / 删除节点", lambda x: "%d / %d / %d / %d / %d" % tuple(
            x["changes"]["counts"][k] for k in ("added_edges", "removed_edges", "relation_changed", "added_nodes", "removed_nodes")))
        r2("改动所涉原始实体 / 原始实体", lambda x: pct(x["changes"]["entities"], d["entities"]))
        r2("改动所涉原始实体中在看到的三元组端点里的", lambda x: "%d" % x["changes"]["in_seen_entities"])
        r2("改动端点中的新节点（不在原始 KG）", lambda x: "%d" % x["changes"]["new_endpoints"])
        L += ["", "统计时的联网连接尝试：%d 次。" % d["net"]]
    L.append("")
    REP.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        for ds in SETUP:
            run_ds(ds)
        report()
    elif cmd == "run_ds":
        run_ds(sys.argv[2])
    elif cmd == "report":
        report()
    else:
        raise SystemExit("usage: insight3_coverage.py [run|run_ds <ds>|report]")


if __name__ == "__main__":
    main()
