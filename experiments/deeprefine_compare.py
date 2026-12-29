"""Old vs new DeepRefine numbers: the insert_only runs of the paper's tables against experiments/deeprefine_full.py's runs with
DeepRefine's own actions. Read only (logs and evaluation outputs), no API call.

    PYTHONPATH=src:third_party:experiments python experiments/deeprefine_compare.py            # everything, then the report
    PYTHONPATH=src:third_party:experiments python experiments/deeprefine_compare.py <dataset>  # one dataset's F1 rows and tests
    PYTHONPATH=src:third_party:experiments python experiments/deeprefine_compare.py report

Downstream: the rows of the main table (reader-corrected F1, topN 10, Subgraph / ToG / HippoRAG / HippoRAG2; a question enters
when all four retrievers answered it), the extended settings ToG topN 20 and Subgraph 2 hops (a question enters when that
retriever answered it), and its tests (four_retrievers.stats: 10000 paired bootstrap resamples, 10000 sign flips,
seed 2026, two-sided). Old and new DeepRefine go through the same code; the old cells are checked against the main table's csv.
Refinement: actions (in the reply / not executed after the 5-action cap / executed, by outcome), cached calls, edited entities
(insight3_coverage.changes), time (time_estimate's model and constants), cost (nominal tokens).
-> runs/deeprefine_full/compare/<dataset>.json, reports/edit_quality/deeprefine_rerun.md
"""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

os.environ["QCOVER_DEEPREFINE"] = "old"                     # the shared loaders give the earlier runs; the rerun is read here
REPO = Path(__file__).resolve().parents[1]
from qcover import config  # noqa: E402
sys.path.insert(0, str(REPO / "experiments"))
import deeprefine_full as F  # noqa: E402

OUT = F.ROOT / "compare"
REP = config.reports_dir() / "edit_quality" / "deeprefine_rerun.md"
PAPER = config.reports_dir() / "paper" / "archive_before_deeprefine_rerun"           # the tables made from the earlier runs
PAPER = PAPER if PAPER.exists() else config.reports_dir() / "paper"
DS, RTS = F.DS, list(F.RTS)
SHORT = dict(zip(RTS, ("Subgraph", "ToG", "HippoRAG", "HippoRAG2")))
TITLE = {"2wiki": "2Wiki", "hotpotqa": "HotpotQA", "musique": "MuSiQue", "locomo": "LoCoMo"}
TABLE = {"2wiki": ("main_table.csv", "wiki"), "hotpotqa": ("main_table.csv", "hotpot"), "musique": ("main_table_musique.csv", "musique"),
         "locomo": ("main_table_locomo.csv", "locomo")}
PEOPLE = ("John", "Jon", "Audrey", "James")                # LoCoMo speakers whose node the rerun's replace_node merged or renamed
PRICE_DATE = "2026-12-13"
PAIRS = [("QCover", "DR"), ("DR", "base")]
EXT = {"ToG (top-20)": ("@20", "TogV3Retriever"), "Subgraph (2-hop)": ("@10_2hop", "SubgraphRetriever")}      # the extended settings of Table 1


def old_rdir(ds):
    return F.OLD[ds] / "runs" / F.NAME


# ---------------------------------------------------------------- F1 rows, one dataset per process
def rows_of(ds):
    """-> (ctx, {half: {"base" | "QCover" | "old" | "new": rows}}, {question: category} or None, {extended setting: the same})."""
    import batch_nq as N
    from qcover.refine import guard_eval as GE
    cat, read = None, lambda d: GE.read_results(d / "results.jsonl")
    if ds in ("2wiki", "hotpotqa"):
        import four_retrievers as FR
        cx, get = FR.rows_2wiki() if ds == "2wiki" else FR.rows_hotpot()
        lab = dict(base="original", old="(Q-dev)" if ds == "2wiki" else "(Q-A)", QCover="V4-500-cap" if ds == "2wiki" else "V4-472")
        halves = dict(zip(("seen", "unseen"), ("dev", "test") if ds == "2wiki" else ("A", "B")))
        out = {h: {k: get((s,) if ds == "2wiki" else s, 10)[v] for k, v in lab.items()} for h, s in halves.items()}
        import subgraph_2hop as SH
        cx.fix.update(N.n1_fixes(SH.post_root(ds)))
        cx.jd.update(N.n1_judged(SH.post_root(ds)))
        two = {k: {} for k in lab}
        for k, v in lab.items():
            for sp in F.SPLITS[ds]:
                two[k].update(cx.corr(read(SH.eval_dir(ds, v, sp)), "2hop %s" % v))
        ext = {"ToG (top-20)": {h: {k: get((s,) if ds == "2wiki" else s, 20)[v] for k, v in lab.items()} for h, s in halves.items()},
               "Subgraph (2-hop)": {h: {k: {q: r for q, r in two[k].items() if q in out[h]["base"]} for k in lab} for h in halves}}
    else:
        if ds == "musique":
            import musique_full as FM
            import musique_report as R
            ours = "V4-500"
            cat = {q: "%d-hop" % h for q, h in R.hops().items()}
        else:
            import locomo_b_report  # noqa: F401  -- plan B's patches (V4-500B)
            import locomo_full as FM
            import locomo_report as R
            ours = "V4-500B"
            cat = {q: "category %s" % c[0] for q, c in FM.qmeta().items()}
        cx = R.ctx()
        sp = FM.split()
        out, ext = {"seen": {}, "unseen": {}}, {s: {"seen": {}, "unseen": {}} for s in EXT}
        for n, dst in [("@10", out)] + [(EXT[s][0], ext[s]) for s in EXT]:
            for k, kg in (("base", "original"), ("old", "QA"), ("QCover", ours)):
                r = cx.corr(read(FM.eval_dir(kg, n)), "%s %s" % (kg, n))
                for h, f in (("seen", "A"), ("unseen", "B")):
                    ids = set(sp[f])
                    dst[h][k] = {q: v for q, v in r.items() if q in ids}
    for kind in ("post", "post_extra"):
        cx.fix.update(N.n1_fixes(F.post_root(ds, kind)))
        cx.jd.update(N.n1_judged(F.post_root(ds, kind)))
    for n, dst in [("@10", out)] + [(EXT[s][0], ext[s]) for s in EXT]:
        new = {}
        for sp in F.SPLITS[ds]:
            new.update(cx.corr(read(F.eval_dir(ds, sp, n)), "new DeepRefine %s" % n))
        for h in dst:
            ids = set(out[h]["base"])
            assert ids <= set(new) and set(dst[h]["old"]) == ids, (ds, n, h, len(ids), len(ids & set(new)), len(dst[h]["old"]))
            dst[h]["new"] = {q: new[q] for q in dst[h]["old"]}                 # the old rows' order: the resampling depends on it
    return cx, out, cat, ext


def dump(ds):
    import chain_check as C
    import four_retrievers as FR
    import pooled as P
    with C.NetGuard() as g:
        cx, rows, cat, ext = rows_of(ds)
        for x in [rows] + list(ext.values()):
            x["all"] = {k: {**x["seen"][k], **x["unseen"][k]} for k in x["seen"]}

        def cell(rs, RTS=RTS, right=cx.right(10)):
            sc = {k: P.scores_dropped(r, RTS, right)[0] for k, r in rs.items()}
            f1 = {k: dict(n=len(q), four=100 * float(np.mean(list(P.pooled(q, "f1").values()))), per={rt: 100 * float(np.mean([q[x][rt]["f1"] for x in q])) for rt in RTS}) for k, q in sc.items()}
            only = lambda rts: {k: {q: {rt: v[rt] for rt in rts} for q, v in x.items()} for k, x in sc.items()}  # noqa: E731 -- compare() pools every retriever it is given
            tests = {}
            for v in ("old", "new"):
                for a, b in PAIRS:
                    x, y = (v if z == "DR" else z for z in (a, b))
                    for lab, rts in [("four", RTS)] + [(SHORT[rt], [rt]) for rt in RTS]:
                        tests["%s|%s-%s|%s" % (v, a, b, lab)] = FR.stats(only(rts), x, y, rts)
            for lab, rts in [("four", RTS)] + [(SHORT[rt], [rt]) for rt in RTS]:
                tests["new-old|%s" % lab] = FR.stats(only(rts), "new", "old", rts)
            return dict(f1=f1, tests=tests)
        res = {h: cell(rs) for h, rs in rows.items()}
        exts = {s: {h: cell(rs, [EXT[s][1]], None if EXT[s][0] == "@20" else cx.right(10)) for h, rs in x.items()} for s, x in ext.items()}
        cats = {}
        for c in sorted(set(cat.values())) if cat else []:
            for h in rows:
                rs = {k: {q: v for q, v in r.items() if cat[q] == c} for k, r in rows[h].items()}
                if min(len(r) for r in rs.values()) >= 10:        # LoCoMo category 5 has 2 questions
                    cats["%s|%s" % (c, h)] = cell(rs)
        people = {}
        if ds == "locomo":                                  # questions that name one of PEOPLE, and the others
            import locomo_full as LF
            hit = {q["_id"] for q in LF.questions_file() if re.search(r"\b(%s)\b" % "|".join(PEOPLE), q["question"])}
            for h in rows:
                for lab, keep in (("named", lambda q: q in hit), ("others", lambda q: q not in hit)):
                    people["%s|%s" % (h, lab)] = cell({k: {q: v for q, v in r.items() if keep(q)} for k, r in rows[h].items()})
        missing = {k: v for k, v in cx.missing.items() if v}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("%s.json" % ds)).write_text(json.dumps(dict(res=res, ext=exts, cats=cats, people=people, missing=missing, net=g.calls), ensure_ascii=False), encoding="utf-8")
    print("%s: %s, missing corrections %s, net %d" % (ds, {h: {k: x["n"] for k, x in r["f1"].items()} for h, r in res.items()}, missing, g.calls))


def check_old(ds, data):
    """The old DeepRefine, base and QCover cells equal the main table's. -> the number of cells compared."""
    name, col = TABLE[ds]
    tab = {(r["retriever"], r["method"]): r for r in csv.DictReader(open(PAPER / name, encoding="utf-8"))}
    n = 0
    for h in ("seen", "unseen"):
        for lab, rt, x in [(SHORT[rt], rt, data["res"]) for rt in RTS] + [(s, EXT[s][1], data["ext"][s]) for s in EXT]:
            for k, m in (("base", "base"), ("old", "q"), ("QCover", "ours")):
                a, b = "%.2f" % x[h]["f1"][k]["per"][rt], tab[(lab, m)]["%s_%s" % (col, h)]
                assert a == b, (ds, h, lab, k, a, b)
                n += 1
    return n


# ---------------------------------------------------------------- refinement
PAT = re.compile(r"(insert_edge|delete_edge|replace_node)\s*\(")
OPS = ("insert_edge", "delete_edge", "replace_node")


def jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def actions(rd):
    """Counts of one run: in the reply, not executed because the question's 5 actions were used up, executed, by outcome."""
    cap = json.loads((rd / "run.json").read_text(encoding="utf-8"))["settings"]["max_actions"]
    raw, over, done, outc, other = Counter(), Counter(), Counter(), Counter(), Counter()
    qs = jsonl(rd / "queries.jsonl")
    for r in qs:
        a = r["actions_raw"] or ""
        m = re.search(r"<refinement>(.*?)</refinement>", a, re.S)
        ops, ex = PAT.findall(m.group(1) if m else a), [w["op"] for w in r["writes"]]
        raw.update(ops)
        done.update(ex)
        left = Counter(ops)
        left.subtract(Counter(ex))
        (over if len(ex) >= cap else other).update({k: v for k, v in left.items() if v > 0})
        for w in r["writes"]:
            outc[(w["op"], w["outcome"])] += 1
    att = jsonl(rd / "llm_attempts.jsonl")
    ok = [x for x in att if x["status"] == "ok"]
    upd = Counter(u["mode"] for x in jsonl(rd / "relation_updates.jsonl") for u in x["relation_updates"])
    return dict(embed_s=sum(r["time_split"]["embed_s"] for r in qs), replace_s=sum(w.get("seconds") or 0 for r in qs for w in r["writes"] if w["op"] == "replace_node"), questions=len(qs), errors=sum(bool(r["error"]) for r in qs), raw=raw, over=over, other=other, done=done, outcome=outc, updates=upd, calls=len(ok), cached=sum(bool(x["cached"]) for x in ok),
                failed=len(att) - len(ok), nodes=(qs[0]["kg_nodes"] - qs[0]["kg_nodes_delta"], qs[-1]["kg_nodes"]), edges=(qs[0]["kg_edges"] - qs[0]["kg_edges_delta"], qs[-1]["kg_edges"]),
                replaced=[(r["qid"], w["args"], len(w["effects"]), w["edges_after"] - w["edges_before"], w["nodes_after"] - w["nodes_before"]) for r in qs for w in r["writes"]
                          if w["op"] == "replace_node" and w["outcome"] == "replaced"])


def entity_keys(ds):
    """The original KG's entity node keys (the denominator of coverage_table's "entities edited")."""
    import pickle
    d = {"2wiki": "2wikimultihopqa"}.get(ds, ds)
    with open(config.data_root() / "kg" / ("kg_%s.pkl" % d), "rb") as fh:
        g = pickle.load(fh)
    return {n for n, a in g.nodes(data=True) if a.get("type") == "entity"}


def refinement():
    import copy
    try:
        import cost_reextract as CR
    except ImportError:
        raise SystemExit("the DeepSeek-V4.1-Flash re-extraction experiments (Appendix O) are not part of this release")
    import insight3_coverage as I3
    import time_estimate as TE
    old_src = copy.deepcopy(TE.SRC)
    L = TE.load()
    k = TE.fit(L)["lad"]                                    # the paper's constants: fitted on the old logs
    out = {}
    for ds in DS:
        ent = entity_keys(ds)
        for v, rd in (("old", old_rdir(ds)), ("new", F.rdir(ds))):
            TE.SRC[ds] = dict(old_src[ds], dr=rd)
            calls = {x: dict(calls=TE.calls(rd / f)[0]) for x, f in (("dr_llm", "llm_attempts.jsonl"), ("dr_judge", "attempts.jsonl"))}
            t = TE.dr_estimate(ds, {ds: calls}, k)
            tok = CR.add(CR.tokens(rd / "llm_attempts.jsonl"), CR.tokens(rd / "attempts.jsonl"))
            ch = I3.changes(rd, dict(ent=ent))
            out[(ds, v)] = dict(actions(rd), time=t["total"], tok=tok, changes=ch["counts"], edited=ch["entities"], entities=len(ent))
        TE.SRC[ds] = old_src[ds]
    return out, k, CR


# ---------------------------------------------------------------- report
def p_(x):
    return "%.4f" % x


def c_(t):
    return "%+.2f [%+.2f, %+.2f] | %s" % (t["mean"], t["lo"], t["hi"], p_(t["perm"]))


def sig(t):
    return t["perm"] < 0.05


def report():
    data = {ds: json.loads((OUT / ("%s.json" % ds)).read_text(encoding="utf-8")) for ds in DS}
    checked = sum(check_old(ds, data[ds]) for ds in DS)
    R, k, CR = refinement()
    env = CR.price()
    L = ["# DeepRefine 重跑：新旧对照", "",
         "旧 = 论文现用的运行（`insert_only=True`，删除和节点替换被我们的封装丢弃；在已有边上插入时改写关系）。新 = 按 DeepRefine 原版动作重跑"
         "（插入、删除、节点替换全部执行；在已有边上插入不做改动；每题最多 5 个动作，是其官方默认）。其余设置、题目和顺序相同。", "",
         "代码：`experiments/deeprefine_full.py`（重跑）、`experiments/deeprefine_compare.py`（本报告，离线）。旧的 F1 已与主表 csv 逐格核对，%d 格全部一致。" % checked, "",
         "显著性检验与论文相同：逐题配对，10000 次 bootstrap 的 95%% 区间，10000 次随机变号的置换检验（双侧），种子 2026。" % (), ""]
    m4 = lambda ds, h, q, v: data[ds]["res"][h]["tests"]["%s|%s|four" % (v, q)]  # noqa: E731
    say = lambda x: "%+.2f（p = %s）" % (x["mean"], p_(x["perm"]))  # noqa: E731
    nw = lambda ds: data[ds]["res"]["all"]["tests"]["new-old|four"]  # noqa: E731
    pp = {k: x["tests"]["new-old|four"] for k, x in data["locomo"]["people"].items()}
    L += ["## 主要变化（四个检索器合并）", "",
          "- **2Wiki、HotpotQA、MuSiQue 基本不变**：全部题目上，新 − 旧依次为 %s，都不显著；QCover 与 DeepRefine 的比较在 seen、unseen 上的显著性都没有变化。" % "、".join(say(nw(d)) for d in DS[:3]),
          "- **LoCoMo 明显下降**：新 − 旧为 %s。" % say(nw("locomo")),
          "  - unseen：DeepRefine − 原图由 %s 变为 %s；QCover − DeepRefine 由 %s 变为 %s。" % tuple(say(m4("locomo", "unseen", q, v)) for q in ("DR-base", "QCover-DR") for v in ("old", "new")),
          "  - seen：QCover − DeepRefine 由 %s 变为 %s。" % tuple(say(m4("locomo", "seen", "QCover-DR", v)) for v in ("old", "new")),
          "- **LoCoMo 的下降与少数几次节点替换有关**：Jon → John → Jon → John 把两个不同的人合并成一个节点；"
          "Audrey 和 James 的主节点被改名为“Audrey and her friends”和“James (game developer)”。这几个节点各连着几百到一千多条边，编辑过的实体占比因此从 %.2f%% 升到 %.2f%%。" % tuple(
              100.0 * R[("locomo", v)]["edited"] / R[("locomo", v)]["entities"] for v in ("old", "new")),
          "  - 按题目是否提到这四个人（%s）分开，新 − 旧：" % "、".join(PEOPLE) + "；".join("%s，提到 %s（%d 题），没提到 %s（%d 题）" % (
              {"seen": "seen", "unseen": "unseen", "all": "全部"}[h], say(pp[h + "|named"]), pp[h + "|named"]["n"], say(pp[h + "|others"]), pp[h + "|others"]["n"]) for h in ("seen", "unseen", "all")) + "。", ""]
    L += ["## 1. Table 1（F1；前四个检索器为 topN 10）", "", "| 检索器 | | %s |" % " | ".join("%s %s" % (TITLE[ds], h) for ds in DS for h in ("seen", "unseen")), "|---|---|%s" % ("---|" * 8)]
    ge = lambda ds, h, kk, s: data[ds]["ext"][s][h]["f1"][kk]["per"][EXT[s][1]]  # noqa: E731
    g = lambda ds, h, kk, rt: data[ds]["res"][h]["f1"][kk]["per"][rt]  # noqa: E731
    for rt in RTS:
        for lab, kk in (("原图", "base"), ("DeepRefine 旧", "old"), ("DeepRefine 新", "new"), ("QCover", "QCover")):
            L.append("| %s | %s | %s |" % (SHORT[rt], lab, " | ".join("%.2f" % g(ds, h, kk, rt) for ds in DS for h in ("seen", "unseen"))))
    for s in EXT:
        for lab, kk in (("原图", "base"), ("DeepRefine 旧", "old"), ("DeepRefine 新", "new"), ("QCover", "QCover")):
            L.append("| %s | %s | %s |" % (s, lab, " | ".join("%.2f" % ge(ds, h, kk, s) for ds in DS for h in ("seen", "unseen"))))
    av = lambda kk, h, rts: "%+.2f" % np.mean([g(ds, h, kk, rt) - g(ds, h, "base", rt) for ds in DS for rt in rts])  # noqa: E731
    both = [("只看 ToG", ["TogV3Retriever"]), ("四个检索器平均", RTS)]
    L += ["", "## 2. 正文的平均提升（“4.9 vs. 1.0”）", "",
          "四个数据集的 F1 减去原图 F1，再取平均。正文的 4.9 是“只看 ToG”、unseen 的 QCover。用新结果时，同一口径的 DeepRefine 正好是 1.0，正文可以写成“ToG，unseen，4.9 vs. 1.0”。用旧结果时同一口径应是 1.5，1.0 只接近旧的“四个检索器平均”（1.05）。", "",
          "| 口径 | 题集 | QCover | DeepRefine 旧 | DeepRefine 新 |", "|---|---|---|---|---|"]
    L += ["| %s | %s | %s | %s | %s |" % ((lab, h) + tuple(av(kk, h, rts) for kk in ("QCover", "old", "new"))) for lab, rts in both for h in ("unseen", "seen")]
    L += ["", "其余检索器：", "", "| 检索器 | 题集 | QCover | DeepRefine 旧 | DeepRefine 新 |", "|---|---|---|---|---|"]
    L += ["| %s | %s | %s | %s | %s |" % ((SHORT[rt], h) + tuple(av(kk, h, [rt]) for kk in ("QCover", "old", "new"))) for rt in RTS if rt != "TogV3Retriever" for h in ("unseen", "seen")]
    L += ["| %s | %s | %s |" % (s, h, " | ".join("%+.2f" % np.mean([ge(ds, h, kk, s) - ge(ds, h, "base", s) for ds in DS]) for kk in ("QCover", "old", "new"))) for s in EXT for h in ("unseen", "seen")]
    L += ["", "## 3. 显著性检验", ""]
    for title, a, b in (("QCover − DeepRefine", "QCover", "DR"), ("DeepRefine − 原图", "DR", "base")):
        L += ["### %s" % title, "", "| 数据集 | 题集 | 检索器 | 旧 ΔF1 [95% 区间] | 旧 p | 新 ΔF1 [95% 区间] | 新 p | 显著性或符号变化 |", "|---|---|---|---|---|---|---|---|"]
        for ds in DS:
            for h in ("seen", "unseen", "all"):
                for lab in ["four"] + list(SHORT.values()) + list(EXT):
                    T, key = (data[ds]["ext"][lab][h]["tests"], SHORT[EXT[lab][1]]) if lab in EXT else (data[ds]["res"][h]["tests"], lab)
                    o, n = T["old|%s-%s|%s" % (a, b, key)], T["new|%s-%s|%s" % (a, b, key)]
                    mk = (["显著 → 不显著" if sig(o) else "不显著 → 显著"] if sig(o) != sig(n) else []) + (["符号改变"] if (o["mean"] > 0) != (n["mean"] > 0) else [])
                    L.append("| %s | %s | %s | %s | %s | %s |" % (TITLE[ds], h, "四个合并" if lab == "four" else lab, c_(o), c_(n), "；".join(mk)))
        L.append("")
    L += ["### 新 DeepRefine − 旧 DeepRefine", "", "| 数据集 | 题集 | 检索器 | ΔF1 [95% 区间] | p |", "|---|---|---|---|---|"]
    for ds in DS:
        for h in ("seen", "unseen", "all"):
            for lab in ["four"] + list(SHORT.values()):
                L.append("| %s | %s | %s | %s |" % (TITLE[ds], h, "四个合并" if lab == "four" else lab, c_(data[ds]["res"][h]["tests"]["new-old|%s" % lab])))
            for s in EXT:
                L.append("| %s | %s | %s | %s |" % (TITLE[ds], h, s, c_(data[ds]["ext"][s][h]["tests"]["new-old|%s" % SHORT[EXT[s][1]]])))
    L += ["", "### 按问题类别（MuSiQue 按跳数，LoCoMo 按类别；四个检索器合并）", "",
          "| 数据集 | 类别 | 题集 | 题数 | 旧：QCover − DeepRefine | 旧 p | 新：QCover − DeepRefine | 新 p | 旧：DeepRefine − 原图 | 旧 p | 新：DeepRefine − 原图 | 新 p |", "|%s" % ("---|" * 12)]
    for ds in DS:
        for key, x in data[ds]["cats"].items():
            c, h = key.split("|")
            T = x["tests"]
            L.append("| %s | %s | %s | %d | %s | %s | %s | %s |" % ((TITLE[ds], c, h, T["new|QCover-DR|four"]["n"]) + tuple(c_(T["%s|%s|four" % (v, q)]) for q in ("QCover-DR", "DR-base") for v in ("old", "new"))))
    two = lambda name, fn: L.append("| %s | %s |" % (name, " | ".join(fn(R[(ds, v)]) for ds in DS for v in ("old", "new"))))  # noqa: E731
    head = ["| | %s |" % " | ".join("%s %s" % (TITLE[ds], v) for ds in DS for v in ("旧", "新")), "|---|%s" % ("---|" * 8)]
    L += ["", "## 4. Table 2 与成本", "",
          "时间用论文的同一模型和常数（t = %.3f + 输入/%.0f + 输出/%.1f 秒，逐题串行），命中缓存的调用也按其 token 计；旧运行的调用还包括我们封装里的旧事实判定，新运行没有这一步。这个时间只含 LLM 调用，不含向量编码，编码的实测时间另列（有缓存，新旧不能直接比）。费用是名义费用，按全部调用的 token 计。" % (k[0], 1 / k[1], 1 / k[2]), ""] + head
    two("题数 = refinement units", lambda r: "%d" % r["questions"])
    two("LLM 调用（去重）", lambda r: "%d" % r["tok"]["calls"])
    two("输入 token", lambda r: "%d" % r["tok"]["inp"])
    two("输出 token", lambda r: "%d" % r["tok"]["out"])
    two("时间（秒）", lambda r: "%.0f" % r["time"])
    two("每题时间（秒）", lambda r: "%.2f" % (r["time"] / r["questions"]))
    two("另计：向量编码实测（秒）", lambda r: "%.0f" % r["embed_s"])
    two("其中节点替换一步的实测总耗时（秒）", lambda r: "%.0f" % r["replace_s"])
    two("名义费用（$%.2f / $%.2f 每 100 万 token，论文成本表所用的 `.env` 价）" % env, lambda r: "%.4f" % CR.usd(r["tok"]["inp"], r["tok"]["out"], env))
    pi = F.PRICE["deepseek"]
    two("名义费用（$%.2f / $%.2f 每 100 万 token，%s 的标价）" % (pi + (PRICE_DATE,)), lambda r: "%.4f" % CR.usd(r["tok"]["inp"], r["tok"]["out"], pi))
    L += ["", "## 5. 编辑统计", ""] + head
    two("编辑过的实体", lambda r: "%d" % r["edited"])
    two("编辑过的实体占比", lambda r: "%.2f%%" % (100.0 * r["edited"] / r["entities"]))
    two("净新增边", lambda r: "%d" % r["changes"]["added_edges"])
    two("净删除边", lambda r: "%d" % r["changes"]["removed_edges"])
    two("关系改变的边", lambda r: "%d" % r["changes"]["relation_changed"])
    two("净新增节点", lambda r: "%d" % r["changes"]["added_nodes"])
    two("净删除节点", lambda r: "%d" % r["changes"]["removed_nodes"])
    two("节点数（前 → 后）", lambda r: "%d → %d" % tuple(r["nodes"]))
    two("边数（前 → 后）", lambda r: "%d → %d" % tuple(r["edges"]))
    L += ["", "“编辑过的实体”与论文覆盖表口径相同：改动涉及的原图实体数 / 原图实体数。净新增边和净删除边包含节点替换时删除并改名重插的边。DeepRefine 的 entities attended 只取决于题目的 gold 段落，不随重跑变化。", ""]
    L += ["## 6. 动作去向与缓存", ""] + head
    z = {"insert_edge": "插入", "delete_edge": "删除", "replace_node": "节点替换"}
    for o in OPS:
        two("%s：回复中提出" % z[o], lambda r: "%d" % r["raw"][o])
        two("%s：超过 5 个动作被截断" % z[o], lambda r: "%d" % r["over"][o])
        two("%s：进入执行" % z[o], lambda r: "%d" % r["done"][o])
        eff = {"insert_edge": "added", "delete_edge": "deleted", "replace_node": "replaced"}[o]
        two("**%s：实际生效**" % z[o], lambda r: "**%d**" % r["outcome"][(o, eff)])
        two("%s：执行了但无变化" % z[o], lambda r: "%d" % (r["done"][o] - r["outcome"][(o, eff)]))
    two("在已有边上改写关系（合并 + 替换）", lambda r: "%d" % (r["updates"]["merge"] + r["updates"]["replace"]))
    two("未截断却未执行", lambda r: "%d" % sum(r["other"].values()))
    two("LLM 调用：命中缓存 / 全部", lambda r: "%d / %d" % (r["cached"], r["calls"]))
    two("缓存命中比例", lambda r: "%.1f%%" % (100.0 * r["cached"] / r["calls"]))
    two("失败的调用 / 出错的题", lambda r: "%d / %d" % (r["failed"], r["errors"]))
    L += ["", "### 新运行中影响最大的节点替换（每个数据集按重写的边数取前 5）", "", "| 数据集 | 题 | 替换 | 删除和重插的步骤数 | 边数变化 | 节点数变化 |", "|---|---|---|---|---|---|"]
    for ds in DS:
        for q, a, n, e, nd in sorted(R[(ds, "new")]["replaced"], key=lambda x: -x[2])[:5]:
            L.append("| %s | %s | %s → %s | %d | %+d | %+d |" % (TITLE[ds], q, a[0], a[1], n, e, nd))
    gone = {ds: len(json.loads((F.clean_export(ds) / "export.json").read_text(encoding="utf-8"))["dropped_edge_list_entries"]) for ds in DS}
    L += ["", "## 7. 说明", "",
          "- 仍保留的一处改动：新边的向量按原图边的方式编码，与旧运行相同。DeepRefine 原版按查询方式编码，新边会检索不到。",
          "- **检索索引清理**：DeepRefine 的 `replace_node` 会在图里删掉旧节点，但有时把它的边留在边表和向量索引里。评测前我们从边表、边向量和索引中去掉了这些图中已不存在的条目（%s），图本身没有动。" % "，".join("%s %d 条" % (TITLE[d], n) for d, n in gone.items()),
          "- `reports/paper/` 下的表格已改用新运行；旧版在 `reports/paper/archive_before_deeprefine_rerun/`。",
          "- QCover 和原图的数字没有变：`single_edge.py` 的改动只多了一个默认不生效的开关，用现在的代码从缓存重放 LoCoMo 的 QCover 精炼，结果与原运行逐条相同（`experiments/single_edge_replay_check.py`）。",
          "- 调用缓存开启，temperature 0，与旧运行相同的请求直接取旧回复。", ""]
    REP.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    c = sys.argv[1] if len(sys.argv) > 1 else "all"
    if c in DS:
        assert os.environ.get("DQ_SETTING") == c, "run with DQ_SETTING=%s" % c
        return dump(c)
    if c == "all":
        for ds in DS:
            subprocess.run([sys.executable, __file__, ds], check=True, env=dict(os.environ, DQ_SETTING=ds))
    return report()


if __name__ == "__main__":
    main()
