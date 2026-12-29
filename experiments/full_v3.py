"""V3-dense and V2m (action_v2): full 2wiki evaluation and report. Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/full_v3.py estimate   # offline: cost of what is left
    PYTHONPATH=src:third_party:experiments python experiments/full_v3.py run        # V3d eval, post; report (RUN)
    PYTHONPATH=src:third_party:experiments python experiments/full_v3.py report     # offline: reports/action_v2/full_2wiki.md

Evaluation as the final protocol (batch_nq.stage_eval: every 2wiki job, topN 10 the five retrievers, topN 20 SimpleGraph /
ToG, on dev / test / ext; one job at a time, 48 workers, no backoff) on the group's rebuilt export (action_v2.export_fixed).
Scope (changed mid-run): only V3d is run (RUN); V2m keeps its dev@10 of the dev round (SCOPE), its test / ext rows are left
blank as not run, and its ext@10 job stopped part-way at the change is not used (STOPPED_PARTIAL).
Every KG row of the report is on the final protocol (the earlier runs via pooled.kg_rows, V2m / V3d corrected the same way).
dev@10 was done in the dev round (same directory, runs/action_v2/eval/<group>/<split>@<topN>) and is kept; dev@20 is new
(bench 1000 at topN 20). Reader correction + equiv-v1: batch_nq.stage_post into the group's post store (V3d:
runs/action_v2/dense_post, V2m: runs/action_v2), what any earlier run corrected or judged reused. The guard stops the run
when the money spent from its first start (spent_base.txt) passes LIMIT_USD. Live progress: runs/action_v2/full/progress
(experiments/progress.py --dir runs/action_v2/full).
Item 4 (offline, dev): the right -> wrong pairs of class A (an evidence pushed out, flip_dev) and the entries that entered
their top-k, by source (entry_category).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import action_v2 as A  # noqa: E402

GROUPS = ("V3d", "V2m")
RUN = ("V3d",)                       # scope change: V2m's test / ext (and dev@20) are not run; only its dev@10 of the dev round
SCOPE = {"V2m": {("dev", 10)}}       # group -> the (split, topN) it has; a group not listed has every job
STOPPED_PARTIAL = {"V2m": ("ext", 10)}   # the V2m job stopped part-way at the scope change (not used in any number)
BASE = A.OUT / "full"
REP = A.REP
SEED = config.seed()
LIMIT_USD = 3.0
NQ = {"dev": 500, "test": 500, "ext": 1447}
ORDER = ["(F)", "(Q)", "N1", "N3", "(F)-缺陷", "V2-保留合并", "V3-密集"]
PAIRS = [("V3-密集", "(F)-缺陷"), ("V3-密集", "(F)"), ("V3-密集", "N3"), ("V3-密集", "V2-保留合并")]
CAT = ("added_plain", "added_desc", "replace_write", "merge", "rel_replace", "changed_other", "synonym", "original", "unknown")
CLAB = {"added_plain": "新增边（宾语非描述性）", "added_desc": "新增边（宾语为描述性短语）", "replace_write": "replace 写入的边",
        "merge": "关系合并过的边", "rel_replace": "关系替换过的边（insert 的替换规则）", "changed_other": "其他关系改过的边",
        "synonym": "同义无变化的边", "original": "其他未改动的原有边", "unknown": "无法对应到边"}


def ev_dir(g):
    """batch_nq.stage_eval's ev for a group: (setting, split, topN) -> its directory."""
    return lambda _s, split, t: A.OUT / "eval" / g / ("%s@%d" % (split, t))


def gdir(g):
    return BASE / g


def jobs(g=None):
    """batch_nq.eval_jobs("2wiki"); with a group: only the jobs in its scope (SCOPE)."""
    import batch_nq as N
    js = N.eval_jobs("2wiki")
    return js if g is None or g not in SCOPE else [j for j in js if tuple(j[1:3]) in SCOPE[g]]


def in_scope(g, split, t):
    return g not in SCOPE or (split, t) in SCOPE[g]


def todo(g):
    import batch_nq as N
    return [j for j in jobs(g) if not N.eval_ok(ev_dir(g)(*j[:3]))]


def post_root(g):
    return A.post_root(A.scope(g))


def post_done(g):
    import pooled as P
    return P.done_post(post_root(g), [ev_dir(g)(*j[:3]) for j in jobs(g)])


# ---------------------------------------------------------------- money
def cost_parts():
    import refine_downstream_paper_eval as PE
    parts = []
    for g in GROUPS:
        parts += [(p, PE.READER_ENV) for p in (A.OUT / "eval" / g).glob("*@*/attempts.jsonl")]
    for root in sorted({post_root(g) for g in GROUPS}):
        parts += [(p, PE.READER_ENV) for p in root.glob("post*/reader_fix*/attempts.jsonl")] + [(p, "QCOVER_JUDGE") for p in root.glob("post*/equiv*/attempts.jsonl")]
    return parts


def total():
    import batch_full as BF
    return BF.cost_of(cost_parts())


def base():
    p = BASE / "spent_base.txt"
    return float(p.read_text()) if p.exists() else total()


# ---------------------------------------------------------------- stages
def stage_eval(g):
    import batch_nq as N
    N.stage_eval("2wiki", ev=ev_dir(g), data=lambda _s: A.export_fixed(g), od=lambda _s: gdir(g))


def stage_post(g):
    import batch_nq as N
    N.stage_post(("2wiki",), ev=ev_dir(g), root=post_root(g))


def lines(p):
    return sum(1 for _ in open(p, encoding="utf-8")) if p.exists() else 0


def mirror(pg, plan, done0):
    """The overall progress row (questions evaluated since the start) and every job's row, under BASE/progress."""
    pg.done = sum(min(lines(ev_dir(g)(None, s, t) / "results.jsonl"), NQ[s]) for g, s, t in plan) - done0
    pg.write(force=True)
    for g in RUN:
        for f in (gdir(g) / "progress").glob("*.json"):
            try:
                row = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            row["stage"] = "%s %s" % (A.GLAB[g], row["stage"])
            row["cost_usd"] = None                                  # the overall row carries the money (no double count)
            sp, t = row["stage"].rsplit(":", 1)[1].split("@")
            if row.get("status") == "running" and not (ev_dir(g)(None, sp, int(t)) / "results.jsonl").exists():
                row["status"] = "waiting"
            p = BASE / "progress" / ("%s_%s" % (g, f.name))
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, p)


def run():
    import batch_full as BF
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "STOPPED").unlink(missing_ok=True)
    b = base()
    (BASE / "spent_base.txt").write_text("%.4f\n" % b, encoding="utf-8")
    plan = [(g, s, t) for g in RUN for _x, s, t, _r in todo(g)]
    done0 = sum(min(lines(ev_dir(g)(None, s, t) / "results.jsonl"), NQ[s]) for g, s, t in plan)
    pg = BF.Progress("full", sum(NQ[s] for _g, s, _t in plan) - done0, cost=lambda: total() - b, out=BASE, seq=0)
    me = str(REPO / "experiments" / "full_v3.py")
    for g in RUN:
        for st in ("eval", "post"):
            if (st == "eval" and not todo(g)) or (st == "post" and post_done(g)):
                continue
            print("%s %s" % (st, g), flush=True)
            pg.status = "%s %s" % (A.GLAB[g], "评测" if st == "eval" else "读者修正 + equiv-v1")
            p = subprocess.Popen([sys.executable, me, st, g], env=dict(os.environ, DQ_SETTING="2wiki"))
            while p.poll() is None:
                time.sleep(30)
                mirror(pg, plan, done0)
                s = total() - b
                (BASE / "spent.txt").write_text("%.4f\n" % s, encoding="utf-8")
                if s > LIMIT_USD:
                    p.terminate()
                    (BASE / "STOPPED").write_text("spent $%.4f > $%.2f in %s %s\n" % (s, LIMIT_USD, st, g), encoding="utf-8")
                    pg.close("stopped")
                    raise SystemExit("stopped: spent $%.4f" % s)
            mirror(pg, plan, done0)
            if p.returncode:
                pg.close("failed")
                raise SystemExit("%s %s failed (rc %d)" % (st, g, p.returncode))
            print("%s %s done, spent $%.4f" % (st, g, total() - b), flush=True)
    pg.close("done")
    report()
    print("done, spent $%.4f" % (total() - b), flush=True)


# ---------------------------------------------------------------- estimate (offline)
def estimate():
    """Per group: the jobs left at (F)-defect's cost of the same job times the group's dev@10 cost ratio to (F)-defect's
    (cache hits included); post: (F)-defect's post times that ratio times the share of questions left (jobs in the group's scope). Upper: no cache
    advantage (the larger of the ratio and V3d's)."""
    import batch_full as BF
    import defect_full as DF
    import refine_downstream_paper_eval as PE
    c = lambda d: BF.cost_of([(d / "attempts.jsonl", PE.READER_ENV)])  # noqa: E731
    fd = {j[1:3]: c(DF.fd_eval("2wiki", *j[1:3])) for j in jobs()}
    fpost = BF.cost_of([(p, PE.READER_ENV) for p in DF.BASE.glob("post*/reader_fix*/attempts.jsonl")] + [(p, "QCOVER_JUDGE") for p in DF.BASE.glob("post*/equiv*/attempts.jsonl")])
    ratio = {g: c(ev_dir(g)(None, "dev", 10)) / fd[("dev", 10)] for g in GROUPS}
    out, top = {}, max(ratio.values())
    for g in GROUPS:
        left = [j[1:3] for j in todo(g)]
        share = sum(NQ[s] for s, t in left if t == 10) / sum(NQ[s] for s, t in fd if t == 10)
        ev = sum(fd[k] for k in left)
        out[g] = dict(jobs=["%s@%d" % k for k in left], ratio=round(ratio[g], 3), eval=ev * ratio[g], post=fpost * ratio[g] * share,
                      eval_upper=ev * max(ratio[g], top), post_upper=fpost * max(ratio[g], top) * share)
        out[g]["total"], out[g]["upper"] = out[g]["eval"] + out[g]["post"], out[g]["eval_upper"] + out[g]["post_upper"]
    out["total"], out["upper"] = sum(out[g]["total"] for g in GROUPS), sum(out[g]["upper"] for g in GROUPS)
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "estimate.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- report helpers
def transitions(rows0, rows1, rts, right):
    """Counter of the four transitions over (question, retriever) pairs both KGs scored."""
    import failure_dev as FD
    c = Counter()
    for q in rows0:
        for rt in rts:
            a, b = right(rows0.get(q), q, rt), right(rows1.get(q), q, rt)
            if a is not None and b is not None:
                c[FD.transition(a, b)] += 1
    return c


def edit_pairs(edits):
    """{kind: {normalized name pair}} of the accepted edits: synonym (noop_synonym), merge, rel_replace (insert on a pair with
    another relation, replace rule), replace_write (a replace's new triple, written)."""
    import chain_check as C
    out = {k: set() for k in ("synonym", "merge", "rel_replace", "replace_write")}
    for e in edits:
        if e.get("status") != "ok" or not e.get("triple"):
            continue
        k = frozenset((C.norm(e["triple"][0]), C.norm(e["triple"][2])))
        if e.get("outcome") == "noop_synonym":
            out["synonym"].add(k)
        elif e.get("outcome") == "merge":
            out["merge"].add(k)
        elif e.get("outcome") == "replace":
            out["rel_replace"].add(k)
        elif e.get("op") == "replace" and "added" in (e.get("write_outcomes") or []):
            out["replace_write"].add(k)
    return out


def edge_category(e, kg0, kg1, ep):
    """The source of an edge (u, v) of the refined KG (CAT)."""
    import chain_check as C
    import flip_dev as FL
    u, v = e
    k = frozenset((C.norm(FL.node_name(kg1, u)), C.norm(FL.node_name(kg1, v))))
    s = FL.edge_source(e, kg0, kg1)
    if s == "added":
        if k in ep["replace_write"]:
            return "replace_write"
        return "added_desc" if A.descriptive(FL.node_name(kg1, v)) else "added_plain"
    if s == "changed":
        return "merge" if k in ep["merge"] else "rel_replace" if k in ep["rel_replace"] else "changed_other"
    return "synonym" if k in ep["synonym"] else "original"


def entry_category(entry, m1, kg0, kg1, ep):
    """An entry of the refined top-k: the first category in CAT order among its edges."""
    cs = {edge_category(e, kg0, kg1, ep) for e in m1.get(entry, ())}
    return next((c for c in CAT if c in cs), "unknown")


def crowd_out(res, kg0, kg1, edits):
    """Right -> wrong class-A pairs of one group: (pairs by retriever kind, entries by category, pairs holding a category)."""
    import flip_dev as FL
    m1, ep = FL.edge_maps(kg1), edit_pairs(edits)
    kinds, ent, pairs = Counter(), Counter(), Counter()
    for (_q, rt), v in res.items():
        if v["tr"] != "对→错" or v["cls"] != "A":
            continue
        if rt not in FL.TRIPLE_RT:
            kinds["passage"] += 1
            kinds["passage_entries"] += len(v["new"])
            continue
        kinds["triple"] += 1
        cs = [entry_category(x, m1, kg0, kg1, ep) for x in v["new"]]
        ent.update(cs)
        pairs.update(set(cs))
        kinds["no_entry"] += not cs
    return kinds, ent, pairs


def kg_rows(cx, splits, t):
    """pooled.kg_rows plus V2m and V3d (corrected as the others), labelled as the report."""
    import batch_nq as N
    import pooled as P
    from qcover.refine import guard_eval as GE
    rows, skipped = P.kg_rows("2wiki", cx, splits, t)
    for g in ("V2m", "V3d"):
        if not all(in_scope(g, sp, t) for sp in splits):
            skipped.append((A.GLAB[g], NOT_RUN))
            continue
        dirs = [ev_dir(g)(None, sp, t) for sp in splits]
        if not all(N.eval_ok(d) for d in dirs):
            skipped.append((A.GLAB[g], "评测未完成"))
            continue
        if not P.done_post(post_root(g), dirs):
            skipped.append((A.GLAB[g], "读者修正 / equiv-v1 未完成"))
            continue
        r = {}
        for sp, d in zip(splits, dirs):
            r.update(cx.corr(GE.read_results(d / "results.jsonl"), "%s %s@%d" % (g, sp, t)))
        rows[A.GLAB[g]] = r
    return rows, skipped


def ctx():
    import batch_nq as N
    import pooled as P
    cx = P.ctx()
    for root in (A.OUT, A.post_root("dense")):
        cx.fix.update(N.n1_fixes(root))
        cx.jd.update(N.n1_judged(root))
    return cx


NOT_RUN = "未跑（范围调整：只保留 dev 那一轮的 dev@10）"


def blank_line(a, b):
    return "| %s − %s | — | 未跑 | | | | |" % (a, b)


def cmp_line(a, b, c):
    return "| %s − %s | %d | %+.2f | [%+.2f, %+.2f] | %.3g | %d / %d | %d / %d |" % (a, b, c["n"], c["mean"], c["lo"], c["hi"], c["p_sign"], c["up"], c["down"], c["pos"], c["neg"])


CMP_HEAD = ["| 比较 | 题数 | ΔF1（百分点） | 95% 区间 | p | 变好 / 变差 | 检索器 + / − |", "|---|---|---|---|---|---|---|"]


# ---------------------------------------------------------------- report
def run_report():
    import batch_full as BF
    import chain_check_v2 as V
    import dense_v3 as D
    import failure_dev as FD
    import flip_dev as FL
    import pooled as P
    import refine_downstream_paper_eval as PE
    import two_level_s3 as S3
    cx = ctx()
    v2m = A.GLAB["V2m"]
    L = ["# V3-密集 与 V2-保留合并：2wiki 完整评测", "",
         "代码：`experiments/full_v3.py`；结果在 `runs/action_v2/`（git 忽略）。只列数字，不作结论。评测口径同最终报告（读者修正 + equiv-v1；topN 10 五检索器，"
         "topN 20 为 SimpleGraph、ToG；一次一个任务、48 并发、不降并发）。逐题合并 = 每题对各检索器取平均（等权），只取全部检索器都有结果的题；"
         "Δ 为逐题差的均值（百分点），95%% 区间为 10000 次配对 bootstrap（种子 %d），p 为符号检验（差不为零的题）。"
         "dev@10 沿用 dev 那一轮的评测；dev@20 为本轮新评（用于 bench 1000 的 topN 20）。(F) 为修复后的结果。" % SEED, "",
         "**范围**：V3-密集 跑 dev / test / ext 全部任务（topN 10 五检索器 + topN 20 SimpleGraph / ToG）。%s 的 test 与 ext（及 dev@20）按范围调整未跑，"
         "只保留 dev 那一轮已有的 dev@10 结果（见 1.3 dev 500）；ext 与 bench 1000 表中该行留空、注明未跑。%s 的 ext@10 在范围调整时已开跑，"
         "停止时有 %s 题的结果，不进入本报告任何数字（费用见第 6 节）。" % (v2m, v2m, "%d / %d" % (lines(ev_dir("V2m")(None, *STOPPED_PARTIAL["V2m"]) / "results.jsonl"),
                                                                           NQ[STOPPED_PARTIAL["V2m"][0]])), "",
         "**口径**：本报告所有 KG 行统一为最终口径。original、(F)、(Q)、N1、N3、(F)-缺陷 取 `pooled.kg_rows`（与此前 pooled 报告同一来源、同一修正），"
         "V2-保留合并、V3-密集 的原始结果经同一读者修正（`Ctx.corr`）；ΔF1 用读者修正后的 F1，topN 10 的判对（第 4 节转移）为 EM 或 equiv-v1，topN 20 为 EM。"
         "此前对话中给出的「V3-密集 ext@10 初步数字」预览表口径不一致：其中 original 与 (F) 两行取自已做读者修正的缓存结果（与此前 pooled 报告逐位相同），"
         "N3、(F)-缺陷、V3-密集 三行为未做读者修正的原始结果。该预览表不得引用，以本报告为准。", "",
         "**失败调用**：阅读调用 5 次传输尝试全部失败时，atlas_rag 把答案记为 `[]` 并按 0 分计（读者修正会再按题目文本给出一个答案）。"
         "本报告把这些（题, 检索器）对从统计中剔除（`pooled.drop_failed`），不按 0 分或修正后的答案计；逐题合并只取全部检索器都有结果的题，"
         "所以剔除一个对即该题不参与该表。有失败对的 KG 在各小节末列出剔除的对数与题数、剔除前后的数字。", ""]
    det, trans_lines, skipped_all, sec = [], [], set(), 0
    for t, rts, tl in ((10, list(PE.RETRIEVERS), "topN 10（五检索器）"), (20, list(S3.TOPN_RETRIEVERS), "topN 20（SimpleGraph、ToG）")):
        sec += 1
        L += ["## %d. %s" % (sec, tl), ""]
        sub = 0
        sets = [("ext 1447", ("ext",)), ("bench 1000（dev + test）", ("dev", "test"))]
        if t == 10:
            sets.append(("dev 500（%s 只有此项）" % v2m, ("dev",)))
        for gname, splits in sets:
            sub += 1
            rows, skipped = kg_rows(cx, splits, t)
            skipped_all.update(skipped)
            right = cx.right(10) if t == 10 else cx.right(20)
            sc, sc0, fail = {}, {}, {}
            for k, v in rows.items():
                sc[k], _left, old, fail[k] = P.scores_dropped(v, rts, cx.right(10) if t == 10 else None)
                if old is not None:
                    sc0[k] = old
            rows = {k: P.drop_failed(v, rts)[0] for k, v in rows.items()}    # transitions: the failed pairs out too
            L += ["### %d.%d %s" % (sec, sub, gname), "", "相对 original：", ""] + CMP_HEAD
            for k in ORDER:
                if k in sc:
                    c = P.compare(sc[k], sc["original"], "f1", rts)
                    L.append(cmp_line(k, "original", c))
                    det.append("| %s | %s | %s − original | %s |" % (tl, gname, k, " | ".join("%+.2f" % x for x in c["per"]) + " |" * (5 - len(rts))))
                elif k == v2m:
                    L.append(blank_line(k, "original"))
            L += ["", "组间比较（逐题配对）：", ""] + CMP_HEAD
            for a, b in PAIRS:
                if a in sc and b in sc:
                    c = P.compare(sc[a], sc[b], "f1", rts)
                    L.append(cmp_line(a, b, c))
                    det.append("| %s | %s | %s − %s | %s |" % (tl, gname, a, b, " | ".join("%+.2f" % x for x in c["per"]) + " |" * (5 - len(rts))))
                elif v2m in (a, b):
                    L.append(blank_line(a, b))
            if v2m not in sc:
                L.append("")
                L.append("%s：%s。" % (v2m, NOT_RUN))
            L.append("")
            L += P.failure_lines(fail, sc, sc0, [(k, "original") for k in ORDER if k in sc] + [p for p in PAIRS if p[0] in sc and p[1] in sc], ("f1",), rts)
            for k in ORDER:
                if k in rows:
                    c = transitions(rows["original"], rows[k], rts, right)
                    trans_lines.append("| %s | %s | %s | %d | %d | %d | %d | %d | %+d |" % (tl, gname, k, sum(c.values()), c["对→对"], c["错→对"], c["对→错"], c["错→错"],
                                                                                    c["错→对"] - c["对→错"]))
    L += ["## 3. 逐检索器 Δ F1（百分点，同一批题）", "",
          "列：topN 10 依次为 %s；topN 20 依次为 %s（后三列空）。" % ("、".join(PE.LABEL[r] for r in PE.RETRIEVERS), "、".join(PE.LABEL[r] for r in S3.TOPN_RETRIEVERS)), "",
          "| topN | 题集 | 比较 | 第 1 列 | 第 2 列 | 第 3 列 | 第 4 列 | 第 5 列 |", "|---|---|---|---|---|---|---|---|"] + det
    L += ["", "## 4. 四种转移（相对 original，（题, 检索器）对；topN 10 判对 = EM 或 equiv-v1，topN 20 判对 = EM）", "",
          "| topN | 题集 | KG | 对数 | 对→对 | 错→对 | 对→错 | 错→错 | 净值 |", "|---|---|---|---|---|---|---|---|---|"] + trans_lines
    if skipped_all:
        L += ["", "未加入的 KG 行：%s。" % "；".join("%s（%s）" % s for s in sorted(skipped_all))]
    # ------------------------------------------------ 5. class A on dev (offline)
    B = D.dev_base()
    RR = {g: A.run_records(g) for g in GROUPS}
    IX = {g: V.Index2(RR[g]["kg"]) for g in GROUPS}
    drows, dright = D.dev_rows()
    res = D.flip_res(B, RR, IX, list(GROUPS), drows, dright)
    L += ["", "## 5. dev 上「证据被挤出」（对→错 A 类）的新进入条目来源（离线）", "",
          "A 类同 `flip_dev` / `dense_dev.md`（topN 10）。三元组检索器（Subgraph、ToG、SimpleGraph）的新进入条目映射回 refine 后 KG 的边，按来源分："
          "不在 original 中的边 —— replace 写入的（节点对为某条被接受 replace 的新三元组）、其余为新增边，再按宾语是否为描述性短语分（宾语超过 4 个词或以 a / an / the 开头，同前）；"
          "original 中有、关系变了的边 —— 关系合并过的 / insert 按替换规则改过关系的 / 其他；关系未变的边 —— 节点对为某条同义无变化改动的 / 其他。"
          "节点对按名称规范化后比较；一个条目对应多条边时取上表顺序中最靠前的类别。段落检索器（HippoRAG、HippoRAG2）的新进入条目为段落，不按边来源分。", ""]
    co = {g: crowd_out(res[g], B["kg0"], RR[g]["kg"], RR[g]["edits"]) for g in GROUPS}
    labs = [A.GLAB[g] for g in GROUPS]
    L += ["| | %s |" % " | ".join(labs), "|---|%s" % ("---|" * len(GROUPS)),
          "| A 类对数 | %s |" % " | ".join(str(co[g][0]["triple"] + co[g][0]["passage"]) for g in GROUPS),
          "| 其中三元组检索器 | %s |" % " | ".join(str(co[g][0]["triple"]) for g in GROUPS),
          "| 其中段落检索器（新进入段落数） | %s |" % " | ".join("%d（%d）" % (co[g][0]["passage"], co[g][0]["passage_entries"]) for g in GROUPS),
          "| 三元组检索器中无新进入条目的对 | %s |" % " | ".join(str(co[g][0]["no_entry"]) for g in GROUPS), "",
          "三元组检索器的新进入条目（每组两列：条目数及占比、含该类条目的对数）：", "",
          "| 来源 | %s |" % " | ".join("%s 条目 | %s 对" % (x, x) for x in labs), "|---|%s" % ("---|---|" * len(GROUPS))]
    for c in CAT:
        L.append("| %s | %s |" % (CLAB[c], " | ".join("%s | %d" % (FD.pct(co[g][1][c], sum(co[g][1].values())), co[g][2][c]) for g in GROUPS)))
    L.append("| 合计 | %s |" % " | ".join("%d | %d" % (sum(co[g][1].values()), co[g][0]["triple"]) for g in GROUPS))
    # ------------------------------------------------ 6. cost
    L += ["", "## 6. 费用", "", "| 项 | %s |" % " | ".join(labs), "|---|%s" % ("---|" * len(GROUPS))]
    def job_cost(g, s, t):
        c = BF.cost_of([(ev_dir(g)(None, s, t) / "attempts.jsonl", PE.READER_ENV)])
        if in_scope(g, s, t):
            return "$%.4f" % c
        if STOPPED_PARTIAL.get(g) == (s, t):
            return "未跑完：停于 %d / %d 题，$%.4f（未使用）" % (lines(ev_dir(g)(None, s, t) / "results.jsonl"), NQ[s], c)
        return "未跑"
    for _x, s, t, _r in jobs():
        L.append("| 评测 %s@%d%s | %s |" % (s, t, "（dev 那一轮）" if (s, t) == ("dev", 10) else "", " | ".join(job_cost(g, s, t) for g in GROUPS)))
    pc = {}
    for g in GROUPS:
        r = post_root(g)
        pc[g] = BF.cost_of([(p, PE.READER_ENV) for p in r.glob("post*/reader_fix*/attempts.jsonl")] + [(p, "QCOVER_JUDGE") for p in r.glob("post*/equiv*/attempts.jsonl")])
    L.append("| 读者修正 + equiv-v1（该组 post 目录累计，含 dev 那一轮%s） | %s |" % ("；V2-保留合并 的目录与 V2 共用" if "V2m" in GROUPS else "",
                                                                       " | ".join("$%.4f" % pc[g] for g in GROUPS)))
    b = base()
    L += ["", "本轮费用（守卫计数，自首次启动起，含 %s 停止前的部分评测）：$%.4f，守卫上限 $%.2f。阅读修正时找不到修正回复的输出数：%s。" % (v2m,
        total() - b, LIMIT_USD, "；".join("%s %d" % kv for kv in sorted(cx.missing.items()) if kv[1]) or "0")]
    est = BASE / "estimate.json"
    if est.exists():
        e = json.loads(est.read_text(encoding="utf-8"))
        L.append("运行前估计：合计 $%.2f（上界 $%.2f）；%s。" % (e["total"], e["upper"], "；".join("%s $%.2f（上界 $%.2f）" % (A.GLAB[g], e[g]["total"], e[g]["upper"]) for g in GROUPS)))
    L.append("")
    return L


def report():
    import chain_check as C
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with C.NetGuard() as g:
        L = run_report()
    L += ["## 运行", "", "生成本报告时的联网连接尝试：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "full_2wiki.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    os.environ["DQ_SETTING"] = "2wiki"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    cmd = sys.argv[1:] or [""]
    if cmd == ["estimate"]:
        estimate()
    elif cmd == ["run"]:
        run()
    elif cmd == ["report"]:
        report()
    elif len(cmd) == 2 and cmd[0] in ("eval", "post") and cmd[1] in RUN:
        (stage_eval if cmd[0] == "eval" else stage_post)(cmd[1])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
