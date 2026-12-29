"""Defect-driven questions for (F), 2wiki full run, with an edit-count matched N3 sample. Numbers only.

    PYTHONPATH=src:third_party python experiments/defect_full.py estimate    # offline: cost and time
    PYTHONPATH=src:third_party python experiments/defect_full.py run         # every stage under the spending guard
    PYTHONPATH=src:third_party python experiments/defect_full.py report      # reports/defect_q/2wiki.md

defect_q with DQ_SETTING=2wiki: every (F) region and anchor group of batch_full, the region's (F) focus passages plus the
passages assigned by title entity (1500-word cap), defect-gen-v1 questions, refine batch-v1-direct with (F)'s batches and
edit limits (old_fact with the edit's question), edit judge (50 random, edit-v1-nq; the 122 dev facts' hits), 50 defect
questions checked. N3-sample-2: matched.stage_sample with (F)-defect's accepted changes per kind as the target. Both KGs
evaluated as the final protocol (batch_nq.stage_eval / stage_post: one job at a time, 48 workers, no backoff). The guard
stops the run when the money spent from its first start passes LIMIT_USD.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

os.environ["DQ_SETTING"] = "2wiki"
from qcover import config  # noqa: E402

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))

BASE = REPO / "runs" / "defect_q" / "2wiki"
S2 = BASE / "s2"
REP = config.reports_dir() / "defect_q"
SEED = config.seed()
LIMIT_USD = 5.0


def fd_rdir():
    return BASE / "Fd" / "runs" / "Fd"


def s2_rdir():
    return S2 / "runs" / "S2"


def fd_eval(_setting, split, t):
    return BASE / "eval" / ("%s@%d" % (split, t))


def s2_eval(_setting, split, t):
    return S2 / "eval" / ("%s@%d" % (split, t))


# ---------------------------------------------------------------- stages
def stage_s2():
    import matched as MT
    return MT.stage_sample(target=MT.target_of(fd_rdir()), rd=s2_rdir(), out=S2, name="S2")


def stage_eval(which):
    import batch_nq as N
    if which == "fd":
        N.stage_eval("2wiki", ev=fd_eval, data=lambda s: fd_rdir() / "export", od=lambda s: BASE)
    else:
        N.stage_eval("2wiki", ev=s2_eval, data=lambda s: s2_rdir() / "export", od=lambda s: S2)


def stage_post(which):
    import batch_nq as N
    N.stage_post(("2wiki",), ev=fd_eval if which == "fd" else s2_eval, root=BASE if which == "fd" else S2)


def spent():
    import batch_full as BF
    import refine_downstream_paper_eval as PE
    parts = [(BASE / "Fd" / "gen" / "attempts.jsonl", "QCOVER_JUDGE"), (BASE / "Fd" / "check" / "attempts.jsonl", "QCOVER_JUDGE"),
             (fd_rdir() / "llm_attempts.jsonl", "QCOVER_REFINE"), (fd_rdir() / "attempts.jsonl", "QCOVER_JUDGE"),
             (BASE / "Fd" / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]
    for root in (BASE, S2):
        parts += [(p, PE.READER_ENV) for p in root.glob("eval/*@*/attempts.jsonl")]
        parts += [(p, PE.READER_ENV) for p in root.glob("post*/reader_fix*/attempts.jsonl")] + [(p, "QCOVER_JUDGE") for p in root.glob("post*/equiv*/attempts.jsonl")]
    return BF.cost_of(parts)


def run():
    me, dq = str(REPO / "experiments" / "defect_full.py"), str(REPO / "experiments" / "defect_q.py")
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "STOPPED").unlink(missing_ok=True)
    bp = BASE / "spent_base.txt"                                   # kept across pauses: the limit covers the whole run
    base = float(bp.read_text()) if bp.exists() else spent()
    bp.write_text("%.4f\n" % base, encoding="utf-8")
    stages = [[dq, "sample"], [dq, "gen"], [dq, "check"], [dq, "refine", "Fd"], [dq, "judge", "Fd"], [me, "s2"], [me, "eval", "fd"], [me, "eval", "s2"],
              [me, "post", "fd"], [me, "post", "s2"], [me, "report"]]
    env = dict(os.environ, DQ_SETTING="2wiki")
    for st in stages:
        if st[1] == "sample" and (BASE / "sample.json").exists():
            continue
        p = subprocess.Popen([sys.executable] + st, env=env)
        while p.poll() is None:
            time.sleep(60)
            s = spent() - base
            (BASE / "spent.txt").write_text("%.4f\n" % s, encoding="utf-8")
            if s > LIMIT_USD:
                p.terminate()
                (BASE / "STOPPED").write_text("spent $%.4f > $%.2f in %s\n" % (s, LIMIT_USD, " ".join(st[1:])), encoding="utf-8")
                raise SystemExit("stopped: spent $%.4f" % s)
        if p.returncode:
            raise SystemExit("%s failed (rc %d)" % (" ".join(st[1:]), p.returncode))
    print("done, spent $%.4f" % (spent() - base), flush=True)


# ---------------------------------------------------------------- estimate (offline)
def estimate():
    """Generation and refine inputs rendered (characters / 3.5); outputs and old_fact cost per edit limit (questions per
    group) as the sample's (F)-defect run; evaluation and post as N3-sample's in matched (per KG)."""
    import batch_full as BF
    import defect_q as DQ
    import text_grounded_generate as TG
    from qcover.refine import batch as BB
    s, text, graph = DQ.sample(), DQ.text_dict(), DQ.kg()
    sd = REPO / "runs" / "defect_q"
    sq = N_jsonl(sd / "Fd" / "questions.jsonl")
    gu = _usage([(sd / "Fd" / "gen" / "attempts.jsonl", "QCOVER_JUDGE")])
    rin, rout = TG._price("QCOVER_REFINE")
    jin, jout = TG._price("QCOVER_JUDGE")
    groups = sum(len(s["reg"][str(r)]["anchors"]) for r in s["regions"])
    gin = sum(len(m["content"]) for r in s["regions"] for m in DQ.gen_messages(s["reg"][str(r)], text, graph)[1]) / 3.5
    q_per_group = len(sq) / 622
    gout = gu[3] / 622 * groups
    rd = sd / "Fd" / "runs" / "Fd"
    recs = N_jsonl(rd / "queries.jsonl")
    ss = json.loads((sd / "sample.json").read_text(encoding="utf-8"))
    lim0 = sum(ss["reg"][str(r)]["max_edits"] for r in ss["regions"])
    tout0 = sum(r["completion_tokens"] for r in recs)
    rel0 = BF.cost_of([(rd / "attempts.jsonl", "QCOVER_JUDGE")])
    its = DQ.items("Fd", s, text)
    for it in its:
        n = round(len(s["reg"][str(it["meta"]["region"])]["anchors"]) * q_per_group)
        it["questions"], it["qids"] = ["x" * 90] * n, ["q"] * n
    chars = sum(len(m["content"]) for it in its for m in BB.messages("batch-v1-direct", *BB.render(graph, it["edges"], it["passages"])[::2], it["questions"],
                                                                       it["max_edits"]))
    lim = sum(it["max_edits"] for it in its)
    mt = REPO / "runs" / "matched"
    import refine_downstream_paper_eval as PE
    ev_s = BF.cost_of([(p, PE.READER_ENV) for p in (mt / "2wiki").glob("eval/*@*/attempts.jsonl")])
    post_s = BF.cost_of([(p, PE.READER_ENV) for p in mt.glob("post*/reader_fix*/attempts.jsonl")] + [(p, "QCOVER_JUDGE") for p in mt.glob("post*/equiv*/attempts.jsonl")])
    out = dict(regions=len(s["regions"]), groups=groups, over_words=sum(1 for r in s["regions"] if s["reg"][str(r)]["left_out"]),
               left_out=sum(len(s["reg"][str(r)]["left_out"]) for r in s["regions"]),
               gen=dict(calls=len(s["regions"]), input_tokens=gin, output_tokens=gout, questions=round(q_per_group * groups), cost=(gin * jin + gout * jout) / 1e6),
               check=50 * 0.00015,
               refine=dict(batches=len(its), input_tokens=chars / 3.5, output_tokens=tout0 / lim0 * lim,
                           cost=(chars / 3.5 * rin + tout0 / lim0 * lim * rout) / 1e6, relation_judge=rel0 / lim0 * lim),
               edit_judge=0.03, eval_post_per_kg=ev_s + post_s)
    out["total"] = out["gen"]["cost"] + out["check"] + out["refine"]["cost"] + out["refine"]["relation_judge"] + out["edit_judge"] + 2 * out["eval_post_per_kg"]
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "estimate.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def N_jsonl(p):
    import batch_nq as N
    return N._jsonl(p) if p.exists() else []


def _usage(parts):
    import fix_report as FRP
    return FRP.usage([p for p in parts if p[0].exists()])


# ---------------------------------------------------------------- report
def sampled_edit_strings(target):
    """Edit strings (as the judge saw them) of the N3 changes a sample with this target takes."""
    import batch_n3 as N3
    import matched as MT
    us = MT.units(N3.rdir("2wiki"))
    taken, _st = MT.sample_units(us, target)
    out = set()
    for u in us:
        if u["id"] in taken:
            t = u["edit"]["triple"] if not u["update"] else (u["update"]["sub"], u["update"]["proposed"], u["update"]["obj"])
            out.add("Insert the fact: (%s, %s, %s)" % tuple(t))
    return out


def hit_sets(ej, group, only=None):
    """{fact qid: [hit rows judged correct]} of a group (only: edit strings to keep)."""
    out = {}
    for r in ej:
        if r["kind"] == "hit" and r["group"] == group and r["verdict"] == "correct" and (only is None or r["edit"] in only):
            out.setdefault(r["qid"], []).append(r)
    return out


def report():
    import batch_n3 as N3
    import batch_nq as N
    import defect_q as DQ
    import fix_report as FRP
    import matched as MT
    import pooled as P
    import refine_downstream_paper_eval as PE
    from collections import Counter
    pct = lambda a, b: "%d / %d（%.1f%%）" % (a, b, 100 * a / b) if b else "—"  # noqa: E731
    s = DQ.sample()
    cx = FRP.Ctx()
    for root in (N.OUT, N3.OUT, MT.ROOT, BASE, S2):
        cx.fix.update(N.n1_fixes(root))
        cx.jd.update(N.n1_judged(root))
    S3 = cx.S3
    # pooled comparisons
    pairs = [("(F)-缺陷", "N3-抽样-2"), ("(F)-缺陷", "original"), ("(F)-缺陷", "(F)"), ("(F)-缺陷", "N1"), ("(F)-缺陷", "N3")]
    sec, main, body = 0, None, []
    for t, rts, metrics in ((10, list(PE.RETRIEVERS), P.METRICS10), (20, list(S3.TOPN_RETRIEVERS), P.METRICS20)):
        for gname, splits in (("bench 1000（dev + test）", ("dev", "test")), ("ext 1447", ("ext",))):
            sec += 1
            rows, skipped = P.kg_rows("2wiki", cx, splits, t)
            sc = {k: P.scores(v, rts, cx.right(10) if t == 10 else None)[0] for k, v in rows.items()}
            body += ["### 2.%d %s，topN = %d" % (sec, gname, t), "", "| 比较 | 指标 | 题数 | Δ（百分点） | 95% 区间 | p | 变好 / 变差 | 检索器 + / − |", "|---|---|---|---|---|---|---|---|"]
            det = []
            for a, b in pairs:
                if a not in sc or b not in sc:
                    continue
                for m in metrics:
                    c = P.compare(sc[a], sc[b], m, rts)
                    if t == 10 and gname.startswith("ext") and (a, b) == pairs[0] and m == "f1":
                        main = c
                    body.append("| %s − %s | %s | %d | %+.2f | [%+.2f, %+.2f] | %.3g | %d / %d | %d / %d |" % (a, b, P.MLAB[m], c["n"], c["mean"], c["lo"], c["hi"],
                                                                                                  c["p_sign"], c["up"], c["down"], c["pos"], c["neg"]))
                    det.append("| %s − %s | %s | %s |" % (a, b, P.MLAB[m], " | ".join("%+.2f" % x for x in c["per"])))
            body += ["", "逐检索器 Δ：", "", "| 比较 | 指标 | %s |" % " | ".join(PE.LABEL[r] for r in rts), "|---|---|%s" % ("---|" * len(rts))] + det + [""]
            if skipped:
                body += ["未加入：%s。" % "；".join("%s（%s）" % x for x in skipped), ""]
    L = ["# 缺陷出题的 (F)：2wiki 全量与配平对照", "",
         "代码：`experiments/defect_full.py`、`experiments/defect_q.py`；结果在 `runs/defect_q/2wiki/`（git 忽略）。只列数字，不作结论。出题与 refine 都不使用任何 bench 信息；"
         "模型 DeepSeek V4.1 Flash，全部调用走缓存；评测一次一个任务、48 并发、不降并发。", ""]
    if main:
        L += ["**主指标（ext 1447，topN 10，五检索器逐题合并 ΔF1）：(F)-缺陷 − N3-抽样-2 = %+.2f 百分点，95%% 区间 [%+.2f, %+.2f]，p = %.3g，检索器 + / − = %d / %d。**" % (
            main["mean"], main["lo"], main["hi"], main["p_sign"], main["pos"], main["neg"]), ""]
    gq = [q for qq in DQ.gen_rows().values() for q in qq]
    gr = N_jsonl(BASE / "Fd" / "gen_regions.jsonl")
    kinds = sum((Counter(r["kinds"]) for r in gr), Counter())
    chk = N_jsonl(BASE / "Fd" / "check.jsonl")
    ug, uc = _usage([(BASE / "Fd" / "gen" / "attempts.jsonl", "QCOVER_JUDGE")]), _usage([(BASE / "Fd" / "check" / "attempts.jsonl", "QCOVER_JUDGE")])
    ngroups = sum(len(s["reg"][str(r)]["anchors"]) for r in s["regions"])
    L += ["## 1. 出题", "",
          "区域 %d 个（同原 (F)），小组 %d 个，每小组最多 %d 题。段落 = 区域原有的 (F) 焦点段落 + 按标题实体分到该区域的段落；1500 词上限：超限区域 %d 个、跳过段落 %d 个。" % (
              len(s["regions"]), ngroups, DQ.K, sum(1 for r in s["regions"] if s["reg"][str(r)]["left_out"]), sum(len(s["reg"][str(r)]["left_out"]) for r in s["regions"])),
          "调用 %d 次（缓存 %d），token %d / %d，费用 $%.4f；题目 %d 道（缺失 %d、错误 %d、无缺陷 %d）。小组：缺失 %d、错误 %d、无缺陷 %d、没有输出 %d。" % (
              ug[0], ug[1], ug[2], ug[3], ug[4], len(gq), sum(1 for q in gq if q["defect"] == "missing"), sum(1 for q in gq if q["defect"] == "wrong"),
              sum(1 for q in gq if q["defect"] == "none"), kinds["missing"], kinds["wrong"], kinds["none"], kinds["no_output"]),
          "随机 %d 道缺陷题（种子 %d）用 defect-check-v1 判定：给不出 %d、给错 %d、能给出 %d、无判定 %d；「确实给不出或给错」%s；费用 $%.4f。" % (
              len(chk), SEED, sum(1 for x in chk if x["verdict"] == "missing"), sum(1 for x in chk if x["verdict"] == "wrong"), sum(1 for x in chk if x["verdict"] == "gives"),
              sum(1 for x in chk if x["verdict"] is None), pct(sum(1 for x in chk if x["verdict"] in ("missing", "wrong")), len(chk)), uc[4]), "",
          "## 2. 下游评测：五检索器逐题合并", "",
          "口径同 `reports/pooled/2wiki.md`（topN 10：读者修正 + equiv-v1，F1 / EM / 判对率；topN 20：F1 / EM；配对 bootstrap 10000 次，种子 %d；p 为符号检验）。"
          "(F) 为修复后的结果。" % SEED, ""] + body
    # refine, hits
    fdj = N_jsonl(BASE / "Fd" / "edit_judge.jsonl")
    ej1, ej3, fj = N._jsonl(N.out_dir("2wiki") / "edit_judge.jsonl"), N._jsonl(N3.out_dir("2wiki") / "edit_judge.jsonl"), N.f_judgments("2wiki")
    t1, t2 = MT.f_target(), MT.target_of(fd_rdir())
    s1, s2s = sampled_edit_strings(t1), sampled_edit_strings(t2)
    hs = {"(F)": hit_sets(fj, "F"), "N1": hit_sets(ej1, "N1"), "N3": hit_sets(ej3, "N3"), "N3-抽样": hit_sets(ej3, "N3", s1),
          "N3-抽样-2": hit_sets(ej3, "N3", s2s), "(F)-缺陷": hit_sets(fdj, "Fd")}
    runs = {"(F)": N.f_rdir("2wiki"), "N1": N.rdir("2wiki"), "N3": N3.rdir("2wiki"), "N3-抽样": MT.sample_dir(), "N3-抽样-2": s2_rdir(), "(F)-缺陷": fd_rdir()}
    prec = {"(F)": N.verdicts([r for r in ej1 if r["group"] == "F" and r["kind"] == "sample_nq"]), "N1": N.verdicts([r for r in ej1 if r["group"] == "N1" and r["kind"] == "sample"]),
            "N3": N.verdicts([r for r in ej3 if r["group"] == "N3" and r["kind"] == "sample"]), "(F)-缺陷": N.verdicts([r for r in fdj if r["group"] == "Fd" and r["kind"] == "sample"])}
    L += ["## 3. refine 与 dev 命中", "",
          "N3-抽样 / N3-抽样-2：从 N3 被接受的改动中按类型抽到 (F) / (F)-缺陷 的数量（种子 %d，依赖规则同配平报告）；命中为离线统计（N3 的命中改动中被抽中的，沿用 N3 的判定）。"
          "编辑精度：随机 50 条，edit-v1-nq（(F) 为同一判定的重判）。" % SEED, "",
          "| | 批数 | 提出的改动 | 新增边 | 关系替换 / 合并 | 证据不符率 | 编辑精度 | dev 命中（122） | 命中 / 新增边 |", "|---|---|---|---|---|---|---|---|---|"]
    for k, rd in runs.items():
        st = N.refine_stats(rd)
        sampled = k.startswith("N3-抽样")
        L.append("| %s | %s | %s | %d | %d / %d | %s | %s | %d | %.4f |" % (
            k, "—" if sampled else st["batches"], "—" if sampled else st["proposed"], st["added"], st["relation"].get("replace", 0), st["relation"].get("merge", 0),
            "—" if sampled else pct(st["status"].get("bad_evidence", 0), st["proposed"]), pct(prec[k]["correct"], prec[k]["n"]) if k in prec else "—",
            len(hs[k]), len(hs[k]) / st["added"] if st["added"] else 0))
    sa = json.loads((S2 / "sample.json").read_text(encoding="utf-8")) if (S2 / "sample.json").exists() else {}
    if sa:
        L += ["", "N3-抽样-2 的抽样：目标 %s；抽中 %s；因依赖跳过 %s；不足 %s；重放时缺判定 %d。" % (
            json.dumps(sa.get("target"), ensure_ascii=False), json.dumps(sa["taken"]), json.dumps(sa["passed_over"]), json.dumps(sa["short"]), sa.get("verdict_missing", 0))]
    a, b = set(hs["(F)-缺陷"]), set(hs["N3"])
    facts = {f["qid"]: f for f in N.dev_facts("2wiki")}
    L += ["", "(F)-缺陷 与 N3 的命中：共同 %d，只有 (F)-缺陷 %d，只有 N3 %d。" % (len(a & b), len(a - b), len(b - a)), "", "(F)-缺陷 独有的命中：", ""]
    for q in sorted(a - b):
        f = facts[q]
        e = hs["(F)-缺陷"][q][0]
        rel = e["edit"][len("Insert the fact: ("):-1].split(", ")
        L.append("- %s：事实句「%s」；缺失三元组 (%s)（%s）；命中的改动 %s（写入方式：%s，归类：%s）" % (
            q, f["sentence"], ", ".join(f["gap"]["missing_fact"]), MT.qrel(f["gap"]["missing_fact"][1]), e["edit"], e.get("change"),
            MT.qrel(rel[1] if len(rel) >= 3 else "")))
    cats = [lab for lab, _k in MT.QREL] + ["其他"]
    rel = {k: MT.added_relations(rd) for k, rd in runs.items()}
    L += ["", "## 4. 新增边的关系类型（同配平报告第 4 节）", "", "| 类别 | %s |" % " | ".join(rel), "|---|%s" % ("---|" * len(rel))]
    for c in cats:
        L.append("| %s | %s |" % (c, " | ".join(pct(rel[k][c], sum(rel[k].values())) for k in rel)))
    import batch_full as BF
    fgen = _usage([(BF.OUT / "gen" / "attempts.jsonl", "QCOVER_JUDGE")])
    fref = _usage([(N.f_rdir("2wiki") / "llm_attempts.jsonl", "QCOVER_REFINE")])
    frel = _usage([(N.f_rdir("2wiki") / "attempts.jsonl", "QCOVER_JUDGE")])
    dref, drel = _usage([(fd_rdir() / "llm_attempts.jsonl", "QCOVER_REFINE")]), _usage([(fd_rdir() / "attempts.jsonl", "QCOVER_JUDGE")])
    base = float((BASE / "spent_base.txt").read_text()) if (BASE / "spent_base.txt").exists() else 0.0
    L += ["", "## 5. 调用与费用", "", "| | 出题调用 | refine 调用 | old_fact 调用 | 合计 |", "|---|---|---|---|---|",
          "| 原 (F) | %d | %d | %d | %d |" % (fgen[0], fref[0], frel[0], fgen[0] + fref[0] + frel[0]),
          "| (F)-缺陷 | %d | %d | %d | %d |" % (ug[0], dref[0], drel[0], ug[0] + dref[0] + drel[0]), "",
          "原 (F) 的出题调用为 batch_full 的 single-v3 出题（(E)、(F) 共用）。本轮费用（守卫计数）：$%.4f，守卫上限 $%.2f。阅读修正时找不到修正回复的输出数：%s。" % (
              spent() - base, LIMIT_USD, "；".join("%s %d" % kv for kv in sorted(cx.missing.items()) if kv[1]) or "0"), ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "2wiki.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    cmd = sys.argv[1:] or [""]
    if cmd == ["estimate"]:
        estimate()
    elif cmd == ["run"]:
        run()
    elif cmd == ["s2"]:
        stage_s2()
    elif cmd[0] == "eval" and len(cmd) == 2:
        stage_eval(cmd[1])
    elif cmd[0] == "post" and len(cmd) == 2:
        stage_post(cmd[1])
    elif cmd == ["report"]:
        report()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
