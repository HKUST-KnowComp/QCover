"""Edit-count matched control, N3 on 2wiki. Numbers only.

    PYTHONPATH=src:third_party python experiments/matched.py run      # N3 refine (resumed) + judges, N3-sample, evaluations, report
    PYTHONPATH=src:third_party python experiments/matched.py report   # reports/matched/2wiki.md

0. N3's 2wiki run finished from its newest checkpoint (batch_n3), its old_fact and edit judges.
1. Target: (F)'s accepted changes by kind (new edges, relation replace, relation merge), read from reports/batch_nq/2wiki.md.
2. N3-sample: from N3's accepted changes, per kind a random set of (F)'s size (seed 2026). Dependencies: a relation
   update needs the edge it changed and the relation it found there, so it is taken only when the N3 insert that made
   the edge (if N3 made it) and every earlier N3 update of the same edge are taken too; otherwise it is passed over and
   the next one of the permutation is tried (nothing is added to make it fit). The taken changes are replayed in N3's
   order from the original KG through the same writer (single_edge's _insert_edge: inserts, relation replace / merge with
   the recorded verdict; the edge vectors computed as N3's) and exported as every run (qcover.refine.export).
3. N3-limited (B): not run here (k_of / cap_items give its limit).
4. Evaluations as the final protocol (batch_nq.stage_eval / stage_post): N3 and N3-sample; one job at a time.
5. New edges' relations by the relations 2wiki asks about.
Spending: a guard stops the run when the money spent from its start passes LIMIT_USD.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import batch_n3 as N3  # noqa: E402
import batch_nq as N  # noqa: E402

ROOT = REPO / "runs" / "matched"
OUT = ROOT / "2wiki"
REP = config.reports_dir() / "matched"
SEED = config.seed()
LIMIT_USD = 4.0
KINDS = ("insert", "replace", "merge")
KLAB = {"insert": "新增边", "replace": "关系替换", "merge": "关系合并"}
# the relations 2wiki asks about (first match wins; parents before children and birth)
QREL = [("导演", ["direct"]), ("父母", ["son of", "daughter of", "child of", "born to", "father", "mother", "parent"]),
        ("子女", ["son", "daughter", "child"]), ("配偶", ["marri", "marry", "spouse", "wife", "husband", "consort", "wed"]),
        ("出生日期 / 地点", ["born", "birth", "native"]), ("死亡日期 / 地点", ["died", "death", "dead", "passed away"]),
        ("安葬地", ["buried", "burial", "interred", "grave", "tomb"]), ("国籍", ["citizen", "nationality", "national"]),
        ("发行日期", ["release", "publish", "premier", "aired", "debut", "issued"])]


# ---------------------------------------------------------------- target, B's limit
def f_target():
    """(F)'s numbers from reports/batch_nq/2wiki.md: batches, proposed, accepted per kind."""
    want = {"批数": "batches", "提出的改动": "proposed", "新增边（added）": "insert", "关系更新 replace": "replace", "关系更新 merge": "merge"}
    out = {}
    for line in (config.reports_dir() / "batch_nq" / "2wiki.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and cells[0] in want and want[cells[0]] not in out:
            out[want[cells[0]]] = int(cells[1])
    return out


def k_of(proposed, batches):
    """B's per-batch limit: (F)'s proposed changes per batch, rounded up."""
    return math.ceil(proposed / batches)


def cap_items(its, k):
    """B's items: N3's with the edit limit k."""
    return [dict(it, max_edits=k) for it in its]


# ---------------------------------------------------------------- 2. N3-sample
def pair(s, o):
    return (" ".join(str(s).lower().split()), " ".join(str(o).lower().split()))


def units(rd):
    """N3's accepted changes in its order: dict(id, kind, batch, edit, pair, update)."""
    out = []
    for r in N._jsonl(rd / "queries.jsonl"):
        for k, e in enumerate(r["edits"]):
            if e["status"] != "ok":
                continue
            if "added" in (e.get("write_outcomes") or []):
                out.append(dict(id=len(out), kind="insert", batch=r["qid"], edit=e, pair=pair(e["triple"][0], e["triple"][2]), update=None))
            for u in e.get("relation_updates") or []:
                if u["mode"] in ("replace", "merge"):
                    out.append(dict(id=len(out), kind=u["mode"], batch=r["qid"], edit=e, pair=pair(u["sub"], u["obj"]), update=u))
    return out


def deps(us):
    """{unit id: [ids it needs]}: an update needs the insert that made its edge (if any) and the earlier updates of it."""
    made, prev, out = {}, {}, {}
    for u in us:
        if u["kind"] == "insert":
            made.setdefault(u["pair"], u["id"])
            out[u["id"]] = []
        else:
            need = ([made[u["pair"]]] if u["pair"] in made else []) + prev.get(u["pair"], [])
            out[u["id"]] = need
            prev.setdefault(u["pair"], []).append(u["id"])
    return out


def sample_units(us, target, seed=SEED):
    """Per kind, target[kind] units by a seeded permutation; an update only with all it needs taken (passed over
    otherwise, the next one tried; repeated until nothing changes). -> (taken ids, stats)."""
    rng = np.random.default_rng(seed)
    dep = deps(us)
    perm = {k: [us[i]["id"] for i in rng.permutation(len(us)) if us[i]["kind"] == k] for k in KINDS}
    taken, n = set(), {k: 0 for k in KINDS}
    for i in perm["insert"][:target["insert"]]:
        taken.add(i)
        n["insert"] += 1
    changed = True
    while changed:
        changed = False
        for k in ("replace", "merge"):
            for i in perm[k]:
                if n[k] >= target[k]:
                    break
                if i not in taken and all(d in taken for d in dep[i]):
                    taken.add(i)
                    n[k] += 1
                    changed = True
    passed = {}
    for k in ("replace", "merge"):
        last = len(perm[k]) - 1 if n[k] < target[k] else max((perm[k].index(i) for i in taken if us[i]["kind"] == k), default=-1)
        passed[k] = sum(1 for i in perm[k][:last + 1] if i not in taken)       # short: every one left out was passed over
    stats = dict(available={k: sum(1 for u in us if u["kind"] == k) for k in KINDS}, taken=n, passed_over=passed, carried=0,
                 short={k: max(0, target[k] - n[k]) for k in KINDS})
    return taken, stats


def sample_dir():
    return OUT / "runs" / "S"


def target_of(rd):
    """Accepted changes per kind of a refine run (new edges, relation replace, relation merge): a sampling target."""
    st = N.refine_stats(rd)
    return dict(insert=st["added"], replace=st["relation"].get("replace", 0), merge=st["relation"].get("merge", 0))


def stage_sample(target=None, rd=None, out=None, name="S"):
    """N3-sample: replay the taken changes from the original KG through the writer, export. target / rd / out / name:
    another sample (defect_full's N3-sample-2: (F)-defect's counts) in its own directory."""
    rd, out = rd or sample_dir(), out or OUT
    if (rd / "summary.json").exists():
        return rd
    us = units(N3.rdir("2wiki"))
    taken, stats = sample_units(us, target or f_target())
    by_batch, wrong = {}, {}
    for u in us:
        if u["id"] not in taken:
            continue
        e = u["edit"]
        by_batch.setdefault(u["batch"], []).append(dict(op="insert", triple=list(e["triple"]), evidence=e["evidence"]))
        if u["update"]:
            x = u["update"]
            wrong[(x["sub"], x["old"], x["obj"])] = x["mode"] == "replace"
    miss = []

    def is_wrong(_q, triple, _chunk):
        t = tuple(triple)
        if t not in wrong:
            miss.append(t)
        return wrong.get(t, False)

    class Replay:
        """A client answering each batch with its taken edits (no call)."""
        def complete(self, body, meta, draw=0, parse=None, **kw):
            text = json.dumps(dict(edits=by_batch.get(meta["key"], [])), ensure_ascii=False)
            res = dict(status="ok", text=text, usage={}, cached=True, finish_reason="stop", n_attempts=1)
            if parse:
                res["parse_status"], res["parsed"], res["parse_error"] = parse(text)
            return res
    out.mkdir(parents=True, exist_ok=True)
    N.stage_refine("2wiki", client=Replay(), model="replay", extra={}, judge=is_wrong, its=N3.items("2wiki"), name=name, rd=rd, export=True)
    stats["verdict_missing"] = len(miss)
    (out / "sample.json").write_text(json.dumps(dict(stats, target=target or f_target()), ensure_ascii=False, indent=1), encoding="utf-8")
    return rd


# ---------------------------------------------------------------- evaluations
def eval_dir(_setting, split, t):
    return OUT / "eval" / ("%s@%d" % (split, t))


def stage_eval():
    N.stage_eval("2wiki", ev=eval_dir, data=lambda s: sample_dir() / "export", od=lambda s: OUT)


def stage_post():
    N.stage_post(("2wiki",), ev=eval_dir, root=ROOT)


# ---------------------------------------------------------------- spending guard
def spent():
    import batch_full as BF
    import refine_downstream_paper_eval as PE
    n3, nq = REPO / "runs" / "batch_n3", N3.out_dir("2wiki")
    parts = [(N3.rdir("2wiki") / "llm_attempts.jsonl", "QCOVER_REFINE"), (N3.rdir("2wiki") / "attempts.jsonl", "QCOVER_JUDGE"),
             (nq / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]
    parts += [(p, PE.READER_ENV) for p in nq.glob("eval/*@*/attempts.jsonl")] + [(p, PE.READER_ENV) for p in OUT.glob("eval/*@*/attempts.jsonl")]
    for root in (n3, ROOT):
        parts += [(p, PE.READER_ENV) for p in root.glob("post*/reader_fix*/attempts.jsonl")] + [(p, "QCOVER_JUDGE") for p in root.glob("post*/equiv*/attempts.jsonl")]
    return BF.cost_of(parts)


def run():
    """Each stage in its own process, the guard checking the spending every minute."""
    me = str(REPO / "experiments" / "matched.py")
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "STOPPED").unlink(missing_ok=True)
    bp = ROOT / "spent_base.txt"                                   # kept across pauses: the limit covers the whole run
    base = float(bp.read_text()) if bp.exists() else spent()
    bp.write_text("%.4f\n" % base, encoding="utf-8")
    stages =[["n3", "refine"], ["n3", "judge"], ["sample"], ["n3", "eval"], ["eval"], ["n3", "post"], ["post"], ["report"]]
    for st in stages:
        p = subprocess.Popen([sys.executable, me] + st)
        while p.poll() is None:
            time.sleep(60)
            s = spent() - base
            (ROOT / "spent.txt").write_text("%.4f\n" % s, encoding="utf-8")
            if s > LIMIT_USD:
                p.terminate()
                (ROOT / "STOPPED").write_text("spent $%.4f > $%.2f in %s\n" % (s, LIMIT_USD, " ".join(st)), encoding="utf-8")
                raise SystemExit("stopped: spent $%.4f" % s)
        if p.returncode:
            raise SystemExit("%s failed (rc %d)" % (" ".join(st), p.returncode))
    print("done, spent $%.4f" % (spent() - base), flush=True)


# ---------------------------------------------------------------- report
def qrel(rel):
    r = " " + " ".join(re.sub(r"[^\w\s]|_", " ", str(rel).lower()).split())
    for lab, ks in QREL:
        if any(" " + k in r for k in ks):
            return lab
    return "其他"


def added_relations(rd):
    from qcover.refine import guard_eval as G
    from collections import Counter
    return Counter(qrel(c.get("relation", "")) for c in G.load_changes(rd)["added_edges"])


def report():
    import fix_report as FRP
    import refine_downstream_paper_eval as PE
    from qcover.refine import guard_eval as G
    pct = lambda a, b: "%d / %d（%.1f%%）" % (a, b, 100 * a / b) if b else "—"  # noqa: E731
    tg = f_target()
    st = json.loads((OUT / "sample.json").read_text(encoding="utf-8"))
    rdn3, rds = N3.rdir("2wiki"), sample_dir()
    f, n1, n3, s = (N.refine_stats(d) for d in (N.f_rdir("2wiki"), N.rdir("2wiki"), rdn3, rds))
    L = ["# 配平改动量对照：N3（2wiki）", "",
         "代码：`experiments/matched.py`；结果在 `runs/matched/`、`runs/batch_n3/`（git 忽略）。只列数字，不作结论。", "",
         "## 1. 配平目标与 N3-抽样", "",
         "目标 = (F) 2wiki 全量被接受的改动数（读自 `reports/batch_nq/2wiki.md`）：(F) %d 批，提出 %d 条。B（N3-限额，未运行）的每批上限 k = ⌈%d / %d⌉ = %d。" % (
             tg["batches"], tg["proposed"], tg["proposed"], tg["batches"], k_of(tg["proposed"], tg["batches"])), "",
         "依赖规则：关系更新须连同它所需的改动一起被抽中——若它作用的边是 N3 的新增边，该新增边须已抽中；同一条边上 N3 更早的关系更新也须已抽中"
         "（否则它看到的旧关系不同）。不满足就跳过，按种子 %d 的排列继续取下一条，直到够数；不为凑依赖额外加入改动（连带保留 0 条）。"
         "抽中的改动按 N3 的顺序、从原始 KG、经同一写入流程（single_edge 的 _insert_edge，关系替换 / 合并按 N3 记录的判定）重放，边向量随写入计算，导出同各组。" % SEED, "",
         "| 类型 | (F)（目标） | N3 可用 | 抽中 | 因依赖跳过 | 不足 | 重放后（N3-抽样） |", "|---|---|---|---|---|---|---|"]
    after = dict(insert=s["added"], replace=s["relation"].get("replace", 0), merge=s["relation"].get("merge", 0))
    for k in KINDS:
        L.append("| %s | %d | %d | %d | %d | %d | %d |" % (KLAB[k], tg[k], st["available"][k], st["taken"][k], st["passed_over"].get(k, 0), st["short"][k], after[k]))
    L += ["", "重放时找不到记录判定的关系更新：%d 条。" % st.get("verdict_missing", 0), "",
          "## 2. refine", "", "| | (F) | N1 | N3 | N3-抽样 |", "|---|---|---|---|---|"]
    for lab, k in (("批数", "batches"), ("提出的改动", "proposed"), ("新增边（added）", "added"), ("输出截断", "truncated"), ("解析失败的批", "parse_failed")):
        L.append("| %s | %s | %s | %s | %s |" % (lab, f[k], n1[k], n3[k], s[k] if k in ("added",) else "—"))
    for k in ("replace", "merge"):
        L.append("| 关系更新 %s | %d | %d | %d | %d |" % (k, f["relation"].get(k, 0), n1["relation"].get(k, 0), n3["relation"].get(k, 0), s["relation"].get(k, 0)))
    ch = {lab: G.load_changes(d) for lab, d in (("(F)", N.f_rdir("2wiki")), ("N1", N.rdir("2wiki")), ("N3", rdn3), ("N3-抽样", rds))}
    L.append("| 导出 KG 新增边 / 关系变更 | %s |" % " | ".join("%d / %d" % (len(c["added_edges"]), len(c["relation_changed"])) for c in ch.values()))
    ej3 = N._jsonl(N3.out_dir("2wiki") / "edit_judge.jsonl")
    ej1, fj = N._jsonl(N.out_dir("2wiki") / "edit_judge.jsonl"), N.f_judgments("2wiki")
    v3 = N.verdicts([r for r in ej3 if r["group"] == "N3" and r["kind"] == "sample"])
    sampled = _sampled_edit_strings()
    hits = {"(F)": N.hits(fj), "N1": N.hits(ej1), "N3": N.hits(ej3), "N3-抽样": N.hits([r for r in ej3 if r["kind"] == "hit" and r["edit"] in sampled])}
    L += ["", "N3 编辑精度（全部改动中随机 %d 条，edit-v1-nq）：%s。" % (N.EDIT_SAMPLE, pct(v3["correct"], v3["n"])), "",
          "dev 可恢复缺失事实（%d 个）命中 / 命中且 edit-v1 判为正确：%s。N3-抽样为离线统计：N3 的命中改动中被抽中的，沿用 N3 的判定。" % (
              len(N.dev_facts("2wiki")), "，".join("%s %d / %d" % (k, h["facts_hit"], h["facts_hit_correct"]) for k, h in hits.items())), ""]
    # evaluations
    cx = FRP.Ctx()
    for root in (N.OUT, N3.OUT, ROOT):
        cx.fix.update(N.n1_fixes(root))
        cx.jd.update(N.n1_judged(root))
    S3 = cx.S3
    L += ["## 3. 下游评测", "", ("最终口径：topN 10 五个检索器（阅读修正 + equiv-v1），topN 20 SimpleGraph、ToG（只按 EM）；bench 与 ext 分开；配对 bootstrap 10000 次（种子 %d）。"
                                % SEED) + N.F_FIXED_NOTE + "前四行相对 original，「(F) − N3-抽样」相对 N3-抽样。", ""]
    sub = 0
    for t, rts in ((10, PE.RETRIEVERS), (20, S3.TOPN_RETRIEVERS)):
        for gname, splits in FRP.GROUPS["2wiki"]:
            sub += 1
            o = cx.union(cx.old, "2wiki", "original", splits, t)
            fm = N.f_fixed(cx, "2wiki", splits, t)
            r1, r3, rs = {}, {}, {}
            for sp in splits:
                r1.update(cx.corr(G.read_results(N.eval_dir("2wiki", sp, t) / "results.jsonl"), "N1 %s@%d" % (sp, t)))
                r3.update(cx.corr(G.read_results(N3.eval_dir("2wiki", sp, t) / "results.jsonl"), "N3 %s@%d" % (sp, t)))
                rs.update(cx.corr(G.read_results(eval_dir("2wiki", sp, t) / "results.jsonl"), "N3-sample %s@%d" % (sp, t)))
            L += ["### 3.%d %s，topN = %d%s" % (sub, gname, t, "" if t == 10 else "（只按 EM）"), ""] + \
                FRP.compare(cx, o, [("(F)", fm, None), ("N1", r1, None), ("N3", r3, None), ("N3-抽样", rs, None), ("(F) − N3-抽样", fm, rs)], rts, t,
                            np.random.default_rng(SEED)) + [""]
    # relation kinds
    cats = [lab for lab, _k in QREL] + ["其他"]
    rel = {lab: added_relations(d) for lab, d in (("(F)", N.f_rdir("2wiki")), ("N1", N.rdir("2wiki")), ("N3", rdn3), ("N3-抽样", rds))}
    L += ["## 4. 新增边的关系类型", "", "按 KG 关系名的关键词归类（第一个命中的类别；父母先于子女与出生）：%s。" % "；".join("%s：%s" % (lab, "、".join(ks)) for lab, ks in QREL), "",
          "| 类别 | %s |" % " | ".join(rel), "|---|%s" % ("---|" * len(rel))]
    for c in cats:
        L.append("| %s | %s |" % (c, " | ".join(pct(rel[k][c], sum(rel[k].values())) for k in rel)))
    L.append("| 合计 | %s |" % " | ".join(str(sum(v.values())) for v in rel.values()))
    # costs
    import batch_full as BF
    base = float((ROOT / "spent_base.txt").read_text()) if (ROOT / "spent_base.txt").exists() else 0.0
    L += ["", "## 5. 费用", "", "本轮（守卫计数，自启动起）：$%.4f；守卫上限 $%.2f。N3 2wiki refine 合计（含此前 215 批）：refine $%.4f，old_fact 判定 $%.4f；"
          "N3-抽样重放无 LLM 调用。阅读修正时找不到修正回复的输出数：%s。" % (
              spent() - base, LIMIT_USD, BF.cost_of([(rdn3 / "llm_attempts.jsonl", "QCOVER_REFINE")]), BF.cost_of([(rdn3 / "attempts.jsonl", "QCOVER_JUDGE")]),
              "；".join("%s %d" % kv for kv in sorted(cx.missing.items()) if kv[1]) or "0"), ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "2wiki.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def _sampled_edit_strings():
    """The judge's edit strings of the changes N3-sample took (insert triples; relation updates as (sub, proposed, obj))."""
    us = units(N3.rdir("2wiki"))
    taken, _st = sample_units(us, f_target())
    out = set()
    for u in us:
        if u["id"] in taken:
            t = u["edit"]["triple"] if not u["update"] else (u["update"]["sub"], u["update"]["proposed"], u["update"]["obj"])
            out.add("Insert the fact: (%s, %s, %s)" % tuple(t))
    return out


def main():
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    cmd = sys.argv[1:] or [""]
    if cmd == ["run"]:
        run()
    elif cmd == ["n3", "refine"]:
        rd = N3.stage_refine("2wiki")
        if N.has_402(rd):
            raise SystemExit("a 402 (no balance) in %s" % rd)
    elif cmd == ["n3", "judge"]:
        N3.stage_judge("2wiki", N3.items("2wiki"))
    elif cmd == ["n3", "eval"]:
        N3.stage_eval("2wiki")
    elif cmd == ["n3", "post"]:
        N3.stage_post("2wiki")
    elif cmd == ["sample"]:
        stage_sample()
    elif cmd == ["eval"]:
        stage_eval()
    elif cmd == ["post"]:
        stage_post()
    elif cmd == ["report"]:
        report()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
