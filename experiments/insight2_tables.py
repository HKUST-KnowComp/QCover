"""Insight 2 table drafts (2wiki, HotpotQA): a coverage table and a dose-response table, as PNG (matplotlib) and markdown.
Offline: reads run records, data files and the existing results; no API call. Numbers only.

    PYTHONPATH=src:third_party:experiments DQ_SETTING=2wiki    python experiments/insight2_tables.py ds 2wiki
    PYTHONPATH=src:third_party:experiments DQ_SETTING=hotpotqa python experiments/insight2_tables.py ds hotpotqa
    PYTHONPATH=src:third_party:experiments python experiments/insight2_tables.py draw
    PYTHONPATH=src:third_party:experiments DQ_SETTING=musique  python experiments/insight2_tables.py ds musique
    PYTHONPATH=src:third_party:experiments DQ_SETTING=locomo   python experiments/insight2_tables.py ds locomo
    PYTHONPATH=src:third_party:experiments python experiments/insight2_tables.py csv   # reports/paper/coverage_table.csv (4 datasets)

MuSiQue ((Q-A), V4-500) and LoCoMo ((Q-A), V4-500B: plan B, the speakers among the hubs) by the same rules; gold passages:
MuSiQue the question's gold_text_ids, LoCoMo the supporting_facts' corpus uids (Data2).

Methods as experiments/query_quality.py (Ours = 2wiki V4-500-cap, HotpotQA V4-472; the query-driven baseline = 2wiki
(Q-dev), HotpotQA (Q-A), labelled Q_NAME in the tables).
1. Coverage. Queries: query_quality item 1. Refine units: the baseline's refine questions, Ours' batches (refine LLM calls
   in the notes). Entities attended by the queries = every entity (head and tail) of the original triples the queries point
   at (insight3_coverage.kg_triples: self-loops dropped, one per directed pair), over the original KG's entities:
   - baseline: the original triples extracted from the gold passages of a refine question (σ(e) meets the question's gold
     passages, query_quality.Data.gold), union over the questions;
   - Ours: the triples of the groups with at least one deduplicated query given to refine (the batches' batch_qids; a
     question's group = sample.json's reg[region].groups[group]): the group's internal triples (both ends members) and its
     members' hub triples (the other end in the hub set H_rel+lit; the hub counted). The groups are rebuilt as the sample
     was (batch_refine.packed_regions at the sample's B, dense_v4.region_groups) and checked against sample.json.
   The entities still not counted for Ours, by reason (first that applies): no original triple; a hub none of whose triples
   belongs to a covered group; a non-hub in no group with triples ("its group has no triple"); in a group with triples that
   has no allowed anchor, or no deduplicated query; in a covered group but only on cut edges (to another group / region).
   Entities touched by the accepted changes: insight3_coverage (changes/*.jsonl endpoints that are original KG nodes).
2. Dose-response: query_quality item 4 (unseen: 2wiki test 500, HotpotQA B 472; strict rule; point estimates in the tables,
   the 95% intervals and 2wiki's evidence rule in the notes).
3. Insight 3, operation share and precision: share = the operation's part of the method's KG-changing operations (Ours:
   Insert = added + merge, Replace = replace / replaced / replaced_existing, synonym no-ops left out; GraphRefine: DELETE /
   FIX / REWRITE, KEEP left out); precision = query_quality item 3's stratified edit-v1-nq results (correct / judged, 30
   per stratum; Ours' Insert = the insert stratum). Figure, markdown and LaTeX tables.
Output: runs/paper/query_quality/insight2_<ds>.json (git-ignored), reports/paper/figs/insight2_coverage.png,
reports/paper/figs/insight2_dose_response.png, reports/paper/figs/insight3_precision.png, reports/paper/query_quality_tables.md.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
from qcover import config  # noqa: E402
sys.path.insert(0, str(REPO / "experiments"))

import deeprefine_runs as DRR  # noqa: E402
import query_quality as QQ  # noqa: E402

RUNS = REPO / "runs"
OUT = DRR.out(RUNS / "paper" / "query_quality")
I3 = DRR.out(RUNS / "paper" / "insight3_coverage")
FIGS = config.reports_dir() / "paper" / "figs"
REP = config.reports_dir() / "paper" / "query_quality_tables.md"
DATASETS = QQ.DATASETS
TITLE = QQ.TITLE
Q_NAME = "DeepRefine"                                  # the query-driven baseline's label in the tables and figures
LAB = {"q": Q_NAME, "ours": "Ours", "gr": "GraphRefine"}
FIG_HIDE_UNTOUCHED = ("gr",)                           # methods whose untouched ΔF1 the dose-response figure leaves out ("—")
REASONS = ("no_triple", "hub", "group_no_triple", "group_no_anchor", "group_no_query", "cut_only")
REASON_ZH = {"group_no_triple": "所在小组无三元组（非中枢，不在任何有三元组的小组里）",
             "cut_only": "只连在被切断的边上（在被覆盖的小组里，但所有三元组都通向别的小组 / 区域）",
             "no_triple": "其他：原始 KG 中没有任何三元组（去自环后）",
             "hub": "其他：中枢（含字面值），所连三元组都不属于被覆盖的小组",
             "group_no_anchor": "其他：所在小组有三元组但没有允许的锚点（未出题）",
             "group_no_query": "其他：所在小组有锚点但没有去重后交给 refine 的 query"}


# ---------------------------------------------------------------- per dataset (offline)
_LAST_ATT = []                                         # ours_attended's last attended set (run_new's speaker counts)


def covered_groups(orecs, oqs):
    return {(int(oqs[q]["region"]), int(oqs[q]["group"])) for r in orecs for q in r["batch_qids"]}


def ours_attended(ds, D, orecs, oqs, sample, G=None, regs=None):
    """Ours' attended entities by the group-triple rule, the unattended ones by reason, hub counts; groups checked.
    G / regs: the run's batch_refine.graph dict and regions when they are not the dataset's defaults (LoCoMo plan B)."""
    import defect_q  # noqa: F401  -- first: under DQ_SETTING=hotpotqa it patches batch_full / batch_refine
    import batch_full as BF
    import batch_refine as BR
    import dense_v4 as DV
    from qcover import hubs
    from qcover.io import datasets
    assert BF.DATASET == ds, (BF.DATASET, ds)
    G = G or BR.graph()
    g, h, H = G["g"], G["h"], G["H"]
    st = datasets.load_store(ds)
    h_rel = np.asarray(hubs.hub_mask(g, st, datasets.spec(ds)["hub_degree"], "H_rel"), dtype=bool)
    Nh = hubs.build_N(g, st)[0]
    hc = np.minimum(h, BF.B_GROUP)
    regs = BR.packed_regions(G, sample["B"]) if regs is None else regs
    pos ={nid: i for i, nid in enumerate(g.node_ids)}
    chk = Counter()
    gid = np.full(g.A.shape[0], -1, dtype=np.int64)     # node -> index into groups (groups with triples)
    groups = []                                          # (region, index among anchored groups or None)
    for rid, v in enumerate(regs):
        rg = DV.region_groups(g.A, g.names, h, hc, Nh, v, BF.B_GROUP)
        sg = sample["reg"].get(str(rid), {}).get("groups", [])
        k = 0
        for _key, anc, mem in rg:
            if anc is None:
                groups.append((rid, None))
            else:
                if k < len(sg) and set(sg[k]["members"]) == {g.names[i] for i in mem} and sg[k]["anchor"] == g.names[anc]:
                    chk["group_same_as_sample"] += 1
                else:
                    chk["group_differs"] += 1
                groups.append((rid, k))
                k += 1
            gid[mem] = len(groups) - 1
        chk["sample_groups_unmatched"] += len(sg) - k
    cov = covered_groups(orecs, oqs)
    cov_g = {i for i, x in enumerate(groups) if x in cov}
    chk["covered_groups_found"] = len(cov_g)
    chk["covered_groups"] = len(cov)
    att = set()
    hub_tri = Counter()
    for (a, b) in D.K["tri"]:
        i, j = pos[a], pos[b]
        if H[i] and H[j]:
            chk["triples_hub_hub"] += 1
            continue
        if H[i] or H[j]:
            x = j if H[i] else i
            grp = gid[x]
            kind = "hub"
        else:
            grp = gid[i] if gid[i] == gid[j] else -1
            kind = "internal"
        if grp < 0:
            chk["triples_cut"] += 1
            continue
        chk["triples_group_" + kind] += 1
        if grp in cov_g:
            chk["triples_covered_" + kind] += 1
            att.update((a, b))
            hub_tri[kind] += 1
    reason = Counter()
    for e in D.K["ent"]:
        if e in att:
            continue
        i = pos[e]
        if D.deg[e] == 0:
            reason["no_triple"] += 1
        elif H[i]:
            reason["hub"] += 1
        elif gid[i] < 0:
            reason["group_no_triple"] += 1
        elif groups[gid[i]][1] is None:
            reason["group_no_anchor"] += 1
        elif gid[i] not in cov_g:
            reason["group_no_query"] += 1
        else:
            reason["cut_only"] += 1
    n_reg = len(regs)
    _LAST_ATT[:] = [att]
    return dict(attended=len(att), unattended=dict(reason), groups=len(groups), groups_anchored=sum(1 for x in groups if x[1] is not None),
                covered=len(cov_g), hubs=int(H.sum()), hubs_rel=int(h_rel.sum()), hubs_literal_only=int((H & ~h_rel).sum()),
                hubs_attended=int(sum(1 for e in att if H[pos[e]])), regions=n_reg, checks=dict(chk))


def ours_members(D, orecs, oqs, sample):
    """The previous rule (kept in the notes): every member entity of the covered groups."""
    keys = set()
    for reg, gi in covered_groups(orecs, oqs):
        for m in sample["reg"][str(reg)]["groups"][gi]["members"]:
            keys.update(D.keys_of(m))
    return len(keys & D.K["ent"])


def q_attended(D, qrecs):
    keys, no_tri, gold_none = set(), 0, 0
    for r in qrecs:
        gold = D.gold(r["qid"])
        gold_none += not gold
        tri = QQ.gold_triples(D, gold)
        no_tri += not tri
        for h, t in tri:
            keys.update((h, t))
    return dict(questions=len(qrecs), no_gold=gold_none, no_triple=no_tri, attended=len(keys & D.K["ent"]))


def run_ds(ds):
    import chain_check as C
    if os.environ.get("DQ_SETTING") != ds:
        raise SystemExit("run with DQ_SETTING=%s" % ds)
    t0 = time.time()
    with C.NetGuard() as g:
        D = QQ.Data(ds)
        orecs, oqs, sample, _chk = QQ.ours_records(ds, D)
        qrecs, _qq, _notes = QQ.q_records(ds)
        out = dict(ds=ds, entities=len(D.K["ent"]), B=sample["B"], ours=ours_attended(ds, D, orecs, oqs, sample),
                   ours_members=ours_members(D, orecs, oqs, sample), q=q_attended(D, qrecs))
        out["net"] = g.calls
    out["seconds"] = round(time.time() - t0, 1)
    (OUT / ("insight2_%s.json" % ds)).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    o = out["ours"]
    print("%s: done in %.0f s, net %d, attended %d, checks %s" % (ds, out["seconds"], out["net"], o["attended"], o["checks"]), flush=True)


# ---------------------------------------------------------------- MuSiQue, LoCoMo (the same counts, the coverage table csv)
ALL = ("2wiki", "hotpotqa", "musique", "locomo")
TITLE_ALL = dict(TITLE, musique="MuSiQue", locomo="LoCoMo")
RUN_LABEL = {"2wiki": ("(Q-dev)", "V4-500-cap"), "hotpotqa": ("(Q-A)", "V4-472"), "musique": ("(Q-A)", "V4-500"), "locomo": ("(Q-A)", "V4-500B")}
EXTRA = {
    "musique": dict(q_run=DRR.run_dir("musique"),
                    q_questions=RUNS / "musique" / "full" / "QA" / "q" / "questions_bench.jsonl",
                    ours_run=RUNS / "musique" / "full" / "V4-500" / "V4d" / "runs" / "V4d",
                    ours_sample=RUNS / "musique" / "full" / "V4-500" / "sample.json",
                    ours_questions=RUNS / "musique" / "full" / "V4-500" / "dense" / "questions_dedup.jsonl"),
    "locomo": dict(q_run=DRR.run_dir("locomo"),
                   q_questions=RUNS / "locomo" / "full" / "QA" / "q" / "questions_bench.jsonl",
                   ours_run=RUNS / "locomo" / "planB" / "V4-500B" / "V4d" / "runs" / "V4d",
                   ours_sample=RUNS / "locomo" / "planB" / "V4-500B" / "sample.json",
                   ours_questions=RUNS / "locomo" / "planB" / "V4-500B" / "dense" / "questions_dedup.jsonl"),
}
CSV = config.reports_dir() / "paper" / "coverage_table.csv"
CSV_NOTE = config.reports_dir() / "paper" / "coverage_table_sources.md"


class Data2(QQ.Data):
    """QQ.Data with the gold passages of MuSiQue (the question's gold_text_ids: its title rule would merge paragraphs that
    share a title within a question) and LoCoMo (the supporting_facts' corpus uids, conv:Dx:y, as text ids)."""

    def __init__(self, ds):
        super().__init__(ds)
        self.gold_chk = Counter()
        if ds == "locomo":
            from qcover import config
            b = config.data_root() / "benchmarks"
            tid = {r["uid"]: r["text_id"] for r in QQ._jsonl(b / "locomo_corpus_uid.jsonl")}
            self._gold = {r["qid"]: [tid.get(u) for u, _i in r["supporting_facts"]]
                          for r in json.loads((b / "locomo_qa_uid.json").read_text(encoding="utf-8"))}

    def gold(self, qid):
        if self.ds == "musique":
            ids = [t for t in QQ._lit(self.qmap[qid]["gold_text_ids"]) if t]
        elif self.ds == "locomo":
            ids = self._gold[qid]
        else:
            return super().gold(qid)
        self.gold_chk["ids"] += len(ids)
        self.gold_chk["ids_not_in_corpus"] += sum(1 for t in ids if t not in self.text)
        return {t for t in ids if t in self.text}


def run_new(ds):
    """MuSiQue / LoCoMo: run_ds's counts plus queries, refine units and the changed entities (insight3_coverage.changes)."""
    import chain_check as C
    import insight3_coverage as I3
    if os.environ.get("DQ_SETTING") != ds:
        raise SystemExit("run with DQ_SETTING=%s" % ds)
    t0 = time.time()
    with C.NetGuard() as g:
        G = regs = None
        if ds == "locomo":
            import locomo_b as LB                               # plan B: the speakers in the hubs, B = 16
            G, regs = LB.regions()
            speakers = set(LB.speakers())
        else:
            import musique_full  # noqa: F401                   -- the dataset spec
            speakers = set()
        QQ.SETUP[ds] = EXTRA[ds]
        D = Data2(ds)
        orecs, oqs, sample, chk = QQ.ours_records(ds, D)
        qrecs, _qq, _notes = QQ.q_records(ds)
        ours = ours_attended(ds, D, orecs, oqs, sample, G=G, regs=regs)
        q = q_attended(D, qrecs)
        sp = {k for n in speakers for k in D.keys_of(n)} & D.K["ent"]
        ch = {m: I3.changes(EXTRA[ds][m + "_run"], D.K) for m in ("q", "ours")}
        out = dict(ds=ds, entities=len(D.K["ent"]), B=sample["B"], ours=ours, q=q, ours_records=chk, gold=dict(D.gold_chk),
                   units=dict(q=len(qrecs), ours=len(orecs)), queries=dict(q=len(qrecs), ours=sum(len(r["batch_qids"]) for r in orecs)),
                   calls=dict(q=sum(int(r.get("llm_calls") or 0) for r in qrecs), ours=sum(int(r.get("llm_calls") or 0) for r in orecs)),
                   changes={m: dict(c["counts"], entities=c["entities"], speakers=len(c["ent_set"] & sp)) for m, c in ch.items()},
                   speakers=len(sp), speakers_attended=dict(q=None, ours=None))
        if sp:                                                  # attended speakers, by the same rules
            qk = set()
            for r in qrecs:
                for h_, t_ in QQ.gold_triples(D, D.gold(r["qid"])):
                    qk.update((h_, t_))
            out["speakers_attended"] = dict(q=len(qk & sp), ours=len(_LAST_ATT[0] & sp))
            assert len(qk & D.K["ent"]) == q["attended"]
        out["net"] = g.calls
    out["seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("insight2_%s.json" % ds)).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("%s: done in %.0f s, net %d, entities %d, attended q %d ours %d, edited q %d ours %d, checks %s, gold %s"
          % (ds, out["seconds"], out["net"], out["entities"], q["attended"], ours["attended"], ch["q"]["entities"], ch["ours"]["entities"],
             ours["checks"], out["gold"]), flush=True)


def table_rows():
    """{ds: {method: dict(queries, units, att_n, chg_n, n)}} for the four datasets."""
    out = coverage_rows()
    for ds in ALL[2:]:
        a = json.loads((OUT / ("insight2_%s.json" % ds)).read_text(encoding="utf-8"))
        n = a["entities"]
        assert sum(a["ours"]["unattended"].values()) + a["ours"]["attended"] == n
        out[ds] = {m: dict(queries=a["queries"][m], units=a["units"][m], calls=a["calls"][m], n=n,
                           att_n=a[m]["attended"], chg_n=a["changes"][m]["entities"]) for m in ("q", "ours")}
    return out


def write_csv():
    import csv
    rows = table_rows()
    with open(CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "metric"] + [TITLE_ALL[ds] for ds in ALL])
        for m, k in (("q", 0), ("ours", 1)):
            lab = "Q-Refine" if m == "q" else "Ours"
            w.writerow([lab, "run"] + [RUN_LABEL[ds][k] for ds in ALL])
            w.writerow([lab, "Queries"] + ["%d" % rows[ds][m]["queries"] for ds in ALL])
            w.writerow([lab, "refine units"] + ["%d" % rows[ds][m]["units"] for ds in ALL])
            w.writerow([lab, "entities attended %"] + ["%.2f" % pct(rows[ds][m]["att_n"], rows[ds][m]["n"]) for ds in ALL])
            w.writerow([lab, "entities edited %"] + ["%.2f" % pct(rows[ds][m]["chg_n"], rows[ds][m]["n"]) for ds in ALL])
    note(rows)
    print("wrote", CSV.relative_to(REPO), "and", CSV_NOTE.relative_to(REPO))


def note(rows):
    a = {ds: json.loads((OUT / ("insight2_%s.json" % ds)).read_text(encoding="utf-8")) for ds in ALL}
    L = ["# 覆盖表（四个数据集）的来源与口径", "",
         "代码：`experiments/insight2_tables.py`（`ds <数据集>` 离线统计，`csv` 写表；只读运行记录、数据文件与已有结果，不调用 API）。"
         "csv：`reports/paper/coverage_table.csv`；中间结果 `runs/paper/query_quality/insight2_<数据集>.json`（git 忽略）。只列数字。", "",
         "- " + (DRR.NOTE if DRR.NEW else "DeepRefine：重跑之前的运行。"),
         "- 方法：Q-Refine = 2wiki (Q-dev)、HotpotQA / MuSiQue / LoCoMo (Q-A)；Ours = 2wiki V4-500-cap、HotpotQA V4-472、MuSiQue V4-500、LoCoMo V4-500B。",
         "- 口径同 `reports/paper/query_quality_tables.md` §1（2wiki、HotpotQA 的数字即该表）：Queries = Q-Refine 的 refine 题数 / Ours 交给 refine 的去重后题目"
         "（各批 batch_qids 之和）；refine units = Q-Refine 的题数 / Ours 的批数；entities attended = query 指向的原始三元组的头尾实体（Q-Refine：σ(e) 与该题 gold 段落相交；"
         "Ours：被覆盖小组的内部三元组与组员的中枢三元组）/ 原始 KG 实体数；entities edited = changes/*.jsonl 端点中属于原始 KG 的实体 / 原始 KG 实体数。",
         "- gold 段落：2wiki、HotpotQA 按 supporting_facts 标题对应语料段落（同前）；MuSiQue 用题目的 gold_text_ids（同一题内标题重复时按标题取会合并同名段落）；"
         "LoCoMo 用 supporting_facts 的对话轮次 uid（conv:Dx:y）对应的语料 text_id。",
         "- Ours 的小组按出题时的规则重建（MuSiQue：B = %d，中枢 H_rel+lit；LoCoMo 方案 B：B = %d，中枢 H_rel+lit 加 18 个说话人实体），并与 sample.json 逐组核对。"
         % (a["musique"]["B"], a["locomo"]["B"]),
         "- LoCoMo 的说话人中枢计入实体分母：分母 = 原始 KG 的全部实体节点（%d），含 %d 个说话人实体；方案 B 中说话人是中枢，"
         "Ours 一侧它们作为组员中枢三元组的一端被计入「attended」。" % (a["locomo"]["entities"], a["locomo"]["speakers"]), "",
         "| 数据集 | 方法 | Queries | refine units | entities attended | entities edited |", "|---|---|---|---|---|---|"]
    for ds in ALL:
        for m, k in (("q", 0), ("ours", 1)):
            r = rows[ds][m]
            L.append("| %s | %s | %d | %d | %d / %d（%.2f%%） | %d / %d（%.2f%%） |" % (TITLE_ALL[ds], RUN_LABEL[ds][k], r["queries"], r["units"],
                     r["att_n"], r["n"], pct(r["att_n"], r["n"]), r["chg_n"], r["n"], pct(r["chg_n"], r["n"])))
    lo = a["locomo"]
    n0 = lo["entities"] - lo["speakers"]
    L += ["", "LoCoMo 不计说话人实体时（分母 %d）：" % n0, "", "| 方法 | 说话人中 attended | 说话人中 edited | entities attended | entities edited |", "|---|---|---|---|---|"]
    for m, k in (("q", 0), ("ours", 1)):
        sa, se = lo["speakers_attended"][m], lo["changes"][m]["speakers"]
        r = rows["locomo"][m]
        L.append("| %s | %d / %d | %d / %d | %d / %d（%.2f%%） | %d / %d（%.2f%%） |" % (RUN_LABEL["locomo"][k], sa, lo["speakers"], se, lo["speakers"],
                 r["att_n"] - sa, n0, pct(r["att_n"] - sa, n0), r["chg_n"] - se, n0, pct(r["chg_n"] - se, n0)))
    L += ["", "核对（MuSiQue、LoCoMo）：", "", "| 项 | MuSiQue | LoCoMo |", "|---|---|---|"]
    chk = [("重建小组与 sample.json 一致 / 不一致", lambda x: "%d / %d" % (x["ours"]["checks"].get("group_same_as_sample", 0), x["ours"]["checks"].get("group_differs", 0))),
           ("被覆盖小组：找到 / 记录", lambda x: "%d / %d" % (x["ours"]["checks"]["covered_groups_found"], x["ours"]["checks"]["covered_groups"])),
           ("gold 段落 id / 不在语料中", lambda x: "%d / %d" % (x["gold"].get("ids", 0), x["gold"].get("ids_not_in_corpus", 0))),
           ("Q-Refine 题：无 gold 段落 / gold 段落无原始三元组", lambda x: "%d / %d" % (x["q"]["no_gold"], x["q"]["no_triple"])),
           ("refine LLM 调用：Q-Refine / Ours", lambda x: "%d / %d" % (x["calls"]["q"], x["calls"]["ours"])),
           ("离线统计：联网尝试 / 秒", lambda x: "%d / %.0f" % (x["net"], x["seconds"]))]
    for lab, f in chk:
        L.append("| %s | %s | %s |" % (lab, f(a["musique"]), f(a["locomo"])))
    L += ["", "费用：$0（不调用 API）。", ""]
    CSV_NOTE.write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- tables
def load(ds):
    a = json.loads((OUT / ("insight2_%s.json" % ds)).read_text(encoding="utf-8"))
    qq = json.loads((OUT / ("%s.json" % ds)).read_text(encoding="utf-8"))
    i3 = json.loads((I3 / ("%s.json" % ds)).read_text(encoding="utf-8"))
    n = a["entities"]
    assert n == qq["item1"]["ours"]["entities"] == i3["entities"], (n, qq["item1"]["ours"]["entities"], i3["entities"])
    assert sum(a["ours"]["unattended"].values()) + a["ours"]["attended"] == n
    return a, qq, i3, n


def pct(a, b):
    return 100.0 * a / b if b else float("nan")


def coverage_rows():
    """{ds: {method: dict(queries, units, calls, att_n, chg_n, n)}}."""
    out = {}
    for ds in DATASETS:
        a, qq, i3, n = load(ds)
        i1 = qq["item1"]
        assert i1["q"]["calls"] == i3["q"]["seen"]["calls"] and i1["ours"]["calls"] == i3["ours"]["seen"]["calls"]
        assert i1["q"]["queries"] == i3["q"]["seen"]["units"] and i1["ours"]["batches"] == i3["ours"]["seen"]["units"]
        out[ds] = dict(
            q=dict(queries=i1["q"]["queries"], units=i3["q"]["seen"]["units"], calls=i1["q"]["calls"], att_n=a["q"]["attended"],
                   chg_n=i3["q"]["changes"]["entities"], n=n),
            ours=dict(queries=i1["ours"]["queries"], units=i3["ours"]["seen"]["units"], calls=i1["ours"]["calls"],
                      att_n=a["ours"]["attended"], chg_n=i3["ours"]["changes"]["entities"], n=n))
    return out


def dose_rows():
    """{ds: {(method, rule): (touched questions, unseen, touched res, untouched res)}}."""
    out = {}
    for ds in DATASETS:
        i4 = json.loads((OUT / ("%s.json" % ds)).read_text(encoding="utf-8"))["item4"]
        rows = {}
        for m in ("q", "ours", "gr"):
            for rule in ("strict", "evidence"):
                if rule in i4["res"][m]:
                    r = i4["res"][m][rule]
                    rows[(m, rule)] = (r["touched"]["questions"], i4["unseen"], r["touched"], r["untouched"])
        out[ds] = rows
    return out


def point(r):
    return "%+.2f" % r["mean"] if r.get("n") else "—"


def ci(r):
    return "%+.2f [%+.2f, %+.2f]" % (r["mean"], r["lo"], r["hi"]) if r.get("n") else "—"


def ci_md(r):
    s = ci(r)
    return s if not r.get("n") or r["n"] == r["questions"] else "%s（计入 %d 题）" % (s, r["n"])


# ---------------------------------------------------------------- figures
def table_png(path, header1, header2, rows, widths, nleft=1, bold=False, footnote=None):
    """A plain table: white background, black text, two header rows (the first spans column groups: [(text, n cols)]);
    the first nleft columns left-aligned; bold: bold header; footnote: small text under the table (wrapped)."""
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol = len(header2)
    nrow = len(rows) + 2
    W = sum(widths)
    foot = textwrap.fill(footnote, width=int(W * 19.5)).split("\n") if footnote else []
    extra = 0.5 + 0.45 * len(foot) if foot else 0.0
    fig = plt.figure(figsize=(W, 0.34 * (nrow + 0.4 + extra)), dpi=200, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(nrow + 0.2 + extra, -0.2)
    ax.axis("off")
    xs = [sum(widths[:i]) for i in range(ncol + 1)]
    kw = dict(color="black", fontsize=9, va="center", family="DejaVu Sans")
    hw = dict(kw, fontweight="bold" if bold else "normal")
    c = 0
    for text, span in header1:
        if text:
            ax.text((xs[c] + xs[c + span]) / 2, 0.5, text, ha="center", **hw)
            ax.plot([xs[c] + 0.08, xs[c + span] - 0.08], [0.95, 0.95], color="black", lw=0.6)
        c += span
    for j, row in enumerate([header2] + rows):
        y = 1.5 + j
        for i, text in enumerate(row):
            ax.text(xs[i] + widths[i] / 2 if i >= nleft else xs[i] + 0.08, y, text, ha="center" if i >= nleft else "left",
                    **(hw if j == 0 else kw))
    for y, lw in ((0, 1.0), (2, 0.6), (nrow, 1.0)):
        ax.plot([0, W], [y, y], color="black", lw=lw)
    for k, line in enumerate(foot):
        ax.text(0.08, nrow + 0.5 + 0.45 * k, line, ha="left", **dict(kw, fontsize=6.5))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def fig_coverage(cov):
    h1 = [("", 1)] + [(TITLE[ds], 4) for ds in DATASETS]
    h2 = ["Method"] + ["Queries", "Refine units", "Entities attended", "Entities edited"] * len(DATASETS)
    rows = []
    for m in ("q", "ours"):
        row = [LAB[m]]
        for ds in DATASETS:
            r = cov[ds][m]
            row += ["%d" % r["queries"], "%d" % r["units"], "%.2f%%" % pct(r["att_n"], r["n"]), "%.2f%%" % pct(r["chg_n"], r["n"])]
        rows.append(row)
    table_png(FIGS / "insight2_coverage.png", h1, h2, rows, [1.2] + [0.85, 1.0, 1.3, 1.2] * len(DATASETS))


def fig_dose(dose):
    h1 = [("", 1)] + [(TITLE[ds] + (" (test 500)" if ds == "2wiki" else " (B 472)"), 3) for ds in DATASETS]
    h2 = ["Method"] + ["Touched questions", "ΔF1 touched", "ΔF1 untouched"] * len(DATASETS)
    rows = []
    for m in ("q", "ours", "gr"):
        row = [LAB[m]]
        for ds in DATASETS:
            nq, nu, t, u = dose[ds][(m, "strict")]
            row += ["%d (%.2f%%)" % (nq, pct(nq, nu)), point(t), "—" if m in FIG_HIDE_UNTOUCHED else point(u)]
        rows.append(row)
    table_png(FIGS / "insight2_dose_response.png", h1, h2, rows, [1.2] + [1.35, 1.05, 1.15] * len(DATASETS))


# ---------------------------------------------------------------- markdown
def md(cov, dose):
    a = {ds: load(ds)[0] for ds in DATASETS}
    Q = Q_NAME
    L = ["# Insight 2 表格草稿：覆盖与剂量-反应（2wiki、HotpotQA）", "",
         "代码：`experiments/insight2_tables.py`（只读运行记录、数据文件与已有结果，不调用 API）；中间结果 `runs/paper/query_quality/insight2_<数据集>.json`（git 忽略）。"
         "图：`reports/paper/figs/insight2_coverage.png`、`reports/paper/figs/insight2_dose_response.png`（matplotlib，dpi 200，图中标签为英文）。只列数字，不作结论。", "",
         "- 方法同 `reports/paper/query_quality.md`：Ours = 2wiki V4-500-cap、HotpotQA V4-472；%s = query_quality.md 中的 Q-Refine，即 2wiki (Q-dev)、HotpotQA (Q-A)。" % Q,
         "- 原始 KG 实体数：2wiki %d，HotpotQA %d（`insight3_coverage.kg_triples` 的实体节点）；原始三元组 = 实体间关系边，去自环，每个有向 (头, 尾) 一条。"
         % (cov["2wiki"]["q"]["n"], cov["hotpotqa"]["q"]["n"]), "",
         "## 1. 覆盖表", "",
         "- query 数：`reports/paper/query_quality.md` 第 1 项（Ours = 交给 refine 的去重后题目；%s = refine 用的题）。" % Q,
         "- refine 单元数：%s = refine 所用的题数；Ours = refine 批数（`reports/paper/insight3_coverage.md` 的 refine 单元）。" % Q,
         "- 被 query 关注的实体（统一口径）：query 所指向的原始三元组中出现的全部实体（头、尾都计），除以原始 KG 实体数。",
         "  - %s：该题 gold 段落抽出的原始三元组（σ(e) 与该题 gold 段落相交，gold 段落口径同 query_quality.md），按题取并集。" % Q,
         "  - Ours：被至少一道去重后 query（各批 batch_qids）覆盖的小组的三元组：小组内部的边（两端都是组员）与组员的中枢三元组"
         "（另一端在中枢集合 H_rel+lit 中，中枢、字面值作为三元组一端时计入）。小组按出题时的规则重建（区域 = batch_refine.packed_regions，"
         "B = %d / %d；小组 = dense_v4.region_groups），并与 sample.json 逐组核对。" % (a["2wiki"]["B"], a["hotpotqa"]["B"]),
         "- 改动涉及的实体：`reports/paper/insight3_coverage.md`（changes/*.jsonl 中端点属于原始 KG 的节点）/ 原始 KG 实体数。", ""]
    L += ["| 方法 | " + " | ".join("%s query 数 | %s refine 单元数 | %s 被 query 关注的实体 | %s 改动涉及的实体" % ((TITLE[ds],) * 4) for ds in DATASETS) + " |",
          "|---|" + "---|" * (4 * len(DATASETS))]
    for m in ("q", "ours"):
        cells = [LAB[m]]
        for ds in DATASETS:
            r = cov[ds][m]
            cells += ["%d" % r["queries"], "%d" % r["units"], "%d / %d（%.2f%%）" % (r["att_n"], r["n"], pct(r["att_n"], r["n"])),
                      "%d / %d（%.2f%%）" % (r["chg_n"], r["n"], pct(r["chg_n"], r["n"]))]
        L.append("| " + " | ".join(cells) + " |")
    L += ["", "### 补充说明", "",
          "refine 阶段实际 LLM 调用次数（queries.jsonl 的 llm_calls 之和；Ours 每批一次调用，含截断 / 解析重试；%s 每题多轮）：" % Q, "",
          "| 方法 | " + " | ".join(TITLE[ds] for ds in DATASETS) + " |", "|---|" + "---|" * len(DATASETS)]
    for m in ("q", "ours"):
        L.append("| %s | " % LAB[m] + " | ".join("%d" % cov[ds][m]["calls"] for ds in DATASETS) + " |")
    L += ["", "中枢与小组（Ours）：", "", "| 项 | " + " | ".join(TITLE[ds] for ds in DATASETS) + " |", "|---|" + "---|" * len(DATASETS)]
    rows = [("原始 KG 中枢节点数（H_rel+lit，含字面值）", lambda o: "%d" % o["hubs"]),
            ("其中 H_rel / 只属字面值", lambda o: "%d / %d" % (o["hubs_rel"], o["hubs_literal_only"])),
            ("被计入的中枢节点", lambda o: "%d" % o["hubs_attended"]),
            ("有三元组的小组 / 其中有允许锚点的 / 被 query 覆盖的", lambda o: "%d / %d / %d" % (o["groups"], o["groups_anchored"], o["covered"])),
            ("重建小组与 sample.json 一致 / 不一致", lambda o: "%d / %d" % (o["checks"].get("group_same_as_sample", 0), o["checks"].get("group_differs", 0))),
            ("原始三元组：小组内部 / 组员的中枢三元组 / 被切断 / 中枢之间",
             lambda o: "%d / %d / %d / %d" % (o["checks"].get("triples_group_internal", 0), o["checks"].get("triples_group_hub", 0),
                                             o["checks"].get("triples_cut", 0), o["checks"].get("triples_hub_hub", 0))),
            ("其中属于被覆盖小组：小组内部 / 中枢三元组",
             lambda o: "%d / %d" % (o["checks"].get("triples_covered_internal", 0), o["checks"].get("triples_covered_hub", 0)))]
    for lab, f in rows:
        L.append("| %s | " % lab + " | ".join(f(a[ds]["ours"]) for ds in DATASETS) + " |")
    L += ["", "新口径下 Ours 仍未被计入的实体，按原因（按下列顺序取第一个符合的）：", "",
          "| 原因 | " + " | ".join(TITLE[ds] for ds in DATASETS) + " |", "|---|" + "---|" * len(DATASETS)]
    for k in REASONS:
        L.append("| %s | " % REASON_ZH[k] + " | ".join("%d" % a[ds]["ours"]["unattended"].get(k, 0) for ds in DATASETS) + " |")
    other = [k for k in REASONS if REASON_ZH[k].startswith("其他")]
    L.append("| 其他合计 | " + " | ".join("%d" % sum(a[ds]["ours"]["unattended"].get(k, 0) for k in other) for ds in DATASETS) + " |")
    L.append("| 合计未计入 | " + " | ".join("%d" % sum(a[ds]["ours"]["unattended"].values()) for ds in DATASETS) + " |")
    L += ["", "- 「所在小组无三元组」的实体都有原始三元组（无三元组的已先归入其他），且不是中枢、没有中枢三元组（否则其小组的负载 > 0），"
          "所以它们的三元组全部通向别的小组 / 区域（被切断）；按上述顺序归入「所在小组无三元组」，「只连在被切断的边上」只计在被覆盖小组里的实体。"]
    L += ["", "%s 的计算明细：" % Q, "", "| 数据集 | 题数 | 无 gold 段落的题 | gold 段落无原始三元组的题 |", "|---|---|---|---|"]
    for ds in DATASETS:
        q = a[ds]["q"]
        L.append("| %s | %d | %d | %d |" % (TITLE[ds], q["questions"], q["no_gold"], q["no_triple"]))
    L += ["", "旧口径（Ours = 被覆盖小组的全部成员实体，已不用）：2wiki %d / %d（%.2f%%），HotpotQA %d / %d（%.2f%%）。"
          % tuple(x for ds in DATASETS for x in (a[ds]["ours_members"], a[ds]["entities"], pct(a[ds]["ours_members"], a[ds]["entities"])))]
    L += ["", "## 2. 剂量-反应表", "",
          "- 只用 unseen 题（2wiki test 500、HotpotQA B 472）。ΔF1 = 该方法 − original，topN 10 四检索器（Subgraph、ToG、HippoRAG、HippoRAG2）逐题合并"
          "（读者修正 + equiv-v1，失败对剔除，同主表）；只取两边都有结果的题。数字取自 `reports/paper/query_quality.md` 第 4 项。",
          "- 被碰到（严格）：该题 gold 段落中至少一段属于「该方法修改过的原始三元组的来源段落 σ(e)」或「该方法新增边的证据段落」（细则见 query_quality.md 第 4 项）。",
          "- 被碰到的题数的比例 = 被碰到的题数 / unseen 题数。表中 ΔF1 为点估计；区间见补充说明。",
          "- 图 `insight2_dose_response.png` 中 %s 的「没被碰到组 ΔF1」显示为「—」（数值见本表）。" % "、".join(LAB[m] for m in FIG_HIDE_UNTOUCHED), ""]
    L += ["| 方法 | " + " | ".join("%s 被碰到的题数 | %s 被碰到组 ΔF1 | %s 没被碰到组 ΔF1" % ((TITLE[ds],) * 3) for ds in DATASETS) + " |",
          "|---|" + "---|" * (3 * len(DATASETS))]
    for m in ("q", "ours", "gr"):
        cells = [LAB[m]]
        for ds in DATASETS:
            nq, nu, t, u = dose[ds][(m, "strict")]
            cells += ["%d / %d（%.2f%%）" % (nq, nu, pct(nq, nu)), point(t), point(u)]
        L.append("| " + " | ".join(cells) + " |")
    L += ["", "### 补充说明", "",
          "- 95% 区间：10000 次配对 bootstrap（种子 2026）。「计入 n 题」= 两边都有结果、进入 ΔF1 的题数（与题数不同时注明）。",
          "- evidence 口径（只 2wiki）：题目的某条 evidence 事实 (s, r, o) 两端与该方法写入或修改的某个三元组两端对上（归一化后互为子串，方向不限）。", "",
          "| 数据集 | 方法 | 口径 | 被碰到的题数 | 被碰到组 ΔF1 [95% 区间] | 没被碰到组 ΔF1 [95% 区间] |", "|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for rule in ("strict", "evidence"):
            for m in ("q", "ours", "gr"):
                if (m, rule) not in dose[ds] or (rule == "evidence" and m == "gr"):
                    continue
                nq, nu, t, u = dose[ds][(m, rule)]
                L.append("| %s | %s | %s | %d / %d（%.2f%%） | %s | %s |" % (TITLE[ds], LAB[m], "严格" if rule == "strict" else "evidence",
                                                                     nq, nu, pct(nq, nu), ci_md(t), ci_md(u)))
    L += ["", "## 3. 调用、费用、时间", "", "| 项 | 调用 | 费用 | 时间 |", "|---|---|---|---|"]
    for ds in DATASETS:
        L.append("| %s 被 query 关注的实体（离线） | 0（联网连接尝试 %d 次） | $0 | %.0f 秒 |" % (TITLE[ds], a[ds]["net"], a[ds]["seconds"]))
    L += ["| 表格与图（离线，只读已有结果） | 0 | $0 | — |", "| 合计 | 0 | $0 | |", ""]
    L += md_insight3(precision_rows())
    REP.write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- Insight 3: operation share and precision
DS_LONG = {"2wiki": "2WikiMultihopQA", "hotpotqa": "HotpotQA"}
OPS3 = (("Ours", "Insert"), ("Ours", "Replace"), ("GraphRefine", "Delete"), ("GraphRefine", "Fix"), ("GraphRefine", "Rewrite"))
FOOT3 = ("Insert includes merges into an existing entity pair; its precision is estimated on sampled insertions. Precision is "
         "judged by an LLM on 30 sampled edits per operation, against the passages the refiner received. Share excludes no-op "
         "edits for Ours and KEEP for GraphRefine.")


def precision_rows():
    """{ds: {(method, op): dict(share, prec, num, den, correct, n)}} from query_quality's item 2 / item 3 results."""
    out = {}
    for ds in DATASETS:
        qq = json.loads((OUT / ("%s.json" % ds)).read_text(encoding="utf-8"))
        ops = qq["item2"]["ours"]["ops"]
        ins = ops.get("added", 0) + ops.get("merge", 0)
        rep = sum(ops.get(k, 0) for k in QQ.REPLACE)
        assert ins + rep == qq["item2"]["ours"]["changes"], (ins, rep, qq["item2"]["ours"]["changes"])
        judged = QQ._jsonl(OUT / ds / "edit_judge.jsonl")
        jc = {op: Counter(r["verdict"] for r in judged if r["method"] == "ours" and r["op"] == op) for op in ("insert", "replace")}
        gops, strat = qq["gr"]["ops"], qq["gr"]["strat"]
        gtot = sum(gops.get(k, 0) for k in ("DELETE", "FIX", "REWRITE"))
        rows = {}
        for (m, op), num, den, c in ((("Ours", "Insert"), ins, ins + rep, jc["insert"]), (("Ours", "Replace"), rep, ins + rep, jc["replace"])):
            rows[(m, op)] = dict(num=num, den=den, correct=c["correct"], n=sum(c.values()))
        for op in ("DELETE", "FIX", "REWRITE"):
            s = strat[op]
            rows[("GraphRefine", op.capitalize())] = dict(num=gops.get(op, 0), den=gtot, correct=s["correct"], n=s["n"])
        for r in rows.values():
            r["share"], r["prec"] = pct(r["num"], r["den"]), pct(r["correct"], r["n"])
            assert r["n"] == 30, r
        out[ds] = rows
    return out


def fig_precision(pr):
    h1 = [("", 2)] + [(DS_LONG[ds], 2) for ds in DATASETS]
    h2 = ["Method", "Operation"] + ["Share (%)", "Precision (%)"] * len(DATASETS)
    rows, prev = [], None
    for m, op in OPS3:
        row = [m if m != prev else "", op]
        prev = m
        for ds in DATASETS:
            r = pr[ds][(m, op)]
            row += ["%.1f" % r["share"], "%.1f" % r["prec"]]
        rows.append(row)
    table_png(FIGS / "insight3_precision.png", h1, h2, rows, [1.25, 1.0] + [1.0, 1.15] * len(DATASETS), nleft=2, bold=True, footnote=FOOT3)


def md_insight3(pr):
    L = ["", "## 4. Insight 3：改动操作占比与精度（`reports/paper/figs/insight3_precision.png`）", "",
         "- Share = 该操作占该方法改动 KG 的操作的比例（数字取自 `reports/paper/query_quality.md` 第 3 项「改动操作分布」）："
         "Ours 的 Insert = 插入（added）+ 合并（merge），Replace = 替换类（outcome replace / replaced / replaced_existing），不计同义无变化（noop_synonym）；"
         "GraphRefine = DELETE / FIX / REWRITE，不计 KEEP（也不计无判定的；FIX / REWRITE 输出与输入相同的仍计入）。",
         "- Precision = `reports/paper/query_quality.md` 第 3 项的分层判定精度（correct / 判定数，每层随机 30 条，edit-v1-nq；GraphRefine 为已有分层结果）；"
         "Ours 的 Insert 用插入层（outcome added）的精度。一位小数；表中不列绝对数量。", "",
         "| Method | Operation | " + " | ".join("%s Share (%%) | %s Precision (%%)" % (DS_LONG[ds], DS_LONG[ds]) for ds in DATASETS) + " |",
         "|---|---|" + "---|" * (2 * len(DATASETS))]
    prev = None
    for m, op in OPS3:
        cells = [m if m != prev else "", op]
        prev = m
        for ds in DATASETS:
            r = pr[ds][(m, op)]
            cells += ["%.1f" % r["share"], "%.1f" % r["prec"]]
        L.append("| " + " | ".join(cells) + " |")
    L += ["", "*%s*" % FOOT3, "", "LaTeX（booktabs）：", "", "```latex",
          "\\begin{table}[t]", "\\centering", "\\small", "\\begin{tabular}{ll" + "rr" * len(DATASETS) + "}", "\\toprule",
          " & & " + " & ".join("\\multicolumn{2}{c}{\\textbf{%s}}" % DS_LONG[ds] for ds in DATASETS) + " \\\\",
          " ".join("\\cmidrule(lr){%d-%d}" % (3 + 2 * k, 4 + 2 * k) for k in range(len(DATASETS))),
          "\\textbf{Method} & \\textbf{Operation} & " + " & ".join("\\textbf{Share (\\%)} & \\textbf{Precision (\\%)}" for _ in DATASETS) + " \\\\",
          "\\midrule"]
    prev = None
    for k, (m, op) in enumerate(OPS3):
        if prev is not None and m != prev:
            L.append("\\midrule")
        cells = [("\\multirow{%d}{*}{%s}" % (sum(1 for x, _ in OPS3 if x == m), m)) if m != prev else "", op]
        prev = m
        for ds in DATASETS:
            r = pr[ds][(m, op)]
            cells += ["%.1f" % r["share"], "%.1f" % r["prec"]]
        L.append(" & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{%s}" % FOOT3, "\\label{tab:insight3-precision}", "\\end{table}", "```", "",
          "LaTeX 需要 `booktabs` 与 `multirow` 宏包。", ""]
    return L


def draw():
    cov, dose = coverage_rows(), dose_rows()
    fig_coverage(cov)
    fig_dose(dose)
    fig_precision(precision_rows())
    md(cov, dose)
    print("wrote", REP.relative_to(REPO), "and", (FIGS / "insight*.png").relative_to(REPO))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "ds":
        (run_new if sys.argv[2] in EXTRA else run_ds)(sys.argv[2])
    elif cmd == "csv":
        write_csv()
    elif cmd == "draw":
        draw()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
