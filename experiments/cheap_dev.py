"""Two cheap checks on 2wiki dev 500. Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/cheap_dev.py build     # offline: the two counterfactual exports
    PYTHONPATH=src:third_party:experiments python experiments/cheap_dev.py eval      # API: dev@10 of both, then reader fix + equiv
    PYTHONPATH=src:third_party:experiments python experiments/cheap_dev.py report    # offline: reports/failure/cheap_dev.md

I. Relation merges (offline): every accepted relation merge / replace of (F), (F)-defect and N3, old relation vs the
   proposed one. norm_rel (strict): lowercase; "_" and "-" to spaces; leading was / is / were / are / has / had / been
   dropped; spaces collapsed. loose_rel: strict, then trailing prepositions dropped and every word Porter-stemmed
   (directed / directs / direct -> direct). An old relation already merged ("a; b") is compared segment by segment, the
   closest segment counting. Classes (merge_class, in order): synonym (strict equal), synonym (loose equal only),
   containment (one side's strict words a proper subset of the other's), different.
II. Counterfactual KGs from (F)'s accepted changes replayed on the original KG, both with the rebuilt (document-side)
   vectors of the fixed (F) export (runs/fix/exports/2wiki/F):
   add -- new edges only: the fixed (F) export with every original edge's relation and row restored; a new edge whose
          relation a later edit merged / replaced gets the relation it was inserted with (its first relation update's
          "old"), its vector encoded again (the call cache has it from (F)'s run).
   rel -- merges / replaces only: the original data with every original edge whose relation (F) changed given (F)'s
          relation and fixed row; no new node or edge (updates on edges (F) itself added are dropped).
   Both evaluated on dev 500 as the final protocol (rag_eval, five retrievers, topN 10, one job at a time, 48 workers, no
   backoff; reader correction, equiv-v1), under a spending guard (LIMIT_USD, every attempt under runs/cheap).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import chain_check as C  # noqa: E402
import failure_dev as FD  # noqa: E402
import flip_dev as FL  # noqa: E402

OUT = REPO / "runs" / "cheap"
REP = FD.REP
SEED = config.seed()
LIMIT_USD = 0.6
F_EXPORT = REPO / "runs" / "fix" / "exports" / "2wiki" / "F"
CF = {"add": "① 只新增边", "rel": "② 只合并与替换"}
AUX = {"was", "is", "were", "are", "has", "had", "been"}
PREP = {"by", "in", "on", "at", "of", "to", "for", "from", "with", "as", "into", "onto", "upon"}
MCLS = ("syn_strict", "syn_loose", "contain", "different")
MLAB = {"syn_strict": "同义（严格口径）", "syn_loose": "同义（仅宽松口径）", "contain": "包含", "different": "不同关系"}


# ---------------------------------------------------------------- I. relation names
def norm_rel(r):
    ws = str(r).lower().replace("_", " ").replace("-", " ").split()
    while ws and ws[0] in AUX:
        ws = ws[1:]
    return " ".join(ws)


_STEM = None


def loose_rel(r):
    global _STEM
    if _STEM is None:
        from nltk.stem import PorterStemmer
        _STEM = PorterStemmer()
    ws = norm_rel(r).split()
    while len(ws) > 1 and ws[-1] in PREP:
        ws = ws[:-1]
    return " ".join(_STEM.stem(w) for w in ws)


def segments(r):
    return [x.strip() for x in str(r).split(";") if x.strip()]


def merge_class(old, new):
    """The class of a merge / replace of relation `old` (maybe already "a; b") by `new`."""
    segs = segments(old) or [str(old)]
    n_s, n_l, n_w = norm_rel(new), loose_rel(new), set(norm_rel(new).split())
    if any(norm_rel(s) == n_s for s in segs):
        return "syn_strict"
    if any(loose_rel(s) == n_l for s in segs):
        return "syn_loose"
    for s in segs:
        w = set(norm_rel(s).split())
        if w and n_w and w != n_w and (w < n_w or n_w < w):
            return "contain"
    return "different"


def rewrite_class(before, after):
    """The class of an evidence edge rewritten from relation `before` to `after` (merge: the segments added; replace:
    after itself)."""
    b = set(segments(before))
    added = [s for s in segments(after) if s not in b]
    if not added:
        return "syn_strict"
    order = {c: i for i, c in enumerate(MCLS)}
    return min((merge_class(before, s) for s in added), key=order.get)


def updates(edits):
    """The relation updates (merge / replace) of a run's accepted edits, in order."""
    return [u for e in edits if e["status"] == "ok" for u in e.get("relation_updates") or [] if u["mode"] in ("merge", "replace")]


# ---------------------------------------------------------------- II. counterfactual KGs
def spec():
    import fix_rerun as FR
    return FR.spec("2wiki")


def export_dir(kg):
    return OUT / "exports" / kg


def eval_dir(kg):
    return OUT / "eval" / kg / "dev@10"


def first_relations(edits):
    """{(subject, object) lowercased: the relation before the first merge / replace of the pair}."""
    out = {}
    for u in updates(edits):
        out.setdefault((str(u["sub"]).strip().lower(), str(u["obj"]).strip().lower()), u["old"])
    return out


def build_add(D0, F, firsts, encoder):
    """New edges only (see the module docstring); -> (data, kg, info)."""
    kg, kg0 = F["KG"], D0["KG"]
    pos0 = {tuple(e): i for i, e in enumerate(D0["edge_list"])}
    rows = list(F["edge_embeddings"])
    restored = first = split = 0
    enc = []
    for i, e in enumerate(F["edge_list"]):
        e = tuple(e)
        rel = str(kg.edges[e].get("relation", ""))
        if kg0.has_edge(*e):
            if str(kg0.edges[e].get("relation", "")) != rel:
                kg.edges[e]["relation"] = kg0.edges[e]["relation"]
                rows[i] = np.asarray(D0["edge_embeddings"][pos0[e]])
                restored += 1
            continue
        key = (str(kg.nodes[e[0]].get("id", e[0])).strip().lower(), str(kg.nodes[e[1]].get("id", e[1])).strip().lower())
        if key in firsts and firsts[key] != rel:
            kg.edges[e]["relation"] = firsts[key]
            first += 1
            enc.append(i)
        elif "; " in rel:
            kg.edges[e]["relation"] = rel.split("; ")[0]
            split += 1
            enc.append(i)
    texts = ["%s %s %s" % (kg.nodes[u]["id"], kg.edges[u, v]["relation"], kg.nodes[v]["id"]) for u, v in (tuple(F["edge_list"][i]) for i in enc)]
    for at in range(0, len(enc), 256):
        for i, v in zip(enc[at:at + 256], np.asarray(encoder.encode(texts[at:at + 256], normalize_embeddings=False))):
            rows[i] = v
    F["edge_embeddings"] = rows
    return F, kg, dict(source_export=str(F_EXPORT), relations_restored=restored, new_edges_first_relation=first, new_edges_split=split,
                       reencoded=len(enc))


def build_rel(D0, F):
    """Merges / replaces only (see the module docstring); -> (data, kg, info)."""
    kg, kgF = D0["KG"], F["KG"]
    posF = {tuple(e): i for i, e in enumerate(F["edge_list"])}
    rows = list(D0["edge_embeddings"])
    changed = 0
    for i, e in enumerate(D0["edge_list"]):
        e = tuple(e)
        if kgF.has_edge(*e) and str(kgF.edges[e].get("relation", "")) != str(kg.edges[e].get("relation", "")):
            kg.edges[e]["relation"] = kgF.edges[e]["relation"]
            rows[i] = np.asarray(F["edge_embeddings"][posF[e]])
            changed += 1
    D0["edge_embeddings"] = rows
    return D0, kg, dict(source="original + (F)'s relations on original edges", relations_changed=changed)


def stage_build():
    from qcover.io import data as qdata
    from qcover.refine import export as EX
    from qcover.retrievers.encoders import cached_sentence_encoder
    s = spec()
    R = FD.runs()
    firsts = first_relations(R["(F)"]["edits"])
    out = {}
    for kg in CF:
        d = export_dir(kg)
        if (d / "MANIFEST.json").exists():
            out[kg] = json.loads((d / "export.json").read_text(encoding="utf-8"))
            continue
        D0 = qdata.load_retrieval_data("2wiki", verify=False)
        F = EX.load_export(F_EXPORT, kg_name=s["kg_name"], encoder_model=s["encoder_model"])
        data, g, info = build_add(D0, F, firsts, cached_sentence_encoder()) if kg == "add" else build_rel(D0, F)
        out[kg] = EX._write(data, g, d, s["kg_name"], s["encoder_model"], info)
    print(json.dumps(out, indent=1))
    return out


def check_exports():
    """Offline checks of the two exports against the original and the fixed (F)."""
    from qcover.io import data as qdata
    from qcover.refine import export as EX
    s = spec()
    D0 = qdata.load_retrieval_data("2wiki", verify=False)
    F = EX.load_export(F_EXPORT, kg_name=s["kg_name"], encoder_model=s["encoder_model"])
    A = EX.load_export(export_dir("add"), kg_name=s["kg_name"], encoder_model=s["encoder_model"])
    B = EX.load_export(export_dir("rel"), kg_name=s["kg_name"], encoder_model=s["encoder_model"])
    kg0, kgF, kgA, kgB = D0["KG"], F["KG"], A["KG"], B["KG"]
    rel = lambda g, e: str(g.edges[e].get("relation", ""))  # noqa: E731
    e0 = [tuple(e) for e in D0["edge_list"]]
    eF = [tuple(e) for e in F["edge_list"]]
    return dict(original_edges=len(e0), f_edges=len(eF), add_edges=len(A["edge_list"]), rel_edges=len(B["edge_list"]),
                add_original_relations_kept=sum(1 for e in e0 if rel(kgA, e) == rel(kg0, e)),
                add_new_edges=sum(1 for e in A["edge_list"] if not kg0.has_edge(*e)),
                add_semicolon_new=sum(1 for e in A["edge_list"] if not kg0.has_edge(*e) and ";" in rel(kgA, tuple(e))),
                rel_new_edges=sum(1 for e in B["edge_list"] if not kg0.has_edge(*e)),
                rel_changed=sum(1 for e in e0 if rel(kgB, e) != rel(kg0, e)),
                rel_equal_f=sum(1 for e in e0 if rel(kgB, e) != rel(kg0, e) and rel(kgB, e) == rel(kgF, e)),
                f_changed_original=sum(1 for e in e0 if rel(kgF, e) != rel(kg0, e)))


# ---------------------------------------------------------------- money, evaluation, post
def spent():
    import batch_full as BF
    import refine_downstream_paper_eval as PE
    parts = [(p, PE.READER_ENV) for p in OUT.glob("eval/*/*/attempts.jsonl")] + [(p, PE.READER_ENV) for p in OUT.glob("post10/reader_fix*/attempts.jsonl")]
    parts += [(p, "QCOVER_JUDGE") for p in OUT.glob("post10/equiv*/attempts.jsonl")]
    return BF.cost_of(parts)


def stage_eval():
    import batch_nq as N
    import ext_eval as X
    import refine_downstream_paper_eval as PE
    for kg in CF:
        d = eval_dir(kg)
        if N.eval_ok(d):
            continue
        d.mkdir(parents=True, exist_ok=True)
        cmd = N.job_cmd("2wiki", "dev", 10, tuple(PE.RETRIEVERS), data=export_dir(kg), out=d)
        p = subprocess.Popen(cmd, cwd=REPO, env=X._env(), stdout=open(d / "stdout.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(20)
            usd = spent()
            n = sum(1 for _ in open(d / "results.jsonl", encoding="utf-8")) if (d / "results.jsonl").exists() else 0
            print("eval %s: %d / 500, spent $%.4f" % (kg, n, usd), flush=True)
            if usd > LIMIT_USD or N.has_402(d):
                p.terminate()
                raise SystemExit("stopped: spent $%.4f (limit $%.2f) or a 402" % (usd, LIMIT_USD))
        if not N.eval_ok(d):
            raise SystemExit("evaluation %s: errors or a 402; see %s" % (kg, d))
        print("eval %s done, spent $%.4f" % (kg, spent()), flush=True)


def stage_post():
    import batch_nq as N
    import refine_downstream_paper_eval as PE
    from qcover.refine import guard_eval as G
    sets = [(10, tuple(PE.RETRIEVERS), G.read_results(eval_dir(kg) / "results.jsonl")) for kg in CF]
    N.stage_post(("2wiki",), root=OUT, sets=sets)
    usd = spent()
    print("post done, spent $%.4f" % usd, flush=True)
    if usd > LIMIT_USD:
        raise SystemExit("spent $%.4f over the limit $%.2f" % (usd, LIMIT_USD))


# ---------------------------------------------------------------- report
def run_report():
    import pickle
    import batch_nq as N
    import chain_check_v2 as V
    import pooled as P
    import refine_downstream_paper_eval as PE
    from qcover.generate import text_grounded as T
    from qcover.io import data as qdata
    from qcover.refine import guard_eval as G
    rng = np.random.default_rng(SEED)
    RTS = list(PE.RETRIEVERS)
    RL = {rt: PE.LABEL[rt].replace("（补充）", "") for rt in RTS}
    qs = FD.dev_questions()
    byid = {q["_id"]: q for q in qs}
    data = qdata.load_retrieval_data("2wiki", verify=False)
    kg0 = data["KG"]
    text = data["text_dict"]
    by_title = C.title_ids(text)
    ptitle = {k: T.title(v) for k, v in text.items()}
    by_norm = {}
    for k, v in ptitle.items():
        by_norm.setdefault(C.norm(v), k)
    idx0 = V.Index2(kg0)
    m0 = FL.edge_maps(kg0)
    cx = P.ctx()
    cx.fix.update(N.n1_fixes(OUT))
    cx.jd.update(N.n1_judged(OUT))
    rows, _sk = P.kg_rows("2wiki", cx, ("dev",), FD.TOPN)
    right = cx.right(FD.TOPN)
    R = FD.runs()
    st0 = {q["_id"]: FD.q_state(q, idx0)[1] for q in qs}
    evp = {q["_id"]: list(dict.fromkeys(p for p in (FD.ev_passage(ev, [t for t, _n in q["supporting_facts"]], by_title, by_norm) for ev in q["evidences"]) if p))
           for q in qs}
    ents = {q["_id"]: {x for ev in q["evidences"] for x in (ev[0], ev[2])} for q in qs}

    def records(rows1, kg1):
        ix1 = V.Index2(kg1)
        st1 = {q["_id"]: FD.q_state(q, ix1)[1] for q in qs}
        E = {qid: [FL.ev_pairs(a, b) for a, b in zip(st0[qid], st1[qid])] for qid in byid}
        return FL.pair_records(byid, RTS, right, rows["original"], rows1, kg0, m0, kg1, FL.edge_maps(kg1), E, ents, evp, ptitle)
    L = ["# 便宜检查两项（2wiki dev 500）", "",
         "代码：`experiments/cheap_dev.py`。只列数字，不作结论。只用 dev 500；对错与匹配口径同 `failure_dev` / `flip_dev`（topN 10，读者修正 + equiv-v1，断链检查 v2）。", ""]
    # ------------------------------------------------ I
    L += ["## 一、关系合并的分类（离线）", "",
          "对象：三个 KG 中全部被接受的关系合并与关系替换（`relation_updates`，旧关系名 vs 提议的新关系名）。", "",
          "- 严格口径：小写；下划线、连字符改空格；去掉开头的 was / is / were / are / has / had / been（可连续去掉）；合并空格。",
          "- 宽松口径：严格口径之后，去掉末尾的介词（%s，可连续去掉，至少留一个词），每个词取 Porter 词干（directed / directs / direct → direct）。" % " / ".join(sorted(PREP)),
          "- 旧关系名已是合并结果（「a; b」）时逐段比较，取最接近的一段。按顺序判定：同义（严格口径相同）→ 同义（仅宽松口径相同）→ 包含（一方的严格口径词集是另一方的真子集）→ 不同关系。"
          "宽松口径下的同义 = 前两类之和。", "",
          "| KG | 方式 | 条数 | %s |" % " | ".join(MLAB[c] for c in MCLS), "|---|---|---|%s" % ("---|" * len(MCLS))]
    ups = {lab: updates(R[lab]["edits"]) for lab in FD.KG_LABELS}
    for lab in FD.KG_LABELS:
        for mode in ("merge", "replace", "全部"):
            us = [u for u in ups[lab] if mode == "全部" or u["mode"] == mode]
            c = Counter(merge_class(u["old"], u["proposed"]) for u in us)
            L.append("| %s | %s | %d | %s |" % (lab, {"merge": "关系合并", "replace": "关系替换"}.get(mode, mode), len(us), " | ".join(FD.pct(c[x], len(us)) for x in MCLS)))
    L += ["", "| KG | refine 后 KG 的边 | 关系名含「;」 | 含 3 段及以上（两个以上分号） |", "|---|---|---|---|"]
    for lab in FD.KG_LABELS:
        g = R[lab]["kg"]
        rels = [str(a.get("relation", "")) for _u, _v, a in g.edges(data=True)]
        L.append("| %s | %d | %d | %d |" % (lab, len(rels), sum(1 for r in rels if ";" in r), sum(1 for r in rels if r.count(";") >= 2)))
    L += ["", "### 各类随机 15 例（三个 KG 合在一起抽，种子 %d）" % SEED, ""]
    allu = [(lab, u) for lab in FD.KG_LABELS for u in ups[lab]]
    for c in MCLS:
        ks = [x for x in allu if merge_class(x[1]["old"], x[1]["proposed"]) == c]
        pick = sorted(rng.choice(len(ks), size=min(15, len(ks)), replace=False).tolist()) if ks else []
        L += ["**%s**（%d 条）" % (MLAB[c], len(ks)), "", "| KG | 方式 | 主语 | 旧关系名 | 新关系名 | 宾语 |", "|---|---|---|---|---|---|"]
        for j in pick:
            lab, u = ks[j]
            L.append("| %s | %s | %s | %s | %s | %s |" % (lab, u["mode"], FD._esc(u["sub"]), FD._esc(u["old"]), FD._esc(u["proposed"]), FD._esc(u["obj"])))
        L.append("")
    res = {lab: records(rows[lab], R[lab]["kg"]) for lab in FD.KG_LABELS}
    L += ["### 与翻转的关联：flip_dev B 类（证据边被改写）", "",
          "每对取第一条被改写的证据边，按改写前后的关系名分类（合并：新增的那一段 vs 改写前；替换：改写后 vs 改写前）。", "",
          "| KG | 转移 | B 类对数 | %s |" % " | ".join(MLAB[c] for c in MCLS), "|---|---|---|%s" % ("---|" * len(MCLS))]
    for lab in FD.KG_LABELS:
        for t in ("对→错", "错→对"):
            bs = [v for v in res[lab].values() if v["tr"] == t and v["cls"] == "B"]
            c = Counter(rewrite_class(v["rw"][0][1], v["rw"][0][2]) for v in bs)
            L.append("| %s | %s | %d | %s |" % (lab, t, len(bs), " | ".join(str(c[x]) for x in MCLS)))
    # ------------------------------------------------ II
    if not all(N.eval_ok(eval_dir(k)) for k in CF):
        L += ["", "## 二、反事实评测", "", "未完成评测。"]
        return L
    info = {k: json.loads((export_dir(k) / "export.json").read_text(encoding="utf-8")) for k in CF}
    chk = check_exports()
    for k in CF:
        rows[CF[k]] = cx.corr(G.read_results(eval_dir(k) / "results.jsonl"), "cheap %s dev@10" % k)
    labs = ["(F)", CF["add"], CF["rel"]]
    kgs = {"(F)": R["(F)"]["kg"]}
    for k in CF:
        with open(export_dir(k) / "kg.pkl", "rb") as fh:
            kgs[CF[k]] = pickle.load(fh)
    for k in CF:
        res[CF[k]] = records(rows[CF[k]], kgs[CF[k]])
    L += ["", "## 二、反事实评测（dev 500）", "",
          "- 两张 KG 都以修复后 (F) 的导出（`runs/fix/exports/2wiki/F`，新增与改写过的边为文档侧向量）为来源：",
          "  - %s：(F) 导出中 original 已有的边恢复 original 的关系名与向量行（%d 条）；新增边若后来被合并或替换过，恢复为插入时的关系名（取该实体对第一次关系更新的旧关系名，%d 条；"
          "无记录而含「; 」的取第一段，%d 条），重新编码 %d 条（走缓存）。" % (CF["add"], info["add"]["relations_restored"], info["add"]["new_edges_first_relation"],
                                                         info["add"]["new_edges_split"], info["add"]["reencoded"]),
          "  - %s：original 数据中 (F) 改过关系名的已有边换成 (F) 的关系名与修复后的向量行（%d 条）；不加任何节点与边（(F) 对它自己新增的边做的合并 / 替换因此不出现）。" % (
              CF["rel"], info["rel"]["relations_changed"]),
          "- 离线核对：original %d 条关系边，(F) %d 条；①%d 条，其中新增边 %d、新增边关系名含「;」%d，original 边关系名与 original 相同 %d / %d；"
          "②%d 条，新增边 %d，关系名与 original 不同 %d（其中与 (F) 相同 %d），(F) 改过关系名的 original 边 %d。" % (
              chk["original_edges"], chk["f_edges"], chk["add_edges"], chk["add_new_edges"], chk["add_semicolon_new"], chk["add_original_relations_kept"],
              chk["original_edges"], chk["rel_edges"], chk["rel_new_edges"], chk["rel_changed"], chk["rel_equal_f"], chk["f_changed_original"]),
          "- 评测：`qcover.refine.rag_eval`，五个检索器，topN 10，一次一个任务、48 并发、不降并发；读者修正 + equiv-v1（`batch_nq.stage_post`，已有的修正与判定复用）。"
          "(F) 为修复后口径（`batch_nq.f_fixed`：SimpleGraph、HippoRAG、HippoRAG2 为重建边向量后的评测，Subgraph、ToG 为修复前的原结果）；①、② 的五个检索器都是本次新评测。",
          "- 构图时 ① 重新编码的 9 条边文本中有缓存未命中的（至多 9 条），走了嵌入调用；嵌入调用不在下面的守卫计数内。", ""]
    L += ["### 1. 四种转移（相对 original；(题, 检索器) 对数）", "", "| KG | 检索器 | 对数 | 对→对 | 错→对 | 对→错 | 错→错 | 净值（错→对 − 对→错） |", "|---|---|---|---|---|---|---|---|"]
    for lab in labs:
        for rt in RTS + ["全部"]:
            c = Counter(v["tr"] for (qid, r), v in res[lab].items() if rt == "全部" or r == rt)
            L.append("| %s | %s | %d | %d | %d | %d | %d | %+d |" % (lab, RL.get(rt, rt), sum(c.values()), c["对→对"], c["错→对"], c["对→错"], c["错→错"], c["错→对"] - c["对→错"]))
    sc = {lab: P.scores(rows[lab], RTS, None)[0] for lab in ["original"] + labs}
    L += ["", "### 2. 五检索器逐题合并的 ΔF1（相对 original，百分点；10000 次配对 bootstrap，种子 %d）" % SEED, "",
          "| KG | 题数 | ΔF1 | 95%% 区间 | %s |" % " | ".join(RL[r] for r in RTS), "|---|---|---|---|%s" % ("---|" * len(RTS))]
    for lab in labs:
        c = P.compare(sc[lab], sc["original"], "f1", RTS)
        L.append("| %s | %d | %+.2f | [%+.2f, %+.2f] | %s |" % (lab, c["n"], c["mean"], c["lo"], c["hi"], " | ".join("%+.2f" % x for x in c["per"])))
    L += ["", "### 3. top-k 中的证据数（均值，前 = original，后 = 该 KG）", "",
          "证据的命中节点对取 original 与该 KG 上关系感知命中的并集（同 flip_dev），所以「前」也随 KG 而变：关系名被合并后才含关键词的已有边，在「前」里也算证据。", "","| KG | 三元组检索器 对数 | 证据三元组 前 | 后 | 段落检索器 对数 | 证据段落 前 | 后 |", "|---|---|---|---|---|---|---|"]
    for lab in labs:
        tv = [v for (qid, r), v in res[lab].items() if r in FL.TRIPLE_RT]
        pv = [v for (qid, r), v in res[lab].items() if r not in FL.TRIPLE_RT]
        L.append("| %s | %d | %.3f | %.3f | %d | %.3f | %.3f |" % (lab, len(tv), np.mean([sum(v["eb"]) for v in tv]), np.mean([sum(v["ea"]) for v in tv]),
                                                                len(pv), np.mean([sum(v["eb"]) for v in pv]), np.mean([sum(v["ea"]) for v in pv])))
    L += ["", "### 4. 按 flip_dev 规则归类", ""]
    for t in ("对→错", "错→对"):
        L += ["| KG | %s 对数 | %s |" % (t, " | ".join(FL.CLAB[t][c] for c in FL.CLS)), "|---|---|%s" % ("---|" * len(FL.CLS))]
        for lab in labs:
            ks = [v for v in res[lab].values() if v["tr"] == t]
            c = Counter(v["cls"] for v in ks)
            L.append("| %s | %d | %s |" % (lab, len(ks), " | ".join(FD.pct(c[x], len(ks)) for x in FL.CLS)))
        L.append("")
    L += ["### 5. 与完整 (F) 翻转的重合", ""]
    for t in ("对→错", "错→对"):
        fk = [k for k, v in res["(F)"].items() if v["tr"] == t]
        a = {k for k, v in res[CF["add"]].items() if v["tr"] == t}
        b = {k for k, v in res[CF["rel"]].items() if v["tr"] == t}
        c = Counter(("both" if k in a and k in b else "add" if k in a else "rel" if k in b else "none") for k in fk)
        L += ["完整 (F) 的 %d 个%s对：在 ①、② 中也是%s —— 只在 ① %s；只在 ② %s；两者都是 %s；两者都不是 %s。①的%s对共 %d，②的共 %d。" % (
            len(fk), t, t, FD.pct(c["add"], len(fk)), FD.pct(c["rel"], len(fk)), FD.pct(c["both"], len(fk)), FD.pct(c["none"], len(fk)), t, len(a), len(b)), ""]
    L += ["### 6. 费用", "", "本次（`runs/cheap` 下全部调用，守卫上限 $%.2f）：$%.4f。" % (LIMIT_USD, spent()), ""]
    return L


def report():
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with C.NetGuard() as g:
        L = run_report()
    L += ["## 运行", "", "生成本报告时的联网连接尝试：%d 次（评测与读者修正 / equiv-v1 在 `eval` 阶段进行）。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "cheap_dev.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("API calls: %d" % g.calls)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "build":
        stage_build()
        print(json.dumps(check_exports(), indent=1))
    elif cmd == "eval":
        stage_eval()
        stage_post()
    elif cmd == "report":
        report()
    else:
        raise SystemExit("usage: cheap_dev.py build | eval | report")


if __name__ == "__main__":
    main()
