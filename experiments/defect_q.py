"""Defect-driven questions for (F), on batch_refine's 100 sample regions (2wiki). Numbers only.

    PYTHONPATH=src:third_party python experiments/defect_q.py sample     # offline: region passages, groups (runs/defect_q)
    PYTHONPATH=src:third_party python experiments/defect_q.py estimate   # offline: cost
    PYTHONPATH=src:third_party python experiments/defect_q.py run        # generation, check, refine, judges, report

Passages (every group): a region's (F) focus passages, then the passages assigned to it by title entity (chain_check_v2,
corpus order); no 6-passage limit, the 1500-word limit kept (multihop_pilot.cap). Triples: the region's; edit limit:
the original (F) batch's, max(10, 3n). Groups (anchors): the foci of the region's (b) questions, K questions each at most.
Fd ((F)-defect): defect-gen-v1 writes per group one question per defect found (missing / wrong) or one plain question
marked "none"; refine batch-v1-direct with them (old_fact judged with the edit's question, as (F)). N2s (two-step N1):
batch-v1-nq-2step (findings, then edits). N1f (N1-full): batch-v1-nq. No benchmark information reaches generation or
refine. MAX_CHECK defect questions judged (defect-check-v1). Measures as the N1 sample report, the 56 dev facts' hits,
hits per new edge, the new edges' relations (matched.qrel).
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import batch_n3 as N3  # noqa: E402
import batch_nq as N  # noqa: E402

OUT = REPO / "runs" / "defect_q"
REP = config.reports_dir() / "defect_q"
SEED = config.seed()
K = 2                                          # two_level.S2_K: (b)'s questions a group
MAX_CHECK, MAX_CHECK_FULL, MAX_WORDS = 30, 50, 1500
GEN, CHECK = "defect-gen-v1", "defect-check-v1"
GROUPS = {"Fd": "batch-v1-direct", "N2s": "batch-v1-nq-2step", "N1f": "batch-v1-nq"}
GLAB = {"Fd": "(F)-缺陷", "N2s": "两步 N1", "N1f": "N1-全文"}
SETTING = config.env("DQ_SETTING") or "sample"   # sample: the 100 sample regions; 2wiki: every (F) region (defect_full.py)
DATASET = SETTING if SETTING in ("hotpotqa", "locomo", "musique", "hotpotqa_rx", "2wiki_rx", "musique_rx", "locomo_rx") else "2wiki"   # hotpotqa: every HotpotQA (F) region (dense_hotpot.py); locomo: locomo_full.py
if SETTING in ("hotpotqa", "locomo", "musique", "hotpotqa_rx", "2wiki_rx", "musique_rx", "locomo_rx"):
    N._modules(SETTING)                        # batch_full / batch_refine on HotpotQA (hotpot_full.patch) / LoCoMo (locomo_full.patch) for the process


def base():
    return OUT if SETTING == "sample" else OUT / SETTING
DEFECTS = ("missing", "wrong", "none")


# ---------------------------------------------------------------- generation reply
def parse_gen(raw, n_groups, k=K):
    """defect-gen-v1's reply -> (status, [dict(group index, question, answer, passages, defect)], groups without output).
    Per group: its defect questions (at most k); a group with no defect question keeps one "none" question."""
    import json_repair
    try:
        d = json_repair.loads(raw or "")
    except Exception:  # noqa: BLE001
        return "parse_error", [], list(range(n_groups))
    if not isinstance(d, dict) or not isinstance(d.get("groups"), list):
        return "parse_error", [], list(range(n_groups))
    by = {}
    for g in d["groups"]:
        if not isinstance(g, dict):
            continue
        s = str(g.get("group", "")).strip().strip("[]").upper()
        if not (s.startswith("G") and s[1:].isdigit() and 1 <= int(s[1:]) <= n_groups):
            continue
        for q in g.get("questions") or []:
            if isinstance(q, dict) and str(q.get("question") or "").strip():
                dt = str(q.get("defect") or "").strip().lower()
                by.setdefault(int(s[1:]) - 1, []).append(dict(question=str(q["question"]).strip(), answer=str(q.get("answer") or "").strip(),
                                                            passages=[str(p).strip().strip("[]") for p in (q.get("passages") or [])],
                                                            defect=dt if dt in DEFECTS else "none"))
    out = []
    for gi in sorted(by):
        qs = by[gi]
        defects = [q for q in qs if q["defect"] != "none"][:k]
        for q in defects or qs[:1]:
            out.append(dict(q, group=gi, defect=q["defect"] if defects else "none"))
    return "ok", out, [i for i in range(n_groups) if i not in by]


def group_kinds(rows, n_groups):
    """Per group: missing / wrong (has such a question) / none (only a plain one) / no output."""
    c = Counter()
    for gi in range(n_groups):
        ds = {r["defect"] for r in rows if r["group"] == gi}
        c["missing" if "missing" in ds else "wrong" if "wrong" in ds else "none" if "none" in ds else "no_output"] += 1
    return c


# ---------------------------------------------------------------- sample (offline)
def build_sample():
    """sample: batch_refine's 100 regions, (b)'s questions; 2wiki / hotpotqa: batch_full's (F) regions and questions."""
    import chain_check_v2 as CV
    import multihop_pilot as MP
    from qcover.io import data as qdata
    from qcover.refine import batch as BB
    data = qdata.load_retrieval_data(DATASET, verify=False)
    text, el = data["text_dict"], data["edge_list"]
    idx = CV.Index2(data["KG"])
    R = CV.region_ctx()
    tr = CV.title_regions(R, text, idx)
    order = {t: k for k, t in enumerate(text)}
    if SETTING == "sample":
        import batch_refine as BR
        S = BR._ctx()
        f_items = {it["meta"]["region"]: it for it in BR.items("F")}
        regions, qs, tri = S["sample"]["regions"], S["qs"], S["tri"]
    else:
        import batch_full as BF
        f_items = {it["meta"]["region"]: it for it in R["items"]}
        regions, tri, qs = sorted(f_items), R["S"]["tri"], {}
        for q in N._jsonl(BF.OUT / "questions.jsonl"):
            qs.setdefault(q["region"], []).append(q)
    reg = {}
    for r in regions:
        it = f_items[r]
        own = [t for t, _x in it["passages"]]
        assigned = sorted((t for t, v in tr.items() if v == r and t not in own), key=order.__getitem__)
        kept, left = MP.cap(own + assigned, text, MAX_WORDS)
        anchors = list(dict.fromkeys(q["focus"] for q in qs[r]))
        per = Counter(q["focus"] for q in qs[r])
        reg[str(r)] = dict(passages=kept, left_out=left, own=len(own), assigned=len(assigned), edges=[list(el[e]) for e in tri.get(r, [])],
                           max_edits=BB.max_edits_for(len(it["qids"])), anchors=anchors, f_questions=len(it["qids"]), max_per_group=max(per.values()))
    s = dict(regions=list(regions), reg=reg)
    base().mkdir(parents=True, exist_ok=True)
    (base() / "sample.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    return s


def sample():
    p = base() / "sample.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else build_sample()


def text_dict():
    from qcover.io import data as qdata
    return qdata.load_retrieval_data(DATASET, verify=False)["text_dict"]


def kg():
    from qcover.io import data as qdata
    return qdata.load_retrieval_data(DATASET, verify=False)["KG"]


def gen_rows():
    p = base() / "Fd" / "questions.jsonl"
    out = {}
    for r in N._jsonl(p) if p.exists() else []:
        out.setdefault(str(r["region"]), []).append(r)
    return out


def items(group, s=None, text=None):
    s, text = s or sample(), text or text_dict()
    gq = gen_rows() if group == "Fd" else {}
    out = []
    for r in s["regions"]:
        x = s["reg"][str(r)]
        qq = gq.get(str(r), [])
        out.append(dict(key="%s-r%d" % (group, r), qids=[q["qid"] for q in qq], questions=[q["question"] for q in qq],
                        edges=[tuple(e) for e in x["edges"]], passages=[(t, text[t]) for t in x["passages"]], max_edits=x["max_edits"],
                        meta=dict(region=r)))
    return out


def rdir(group):
    return base() / group / "runs" / group


# ---------------------------------------------------------------- stages
def gen_messages(x, text, graph):
    from qcover.generate.prompts import load_prompt
    from qcover.refine import batch as BB
    lines, _t, plines = BB.render(graph, [tuple(e) for e in x["edges"]], [(t, text[t]) for t in x["passages"]])
    p = load_prompt(GEN)
    groups = "\n".join("[G%d] %s" % (k + 1, a) for k, a in enumerate(x["anchors"]))
    return lines, [{"role": "system", "content": p["system"]},
                   {"role": "user", "content": p["user"].format(TRIPLES="\n".join(lines) or "(none)", PASSAGES="\n\n".join(plines), GROUPS=groups, K=K)}]


def stage_gen():
    import text_grounded_generate as TG
    import two_level as M
    from qcover.generate.llm import chat_request
    p = base() / "Fd" / "questions.jsonl"
    if p.exists():
        return
    s, text, graph = sample(), text_dict(), kg()
    client, model, extra, att = TG.judge_client(base() / "Fd" / "gen")

    def one(r):
        x = s["reg"][str(r)]
        _lines, msgs = gen_messages(x, text, graph)
        res = client.complete(chat_request(model, msgs, 0.0, 8192, extra_body=extra or None), {"phase": GEN, "key": "gen-r%d" % r},
                              parse=lambda raw: ("ok", raw, None))
        st, rows, missing = parse_gen(res.get("text"), len(x["anchors"]))
        pid = {"P%d" % (k + 1): t for k, t in enumerate(x["passages"])}
        out = [dict(region=r, qid="dq-r%d-%d" % (r, k), group=q["group"], anchor=x["anchors"][q["group"]], question=q["question"], answer=q["answer"],
                    passages=[pid[v] for v in q["passages"] if v in pid], defect=q["defect"]) for k, q in enumerate(rows)]
        return dict(region=r, status=st if res["status"] == "ok" else res["status"], groups=len(x["anchors"]), no_output=missing,
                    kinds=dict(group_kinds(rows, len(x["anchors"])))), out
    res = M.A._pool(one, s["regions"], workers=16)
    att.close()
    p.parent.mkdir(parents=True, exist_ok=True)
    M.TF._write_jsonl(base() / "Fd" / "gen_regions.jsonl", [a for a, _b in res])
    M.TF._write_jsonl(p, [q for _a, b in res for q in b])


def stage_check():
    """MAX_CHECK random defect questions (seed 2026): do the region's triples give the answer?"""
    import text_grounded_generate as TG
    import two_level as M
    from qcover.generate.llm import chat_request
    from qcover.generate.prompts import load_prompt
    from qcover.refine import batch as BB
    p = base() / "Fd" / "check.jsonl"
    if p.exists():
        return
    s, graph = sample(), kg()
    qs = [q for qq in gen_rows().values() for q in qq if q["defect"] in ("missing", "wrong")]
    n = MAX_CHECK if SETTING == "sample" else MAX_CHECK_FULL
    pick = [qs[k] for k in sorted(np.random.default_rng(SEED).choice(len(qs), size=min(n, len(qs)), replace=False).tolist())] if qs else []
    client, model, extra, att = TG.judge_client(base() / "Fd" / "check")
    tmpl = load_prompt(CHECK)

    def one(q):
        lines, _t, _p = BB.render(graph, [tuple(e) for e in s["reg"][str(q["region"])]["edges"]], [])
        msgs = [{"role": "system", "content": tmpl["system"]},
                {"role": "user", "content": tmpl["user"].format(TRIPLES="\n".join(lines) or "(none)", QUESTION=q["question"], ANSWER=q["answer"])}]
        res = client.complete(chat_request(model, msgs, 0.0, 256, extra_body=extra or None), {"phase": CHECK, "key": q["qid"]}, parse=lambda raw: ("ok", raw, None))
        import json_repair
        try:
            v = str((json_repair.loads(res.get("text") or "") or {}).get("verdict", "")).strip().lower()
        except Exception:  # noqa: BLE001
            v = ""
        return dict(qid=q["qid"], defect=q["defect"], verdict=v if v in ("gives", "missing", "wrong") else None)
    rows = M.A._pool(one, pick, workers=8)
    att.close()
    M.TF._write_jsonl(p, rows)


def stage_refine(group):
    rd = rdir(group)
    judge = None
    if group == "Fd":
        import two_level as M
        rd.mkdir(parents=True, exist_ok=True)
        judge = M.relation_judge(rd)                                    # with the edit's question, as (F)
    return N.stage_refine(SETTING, its=items(group), name=group, rd=rd, version=GROUPS[group], export=SETTING != "sample", judge=judge)


def stage_judge(group):
    its = items(group)
    ch = N.changes(SETTING, rd=rdir(group), its=its)
    todo = [(dict(key="%s|%d|%s" % (group, i, "|".join(ch[i][1])), kind="sample", group=group, qid=None, change=ch[i][2],
                  edit="Insert the fact: (%s, %s, %s)" % ch[i][1], question="", passages=ch[i][4]), N.JUDGE_NQ) for i in N.sample_pick(len(ch))]
    from qcover.io import data as qdata
    text = qdata.load_retrieval_data(DATASET, verify=False)["text_dict"]
    todo += [(it, "edit-v1") for it in N.hit_items(group, ch, N.dev_facts(SETTING), text)]
    return N.stage_judge(SETTING, out=base() / group, todo=todo)


# ---------------------------------------------------------------- estimate (offline)
def estimate():
    """Prompts rendered (characters / 3.5); generation output 70 tokens a question (K a group); refine outputs and
    old_fact cost scaled per edit limit from the sample runs ((F) for Fd, N1 for N1f, N1 x 1.6 for N2s)."""
    import batch_full as BF
    import text_grounded_generate as TG
    from qcover.refine import batch as BB
    s, text, graph = sample(), text_dict(), kg()
    rin, rout = TG._price("QCOVER_REFINE")
    jin, jout = TG._price("QCOVER_JUDGE")
    gin = sum(len(m["content"]) for r in s["regions"] for m in gen_messages(s["reg"][str(r)], text, graph)[1]) / 3.5
    nq = sum(len(s["reg"][str(r)]["anchors"]) * K for r in s["regions"])
    out = dict(gen=dict(calls=len(s["regions"]), input_tokens=gin, questions_max=nq, cost=(gin * jin + nq * 70 * jout) / 1e6), check=MAX_CHECK * 0.0003)
    lim = sum(s["reg"][str(r)]["max_edits"] for r in s["regions"])
    ref = {"Fd": (N.f_rdir("sample"), 1.0), "N1f": (N.rdir("sample"), 1.0), "N2s": (N.rdir("sample"), 1.6)}
    for g, version in GROUPS.items():
        rd, mult = ref[g]
        st = N.refine_stats(rd)
        lim0 = sum(BB.max_edits_for(len(r["batch_qids"])) for r in N._jsonl(rd / "queries.jsonl"))
        its = items(g, s, text)
        if g == "Fd":
            for it in its:
                n = len(s["reg"][str(it["meta"]["region"])]["anchors"]) * K
                it["questions"], it["qids"] = ["x" * 90] * n, ["q"] * n
        chars = sum(len(m["content"]) for it in its for m in BB.messages(version, *BB.render(graph, it["edges"], it["passages"])[::2], it["questions"],
                                                                           it["max_edits"]))
        tout = st["completion_tokens"] / lim0 * lim * mult
        rel = BF.cost_of([(rd / "attempts.jsonl", "QCOVER_JUDGE")]) / lim0 * lim * mult
        out[g] = dict(input_tokens=chars / 3.5, output_tokens=tout, refine=(chars / 3.5 * rin + tout * rout) / 1e6, relation_judge=rel, edit_judge=0.01)
    out["total"] = out["gen"]["cost"] + out["check"] + sum(out[g]["refine"] + out[g]["relation_judge"] + out[g]["edit_judge"] for g in GROUPS)
    out["sample"] = dict(regions=len(s["regions"]), groups=sum(len(s["reg"][str(r)]["anchors"]) for r in s["regions"]),
                         over_words=sum(1 for r in s["regions"] if s["reg"][str(r)]["left_out"]), left_out=sum(len(s["reg"][str(r)]["left_out"]) for r in s["regions"]),
                         max_per_group=max(s["reg"][str(r)]["max_per_group"] for r in s["regions"]))
    (base() / "estimate.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- report
def usage(parts):
    import fix_report as FRP
    return FRP.usage([p for p in parts if p[0].exists()])


def report():
    import matched as MT
    s = sample()
    pct = lambda a, b: "%d / %d（%.1f%%）" % (a, b, 100 * a / b) if b else "—"  # noqa: E731
    gq = [q for qq in gen_rows().values() for q in qq]
    gr = N._jsonl(base() / "Fd" / "gen_regions.jsonl") if (base() / "Fd" / "gen_regions.jsonl").exists() else []
    kinds = sum((Counter(r["kinds"]) for r in gr), Counter())
    chk = N._jsonl(base() / "Fd" / "check.jsonl") if (base() / "Fd" / "check.jsonl").exists() else []
    ug, uc = usage([(base() / "Fd" / "gen" / "attempts.jsonl", "QCOVER_JUDGE")]), usage([(base() / "Fd" / "check" / "attempts.jsonl", "QCOVER_JUDGE")])
    ngroups = sum(len(s["reg"][str(r)]["anchors"]) for r in s["regions"])
    L = ["# 缺陷出题的 (F)：样本（2wiki，100 个样本区域）", "",
         "代码：`experiments/defect_q.py`；结果在 `runs/defect_q/`（git 忽略）。只列数字，不作结论。出题与 refine 都不使用任何 bench 信息；模型 DeepSeek V4.1 Flash，全部调用走缓存。", "",
         "段落（三组相同）：区域原有的 (F) 焦点段落，加按标题实体分到该区域的段落（语料顺序）；不设 6 段上限，保留 1500 词上限（放不下的段落跳过）："
         "超限区域 %d 个、跳过段落 %d 个；区域段落数：%s。三元组 = 区域三元组；每批改动上限 = 原 (F) 该批的上限 max(10, 3n)。"
         "小组（锚点）= 区域内 (b) 题的焦点实体，共 %d 个；每小组最多 %d 题（同原 (F)）。" % (
             sum(1 for r in s["regions"] if s["reg"][str(r)]["left_out"]), sum(len(s["reg"][str(r)]["left_out"]) for r in s["regions"]),
             _dist([len(s["reg"][str(r)]["passages"]) for r in s["regions"]]), ngroups, K), "",
         "组别：(F)-缺陷 = defect-gen-v1 出题（每区域一次调用，逐小组找缺失 / 错误的事实，每个缺陷一题；确实找不到缺陷的小组出一道普通覆盖题并标「无缺陷」）"
         "+ batch-v1-direct refine（old_fact 判定带该改动的题，同 (F)）；两步 N1 = batch-v1-nq-2step（同一次调用先列出发现的缺失或错误并引用段落，再给改动）；"
         "N1-全文 = batch-v1-nq。原 (F)、N1、N3 样本为已有结果，**段落条件不同**（(F)、N1 只给焦点段落；N3 给样本区域三元组的全部出处段落）。", "",
         "## 1. 出题（(F)-缺陷）", "",
         "调用 %d 次（缓存 %d），token %d / %d，费用 $%.4f；题目 %d 道（缺失 %d、错误 %d、无缺陷 %d）。小组：标为缺失 %d、错误 %d、无缺陷 %d、没有输出 %d（共 %d）。" % (
             ug[0], ug[1], ug[2], ug[3], ug[4], len(gq), sum(1 for q in gq if q["defect"] == "missing"), sum(1 for q in gq if q["defect"] == "wrong"),
             sum(1 for q in gq if q["defect"] == "none"), kinds["missing"], kinds["wrong"], kinds["none"], kinds["no_output"], ngroups),
         "随机 %d 道缺陷题（种子 %d）用 defect-check-v1 判定区域三元组能否给出答案：给不出 %d、给错 %d、能给出 %d、无判定 %d；「确实给不出或给错」%s。费用 $%.4f。" % (
             len(chk), SEED, sum(1 for x in chk if x["verdict"] == "missing"), sum(1 for x in chk if x["verdict"] == "wrong"),
             sum(1 for x in chk if x["verdict"] == "gives"), sum(1 for x in chk if x["verdict"] is None),
             pct(sum(1 for x in chk if x["verdict"] in ("missing", "wrong")), len(chk)), uc[4]), ""]
    rows = []
    ej1 = N._jsonl(N.out_dir("sample") / "edit_judge.jsonl")
    ej3 = N._jsonl(N3.out_dir("sample") / "edit_judge.jsonl")
    fj = N.f_judgments("sample")
    for g in GROUPS:
        if (rdir(g) / "queries.jsonl").exists():
            ej = N._jsonl(base() / g / "edit_judge.jsonl") if (base() / g / "edit_judge.jsonl").exists() else []
            rows.append((GLAB[g], rdir(g), ej, g, [(rdir(g) / "llm_attempts.jsonl", "QCOVER_REFINE")], [(rdir(g) / "attempts.jsonl", "QCOVER_JUDGE")],
                         [(base() / g / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]))
    rows += [("原 (F)（焦点段落）", N.f_rdir("sample"), [r for r in ej1 if r["group"] == "F"] + [r for r in fj if r["kind"] == "hit"], "F", [], [], []),
             ("N1（焦点段落）", N.rdir("sample"), ej1, "N1", [], [], []), ("N3（全部出处段落）", N3.rdir("sample"), ej3, "N3", [], [], [])]
    L += ["## 2. refine", "",
          "| 组 | 批数 | 调用（缓存） | 输入 / 输出 token | refine $ | old_fact $ | 编辑判定 $ | 提出的改动 | 新增边 | 关系替换 / 合并 | 证据不符率 | 编辑精度（50 条，edit-v1-nq） | dev 命中 / 命中且正确（56） | 命中 / 新增边 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    tot_calls = ug[0] + uc[0]
    for lab, rd, ej, gname, p1, p2, p3 in rows:
        st = N.refine_stats(rd)
        u1, u2, u3 = usage(p1), usage(p2), usage(p3)
        tot_calls += u1[0] + u2[0] + u3[0] if p1 else 0
        v = N.verdicts([r for r in ej if r["group"] == gname and r["kind"] in ("sample", "sample_nq")])
        h = N.hits([r for r in ej if r["group"] == gname])
        L.append("| %s | %d | %s | %.2fM / %.2fM | %s | %s | %s | %d | %d | %d / %d | %s | %s | %d / %d | %s |" % (
            lab, st["batches"], "%d（%d）" % (u1[0], u1[1]) if p1 else "—", st["prompt_tokens"] / 1e6, st["completion_tokens"] / 1e6,
            "%.4f" % u1[4] if p1 else "—", "%.4f" % u2[4] if p2 else "—", "%.4f" % u3[4] if p3 else "—", st["proposed"], st["added"],
            st["relation"].get("replace", 0), st["relation"].get("merge", 0), pct(st["status"].get("bad_evidence", 0), st["proposed"]),
            pct(v["correct"], v["n"]), h["facts_hit"], h["facts_hit_correct"], "%.4f" % (h["facts_hit_correct"] / st["added"]) if st["added"] else "—"))
    cats = [lab for lab, _k in MT.QREL] + ["其他"]
    rel = {lab: MT.added_relations(rd) for lab, rd, *_r in rows}
    L += ["", "## 3. 新增边的关系类型（同配平报告第 4 节）", "", "| 类别 | %s |" % " | ".join(rel), "|---|%s" % ("---|" * len(rel))]
    for c in cats:
        L.append("| %s | %s |" % (c, " | ".join(pct(rel[k][c], sum(rel[k].values())) for k in rel)))
    L += ["", "## 4. 调用与费用", "",
          "本轮调用总数（出题 + 判定 + refine + old_fact + 编辑判定）：%d；费用 $%.4f（出题 $%.4f、缺陷题判定 $%.4f、其余见第 2 节）。" % (
              tot_calls, ug[4] + uc[4] + sum(usage(p1)[4] + usage(p2)[4] + usage(p3)[4] for _l, _rd, _ej, _g, p1, p2, p3 in rows if p1), ug[4], uc[4]), ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "sample.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def _dist(a):
    a = np.asarray(a, dtype=float)
    return "最小 %d，中位数 %.0f，均值 %.1f，最大 %d" % (a.min(), np.median(a), a.mean(), a.max()) if len(a) else "—"


def run():
    import subprocess
    me = str(REPO / "experiments" / "defect_q.py")
    sample()
    subprocess.run([sys.executable, me, "gen"], check=True)
    subprocess.run([sys.executable, me, "check"], check=True)
    procs = [subprocess.Popen([sys.executable, me, "refine", g]) for g in GROUPS]
    if any(p.wait() for p in procs):
        raise SystemExit("a refine failed")
    for g in GROUPS:
        if N.has_402(rdir(g)) or N.has_402(base() / g):
            raise SystemExit("a 402 (no balance) in %s" % g)
        subprocess.run([sys.executable, me, "judge", g], check=True)
    report()


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    f = dict(sample=build_sample, estimate=estimate, gen=stage_gen, check=stage_check, report=report, run=run).get(cmd)
    if f:
        f()
    elif cmd == "refine":
        stage_refine(sys.argv[2])
    elif cmd == "judge":
        stage_judge(sys.argv[2])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
