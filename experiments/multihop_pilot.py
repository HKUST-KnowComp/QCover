"""Multi-hop pilot (2wiki; a diagnosis, not a method's result). Numbers only.

    PYTHONPATH=src:third_party python experiments/multihop_pilot.py sample     # offline: regions, passages, pairs (runs/multihop_pilot)
    PYTHONPATH=src:third_party python experiments/multihop_pilot.py estimate   # offline: cost of the four groups
    PYTHONPATH=src:third_party python experiments/multihop_pilot.py run        # generation, check, refine A-D, judges, report

Sample: the regions of chain_check_v2's missing-bridge-edge questions (relation-aware) whose needed passages, assigned by
title entity, all lie in one region. The regions are picked by benchmark question (diagnosis only); question generation
and refine see no benchmark information. A region's passages: N1's passages of the region (its batch's focus passages)
then the passages assigned to it by title entity (corpus order); no 6-passage limit, the 1500-word limit kept (a passage
that does not fit is left out, counted). Triples: the region's (N1's); edit limit: N1's batch's, max(10, 3n) (10 for a
region without an N1 batch). Model DeepSeek V4.1 Flash (refine and judges, as N1); every call through the cache.
A: batch-v1-nq on those inputs. B: batch-v1-nq-chain (one sentence on the facts linking passages). C: the region's
passage pairs (title entities joined by a KG edge, or a passage naming the other's title entity), one question per pair
that needs both (multihop-gen-v1; at most MAX_Q a region, a random MAX_Q pairs past that, seed 2026), shown to the refiner
(batch-v1-nq-mh: check each question, insert what the passages state); MAX_CHECK of them judged (multihop-check-v1)
for needing both passages. D: N3's planned 2wiki batches holding a needed passage, batch-v1-nq (N3's cached calls replay).
Each group from its own copy of the original KG, cumulative, in its order. Measures: the questions complete (chain_check_v2
rules) on the group's refined KG, by missing hop (no edge / an edge with another relation); the other missing-bridge-edge
questions touching the regions; calls, tokens, cost, edits, new edges, bad evidence, edit precision (edit-v1-nq on 50).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import batch_n3 as N3  # noqa: E402
import batch_nq as N  # noqa: E402
import chain_check as C  # noqa: E402
import chain_check_v2 as CV  # noqa: E402

OUT = REPO / "runs" / "multihop_pilot"
REP = config.reports_dir() / "multihop_pilot"
SEED = config.seed()
GROUPS = {"A": "batch-v1-nq", "B": "batch-v1-nq-chain", "C": "batch-v1-nq-mh", "D": "batch-v1-nq"}
GLAB = {"A": "A N1-全文", "B": "B A + 链条提示", "C": "C A + 多跳题", "D": "D N3 对照"}
MAX_Q = 30                                    # max(10, 3 n), n = ceil(9540 / 1007) = 10
MAX_WORDS = 1500
MAX_CHECK = 20
GEN, CHECK = "multihop-gen-v1", "multihop-check-v1"
HOP = {"no_edge": "完全无边", "other_relation": "有边但关系不对", "mixed": "两种都有"}


# ---------------------------------------------------------------- sample (offline)
def cap(tids, text, max_words=MAX_WORDS):
    """Passages in order while they fit max_words (a passage that does not fit is left out) -> (kept, left out)."""
    kept, out, w = [], [], 0
    for t in tids:
        n = len(text[t].split())
        if w + n <= max_words:
            kept.append(t)
            w += n
        else:
            out.append(t)
    return kept, out


def mentions(text_p, title_q):
    """Does passage text name a title (normalised words, consecutive; the title at least 3 characters)?"""
    tq = C.norm(title_q)
    return len(tq) >= 3 and CV.contains(tq.split(), C.norm(text_p).split())


def pairs_for(pids, text, titles, tnode, adj):
    """[(p, q, reason)] for p before q: title entities joined by an edge ('edge'), or one passage naming the other's
    title entity ('mention')."""
    out = []
    for i, p in enumerate(pids):
        for q in pids[i + 1:]:
            a, b = tnode.get(p), tnode.get(q)
            if a is not None and b is not None and a != b and b in adj.get(a, ()):
                out.append((p, q, "edge"))
            elif mentions(text[p], titles[q]) or mentions(text[q], titles[p]):
                out.append((p, q, "mention"))
    return out


def hop_kind(st):
    """The missing hop(s) of a question on the original KG: no edge at all / an edge with another relation / both."""
    ks = {"other_relation" if x["other_relation"] else "no_edge" for x in st if x["status"] != "exists"}
    return "mixed" if len(ks) > 1 else ks.pop() if ks else None


def build_sample():
    from qcover.generate import text_grounded as T
    from qcover.io import data as qdata
    from qcover.refine import batch as BB
    qs = C.bench()
    data = qdata.load_retrieval_data("2wiki", verify=False)
    text, el = data["text_dict"], data["edge_list"]
    idx = CV.Index2(data["KG"])
    res = {q["_id"]: CV.classify2(q, idx) for q in qs}
    R = CV.region_ctx()
    tr = CV.title_regions(R, text, idx)
    by_title = C.title_ids(text)
    need = {q["_id"]: list(dict.fromkeys(by_title.get(str(t).strip().lower()) for t, _n in q["supporting_facts"])) for q in qs}
    mb = [q["_id"] for q in qs if res[q["_id"]][0] == "missing_bridge_edge"]
    sel = [i for i in mb if all(t is not None and isinstance(tr.get(t), int) for t in need[i]) and len({tr[t] for t in need[i]}) == 1]
    regions = sorted({tr[need[i][0]] for i in sel})
    rs = set(regions)
    others = [i for i in mb if i not in sel and any(t is not None and tr.get(t) in rs for t in need[i])]
    n1 = {it["meta"]["region"]: it for it in R["items"]}
    titles = {t: T.title(x) for t, x in text.items()}
    tnode = {}
    for t in text:
        nodes = sorted(idx.exact.get(C.norm(titles[t]), []), key=lambda n: idx.kg.nodes[n].get("file_id") != t)
        if nodes:
            tnode[t] = nodes[0]
    order = {t: k for k, t in enumerate(text)}
    rng = np.random.default_rng(SEED)
    reg = {}
    for r in regions:
        own = [t for t, _x in n1[r]["passages"]] if r in n1 else []
        assigned = sorted((t for t, v in tr.items() if v == r and t not in own), key=order.__getitem__)
        cand = own + assigned
        kept, left = cap(cand, text)
        pr = pairs_for(kept, text, titles, tnode, idx.adj)
        if len(pr) > MAX_Q:
            pr = [pr[k] for k in sorted(rng.choice(len(pr), size=MAX_Q, replace=False).tolist())]
        reg[str(r)] = dict(passages=kept, left_out=left, n1_passages=len(own), assigned=len(assigned), words=sum(len(text[t].split()) for t in cand),
                           edges=[list(el[e]) for e in R["S"]["tri"].get(r, [])], max_edits=BB.max_edits_for(len(n1[r]["qids"])) if r in n1 else 10,
                           pairs=[list(p) for p in pr], n1_key=n1[r]["key"] if r in n1 else None)
    hop = {i: hop_kind(res[i][1]) for i in sel + others}
    s = dict(sel=sel, others=others, regions=regions, need={i: need[i] for i in sel + others}, hop=hop, reg=reg,
             d_needed=sorted({t for i in sel for t in need[i]}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    return s


def sample():
    p = OUT / "sample.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else build_sample()


def text_dict():
    from qcover.io import data as qdata
    return qdata.load_retrieval_data("2wiki", verify=False)["text_dict"]


# ---------------------------------------------------------------- items
def gen_questions():
    p = OUT / "C" / "questions.jsonl"
    out = {}
    for r in N._jsonl(p) if p.exists() else []:
        out.setdefault(str(r["region"]), []).append(r)
    return out


def items(group, s=None, text=None):
    s, text = s or sample(), text or text_dict()
    if group == "D":
        want = set(s["d_needed"])
        return [dict(it, key="D" + it["key"][2:]) for it in N3.items("2wiki") if want & {t for t, _x in it["passages"]}]
    gq = gen_questions() if group == "C" else {}
    out = []
    for r in s["regions"]:
        x = s["reg"][str(r)]
        qq = gq.get(str(r), [])
        out.append(dict(key="%s-r%d" % (group, r), qids=[q["qid"] for q in qq], questions=[q["question"] for q in qq], edges=[tuple(e) for e in x["edges"]],
                        passages=[(t, text[t]) for t in x["passages"]], max_edits=x["max_edits"], meta=dict(region=r)))
    return out


def rdir(group):
    return OUT / group / "runs" / group


# ---------------------------------------------------------------- C: questions, check
def parse_json(key):
    def parse(raw):
        import json_repair
        try:
            d = json_repair.loads(raw or "")
        except Exception as exc:  # noqa: BLE001
            return "parse_error", None, str(exc)
        return ("ok", d, None) if isinstance(d, dict) and key in d else ("parse_error", None, "no %s" % key)
    return parse


def stage_gen():
    """One call a region with pairs: one question per pair that needs both passages; questions.jsonl."""
    import text_grounded_generate as TG
    import two_level as M
    from qcover.generate.llm import chat_request
    from qcover.generate.prompts import load_prompt
    from qcover.refine import batch as BB
    p = OUT / "C" / "questions.jsonl"
    if p.exists():
        return
    s, text = sample(), text_dict()
    import batch_refine as BR
    kg = BR._ctx()["data"]["KG"]
    client, model, extra, att = TG.judge_client(OUT / "C" / "gen")
    tmpl = load_prompt(GEN)

    def one(r):
        x = s["reg"][str(r)]
        if not x["pairs"]:
            return []
        lines, _t, plines = BB.render(kg, [tuple(e) for e in x["edges"]], [(t, text[t]) for t in x["passages"]])
        pid = {t: "P%d" % (k + 1) for k, t in enumerate(x["passages"])}
        back = {v: k for k, v in pid.items()}
        pairs = "\n".join("(%s, %s)" % (pid[a], pid[b]) for a, b, _w in x["pairs"])
        msgs = [{"role": "system", "content": tmpl["system"]},
                {"role": "user", "content": tmpl["user"].format(PASSAGES="\n\n".join(plines), TRIPLES="\n".join(lines) or "(none)", PAIRS=pairs,
                                                                MAX_QUESTIONS=min(MAX_Q, len(x["pairs"])))}]
        res = client.complete(chat_request(model, msgs, 0.0, 8192, extra_body=extra or None), {"phase": GEN, "key": "gen-r%d" % r}, parse=parse_json("questions"))
        out = []
        for k, q in enumerate(((res.get("parsed") or {}).get("questions") or [])[:MAX_Q]):
            if not isinstance(q, dict) or not str(q.get("question") or "").strip():
                continue
            ps = [back.get(str(v).strip().strip("[]")) for v in (q.get("passages") or [])]
            pr = [back.get(str(v).strip().strip("[]")) for v in (q.get("pair") or [])]
            out.append(dict(region=r, qid="mh-r%d-%d" % (r, k), question=str(q["question"]).strip(), answer=str(q.get("answer") or ""),
                            passages=[t for t in ps if t], pair=[t for t in pr if t]))
        return out
    rows = [q for qq in M.A._pool(one, s["regions"], workers=16) for q in qq]
    att.close()
    p.parent.mkdir(parents=True, exist_ok=True)
    M.TF._write_jsonl(p, rows)


def stage_check():
    """MAX_CHECK random generated questions (seed 2026), with two passages: answerable from either alone?"""
    import text_grounded_generate as TG
    import two_level as M
    from qcover.generate.llm import chat_request
    from qcover.generate.prompts import load_prompt
    p = OUT / "C" / "check.jsonl"
    if p.exists():
        return
    text = text_dict()
    qs = [q for qq in gen_questions().values() for q in qq if len(q["pair"] or q["passages"]) >= 2]
    pick = [qs[k] for k in sorted(np.random.default_rng(SEED).choice(len(qs), size=min(MAX_CHECK, len(qs)), replace=False).tolist())] if qs else []
    client, model, extra, att = TG.judge_client(OUT / "C" / "check")
    tmpl = load_prompt(CHECK)

    def one(q):
        a, b = (q["pair"] or q["passages"])[:2]
        msgs = [{"role": "system", "content": tmpl["system"]},
                {"role": "user", "content": tmpl["user"].format(QUESTION=q["question"], ANSWER=q["answer"], PASSAGE_A=text[a], PASSAGE_B=text[b])}]
        res = client.complete(chat_request(model, msgs, 0.0, 512, extra_body=extra or None), {"phase": CHECK, "key": q["qid"]}, parse=parse_json("a_alone"))
        d = res.get("parsed") or {}
        yes = lambda v: v is True or str(v).strip().lower() in ("true", "yes")  # noqa: E731
        return dict(qid=q["qid"], a_alone=yes(d.get("a_alone")) if d else None, b_alone=yes(d.get("b_alone")) if d else None,
                    needs_both=(not yes(d.get("a_alone")) and not yes(d.get("b_alone"))) if d else None)
    rows = M.A._pool(one, pick, workers=8)
    att.close()
    M.TF._write_jsonl(p, rows)


# ---------------------------------------------------------------- refine, judge
def stage_refine(group):
    return N.stage_refine("2wiki", its=items(group), name=group, rd=rdir(group), version=GROUPS[group], export=False)


def stage_judge(group):
    its = items(group)
    ch = N.changes("2wiki", rd=rdir(group), its=its)
    todo = [(dict(key="%s|%d|%s" % (group, i, "|".join(ch[i][1])), kind="sample", group=group, qid=None, change=ch[i][2],
                  edit="Insert the fact: (%s, %s, %s)" % ch[i][1], question="", passages=ch[i][4]), N.JUDGE_NQ) for i in N.sample_pick(len(ch))]
    return N.stage_judge("2wiki", out=OUT / group, todo=todo)


# ---------------------------------------------------------------- estimate (offline)
def estimate():
    """Inputs rendered (characters / 3.5); outputs and old_fact judge scaled from N1's 2wiki run by the summed edit limit;
    generation output 60 tokens a question; D without its cached calls (an upper bound)."""
    import batch_full as BF
    import batch_refine as BR
    import text_grounded_generate as TG
    from qcover.refine import batch as BB
    s, text = sample(), text_dict()
    kg = BR._ctx()["data"]["KG"]
    rin, rout = TG._price("QCOVER_REFINE")
    jin, jout = TG._price("QCOVER_JUDGE")
    recs = N._jsonl(N.rdir("2wiki") / "queries.jsonl")
    lim1 = sum(BB.max_edits_for(len(r["batch_qids"])) for r in recs)
    out1 = sum(r["completion_tokens"] for r in recs) / lim1
    rel1 = BF.cost_of([(N.rdir("2wiki") / "attempts.jsonl", "QCOVER_JUDGE")]) / lim1
    out = {}
    for g in GROUPS:
        its = items(g, s, text)
        if g == "C":
            for it in its:                                             # questions not generated yet: a placeholder each pair
                n = min(MAX_Q, len(s["reg"][str(it["meta"]["region"])]["pairs"]))
                it["questions"], it["qids"] = ["x" * 120] * n, ["q"] * n
        chars = sum(len(m["content"]) for it in its for m in BB.messages(GROUPS[g], *BB.render(kg, it["edges"], it["passages"])[::2], it["questions"],
                                                                           it["max_edits"]))
        lim = sum(it["max_edits"] for it in its)
        out[g] = dict(batches=len(its), input_tokens=chars / 3.5, output_tokens=out1 * lim, refine=(chars / 3.5 * rin + out1 * lim * rout) / 1e6,
                      relation_judge=rel1 * lim, edit_judge=0.008)
    gin = sum(len(text[t]) for r in s["regions"] for t in s["reg"][str(r)]["passages"] if s["reg"][str(r)]["pairs"]) / 3.5 * 1.3
    nq = sum(min(MAX_Q, len(s["reg"][str(r)]["pairs"])) for r in s["regions"])
    out["C_gen"] = dict(calls=sum(1 for r in s["regions"] if s["reg"][str(r)]["pairs"]), questions=nq, cost=(gin * jin + nq * 60 * jout) / 1e6 + MAX_CHECK * 0.0002)
    out["total"] = sum(v.get("refine", 0) + v.get("relation_judge", 0) + v.get("edit_judge", 0) + v.get("cost", 0) for v in out.values() if isinstance(v, dict))
    out["sample"] = dict(questions=len(s["sel"]), others=len(s["others"]), regions=len(s["regions"]),
                         over_words=sum(1 for r in s["regions"] if s["reg"][str(r)]["left_out"]),
                         left_out=sum(len(s["reg"][str(r)]["left_out"]) for r in s["regions"]))
    (OUT / "estimate.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- report
def fixed(group, ids):
    """{qid: class} of the questions on the group's refined KG (chain_check_v2, relation-aware)."""
    p = rdir(group) / "kg_after" / "kg.pkl"
    ix = CV.Index2(pickle.load(open(p, "rb")))
    byid = {q["_id"]: q for q in C.bench()}
    return {i: CV.classify2(byid[i], ix)[0] for i in ids}


def accuracy(ds, rts, ids):
    """Per retriever: share right among the questions with a result."""
    out = []
    for k in range(len(rts)):
        v = [ds[i][k] for i in ids if ds[i][k] is not None]
        out.append(sum(1 for x in v if x) / len(v) if v else None)
    return out


def usage(parts):
    import fix_report as FRP
    return FRP.usage([p for p in parts if p[0].exists()])


def report():
    s, text = sample(), text_dict()
    byid = {q["_id"]: q for q in C.bench()}
    sel, others = s["sel"], s["others"]
    pct = C.pct
    L = ["# 多跳题小样本（2wiki）", "",
         "代码：`experiments/multihop_pilot.py`；结果在 `runs/multihop_pilot/`（git 忽略）。只列数字，不作结论。", "",
         "**区域是按 bench 题挑的，本样本只用于诊断，不是最终方法的结果；出题、refine 都不使用任何 bench 信息。**", "",
         "## 样本", "",
         "断链检查 v2（关系对得上才算）中，所需段落按标题实体分配后全在同一区域的断链-缺桥边题 %d 道，所在区域 %d 个。"
         "每个区域的段落 = 该区域原有的 N1 段落，再加按标题实体分到该区域的段落（语料顺序）；取消 6 段上限，保留 1500 词上限（放不下的段落跳过）。" % (len(sel), len(s["regions"])),
         "超过 1500 词的区域 %d 个，被跳过的段落共 %d 个；区域段落数：%s。三元组、改动规则、证据检查、old_fact 判定（edit-v1-nq）、每批改动上限都与 N1 相同"
         "（没有 N1 批的区域上限 10）；模型 DeepSeek V4.1 Flash，全部调用走缓存。" % (
             sum(1 for r in s["regions"] if s["reg"][str(r)]["left_out"]), sum(len(s["reg"][str(r)]["left_out"]) for r in s["regions"]),
             CV.dist([len(s["reg"][str(r)]["passages"]) for r in s["regions"]])), "",
         "这些区域上其余断链-缺桥边题（所需段落不全在同一区域、至少一段分到这些区域）：%d 道。" % len(others), "",
         "四组：A = N1 prompt（batch-v1-nq）+ 上述段落；B = A + 链条提示（batch-v1-nq-chain，见文末）；C = A + 每区域按段落对生成的多跳题（multihop-gen-v1 出题，"
         "batch-v1-nq-mh 逐题检查）；D = N3 2wiki 全量批次计划中含任一所需段落的批次（batch-v1-nq，按 N3 的顺序从原始 KG 累计）。", ""]
    hops = Counter(s["hop"][i] for i in sel)
    res = {g: fixed(g, sel + others) for g in GROUPS if (rdir(g) / "kg_after" / "kg.pkl").exists()}
    L += ["## 1. 修好（变为「完整」，v2 规则）", "", "| 组 | %d 题 | %s | 其余 %d 题 |" % (len(sel), " | ".join("%s（%d）" % (HOP[h], hops[h]) for h in HOP if hops[h]), len(others)),
          "|---|---|%s---|" % ("---|" * sum(1 for h in HOP if hops[h]))]
    for g in res:
        r = res[g]
        L.append("| %s | %s | %s | %s |" % (GLAB[g], pct(sum(1 for i in sel if r[i] == "complete"), len(sel)),
                                           " | ".join(pct(sum(1 for i in sel if s["hop"][i] == h and r[i] == "complete"), hops[h]) for h in HOP if hops[h]),
                                           pct(sum(1 for i in others if r[i] == "complete"), len(others))))
    L += ["", "## 2. 调用、费用、改动", "", "| 组 | 批数 | 调用 | 输入 / 输出 token | refine $ | old_fact 判定 $ | 编辑判定 $ | 提出的改动 | 新增边 | 证据不符率 | 编辑精度（50 条，edit-v1-nq） |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    tot = 0.0
    for g in res:
        rd = rdir(g)
        st = N.refine_stats(rd)
        u1, u2, u3 = usage([(rd / "llm_attempts.jsonl", "QCOVER_REFINE")]), usage([(rd / "attempts.jsonl", "QCOVER_JUDGE")]), \
            usage([(OUT / g / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")])
        v = N.verdicts([r for r in N._jsonl(OUT / g / "edit_judge.jsonl") if r["kind"] == "sample"]) if (OUT / g / "edit_judge.jsonl").exists() else dict(n=0)
        tot += u1[4] + u2[4] + u3[4]
        L.append("| %s | %d | %d（缓存 %d） | %.2fM / %.2fM | %.4f | %.4f | %.4f | %d | %d | %s | %s |" % (
            GLAB[g], st["batches"], u1[0], u1[1], st["prompt_tokens"] / 1e6, st["completion_tokens"] / 1e6, u1[4], u2[4], u3[4], st["proposed"], st["added"],
            pct(st["status"].get("bad_evidence", 0), st["proposed"]), "%d / %d" % (v["correct"], v["n"]) if v["n"] else "—"))
    gq = [q for qq in gen_questions().values() for q in qq]
    ug, uc = usage([(OUT / "C" / "gen" / "attempts.jsonl", "QCOVER_JUDGE")]), usage([(OUT / "C" / "check" / "attempts.jsonl", "QCOVER_JUDGE")])
    chk = N._jsonl(OUT / "C" / "check.jsonl") if (OUT / "C" / "check.jsonl").exists() else []
    tot += ug[4] + uc[4]
    npairs = sum(len(s["reg"][str(r)]["pairs"]) for r in s["regions"])
    why = Counter(w for r in s["regions"] for _a, _b, w in s["reg"][str(r)]["pairs"])
    L += ["", "C 组出题：段落对 %d 个（KG 边 %d、正文提到对方标题实体 %d；每区域最多 %d 对，超出的按种子 %d 随机取），出题调用 %d 次（缓存 %d），"
          "token %d / %d，费用 $%.4f，得到 %d 题。抽 %d 题（种子 %d）用 multihop-check-v1 判定：确实需要两段 %s（A 段单独可答 %d、B 段单独可答 %d），费用 $%.4f。" % (
              npairs, why["edge"], why["mention"], MAX_Q, SEED, ug[0], ug[1], ug[2], ug[3], ug[4], len(gq), len(chk), SEED,
              pct(sum(1 for x in chk if x["needs_both"]), len(chk)), sum(1 for x in chk if x["a_alone"]), sum(1 for x in chk if x["b_alone"]), uc[4]), "",
          "合计费用 $%.4f。" % tot, ""]
    # appendix 4
    ds, rts = C.downstream(C.bench())
    v2 = _v2_classes()
    comp, mbe = [i for i, c in v2.items() if c == "complete"], [i for i, c in v2.items() if c == "missing_bridge_edge"]
    a1, a2 = accuracy(ds, rts, comp), accuracy(ds, rts, mbe)
    L += ["## 附 1. 原始 KG 下按检索器的正确率（topN 10，读者修正 + equiv-v1；v2 关系感知）", "",
          "| 检索器 | 完整（%d 题） | 断链-缺桥边（%d 题） | 差 |" % (len(comp), len(mbe)), "|---|---|---|---|"]
    for rt, x, y in zip(rts, a1, a2):
        L.append("| %s | %.1f%% | %.1f%% | %+.1f |" % (rt, 100 * x, 100 * y, 100 * (x - y)))
    from qcover.generate.prompts import load_prompt
    L += ["", "## 附 2. prompt", "", "B 组在 batch-v1-nq 的 user 末尾加的话：", "", "```", load_prompt("batch-v1-nq-chain")["user"].split("Also check:")[1].strip(), "```", "",
          "C 组 refine 的 user（batch-v1-nq-mh）与出题（multihop-gen-v1）、两段判定（multihop-check-v1）见 `resources/prompts/`。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "2wiki.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "examples.md").write_text("\n".join(examples(s, res, byid, text)) + "\n", encoding="utf-8")
    print("\n".join(L))


def _v2_classes():
    p = OUT / "v2_classes.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    from qcover.io import data as qdata
    idx = CV.Index2(qdata.load_retrieval_data("2wiki", verify=False)["KG"])
    out = {q["_id"]: CV.classify2(q, idx)[0] for q in C.bench()}
    p.write_text(json.dumps(out), encoding="utf-8")
    return out


def relevant_edits(group, its, q, st):
    """The group's ok edits whose subject / object match an end of a missing hop (normalised containment)."""
    ends = [C.norm(x) for ev, e in zip(q["evidences"], st) if e["status"] != "exists" for x in (ev[0], ev[2])]
    fit = lambda a: any(a and e and (a in e or e in a) for e in ends)  # noqa: E731
    out = []
    for r in N._jsonl(rdir(group) / "queries.jsonl"):
        for e in r["edits"]:
            if e["status"] == "ok" and e.get("triple") and (fit(C.norm(e["triple"][0])) and fit(C.norm(e["triple"][2]))):
                out.append("%s: %s (%s)" % (r["qid"], e["op"], ", ".join(e["triple"])))
    return out


def examples(s, res, byid, text):
    from qcover.io import data as qdata
    idx = CV.Index2(qdata.load_retrieval_data("2wiki", verify=False)["KG"])
    rng = np.random.default_rng(SEED)
    E = ["# 多跳题小样本：每组随机 5 道修好 / 5 道没修好（种子 %d）" % SEED, "", "缺的那一跳按原始 KG（v2 关系感知）；相关改动 = 该组通过检查的改动中，两端与缺的那一跳的两端相符（规范化后互相包含）的。", ""]
    for g, r in res.items():
        its = {it["key"]: it for it in items(g, s, text)}
        E += ["## %s" % GLAB[g], ""]
        for lab, want in (("修好", True), ("没修好", False)):
            ids = [i for i in s["sel"] if (r[i] == "complete") == want]
            pick = [ids[k] for k in sorted(rng.choice(len(ids), size=min(5, len(ids)), replace=False).tolist())] if ids else []
            E += ["### %s（%d 题）" % (lab, len(ids)), ""]
            for i in pick:
                q = byid[i]
                st = CV.classify2(q, idx)[1]
                E += ["- **%s**（%s）%s" % (i, q["type"], q["question"])]
                for ev, e in zip(q["evidences"], st):
                    if e["status"] != "exists":
                        E.append("  - 缺：(%s)（%s）" % (", ".join(ev), "有边但关系不对" if e["other_relation"] else "完全无边"))
                tids = s["need"][i]
                keys = [k for k, it in its.items() if set(tids) & {t for t, _x in it["passages"]}]
                E.append("  - 批次中的相关段落：%s" % "；".join("%s（%s）" % (k, "、".join(text[t].split(":")[0] for t in tids if t in {u for u, _x in its[k]["passages"]}))
                                                   for k in keys[:3]) or "—")
                rel = relevant_edits(g, its, q, st)
                E.append("  - 相关改动：%s" % ("；".join(rel[:4]) or "无"))
            E.append("")
    return E


def run():
    import subprocess
    me = str(REPO / "experiments" / "multihop_pilot.py")
    sample()
    subprocess.run([sys.executable, me, "gen"], check=True)
    subprocess.run([sys.executable, me, "check"], check=True)
    procs = [subprocess.Popen([sys.executable, me, "refine", g]) for g in GROUPS]
    if any(p.wait() for p in procs):
        raise SystemExit("a refine failed")
    for g in GROUPS:
        if N.has_402(rdir(g)):
            raise SystemExit("a 402 (no balance) in %s" % rdir(g))
        subprocess.run([sys.executable, me, "judge", g], check=True)
    report()


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    f = dict(sample=build_sample, estimate=estimate, gen=stage_gen, check=stage_check, report=report, run=run).get(cmd)
    if f:
        f()
    elif cmd == "refine":
        stage_refine(arg)
    elif cmd == "judge":
        stage_judge(arg)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
