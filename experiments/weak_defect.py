"""Weak refiner x question density, on batch_refine's 100 sample regions (2wiki). Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/weak_defect.py point      # 0. offline: dev facts a question points at
    PYTHONPATH=src:third_party:experiments python experiments/weak_defect.py groups     # offline: every entity of each sample group
    PYTHONPATH=src:third_party:experiments python experiments/weak_defect.py estimate   # offline: cost
    PYTHONPATH=src:third_party:experiments python experiments/weak_defect.py run        # dense questions, check, 6 refine groups, judges, report

0. Pointing: a dev missing fact (s, r, o) is pointed at by a question when the question's answer matches o and the
   question mentions s, with chain_check_v2's name rule (normalised names equal; or the shorter's words are consecutive
   words of the longer, the shorter having at least 2 words or at least half the longer's; or both parse to the same
   date). Mentioning: a run of s's words of that size stands consecutively in the question.
1. Dense defect questions (DeepSeek V4.1 Flash, defect-gen-dense-v1): one call a region, input as (F)-defect's (the
   region's triples, every region passage of the defect sample, its groups), each group given with all its entities
   (batch_full's b = 5 groups of the B* region; the sample's anchors mapped to them); every missing / wrong fact of every
   entity, one question each, no cap a group; a group with no defect: one plain question marked "none". 30 random defect
   questions judged (defect-check-v1, seed 2026).
2. Refine, refiner x questions: Qwen/Qwen3.5-9B (thinking off) and google/gemma-3-4b-it, as query_value's round (DeepInfra,
   16 workers, a batch failing after 3 timeouts in all, output limit 8192); questions none (batch-v2-nq), the (F)-defect
   ones or the dense ones (batch-v2-direct). Batches = the 100 regions; passages and triples as (F)-defect's; edit limit
   the original (F) batch's, max(10, 3n), for every group. old_fact, edit precision (edit-v1-nq on 50 random changes) and
   the dev hits (edit-v1) judged by DeepSeek V4.1 Flash. DeepSeek's N1-full and (F)-defect (defect_q) beside, not rerun.
No benchmark information reaches generation or refine. reports/weak_defect/sample.md.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))
import batch_nq as N  # noqa: E402
import defect_q as DQ  # noqa: E402
import query_value as QV  # noqa: E402

OUT = REPO / "runs" / "weak_defect"
REP = config.reports_dir() / "weak_defect"
SEED = config.seed()
GEN, CHECK = "defect-gen-dense-v1", DQ.CHECK
MAX_CHECK = 30
GEN_MAX_TOKENS = 16384
LIMIT_USD = 1.0
QSETS = {"nq": "batch-v2-nq", "fd": "batch-v2-direct", "dense": "batch-v2-direct"}
QLAB = {"nq": "无题（N1-全文）", "fd": "现有缺陷题", "dense": "密集缺陷题"}
REFINERS = ("qwen", "gemma")
WORKERS = 16


# ---------------------------------------------------------------- 0. pointing (offline)
def _words(s):
    import chain_check as C
    return C.norm(s).split()


def name_match(a, b):
    """chain_check_v2's name rule between two names."""
    import chain_check_v2 as CV
    x, y = _words(a), _words(b)
    if not x or not y:
        return False
    if x == y:
        return True
    short, long_ = (x, y) if len(x) <= len(y) else (y, x)
    if (len(short) >= 2 or len(short) / len(long_) >= 0.5) and CV.contains(short, long_):
        return True
    da, db = CV.parse_date(a), CV.parse_date(b)
    return bool(da) and da == db


def mentions(question, name):
    """A run of the name's words (at least 2 words, or at least half its words) stands consecutively in the question."""
    import chain_check_v2 as CV
    s, q = _words(name), _words(question)
    if not s or not q:
        return False
    for n in range(len(s), 0, -1):
        if n >= 2 or n / len(s) >= 0.5:
            if any(CV.contains(s[i:i + n], q) for i in range(len(s) - n + 1)):
                return True
    return False


def pointed(qs, facts):
    """{fact qid: [question qids pointing at it]} (answer ~ object, question mentions subject)."""
    out = {}
    for f in facts:
        s, _r, o = f["gap"]["missing_fact"]
        for q in qs:
            if name_match(q.get("answer") or "", o) and mentions(q.get("question") or "", s):
                out.setdefault(f["qid"], []).append(q["qid"])
    return out


def fact_regions():
    import batch_refine as BR
    fr = BR._ctx()["sample"]["fact_reg"]
    return {q: int(r) for r, qs in fr.items() for q in qs}


def point_stats(qs, facts=None):
    """Counts: facts pointed at by any question; by a question of the fact's region; by a defect question; with the
    fact's relation keyword in the question too (chain_check_v2.rel_ok)."""
    import chain_check_v2 as CV
    facts = facts if facts is not None else N.dev_facts("sample")
    by = {q["qid"]: q for q in qs}
    p = pointed(qs, facts)
    reg = fact_regions()
    fs = {f["qid"]: f for f in facts}
    same = {f for f, qq in p.items() if any(int(by[q]["region"]) == reg.get(f) for q in qq)}
    defect = {f for f, qq in p.items() if any(by[q].get("defect") in ("missing", "wrong") for q in qq)}
    rel = {f for f, qq in p.items() if any(CV.rel_ok(fs[f]["gap"]["missing_fact"][1], by[q]["question"]) for q in qq)}
    return dict(facts=len(facts), questions=len(qs), pointed=len(p), same_region=len(same), by_defect_question=len(defect),
                with_relation_keyword=len(rel), pointing_questions=len({q for qq in p.values() for q in qq}), which=p)


def point():
    out = dict(fd=point_stats([q for qq in DQ.gen_rows().values() for q in qq]))
    if (OUT / "dense" / "questions.jsonl").exists():
        out["dense"] = point_stats(dense_list())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "point.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {a: b for a, b in v.items() if a != "which"} for k, v in out.items()}, indent=1, ensure_ascii=False))
    return out


# ---------------------------------------------------------------- groups with every entity (offline)
def map_groups(anchors, groups):
    """The sample's anchors -> their groups' entities: the group whose anchor it is, else the one holding it, else the
    anchor alone. -> ([members per anchor], Counter of how)."""
    how = Counter()
    out = []
    for a in anchors:
        g = next((g for g in groups if g["anchor"] == a), None)
        if g is not None:
            how["anchor"] += 1
        else:
            g = next((g for g in groups if a in g["members"]), None)
            how["member" if g is not None else "alone"] += 1
        mem = list(g["members"]) if g is not None else [a]
        out.append([a] + [m for m in mem if m != a])
    return out, how


def build_groups(s=None, path=None):
    """batch_full.groups_and_anchors over the sample regions (s: another region set), with every group's entities."""
    import batch_full as BF
    import two_level as M
    from qcover import hubs
    from qcover.io import datasets
    from qcover.io.graph import components, internal_weight
    from qcover.partition.cert import hybrid_partition
    s = s or DQ.sample()
    path = path or OUT / "groups.json"
    S = BF.setup()
    G = S["G"]
    g, h = G["g"], G["h"]
    A, names = g.A, g.names
    Nh = hubs.build_N(g, datasets.load_store(BF.DATASET))[0]
    hc = np.minimum(h, BF.B_GROUP)
    out, how = {}, Counter()
    for rid in s["regions"]:
        gs = []
        for comp in sorted(components(A, S["regs"][rid].astype(np.int32)), key=lambda c: int(min(c))):
            comp = np.sort(np.asarray(comp, dtype=np.int64))
            hy = hybrid_partition(A, comp.astype(np.int32), BF.B_GROUP, hc, tree_solver="dp")
            for grp in hy["regions"]:
                grp = np.sort(np.asarray(grp, dtype=np.int64))
                if internal_weight(A, grp) + float(hc[grp].sum()) <= 0:
                    continue
                anc, _t = M.group_anchor(A, grp, h, Nh)
                gs.append(dict(anchor=None if anc is None else names[int(anc)], members=[names[int(i)] for i in grp]))
        mem, hw = map_groups(s["reg"][str(rid)]["anchors"], gs)
        how.update(hw)
        out[str(rid)] = mem
    res = dict(groups=out, how=dict(how), sizes=[len(m) for v in out.values() for m in v])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(how=res["how"], groups=len(res["sizes"]), entities=sum(res["sizes"]), max=max(res["sizes"])), indent=1))
    return res


def groups():
    p = OUT / "groups.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else build_groups()


# ---------------------------------------------------------------- 1. dense questions
def parse_group(raw):
    """defect-gen-dense-v1's reply -> (status, [dict(question, answer, passages, defect)]): every defect question;
    without one, the first plain question (marked none)."""
    import json_repair
    try:
        d = json_repair.loads(raw or "")
    except Exception:  # noqa: BLE001
        return "parse_error", []
    if isinstance(d, list):
        d = {"questions": d}
    if not isinstance(d, dict) or not isinstance(d.get("questions"), list):
        return "parse_error", []
    qs = []
    for q in d["questions"]:
        if isinstance(q, dict) and str(q.get("question") or "").strip():
            dt = str(q.get("defect") or "").strip().lower()
            qs.append(dict(question=str(q["question"]).strip(), answer=str(q.get("answer") or "").strip(),
                           passages=[str(p).strip().strip("[]") for p in (q.get("passages") or [])], defect=dt if dt in DQ.DEFECTS else "none"))
    defects = [q for q in qs if q["defect"] != "none"]
    return "ok", defects or [dict(q, defect="none") for q in qs[:1]]


def group_edges(edges, members, graph):
    """The region's edges with a group entity as subject or object."""
    names = set(members)
    return [e for e in edges if graph.nodes[e[0]].get("id") in names or graph.nodes[e[1]].get("id") in names]


def gen_messages(x, members, text, graph):
    from qcover.generate.prompts import load_prompt
    from qcover.refine import batch as BB
    edges = [tuple(e) for e in x["edges"]]
    lines, _t, plines = BB.render(graph, edges, [(t, text[t]) for t in x["passages"]])
    import re
    glines = [re.sub(r"^\[T\d+\]\s*", "", ln) for ln in BB.render(graph, group_edges(edges, members, graph), [])[0]]   # no ids of their own
    p = load_prompt(GEN)
    return [{"role": "system", "content": p["system"]},
            {"role": "user", "content": p["user"].format(TRIPLES="\n".join(lines) or "(none)", PASSAGES="\n\n".join(plines), ANCHOR=members[0],
                                                         ENTITIES="\n".join("- " + m for m in members), GROUP_TRIPLES="\n".join(glines) or "(none)")}]


def gen_jobs(s=None, gm=None):
    """[(region, group index)] in region order."""
    s, gm = s or DQ.sample(), gm or groups()["groups"]
    return [(r, k) for r in s["regions"] for k in range(len(gm[str(r)]))]


def stage_gen(s=None, gm=None, out=None):
    """One call a group (s / gm / out: another region set, its groups and output directory)."""
    import text_grounded_generate as TG
    import two_level as M
    from qcover.generate.llm import chat_request
    out = out or OUT / "dense"
    p = out / "questions.jsonl"
    if p.exists():
        return
    s, gm, text, graph = s or DQ.sample(), gm or groups()["groups"], DQ.text_dict(), DQ.kg()
    client, model, extra, att = TG.judge_client(out / "gen")

    def one(job):
        r, k = job
        x, mem = s["reg"][str(r)], gm[str(r)][k]
        res = client.complete(chat_request(model, gen_messages(x, mem, text, graph), 0.0, GEN_MAX_TOKENS, extra_body=extra or None),
                              {"phase": GEN, "key": "dense-r%d-g%d" % (r, k)}, parse=lambda raw: ("ok", raw, None))
        st, rows = parse_group(res.get("text")) if res["status"] == "ok" else (res["status"], [])
        pid = {"P%d" % (j + 1): t for j, t in enumerate(x["passages"])}
        out = [dict(region=r, group=k, qid="dd-r%d-g%d-%d" % (r, k, j), anchor=mem[0], question=q["question"], answer=q["answer"],
                    passages=[pid[v] for v in q["passages"] if v in pid], defect=q["defect"]) for j, q in enumerate(rows)]
        return dict(region=r, group=k, status=st, questions=len(out), finish_reason=res.get("finish_reason"),
                    kind=out[0]["defect"] if out and all(q["defect"] == "none" for q in out) else
                    ("missing" if any(q["defect"] == "missing" for q in out) else "wrong") if out else "no_output"), out
    res = M.A._pool(one, gen_jobs(s, gm), workers=16)
    att.close()
    p.parent.mkdir(parents=True, exist_ok=True)
    M.TF._write_jsonl(out / "gen_groups.jsonl", [a for a, _b in res])
    M.TF._write_jsonl(p, [q for _a, b in res for q in b])


def mention_share(qs, gm=None):
    """(questions, questions naming an entity of their own group) (mentions())."""
    gm = gm or groups()["groups"]
    n = sum(1 for q in qs if any(mentions(q["question"], m) for m in gm[str(q["region"])][q["group"]]))
    return len(qs), n


def dense_list():
    p = OUT / "dense" / "questions.jsonl"
    return N._jsonl(p) if p.exists() else []


def dense_rows():
    out = {}
    for r in dense_list():
        out.setdefault(str(r["region"]), []).append(r)
    return out


def stage_check():
    """MAX_CHECK random dense defect questions (seed 2026), defect-check-v1 (as defect_q)."""
    import json_repair
    import text_grounded_generate as TG
    import two_level as M
    from qcover.generate.llm import chat_request
    from qcover.generate.prompts import load_prompt
    from qcover.refine import batch as BB
    p = OUT / "dense" / "check.jsonl"
    if p.exists():
        return
    s, graph = DQ.sample(), DQ.kg()
    qs = [q for q in dense_list() if q["defect"] in ("missing", "wrong")]
    pick = [qs[k] for k in sorted(np.random.default_rng(SEED).choice(len(qs), size=min(MAX_CHECK, len(qs)), replace=False).tolist())] if qs else []
    client, model, extra, att = TG.judge_client(OUT / "dense" / "check")
    tmpl = load_prompt(CHECK)

    def one(q):
        lines, _t, _p = BB.render(graph, [tuple(e) for e in s["reg"][str(q["region"])]["edges"]], [])
        msgs = [{"role": "system", "content": tmpl["system"]},
                {"role": "user", "content": tmpl["user"].format(TRIPLES="\n".join(lines) or "(none)", QUESTION=q["question"], ANSWER=q["answer"])}]
        res = client.complete(chat_request(model, msgs, 0.0, 256, extra_body=extra or None), {"phase": CHECK, "key": q["qid"]}, parse=lambda raw: ("ok", raw, None))
        try:
            v = str((json_repair.loads(res.get("text") or "") or {}).get("verdict", "")).strip().lower()
        except Exception:  # noqa: BLE001
            v = ""
        return dict(qid=q["qid"], defect=q["defect"], verdict=v if v in ("gives", "missing", "wrong") else None)
    rows = M.A._pool(one, pick, workers=8)
    att.close()
    M.TF._write_jsonl(p, rows)


# ---------------------------------------------------------------- 2. refine groups
def items(qset, s=None, text=None):
    s, text = s or DQ.sample(), text or DQ.text_dict()
    gq = {} if qset == "nq" else DQ.gen_rows() if qset == "fd" else dense_rows()
    out = []
    for r in s["regions"]:
        x = s["reg"][str(r)]
        qq = gq.get(str(r), [])
        out.append(dict(key="%s-r%d" % (qset, r), qids=[q["qid"] for q in qq], questions=[q["question"] for q in qq],
                        edges=[tuple(e) for e in x["edges"]], passages=[(t, text[t]) for t in x["passages"]], max_edits=x["max_edits"],
                        meta=dict(region=r)))
    return out


def rdir(key, qset):
    return OUT / QV.tag(key) / "runs" / qset


def jdir(key, qset):
    return OUT / QV.tag(key) / qset


def gname(key, qset):
    return "%s/%s" % (QV.tag(key), qset)


def refine(key, qset):
    """One (refiner, questions) group from its own copy of the original KG (query_value.refine's settings)."""
    import two_level as M
    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient
    from qcover.refine import batch as BB
    from qcover.refine import runner as RR
    from qcover.refine import single_edge as SEB
    from qcover.refine.llm import openai_transport, refine_endpoint
    from qcover.retrievers.encoders import cached_sentence_encoder
    rd = rdir(key, qset)
    if (rd / "summary.json").exists():
        return rd
    rd.mkdir(parents=True, exist_ok=True)
    version = QSETS[qset]
    is_wrong = N.relation_judge_nq(rd) if qset == "nq" else M.relation_judge(rd)
    RR.build_deeprefine = lambda data, enc, llm, settings: SEB.build(data, enc, llm, settings, is_wrong, insert_only=True)
    _m, base_url, api_key, _x = refine_endpoint("QCOVER_REFINE")
    model, extra, _price = QV.WEAKS[key]
    prior = {}
    for a in N._jsonl(rd / "llm_attempts.jsonl") if (rd / "llm_attempts.jsonl").exists() else []:
        if a.get("status") == "timeout":
            prior[a["key"]] = prior.get(a["key"], 0) + 1
    att = open(rd / "llm_attempts.jsonl", "a", encoding="utf-8")
    transport, cache = None if config.env("QCOVER_OFFLINE") else openai_transport(base_url, api_key), CallCache()
    client = QV.capped(prior, lambda t: LLMClient(t, cache, att), transport)
    run = BB.BatchRun(qset, items(qset), client, model, extra, version=version, root=rd.parent,
                      settings=RR.refine_settings(checkpoint_every=50), workers=WORKERS, max_tokens=QV.MAX_TOKENS)
    run.start(cached_sentence_encoder(), None, dataset="2wiki", run_info=dict(group=qset, version=version, refine_model=model,
                                                                             max_tokens=QV.MAX_TOKENS, workers=WORKERS, max_timeouts=QV.MAX_TIMEOUTS))
    run.refine_all()
    run.finish(export=False)
    att.close()
    if hasattr(is_wrong, "close"):
        is_wrong.close()
    return rd


def judge(key, qset):
    """edit-v1-nq on 50 random changes (seed 2026); the dev hits with edit-v1 (batch_nq's rule)."""
    rd, g = rdir(key, qset), gname(key, qset)
    ch = N.changes("sample", rd=rd, its=items(qset))
    todo = [(dict(key="%s|%d|%s" % (g, i, "|".join(ch[i][1])), kind="sample", group=g, qid=None, change=ch[i][2],
                  edit="Insert the fact: (%s, %s, %s)" % ch[i][1], question="", passages=ch[i][4]), N.JUDGE_NQ) for i in N.sample_pick(len(ch))]
    todo += [(it, "edit-v1") for it in N.hit_items(g, ch, N.dev_facts("sample"), DQ.text_dict())]
    return N.stage_judge("sample", out=jdir(key, qset), todo=todo)


# ---------------------------------------------------------------- measures
def realized(rd):
    """(questions, questions with an accepted edit that changed the KG)."""
    n, done = 0, set()
    for r in N._jsonl(rd / "queries.jsonl"):
        n += len(r["batch_qids"])
        for e in r.get("edits") or []:
            if e.get("status") == "ok" and e.get("effective") and e.get("qid"):
                done.add(e["qid"])
    return n, len(done)


def limit_hit(rd, s=None):
    """Batches whose proposed edits reached the region's edit limit."""
    s = s or DQ.sample()
    return sum(1 for r in N._jsonl(rd / "queries.jsonl") if len(r.get("edits") or []) >= s["reg"][str(r["meta"]["region"])]["max_edits"])


def measure(rd, ej, group):
    st = N.refine_stats(rd)
    nb, parse, call = QV.failures(rd)
    v = N.verdicts([r for r in ej if r["group"] == group and r["kind"] in ("sample", "sample_nq")])
    h = N.hits([r for r in ej if r["group"] == group])
    nq, nr = realized(rd)
    return dict(batches=nb, parse=parse, call=call, empty=len(QV.empty_batches(rd)), proposed=st["proposed"], added=st["added"],
                bad=st["status"].get("bad_evidence", 0), relation=st["relation"], v=v, hit=h["facts_hit"], hit_ok=h["facts_hit_correct"],
                questions=nq, realized=nr, truncated=st["truncated"], at_limit=limit_hit(rd))


def costs(key, qset):
    import batch_full as BF
    rd = rdir(key, qset)
    return dict(refine=QV.weak_cost(rd / "llm_attempts.jsonl", key), relation_judge=BF.cost_of([(rd / "attempts.jsonl", "QCOVER_JUDGE")]),
                edit_judge=BF.cost_of([(jdir(key, qset) / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]))


def gen_cost():
    import batch_full as BF
    return dict(gen=BF.cost_of([(OUT / "dense" / "gen" / "attempts.jsonl", "QCOVER_JUDGE")]),
                check=BF.cost_of([(OUT / "dense" / "check" / "attempts.jsonl", "QCOVER_JUDGE")]))


def spent():
    return sum(gen_cost().values()) + sum(sum(costs(k, q).values()) for k in REFINERS for q in QSETS)


# ---------------------------------------------------------------- estimate (offline)
def estimate():
    """Dense generation: prompts rendered (characters / 3.5), output DENSE_X x (F)-defect's generation output. Refine:
    rendered prompts at the weak model's list prices, output as query_value's v2 runs of that model (direct: (F) v2;
    none: N1 v2), dense x DENSE_X on the question part; old_fact and edit judges as defect_q's Fd / N1f spent."""
    import batch_full as BF
    import text_grounded_generate as TG
    from qcover.refine import batch as BB
    DENSE_X = 3.0
    s, gm, text, graph = DQ.sample(), groups()["groups"], DQ.text_dict(), DQ.kg()
    jin, jout = TG._price("QCOVER_JUDGE")
    jobs = gen_jobs(s, gm)
    gin = sum(len(m["content"]) for r, k in jobs for m in gen_messages(s["reg"][str(r)], gm[str(r)][k], text, graph)) / 3.5
    fd_out = sum((a.get("usage") or {}).get("completion_tokens") or 0 for a in N._jsonl(DQ.base() / "Fd" / "gen" / "attempts.jsonl"))
    out = dict(dense_gen=dict(calls=len(jobs), input_tokens=gin, output_tokens=fd_out * DENSE_X,
                              cost=(gin * jin + fd_out * DENSE_X * jout) / 1e6), check=MAX_CHECK * 0.0003)
    fdq = DQ.gen_rows()
    for key in REFINERS:
        pin, pout = QV.WEAKS[key][2]
        for q in QSETS:
            chars = 0
            for it in items("fd" if q == "dense" else q, s, text):
                if q == "dense":
                    it["questions"] = it["questions"] * int(DENSE_X)
                    it["qids"] = it["qids"] * int(DENSE_X)
                chars += sum(len(m["content"]) for m in BB.messages(QSETS[q], *BB.render(graph, it["edges"], it["passages"])[::2], it["questions"], it["max_edits"]))
            ref = QV.rdir("N1v2" if q == "nq" else "Fv2", key)
            tout = sum((a.get("usage") or {}).get("completion_tokens") or 0 for a in N._jsonl(ref / "llm_attempts.jsonl"))
            tout *= DENSE_X if q == "dense" else 1.0
            rj = BF.cost_of([(DQ.rdir("N1f" if q == "nq" else "Fd") / "attempts.jsonl", "QCOVER_JUDGE")])
            ej = BF.cost_of([(DQ.base() / ("N1f" if q == "nq" else "Fd") / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")])
            out["%s/%s" % (key, q)] = dict(input_tokens=chars / 3.5, output_tokens=tout, refine=(chars / 3.5 * pin + tout * pout) / 1e6,
                                           relation_judge=rj, edit_judge=ej)
    out["total"] = out["dense_gen"]["cost"] + out["check"] + sum(v["refine"] + v["relation_judge"] + v["edit_judge"]
                                                                 for k, v in out.items() if "/" in k)
    out["fd_questions"] = sum(len(v) for v in fdq.values())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "estimate.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- run (guarded)
def guard():
    """Spending of this round (kept across restarts in spent.txt); past LIMIT_USD: STOPPED and exit."""
    x = spent()
    (OUT / "spent.txt").write_text("%.4f\n" % x, encoding="utf-8")
    if x > LIMIT_USD:
        (OUT / "STOPPED").write_text("spent $%.4f > $%.2f\n" % (x, LIMIT_USD), encoding="utf-8")
        raise SystemExit("spent $%.4f > $%.2f, stopped" % (x, LIMIT_USD))


def _sub(*args):
    subprocess.run([sys.executable, str(REPO / "experiments" / "weak_defect.py")] + list(args), check=True)


def chain(key):
    """One refiner's three groups in turn, each refine and judge in its own process."""
    for q in QSETS:
        guard()
        _sub("refine", key, q)
        if N.has_402(rdir(key, q)):
            raise SystemExit("a 402 (no balance) in %s/%s" % (key, q))
        guard()
        _sub("judge", key, q)
    guard()


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    groups()
    guard()
    _sub("gen")
    guard()
    _sub("check")
    guard()
    point()
    procs = [subprocess.Popen([sys.executable, str(REPO / "experiments" / "weak_defect.py"), "chain", k]) for k in REFINERS]
    rc = [p.wait() for p in procs]
    report()
    if any(rc):
        raise SystemExit("a chain failed: %s" % dict(zip(REFINERS, rc)))


# ---------------------------------------------------------------- report
def _dist(a):
    a = np.asarray(a, dtype=float)
    return "最小 %d，中位数 %.0f，均值 %.2f，最大 %d" % (a.min(), np.median(a), a.mean(), a.max()) if len(a) else "—"


def report():
    import batch_full as BF
    pct = lambda a, b: "%d / %d（%.1f%%）" % (a, b, 100 * a / b) if b else "—"  # noqa: E731
    s, gm = DQ.sample(), groups()
    pt = json.loads((OUT / "point.json").read_text(encoding="utf-8")) if (OUT / "point.json").exists() else {}
    dq = dense_list()
    gg = N._jsonl(OUT / "dense" / "gen_groups.jsonl") if (OUT / "dense" / "gen_groups.jsonl").exists() else []
    chk = N._jsonl(OUT / "dense" / "check.jsonl") if (OUT / "dense" / "check.jsonl").exists() else []
    ug = DQ.usage([(OUT / "dense" / "gen" / "attempts.jsonl", "QCOVER_JUDGE")])
    uc = DQ.usage([(OUT / "dense" / "check" / "attempts.jsonl", "QCOVER_JUDGE")])
    fdq = [q for qq in DQ.gen_rows().values() for q in qq]
    fd_gen = DQ.usage([(DQ.base() / "Fd" / "gen" / "attempts.jsonl", "QCOVER_JUDGE")])
    per = Counter((q["region"], q["group"]) for q in dq)
    counts = [per.get((r, k), 0) for r, k in gen_jobs(s, gm["groups"])]
    hist = Counter("0" if c == 0 else "1" if c == 1 else "2" if c == 2 else "3" if c == 3 else "4–5" if c <= 5 else "6–10" if c <= 10 else ">10"
                   for c in counts)
    kinds = Counter(g["kind"] for g in gg)
    L = ["# 弱 refiner × 题目密度：样本（2wiki，100 个样本区域）", "",
         "代码：`experiments/weak_defect.py`；结果在 `runs/weak_defect/`（git 忽略）。只列数字，不作结论。出题与 refine 都不使用任何 bench 信息；"
         "出题与判定（old_fact、编辑精度、dev 命中）用 DeepSeek V4.1 Flash；全部调用走缓存；种子 %d。" % SEED, "",
         "段落（所有组相同）：与 (F)-缺陷 样本相同（区域原有的 (F) 焦点段落 + 按标题实体分到该区域的段落，1500 词上限）；三元组 = 区域三元组；"
         "每批改动上限 = 原 (F) 该批的上限 max(10, 3n)（所有组相同）。", "",
         "## 0. 题目指向 dev 缺失事实（离线）", "",
         "规则：题目答案与缺失事实的宾语按断链检查 v2 的名字规则匹配（规范化后相同；或较短者的词是较长者中连续的词，且较短者至少 2 个词或至少占较长者一半；"
         "或两者解析为同一日期），且题目提到事实的主语（主语中连续的若干词出现在题目中，词数至少 2 或至少占主语一半）。", "",
         "| 题目 | 题数 | 被至少一道题指向的事实（共 %d） | 其中指向题在事实所在区域 | 其中由缺陷题指向 | 其中题目还含该事实关系的关键词 | 起指向作用的题 |" %
         len(N.dev_facts("sample")), "|---|---|---|---|---|---|---|"]
    for k, lab in (("fd", "(F)-缺陷 样本"), ("dense", "密集缺陷题")):
        if k in pt:
            x = pt[k]
            L.append("| %s | %d | %d | %d | %d | %d | %d |" % (lab, x["questions"], x["pointed"], x["same_region"], x["by_defect_question"],
                                                         x["with_relation_keyword"], x["pointing_questions"]))
    if "fd" in pt and "dense" in pt:
        a, b = set(pt["fd"]["which"]), set(pt["dense"]["which"])
        L += ["", "两者指向的事实：共同 %d，只有 (F)-缺陷 %d，只有密集 %d。" % (len(a & b), len(a - b), len(b - a))]
    nf, mf = mention_share(fdq, gm["groups"])
    nd, md = mention_share(dq, gm["groups"]) if dq else (0, 0)
    L += ["", "## 1. 密集缺陷题（DeepSeek，按小组）", "",
          "每个小组一次调用（defect-gen-dense-v1）：输入 = 区域全部三元组 + 区域全部段落（同 (F)-缺陷），并单列本小组的锚点、全部实体和本小组三元组"
          "（主语或宾语是本小组实体的区域三元组）；只针对本小组，逐个实体对照段落与三元组找出全部缺失或错误事实，每个缺陷一题，不设题数上限；"
          "找不到缺陷才出一道普通覆盖题并标「无缺陷」。输出上限 %d token。" % GEN_MAX_TOKENS,
          "小组 = 样本区域内 (b) 题的锚点（同 (F)-缺陷，共 %d 个）；小组实体取 batch_full 在该 B* 区域上的 b = 5 小组：锚点即该小组锚点的 %d 个，"
          "锚点在另一小组成员里的 %d 个，找不到的 %d 个（只用锚点本身）；每小组实体数：%s。" % (
              len(gm["sizes"]), gm["how"].get("anchor", 0), gm["how"].get("member", 0), gm["how"].get("alone", 0), _dist(gm["sizes"])), "",
          "调用 %d 次（应等于小组数 %d；缓存 %d），token %d / %d，费用 $%.4f；回复解析失败 %d、调用失败 %d、输出截断 %d。" % (
              ug[0], len(counts), ug[1], ug[2], ug[3], ug[4], sum(1 for g in gg if g["status"] == "parse_error"),
              sum(1 for g in gg if g["status"] not in ("ok", "parse_error")), sum(1 for g in gg if g.get("finish_reason") == "length")),
          "题目 %d 道（缺失 %d、错误 %d、无缺陷 %d）；小组：有缺失题 %d、只有错误题 %d、无缺陷 %d、没有输出 %d。" % (
              len(dq), sum(1 for q in dq if q["defect"] == "missing"), sum(1 for q in dq if q["defect"] == "wrong"), sum(1 for q in dq if q["defect"] == "none"),
              kinds["missing"], kinds["wrong"], kinds["none"], kinds["no_output"]),
          "每小组题数：%s；分布：%s。" % (_dist(counts), "，".join("%s 题 %d 组" % (b, hist[b]) for b in ("0", "1", "2", "3", "4–5", "6–10", ">10") if hist[b])),
          "随机 %d 道缺陷题（种子 %d）用 defect-check-v1 判定区域三元组能否给出答案：给不出 %d、给错 %d、能给出 %d、无判定 %d；「确实给不出或给错」%s；费用 $%.4f。" % (
              len(chk), SEED, sum(1 for x in chk if x["verdict"] == "missing"), sum(1 for x in chk if x["verdict"] == "wrong"),
              sum(1 for x in chk if x["verdict"] == "gives"), sum(1 for x in chk if x["verdict"] is None),
              pct(sum(1 for x in chk if x["verdict"] in ("missing", "wrong")), len(chk)), uc[4]),
          "题目中提到本小组实体的比例（规则同第 0 节的「提到」）：密集 %s；(F)-缺陷 样本 %s。" % (pct(md, nd), pct(mf, nf)),
          "对照：(F)-缺陷 样本出题 %d 次调用（每区域一次），token %d / %d，费用 $%.4f，%d 道题。" % (fd_gen[0], fd_gen[2], fd_gen[3], fd_gen[4], len(fdq)), ""]
    # refine table
    rows = []
    for g, lab in (("N1f", "N1-全文（batch-v1-nq）"), ("Fd", "(F)-缺陷（batch-v1-direct）")):
        rd = DQ.rdir(g)
        ej = N._jsonl(DQ.base() / g / "edit_judge.jsonl")
        c = dict(gen=fd_gen[4] if g == "Fd" else 0.0, refine=DQ.usage([(rd / "llm_attempts.jsonl", "QCOVER_REFINE")])[4],
                 relation_judge=BF.cost_of([(rd / "attempts.jsonl", "QCOVER_JUDGE")]), edit_judge=BF.cost_of([(DQ.base() / g / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]))
        rows.append(("DeepSeek V4.1 Flash", "nq" if g == "N1f" else "fd", lab + "（已有）", measure(rd, ej, g), c))
    for key in REFINERS:
        for q in QSETS:
            rd = rdir(key, q)
            if not (rd / "queries.jsonl").exists():
                continue
            ej = N._jsonl(jdir(key, q) / "edit_judge.jsonl") if (jdir(key, q) / "edit_judge.jsonl").exists() else []
            c = dict(costs(key, q), gen=gen_cost()["gen"] if q == "dense" else fd_gen[4] if q == "fd" else 0.0)
            rows.append((QV.weak_model(key), q, "%s（%s）" % (QLAB[q], QSETS[q]), measure(rd, ej, gname(key, q)), c))
    L += ["## 2. refine 组", "",
          "弱 refiner：%s（关闭思考）、%s；设置同 query_value 那一轮（DeepInfra，并发 %d，一批累计超时 %d 次记失败批，输出上限 %d，HTTP 超时 %s 秒）。"
          "关系修正的 old_fact 判定：带题的组用 edit-v1（带该改动的题），无题组用 edit-v1-nq。编辑精度：全部改动中随机 %d 条（种子 %d），%s。"
          "dev 命中：改动两端与缺失事实两端互相包含，且 edit-v1（以事实句为题）判为正确（batch_nq 的规则）。题目被落实 = 至少有一条带该题编号、被接受且改变了 KG 的改动。"
          "DeepSeek 两行为已有结果（defect_q 样本），用的是 v1 prompt，未重跑。" % (
              QV.weak_model("qwen"), QV.weak_model("gemma"), WORKERS, QV.MAX_TIMEOUTS, QV.MAX_TOKENS, config.env("QCOVER_HTTP_TIMEOUT", "120"),
              N.EDIT_SAMPLE, N.SEED, N.JUDGE_NQ), "",
          "| refiner | 题目 | 批数 | 解析失败率 | 失败批 | 空改动批 | 改动达上限的批 | 提出的改动 | 新增边 | 关系替换 / 合并 | 证据不符率 | 编辑精度 | "
          "dev 命中 / 命中且正确（%d） | 命中 / 新增边 | 题目被落实 | 出题 $ | refine $ | old_fact $ | 编辑判定 $ |" % len(N.dev_facts("sample")),
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for model, _q, lab, m, c in rows:
        L.append("| %s | %s | %d | %s | %d | %d | %d | %d | %d | %d / %d | %s | %s | %d / %d | %s | %s | %.4f | %.4f | %.4f | %.4f |" % (
            model, lab, m["batches"], pct(m["parse"], m["batches"]), m["call"], m["empty"], m["at_limit"], m["proposed"], m["added"],
            m["relation"].get("replace", 0), m["relation"].get("merge", 0), pct(m["bad"], m["proposed"]), pct(m["v"]["correct"], m["v"]["n"]),
            m["hit"], m["hit_ok"], "%.4f" % (m["hit_ok"] / m["added"]) if m["added"] else "—", pct(m["realized"], m["questions"]) if m["questions"] else "—",
            c["gen"], c["refine"], c["relation_judge"], c["edit_judge"]))
    L += ["", "出题 $：带题组所用题目的出题费用（同一批题在 Qwen、gemma 两行各列一次，只花一次）；DeepSeek (F)-缺陷 一行同理。", "",
          "## 3. 汇总（格内：dev 命中且正确 / 编辑精度）", "", "| refiner | %s |" % " | ".join(QLAB[q] for q in QSETS), "|---|---|---|---|"]
    cell = {(model, q): m for model, q, _l, m, _c in rows}
    for model in ["DeepSeek V4.1 Flash"] + [QV.weak_model(k) for k in REFINERS]:
        L.append("| %s | %s |" % (model, " | ".join(
            "%d / %s" % (cell[(model, q)]["hit_ok"], "%.1f%%" % (100 * cell[(model, q)]["v"]["correct"] / cell[(model, q)]["v"]["n"]) if cell[(model, q)]["v"]["n"] else "—")
            if (model, q) in cell else "未跑" for q in QSETS)))
    this = sum(gen_cost().values()) + sum(sum(costs(k, q).values()) for k in REFINERS for q in QSETS)
    L += ["", "DeepSeek 行用 v1 prompt（batch-v1-nq / batch-v1-direct），弱 refiner 行用 v2（batch-v2-nq / batch-v2-direct）。", "",
          "## 4. 费用（本轮）", "",
          "出题 $%.4f（%d 次调用）、缺陷题判定 $%.4f；弱 refiner refine $%.4f；old_fact $%.4f；编辑判定 $%.4f；合计 $%.4f（守卫上限 $%.2f）。" % (
              gen_cost()["gen"], ug[0], gen_cost()["check"], sum(costs(k, q)["refine"] for k in REFINERS for q in QSETS),
              sum(costs(k, q)["relation_judge"] for k in REFINERS for q in QSETS), sum(costs(k, q)["edit_judge"] for k in REFINERS for q in QSETS),
              this, LIMIT_USD), ""]
    for key in REFINERS:
        if (OUT / "STOPPED").exists():
            L += ["**停止**：%s" % (OUT / "STOPPED").read_text(encoding="utf-8").strip(), ""]
            break
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "sample.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    f = dict(point=point, groups=build_groups, estimate=estimate, gen=stage_gen, check=stage_check, report=report, run=run).get(cmd)
    if f:
        f()
    elif cmd == "refine":
        refine(sys.argv[2], sys.argv[3])
    elif cmd == "judge":
        judge(sys.argv[2], sys.argv[3])
    elif cmd == "chain":
        chain(sys.argv[2])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
