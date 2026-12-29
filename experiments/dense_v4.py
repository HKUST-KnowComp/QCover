"""V4-dense: defect-gen-dense-v2 questions on every b = 5 group with triples (no (F) question gate), deduplicated,
refined with batch-v3-direct and V3-dense's write rules. 2wiki (two edit limits) and HotpotQA (V4-cap1 only). Numbers only.

    PYTHONPATH=src:third_party:experiments python experiments/dense_v4.py prepare    # offline: groups, passages (sample.json)
    PYTHONPATH=src:third_party:experiments python experiments/dense_v4.py estimate   # offline: cost and time (round 1, 2wiki)
    PYTHONPATH=src:third_party:experiments python experiments/dense_v4.py round-start  # opens round 2's guard (both datasets)
    DQ_SETTING=hotpotqa ... dense_v4.py estimate2  # offline: round 2 (V4-cap1's 2wiki evaluation, HotpotQA end to end)
    PYTHONPATH=src:third_party:experiments python experiments/dense_v4.py run        # every stage below, guarded
    PYTHONPATH=src:third_party:experiments python experiments/dense_v4.py report     # offline: reports/dense_v4/<dataset>.md

The dataset is DQ_SETTING (2wiki by default; hotpotqa: runs/dense_v4/hotpotqa, batch_full under hotpot_full.patch through
defect_q, its own B* regions, hub threshold and (F) questions; everything else the same code).

Groups: every b = 5 group with triples of batch_full's B* regions (batch_full.groups_and_anchors' partition: CERT inside each
connected component of a region, hub charge capped at b), its anchor by two_level.group_anchor (k = 1, r = 0, hubs and
literals excluded); a group without an allowed anchor is skipped. V3-dense had only the groups whose anchor got a passing
(F) single-v3 question ("old" groups); the others are "new".
Passages per region by (F)-defect's rule: the anchors' focus passages first, in group order (an old group: its (F)
question's focus passage; a new group: batch_full's rule, two_level.v3_generator: the passage titled by the anchor, else the
first of the anchor's region context), then the passages assigned to the region by title entity (corpus order); 1500-word
cap. Triples: the region's.
Generation: defect-gen-dense-v2 (defect-gen-dense-v1 plus one instruction), DeepSeek V4.1 Flash (QCOVER_JUDGE), one call a
group, 16384 output tokens, 16 workers (weak_defect.stage_gen). Then within a group the repeated questions are dropped (the
same text, case ignored; the first kept). defect-check-v1 on 30 random defect questions of the old groups and 30 of the new
ones (seed 2026).
Refine, two groups that differ only in the edit limit (n = the batch's deduplicated questions): V4d (V4-cap1)
min(120, max(30, n)) and V4d3 (V4-cap3) min(120, max(30, 3n)). Each: action_v2's stages (batch-v3-direct, V2m's write
rules: synonym -> noop, replace checked by old_fact, another relation merged; 8 workers, output 8192; batches = regions in
order, from its own copy of the original KG; the deduplicated question texts only); rebuild + alignment check; edit-v1-nq
on 50 random accepted changes.
Evaluation, one job at a time (48 workers, no backoff): V4-cap1 every job of the dataset (batch_nq.eval_jobs: 2wiki
dev / test / ext, HotpotQA bench / ext; topN 10 the five retrievers, topN 20 SimpleGraph / ToG), V4-cap3 ext@10 only; a
failed reader call ("[]") is asked again, up to 3 rounds (retrieval_budget.strip_failed); what still fails is left out of
the statistics (pooled.drop_failed); reader correction (topN 10, 20) + equiv-v1 (topN 10). The guard stops the run when
the money passes the limit: round 2 (round2.json, opened by round-start) counts both datasets from its start against
ROUND_LIMIT; without it, the money from the run's first start against LIMIT_USD. A restarted run waits for a shared
stage's process still running (running_stage) instead of starting it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

os.environ.setdefault("DQ_SETTING", "2wiki")       # defect_q / weak_full / action_v2: the full setting of the dataset
DS = os.environ["DQ_SETTING"]
if DS not in ("2wiki", "hotpotqa", "locomo", "musique", "hotpotqa_rx", "2wiki_rx", "musique_rx", "locomo_rx"):                # locomo / musique: driven by locomo_full.py / musique_full.py (its own sample, paths, guard)
    raise SystemExit("dense_v4: DQ_SETTING is 2wiki, hotpotqa, locomo, musique, hotpotqa_rx or 2wiki_rx, not %r" % DS)

from qcover import config  # noqa: E402

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))

ROOT = REPO / "runs" / "dense_v4"
REP = config.reports_dir() / "dense_v4"
DATASETS = ("2wiki", "hotpotqa")


def out_of(ds):
    return ROOT if ds == "2wiki" else ROOT / ds


def groups_of(ds):
    """2wiki: two groups with the same questions, passages, batches, write rules, only the edit limit differs; HotpotQA:
    V4-cap1 only."""
    return ("V4d", "V4d3") if ds == "2wiki" else ("V4d",)


OUT = out_of(DS)
GROUPS = groups_of(DS)
FULL = "V4d"                                        # evaluated on every job; the other groups on ext@10 only
ROUND = ROOT / "round2.json"                        # round 2's guard: both datasets' money from its start
ROUND_LIMIT = 20.0
CAP = {"V4d": 1, "V4d3": 3}                         # min(120, max(30, CAP x n)), n = the batch's deduplicated questions
GLAB = {"V4d": "V4-cap1", "V4d3": "V4-cap3"}
GEN = "defect-gen-dense-v2"
SEED = config.seed()
LIMIT_USD = 12.0
RUN_MAX_USD = 10.0                                  # an estimate at most this: run without asking
CHECK_N = 30
DEFECT = ("missing", "wrong")
STAGES = ("prepare", "gen", "dedup", "check")       # shared by the groups
GSTAGES = ("refine", "rebuild", "judge")            # per group


def _jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


# ---------------------------------------------------------------- groups and passages (offline)
def focus_passage(ctx, rid, anchor):
    """batch_full's focus passage of an anchor (two_level.v3_generator): the passage titled by it, else the first of its
    region context (batch_full.gen_context)."""
    tid = ctx["by_title"].get(anchor.strip().lower())
    if tid is None:
        _e, passages, _l = ctx["region_ctx"](rid, [anchor])
        tid = passages[0][0] if passages else None
    return tid


def region_groups(A_, names, h, hc, Nh, verts, b):
    """batch_full.groups_and_anchors for one region: [(group key, anchor index or None, member indices)] of the groups with
    triples, components on their own."""
    import two_level as M
    from qcover.io.graph import components, internal_weight
    from qcover.partition.cert import hybrid_partition
    out, k = [], 0
    for comp in sorted(components(A_, verts.astype(np.int32)), key=lambda c: int(min(c))):
        comp = np.sort(np.asarray(comp, dtype=np.int64))
        hy = hybrid_partition(A_, comp.astype(np.int32), b, hc, tree_solver="dp")
        for grp in hy["regions"]:
            grp = np.sort(np.asarray(grp, dtype=np.int64))
            if internal_weight(A_, grp) + float(hc[grp].sum()) <= 0:
                continue
            anc, _t = M.group_anchor(A_, grp, h, Nh)
            out.append(("g%d" % k, None if anc is None else int(anc), [int(i) for i in grp]))
            k += 1
    return out


def make_group(key, anchor, members, old, fp):
    return dict(key=key, anchor=anchor, members=[anchor] + [m for m in members if m != anchor], old=old, focus_passage=fp)


def pick_groups(rid, rg, names, fq, rule, chk=None):
    """No gate: every group of region_groups' rg with an allowed anchor. fq: {(region, anchor): (F) focus passage} of the
    anchors with a passing (F) question (old groups keep that passage); rule(anchor): the focus passage of a new group.
    -> (groups, skipped)."""
    chk = Counter() if chk is None else chk
    gs, skipped = [], []
    for key, anc, mem in rg:
        if anc is None:
            skipped.append(dict(region=rid, key=key, members=[names[i] for i in mem]))
            continue
        a = names[anc]
        is_old = (rid, a) in fq
        fp = rule(a)
        if is_old:
            chk["old_focus_same" if fq[(rid, a)] == fp else "old_focus_differs"] += 1
            fp = fq[(rid, a)]
        chk["no_focus_passage"] += fp is None
        gs.append(make_group(key, a, [names[i] for i in mem], is_old, fp))
    return gs, skipped


def region_passages(groups, assigned, text, max_words):
    """The anchors' focus passages (group order, each once), then the assigned ones; the word cap. -> (kept, left out, own)."""
    import multihop_pilot as MP
    own = list(dict.fromkeys(g["focus_passage"] for g in groups if g["focus_passage"] in text))
    kept, left = MP.cap(own + [t for t in assigned if t not in own], text, max_words)
    return kept, left, own


def build():
    """sample.json: the regions with a group that has an allowed anchor; per region its groups (key, anchor, members with
    the anchor first, old, focus passage), passages, triples; the groups skipped (no allowed anchor); checks."""
    import batch_full as BF
    import chain_check_v2 as CV
    import defect_q as DQ
    from qcover import hubs
    from qcover.io import datasets
    assert BF.DATASET == DQ.DATASET == ("hotpotqa" if DS == "hotpotqa" else "2wiki"), (BF.DATASET, DQ.DATASET)
    old = DQ.sample()
    R = CV.region_ctx()
    S = R["S"]
    g, h = S["G"]["g"], S["G"]["h"]
    Nh = hubs.build_N(g, datasets.load_store(BF.DATASET))[0]
    hc = np.minimum(h, BF.B_GROUP)
    ctx = BF.gen_context(S)
    text = ctx["text"]
    el = S["data"]["edge_list"]
    tr = CV.title_regions(R, text, CV.Index2(S["data"]["KG"]))
    order = {t: k for k, t in enumerate(text)}
    fq = {}
    for q in _jsonl(BF.OUT / "questions.jsonl"):
        fq.setdefault((q["region"], q["focus"]), q["focus_passage"])
    reg, skipped, chk = {}, [], Counter()
    for rid, v in enumerate(S["regs"]):
        gs, sk = pick_groups(rid, region_groups(g.A, g.names, h, hc, Nh, v, BF.B_GROUP), g.names, fq,
                             lambda a, rid=rid: focus_passage(ctx, rid, a), chk)
        skipped += sk
        if not gs:
            continue
        assigned = sorted((t for t, x in tr.items() if x == rid), key=order.__getitem__)
        kept, left, own = region_passages(gs, assigned, text, DQ.MAX_WORDS)
        o = old["reg"].get(str(rid))
        chk["passages_as_v3" if o is not None and o["passages"] == kept else "passages_changed"] += 1
        reg[str(rid)] = dict(groups=gs, passages=kept, left_out=left, own=len(own), assigned=len([t for t in assigned if t not in own]),
                             edges=[list(el[e]) for e in S["tri"].get(rid, [])])
    regions = sorted(int(r) for r in reg)
    s = dict(regions=regions, reg=reg, skipped=skipped, checks=dict(chk), v3_regions=old["regions"],
             old_groups_v3=sum(len(old["reg"][str(r)]["anchors"]) for r in old["regions"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary(s), indent=1, ensure_ascii=False))
    return s


def sample():
    p = OUT / "sample.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else build()


def summary(s):
    gs = [x for r in s["regions"] for x in s["reg"][str(r)]["groups"]]
    return dict(regions=len(s["regions"]), groups=len(gs), old=sum(x["old"] for x in gs), new=sum(not x["old"] for x in gs),
                skipped_no_anchor=len(s["skipped"]), with_triples=len(gs) + len(s["skipped"]), checks=s["checks"],
                regions_not_in_v3=sorted(set(s["regions"]) - set(s["v3_regions"])), v3_regions_left=sorted(set(s["v3_regions"]) - set(s["regions"])),
                passages_left_out=sum(len(s["reg"][str(r)]["left_out"]) for r in s["regions"]))


def gmap(s):
    """weak_defect.stage_gen's groups: {region: [members, anchor first]} in group order."""
    return {str(r): [x["members"] for x in s["reg"][str(r)]["groups"]] for r in s["regions"]}


def side_of(s):
    """{(region, group index): "old" / "new"}."""
    return {(int(r), k): ("old" if x["old"] else "new") for r in s["reg"] for k, x in enumerate(s["reg"][r]["groups"])}


# ---------------------------------------------------------------- generation, dedup, check
def gen_dir():
    return OUT / "dense"


def stage_gen():
    import weak_defect as W
    W.GEN = GEN                                        # gen_messages / the call's phase read it
    s = sample()
    W.stage_gen(s, gmap(s), gen_dir())


def dkey(q):
    return str(q).strip().lower()


def dedup(rows):
    """Within a group (region, group) the first of each question text, case ignored. -> (kept rows, dropped count)."""
    seen, kept = set(), []
    for r in rows:
        k = (r["region"], r["group"], dkey(r["question"]))
        if k not in seen:
            seen.add(k)
            kept.append(r)
    return kept, len(rows) - len(kept)


def stage_dedup():
    p = gen_dir() / "questions_dedup.jsonl"
    if p.exists():
        return
    kept, gone = dedup(_jsonl(gen_dir() / "questions.jsonl"))
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, p)
    print("dedup: %d kept, %d dropped" % (len(kept), gone), flush=True)


def questions():
    return _jsonl(gen_dir() / "questions_dedup.jsonl")


def check_pick(rows, side, n=CHECK_N, seed=SEED):
    """n random defect questions of each side (seed per side), in question order: [(row, side)]."""
    out = []
    for sd in ("old", "new"):
        qs = [q for q in rows if q["defect"] in DEFECT and side[(int(q["region"]), q["group"])] == sd]
        pick = sorted(np.random.default_rng(seed).choice(len(qs), size=min(n, len(qs)), replace=False).tolist()) if qs else []
        out += [(qs[i], sd) for i in pick]
    return out


def stage_check():
    """defect-check-v1 (as weak_defect.stage_check) on check_pick's questions."""
    import defect_q as DQ
    import json_repair
    import text_grounded_generate as TG
    import two_level as M
    from qcover.generate.llm import chat_request
    from qcover.generate.prompts import load_prompt
    from qcover.refine import batch as BB
    p = gen_dir() / "check.jsonl"
    if p.exists():
        return
    s, graph = sample(), DQ.kg()
    pick = check_pick(questions(), side_of(s))
    client, model, extra, att = TG.judge_client(gen_dir() / "check")
    tmpl = load_prompt(DQ.CHECK)

    def one(job):
        q, sd = job
        lines, _t, _p = BB.render(graph, [tuple(e) for e in s["reg"][str(q["region"])]["edges"]], [])
        msgs = [{"role": "system", "content": tmpl["system"]},
                {"role": "user", "content": tmpl["user"].format(TRIPLES="\n".join(lines) or "(none)", QUESTION=q["question"], ANSWER=q["answer"])}]
        res = client.complete(chat_request(model, msgs, 0.0, 256, extra_body=extra or None), {"phase": DQ.CHECK, "key": q["qid"]}, parse=lambda raw: ("ok", raw, None))
        try:
            v = str((json_repair.loads(res.get("text") or "") or {}).get("verdict", "")).strip().lower()
        except Exception:  # noqa: BLE001
            v = ""
        return dict(qid=q["qid"], side=sd, defect=q["defect"], verdict=v if v in ("gives",) + DEFECT else None)
    rows = M.A._pool(one, pick, workers=8)
    att.close()
    M.TF._write_jsonl(p, rows)


# ---------------------------------------------------------------- refine (action_v2's stages, groups V4d / V4d3)
def limit(g, n):
    """The edit limit of a batch of n deduplicated questions: min(120, max(30, CAP x n))."""
    return min(120, max(30, CAP[g] * n))


def items(s=None, text=None, g=GROUPS[0]):
    """action_v2's dense items: one batch a region (in order), the deduplicated question texts, the region's passages and
    triples, the group's edit limit."""
    import defect_q as DQ
    s, text = s or sample(), text or DQ.text_dict()
    by = {}
    for q in questions():
        by.setdefault(str(q["region"]), []).append(q)
    out = []
    for r in s["regions"]:
        x, qq = s["reg"][str(r)], by.get(str(r), [])
        out.append(dict(key="%s-r%d" % (g, r), qids=[q["qid"] for q in qq], questions=[q["question"] for q in qq], edges=[tuple(e) for e in x["edges"]],
                        passages=[(t, text[t]) for t in x["passages"]], max_edits=limit(g, len(qq)), meta=dict(region=r)))
    return out


def patch(g):
    """action_v2 with its paths under OUT, the group g (V2m's write rules) on items(g), its guard on this run's money."""
    import action_v2 as A
    assert A.DS == DS and g in GROUPS, (A.DS, DS, g)
    A.OUT = OUT
    A.DENSE = {g: "merge"}
    A.MODES = dict(A.GROUPS, **A.DENSE)
    A.GLAB[g] = GLAB[g]
    A.LIMITS["dense"] = guard()[1]
    A.dense_items = lambda gg, s=None, text=None: items(s, text, gg)
    A.spent = lambda sc="v2": guard()[0]
    return A


def rdir(g):
    return OUT / g / "runs" / g


# ---------------------------------------------------------------- evaluation, post
def jobs(g, ds=None):
    """[(split, topN, retrievers)] of a group: V4-cap1 every job of the dataset (batch_nq.eval_jobs, in its order), the
    others ext@10 only."""
    import batch_nq as N
    js = [(sp, t, tuple(r)) for _d, sp, t, r in N.eval_jobs(ds or DS)]
    return js if g == FULL else [j for j in js if j[:2] == ("ext", 10)]


def eval_dir(g, split="ext", t=10, out=None):
    return (out or OUT) / "eval" / g / ("%s@%d" % (split, t))


def eval_dirs():
    return [eval_dir(g, sp, t) for g in GROUPS for sp, t, _r in jobs(g)]


def post_root():
    return OUT / "post"


def rts():
    import refine_downstream_paper_eval as PE
    return tuple(PE.RETRIEVERS)


def stage_post():
    """Reader correction (topN 10, 20) + equiv-v1 (topN 10) of every group's jobs (one store); failed calls are neither
    corrected nor scored. Without the HotpotQA patch (batch_nq.stage_post)."""
    import batch_full as BF
    import batch_nq as N
    import pooled as P
    from qcover.refine import guard_eval as GE
    assert not getattr(BF, "_hotpot", False), "stage_post runs without the HotpotQA patch"
    sets = [(t, r, P.drop_failed(GE.read_results(eval_dir(g, sp, t) / "results.jsonl"), r)[0]) for g in GROUPS for sp, t, r in jobs(g)]
    N.stage_post((DS,), root=post_root(), sets=sets)


def post_done():
    import pooled as P
    return P.done_post(post_root(), eval_dirs())


# ---------------------------------------------------------------- money
def cost_parts(ds=None):
    """[(name, attempts path, price prefix)] of a dataset's run (paths only: any process can count either dataset)."""
    import refine_downstream_paper_eval as PE
    out = out_of(ds or DS)
    gd = out / "dense"
    parts = [("gen", gd / "gen" / "attempts.jsonl", "QCOVER_JUDGE"), ("check", gd / "check" / "attempts.jsonl", "QCOVER_JUDGE")]
    for g in groups_of(ds or DS):
        rd = out / g / "runs" / g
        parts += [("refine:" + g, rd / "llm_attempts.jsonl", "QCOVER_REFINE"), ("old_fact:" + g, rd / "attempts.jsonl", "QCOVER_JUDGE"),
                  ("edit_judge:" + g, out / g / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")]
        parts += [("eval:%s:%s" % (g, a.parent.name), a, PE.READER_ENV) for a in sorted((out / "eval" / g).glob("*@*/attempts.jsonl"))]
    parts += [("post", a, PE.READER_ENV) for a in sorted((out / "post").glob("post*/reader_fix*/attempts.jsonl"))]
    parts += [("post", a, "QCOVER_JUDGE") for a in sorted((out / "post").glob("post*/equiv*/attempts.jsonl"))]
    return parts


def costs(ds=None):
    """$ per item (uncached calls)."""
    import batch_full as BF
    out = {}
    for name, p, pr in cost_parts(ds):
        out[name] = out.get(name, 0.0) + BF.cost_of([(p, pr)])
    out.setdefault("post", 0.0)
    return out


def total(ds=None):
    return sum(costs(ds).values())


def round_start():
    """Open round 2 (once): both datasets' money now is its base; the guard counts from here against ROUND_LIMIT."""
    if ROUND.exists():
        print(ROUND.read_text(encoding="utf-8"))
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    r = dict(limit=ROUND_LIMIT, base={ds: round(total(ds), 6) for ds in DATASETS}, start=time.strftime("%F %T"))
    ROUND.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(r, indent=1))


def round_spent():
    """{dataset: money since round 2's start} (None without the round)."""
    if not ROUND.exists():
        return None
    r = json.loads(ROUND.read_text(encoding="utf-8"))
    return {ds: total(ds) - b for ds, b in r["base"].items()}


def guard():
    """(money counted, limit): round 2's both datasets if it is open, else this dataset's since the run's first start."""
    rs = round_spent()
    if rs is not None:
        return sum(rs.values()), json.loads(ROUND.read_text(encoding="utf-8"))["limit"]
    return total() - base(), LIMIT_USD


def base():
    p = OUT / "spent_base.txt"
    return float(p.read_text()) if p.exists() else total()


def log_sizes(paths):
    return {p: (p.stat().st_size if p.exists() else 0) for p in paths}


def new_402(mark):
    """A 402 (no balance) written to one of the logs after the mark (sizes)."""
    import batch_nq as N
    for p, n in mark.items():
        if p.exists() and p.stat().st_size > n:
            with open(p, "rb") as fh:
                fh.seek(n)
                if N.NO_BALANCE.encode() in fh.read():
                    return True
    return False


# ---------------------------------------------------------------- estimate (offline)
def span_hours(p):
    """(hours, calls) of a log's uncached attempts, without the gaps over 10 minutes."""
    from datetime import datetime
    ts = []
    for line in open(p, encoding="utf-8"):
        try:
            a = json.loads(line)
        except ValueError:
            continue
        if a.get("time") and not a.get("cached"):
            ts.append(datetime.fromisoformat(a["time"].replace("Z", "+00:00")))
    ts.sort()
    if not ts:
        return None, 0
    gaps = sum(d for d in ((b - a).total_seconds() for a, b in zip(ts, ts[1:])) if d > 600)
    return ((ts[-1] - ts[0]).total_seconds() - gaps) / 3600, len(ts)


def usage(p, phase=None):
    """Uncached ok attempts of a log: [(prompt tokens, completion tokens, finish reason)]."""
    out = []
    for line in open(p, encoding="utf-8"):
        a = json.loads(line)
        if a.get("status") == "ok" and not a.get("cached") and (phase is None or a.get("phase") == phase):
            u = a.get("usage") or {}
            out.append((u.get("prompt_tokens", 0), u.get("completion_tokens", 0), a.get("finish_reason")))
    return out


def gen_chars(s, gm, version, text, graph):
    import weak_defect as W
    W.GEN = version
    return sum(len(m["content"]) for r in s["regions"] for k in range(len(gm[str(r)])) for m in W.gen_messages(s["reg"][str(r)], gm[str(r)][k], text, graph))


def estimate():
    """Generation: V3-dense's generation (weak_full, defect-gen-dense-v1) tokens x the rendered prompt chars ratio; output per
    call as V3's (all calls; lower: its calls that were not cut off); refine and old_fact: V3d's x the ratio of the rendered
    input (passages + triples + questions; the questions after dedup taken as V3's distinct questions a group times the groups);
    output per batch as V3d's. Evaluation and post: V3d's ext@10 (post: its topN-10 post x 1447 / 2447). Time: V3's rates."""
    import action_v2 as A
    import batch_full as BF
    import defect_q as DQ
    import refine_downstream_paper_eval as PE
    import weak_full as WF
    from qcover.refine import batch as BB
    s = sample()
    text, graph = DQ.text_dict(), DQ.kg()
    s3, gm3 = WF.sample(), WF.stage_groups()["groups"]
    c4, c3 = gen_chars(s, gmap(s), GEN, text, graph), gen_chars(s3, gm3, "defect-gen-dense-v1", text, graph)
    n4, n3 = sum(len(v) for v in gmap(s).values()), sum(len(v) for v in gm3.values())
    ga = WF.OUT / "dense" / "gen" / "attempts.jsonl"
    u = usage(ga)
    gin3 = sum(x[0] for x in u)
    out_all = np.mean([x[1] for x in u])
    out_stop = np.mean([x[1] for x in u if x[2] != "length"])
    gin = gin3 * c4 / c3
    p_in, p_out = BB_price("QCOVER_JUDGE")
    gen = dict(calls=n4, tokens_in=int(gin), tokens_out=int(out_all * n4), tokens_out_low=int(out_stop * n4))
    gen["usd"], gen["usd_low"] = (gin * p_in + gen["tokens_out"] * p_out) / 1e6, (gin * p_in + gen["tokens_out_low"] * p_out) / 1e6
    # refine input: passages + triples + questions
    v3q = _jsonl(WF.OUT / "dense" / "questions.jsonl")
    dist = {}
    for q in v3q:
        dist.setdefault((q["region"], q["group"]), set()).add(dkey(q["question"]))
    qchars = np.mean([len(q["question"]) + 1 for q in v3q])
    per_group = sum(len(v) for v in dist.values()) / n3

    r3 = ctx_chars(s3, text, graph) + sum(len(q["question"]) + 1 for q in v3q)
    r4 = ctx_chars(s, text, graph) + per_group * n4 * qchars
    rr = r4 / r3
    recs = _jsonl(REPO / "runs" / "action_v2" / "V3d" / "runs" / "V3d" / "queries.jsonl")
    rin3, rout3 = sum(r["prompt_tokens"] for r in recs), sum(r["completion_tokens"] for r in recs)
    q_in, q_out = BB_price("QCOVER_REFINE")
    refine = dict(batches=len(s["regions"]), tokens_in=int(rin3 * rr), tokens_out=int(rout3 / len(recs) * len(s["regions"])), input_ratio=rr,
                  questions_after_dedup_est=int(per_group * n4))
    refine["usd"] = (refine["tokens_in"] * q_in + refine["tokens_out"] * q_out) / 1e6
    v3rd = REPO / "runs" / "action_v2" / "V3d" / "runs" / "V3d"
    old_fact = BF.cost_of([(v3rd / "attempts.jsonl", "QCOVER_JUDGE")]) * rr
    judge = BF.cost_of([(REPO / "runs" / "action_v2" / "V3d" / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")])
    chk = BF.cost_of([(REPO / "runs" / "weak_defect" / "dense" / "check" / "attempts.jsonl", "QCOVER_JUDGE")]) * 2
    ev3 = REPO / "runs" / "action_v2" / "eval" / "V3d" / "ext@10"
    ev = BF.cost_of([(ev3 / "attempts.jsonl", PE.READER_ENV)])
    pr = A.post_root("dense")
    post = BF.cost_of([(p, PE.READER_ENV) for p in pr.glob("post10/reader_fix*/attempts.jsonl")] +
                      [(p, "QCOVER_JUDGE") for p in pr.glob("post10/equiv*/attempts.jsonl")]) * 1447 / 2447
    k = len(GROUPS)                                   # per group: refine, old_fact, edit judge, evaluation, post
    out = dict(groups=summary(s), gen=gen, refine_per_group=refine, old_fact_usd_per_group=old_fact, edit_judge_usd_per_group=judge, check_usd=chk,
               eval_usd_per_group=ev, post_usd=post * k, chars=dict(gen_v4=c4, gen_v3=c3, refine_v4=r4, refine_v3=r3),
               v3_out_per_call=dict(all=out_all, not_cut=out_stop))
    out["total"] = gen["usd"] + k * (refine["usd"] + old_fact + judge + ev) + chk + post * k
    out["total_low"] = out["total"] - gen["usd"] + gen["usd_low"]
    out["upper"] = out["total"] * 1.3
    gh, gc = span_hours(ga)
    rh, _rc = span_hours(v3rd / "llm_attempts.jsonl")
    eh, _ec = span_hours(ev3 / "attempts.jsonl")
    out["hours"] = dict(gen=n4 / (gc / gh), refine=rh * rr * k if rh else None, eval=eh * k, post=0.2 * k)
    out["hours"]["total"] = sum(v for v in out["hours"].values() if v)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "estimate.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    return out


def BB_price(prefix):
    import text_grounded_generate as TG
    return TG._price(prefix)


def ctx_chars(ss, text, graph):
    """The refine prompts' passage + triple chars of a sample (as batch.render renders them)."""
    from qcover.refine import batch as BB
    n = 0
    for r in ss["regions"]:
        x = ss["reg"][str(r)]
        lines, _t, plines = BB.render(graph, [tuple(e) for e in x["edges"]], [(t, text[t]) for t in x["passages"]])
        n += sum(map(len, lines)) + sum(map(len, plines))
    return n


def ref_chars():
    """This dataset's V4 sizes: groups, batches, rendered generation prompt chars, refine passage + triple chars, the
    deduplicated question chars (when generated)."""
    import defect_q as DQ
    s = sample()
    text, graph = DQ.text_dict(), DQ.kg()
    out = dict(groups=sum(len(v) for v in gmap(s).values()), batches=len(s["regions"]), gen_chars=gen_chars(s, gmap(s), GEN, text, graph),
               ctx_chars=ctx_chars(s, text, graph), summary=summary(s))
    if (gen_dir() / "questions_dedup.jsonl").exists():
        out["question_chars"] = sum(len(q["question"]) + 1 for q in questions())
    return out


HOTPOT_EVAL = REPO / "runs" / "hotpot" / "full" / "eval"          # hotpot_full's original / (F) / (Q) jobs: topn<t>/<split>/<KG>
V3D_EVAL = REPO / "runs" / "action_v2" / "eval" / "V3d"             # V3-dense's 2wiki jobs: <split>@<t>


def estimate2():
    """Round 2 (in the HotpotQA setting). 2wiki: V4-cap1's jobs not done, each as V3-dense's same job (money, hours); post as
    round 1's post per (question, retriever) pair. HotpotQA, V4-cap1 with 2wiki's round-1 actuals: generation input tokens =
    2wiki's per rendered prompt char x HotpotQA's chars, output = 2wiki's per call x the groups; refine input = V4-cap1's x
    the ratio of passage + triple + question chars (HotpotQA's questions: 2wiki's deduplicated chars a group x its groups),
    output = per batch x the batches, old_fact x the input ratio, judge and check as 2wiki's; evaluation per job = the most
    of hotpot_full's original / (F) / (Q) same job; post as above. Hours: 2wiki's rates (generation calls an hour, refine
    hours x the input ratio, evaluation spans of the reference jobs)."""
    import batch_full as BF
    import batch_nq as N
    import refine_downstream_paper_eval as PE
    assert DS == "hotpotqa"
    r = subprocess.run([sys.executable, str(Path(__file__)), "refchars"], cwd=REPO, env=dict(os.environ, DQ_SETTING="2wiki"), capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-3000:])
    w, h = json.loads(r.stdout.strip().splitlines()[-1]), ref_chars()
    W = out_of("2wiki")
    j_in, j_out = BB_price("QCOVER_JUDGE")
    q_in, q_out = BB_price("QCOVER_REFINE")
    # 2wiki: V4-cap1's jobs not done
    pairs1 = 2 * 1447 * len(rts())                                    # round 1's post: two groups' ext@10
    post_pair = BF.cost_of([(p, PE.READER_ENV) for p in (W / "post").glob("post*/reader_fix*/attempts.jsonl")] +
                           [(p, "QCOVER_JUDGE") for p in (W / "post").glob("post*/equiv*/attempts.jsonl")]) / pairs1
    nq2 = {"dev": 500, "test": 500, "ext": 1447}
    e2, ev2, h2, pairs2 = [], 0.0, 0.0, 0
    for sp, t, rt in jobs(FULL, "2wiki"):
        if N.eval_ok(eval_dir(FULL, sp, t, W)):
            continue
        a = V3D_EVAL / ("%s@%d" % (sp, t)) / "attempts.jsonl"
        c, (hh, _n) = BF.cost_of([(a, PE.READER_ENV)]), span_hours(a)
        e2.append(dict(job="%s@%d" % (sp, t), usd=c, hours=hh))
        ev2, h2, pairs2 = ev2 + c, h2 + (hh or 0), pairs2 + nq2[sp] * len(rt)
    wiki = dict(jobs=e2, eval_usd=ev2, post_usd=post_pair * pairs2, hours=h2 + 0.3)
    wiki["total"] = wiki["eval_usd"] + wiki["post_usd"]
    # HotpotQA: generation
    u = usage(W / "dense" / "gen" / "attempts.jsonl")
    gin = sum(x[0] for x in u) / w["gen_chars"] * h["gen_chars"]
    gout = float(np.mean([x[1] for x in u])) * h["groups"]
    gh, gc = span_hours(W / "dense" / "gen" / "attempts.jsonl")
    gen = dict(calls=h["groups"], tokens_in=int(gin), tokens_out=int(gout), usd=(gin * j_in + gout * j_out) / 1e6, hours=h["groups"] / (gc / gh))
    # refine (V4-cap1's actuals)
    rd = W / FULL / "runs" / FULL
    recs = _jsonl(rd / "queries.jsonl")
    hq = w["question_chars"] / w["groups"] * h["groups"]
    rr = (h["ctx_chars"] + hq) / (w["ctx_chars"] + w["question_chars"])
    rin, rout = sum(x["prompt_tokens"] for x in recs) * rr, sum(x["completion_tokens"] for x in recs) / len(recs) * h["batches"]
    rh, _rc = span_hours(rd / "llm_attempts.jsonl")
    refine = dict(batches=h["batches"], input_ratio=rr, tokens_in=int(rin), tokens_out=int(rout), usd=(rin * q_in + rout * q_out) / 1e6,
                  hours=rh * max(rr, h["batches"] / len(recs)))
    old_fact = BF.cost_of([(rd / "attempts.jsonl", "QCOVER_JUDGE")]) * rr
    judge = BF.cost_of([(W / FULL / "edit_judge" / "attempts.jsonl", "QCOVER_JUDGE")])
    check = BF.cost_of([(W / "dense" / "check" / "attempts.jsonl", "QCOVER_JUDGE")])
    # evaluation
    nqh = {"bench": 944, "ext": 536}
    eh, evh, hh_, pairsh = [], 0.0, 0.0, 0
    for sp, t, rt in jobs(FULL, "hotpotqa"):
        best = (0.0, 0.0)
        for kg in ("original", "F", "Q"):
            a = HOTPOT_EVAL / ("topn%d" % t) / sp / kg / "attempts.jsonl"
            if a.exists():
                hh = span_hours(a)[0] or 0.0
                best = max(best, (BF.cost_of([(a, PE.READER_ENV)]), hh))
        eh.append(dict(job="%s@%d" % (sp, t), usd=best[0], hours=best[1]))
        evh, hh_, pairsh = evh + best[0], hh_ + best[1], pairsh + nqh[sp] * len(rt)
    hot = dict(sizes=h, gen=gen, refine=refine, old_fact_usd=old_fact, edit_judge_usd=judge, check_usd=check, eval=eh, eval_usd=evh,
               post_usd=post_pair * pairsh)
    hot["total"] = gen["usd"] + refine["usd"] + old_fact + judge + check + evh + hot["post_usd"]
    hot["hours"] = dict(gen=gen["hours"], refine=refine["hours"], eval=hh_, post=0.3)
    hot["hours"]["total"] = sum(hot["hours"].values())
    out = dict(twowiki=wiki, hotpotqa=hot, reference_2wiki=w, post_usd_per_pair=post_pair, total=wiki["total"] + hot["total"],
               hours=wiki["hours"] + hot["hours"]["total"])
    out["upper"] = out["total"] * 1.3
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "estimate_round2.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    return out


# ---------------------------------------------------------------- run (guarded)
def done(st, g=None):
    if st in GSTAGES:
        al = OUT / g / "alignment.json"
        return {"refine": (rdir(g) / "summary.json").exists(), "rebuild": al.exists() and json.loads(al.read_text())["ok"],
                "judge": (OUT / g / "edit_judge.jsonl").exists()}[st]
    return {"prepare": (OUT / "sample.json").exists(), "gen": (gen_dir() / "questions.jsonl").exists(),
            "dedup": (gen_dir() / "questions_dedup.jsonl").exists(), "check": (gen_dir() / "check.jsonl").exists()}[st]


def logs():
    """The attempts logs a 402 can appear in (the evaluations' before their directories exist)."""
    ps = [p for _n, p, _pr in cost_parts()] + [d / "attempts.jsonl" for d in eval_dirs()]
    return list(dict.fromkeys(ps))


class Running:
    """A stage process this run did not start (by pid, /proc): poll / terminate as a Popen."""
    def __init__(self, pid):
        self.pid, self.returncode = pid, None

    def poll(self):
        return None if Path("/proc/%d" % self.pid).exists() else 0

    def terminate(self):
        import signal
        os.kill(self.pid, signal.SIGTERM)


def running_stage(st, proc=Path("/proc")):
    """The pid of a `dense_v4.py <st>` process already running (one started before a restart), else None."""
    for d in proc.glob("[0-9]*"):
        try:
            args = [a for a in (d / "cmdline").read_bytes().split(b"\0") if a]
        except OSError:
            continue
        if len(args) >= 2 and args[-2].endswith(b"dense_v4.py") and args[-1] == st.encode():
            return int(d.name)
    return None


def _watch(p, what, mark):
    """Poll a child every 30 s: the spending (guard(); spent.txt) and a new 402. Raises SystemExit after stopping it."""
    t_last = 0.0
    while p.poll() is None:
        time.sleep(30)
        s, lim = guard()
        (OUT / "spent.txt").write_text("%.4f\n" % s, encoding="utf-8")
        why = "spent $%.4f > $%.2f" % (s, lim) if s > lim else "a call got a 402 (no balance)" if new_402(mark) else None
        if why:
            p.terminate()
            (OUT / "STOPPED").write_text("%s in %s\n" % (why, what), encoding="utf-8")
            raise SystemExit("stopped: %s in %s" % (why, what))
        if time.time() - t_last > 300:
            t_last = time.time()
            print("%s %s: spent $%.4f" % (time.strftime("%F %T"), what, s), flush=True)


def plan():
    """[(stage, group or None)] in order: the shared stages, then refine / rebuild / judge per group."""
    return [(st, None) for st in STAGES] + [(st, g) for g in GROUPS for st in GSTAGES]


def run():
    import batch_nq as N
    import ext_eval as X
    import retrieval_budget as RB
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STOPPED").unlink(missing_ok=True)
    b = base()
    (OUT / "spent_base.txt").write_text("%.4f\n" % b, encoding="utf-8")
    me = str(Path(__file__))
    env = dict(os.environ, DQ_SETTING=DS)
    for st, g in plan():
        if done(st, g):
            continue
        what = st if g is None else "%s %s" % (st, g)
        print("%s %s" % (time.strftime("%F %T"), what), flush=True)
        t0, mark = time.time(), log_sizes(logs())
        pid = running_stage(st) if g is None else None
        if pid:
            print("waiting for the running %s (pid %d)" % (st, pid), flush=True)
        p = Running(pid) if pid else subprocess.Popen([sys.executable, me, st] + ([g] if g else []), cwd=REPO, env=env)
        _watch(p, what, mark)
        if p.returncode or not done(st, g):
            raise SystemExit("stage %s failed (rc %s)" % (what, p.returncode))
        _timing(what, t0)
    for g in GROUPS:                                   # one evaluation job at a time
        for sp, t, r in jobs(g):
            d, job = eval_dir(g, sp, t), "%s@%d" % (sp, t)
            t0 = time.time()
            while True:                                # the job, then up to RB.MAX_RERUN rounds on its failed answers
                if not N.eval_ok(d):
                    d.mkdir(parents=True, exist_ok=True)
                    print("%s eval %s %s" % (time.strftime("%F %T"), g, job), flush=True)
                    mark = log_sizes(logs())
                    p = subprocess.Popen(N.job_cmd(DS, sp, t, r, data=OUT / g / "export_fixed", out=d), cwd=REPO, env=X._env(),
                                         stdout=open(d / "stdout.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT)
                    _watch(p, "eval %s %s" % (g, job), mark)
                    if not N.eval_ok(d):
                        raise SystemExit("evaluation %s %s: errors or a 402; see %s (rerun to redo it)" % (g, job, d))
                if not RB.needs_rerun(d, r):
                    break
                pairs, nq = RB.strip_failed(d, r)
                print("rerun %s %s round %d: %d failed pairs in %d questions" % (g, job, len(RB.rerun_state(d)["rounds"]), pairs, nq), flush=True)
            if time.time() - t0 > 60:
                _timing("eval %s %s" % (g, job), t0)
    if not post_done():
        print("%s post" % time.strftime("%F %T"), flush=True)
        t0, mark = time.time(), log_sizes(logs())
        p = subprocess.Popen([sys.executable, me, "post"], cwd=REPO, env=env)
        _watch(p, "post", mark)
        if p.returncode:
            raise SystemExit("post failed (rc %d)" % p.returncode)
        _timing("post", t0)
    print("%s done, spent $%.4f (guard: $%.4f of $%.2f)" % (time.strftime("%F %T"), total() - b, *guard()), flush=True)


def _timing(st, t0):
    with open(OUT / "timing.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(stage=st, seconds=round(time.time() - t0, 1), end=time.strftime("%F %T"))) + "\n")


def status():
    import batch_nq as N
    ev = {"%s %s@%d" % (g, sp, t): (sum(1 for _ in open(eval_dir(g, sp, t) / "results.jsonl")) if (eval_dir(g, sp, t) / "results.jsonl").exists() else 0,
                                    N.eval_ok(eval_dir(g, sp, t))) for g in GROUPS for sp, t, _r in jobs(g)}
    s = dict(dataset=DS, stages={(st if g is None else "%s %s" % (st, g)): done(st, g) for st, g in plan()}, eval_lines_ok=ev, post=post_done(),
             spent=total() - base(), round=round_spent(), guard=guard(), costs=costs())
    ga = gen_dir() / "gen" / "attempts.jsonl"
    if ga.exists():
        s["gen_attempts"] = dict(Counter(json.loads(x).get("status") for x in open(ga, encoding="utf-8") if x.strip()))
    print(json.dumps(s, indent=1, default=float))


# ---------------------------------------------------------------- main
def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "prepare":
        print(json.dumps(summary(sample()), indent=1, ensure_ascii=False))
    elif cmd == "estimate":
        estimate()
    elif cmd == "gen":
        stage_gen()
    elif cmd == "dedup":
        stage_dedup()
    elif cmd == "check":
        stage_check()
    elif cmd in GSTAGES:
        g = sys.argv[2]
        getattr(patch(g), "stage_" + cmd)(g)
    elif cmd == "post":
        stage_post()
    elif cmd == "run":
        run()
    elif cmd == "status":
        status()
    elif cmd == "report":
        report()
    elif cmd == "round-start":
        round_start()
    elif cmd == "refchars":
        print(json.dumps(ref_chars()))
    elif cmd == "estimate2":
        estimate2()
    else:
        raise SystemExit("usage: dense_v4.py prepare | estimate | round-start | estimate2 | run | status | report")


# ---------------------------------------------------------------- report (offline)
V3_GEN = REPO / "runs" / "weak_defect" / "2wiki" / "dense"
N3_RDIR = REPO / "runs" / "batch_n3" / "2wiki" / "runs" / "N3"
N3_LIMIT = 30                                       # batch_n3.max_edits("2wiki"): max_edits_for(ceil(9540 / 1007))


def dist(xs):
    a = np.asarray(xs, dtype=float)
    return "%d / %.0f / %.2f / %.0f / %d" % (a.min(), np.median(a), a.mean(), np.percentile(a, 90), a.max()) if len(a) else "—"


def pct(a, b):
    return "%d / %d（%.1f%%）" % (a, b, 100.0 * a / b) if b else "%d / 0" % a


def per_group(rows):
    c = Counter((int(q["region"]), q["group"]) for q in rows)
    return c


def gen_stats(gdir, keys=None):
    """A generation's numbers (weak_defect.stage_gen output under gdir), over the groups keys (all if None)."""
    import batch_full as BF
    gg = [r for r in _jsonl(gdir / "gen_groups.jsonl") if keys is None or (int(r["region"]), r["group"]) in keys]
    qs = [q for q in _jsonl(gdir / "questions.jsonl") if keys is None or (int(q["region"]), q["group"]) in keys]
    kept, gone = dedup(qs)
    n0, n1 = per_group(qs), per_group(kept)
    ks = [(int(r["region"]), r["group"]) for r in gg]
    u = usage(gdir / "gen" / "attempts.jsonl") if keys is None else []
    return dict(groups=len(gg), no_output=sum(1 for r in gg if r["questions"] == 0), none_only=sum(1 for r in gg if r["kind"] == "none"),
                cut=sum(1 for r in gg if r["finish_reason"] == "length"), failed=sum(1 for r in gg if r["status"] != "ok"),
                q=len(qs), q_dedup=len(kept), dup=gone, per0=[n0.get(k, 0) for k in ks], per1=[n1.get(k, 0) for k in ks],
                with_q=sum(1 for k in ks if n1.get(k, 0) > 0), calls=len(u), tin=sum(x[0] for x in u), tout=sum(x[1] for x in u),
                usd=BF.cost_of([(gdir / "gen" / "attempts.jsonl", "QCOVER_JUDGE")]) if keys is None else None,
                defect=Counter(q["defect"] for q in kept))


def load_run(rd):
    """(records, edits with their batch, KG after) of a refine run directory."""
    import pickle
    recs = sorted(_jsonl(rd / "queries.jsonl"), key=lambda r: r["index"])
    with open(rd / "kg_after" / "kg.pkl", "rb") as fh:
        kg = pickle.load(fh)
    return recs, [dict(e, batch=r["qid"]) for r in recs for e in r["edits"]], kg


def recovered(B, kg):
    """{fact key: fact} of the dev evidence facts missing in original (dense_v3's rule) that exist in kg."""
    import chain_check as C
    import chain_check_v2 as V
    import failure_dev as FD
    idx = V.Index2(kg)
    out = {}
    for q in B["qs"]:
        for ev in q["evidences"]:
            k = (C.norm(ev[0]), ev[1].strip().lower(), C.norm(ev[2]))
            if k in out:
                continue
            if FD.ev_state(V.evidence2(B["idx0"], ev)) != "exists" and FD.ev_state(V.evidence2(idx, ev)) == "exists":
                out[k] = ev
    return out


def attribute(facts, edits, side_of_qid):
    """Per recovered fact, the sides of the accepted KG-changing edits whose triple's two ends match its two ends
    (weak_defect.name_match, either order). -> Counter(old only / new only / both / none)."""
    import action_v2 as A
    import weak_defect as W
    acc = [e for e in edits if e["status"] == "ok" and e.get("outcome") in A.CHANGING and e.get("triple")]
    c = Counter()
    for ev in facts.values():
        sides = set()
        for e in acc:
            s, _r, o = e["triple"]
            if (W.name_match(s, ev[0]) and W.name_match(o, ev[2])) or (W.name_match(s, ev[2]) and W.name_match(o, ev[0])):
                sides.add(side_of_qid.get(e.get("qid"), "?"))
        c["both" if {"old", "new"} <= sides else "old" if "old" in sides else "new" if "new" in sides else "none"] += 1
    return c


def run_report():
    import action_v2 as A
    import batch_nq as N
    import dense_v3 as DV3
    import failure_dev as FD
    import full_v3 as FV
    import pooled as P
    import refine_downstream_paper_eval as PE
    import retrieval_budget as RB
    from qcover.refine import guard_eval as GE
    RTS = list(rts())
    s = sample()
    sm = summary(s)
    side = side_of(s)
    old_keys = {k for k, v in side.items() if v == "old"}
    L = ["# V4-密集：新出题 prompt + 去掉出题门 + 两档改动上限（2wiki）", "",
         "代码：`experiments/dense_v4.py`（refine 阶段同 `experiments/action_v2.py`，组 V4d / V4d3）；结果在 `runs/dense_v4/`（git 忽略）。只列数字，不作结论。", "",
         "- 出题：defect-gen-dense-v2（= defect-gen-dense-v1 加一条要求：每个缺陷只列一次、不重复已写的题、列完即停），DeepSeek V4.1 Flash，每小组一次调用，输出上限 16384 token。",
         "- 小组：全部 B* 区域内有三元组的 b = 5 小组（不再限于锚点出到过合格 (F) 单事实题的小组）；锚点仍按 group_anchor（RegionCoverage，k = 1、r = 0，排除中枢与字面值）；无可选锚点的小组跳过。"
         "「原有」= V3-密集 用过的小组（锚点出到过合格 (F) 题），「新加入」= 其余。",
         "- 段落：同 (F)-缺陷 的规则（锚点的焦点段落在前，按小组顺序；再接按标题实体分到该区域的段落；1500 词截断）。原有小组用其 (F) 题的焦点段落，新加入的小组按 batch_full 的规则取"
         "（以锚点为标题的段落，否则锚点区域上下文的第一段）。",
         "- 出题后：同一小组内逐字去重（忽略大小写，保留第一道）。",
         "- refine：batch-v3-direct，写入规则同 V3-密集（同义判重为无变化、replace 经 old_fact 校验、不同关系仍按旧规则合并）；批次 = 区域（1007 批，按序累积）；只传去重后的问题文本；"
         "改动上限两组：V4-cap1 = min(120, max(30, n))，V4-cap3 = min(120, max(30, 3n))，n = 该批去重后的题数；其余完全相同。",
         "- 评测：V4-cap1 为 dev / test / ext 全部任务（topN 10 五检索器 + topN 20 SimpleGraph、ToG），V4-cap3 为 ext@10；口径同最终报告（读者修正 + equiv-v1）。"
         "HotpotQA 的 V4-cap1 见 `reports/dense_v4/hotpotqa.md`（含两数据集并列的小结表）。", "",
         "## 0. 小组与段落", "",
         "| 量 | 数 |", "|---|---|",
         "| 有三元组的 b = 5 小组 | %d |" % sm["with_triples"],
         "| 无可选锚点（跳过） | %d |" % sm["skipped_no_anchor"],
         "| 出题小组 | %d（原有 %d，新加入 %d） |" % (sm["groups"], sm["old"], sm["new"]),
         "| 原有小组的焦点段落按 batch_full 规则重算后与其 (F) 题一致 | %d / %d |" % (sm["checks"].get("old_focus_same", 0), sm["old"]),
         "| 没有焦点段落的小组 | %d |" % sm["checks"].get("no_focus_passage", 0),
         "| 区域（批） | %d（与 V3-密集 相同的区域集合：%s） |" % (sm["regions"], "是" if not sm["regions_not_in_v3"] and not sm["v3_regions_left"] else "否"),
         "| 段落与 V3-密集 相同的区域 / 有变化的区域 | %d / %d |" % (sm["checks"].get("passages_as_v3", 0), sm["checks"].get("passages_changed", 0)),
         "| 1500 词截断掉的段落 | %d |" % sm["passages_left_out"], ""]
    # ------------------------------------------------ 1. generation
    g3, g4 = gen_stats(V3_GEN), gen_stats(gen_dir())
    g4o = gen_stats(gen_dir(), old_keys)
    g4n = gen_stats(gen_dir(), {k for k, v in side.items() if v == "new"})
    L += ["## 1. 出题", "",
          "| 项 | V3-密集（v1，%d 组） | V4（v2，%d 组；两组共用） |" % (g3["groups"], g4["groups"]), "|---|---|---|",
          "| 调用（未命中缓存、成功） | %d | %d |" % (g3["calls"], g4["calls"]),
          "| 输入 / 输出 token | %d / %d | %d / %d |" % (g3["tin"], g3["tout"], g4["tin"], g4["tout"]),
          "| 费用 | $%.4f | $%.4f |" % (g3["usd"], g4["usd"]),
          "| 调用失败的小组 | %d | %d |" % (g3["failed"], g4["failed"]),
          "| 完全没有输出的小组 | %d | %d |" % (g3["no_output"], g4["no_output"]),
          "| 只标「无缺陷」的小组 | %d | %d |" % (g3["none_only"], g4["none_only"]),
          "| 输出被截断的小组 | %d | %d |" % (g3["cut"], g4["cut"]),
          "| 题数（去重前） | %d | %d |" % (g3["q"], g4["q"]),
          "| 组内重复（去重删掉） | %s | %s |" % (pct(g3["dup"], g3["q"]), pct(g4["dup"], g4["q"])),
          "| 题数（去重后） | %d | %d |" % (g3["q_dedup"], g4["q_dedup"]),
          "| 去重后：missing / wrong / none | %d / %d / %d | %d / %d / %d |" % (g3["defect"]["missing"], g3["defect"]["wrong"], g3["defect"]["none"],
                                                                      g4["defect"]["missing"], g4["defect"]["wrong"], g4["defect"]["none"]),
          "| 每小组题数 去重前（最小 / 中位数 / 均值 / p90 / 最大） | %s | %s |" % (dist(g3["per0"]), dist(g4["per0"])),
          "| 每小组题数 去重后 | %s | %s |" % (dist(g3["per1"]), dist(g4["per1"])), ""]
    L += ["**prompt 效果**（同一批 %d 个原有小组；v1 = V3-密集 那一轮，v2 = 本轮）：" % g4o["groups"], "",
          "| 项 | v1 | v2 |", "|---|---|---|",
          "| 题数（去重前） | %d | %d |" % (g3["q"], g4o["q"]),
          "| 组内重复 | %s | %s |" % (pct(g3["dup"], g3["q"]), pct(g4o["dup"], g4o["q"])),
          "| 题数（去重后） | %d | %d |" % (g3["q_dedup"], g4o["q_dedup"]),
          "| 截断的小组 | %d | %d |" % (g3["cut"], g4o["cut"]),
          "| 每小组题数 去重前 | %s | %s |" % (dist(g3["per0"]), dist(g4o["per0"])),
          "| 每小组题数 去重后 | %s | %s |" % (dist(g3["per1"]), dist(g4o["per1"])), "",
          "v1 的组内重复率 %.1f%%（%d / %d）；v2 在全部 %d 组上为 %.1f%%（%d / %d），其中原有小组 %.1f%%、新加入小组 %.1f%%。" % (
              100.0 * g3["dup"] / g3["q"], g3["dup"], g3["q"], g4["groups"], 100.0 * g4["dup"] / max(g4["q"], 1), g4["dup"], g4["q"],
              100.0 * g4o["dup"] / max(g4o["q"], 1), 100.0 * g4n["dup"] / max(g4n["q"], 1)), ""]
    # ------------------------------------------------ 2. coverage
    L += ["## 2. 覆盖", "", "| 组 | 有三元组的小组 | 出到题的小组（去重后 ≥ 1 题） |", "|---|---|---|",
          "| V3-密集 | %d | %s |" % (sm["with_triples"], pct(g3["with_q"], sm["with_triples"])),
          "| V4（两组同一批题） | %d | %s |" % (sm["with_triples"], pct(g4["with_q"], sm["with_triples"])), ""]
    # ------------------------------------------------ 3. old vs new
    qrows = questions()
    side_q = {q["qid"]: side[(int(q["region"]), q["group"])] for q in qrows}
    chk = _jsonl(gen_dir() / "check.jsonl") if (gen_dir() / "check.jsonl").exists() else []
    RUNS = {g: load_run(rdir(g)) for g in GROUPS if (rdir(g) / "summary.json").exists()}
    B = DV3.dev_base()
    REC = {g: recovered(B, RUNS[g][2]) for g in RUNS}
    L += ["## 3. 原有小组 vs 新加入小组", "",
          "| 项 | 原有（%d 组） | 新加入（%d 组） |" % (g4o["groups"], g4n["groups"]), "|---|---|---|",
          "| 出到题的小组 | %s | %s |" % (pct(g4o["with_q"], g4o["groups"]), pct(g4n["with_q"], g4n["groups"])),
          "| 只标「无缺陷」的小组 | %d | %d |" % (g4o["none_only"], g4n["none_only"]),
          "| 截断的小组 | %d | %d |" % (g4o["cut"], g4n["cut"]),
          "| 题数 去重前 / 去重后 | %d / %d | %d / %d |" % (g4o["q"], g4o["q_dedup"], g4n["q"], g4n["q_dedup"]),
          "| 每小组题数 去重后 | %s | %s |" % (dist(g4o["per1"]), dist(g4n["per1"]))]
    ck = {sd: [x for x in chk if x["side"] == sd] for sd in ("old", "new")}
    L.append("| defect-check-v1 随机 %d 道缺陷题：missing / wrong / gives / 无法解析；判真率（missing 或 wrong） | %s | %s |" % (CHECK_N, *(
        "%d / %d / %d / %d；%s" % (sum(x["verdict"] == "missing" for x in ck[sd]), sum(x["verdict"] == "wrong" for x in ck[sd]),
                                   sum(x["verdict"] == "gives" for x in ck[sd]), sum(x["verdict"] is None for x in ck[sd]),
                                   pct(sum(x["verdict"] in DEFECT for x in ck[sd]), len(ck[sd]))) if ck[sd] else "—" for sd in ("old", "new"))))
    unk = {}
    for g, (_recs, edits, _kg) in RUNS.items():
        acc = [e for e in edits if e["status"] == "ok"]
        chg = [e for e in acc if e.get("outcome") in A.CHANGING]
        prop = Counter(side_q.get(e.get("qid"), "?") for e in edits)
        ca, cc = Counter(side_q.get(e.get("qid"), "?") for e in acc), Counter(side_q.get(e.get("qid"), "?") for e in chg)
        added = Counter(side_q.get(e.get("qid"), "?") for e in chg if "added" in (e.get("write_outcomes") or []) or e.get("outcome") == "added")
        att = attribute(REC[g], edits, side_q)
        unk[g] = (prop["?"], att, len(REC[g]))
        L += ["| %s：refine 提出的改动（按改动所标的题号归属） | %d | %d |" % (GLAB[g], prop["old"], prop["new"]),
              "| %s：被接受 | %d | %d |" % (GLAB[g], ca["old"], ca["new"]),
              "| %s：被接受且改动了 KG（新增边、关系合并 / 替换、replace） | %d | %d |" % (GLAB[g], cc["old"], cc["new"]),
              "| %s：其中写入了新边 | %d | %d |" % (GLAB[g], added["old"], added["new"]),
              "| %s：dev 证据补回（只有该侧的改动对得上） | %d | %d |" % (GLAB[g], att["old"], att["new"])]
    L.append("")
    for g, (n_unk, att, n) in unk.items():
        L.append("- %s：dev 证据补回共 %d 条：只有原有小组的改动对得上 %d，只有新加入小组的 %d，两侧都有 %d，对不上任何被接受改动 %d；题号对不上的改动 %d 条。" % (
            GLAB[g], n, att["old"], att["new"], att["both"], att["none"], n_unk))
    L += ["", "改动归属：refine 的每条改动标有题号（batch-v3-direct 的 qid），按该题所属小组归到原有 / 新加入。"
          "dev 证据补回：dev 原本缺失（含关系不对）、该 KG 上存在的 evidence 事实（规则同 V3-密集 dev 报告）；"
          "对得上 = 被接受且改动了 KG 的改动，其三元组两端与该事实两端对上（weak_defect.name_match，任一方向）。" if RUNS else "refine 未完成。", ""]
    # ------------------------------------------------ 4. refine
    RR3 = A.run_records("V3d")
    lim3 = DV3.limits_of("V3d")
    n3 = load_run(N3_RDIR)
    n3_lim = N3_LIMIT
    rows4 = [(GLAB[g], RUNS[g][1], RUNS[g][0], {it["key"]: it["max_edits"] for it in items(s, None, g)}, len(qrows)) for g in GROUPS if g in RUNS]
    rows4.append(("V3-密集", RR3["edits"], RR3["recs"], lim3, sum(len(it["qids"]) for it in RR3["items"])))
    L += ["## 4. refine 统计", "",
          "两组题目、prompt、段落、批次、写入规则完全一致，只差改动上限：V4-cap1 = min(120, max(30, n))，V4-cap3 = min(120, max(30, 3n))，n = 该批去重后的题数。", "",
          "| 组 | 题数 | 提出 | 被接受 | 新增边 | 同义无变化 | 关系合并 | 关系替换（old_fact） | 其他无变化 | 证据不符（率） | 达改动上限的批数 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab, edits, recs, lim, nq in rows4:
        c = A.edit_table(edits)
        nb = sum(1 for e in edits if e["status"] == "bad_evidence")
        L.append("| %s | %d | %d | %d | %d | %d | %d | %d | %d | %s | %d / %d |" % (
            lab, nq, c["proposed"], c["accepted"], c["insert:added"], c["insert:noop_synonym"], c["insert:merge"], c["insert:replace"], c["insert:noop"],
            pct(nb, c["proposed"]), DV3.at_limit(recs, lim), len(recs)))
    L += ["", "| 组 | replace 提出 | 被接受 | 其中：删旧写新 | 其中：新事实已在（只删旧） | old_not_wrong | 证据不符 | 旧三元组不在输入中 | 其他（各状态） |", "|---|---|---|---|---|---|---|---|---|"]
    for lab, edits, _recs, _lim, _nq in rows4:
        c = A.edit_table(edits)
        rp = [e for e in edits if e.get("op") == "replace"]
        oth = Counter(e["status"] for e in rp if e["status"] not in ("ok",) + A.REP_REJECT)
        L.append("| %s | %d | %d | %d | %d | %d | %d | %d | %s |" % (lab, len(rp), sum(1 for e in rp if e["status"] == "ok"), c["replace:replaced"], c["replace:replaced_existing"],
                                                                 c["replace!old_not_wrong"], c["replace!bad_evidence"], c["replace!old_not_in_input"],
                                                                 "，".join("%s %d" % kv for kv in oth.most_common()) or "0"))
    L += ["", "达改动上限 = 该批提出的改动数 ≥ 该批的改动上限（V4 两组按去重后题数，V3-密集 按含重复的题数）。", "",
          "**改动量对比**（N3：无题、每批上限 %d，旧 action space insert / fix_relation；「改动了 KG」对 N3 为新增边与关系改动）：" % n3_lim, "",
          "| 组 | 批数 | 上限之和 | 提出 | 每批提出（均值 / 中位数 / 最大） | 被接受 | 改动了 KG | 其中新增边 | 达上限的批数 |", "|---|---|---|---|---|---|---|---|---|"]
    for lab, edits, recs, lim, _nq in rows4:
        per = Counter(e["batch"] for e in edits)
        pb = [per.get(r["qid"], 0) for r in recs]
        acc = [e for e in edits if e["status"] == "ok"]
        chg = [e for e in acc if e.get("outcome") in A.CHANGING]
        L.append("| %s | %d | %d | %d | %.1f / %.0f / %d | %d | %d | %d | %d / %d |" % (
            lab, len(recs), sum(lim[r["qid"]] for r in recs), len(edits), np.mean(pb), np.median(pb), max(pb), len(acc), len(chg),
            sum(1 for e in chg if "added" in (e.get("write_outcomes") or []) or e.get("outcome") == "added"), DV3.at_limit(recs, lim), len(recs)))
    recs3n, edits3n, _kg3n = n3
    ef = Counter(FD.edit_effect(e) for e in edits3n if e["status"] == "ok")
    per = Counter(e["batch"] for e in edits3n)
    pb = [per.get(r["qid"], 0) for r in recs3n]
    L.append("| N3 | %d | %d | %d | %.1f / %.0f / %d | %d | %d | %d | %d / %d |" % (
        len(recs3n), n3_lim * len(recs3n), len(edits3n), np.mean(pb), np.median(pb), max(pb), sum(1 for e in edits3n if e["status"] == "ok"),
        ef["added"] + ef["merge"] + ef["replace"], ef["added"], sum(1 for x in pb if x >= n3_lim), len(recs3n)))
    L.append("")
    L.append("dev 证据补回（同一规则）：%s；V3-密集 %d；N3 %d。" % ("；".join("%s %d" % (GLAB[g], len(REC[g])) for g in GROUPS if g in REC),
                                                           len(recovered(B, RR3["kg"])), len(recovered(B, n3[2]))))
    ej3 = REPO / "runs" / "action_v2" / "V3d" / "edit_judge.jsonl"
    vs = [(GLAB[g], OUT / g / "edit_judge.jsonl") for g in GROUPS] + [("V3-密集", ej3)]
    L += ["", "edit-v1-nq 精度（随机 50 条被接受的改动，种子 %d）：" % SEED, ""]
    for lab, ej in vs:
        v = N.verdicts(_jsonl(ej)) if ej.exists() and ej.stat().st_size else N.verdicts([])
        L.append("- %s：correct %d、incorrect %d、unknown %d；精度 %s。" % (lab, v["correct"], v["incorrect"], v["unknown"],
                                                                 "%.1f%%" % (100 * v["precision"]) if v["precision"] is not None else "—"))
    L.append("")
    # ------------------------------------------------ 5. downstream
    L += ["## 5. 下游（读者修正 + equiv-v1）", "",
          "评测：V4-cap1 补齐 dev / test / ext 全部任务（topN 10 五检索器，topN 20 SimpleGraph、ToG）；V4-cap3 只评 ext@10。"
          "其余 KG 行取最终报告的结果（`pooled.kg_rows` / `full_v3.kg_rows`，同一读者修正与 equiv-v1）；V2-保留合并 只有 dev@10，不列。", ""]
    D, res = downstream(down_ctx())
    L += D
    # ------------------------------------------------ 6. alignment, cost
    L += ["## 6. 向量对齐校验与费用", ""] + align_lines() + [""] + cost_lines()
    est = json.loads((OUT / "estimate.json").read_text(encoding="utf-8")) if (OUT / "estimate.json").exists() else None
    if est:
        L += ["第一轮运行前估计（两组）：$%.2f（下限 $%.2f，上限 $%.2f），约 %.1f 小时。" % (est["total"], est["total_low"], est["upper"], est["hours"]["total"]), ""]
    vol = refine_tables([r for r in rows4 if r[0] == GLAB[FULL]])[1] if RUNS else {}
    summ = ds_summary(sm, g4, vol.get(GLAB[FULL]), precision(FULL) if (OUT / FULL / "edit_judge.jsonl").exists() else None,
                      len(REC[FULL]) if FULL in REC else None, res)
    (OUT / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    return L

# ---------------------------------------------------------------- downstream (both datasets)
ORDER = {"2wiki": ["(F)", "(Q)", "N1", "N3", "(F)-缺陷", "V3-密集", "V4-cap3", "V4-cap1"], "hotpotqa": ["(Q)", "V4-cap1"]}
PAIRS = {"2wiki": [("V4-cap1", b) for b in ("V3-密集", "N3", "(F)-缺陷", "(F)", "(Q)", "N1")] + [("V4-cap3", "V4-cap1")],
         "hotpotqa": [("V4-cap1", "(Q)")]}
SETS = {"2wiki": [("ext 1447", ("ext",)), ("bench 1000（dev + test）", ("dev", "test"))], "hotpotqa": [("ext 536", ("ext",)), ("bench 944", ("bench",))]}


def topn_rts(t):
    import refine_downstream_paper_eval as PE
    import two_level_s3 as S3
    return list(PE.RETRIEVERS) if t == 10 else list(S3.TOPN_RETRIEVERS)


def v4_rows(cx, splits, t, skipped):
    """{label: corrected rows} of this run's groups that have every job of the splits done (reruns included) and post."""
    import batch_nq as N
    import pooled as P
    import retrieval_budget as RB
    from qcover.refine import guard_eval as GE
    out = {}
    for g in GROUPS:
        have = {(sp, tt) for sp, tt, _r in jobs(g)}
        if not all((sp, t) in have for sp in splits):
            skipped.append((GLAB[g], "未跑（只评 ext@10）"))
            continue
        dirs = [eval_dir(g, sp, t) for sp in splits]
        if not all(N.eval_ok(d) and not RB.needs_rerun(d, topn_rts(t)) for d in dirs):
            skipped.append((GLAB[g], "评测未完成"))
            continue
        if not P.done_post(post_root(), dirs):
            skipped.append((GLAB[g], "读者修正 / equiv-v1 未完成"))
            continue
        r = {}
        for sp, d in zip(splits, dirs):
            r.update(cx.corr(GE.read_results(d / "results.jsonl"), "%s %s@%d" % (g, sp, t)))
        out[GLAB[g]] = r
    return out


def down_ctx():
    """The final protocol's Ctx (every run's reader corrections and equiv-v1) plus this run's post store."""
    import batch_nq as N
    if DS == "2wiki":
        import full_v3 as FV
        cx = FV.ctx()
    else:
        import pooled as P
        cx = P.ctx()
    cx.fix.update(N.n1_fixes(post_root()))
    cx.jd.update(N.n1_judged(post_root()))
    return cx


def kg_rows_ds(cx, splits, t):
    """{label: rows} of the report's KGs (the earlier runs as the final reports) and the reasons of those left out."""
    sk = []
    if DS == "2wiki":
        import full_v3 as FV
        rows, skipped = FV.kg_rows(cx, splits, t)
    else:
        import pooled as P
        rows, skipped = P.kg_rows("hotpotqa", cx, splits, t)
    rows = {k: v for k, v in rows.items() if k == "original" or k in ORDER[DS]}
    rows.update(v4_rows(cx, splits, t, sk))
    return rows, [kv for kv in skipped if kv[0] in ORDER[DS]] + sk


def downstream(cx):
    """-> (report lines, {(set, topN): {label: (n, F1)}, (set, topN, a, b): compare}) of section 5."""
    import full_v3 as FV
    import pooled as P
    import retrieval_budget as RB
    order = ORDER[DS]
    blocks, res = [], {}
    for t in (10, 20):
        rt = topn_rts(t)
        for gname, splits in SETS[DS]:
            rows, skipped = kg_rows_ds(cx, splits, t)
            sc, sc0, fail = {}, {}, {}
            for k in ["original"] + order:
                if k in rows:
                    sc[k], _left, o, fail[k] = P.scores_dropped(rows[k], rt, cx.right(10) if t == 10 else None)
                    if o is not None:
                        sc0[k] = o
            blocks.append((t, rt, gname, sc, sc0, fail, dict(skipped)))
    labs = ["original"] + order
    L = ["逐题合并 = 每题对各检索器取平均（等权），只取全部检索器都有结果的题；Δ 为逐题差的均值（百分点），95%% 区间为 10000 次配对 bootstrap（种子 %d），"
         "p 为符号检验（差不为零的题）。topN 10 为五检索器，topN 20 为 SimpleGraph、ToG；F1 均为读者修正后的 F1（topN 10 另经 equiv-v1 判对，用于转移；"
         "topN 20 判对按 EM）。阅读调用失败（答案为 `[]`）的（题, 检索器）对：重跑至多 %d 轮，仍失败的从统计中剔除（不记 0 分）。" % (SEED, RB.MAX_RERUN), ""]
    head = "| KG | %s |" % " | ".join("%s · topN %d" % (b[2], b[0]) for b in blocks)
    sep = "|---|%s" % ("---|" * len(blocks))
    L += ["**主表 A：F1（逐题合并，题数）**", "", head, sep]
    for k in labs:
        cells = []
        for t, rt, gname, sc, _sc0, _fail, skipped in blocks:
            if k in sc:
                f1 = 100 * float(np.mean(list(P.pooled(sc[k], "f1").values())))
                cells.append("%.2f（%d）" % (f1, len(sc[k])))
                res.setdefault((gname, t), {})[k] = (len(sc[k]), f1)
            else:
                cells.append(skipped.get(k, "—"))
        L.append("| %s | %s |" % (k, " | ".join(cells)))
    L += ["", "**主表 B：Δ F1 相对 original（百分点，[95% 区间]）**", "", head, sep]
    for k in order:
        cells = []
        for t, rt, gname, sc, _sc0, _fail, skipped in blocks:
            if k in sc and "original" in sc:
                c = P.compare(sc[k], sc["original"], "f1", rt)
                res[(gname, t, k, "original")] = c
                cells.append("%+.2f [%+.2f, %+.2f]" % (c["mean"], c["lo"], c["hi"]))
            else:
                cells.append(skipped.get(k, "—"))
        L.append("| %s | %s |" % (k, " | ".join(cells)))
    L.append("")
    sec = 0
    for t, rt, gname, sc, sc0, fail, skipped in blocks:
        sec += 1
        L += ["### 5.%d %s，topN %d" % (sec, gname, t), "", "相对 original：", ""] + FV.CMP_HEAD
        for k in order:
            if k in sc and "original" in sc:
                L.append(FV.cmp_line(k, "original", P.compare(sc[k], sc["original"], "f1", rt)))
        prs = [(a, b) for a, b in PAIRS[DS] if a in sc and b in sc]
        L += ["", "组间比较（逐题配对，只取两边都进入统计的题）：", ""] + FV.CMP_HEAD
        for a, b in prs:
            c = P.compare(sc[a], sc[b], "f1", rt)
            res[(gname, t, a, b)] = c
            L.append(FV.cmp_line(a, b, c))
        L.append("")
        L += P.failure_lines(fail, sc, sc0, [(k, "original") for k in order if k in sc] + prs, ("f1",), rt)
        miss = ["%s（%s）" % (k, skipped[k]) for k in order if k not in sc and k in skipped]
        if miss:
            L += ["", "未列入：%s。" % "；".join(miss)]
        L.append("")
    L += ["本轮评测任务的失败调用重跑："]
    for g in GROUPS:
        for sp, t, _r in jobs(g):
            st = RB.rerun_state(eval_dir(g, sp, t)) if eval_dir(g, sp, t).exists() else {"rounds": []}
            L.append("- %s %s@%d：%s。" % (GLAB[g], sp, t, "；".join("第 %d 轮 %d 对 / %d 题" % (x["round"], x["pairs"], x["questions"]) for x in st["rounds"]) or "无失败调用"))
    L += ["", "阅读修正时找不到修正回复的输出数：%s。" % ("；".join("%s %d" % kv for kv in sorted(cx.missing.items()) if kv[1]) or "0"), ""]
    return L, res


# ---------------------------------------------------------------- money lines (both datasets)
def cost_lines():
    c = costs()
    names = dict(gen="出题（defect-gen-dense-v2）", check="defect-check-v1 抽查", refine="refine", old_fact="old_fact 判定", edit_judge="编辑判定（edit-v1-nq）",
                 eval="评测（含重跑）", post="读者修正 + equiv-v1（全部组、全部任务）")

    def lab(k):
        p = k.split(":")
        return names[p[0]] + ("（%s）" % " ".join([GLAB[p[1]]] + p[2:]) if len(p) > 1 else "")
    L = ["| 项 | 费用 |", "|---|---|"] + ["| %s | $%.4f |" % (lab(k), v) for k, v in c.items()]
    L += ["| **合计（本数据集，自第一轮起）** | **$%.4f** |" % sum(c.values()), ""]
    rs = round_spent()
    if rs is not None:
        r = json.loads(ROUND.read_text(encoding="utf-8"))
        L.append("第二轮（%s 起；守卫按两数据集合计，上限 $%.2f）：2wiki $%.4f，HotpotQA $%.4f，合计 $%.4f。" % (
            r["start"], r["limit"], rs.get("2wiki", 0.0), rs.get("hotpotqa", 0.0), sum(rs.values())))
    e2 = ROOT / "estimate_round2.json"
    if e2.exists():
        e = json.loads(e2.read_text(encoding="utf-8"))
        L.append("第二轮运行前估计：合计 $%.2f（上界 ×1.3 $%.2f），约 %.1f 小时；其中 2wiki $%.2f（%.1f 小时），HotpotQA $%.2f（%.1f 小时）。" % (
            e["total"], e["upper"], e["hours"], e["twowiki"]["total"], e["twowiki"]["hours"], e["hotpotqa"]["total"], e["hotpotqa"]["hours"]["total"]))
    tm = _jsonl(OUT / "timing.jsonl") if (OUT / "timing.jsonl").exists() else []
    if tm:
        L.append("实际耗时：%s。" % "；".join("%s %.2f 小时" % (t["stage"], t["seconds"] / 3600) for t in tm))
    L.append("")
    return L


# ---------------------------------------------------------------- HotpotQA report
def limits_of(g, s):
    """{batch key: edit limit} of a group without loading the passages (the deduplicated questions per region)."""
    n = Counter(str(q["region"]) for q in questions())
    return {"%s-r%d" % (g, r): limit(g, n.get(str(r), 0)) for r in s["regions"]}


def refine_rows(g, s, nq):
    """(label, edits, records, limits, questions) of a finished group."""
    recs, edits, _kg = load_run(rdir(g))
    return GLAB[g], edits, recs, limits_of(g, s), nq


def refine_tables(rows4):
    import action_v2 as A
    import dense_v3 as DV3
    L = ["| 组 | 题数 | 提出 | 被接受 | 新增边 | 同义无变化 | 关系合并 | 关系替换（old_fact） | 其他无变化 | 证据不符（率） | 达改动上限的批数 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab, edits, recs, lim, nq in rows4:
        c = A.edit_table(edits)
        nb = sum(1 for e in edits if e["status"] == "bad_evidence")
        L.append("| %s | %d | %d | %d | %d | %d | %d | %d | %d | %s | %d / %d |" % (
            lab, nq, c["proposed"], c["accepted"], c["insert:added"], c["insert:noop_synonym"], c["insert:merge"], c["insert:replace"], c["insert:noop"],
            pct(nb, c["proposed"]), DV3.at_limit(recs, lim), len(recs)))
    L += ["", "| 组 | replace 提出 | 被接受 | 其中：删旧写新 | 其中：新事实已在（只删旧） | old_not_wrong | 证据不符 | 旧三元组不在输入中 | 其他（各状态） |", "|---|---|---|---|---|---|---|---|---|"]
    for lab, edits, _recs, _lim, _nq in rows4:
        c = A.edit_table(edits)
        rp = [e for e in edits if e.get("op") == "replace"]
        oth = Counter(e["status"] for e in rp if e["status"] not in ("ok",) + A.REP_REJECT)
        L.append("| %s | %d | %d | %d | %d | %d | %d | %d | %s |" % (lab, len(rp), sum(1 for e in rp if e["status"] == "ok"), c["replace:replaced"], c["replace:replaced_existing"],
                                                                 c["replace!old_not_wrong"], c["replace!bad_evidence"], c["replace!old_not_in_input"],
                                                                 "，".join("%s %d" % kv for kv in oth.most_common()) or "0"))
    L += ["", "| 组 | 批数 | 上限之和 | 提出 | 每批提出（均值 / 中位数 / 最大） | 被接受 | 改动了 KG | 其中新增边 | 达上限的批数 |", "|---|---|---|---|---|---|---|---|---|"]
    vol = {}
    for lab, edits, recs, lim, _nq in rows4:
        per = Counter(e["batch"] for e in edits)
        pb = [per.get(r["qid"], 0) for r in recs]
        acc = [e for e in edits if e["status"] == "ok"]
        chg = [e for e in acc if e.get("outcome") in A.CHANGING]
        added = sum(1 for e in chg if "added" in (e.get("write_outcomes") or []) or e.get("outcome") == "added")
        vol[lab] = dict(batches=len(recs), proposed=len(edits), accepted=len(acc), changed=len(chg), added=added, at_limit=DV3.at_limit(recs, lim))
        L.append("| %s | %d | %d | %d | %.1f / %.0f / %d | %d | %d | %d | %d / %d |" % (
            lab, len(recs), sum(lim[r["qid"]] for r in recs), len(edits), np.mean(pb), np.median(pb), max(pb), len(acc), len(chg), added, vol[lab]["at_limit"], len(recs)))
    return L, vol


def precision(g):
    import batch_nq as N
    ej = OUT / g / "edit_judge.jsonl"
    return N.verdicts(_jsonl(ej) if ej.exists() and ej.stat().st_size else [])


def run_report_hotpot():
    s = sample()
    sm = summary(s)
    side = side_of(s)
    old_keys = {k for k, v in side.items() if v == "old"}
    g4 = gen_stats(gen_dir())
    g4o = gen_stats(gen_dir(), old_keys)
    g4n = gen_stats(gen_dir(), {k for k, v in side.items() if v == "new"})
    L = ["# V4-密集（V4-cap1）：HotpotQA", "",
         "代码：`experiments/dense_v4.py`（DQ_SETTING=hotpotqa；refine 阶段同 `experiments/action_v2.py`，组 V4d）；结果在 `runs/dense_v4/hotpotqa/`（git 忽略）。只列数字，不作结论。", "",
         "配置与 2wiki 的 V4-cap1 相同，只换数据集参数：",
         "- 区域：HotpotQA 的 (F) 区域（中枢阈值 10，第一层 B* = 55：954 个区域，%d 个有负载）；第二层 b = 5 小组（CERT 混合划分），锚点按 group_anchor（k = 1、r = 0，排除中枢与字面值），无可选锚点的小组跳过。" % sm["regions"],
         "- 出题：defect-gen-dense-v2，DeepSeek V4.1 Flash（DeepInfra），每小组一次调用，输出上限 16384 token；不设出题门（全部有三元组的小组）。「原有」= 锚点出到过合格 (F) 单事实题的小组，「新加入」= 其余。",
         "- 段落：锚点的焦点段落在前（按小组顺序），再接按标题实体分到该区域的段落，1500 词截断。",
         "- 出题后：同一小组内逐字去重（忽略大小写，保留第一道）。",
         "- refine：batch-v3-direct，写入规则同 V4-cap1（同义判重为无变化、replace 经 old_fact 校验、不同关系按旧规则合并）；批次 = 区域（按序累积）；只传去重后的问题文本；改动上限 min(120, max(30, n))，n = 该批去重后的题数。",
         "- 对照：original 与 (Q)（bench 驱动逐条 refine，944 题），取最终报告的结果（未重跑）。", "",
         "## 0. 小组与段落", "", "| 量 | 数 |", "|---|---|",
         "| 有三元组的 b = 5 小组 | %d |" % sm["with_triples"],
         "| 无可选锚点（跳过） | %d |" % sm["skipped_no_anchor"],
         "| 出题小组 | %d（原有 %d，新加入 %d） |" % (sm["groups"], sm["old"], sm["new"]),
         "| 原有小组的焦点段落按 batch_full 规则重算后与其 (F) 题一致 | %d / %d |" % (sm["checks"].get("old_focus_same", 0), sm["old"]),
         "| 没有焦点段落的小组 | %d |" % sm["checks"].get("no_focus_passage", 0),
         "| 区域（批） | %d |" % sm["regions"],
         "| 段落与 (F)-缺陷 抽样（defect_q）相同的区域 / 有变化的区域 | %d / %d |" % (sm["checks"].get("passages_as_v3", 0), sm["checks"].get("passages_changed", 0)),
         "| 1500 词截断掉的段落 | %d |" % sm["passages_left_out"], ""]
    L += ["## 1. 出题", "", "| 项 | 全部（%d 组） | 原有（%d 组） | 新加入（%d 组） |" % (g4["groups"], g4o["groups"], g4n["groups"]), "|---|---|---|---|",
          "| 调用（未命中缓存、成功） / 输入 / 输出 token | %d / %d / %d | | |" % (g4["calls"], g4["tin"], g4["tout"]),
          "| 费用 | $%.4f | | |" % g4["usd"],
          "| 调用失败的小组 | %d | %d | %d |" % (g4["failed"], g4o["failed"], g4n["failed"]),
          "| 完全没有输出的小组 | %d | %d | %d |" % (g4["no_output"], g4o["no_output"], g4n["no_output"]),
          "| 只标「无缺陷」的小组 | %d | %d | %d |" % (g4["none_only"], g4o["none_only"], g4n["none_only"]),
          "| 输出被截断的小组 | %d | %d | %d |" % (g4["cut"], g4o["cut"], g4n["cut"]),
          "| 题数（去重前） | %d | %d | %d |" % (g4["q"], g4o["q"], g4n["q"]),
          "| 组内重复（去重删掉） | %s | %s | %s |" % (pct(g4["dup"], g4["q"]), pct(g4o["dup"], g4o["q"]), pct(g4n["dup"], g4n["q"])),
          "| 题数（去重后） | %d | %d | %d |" % (g4["q_dedup"], g4o["q_dedup"], g4n["q_dedup"]),
          "| 去重后：missing / wrong / none | %s | %s | %s |" % tuple("%d / %d / %d" % (x["defect"]["missing"], x["defect"]["wrong"], x["defect"]["none"]) for x in (g4, g4o, g4n)),
          "| 每小组题数 去重前（最小 / 中位数 / 均值 / p90 / 最大） | %s | %s | %s |" % (dist(g4["per0"]), dist(g4o["per0"]), dist(g4n["per0"])),
          "| 每小组题数 去重后 | %s | %s | %s |" % (dist(g4["per1"]), dist(g4o["per1"]), dist(g4n["per1"])), ""]
    L += ["## 2. 覆盖", "", "| 组 | 有三元组的小组 | 出到题的小组（去重后 ≥ 1 题） |", "|---|---|---|",
          "| V4-cap1 | %d | %s |" % (sm["with_triples"], pct(g4["with_q"], sm["with_triples"])),
          "| 其中原有 / 新加入 | %d / %d | %s / %s |" % (g4o["groups"], g4n["groups"], pct(g4o["with_q"], g4o["groups"]), pct(g4n["with_q"], g4n["groups"])), ""]
    chk = _jsonl(gen_dir() / "check.jsonl") if (gen_dir() / "check.jsonl").exists() else []
    ck = {sd: [x for x in chk if x["side"] == sd] for sd in ("old", "new")}
    L += ["## 3. 缺陷题抽查（defect-check-v1，原有 / 新加入各随机 %d 道缺陷题，种子 %d）" % (CHECK_N, SEED), "",
          "| 侧 | missing | wrong | gives | 无法解析 | 判真率（missing 或 wrong） |", "|---|---|---|---|---|---|"]
    for sd, lab in (("old", "原有"), ("new", "新加入")):
        x = ck[sd]
        L.append("| %s | %d | %d | %d | %d | %s |" % (lab, sum(v["verdict"] == "missing" for v in x), sum(v["verdict"] == "wrong" for v in x),
                                                   sum(v["verdict"] == "gives" for v in x), sum(v["verdict"] is None for v in x), pct(sum(v["verdict"] in DEFECT for v in x), len(x))))
    L.append("")
    L += ["## 4. refine 统计", ""]
    vol, prec = {}, None
    if (rdir(FULL) / "summary.json").exists():
        rows4 = [refine_rows(FULL, s, g4["q_dedup"])]
        T, vol = refine_tables(rows4)
        prec = precision(FULL)
        L += T + ["", "达改动上限 = 该批提出的改动数 ≥ 该批的改动上限。", "",
                  "edit-v1-nq 精度（随机 50 条被接受的改动，种子 %d）：correct %d、incorrect %d、unknown %d；精度 %s。" % (
                      SEED, prec["correct"], prec["incorrect"], prec["unknown"], "%.1f%%" % (100 * prec["precision"]) if prec["precision"] is not None else "—"), "",
                  "dev 证据补回：不适用。HotpotQA 的题目只有 supporting_facts（句子），没有 2wiki 那样的 evidence 三元组，2wiki 的规则（dev 原本缺失、refine 后存在的 evidence 事实）在 HotpotQA 上无法计算。", ""]
    else:
        L += ["refine 未完成。", ""]
    L += ["## 5. 下游（original / (Q) / V4-cap1；读者修正 + equiv-v1）", ""]
    D, res = downstream(down_ctx())
    L += D
    L += ["## 6. 向量对齐校验与费用", ""] + align_lines() + [""] + cost_lines()
    summ = ds_summary(sm, g4, vol.get(GLAB[FULL]), prec, None, res)
    (OUT / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    L += both_table(json.loads((ROOT / "summary.json").read_text(encoding="utf-8")) if (ROOT / "summary.json").exists() else None, summ)
    return L


def align_lines():
    L = []
    for g in GROUPS:
        a = OUT / g / "alignment.json"
        if a.exists():
            x = json.loads(a.read_text(encoding="utf-8"))
            L.append("- %s 向量对齐校验：edge_list %d、向量行 %d、faiss %d、KG 关系边 %d，edge_list 与 KG 一致 %s；新增 / 改动边 %d 条，与编码器重算向量的最大绝对差 %.2e；%s。" % (
                GLAB[g], x["edge_list"], x["rows"], x["faiss"], x["kg_relation_edges"], x["list_equals_kg"], x["changed"], x["max_abs_diff"], "通过" if x["ok"] else "未通过"))
        if (rdir(g) / "summary.json").exists():
            recs = load_run(rdir(g))[0]
            L.append("- %s refine 调用 %d 次（缓存 %d），输入 / 输出 token %d / %d；截断 %d 次，解析重试 %d 次，解析失败的批 %d。" % (
                GLAB[g], sum(r["llm_calls"] for r in recs), sum(r["llm_cached"] for r in recs), sum(r["prompt_tokens"] for r in recs), sum(r["completion_tokens"] for r in recs),
                sum(r.get("llm_truncated", 0) for r in recs), sum(r.get("llm_parse_failed", 0) for r in recs), sum(1 for r in recs if r["parse_status"] != "ok")))
    return L


# ---------------------------------------------------------------- the two datasets side by side
def ds_summary(sm, g4, vol, prec, dev_rec, res):
    """V4-cap1's numbers of this dataset for the side-by-side table (summary.json under OUT)."""
    def cmp(gname, t, b):
        c = res.get((gname, t, "V4-cap1", b))
        return None if c is None else dict(n=c["n"], mean=c["mean"], lo=c["lo"], hi=c["hi"])
    down = {}
    for gname, _splits in SETS[DS]:
        for t in (10, 20):
            f = res.get((gname, t), {})
            down["%s@%d" % (gname.split("（")[0], t)] = dict(f1_original=f.get("original", (None, None))[1], f1_v4=f.get("V4-cap1", (None, None))[1],
                                                           vs_original=cmp(gname, t, "original"), vs_q=cmp(gname, t, "(Q)"))
    c = costs()
    cap1 = sum(v for k, v in c.items() if k.split(":")[0] in ("gen", "check", "post") or (":" in k and k.split(":")[1] == FULL))
    return dict(dataset=DS, with_triples=sm["with_triples"], groups=sm["groups"], old=sm["old"], new=sm["new"], with_q=g4["with_q"], q=g4["q"], q_dedup=g4["q_dedup"],
                dup=g4["dup"], cut=g4["cut"], no_output=g4["no_output"], none_only=g4["none_only"], refine=vol, precision=None if prec is None else prec["precision"],
                dev_recovered=dev_rec, down=down, usd_cap1_chain=cap1)


def both_table(w, h):
    """The two datasets' V4-cap1 side by side (w: 2wiki's summary.json, h: HotpotQA's)."""
    def g(x, *ks):
        for k in ks:
            if x is None or not isinstance(x, dict) or x.get(k) is None:
                return None
            x = x[k]
        return x

    def num(x, *ks, f="%d"):
        v = g(x, *ks)
        return "—" if v is None else f % v

    def dd(x, key, which):
        c = g(x, "down", key, which)
        return "—" if c is None else "%+.2f [%+.2f, %+.2f]（%d 题）" % (c["mean"], c["lo"], c["hi"], c["n"])
    L = ["## 7. 两数据集并列（V4-cap1）", "", "| 项 | 2wiki | HotpotQA |", "|---|---|---|"]
    L += ["| 有三元组的小组 / 出题小组（原有 + 新加入） | %s / %s（%s + %s） | %s / %s（%s + %s） |" % tuple(num(x, k) for x in (w, h) for k in ("with_triples", "groups", "old", "new")),
          "| 出到题的小组（覆盖） | %s | %s |" % tuple(pct(x["with_q"], x["with_triples"]) if x else "—" for x in (w, h)),
          "| 题数 去重前 / 去重后 | %s / %s | %s / %s |" % tuple(num(x, k) for x in (w, h) for k in ("q", "q_dedup")),
          "| 组内重复 | %s | %s |" % tuple(pct(x["dup"], x["q"]) if x else "—" for x in (w, h)),
          "| 截断 / 无输出 / 只标无缺陷的小组 | %s / %s / %s | %s / %s / %s |" % tuple(num(x, k) for x in (w, h) for k in ("cut", "no_output", "none_only")),
          "| refine 批数 | %s | %s |" % tuple(num(x, "refine", "batches") for x in (w, h)),
          "| refine 提出 / 被接受 / 改动了 KG / 其中新增边 | %s / %s / %s / %s | %s / %s / %s / %s |" % tuple(num(x, "refine", k) for x in (w, h) for k in ("proposed", "accepted", "changed", "added")),
          "| 达改动上限的批数 | %s | %s |" % tuple(num(x, "refine", "at_limit") for x in (w, h)),
          "| edit-v1-nq 精度（50 条） | %s | %s |" % tuple("—" if g(x, "precision") is None else "%.1f%%" % (100 * x["precision"]) for x in (w, h)),
          "| dev 证据补回 | %s | 不适用 |" % num(w, "dev_recovered")]
    keys = ([("ext 1447@10", "ext 536@10", "ext topN 10"), ("bench 1000@10", "bench 944@10", "bench topN 10"),
             ("ext 1447@20", "ext 536@20", "ext topN 20"), ("bench 1000@20", "bench 944@20", "bench topN 20")])
    for kw, kh, lab in keys:
        L.append("| %s：F1 original → V4-cap1 | %s → %s | %s → %s |" % (lab, num(w, "down", kw, "f1_original", f="%.2f"), num(w, "down", kw, "f1_v4", f="%.2f"),
                                                                      num(h, "down", kh, "f1_original", f="%.2f"), num(h, "down", kh, "f1_v4", f="%.2f")))
        L.append("| %s：V4-cap1 − original | %s | %s |" % (lab, dd(w, kw, "vs_original"), dd(h, kh, "vs_original")))
        L.append("| %s：V4-cap1 − (Q) | %s | %s |" % (lab, dd(w, kw, "vs_q"), dd(h, kh, "vs_q")))
    L += ["| V4-cap1 链路费用（出题、抽查、refine、old_fact、编辑判定、评测、读者修正；2wiki 的出题与读者修正为两组共用、全额计入） | %s | %s |" % tuple(
        num(x, "usd_cap1_chain", f="$%.4f") for x in (w, h)), "",
          "2wiki：ext 1447，bench 1000（dev + test）；HotpotQA：ext 536，bench 944。2wiki 一列取自 `reports/dense_v4/2wiki.md` 生成时写下的数字（`runs/dense_v4/summary.json`）。", ""]
    return L


def report():
    import chain_check as C
    os.environ.setdefault("QCOVER_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with C.NetGuard() as g:
        L = run_report() if DS == "2wiki" else run_report_hotpot()
    L += ["生成本报告时的联网连接尝试：%d 次。" % g.calls, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / ("%s.md" % DS)).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
