"""Per-region summaries of a question set, correlations, failure diagnosis.

    region_summary      per region: planned and mentioned anchor coverage (the
                        mentioned anchors are the union over the region's
                        questions -- region recall is a union too), with the
                        exact-rule versions alongside, and the union recall
    correlations        planned / mentioned coverage vs region recall
    diagnose_failures   the regions with the lowest recall of one retriever,
                        classified, with their missed triples and each one's
                        hop distance to the nearest mentioned anchor

Legacy source: REAfiner cheap_probes/exp4_followup.py (sections 2 and 5).
"""
from __future__ import annotations

import pandas as pd
from scipy import stats

from qcover import config
from qcover.evaluate.recall import retrievers, union_recall
from qcover.mentions import anchors_mentioned


def region_summary(questions_by_region, groups, regions, anchors_of, rule=None, retr=None):
    """One row per region.

    questions_by_region  {(source, region): [records]} (each has `question`
                         and `anchors`, the group's planned anchors, and
                         `retrieved_ids`)
    groups               {(source, region): anchor_groups record}
    regions              {(source, region): export record} (ids, size_bin, position)
    anchors_of           {(source, region): RegionAnchors}
    """
    retr = retr or retrievers()
    rows = []
    for key in sorted(questions_by_region):
        qs, g, reg, ra = questions_by_region[key], groups[key], regions[key], anchors_of[key]
        planned = sorted({a for x in g["groups"] for a in x})
        ment, ment_x = set(), set()
        for r in qs:
            ment |= set(anchors_mentioned(r["question"], r["anchors"], rule=rule))
            ment_x |= set(anchors_mentioned(r["question"], r["anchors"], rule="exact"))
        ment, ment_x = sorted(ment), sorted(ment_x)
        rec = union_recall(qs, reg["ids"], retr)
        rows.append(dict(
            source=key[0], region=key[1], triples=len(reg["ids"]),
            size_bin=reg["size_bin"], position=reg["position"], n_questions=rec["n_questions"],
            plan_r0=ra.cov(planned, 0), plan_r1=ra.cov(planned, 1),
            ment_r0=ra.cov(ment, 0), ment_r1=ra.cov(ment, 1),
            n_anchors=len(planned), n_mentioned=len(ment),
            **{("recall_%s" % k): rec[k] for k in retr},
            ment_exact_r0=ra.cov(ment_x, 0), ment_exact_r1=ra.cov(ment_x, 1),
            n_mentioned_exact=len(ment_x),
            mentioned=ment, mentioned_exact=ment_x))
    return pd.DataFrame(rows)


def correlations(reg, measures=("plan_r0", "plan_r1", "ment_r0", "ment_r1",
                                "ment_exact_r0", "ment_exact_r1"), retr=None):
    retr = retr or retrievers()
    rows = []
    for scope, sub in (("all", reg), ("cert60", reg[reg.source == "cert60"]),
                       ("exp2_50", reg[reg.source == "exp2_50"])):
        for measure in measures:
            for k in retr:
                x, y = sub[measure], sub["recall_%s" % k]
                pr, sr = stats.pearsonr(x, y), stats.spearmanr(x, y)
                rows.append(dict(scope=scope, measure=measure, retriever=k, n=len(sub),
                                 pearson=pr[0], pearson_p=pr[1],
                                 spearman=sr[0], spearman_p=sr[1]))
    return pd.DataFrame(rows)


CAUSES = ("planned coverage too low", "anchors not mentioned", "mentioned but not retrieved")


def classify(plan_r0, ment_r0, plan_min=None, slack=None):
    s = config.default()["evaluate"]
    plan_min = s["plan_min"] if plan_min is None else plan_min
    slack = s["mention_slack"] if slack is None else slack
    if plan_r0 < plan_min - 1e-9:
        return CAUSES[0]
    if ment_r0 < plan_r0 - slack:
        return CAUSES[1]
    return CAUSES[2]


def diagnose_failures(reg, questions_by_region, regions, anchors_of, retriever="F", n=10):
    """(diagnosis rows, missed-triple rows) for the n regions with the lowest
    recall of `retriever`, classified on plan_r0 / ment_r0."""
    worst = reg.sort_values("recall_%s" % retriever).head(n)
    diag, missed = [], []
    for row in worst.itertuples():
        key = (row.source, row.region)
        ra, by_id = anchors_of[key], regions[key]["by_id"]
        got = set()
        for r in questions_by_region[key]:
            got |= set(r["retrieved_ids"][retriever])
        missing = sorted(set(regions[key]["ids"]) - got)
        dist = ra.distances(row.mentioned)
        cause = classify(row.plan_r0, row.ment_r0)
        for e in missing:
            tr = by_id[e]
            d = [dist[loc] for loc in (ra.local_of(tr["head"]), ra.local_of(tr["tail"]))
                 if loc is not None and loc in dist]
            missed.append(dict(source=row.source, region=row.region, cause=cause,
                               edge_list_idx=e,
                               triple="%s | %s | %s" % (tr["head"], tr["relation"], tr["tail"]),
                               dist_to_mentioned_anchor=min(d) if d else None))
        diag.append(dict(source=row.source, region=row.region, triples=row.triples,
                         n_questions=row.n_questions, plan_r0=row.plan_r0, plan_r1=row.plan_r1,
                         ment_r0=row.ment_r0, ment_r1=row.ment_r1,
                         **{("recall_%s" % k): getattr(row, "recall_%s" % k)
                            for k in retrievers()},
                         n_missing=len(missing), cause=cause))
    return pd.DataFrame(diag), pd.DataFrame(missed)


def region_records(rows):
    """Export records -> {(source, region): record + ids + by_id}."""
    out = {}
    for d in rows:
        d = dict(d)
        items = [tr for key in ("triples", "hub_triples") for tr in d[key]
                 if tr["edge_list_idx"] is not None]
        d["ids"] = sorted({tr["edge_list_idx"] for tr in items})
        d["by_id"] = {tr["edge_list_idx"]: tr for tr in items}
        out[(d["source"], d["region"])] = d
    return out
