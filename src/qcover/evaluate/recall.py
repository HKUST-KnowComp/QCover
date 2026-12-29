"""Region-level recall and the paired comparisons between question sets.

    union_recall     share of a region's triples retrieved by at least one of
                     the given questions, per retriever
    region_recall    union_recall per region over the records a filter keeps
    split_design     the main questions of the split design, per region
    paired           per-retriever paired comparison of two region -> recall
                     maps (means, medians, better / worse counts, Wilcoxon p)
    weighted_recall  recall averaged with region triple counts as weights

Legacy source: REAfiner cheap_probes/exp4_analyze.py (region_recall,
paired_table) and exp4_followup.py (split_design, union_recall, paired).
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import stats

from qcover import config


def retrievers():
    return tuple(config.default()["evaluate"]["retrievers"])


def union_recall(rows, ids, retr=None):
    retr = retr or retrievers()
    E = set(ids)
    out = {}
    for k in retr:
        got = set()
        for r in rows:
            got |= set(r["retrieved_ids"][k])
        out[k] = len(got & E) / len(E) if E else 0.0
    out["n_questions"] = len(rows)
    return out


def region_recall(recs, region_ids, keep, retr=None):
    """{(source, region): {retriever: recall, n_questions}} over ok records
    that `keep(record)` selects; `region_ids` maps a region to its triple ids."""
    retr = retr or retrievers()
    by_region, counted = defaultdict(lambda: defaultdict(set)), Counter()
    for r in recs:
        if r["eval_status"] != "ok" or not keep(r):
            continue
        key = (r["source"], r["region"])
        counted[key] += 1
        for k in retr:
            by_region[key][k] |= set(r["retrieved_ids"][k])
    out = {}
    for key, per in by_region.items():
        E = set(region_ids[key])
        out[key] = {k: len(per[k] & E) / len(E) for k in retr}
        out[key]["n_questions"] = counted[key]
    return out


def split_design(recs, groups):
    """{region: [main records]} of the split design, and which regions use it.

    A region with a multi-anchor group uses the split arm (one anchor per
    call); a region whose groups are single anchors keeps the anchor arm --
    there the two arms are the same prompt."""
    use_split = {k: any(len(x) > 1 for x in g["groups"]) for k, g in groups.items()}
    out = defaultdict(list)
    for r in recs:
        if r["eval_status"] != "ok" or not r["is_main"]:
            continue
        key = (r["source"], r["region"])
        if r["mode"] == ("split" if use_split.get(key) else "anchor"):
            out[key].append(r)
    return out, use_split


def paired(name_a, a, name_b, b, keys, retr=None):
    retr = retr or retrievers()
    rows = []
    for k in retr:
        x = np.array([a[key][k] for key in keys])
        y = np.array([b[key][k] for key in keys])
        d = y - x
        try:
            p = stats.wilcoxon(x, y).pvalue
        except ValueError:                          # all differences zero
            p = float("nan")
        rows.append(dict(comparison="%s -> %s" % (name_a, name_b), retriever=k, n=len(keys),
                         mean_a=x.mean(), median_a=float(np.median(x)),
                         mean_b=y.mean(), median_b=float(np.median(y)),
                         mean_diff=d.mean(), median_diff=float(np.median(d)),
                         n_better=int((d > 1e-9).sum()), n_worse=int((d < -1e-9).sum()),
                         wilcoxon_p=p))
    return pd.DataFrame(rows)


def weighted_recall(recall_by_region, weights, retr=None):
    """[{retriever, weighted_recall, unweighted_recall}] over the regions in
    `weights` ({region: triple count})."""
    retr = retr or retrievers()
    keys = list(weights)
    w = np.array([weights[k] for k in keys], dtype=float)
    rows = []
    for k in retr:
        v = np.array([recall_by_region[key][k] for key in keys])
        rows.append(dict(retriever=k, weighted_recall=float((v * w).sum() / w.sum()),
                         unweighted_recall=float(v.mean())))
    return pd.DataFrame(rows)
