"""Per-triple provenance and metrics for one retrieved set R(q) against one region.

Categories of a retrieved triple (u, v):
    own              in the region's scored triple set E
    cut_of_region    one endpoint in S (overflow through a cut edge)
    adjacent_region  an endpoint in a region adjacent to S
    far              anything else
    self_loop        u == v

Legacy source: REAfiner cheap_probes/exp2_retrieve.describe_R.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from qcover.retrievers.mentions import text_mentions_entity


def mentioned_anchors(ctx, region, question, rule=None):
    """Region vertices the question names, and the hop distance from the
    nearest of them to every vertex.

    `rule` -- qcover.mentions: "fuzzy" (default, new results) or "exact"
    (REAfiner exp2/exp4). The candidates are the region's entities; a vertex
    counts when its name is mentioned (two vertices with one name both count)."""
    from qcover.mentions import anchors_mentioned
    names = [ctx.names[i] for i in region.S]
    hit = set(anchors_mentioned(question, list(dict.fromkeys(names)), rule=rule))
    anchors = [int(i) for i, nm in zip(region.S, names) if nm in hit]
    dAnc = (sp.csgraph.shortest_path(ctx.Abin, indices=anchors, unweighted=True,
                                     directed=False).min(axis=0)
            if anchors else np.full(ctx.A.shape[0], np.inf))
    return anchors, dAnc


def describe_R(ctx, region, question, anchors, dAnc, sim_of, rank_of, R_items,
               mention_rule="exact"):
    """R_items: [(edge_list_idx, provenance dict)] in retrieval order.
    Returns (per-triple records, set R, metrics).

    Matching follows "question text fuzzy, KG text exact" (OQ-1):
      contains_query_entity  does the QUESTION name the triple's head or tail?
                             `mention_rule` (qcover.mentions) with the two
                             endpoint names as the candidate set; under a
                             non-exact rule the exact verdict is kept alongside
                             as contains_query_entity_exact
      anchor_names_in_text   does an anchor's name occur in the TRIPLE's own
                             "head relation tail" text -- always exact
    The default "exact" is REAfiner exp2/exp4's record, field for field."""
    from qcover.mentions import anchors_mentioned
    cqe_cache = {}

    def names_question_entity(h, t):
        key = (h, t)
        if key not in cqe_cache:
            cands = list(dict.fromkeys([h, t]))
            fuzzy = bool(anchors_mentioned(question, cands, rule=mention_rule))
            exact = bool(text_mentions_entity(question, h) or text_mentions_entity(question, t))
            cqe_cache[key] = (fuzzy, exact)
        return cqe_cache[key]

    in_S, labels, dist = region.in_S, region.labels, region.dist
    anchor_set = set(anchors)
    anchor_names = [ctx.names[i] for i in anchors]
    E = set(int(i) for i in region.eidx)
    items, R = [], []
    for e, prov in R_items:
        e = int(e)
        R.append(e)
        u, v = int(ctx.e_u[e]), int(ctx.e_v[e])
        if ctx.e_self[e]:
            cat = "self_loop"
        elif e in E:
            cat = "own"
        elif in_S[u] or in_S[v]:
            cat = "cut_of_region"
        elif (labels[u] in region.adj_regions) or (labels[v] in region.adj_regions):
            cat = "adjacent_region"
        else:
            cat = "far"
        gd = float(min(dist[u], dist[v]))
        da = float(min(dAnc[u], dAnc[v]))
        text = "%s %s %s" % (ctx.e_head[e], ctx.e_rel[e], ctx.e_tail[e])
        items.append(dict(
            **prov, edge_list_idx=e,
            head=ctx.e_head[e], relation=ctx.e_rel[e], tail=ctx.e_tail[e],
            dense_similarity=float(sim_of[e]), dense_global_rank=int(rank_of[e]),
            head_region=int(labels[u]), tail_region=int(labels[v]), category=cat,
            bucket=("own" if cat == "own" else
                    "adjacent" if cat in ("cut_of_region", "adjacent_region") else
                    "far" if cat == "far" else "self_loop"),
            graph_dist_from_region=int(gd) if np.isfinite(gd) else None,
            same_component_as_region=bool(np.isfinite(gd)),
            touches_type_hub=bool(ctx.h_rel[u] or ctx.h_rel[v]),
            contains_query_entity=(names_question_entity(ctx.e_head[e], ctx.e_tail[e])[1]
                                   if mention_rule == "exact" else
                                   names_question_entity(ctx.e_head[e], ctx.e_tail[e])[0]),
            anchor_names_in_text=[a for a in anchor_names if text_mentions_entity(text, a)],
            directly_connected_to_anchor=bool(u in anchor_set or v in anchor_set),
            dist_to_nearest_anchor=int(da) if np.isfinite(da) else None,
        ))
        if mention_rule != "exact":
            items[-1]["contains_query_entity_exact"] =                 names_question_entity(ctx.e_head[e], ctx.e_tail[e])[1]
    Rs = set(R)
    inter = len(Rs & E)
    miss = (len(E - Rs) / len(E)) if E else None
    delta = len(Rs - E)
    ovf = [x for x in items if x["category"] != "own"]
    m = dict(
        n_retrieved=len(Rs), n_region=len(E), n_intersection=inter,
        jaccard=inter / len(Rs | E) if (Rs | E) else 0.0,
        jaccard_ceiling=(min(len(E), len(Rs)) / max(len(E), len(Rs))) if E and Rs else 0.0,
        recall=(1.0 - miss) if miss is not None else None, miss_rate=miss,
        precision=(inter / len(Rs)) if Rs else None,
        overflow=delta, overflow_rel_R=(delta / len(Rs)) if Rs else None,
        overflow_breakdown=dict(
            cut_of_region=sum(x["category"] == "cut_of_region" for x in ovf),
            adjacent_region=sum(x["category"] == "adjacent_region" for x in ovf),
            far=sum(x["category"] == "far" for x in ovf),
            self_loop=sum(x["category"] == "self_loop" for x in ovf),
            touches_type_hub=sum(x["touches_type_hub"] for x in ovf),
            directly_connected_to_anchor=sum(x["directly_connected_to_anchor"] for x in ovf)),
    )
    m["jaccard_normalized"] = (m["jaccard"] / m["jaccard_ceiling"]) if m["jaccard_ceiling"] else None
    return items, Rs, m
