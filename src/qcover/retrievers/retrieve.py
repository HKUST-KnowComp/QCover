"""F / E / D for one question against one region, with per-triple provenance.

The record matches REAfiner exp4's `retrieve_one` output field for field
(tests/parity/test_retrievers_parity.py): mentioned_region_entities,
unmapped_triples, retrievers {F, E<m>..., D: params / retrieval / metrics},
retrieved_ids.

Legacy source: REAfiner cheap_probes/exp4_retrieve.retrieve_one.
"""
from __future__ import annotations

from qcover.retrievers.describe import describe_R, mentioned_anchors


def retrieve_one(ctx, rt, region, question, e_sizes=None, mention_rule=None):
    """`ctx` RetrievalContext, `rt` DeepRefineRetrievers on the same data,
    `region` Region. `e_sizes` defaults to config retrievers.E.one_hop_sample_sizes.

    `mention_rule` (qcover.mentions; default config mentions.rule = "fuzzy")
    decides every question-text match: which region entities count as the
    question's anchors (`mentioned_region_entities`, `dist_to_nearest_anchor`,
    `directly_connected_to_anchor`, the anchor list behind
    `anchor_names_in_text`) and `contains_query_entity`. Names inside a
    triple's own text are matched exactly. With "exact" the record is REAfiner
    exp4's, field for field; otherwise it also carries `mention_rule` and, for
    the sensitivity analysis, `mentioned_region_entities_exact` and per triple
    `contains_query_entity_exact`."""
    from qcover.mentions import default_rule
    mention_rule = mention_rule or default_rule()
    if e_sizes is None:
        from qcover.retrievers.deeprefine import settings
        e_sizes = list(settings()["E"]["one_hop_sample_sizes"])
    ids, sim_of, rank_of = ctx.rank_all(question)
    anchors, dAnc = mentioned_anchors(ctx, region, question, rule=mention_rule)
    out, unmapped = {}, {}

    # ---- F
    steps, final_ctx, stop_reason = rt.run_F(question)
    F_items, seen = [], set()
    for st in steps:
        lookup = {}
        for pool, lst in st["pools"]:
            for k, t in enumerate(lst, 1):
                lookup.setdefault(t, (pool, k))
        for t in st["added"]:
            e = rt.to_edge(t)
            if e is None:
                unmapped.setdefault("F", []).append(t)
                continue
            if e in seen:
                continue
            seen.add(e)
            pool, k = lookup.get(t, ("unattributed", None))
            F_items.append((e, dict(stage=pool, step=st["step"],
                                    hop_round=st["step"] - 1, rank_in_pool=k)))
    final_edges = {rt.to_edge(t) for t in final_ctx} - {None}
    if final_edges != seen:
        raise RuntimeError("F provenance (%d) does not match DeepRefine's final context (%d)"
                           % (len(seen), len(final_edges)))
    items, Rs, metrics = describe_R(ctx, region, question, anchors, dAnc, sim_of, rank_of, F_items,
                                    mention_rule)
    out["F"] = dict(params=dict(caps=list(rt.caps), stop_reason=stop_reason),
                    retrieval=items, metrics=metrics, _R=Rs)

    # ---- E(m)
    for m_ in e_sizes:
        cand_set, topk_set, hop_rank, n_hop = rt.run_E(question, m_)
        E_items = []
        for t in sorted(cand_set, key=lambda t: (t not in topk_set, hop_rank.get(t, 10 ** 9))):
            e = rt.to_edge(t)
            if e is None:
                unmapped.setdefault("E%d" % m_, []).append(t)
                continue
            E_items.append((e, dict(stage="dense_topk" if t in topk_set else "one_hop_sample",
                                    rank_in_one_hop=hop_rank.get(t),
                                    hop_round=0 if t in topk_set else 1)))
        items, Rs, metrics = describe_R(ctx, region, question, anchors, dAnc, sim_of, rank_of,
                                        E_items, mention_rule)
        out["E%d" % m_] = dict(params=dict(one_hop_sample_size=m_, one_hop_subgraph_triples=n_hop),
                               retrieval=items, metrics=metrics, _R=Rs)

    # ---- D
    topN = ctx.topN_D
    strings, _ = ctx.D.retrieve(question, topN)
    top = ids[:topN]
    if [ctx.e_str[i] for i in top] != list(strings):
        raise RuntimeError("D: instrumented top-%d differs from SimpleGraphRetriever" % topN)
    D_items = [(int(e), dict(stage="dense_topk", hop_round=0, rank_in_pool=k))
               for k, e in enumerate(top, 1)]
    items, Rs, metrics = describe_R(ctx, region, question, anchors, dAnc, sim_of, rank_of, D_items,
                                    mention_rule)
    out["D"] = dict(params=dict(topN=topN), retrieval=items, metrics=metrics, _R=Rs)

    retrieved_by = {k: sorted(int(e) for e in out[k]["_R"]) for k in out}
    for k in out:
        del out[k]["_R"]
    rec = dict(mentioned_region_entities=[ctx.names[i] for i in anchors],
               unmapped_triples=unmapped, retrievers=out, retrieved_ids=retrieved_by)
    if mention_rule != "exact":
        exact, _ = mentioned_anchors(ctx, region, question, rule="exact")
        rec = dict(mention_rule=mention_rule, **rec,
                   mentioned_region_entities_exact=[ctx.names[i] for i in exact])
    return rec
