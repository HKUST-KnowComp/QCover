"""F / E100 (DeepRefine @ ecd53ce) and D (vendored atlas_rag SimpleGraphRetriever),
with per-triple provenance and metrics.

    encoders     live API encoder (env / .env only), CachingEncoder, ReplayEncoder
    context      RetrievalContext (KG, index, per-edge bookkeeping, D) and Region
    simple       retriever D, behind qcover's topN guard (guards.check_topn)
    deeprefine   retrievers F and E on a pinned DeepRefine instance (_pins)
    describe     describe_R: per-triple categories and metrics for one R(q)
    retrieve     retrieve_one: F / E / D for one question against one region
    mentions     text_mentions_entity (exact, word-bounded, any text)

    from qcover.retrievers.context import Region, RetrievalContext
    from qcover.retrievers.deeprefine import DeepRefineRetrievers
    from qcover.retrievers.retrieve import retrieve_one
    ctx = RetrievalContext(graph, data, sentence_encoder_from_env(), h_rel)
    rt = DeepRefineRetrievers(ctx, data)
    rec = retrieve_one(ctx, rt, Region.build(ctx, r, labels, eidx=shown_ids), question)

Entity-mention detection used here is `text_mentions_entity` (exact,
word-bounded, any text); it is deliberately separate from the generation-side
`question_mentions_anchor` in qcover.generate (docs/open_questions.md, OQ-1).

Legacy source: cheap_probes/exp2_run.py (Probe, CachingEncoder, mentions),
exp2_retrieve.py (Retrievers, describe_R), exp4_retrieve.py (RegionCtx,
retrieve_one).
"""
