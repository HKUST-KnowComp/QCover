"""KG refinement with DeepRefine, isolated and logged.

    state     snapshots of a refined KG: save / load / restore / diff / check, MANIFEST
    llm       RefineLLM: DeepRefine's generate_response() through qcover's call cache
    runner    RefineRun: copy the source, kg_before, refine queries in order
              (cumulative, one instance), checkpoints, kg_after, changes, export
    export    a snapshot as retrieval data with contiguous faiss ids
    passages  the source passages of a query (support triples -> file_id -> text_dict)
    rag_eval  DeepRefine's own QA evaluation (AutoSchemaKG atlas_rag RAGBenchmark),
              run in a separate process on any exported KG

DeepRefine itself is the pinned submodule (qcover.retrievers._pins) and is
not modified; the source KG and retrieval data are never written.
"""
