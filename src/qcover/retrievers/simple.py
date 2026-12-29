"""Retriever D: atlas_rag's SimpleGraphRetriever (vendored, fixed copy), with
qcover's argument checks in front of it."""
from __future__ import annotations

from qcover.retrievers.guards import check_topn


class GraphRetrieverD:
    """Top-N edges by embedding similarity, as `head  relation  tail` strings.

    `data` needs KG, node_list, edge_list, node_faiss_index and edge_faiss_index
    (qcover.io.data.load_retrieval_data). topN must lie in [1, index size].
    """

    def __init__(self, data, sentence_encoder, llm_generator=None):
        from atlas_rag_min.retriever.simple_retriever import SimpleGraphRetriever
        self.index_size = int(data["edge_faiss_index"].ntotal)
        self._inner = SimpleGraphRetriever(llm_generator, sentence_encoder, data)

    def retrieve(self, query, topN):
        check_topn(topN, self.index_size)
        return self._inner.retrieve(query, topN=topN)
