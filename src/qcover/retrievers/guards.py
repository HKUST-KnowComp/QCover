"""Argument checks qcover's retriever wrappers apply before calling third-party code."""
from __future__ import annotations


def check_topn(topN, index_size):
    """1 <= topN <= index_size, else ValueError.

    The vendored atlas_rag SimpleGraphRetriever passes faiss's -1 ("no hit",
    returned when topN exceeds the index size) through its bounds check and
    returns edge_list[-1] again (third_party/atlas_rag_min/README.md). The
    vendored code is not edited; qcover refuses such calls instead.
    """
    if isinstance(topN, bool) or not isinstance(topN, int):
        raise TypeError("topN must be an int, got %r" % (topN,))
    if topN < 1:
        raise ValueError("topN must be >= 1, got %d" % topN)
    if topN > index_size:
        raise ValueError("topN=%d exceeds the index size %d" % (topN, index_size))
