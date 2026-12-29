"""What retrieval scoring needs about the KG and about one region.

RetrievalContext   the 口径-A graph, the retrieval data (KG, edge_list, faiss
                   index), per-edge bookkeeping aligned with edge_list, the
                   shared CachingEncoder and retriever D. Built from explicit
                   inputs; no LLM, no API call unless the encoder makes one.
Region             one region's vertex set, the triples scored as "the region"
                   (E), its induced graph, BFS distances from it, and adjacent
                   regions -- under an explicit label array.

Legacy source: REAfiner cheap_probes/exp2_run.Probe (retrieval part, region_info)
and exp4_retrieve.RegionCtx. The legacy Probe mutated `p.label` to switch
between partitions; here the labels travel with the Region.
"""
from __future__ import annotations

from dataclasses import dataclass

import faiss
import networkx as nx
import numpy as np
import scipy.sparse as sp

from qcover import config
from qcover.retrievers.encoders import CachingEncoder
from qcover.retrievers.simple import GraphRetrieverD


class RetrievalContext:
    def __init__(self, graph, data, encoder, h_rel):
        """`graph`: qcover Graph (A, node_ids, names, meta) of the same KG as
        `data` (qcover.io.data.load_retrieval_data); `h_rel`: bool mask of the
        relation hubs (touches_type_hub); `encoder`: any .encode(texts, query_type)."""
        self.A, self.node_ids, self.names = graph[0], graph[1], graph[2]
        self.pos = {nid: i for i, nid in enumerate(self.node_ids)}
        self.h_rel = np.asarray(h_rel, dtype=bool)
        self.Abin = (self.A > 0).astype(np.float64).tocsr()

        self.encoder = CachingEncoder(encoder)
        self.KG = data["KG"]
        self.edge_list = data["edge_list"]
        self.index = data["edge_faiss_index"]
        if self.index.ntotal != len(self.edge_list):
            raise RuntimeError("edge index ntotal %d != edge_list %d"
                               % (self.index.ntotal, len(self.edge_list)))
        if data.get("edge_faiss_id_to_list_idx"):
            raise RuntimeError("a faiss id map is present -- the KG has been modified")
        self.D = GraphRetrieverD(dict(data), self.encoder)
        self.topN_D = int(config.default()["retrievers"]["D"]["topN"])
        self.metric = ("inner_product" if self.index.metric_type == faiss.METRIC_INNER_PRODUCT
                       else "l2")

        n_e = len(self.edge_list)
        self.e_u = np.empty(n_e, dtype=np.int64)
        self.e_v = np.empty(n_e, dtype=np.int64)
        self.e_rel, self.e_head, self.e_tail, self.e_str = [], [], [], []
        for i, (u, v) in enumerate(self.edge_list):
            self.e_u[i], self.e_v[i] = self.pos[u], self.pos[v]
            rel = self.KG.edges[(u, v)]["relation"]
            h, t = self.KG.nodes[u]["id"], self.KG.nodes[v]["id"]
            self.e_rel.append(rel)
            self.e_head.append(h)
            self.e_tail.append(t)
            self.e_str.append("%s  %s  %s" % (h, rel, t))
        self.e_self = self.e_u == self.e_v

    def rank_all(self, question):
        """Full dense ranking on the shared query vector: (ids, sim_of, rank_of)."""
        emb = self.encoder.encode([question], query_type="edge")
        D_, I_ = self.index.search(np.asarray(emb, dtype=np.float32), self.index.ntotal)
        ids, scores = I_[0], D_[0]
        sim = scores if self.metric == "inner_product" else -scores
        rank_of = np.empty(len(ids), dtype=np.int64)
        rank_of[ids] = np.arange(1, len(ids) + 1)
        sim_of = np.empty(len(ids), dtype=np.float64)
        sim_of[ids] = sim
        return ids, sim_of, rank_of


@dataclass
class Region:
    region: int
    labels: np.ndarray
    S: np.ndarray                  # global vertex ids, ascending
    in_S: np.ndarray
    eidx: list                     # edge_list positions scored as the region's triples
    G: nx.Graph
    dist: np.ndarray               # hop distance from S to every vertex (inf: unreachable)
    adj_regions: set

    @classmethod
    def build(cls, ctx: RetrievalContext, region, labels, eidx=None):
        """`eidx` -- the triples the generator was shown (exp4: induced edges +
        hub triples). None: the induced Relation edges, self-loops excluded
        (exp2's E[S])."""
        labels = np.asarray(labels)
        S = np.flatnonzero(labels == region).astype(np.int64)
        in_S = np.zeros(ctx.A.shape[0], dtype=bool)
        in_S[S] = True
        if eidx is None:
            eidx = np.flatnonzero(in_S[ctx.e_u] & in_S[ctx.e_v] & ~ctx.e_self)
        eidx = sorted(int(e) for e in eidx)
        G = nx.Graph()
        G.add_nodes_from(S.tolist())
        sub = ctx.Abin[S][:, S].tocoo()
        G.add_edges_from((int(S[a]), int(S[b])) for a, b in zip(sub.row, sub.col) if a < b)
        d = sp.csgraph.shortest_path(ctx.Abin, indices=S, unweighted=True, directed=False)
        dist = d.min(axis=0)
        nbr = np.asarray(ctx.Abin[S].sum(axis=0)).ravel() > 0
        adj = set(labels[nbr & ~in_S].tolist())
        return cls(int(region), labels, S, in_S, eidx, G, dist, adj)
