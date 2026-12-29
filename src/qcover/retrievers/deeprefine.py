"""Retrievers F and E: DeepRefine's own methods, called on a DeepRefine instance
(pinned @ ecd53ce, on the vendored atlas_rag -- qcover.retrievers._pins).

    F  stepwise retrieval with the LLM answerability judgement removed, all
       max_hops steps run: step 1 = dense top base_top_k; later steps keep the
       context and add the 1-hop neighbourhood of its entities ranked by query
       similarity up to the step cap, then fill globally if it runs short.
    E  _collect_query_candidate_triples(retrieve_topk, one_hop_sample_size=m):
       dense top-k plus the <= m most similar triples of their 1-hop subgraph.

Provenance: F wraps `_prune_subgraph_embd` on the instance to attribute each
added triple to the pool that returned it; E re-derives its two parts with the
same calls and scorer and insists they reproduce the function's output.

Legacy source: REAfiner cheap_probes/exp2_retrieve.Retrievers.
"""
from __future__ import annotations

import numpy as np

from qcover import config
from qcover.retrievers._pins import load_deeprefine


def settings():
    return config.default()["retrievers"]


class DeepRefineRetrievers:
    def __init__(self, ctx, data):
        s = settings()
        DeepRefine = load_deeprefine().DeepRefine
        self.ctx = ctx
        self.caps = list(s["F"]["caps"])
        self.e_topk = int(s["E"]["retrieve_topk"])
        # a shallow copy: DeepRefine adds id-map tables and reassigns data["KG"]
        # to a filtered COPY of the graph; the caller's data dict stays untouched
        self.dr = DeepRefine(data=dict(data), sentence_encoder=ctx.encoder,
                             llm_generator=None, base_top_k=int(s["F"]["base_top_k"]),
                             max_hops=int(s["F"]["max_hops"]),
                             max_triple_num=int(s["F"]["max_triple_num"]),
                             max_triple_num_by_step=list(self.caps))
        if self.dr.edge_list is not ctx.edge_list and list(self.dr.edge_list) != list(ctx.edge_list):
            raise RuntimeError("DeepRefine sees a different edge_list")
        self.pair_to_e = {(u, v): i for i, (u, v) in enumerate(ctx.edge_list)}
        self.name_to_node = self.dr.node_id_to_attr_id
        self._prune_log = None
        inner = self.dr._prune_subgraph_embd

        def logged(subgraph_triples, query, max_triple_cap=None):
            out = inner(subgraph_triples, query, max_triple_cap=max_triple_cap)
            if self._prune_log is not None:
                self._prune_log.append(list(out))
            return out

        self.dr._prune_subgraph_embd = logged

    def to_edge(self, triple_str):
        """"head  relation  tail" -> edge_list position (None if unknown)."""
        parts = triple_str.split("  ", 2)
        if len(parts) != 3:
            return None
        u = self.name_to_node.get(parts[0].strip())
        v = self.name_to_node.get(parts[2].strip())
        return self.pair_to_e.get((u, v))

    def run_F(self, query):
        """-> (steps, final sorted_context, stop_reason)."""
        dr = self.dr
        steps, sorted_context = [], []
        stop_reason = "ran_all_steps"
        for step in range(1, dr.max_hops + 1):
            previous = set(sorted_context)
            self._prune_log = []
            if step == 1:
                topn1 = min(dr.base_top_k, dr._max_triples_at_step(1))
                sorted_context, _ = dr.retriever.retrieve(query, topN=topn1)
                sorted_context = dr._sanitize_context_list(sorted_context)
                added = list(sorted_context)
                pools = [("dense_topk", added)]
            else:
                cap = dr._max_triples_at_step(step)
                sorted_context, added = dr._expand_sorted_context_monotonic(
                    query=query, sorted_context=sorted_context, cap=cap)
                sorted_context = dr._sanitize_context_list(sorted_context)
                added = dr._sanitize_context_list(added)
                # the scorer is called for the local pool, then (if room
                # remains) for the global pool -- in that order
                names = ["local_1hop", "global_fill"]
                pools = [(names[i], lst) for i, lst in enumerate(self._prune_log)]
            self._prune_log = None
            steps.append(dict(step=step, cap=dr._max_triples_at_step(step),
                              added=added, pools=pools, size=len(sorted_context)))
            if step > 1 and not added and len(sorted_context) <= len(previous):
                stop_reason = "no_new_triples_at_step_%d" % step    # structural, not LLM
                break
        return steps, sorted_context, stop_reason

    def run_E(self, query, m):
        """-> (candidate set, dense top-k set, {triple: 1-hop rank}, 1-hop subgraph size)."""
        dr = self.dr
        k = self.e_topk
        cand = dr._collect_query_candidate_triples(query=query, retrieve_topk=k,
                                                   one_hop_sample_size=m, use_score_cache=True)
        topk, _ = dr.retriever.retrieve(query, topN=k)
        topk = dr._sanitize_context_list(topk)
        nodes = sorted({x for t in topk for x in (t.split("  ")[0], t.split("  ")[2])})
        sub = dr._construct_subgraph([self.name_to_node.get(n, n) for n in nodes], num_hop=1)
        hop_triples = sorted({named for u, v, d in sub.edges(data=True)
                              for named in [dr._named_triple_from_edge(u, v, d.get("relation", ""))]
                              if named is not None})
        scores = dr._get_or_compute_edge_scores(query)
        scored = []
        for s, r, o in hop_triples:
            e = self.pair_to_e.get((self.name_to_node.get(s, s), self.name_to_node.get(o, o)))
            scored.append((float(scores[e]) if e is not None else -np.inf, s, r, o))
        scored.sort(key=lambda x: x[0], reverse=True)
        picked = ["%s  %s  %s" % (s, r, o) for _, s, r, o in scored[:m]]
        rebuilt = set(dr._sanitize_context_list(list(set(topk) | set(picked))))
        if rebuilt != cand:
            raise RuntimeError("E(m=%d) provenance does not reproduce the coverage function "
                               "(%d vs %d triples)" % (m, len(rebuilt), len(cand)))
        hop_rank = {t: i + 1 for i, t in enumerate(picked)}
        return cand, set(topk), hop_rank, len(hop_triples)
