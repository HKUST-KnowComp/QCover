"""Writes to a DeepRefine instance's KB by node key, with the KG, edge_list / node_list, the embedding rows, the two faiss
indexes (IndexIDMap) and the id -> position maps aligned after every write (kb-agent-v2's diff sync).

Each primitive does what DeepRefine's own write does for that step, addressed by key (DeepRefine's _insert_edge /
_delete_edge resolve names, which cannot address one of two nodes sharing a display name; _insert_edge also keeps an
existing pair's relation silently):

  add_edge     new nodes as _insert_edge adds them (type entity, file_id: the other end's, else None; a node row encoded
               from the name with query_type="node", its faiss id = max + 1, node_id_to_attr_id; entity_to_id gets the
               name), then the edge (relation, type Relation), its row encoded from "s relation o" as the precompute (no
               query type, normalize_embeddings=False -- single_edge.DocSideEdges), L2-normalised into the edge index
               under max id + 1, edge_list / edge_embeddings appended, the edge-score cache extended
  del_edge     _delete_edge: the faiss id of the edge's position removed, later positions shifted down, the row and the
               edge_list entry deleted, the edge-score cache invalidated
  set_rel      single_edge._se_set_relation: the KG attribute, the row re-encoded, the same faiss id removed and added
               again (edge_list unchanged)
  add_node     the node part of add_edge
  remove_node  the node part of _replace_node (deeprefine.py L1858-1892): the node, its faiss id, later positions shifted,
               the row and the node_list entry; node_id_to_attr_id entries naming it dropped
Every primitive is logged (op, args, outcome, node / edge counts before and after, seconds, embed_s); take() returns and
clears the log.
"""
from __future__ import annotations

import time

import numpy as np


class AlignedKB:
    def __init__(self, dr):
        self.dr, self.g, self.e2i = dr, dr.kg, dr.entity_to_id
        self._writes = []

    # ---------------------------------------------------------------- names and keys
    def key_of(self, name):
        """DeepRefine's key for a name (_get_node_id without minting)."""
        from qcover.refine.kb_diff import entity_key
        return self.e2i.get(name) or entity_key(name)

    def name(self, key):
        return str(self.g.nodes[key].get("id", key))

    def take(self):
        out, self._writes = self._writes, []
        return out

    # ---------------------------------------------------------------- logging, encoding
    def _embed_s(self):
        st = getattr(self.dr.sentence_encoder, "stats", None)
        return float(st["seconds"]) if st is not None else 0.0

    def _logged(self, op, args, outcome, fn):
        g = self.g
        w = dict(op=op, args=[str(a) for a in args], nodes_before=g.number_of_nodes(), edges_before=g.number_of_edges())
        t0, e0 = time.monotonic(), self._embed_s()
        fn()
        w.update(ok=True, outcome=outcome, nodes_after=g.number_of_nodes(), edges_after=g.number_of_edges(),
                 seconds=round(time.monotonic() - t0, 4), embed_s=round(self._embed_s() - e0, 4), effects=[])
        self._writes.append(w)

    def _enc(self, texts, **kw):
        out = self.dr.sentence_encoder.encode(texts, **kw)
        try:
            import torch
            if isinstance(out, torch.Tensor):
                out = out.cpu().numpy()
        except ImportError:  # pragma: no cover
            pass
        return np.asarray(out)

    def edge_text(self, u, v, rel=None):
        return "%s %s %s" % (self.name(u), self.g.edges[u, v]["relation"] if rel is None else rel, self.name(v))

    def warm(self, edge_texts, node_names):
        """Encode a region's new edge texts and node names in one call each (the cache then serves the writes)."""
        if edge_texts:
            self._enc(list(dict.fromkeys(edge_texts)), normalize_embeddings=False)
        if node_names:
            self._enc(list(dict.fromkeys(node_names)), query_type="node")

    def _sync(self):
        dr = self.dr
        for k in ("edge_list", "node_list", "edge_embeddings", "node_embeddings", "node_faiss_index", "edge_faiss_index",
                  "edge_faiss_id_to_list_idx", "node_faiss_id_to_list_idx"):
            dr.data[k] = getattr(dr, k)
        dr.data["KG"] = dr.kg
        r = getattr(dr, "retriever", None)
        if r is not None:
            for k in ("edge_list", "node_list", "edge_faiss_index", "node_faiss_index", "edge_faiss_id_to_list_idx",
                      "node_faiss_id_to_list_idx"):
                setattr(r, k, getattr(dr, k))
            r.KG = dr.kg

    def _new_nodes(self, pairs):
        import faiss
        dr = self.dr
        if not pairs:
            return
        emb = self._enc([nm for _k, nm in pairs], query_type="node")
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)
        vec = emb.astype("float32").copy()
        faiss.normalize_L2(vec)
        nxt = max(dr.node_faiss_id_to_list_idx.keys()) + 1 if dr.node_faiss_id_to_list_idx else 0
        start = len(dr.node_list)
        ids = np.arange(nxt, nxt + len(pairs), dtype=np.int64)
        dr.node_list.extend(k for k, _nm in pairs)
        dr.node_embeddings.extend(row.copy() for row in emb)
        dr.node_faiss_index.add_with_ids(vec, ids)
        for i, f in enumerate(ids):
            dr.node_faiss_id_to_list_idx[int(f)] = start + i
        for k, nm in pairs:
            dr.node_id_to_attr_id[nm] = k

    def _row(self, text):
        return self._enc(text, normalize_embeddings=False).reshape(-1)

    # ---------------------------------------------------------------- primitives
    def inherit(self, new_key, old_key):
        """A node about to be created takes another node's passage link (a rename)."""
        self.dr.node_id_to_file_id[new_key] = self.dr.node_id_to_file_id.get(old_key)

    def add_edge(self, u, v, s_name, rel, o_name):
        self._logged("insert_edge", (s_name, rel, o_name), "added", lambda: self._add_edge(u, v, s_name, rel, o_name))

    def _add_edge(self, u, v, s_name, rel, o_name):
        import faiss
        dr, g = self.dr, self.g
        if g.has_edge(u, v):
            raise RuntimeError("kb_api: edge already present")
        new = []
        for k, nm, other in ((u, s_name, v), (v, o_name, u)):
            if k not in dr.node_id_to_file_id:
                dr.node_id_to_file_id[k] = dr.node_id_to_file_id.get(other)
            if k not in g:
                g.add_node(k, id=nm, type="entity", file_id=dr.node_id_to_file_id[k])
                self.e2i.setdefault(nm, k)
                new.append((k, nm))
        g.add_edge(u, v, relation=rel, type="Relation")
        emb = self._row(self.edge_text(u, v))
        vec = emb.astype("float32").reshape(1, -1).copy()
        faiss.normalize_L2(vec)
        fid = max(dr.edge_faiss_id_to_list_idx.keys()) + 1 if dr.edge_faiss_id_to_list_idx else 0
        dr.edge_list.append((u, v))
        dr.edge_embeddings.append(emb)
        dr._append_cached_edge_score(emb)
        dr.edge_faiss_index.add_with_ids(vec, np.array([fid], dtype=np.int64))
        dr.edge_faiss_id_to_list_idx[fid] = len(dr.edge_list) - 1
        self._new_nodes(new)
        self._sync()

    def del_edge(self, u, v):
        self._logged("delete_edge", (self.name(u), self.g.edges[u, v].get("relation", ""), self.name(v)), "deleted",
                     lambda: self._del_edge(u, v))

    def _del_edge(self, u, v):
        dr = self.dr
        i = dr.edge_list.index((u, v))
        fid = next(f for f, j in dr.edge_faiss_id_to_list_idx.items() if j == i)
        self.g.remove_edge(u, v)
        dr.edge_faiss_index.remove_ids(np.array([fid], dtype=np.int64))
        del dr.edge_faiss_id_to_list_idx[fid]
        for f, j in dr.edge_faiss_id_to_list_idx.items():
            if j > i:
                dr.edge_faiss_id_to_list_idx[f] = j - 1
        del dr.edge_list[i]
        del dr.edge_embeddings[i]
        dr._invalidate_edge_score_cache()
        self._sync()

    def set_rel(self, u, v, rel):
        self._logged("set_relation", (self.name(u), rel, self.name(v)), "set", lambda: self._set_rel(u, v, rel))

    def _set_rel(self, u, v, rel):
        import faiss
        dr = self.dr
        i = dr.edge_list.index((u, v))
        fid = next(f for f, j in dr.edge_faiss_id_to_list_idx.items() if j == i)
        self.g.edges[u, v]["relation"] = rel
        emb = self._row(self.edge_text(u, v))
        vec = emb.astype("float32").reshape(1, -1).copy()
        faiss.normalize_L2(vec)
        dr.edge_embeddings[i] = emb
        dr.edge_faiss_index.remove_ids(np.array([fid], dtype=np.int64))
        dr.edge_faiss_index.add_with_ids(vec, np.array([fid], dtype=np.int64))
        dr._invalidate_edge_score_cache()
        self._sync()

    def add_node(self, key, name):
        def add():
            dr = self.dr
            dr.node_id_to_file_id.setdefault(key, None)
            self.g.add_node(key, id=name, type="entity", file_id=dr.node_id_to_file_id[key])
            self.e2i.setdefault(name, key)
            self._new_nodes([(key, name)])
            self._sync()
        self._logged("add_node", (name,), "added_node", add)

    def remove_node(self, key):
        self._logged("remove_node", (self.name(key),), "removed_node", lambda: self._remove_node(key))

    def _remove_node(self, key):
        dr = self.dr
        if self.g.degree(key):
            raise RuntimeError("kb_api: a node with edges cannot be removed")
        self.g.remove_node(key)
        i = dr.node_list.index(key)
        fid = next(f for f, j in dr.node_faiss_id_to_list_idx.items() if j == i)
        dr.node_faiss_index.remove_ids(np.array([fid], dtype=np.int64))
        del dr.node_faiss_id_to_list_idx[fid]
        for f, j in dr.node_faiss_id_to_list_idx.items():
            if j > i:
                dr.node_faiss_id_to_list_idx[f] = j - 1
        del dr.node_list[i]
        del dr.node_embeddings[i]
        for nm in [nm for nm, k in dr.node_id_to_attr_id.items() if k == key]:
            del dr.node_id_to_attr_id[nm]
        self._sync()

    # ---------------------------------------------------------------- checks
    def verify_edges(self, pairs):
        """For edges (u, v) just written: the row equals the encoding of the edge's text (the cache replays it) and the
        edge's own vector finds its edge_list position first (or a row equal to its own: another edge with the same text,
        counted in self_top1_tie). -> dict(checked, row_ok, self_top1_ok, self_top1_tie, max_abs_diff)."""
        import faiss
        dr = self.dr
        pos = {e: i for i, e in enumerate(dr.edge_list)}
        out = dict(checked=0, row_ok=0, self_top1_ok=0, self_top1_tie=0, max_abs_diff=0.0)
        for u, v in pairs:
            if (u, v) not in pos:
                continue
            i = pos[(u, v)]
            row = np.asarray(dr.edge_embeddings[i], dtype=np.float32).reshape(-1)
            want = self._row(self.edge_text(u, v)).astype(np.float32)
            d = float(np.max(np.abs(row - want))) if row.shape == want.shape else float("inf")
            out["checked"] += 1
            out["row_ok"] += d <= 1e-6
            out["max_abs_diff"] = max(out["max_abs_diff"], d)
            q = want.reshape(1, -1).copy()
            faiss.normalize_L2(q)
            _d, ids = dr.edge_faiss_index.search(q, 1)
            j = dr.edge_faiss_id_to_list_idx.get(int(ids[0][0]))
            if j == i:
                out["self_top1_ok"] += 1
            elif j is not None and np.allclose(np.asarray(dr.edge_embeddings[j], dtype=np.float32).reshape(-1), row, atol=1e-6):
                out["self_top1_ok"] += 1
                out["self_top1_tie"] += 1
        return out


def illegal_pattern():
    """The regex DeepRefine's _safe_sanitize removes (deeprefine._ILLEGAL_XML_RE)."""
    from qcover.retrievers._pins import load_deeprefine
    return load_deeprefine()._ILLEGAL_XML_RE.pattern


def check_alignment(dr):
    """Structural consistency of a live DeepRefine instance (state.check's rules, without a snapshot) -> dict."""
    kg, el, nl = dr.kg, dr.edge_list, dr.node_list
    kg_edges = set(kg.edges())
    em, nm = dr.edge_faiss_id_to_list_idx, dr.node_faiss_id_to_list_idx
    out = dict(edge_list=len(el), kg_edges=len(kg_edges), edge_list_not_in_kg=sum(1 for e in el if tuple(e) not in kg_edges),
               kg_edges_not_in_edge_list=len(kg_edges - {tuple(e) for e in el}), edge_list_duplicates=len(el) - len(set(map(tuple, el))),
               edge_rows_vs_list=len(dr.edge_embeddings) - len(el), edge_index_vs_list=int(dr.edge_faiss_index.ntotal) - len(el),
               edge_map_vs_list=len(em) - len(el), edge_map_positions_ok=sorted(em.values()) == list(range(len(el))),
               node_list=len(nl), kg_nodes=kg.number_of_nodes(), node_list_not_in_kg=sum(1 for n in nl if n not in kg),
               kg_nodes_not_in_node_list=len(set(kg.nodes) - set(nl)), node_rows_vs_list=len(dr.node_embeddings) - len(nl),
               node_index_vs_list=int(dr.node_faiss_index.ntotal) - len(nl), node_map_positions_ok=sorted(nm.values()) == list(range(len(nl))))
    out["consistent"] = all(out[k] == 0 for k in ("edge_list_not_in_kg", "kg_edges_not_in_edge_list", "edge_list_duplicates",
                                                  "edge_rows_vs_list", "edge_index_vs_list", "edge_map_vs_list", "node_list_not_in_kg",
                                                  "node_rows_vs_list", "node_index_vs_list")) \
        and out["edge_map_positions_ok"] and out["node_map_positions_ok"]
    return out
