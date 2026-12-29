"""One edge per entity pair: a DeepRefine subclass whose _insert_edge updates the relation of an existing edge.

DeepRefine's own _insert_edge adds nothing when the (subject, object) pair already has an
edge, whatever the relation (and does not touch edge_list or the edge's vector then). The
subclass made by single_edge_class() keeps that behaviour except when the pair has an edge
with a different relation:
  replace  the existing relation is wrong according to the passages of this refine call
           (`is_wrong(question, (s, old, o), passages)` -> True): the relation becomes the
           proposed one
  merge    otherwise: the relation becomes "old; proposed"
  noop     the proposed relation is already one of the edge's ("; "-separated) relations
In both changing cases the KG edge's relation, the edge's row in edge_embeddings (the
encoder on "s relation o") and its vector in the edge faiss index (removed and added again
under the same id) are updated in place, so edge_list, the faiss id -> position map and
every count stay as they were; the per-query edge-score cache is invalidated. Every such
decision is appended to `relation_updates`.

Edge text is encoded the way the original edges were (no query_type, so no query prefix;
normalize_embeddings=False). DeepRefine's _insert_edge asks for query_type="edge", the
query side (deeprefine.py:1691): such a vector does not rank with the precomputed ones, so
the new edge is under-retrieved and a filtered fact maps to another edge. DocSideEdges
corrects that call. No DeepRefine code is changed; refine() is wrapped only to remember the
question and passages.

Source passage of a new node: DeepRefine copies the other end's file_id. `_se_source` (a file_id, or a function
(name, relation, other end's name) -> file_id), set by the caller around a write, replaces it for the nodes that write
creates (qcover.refine.node_source has the rules); None keeps the copy.
"""
from __future__ import annotations

import hashlib

import numpy as np


def _rel_norm(r):
    return " ".join(str(r or "").lower().split())


def passage_text(c):
    """One original_chunk entry as a passage string: a 2Wiki / HotpotQA context entry [title, [sentences]] becomes
    "title: sentences"; anything else str()."""
    if isinstance(c, (list, tuple)) and len(c) >= 2 and isinstance(c[1], list):
        return "%s: %s" % (c[0], " ".join(str(s) for s in c[1]))
    return str(c)


class DocSideEdges:
    """The sentence encoder as DeepRefine's _insert_edge should see it: query_type="edge" (an edge's text there) encodes
    like the precompute; any other call passes through."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def encode(self, texts, query_type=None, **kw):
        if query_type == "edge":
            return self._inner.encode(texts, normalize_embeddings=False)
        return self._inner.encode(texts, query_type=query_type, **kw)


def single_edge_class(base, is_wrong, insert_only=False, rewrite_existing=True, context_sources=False):
    """base: DeepRefine's class; is_wrong(question, (s, old relation, o), passages [str]) -> bool.
    insert_only: _delete_edge and _replace_node do nothing (each call is appended to
    `dropped_writes`), so only inserts and relation updates reach the KG.
    rewrite_existing: False gives DeepRefine's own insert on a pair that already has an edge (nothing
    changes, is_wrong is never asked); only the vector of a new edge is still encoded as DocSideEdges says.
    context_sources (DeepRefine's own per-question refine, whose edits cite no passage): a node refine() creates gets its
    source among the question's context passages (node_source.context_source)."""
    import faiss

    from qcover.refine import node_source as NS

    class SingleEdgeRefine(base):
        relation_updates: list
        _se_source = None

        if insert_only:
            def _delete_edge(self, sub, obj):
                self.__dict__.setdefault("dropped_writes", []).append(dict(op="delete_edge", args=[str(sub), str(obj)]))

            def _replace_node(self, old_entity, new_entity):
                self.__dict__.setdefault("dropped_writes", []).append(dict(op="replace_node",
                                                                           args=[str(old_entity), str(new_entity)]))
        else:
            def _replace_node(self, old_entity, new_entity):
                """A renamed node keeps the replaced node's passages."""
                rule = self._se_source
                if rule is not None:
                    self._se_source = getattr(self, "node_id_to_file_id", {}).get(self._se_key(old_entity)[0]) or rule
                try:
                    return super()._replace_node(old_entity, new_entity)
                finally:
                    self._se_source = rule

        def refine(self, query, original_chunk=None, apply_actions=True):
            self._se_query = query or ""
            chunk = original_chunk if isinstance(original_chunk, (list, tuple)) else ([original_chunk] if original_chunk else [])
            self._se_passages = [passage_text(c) for c in chunk]
            if context_sources:
                if not hasattr(self, "_se_text_index"):
                    self._se_text_index = NS.text_index(self.data["text_dict"])
                ids, text = NS.context_passages(original_chunk, self._se_text_index), self.data["text_dict"]
                self._se_source = lambda name, rel, other: NS.context_source(name, rel, other, ids, text)[0]
            return super().refine(query, original_chunk=original_chunk, apply_actions=apply_actions)

        def _se_set_sources(self, fresh, rel):
            """fresh: [(node key, name, other end's name)] the write was about to create."""
            for n, name, other in fresh if self._se_source is not None else ():
                fid = self._se_source(name, rel, other) if callable(self._se_source) else self._se_source
                if fid and n in self.kg.nodes:
                    self.kg.nodes[n]["file_id"] = self.node_id_to_file_id[n] = fid

        def _se_key(self, name):
            r = self._resolve_entity_arg(name)
            if r is None:
                return None, None
            if self._looks_like_internal_id(r):
                return (r if r in self.kg.nodes else None), r
            return self.entity_to_id.get(r) or hashlib.sha256((r + "_entity").encode("utf-8")).hexdigest(), r

        def _insert_edge(self, sub, rel, obj):
            if not hasattr(self, "relation_updates"):
                self.relation_updates = []
            (u, s_name), (v, o_name) = self._se_key(sub), self._se_key(obj)
            if not rewrite_existing or u is None or v is None or not self.kg.has_edge(u, v):
                known = getattr(self, "node_id_to_file_id", {})
                fresh = [(n, a, b) for n, a, b in ((u, s_name, o_name), (v, o_name, s_name)) if n is not None and n not in self.kg.nodes and n not in known]
                enc, self.sentence_encoder = self.sentence_encoder, DocSideEdges(self.sentence_encoder)
                try:
                    out = super()._insert_edge(sub, rel, obj)
                finally:
                    self.sentence_encoder = enc
                self._se_set_sources(fresh, rel)
                return out
            old = str(self.kg.edges[u, v].get("relation", ""))
            new = str(self._safe_sanitize(rel))
            entry = dict(sub=s_name, obj=o_name, old=old, proposed=new)
            if _rel_norm(new) in {_rel_norm(x) for x in old.split(";")}:
                self.relation_updates.append(dict(entry, mode="noop", new=old))
                return None
            # _se_no_judge (set by a caller around one write): merge without the is_wrong judgment
            wrong = False if getattr(self, "_se_no_judge", False) else \
                bool(is_wrong(getattr(self, "_se_query", ""), (s_name, old, o_name), getattr(self, "_se_passages", [])))
            rel2 = new if wrong else "%s; %s" % (old, new)
            self._se_set_relation(u, v, s_name, o_name, rel2)
            self.relation_updates.append(dict(entry, mode="replace" if wrong else "merge", new=rel2))
            return None

        def _se_set_relation(self, u, v, s_name, o_name, relation):
            self.kg.edges[u, v]["relation"] = relation
            emb = np.asarray(self.sentence_encoder.encode("%s %s %s" % (s_name, relation, o_name), normalize_embeddings=False)).reshape(-1)
            vec = np.array(emb, dtype="float32").reshape(1, -1)
            faiss.normalize_L2(vec)
            try:
                i = self.edge_list.index((u, v))
            except ValueError:
                i = None
            if i is None:                                   # the KG had the edge but edge_list did not: add it
                fid = max(self.edge_faiss_id_to_list_idx.keys()) + 1 if self.edge_faiss_id_to_list_idx else 0
                self.edge_list.append((u, v))
                self.edge_embeddings.append(emb)
                self.edge_faiss_index.add_with_ids(vec, np.array([fid], dtype=np.int64))
                self.edge_faiss_id_to_list_idx[fid] = len(self.edge_list) - 1
            else:
                fid = next(f for f, j in self.edge_faiss_id_to_list_idx.items() if j == i)
                self.edge_embeddings[i] = emb
                self.edge_faiss_index.remove_ids(np.array([fid], dtype=np.int64))
                self.edge_faiss_index.add_with_ids(vec, np.array([fid], dtype=np.int64))
            self._invalidate_edge_score_cache()

    return SingleEdgeRefine


def build(data, encoder, llm, settings, is_wrong, insert_only=False, rewrite_existing=True, context_sources=False):
    """Like runner.build_deeprefine, with the single-edge subclass."""
    from qcover.refine.runner import CTOR_KEYS
    from qcover.retrievers._pins import load_deeprefine
    cls = single_edge_class(load_deeprefine().DeepRefine, is_wrong, insert_only=insert_only, rewrite_existing=rewrite_existing, context_sources=context_sources)
    return cls(data=data, sentence_encoder=encoder, llm_generator=llm, **{k: settings[k] for k in CTOR_KEYS})
