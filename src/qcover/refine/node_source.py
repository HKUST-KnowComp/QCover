"""The source passage (node attribute file_id) of a node an edit creates.

DeepRefine's _insert_edge gives a new node a copy of the other end's file_id. A hub (a LoCoMo speaker) has one fixed
passage, so every node hung on it points there and not to the passage that states the fact; HippoRAG ranks passages by
the file_id of the nodes it reaches, HippoRAG2 by the Source edges the export makes from it (reports/paper/review_checks.md).
The rules, by what each method knows:

  QCover       the passage the edit cites (evidence_source)
  DeepRefine   its edits cite nothing: among the question's own context passages the one that names the new entity
               (context_source); no word of it in any of them: all of them. replace_node: the replaced node's passages
  GraphRefine  the source passages of the judged triple (the one that names the entity when there are several); a triple
               without a source record keeps the copy of the other end's

file_id holds one text id, or several joined by "," (atlas_rag's own format). Only file_id and the Source edges change.
"""
from __future__ import annotations

import re

STOP = frozenset("a an the of in on at to for from with by and or is was were are be been as his her their its it this that he she they".split())


def words(s):
    return " ".join(re.sub(r"[^\w\s]", " ", str(s).lower()).split())


def _content(s):
    return {w for w in words(s).split() if w not in STOP}


def split_ids(file_id):
    return [x for x in str(file_id or "").split(",") if x]


def evidence_source(edit, passages):
    """The text id of the passage an edit cites ("P3" of `passages` [(text id, text)]) when its quote is there; else the
    first passage that holds the quote; else the cited one; else None."""
    from qcover.refine.check import evidence_ok, norm_text
    k = str(edit.get("passage") or "").strip().strip("[]").upper()
    cited = passages[int(k[1:]) - 1] if k[:1] == "P" and k[1:].isdigit() and 1 <= int(k[1:]) <= len(passages) else None
    for t, text in ([cited] if cited else []) + [p for p in passages if p is not cited]:
        if evidence_ok(edit.get("evidence"), norm_text(text)):
            return t
    return cited[0] if cited else None


def text_index(text_dict):
    """{words of a passage: its first text id}."""
    out = {}
    for t, s in text_dict.items():
        out.setdefault(words(s), t)
    return out


def context_passages(chunk, index):
    """The text ids of a question's context [[title, [sentences]], ...] (or plain passage strings), in order; a passage
    the corpus does not hold is left out. The KG input writes some titles with commas as spaces, some passages untitled."""
    out = []
    for c in chunk if isinstance(chunk, (list, tuple)) else [chunk] if chunk else []:
        if isinstance(c, (list, tuple)) and len(c) >= 2 and isinstance(c[1], list):
            cand = ["%s: %s" % (c[0], " ".join(c[1])), "%s: %s" % (c[0], "".join(c[1])), " ".join(c[1])]
        else:
            cand = [str(c)]
        t = next((index[w] for w in map(words, cand) if w in index), None)
        if t is not None and t not in out:
            out.append(t)
    return out


def context_source(name, relation, other, ids, text):
    """-> (file_id, tier) for the new entity `name` of the triple (name, relation, other), either direction, among the
    passages `ids`. Order: names both ends ("both"), names the new entity ("name"), holds most of its words, then most of
    the triple's ("partial"); the earlier passage on a tie. No word of the name anywhere: every passage ("none")."""
    n, o, tn, tt = words(name), words(other), _content(name), _content("%s %s %s" % (name, relation, other))
    best = None
    for k, t in enumerate(ids):
        p = " %s " % words(text[t])
        pt = set(p.split())
        has = bool(n) and " %s " % n in p
        cover = 1.0 if has else len(tn & pt) / max(1, len(tn))
        key = (has and bool(o) and " %s " % o in p, has, round(cover, 6), len(tt & pt) / max(1, len(tt)), -k)
        if best is None or key > best[0]:
            best = (key, t)
    if best is None:
        return None, "no passage"
    both, has, cover = best[0][:3]
    if not cover:
        return ",".join(ids), "none"
    return best[1], "both" if both else "name" if has else "partial"


def set_sources(kg, sources, template=None):
    """Give the nodes of an exported graph their file_id and Source edges: {node: file_id}. In place. -> nodes changed."""
    if template is None:
        template = next((dict(a) for _u, _v, a in kg.edges(data=True) if a.get("type") == "Source"), {"relation": "mention in", "type": "Source"})
    n = 0
    for node, fid in sources.items():
        if not fid or kg.nodes[node].get("file_id") == fid:
            continue
        for t in split_ids(kg.nodes[node].get("file_id")):
            if kg.has_edge(node, t) and kg.edges[node, t].get("type") == template.get("type"):
                kg.remove_edge(node, t)
        kg.nodes[node]["file_id"] = fid
        for t in split_ids(fid):
            kg.add_edge(node, t, **template)
        n += 1
    return n
