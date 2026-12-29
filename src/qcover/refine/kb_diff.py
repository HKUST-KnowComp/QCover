"""kb-agent-v2: the region graph an agent edits, the diff of its edit, and the diff's operations.

build_graph(kg, edges, hubs, passages, sources)  -> (G, keymap)
    G: a networkx.DiGraph holding the region's triples (`edges`, (u, v) node keys of the KB graph `kg`); node keys are
    entity names ("name #2" for a second node of the same name in G; keymap: G key -> KB key). Node attributes: type,
    file_id (the KB's), passage (the region passage label of file_id, "P3", or None; read-only), hub (read-only). Edge
    attributes: relation, type (the KB's), sources (the region passage labels of the passages the triple was extracted
    from; read-only).
diff(G0, G1) -> [item]
    N+ / N- (node added / removed), E+ / E- (edge added / removed, with its relation; an E+ carries the evidence /
    passage / qid attributes the code set), R (the relation of an edge in both changed; with evidence / passage / qid),
    A (another attribute changed: type / file_id -- "attr"; passage / hub / sources -- "annotation").
classify(items, G0, G1) -> [op]
    Every item goes to one operation, in this order (relations compared with batch.rel_loose, names with norm_name):
      split         an E- (u, r, v) and at least two E+ touching u or v whose other end's name shares a word (stop words
                    out) with v's name or r
      rename       a removed node x and a new node y every edge of which is one of x's (same direction and other end,
                    equivalent relation; x's self-loops become y's); x's edges without a counterpart are left to the
                    later classes (delete_edge)
      merge         removed nodes whose every edge reappears on one node y (an E+ to the same other end with an
                    equivalent relation, or an edge y already had to that end -- dropped, or combined: its R joins the
                    operation); edges between x and y vanish; at least one E+ or R moved; a single node merged into a
                    new y is a rename
      relation      an R (subtype merge: every "; "-part of the old relation is still a part of the new one; format:
                    the same relation under rel_loose; else replace -- edit_types' classes plus format)
      endpoint      an E- (u, r, v) and an E+ with an equivalent relation and one end changed (subject or object), or
                    the two ends swapped
      new_edge      the remaining E+
      delete_edge   the remaining E- whose ends are not removed nodes
      attr          the A items
      other         the remaining removed nodes with their remaining E- (delete_entity), new nodes without edges
                    (isolated_node)
    A new node's N+ joins the first operation that adds an edge to it; a removed node's N- joins the split / endpoint
    operation that holds all its edges. Split goes first: its old object would otherwise read as a node renamed to one
    of the parts. A removed node whose edges reappear on one new node is a rename even when it had a single edge.
"""
from __future__ import annotations

import hashlib
import unicodedata
from collections import Counter

import networkx as nx

ARTICLES = {"a", "an", "the"}
STOP = ARTICLES | {"of", "in", "on", "at", "to", "for", "by", "with", "from", "and", "or", "is", "was", "are", "were", "be", "been", "as"}
ANNOTATIONS_NODE = ("passage", "hub")
ANNOTATIONS_EDGE = ("sources",)
ATTRS_NODE = ("type", "file_id")
ATTRS_EDGE = ("type",)
META = ("evidence", "passage", "qid")
CHANGES = ("rename", "merge", "relation", "endpoint", "split", "new_edge", "delete_edge", "other")


def entity_key(name):
    return hashlib.sha256((name + "_entity").encode("utf-8")).hexdigest()


def norm_name(s):
    """NFKC, lowercase, Unicode punctuation -> space, a / an / the dropped, spaces collapsed (edit_types.norm_name)."""
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in s)
    return " ".join(w for w in s.split() if w not in ARTICLES)


def words(s):
    return set(norm_name(s).split()) - STOP


def rel_parts(r):
    return [" ".join(str(x).lower().split()) for x in str(r or "").split(";") if x.strip()]


def same_rel(a, b):
    """Equivalent relations: batch.same_relation either way (loose rule over "; "-parts)."""
    from qcover.refine.batch import same_relation
    if a is None or b is None:
        return False
    return same_relation(a, b) or same_relation(b, a)


# ---------------------------------------------------------------- the region graph
def build_graph(kg, edges, hubs, passages, sources=None):
    """kg: the KB entity graph; edges: [(u, v)] KB keys; hubs: KB keys; passages: [(text_id, text)];
    sources: (u, v) -> [text_id] or None. -> (G, {G key: KB key})."""
    label = {tid: "P%d" % (i + 1) for i, (tid, _t) in enumerate(passages)}
    hubs = set(hubs)
    gk, seen, keymap = {}, Counter(), {}

    def key(n):
        if n not in gk:
            name = str(kg.nodes[n].get("id", n))
            seen[name] += 1
            k = name if seen[name] == 1 else "%s #%d" % (name, seen[name])
            while k in keymap:
                seen[name] += 1
                k = "%s #%d" % (name, seen[name])
            gk[n], keymap[k] = k, n
        return gk[n]
    G = nx.DiGraph()
    for u, v in edges:
        if not kg.has_edge(u, v):
            continue
        for n in (u, v):
            k = key(n)
            if k not in G:
                a = kg.nodes[n]
                G.add_node(k, type=a.get("type", "entity"), file_id=a.get("file_id"), passage=label.get(a.get("file_id")), hub=n in hubs)
        a = kg.edges[u, v]
        src = [label[t] for t in dict.fromkeys(sources(u, v) if sources else []) if t in label]
        G.add_edge(key(u), key(v), relation=a.get("relation", ""), type=a.get("type", "Relation"), sources=src)
    return G, keymap


def check_graph(G):
    """None or the reason the result cannot be used (bad_graph)."""
    if type(G) is not nx.DiGraph:
        return "G must be a networkx.DiGraph, got %s" % type(G).__name__
    bad = [n for n in G.nodes if not isinstance(n, str) or not n.strip()]
    if bad:
        return "node keys must be non-empty strings (%d are not, e.g. %r)" % (len(bad), bad[0])
    return None


# ---------------------------------------------------------------- diff
def _rel(G, u, v):
    r = G.edges[u, v].get("relation")
    return None if r is None else str(r)


def _meta(G, u, v):
    a = G.edges[u, v]
    return {k: (None if a.get(k) is None else str(a.get(k))) for k in META}


def diff(G0, G1):
    items = []
    n0, n1 = set(G0.nodes), set(G1.nodes)
    for n in sorted(n1 - n0):
        items.append(dict(kind="N+", node=n))
    for n in sorted(n0 - n1):
        items.append(dict(kind="N-", node=n))
    e0, e1 = set(G0.edges), set(G1.edges)
    for u, v in sorted(e1 - e0):
        items.append(dict(kind="E+", u=u, v=v, rel=_rel(G1, u, v), **_meta(G1, u, v)))
    for u, v in sorted(e0 - e1):
        items.append(dict(kind="E-", u=u, v=v, rel=_rel(G0, u, v)))
    for u, v in sorted(e0 & e1):
        r0, r1 = _rel(G0, u, v), _rel(G1, u, v)
        if (r0 or "").strip() != (r1 or "").strip():
            items.append(dict(kind="R", u=u, v=v, old=r0, rel=r1, **_meta(G1, u, v)))
        a0, a1 = G0.edges[u, v], G1.edges[u, v]
        for k in ATTRS_EDGE + ANNOTATIONS_EDGE:
            if a0.get(k) != a1.get(k):
                items.append(dict(kind="A", target="edge", u=u, v=v, attr=k, before=a0.get(k), after=a1.get(k),
                                  sub="annotation" if k in ANNOTATIONS_EDGE else "attr"))
    for n in sorted(n0 & n1):
        a0, a1 = G0.nodes[n], G1.nodes[n]
        for k in ATTRS_NODE + ANNOTATIONS_NODE:
            if a0.get(k) != a1.get(k):
                items.append(dict(kind="A", target="node", node=n, attr=k, before=a0.get(k), after=a1.get(k),
                                  sub="annotation" if k in ANNOTATIONS_NODE else "attr"))
    for i, it in enumerate(items):
        it["i"] = i
    return items


# ---------------------------------------------------------------- operations
def classify(items, G0, G1):
    ops, used = [], set()

    def op(cat, sub, members, **kw):
        o = dict(id=len(ops), category=cat, subtype=sub, items=sorted(set(members)), **kw)
        ops.append(o)
        for m in o["items"]:
            used.add(m)
            items[m]["op"] = o["id"]
        return o
    of = lambda kind: [it for it in items if it["kind"] == kind]  # noqa: E731
    nplus = {it["node"]: it["i"] for it in of("N+")}
    nminus = {it["node"]: it["i"] for it in of("N-")}
    em, ep, rr = of("E-"), of("E+"), of("R")

    def touching(lst, n):
        return [it for it in lst if it["i"] not in used and (it["u"] == n or it["v"] == n)]

    def shape(it, n):
        """(direction, other end) of an edge item seen from node n."""
        if it["u"] == n and it["v"] == n:
            return ("self", None)
        return ("out", it["v"]) if it["u"] == n else ("in", it["u"])

    def removed_left(n):
        return n in nminus and nminus[n] not in used

    def absorb(members, nodes):
        """N- of a removed node whose every edge item is in `members`."""
        for n in nodes:
            if removed_left(n) and all(it["i"] in members for it in em if n in (it["u"], it["v"])):
                members.append(nminus[n])
        return members
    # split (first: a split's old object would otherwise read as a node renamed to one of the parts)
    for it in em:
        if it["i"] in used:
            continue
        u, v = it["u"], it["v"]
        key = words(v) | words(it["rel"])
        parts = [p for p in ep if p["i"] not in used and (u in (p["u"], p["v"]) or v in (p["u"], p["v"]))
                 and words(p["v"] if p["u"] in (u, v) else p["u"]) & key]
        if len(parts) >= 2:
            op("split", "split", absorb([it["i"]] + [p["i"] for p in parts], [u, v]))
    # rename
    taken = set()
    for x in sorted(nminus):
        ex = touching(em, x)
        if not ex:
            continue
        sx = {shape(it, x): it for it in ex}
        for y in sorted(nplus):
            if y in taken:
                continue
            ey = touching(ep, y)
            sy = {shape(it, y): it for it in ey}
            if ey and set(sy) <= set(sx) and all(same_rel(sx[k]["rel"], sy[k]["rel"]) for k in sy):
                op("rename", "direct", [nminus[x], nplus[y]] + [sx[k]["i"] for k in sy] + [it["i"] for it in ey], old=x, new=y)
                taken.add(y)
                break
    # merge
    groups = {}
    for x in sorted(nminus):
        if nminus[x] in used:
            continue
        ex = touching(em, x)
        if not ex:
            continue
        cand, moved = None, []
        for it in ex:
            d, o = shape(it, x)
            if d == "self":
                continue
            c = {o} if o not in nminus else set()
            for y in G1.nodes:
                if y == x or y in nminus:
                    continue
                e = (y, o) if d == "out" else (o, y)
                if G1.has_edge(*e) and (same_rel(it["rel"], _rel(G1, *e)) or G0.has_edge(*e)):
                    c.add(y)
            cand = c if cand is None else cand & c
        if not cand:
            continue
        for y in sorted(cand):
            mv = []
            for it in ex:
                d, o = shape(it, x)
                if d == "self" or o == y:
                    continue
                e = (y, o) if d == "out" else (o, y)
                mv += [p["i"] for p in ep if p["i"] not in used and (p["u"], p["v"]) == e and same_rel(it["rel"], p["rel"])]
                mv += [p["i"] for p in rr if p["i"] not in used and (p["u"], p["v"]) == e and same_rel(p["rel"], it["rel"])]
            if mv:
                groups.setdefault(y, []).append((x, [it["i"] for it in ex] + [nminus[x]] + mv))
                break
    for y in sorted(groups):
        xs = groups[y]
        members = [m for _x, ms in xs for m in ms] + ([nplus[y]] if y in nplus and nplus[y] not in used else [])
        if y in nplus and len(xs) == 1:
            op("rename", "via_merge", members, old=xs[0][0], new=y)
        else:
            op("merge", "into_new" if y in nplus else "into_existing", members, removed=[x for x, _m in xs], into=y)
    # relation
    for it in rr:
        if it["i"] in used:
            continue
        op("relation", relation_subtype(it["old"], it["rel"]), [it["i"]])

    # endpoint
    for it in em:
        if it["i"] in used:
            continue
        u, v = it["u"], it["v"]
        for p in ep:
            if p["i"] in used or not same_rel(it["rel"], p["rel"]):
                continue
            pu, pv = p["u"], p["v"]
            sub = "reverse" if (pu, pv) == (v, u) and u != v else "object" if pu == u and pv != v else "subject" if pv == v and pu != u else None
            if sub:
                op("endpoint", sub, absorb([it["i"], p["i"]], [u, v]))
                break
    # new / deleted edges
    for p in ep:
        if p["i"] not in used:
            op("new_edge", "new_edge", [p["i"]])
    for it in em:
        if it["i"] not in used and not removed_left(it["u"]) and not removed_left(it["v"]):
            op("delete_edge", "delete_edge", [it["i"]])
    for it in of("A"):
        op("attr", it["sub"] + ":" + it["attr"], [it["i"]])
    for x in sorted(nminus):
        if nminus[x] not in used:
            op("other", "delete_entity", [nminus[x]] + [it["i"] for it in touching(em, x)], removed=[x])
    # a new node joins the first operation that adds an edge to it
    for y in sorted(nplus):
        if nplus[y] in used:
            continue
        host = next((items[p["i"]]["op"] for p in ep if y in (p["u"], p["v"]) and "op" in items[p["i"]]), None)
        if host is None:
            op("other", "isolated_node", [nplus[y]])
        else:
            ops[host]["items"] = sorted(set(ops[host]["items"]) | {nplus[y]})
            items[nplus[y]]["op"] = host
            used.add(nplus[y])
    for o in ops:
        o["nodes_removed"] = sorted(items[i]["node"] for i in o["items"] if items[i]["kind"] == "N-")
    assert len(used) == len(items), (len(used), len(items))
    return ops


def relation_subtype(old, new):
    """merge (every "; "-part of the old relation is still a part of the new one), format (the same relation under
    batch.rel_loose, e.g. "was_counselor_to" -> "counselor to"), else replace."""
    if set(rel_parts(old)) <= set(rel_parts(new)):
        return "merge"
    return "format" if same_rel(old, new) else "replace"


def n_changes(ops):
    """The write-limit count: operations other than attribute changes."""
    return sum(1 for o in ops if o["category"] != "attr")
