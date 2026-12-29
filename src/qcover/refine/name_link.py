"""Write-back by normalized entity name (BatchRun.name_rules; off by default).

  link    an end of the triple to write that is no node yet but whose normalized name a node already has: that node is
          used and no node is created. Several such nodes: the one with the most relation edges, then the oldest.
  skip    a triple whose two entities -- the nodes themselves, or other nodes with the same normalized names -- already
          have an edge (either direction) with an equivalent relation (qcover.refine.batch.same_relation) is not written.

Normalized name: lower case, punctuation, articles and spaces removed. Digits stay apart ("1.5 mm" is not "15 mm"); only a
thousands comma between digits is dropped. An article at the end of a name is kept ("Vitamin A")."""
from __future__ import annotations

import re

ARTICLES = ("a", "an", "the")


def name_key(name):
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", str(name or "").lower())
    s = re.sub(r"(?<=\d)[\W_]+(?=\d)", "\x00", s)
    ws = re.sub(r"[^\w\x00]|_", " ", s).split()
    return "".join(w for i, w in enumerate(ws) if w not in ARTICLES or i == len(ws) - 1)


class NameIndex:
    """The nodes of a DeepRefine instance's KG by name_key; nodes created later are added by refresh()."""

    def __init__(self, dr):
        self.dr, self.by, self.n = dr, {}, 0
        self.refresh()

    def refresh(self):
        nodes, kg = self.dr.node_list, self.dr.kg
        for k in range(self.n, len(nodes)):
            key = name_key(kg.nodes[nodes[k]].get("id", ""))
            if key:
                self.by.setdefault(key, []).append(nodes[k])
        self.n = len(nodes)

    def same(self, name, node=None):
        """Every node with this normalized name (and `node` itself)."""
        self.refresh()
        out = [n for n in self.by.get(name_key(name), ()) if n in self.dr.kg.nodes]
        return out if node is None or node in out else [node] + out

    def degree(self, n):
        kg = self.dr.kg
        return sum(a.get("type") != "Source" for _u, _v, a in kg.out_edges(n, data=True)) + kg.in_degree(n)

    def link(self, name):
        """-> the name of the node to use instead of creating one for `name`, or None (a node already, or no match)."""
        dr = self.dr
        node, shown = dr._se_key(name)
        if shown is None or node in dr.kg.nodes:
            return None
        hit = self.same(shown)
        if not hit:
            return None
        best = max(hit, key=self.degree)                       # max keeps the first (oldest) of a tie
        to = str(dr.kg.nodes[best].get("id", ""))
        return to if dr._se_key(to)[0] == best else None


__all__ = ["name_key", "NameIndex"]
