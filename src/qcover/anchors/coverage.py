"""Anchor coverage of one region: exact optimum for k <= 3, greedy above.

    region triples  E^[S] = induced edges E[S]  U  hub triples {(x, h): x in S}
    an item is covered at r hops iff one of its endpoints is within distance r
    of some anchor, distance measured INSIDE the induced subgraph G[S]
    rho_k^r(S) = max over |A| <= k of covered weight / total weight

Weights are 口径 A weights: a pair carries the number of relations merged into
it, and a vertex's hub charge h(x) is the weighted number of triples it sends
into H. All hub triples of one vertex share one distance (dist(x, A)), so they
form one item of weight h(x).

Search: plain nested enumeration while C(n, k) <= enumerate_cap (2e5), else
branch-and-bound. 已报告的实验中分支定界未被触发，全部结果来自精确枚举
(branch-and-bound was never triggered in any reported experiment -- exp3,
exp3b, exp4 -- so every reported rho, k* and anchor set comes from exact
enumeration). The branch-and-bound here is NOT the legacy one: REAfiner's
exp3_core._branch_and_bound pruned with bounds that are invalid once anchors
overlap and could return a sub-optimal set. It is replaced by a search with a
valid submodular bound (see _branch_and_bound); tests/unit/test_anchors.py
checks it against enumeration and brute force.

Legacy source: REAfiner cheap_probes/exp3_core.py.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

ENUMERATE_CAP = 200_000


class RegionCoverage:
    """Coverage items and per-anchor masks for one region.

    items      one weight per coverage item (an induced edge, or the bundle of
               hub triples carried by one vertex)
    masks[r]   per local vertex, the bitmask of items it covers at r hops
    """

    def __init__(self, A, verts, h=None, max_r=1):
        self.verts = np.asarray(verts, dtype=np.int64)
        self.n = len(self.verts)
        sub = A[self.verts][:, self.verts].tocsr()
        self.sub = sub

        weights, endpoints = [], []
        coo = sp.triu(sub, k=1).tocoo()
        self.edges = list(zip(coo.row.tolist(), coo.col.tolist(), coo.data.tolist()))
        for u, v, w in self.edges:
            weights.append(float(w))
            endpoints.append((int(u), int(v)))
        self.n_edge_items = len(weights)

        self.hub_items = []
        if h is not None:
            hv = np.asarray(h)[self.verts]
            for i in np.flatnonzero(hv > 0):
                weights.append(float(hv[i]))
                endpoints.append((int(i),))
                self.hub_items.append(int(i))

        self.weights = np.asarray(weights, dtype=np.float64)
        self.total = float(self.weights.sum())
        self.endpoints = endpoints

        # closed neighbourhoods inside the region, one per hop level
        self.reach = [[{i} for i in range(self.n)]]
        for _ in range(max_r):
            prev = self.reach[-1]
            nxt = []
            for i in range(self.n):
                s = set(prev[i])
                for j in list(prev[i]):
                    s.update(sub.indices[sub.indptr[j]:sub.indptr[j + 1]].tolist())
                nxt.append(s)
            self.reach.append(nxt)

        # bitmask of the items each single anchor covers, per hop level
        self.masks = []
        for r in range(max_r + 1):
            per_anchor = []
            for i in range(self.n):
                reach = self.reach[r][i]
                m = 0
                for bit, ep in enumerate(self.endpoints):
                    if reach.intersection(ep):
                        m |= 1 << bit
                per_anchor.append(m)
            self.masks.append(per_anchor)

    def weight_of(self, mask):
        total = 0.0
        while mask:
            low = mask & -mask
            total += self.weights[low.bit_length() - 1]
            mask ^= low
        return total

    # -- exact optimum -----------------------------------------------------
    def best(self, k, r, enumerate_cap=ENUMERATE_CAP, allowed=None):
        """Exact max coverage with at most k anchors. Returns (rho, anchors, bb).

        Plain enumeration while C(n, k) <= enumerate_cap, otherwise the (exact)
        branch-and-bound; `bb` says which ran. `allowed` restricts which LOCAL
        vertices may be anchors (the S \\ N experiment); the denominator does
        not change, so a region whose only good anchor is forbidden scores lower.
        """
        if self.total <= 0 or self.n == 0:
            return 0.0, [], False
        if allowed is not None:
            return self._best_restricted(k, r, sorted(allowed), enumerate_cap)
        masks = self.masks[r]
        k = min(k, self.n)
        n_comb = _n_choose(self.n, k)
        if n_comb <= enumerate_cap:
            # nested loops rather than itertools.combinations so the partial OR
            # is reused, and so a set that already covers everything stops the
            # search -- both matter over ~10^4 regions
            best_w, best_set = -1.0, ()
            rng = range(self.n)
            if k == 1:
                for i in rng:
                    w = self.weight_of(masks[i])
                    if w > best_w:
                        best_w, best_set = w, (i,)
                        if best_w >= self.total:
                            break
            elif k == 2:
                for i in rng:
                    mi = masks[i]
                    for j in range(i + 1, self.n):
                        w = self.weight_of(mi | masks[j])
                        if w > best_w:
                            best_w, best_set = w, (i, j)
                            if best_w >= self.total:
                                break
                    if best_w >= self.total:
                        break
            else:
                for i in rng:
                    mi = masks[i]
                    for j in range(i + 1, self.n):
                        mj = mi | masks[j]
                        for l in range(j + 1, self.n):
                            w = self.weight_of(mj | masks[l])
                            if w > best_w:
                                best_w, best_set = w, (i, j, l)
                                if best_w >= self.total:
                                    break
                        if best_w >= self.total:
                            break
                    if best_w >= self.total:
                        break
            return best_w / self.total, [int(self.verts[i]) for i in best_set], False
        w, sel = self._branch_and_bound(k, r)
        return w / self.total, [int(self.verts[i]) for i in sel], True

    def _branch_and_bound(self, k, r, cand=None):
        """Exact search over k-subsets of `cand` (default: all local vertices).

        Bound: coverage is submodular, so what any `remaining` further anchors
        can add is at most the sum of the `remaining` largest individual
        marginal gains over ALL candidates still available. (The legacy version
        took the gains of only the first `remaining` candidates in
        standalone-coverage order, and skipped candidate i whenever
        gain_i * remaining could not win -- both invalid once anchors overlap.)
        Seeded with the greedy solution. Returns (covered weight, local indices).
        """
        masks = self.masks[r]
        pool = list(range(self.n)) if cand is None else list(cand)
        order = sorted(pool, key=lambda i: -self.weight_of(masks[i]))
        k = min(k, len(order))
        gw, gsel = self.greedy(k, r, allowed=pool)
        best = {"w": gw * self.total, "sel": tuple(gsel)}

        def rec(start, chosen, cur_mask, cur_w):
            if len(chosen) == k:
                if cur_w > best["w"]:
                    best["w"], best["sel"] = cur_w, tuple(chosen)
                return
            remaining = k - len(chosen)
            tail = order[start:]
            if len(tail) < remaining:
                return
            gains = sorted((self.weight_of(masks[i] & ~cur_mask) for i in tail), reverse=True)
            if cur_w + sum(gains[:remaining]) <= best["w"]:
                return
            for pos in range(start, len(order) - remaining + 1):
                i = order[pos]
                chosen.append(i)
                rec(pos + 1, chosen, cur_mask | masks[i],
                    cur_w + self.weight_of(masks[i] & ~cur_mask))
                chosen.pop()

        rec(0, [], 0, 0.0)
        return best["w"], list(best["sel"])

    def _best_restricted(self, k, r, cand, enumerate_cap=ENUMERATE_CAP):
        """Same exact search, over a candidate subset of the vertices."""
        masks = self.masks[r]
        if not cand:
            return 0.0, [], False
        k = min(k, len(cand))
        if _n_choose(len(cand), k) > enumerate_cap:
            w, sel = self._branch_and_bound(k, r, cand)
            return w / self.total, [int(self.verts[i]) for i in sel], True
        best_w, best_set = -1.0, ()
        if k == 1:
            for i in cand:
                w = self.weight_of(masks[i])
                if w > best_w:
                    best_w, best_set = w, (i,)
        elif k == 2:
            for a, i in enumerate(cand):
                mi = masks[i]
                for j in cand[a + 1:]:
                    w = self.weight_of(mi | masks[j])
                    if w > best_w:
                        best_w, best_set = w, (i, j)
        else:
            for a, i in enumerate(cand):
                mi = masks[i]
                for b in range(a + 1, len(cand)):
                    mj = mi | masks[cand[b]]
                    for l in cand[b + 1:]:
                        w = self.weight_of(mj | masks[l])
                        if w > best_w:
                            best_w, best_set = w, (i, cand[b], l)
        return best_w / self.total, [int(self.verts[i]) for i in best_set], False

    # -- greedy (k = 4, 5 only) --------------------------------------------
    def greedy(self, k, r, allowed=None):
        masks = self.masks[r]
        pool = list(range(self.n)) if allowed is None else sorted(allowed)
        cur, sel, w = 0, [], 0.0
        for _ in range(min(k, len(pool))):
            best_i, best_gain = -1, 0.0
            for i in pool:
                if i in sel:
                    continue
                gain = self.weight_of(masks[i] & ~cur)
                if gain > best_gain:
                    best_i, best_gain = i, gain
            if best_i < 0:
                break
            sel.append(best_i)
            cur |= masks[best_i]
            w += best_gain
        return (w / self.total if self.total else 0.0), sel

    def coverage_of(self, anchors_local, r):
        """Coverage of a GIVEN anchor set (local indices)."""
        if self.total <= 0:
            return 0.0
        masks, m = self.masks[r], 0
        for i in anchors_local:
            if 0 <= i < self.n:
                m |= masks[i]
        return self.weight_of(m) / self.total

    def degrees(self):
        return np.asarray(self.sub.sum(axis=1)).ravel()

    def radius(self):
        """Radius of the induced subgraph (inf when the region is disconnected)."""
        if self.n == 0:
            return 0
        d = sp.csgraph.shortest_path(self.sub, method="D", unweighted=True, directed=False)
        ecc = d.max(axis=1)
        if not np.isfinite(ecc).any():
            return float("inf")
        return float(np.nanmin(np.where(np.isfinite(ecc), ecc, np.nan)))


def _n_choose(n, k):
    if k > n:
        return 0
    out = 1
    for i in range(k):
        out = out * (n - i) // (i + 1)
        if out > 10 ** 12:
            return out
    return out


def k_star(rc, taus, r, exact_k=3, max_k=5, allowed=None):
    """k*_tau: smallest k reaching tau. Exact for k <= exact_k, greedy above.

    Returns ({tau: (k or ">5", used_greedy)}, {k: rho}). Greedy k=4 can fall
    below exact k=3, so rho need not be monotone across the boundary.
    """
    out = {}
    rhos = {}
    for k in range(1, exact_k + 1):
        rhos[k], _, _ = rc.best(k, r, allowed=allowed)
    for k in range(exact_k + 1, max_k + 1):
        rhos[k], _ = rc.greedy(k, r, allowed=allowed)
    for tau in taus:
        hit = None
        for k in range(1, max_k + 1):
            if rhos[k] >= tau - 1e-9:
                hit = k
                break
        out[tau] = (hit if hit is not None else ">%d" % max_k,
                    bool(hit is not None and hit > exact_k))
    return out, rhos
