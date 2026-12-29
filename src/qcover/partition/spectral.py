"""Capacity-bounded recursive spectral bisection (the core splitter).

A region is done when its load -- internal edge weight plus the pendant charge
of its vertices -- is at most B. Connected components are peeled off first:
spectral bisection is undefined on a disconnected graph, and a component split
cuts nothing. Fully deterministic (fixed eigen-solver start vector).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from qcover.io.graph import components, internal_weight

DENSE_EIGH_MAX = 200          # below this, dense eigh is faster and never fails
EIGSH_TOL = 1e-6
EIGSH_MAXITER = 5000


def fiedler(sub):
    """Fiedler vector of the normalised Laplacian, via the two largest
    eigenvectors of N = D^-1/2 A D^-1/2 (L = I - N, so L's 2nd smallest is N's
    2nd largest -- far better conditioned than which='SM' on L). Returns the
    random-walk vector D^-1/2 u2, which is what the sweep sorts by; None if the
    sparse solver gives up."""
    n = sub.shape[0]
    deg = np.asarray(sub.sum(axis=1)).ravel()
    dinv = np.zeros(n)
    nz = deg > 0
    dinv[nz] = 1.0 / np.sqrt(deg[nz])
    Dinv = sp.diags(dinv)
    N = Dinv @ sub @ Dinv

    if n <= DENSE_EIGH_MAX:
        vals, vecs = np.linalg.eigh(N.toarray())
        u2 = vecs[:, -2]
    else:
        v0 = np.full(n, 1.0 / np.sqrt(n))            # deterministic start
        try:
            vals, vecs = eigsh(N, k=2, which="LA", v0=v0, tol=EIGSH_TOL, maxiter=EIGSH_MAXITER)
            u2 = vecs[:, np.argsort(vals)[-2]]
        except Exception:
            return None
    return u2 * dinv


def sweep_cut(sub, order):
    """Best prefix of `order` under w(S, S~) / (|S| |S~|). Returns (mask, cut)."""
    n = sub.shape[0]
    deg = np.asarray(sub.sum(axis=1)).ravel()
    indptr, indices, data = sub.indptr, sub.indices, sub.data

    inS = np.zeros(n, dtype=bool)
    cut = 0.0
    best = (np.inf, -1, 0.0)
    for i in range(n - 1):                          # leave at least one outside
        v = order[i]
        lo, hi = indptr[v], indptr[v + 1]
        to_S = data[lo:hi][inS[indices[lo:hi]]].sum()
        cut += deg[v] - 2.0 * to_S
        inS[v] = True
        size = i + 1
        obj = cut / (size * (n - size))
        if obj < best[0]:
            best = (obj, size, cut)

    _, size, cut = best
    mask = np.zeros(n, dtype=bool)
    mask[order[:size]] = True
    return mask, cut


def split_spectral(A, idx):
    """One bisection of the connected subset `idx`. Returns (left, right, cut)."""
    sub = A[idx][:, idx]
    vec = fiedler(sub)
    if vec is None:                                  # solver gave up -- halve it
        order = np.arange(len(idx))
    else:
        order = np.argsort(vec, kind="stable")
    mask, cut = sweep_cut(sub, order)
    return idx[mask], idx[~mask], cut


def region_load(A, idx, pendant):
    return internal_weight(A, idx) + (float(pendant[idx].sum()) if pendant is not None else 0.0)


def partition(A, idx, B, pendant=None):
    """Recursively bisect until every region's load is <= B.

    Returns (regions, cost) with cost = Dasgupta's sum over splits of |S| * cut.
    A single vertex whose pendant charge alone exceeds B is left as its own
    (over-capacity) region -- it is indivisible.
    """
    regions, cost = [], 0.0
    stack = [np.asarray(idx, dtype=np.int32)]
    while stack:
        cur = stack.pop()
        parts = components(A, cur)
        if len(parts) > 1:
            stack.extend(parts)
            continue
        if region_load(A, cur, pendant) <= B:
            regions.append(cur)
            continue
        if len(cur) < 2:
            regions.append(cur)
            continue
        left, right, cut = split_spectral(A, cur)
        cost += len(cur) * cut
        stack.append(left)
        stack.append(right)
    return regions, cost


def run_method(A, method, B, idx=None, pendant=None):
    """Legacy-shaped entry point: (regions, cost, n_fallbacks=0, None).

    Only "spectral" is part of qcover; the METIS / Leiden comparisons stayed in
    REAfiner's experiment archive.
    """
    if method != "spectral":
        raise ValueError("qcover only implements method='spectral' (got %r)" % method)
    if idx is None:
        idx = np.arange(A.shape[0], dtype=np.int32)
    regions, cost = partition(A, idx, B, pendant)
    return regions, cost, 0, None
