"""One CERT run over G - H, with its coverage figures.

Notation follows "Algorithms and theorems" v0.4:
    m'      m - w(H, H) = w(E(G')) + sum over x not in H of h(x)
    Cut     the edges of G' whose ends lie in different regions
    T_tot   sum of T_opt over every tree component and every attached tree
            (the exact dp tree cuts; qcover.partition.tree_dp)
    E(C)    the edges of G' with both ends in C, the 2-core of G'

tree_solver="dp" (default). Premise P2': h(x) <= B for every non-hub x -- checked
before anything is computed; a violation raises P2PrimeViolation listing the
vertices (cert.check_p2prime). Theorem 1':

    lower_bound_coverage  1 - (T_tot + w(E(C))) / m'
                          <= coverage = 1 - w(Cut) / m'
                          <= Cov_OPT
                          <= upper_bound_coverage = 1 - T_tot / m'

The upper bound holds for ANY legal partition (restricted to one tree, a legal
partition is a legal tree partition, so it cuts >= T_opt there), and
upper - lower = w(E(C)) / m' (`bound_gap`), independent of B -- a self-check.
No U term: under P2' nothing is clamped. Checked against the exhaustive optimum
in tests/unit/test_tree_dp.py.

tree_solver="legacy_km" -- REAfiner exp1d / exp3, for the regression tests
only; the stats dict is REAfiner's, unchanged:
    coverage, lower_bound_coverage   1 - (cut + U)/m', 1 - (T_km + core + U)/m'
                                     (U: hub charge clamped off above B); both
                                     valid, they come from legal partitions
    km_bound_not_valid   1 - (T_km + U) / m'. exp3 reported this as
                         `upper_bound_coverage`; it is NOT an upper bound. KM's
                         node weight (parent edge + h) charges a detached block
                         for its own parent edge, which is cut and lies in no
                         region, so T_km is not minimal and the true optimum can
                         beat it. Counterexample: the unit-weight path 3-1-0-2
                         with B = 1 -- optimum 2/3 ({0,2}, {1,3}), while KM cuts
                         two of three edges and "bounds" coverage by 1/3.

Identity (checked on every reported config): the triples the regions hold,
summed over regions, equal m' - cut, so share_of_m' = coverage x
share_of_region_triples.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from qcover.hubs.charge import hub_charge
from qcover.io.graph import cut_on, internal_weight, labels_of
from qcover.partition.cert import check_p2prime, hybrid_partition
from qcover.partition.kcore import k_core


@dataclass
class CertRun:
    regions: list
    labels: np.ndarray
    h: np.ndarray                 # hub charge per vertex
    m_effective: float
    stats: dict                   # see the module docstring
    raw: dict = field(repr=False, default_factory=dict)   # hybrid_partition's own dict


def run_cert(A, meta, mask_H, B, tree_solver="dp", names=None) -> CertRun:
    """`names` (optional) label the vertices in a P2' violation message."""
    keep = np.flatnonzero(~mask_H).astype(np.int32)
    coo = sp.triu(A, k=1).tocoo()
    u, v, w = coo.row, coo.col, coo.data
    m_eff = meta["m_weighted"] - float(w[mask_H[u] & mask_H[v]].sum())
    h = hub_charge(A, mask_H)
    if tree_solver == "dp":
        check_p2prime(h, keep, B, names)

    t = time.time()
    hy = hybrid_partition(A, keep, B, h, tree_solver=tree_solver)
    lab = labels_of(A, hy["regions"])
    cut_within, _ = cut_on(A, lab)
    loads = [internal_weight(A, r) + float(h[r].sum()) for r in hy["regions"]]
    common = dict(B=B, n_hubs=int(mask_H.sum()), m_effective=m_eff,
                  k_regions=len(hy["regions"]),
                  zero_triple_regions=sum(1 for x in loads if x <= 0))
    if tree_solver == "dp":
        stats = _dp_stats(A, keep, hy, cut_within, m_eff, loads, common)
    else:
        stats = _legacy_km_stats(A, keep, hy, cut_within, m_eff, loads, common)
    stats.update(tree_solver=tree_solver, runtime_s=round(time.time() - t, 1))
    return CertRun(hy["regions"], lab, h, m_eff, stats, hy)


def _dp_stats(A, keep, hy, cut, m_eff, loads, common):
    core = keep[k_core(A, keep, 2)]                   # C, the 2-core of G'
    w_EC = internal_weight(A, core)                   # w(E(C))
    if abs(w_EC - hy["core_triples"]) > 1e-9:         # per-component cores == global core
        raise RuntimeError("w(E(C)) %.1f != CERT's core weight %.1f" % (w_EC, hy["core_triples"]))
    T_tot = hy["peri_cut_weight"]
    return dict(
        **common,
        coverage=1 - cut / m_eff, cut_weight=cut,
        lower_bound_coverage=1 - (T_tot + w_EC) / m_eff,
        upper_bound_coverage=1 - T_tot / m_eff,
        bound_gap=w_EC / m_eff,
        t_tot=T_tot, w_core_edges=w_EC,
        two_core_nodes=len(core), n_components=hy["n_components"],
        mean_region_load=float(np.mean(loads)) if loads else 0.0,
    )


def _legacy_km_stats(A, keep, hy, cut_within, m_eff, loads, common):
    """REAfiner exp3_task1.partition_stats, field for field (upper bound renamed)."""
    cut_total = cut_within + hy["uncovered_hub"]
    km_tot = hy["peri_cut_weight"] + hy["uncovered_hub"]
    lb_cut = hy["peri_cut_weight"] + hy["core_triples"] + hy["uncovered_hub"]
    core_all = keep[k_core(A, keep, 2)]
    return dict(
        **common,
        coverage=1 - cut_total / m_eff, cut_total=cut_total,
        lower_bound_coverage=1 - lb_cut / m_eff,
        km_bound_not_valid=1 - km_tot / m_eff, km_total=km_tot,
        peri_cut_weight=hy["peri_cut_weight"],
        core_triples=hy["core_triples"], uncovered_hub=hy["uncovered_hub"],
        two_core_nodes=len(core_all), two_core_triples=internal_weight(A, core_all),
        n_components=hy["n_components"], n_overweight_nodes=hy["n_overweight_nodes"],
        mean_region_load=float(np.mean(loads)) if loads else 0.0,
    )
