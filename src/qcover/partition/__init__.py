"""CERT whole-graph partitioning: 2-core split, exact tree partition of the
periphery, spectral bisection of the core, hub-charge bookkeeping, coverage
bounds.

    from qcover.partition import run_cert
    run = run_cert(A, meta, hub_mask, B=30)                 # tree_solver="dp"
    run.labels, run.stats["coverage"], run.stats["lower_bound_coverage"],
    run.stats["upper_bound_coverage"]

dp requires P2' (h(x) <= B for every non-hub x) and raises P2PrimeViolation,
listing the vertices, when it fails. Bounds follow "Algorithms and theorems"
v0.4, Theorem 1' (no U term; core term w(E(C))).

tree_solver="legacy_km" reproduces REAfiner's (flawed) Kundu-Misra periphery
for the regression tests only; see qcover.partition.bounds.

Deterministic: no random numbers anywhere (fixed eigen-solver start vector).
"""
from qcover.partition.bounds import CertRun, run_cert  # noqa: F401
from qcover.partition.cert import (  # noqa: F401
    TREE_SOLVERS, P2PrimeViolation, check_p2prime, hybrid_partition, k_in_scope, rooted_tree,
    tree_arrays)
from qcover.partition.kcore import core_mask, k_core, two_core_split  # noqa: F401
from qcover.partition.kundu_misra import kundu_misra  # noqa: F401
from qcover.partition.spectral import partition, run_method, split_spectral  # noqa: F401
from qcover.partition.tree_dp import optimal_tree_partition  # noqa: F401
