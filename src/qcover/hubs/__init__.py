"""Hub sets (H_rel, literal nodes) and the non-anchorable set N.

    from qcover.io import datasets
    from qcover import hubs
    g, st = datasets.load("2wiki"), datasets.load_store("2wiki")
    H = hubs.hub_mask(g, st, hub_degree=15, kind="H_rel+lit")
    h = hubs.hub_charge(g.A, H)
    N, _, _ = hubs.build_N(g, st)
"""
from qcover.hubs.charge import hub_charge  # noqa: F401
from qcover.hubs.literals import has_digit, literal_kind, literal_mask  # noqa: F401
from qcover.hubs.non_anchor import build_N  # noqa: F401
from qcover.hubs.relations import families, hub_sets, type_relation_objects  # noqa: F401

HUB_KINDS = ("H_rel", "H_rel+lit")


def hub_mask(graph, store, hub_degree, kind="H_rel+lit"):
    """The hub set a partition removes: H_rel, or H_rel plus every literal node."""
    if kind not in HUB_KINDS:
        raise ValueError("unknown hub set %r (expected one of %s)" % (kind, HUB_KINDS))
    h_rel = hub_sets(graph, store, hub_degree)["H_rel"]
    if kind == "H_rel":
        return h_rel
    return h_rel | literal_mask(graph[2])[0]
