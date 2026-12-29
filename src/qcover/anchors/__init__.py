"""Exact anchor enumeration, anchor groups, and the region export.

    coverage   RegionCoverage (rho_k^r, exact for k <= 3), k_star
    table      per-region rho / k* table and its distribution summary
    groups     the anchor set a region is generated from, split into groups
    export     one region as generation input (triples keyed by edge_list_idx)

Legacy source: cheap_probes/exp3_core.py (RegionCoverage, k_star),
exp3_task2.py (region_rows, summarise), exp4_gen.py (anchor_groups),
exp3b_run.py (region_record).
"""
from qcover.anchors.coverage import RegionCoverage, k_star  # noqa: F401
from qcover.anchors.export import out_edges, region_record  # noqa: F401
from qcover.anchors.groups import anchor_groups  # noqa: F401
from qcover.anchors.table import members_of, region_rows, size_bin, summarise  # noqa: F401
