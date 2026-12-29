"""Evaluation: anchor coverage of generated questions, region recall, paired
comparisons, correlations, failure diagnosis.

    coverage   RegionAnchors, question_coverage: cov_planned / cov_mentioned under
               the decided mention rule (OQ-1: exact + partial), with
               cov_mentioned_exact alongside
    recall     union_recall, region_recall, split_design, paired, weighted_recall
    summary    region_summary, correlations, classify / diagnose_failures,
               region_records

Offline: reads generation / retrieval records and the graph; no LLM, no
retrieval. Report writing and figures stay in experiments/ drivers.

Legacy source: cheap_probes/exp4_retrieve.py (cov_*), exp4_analyze.py,
exp4_followup.py.
"""
