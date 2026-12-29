"""Which anchors does a question mention? -- the one definition for new results.

Decided (docs/open_questions.md, OQ-1): in new experiments an anchor counts as
mentioned iff qcover.generate.checks.question_mentions_anchor says "exact" or
"partial" (threshold generate.anchor_fuzz_min = 85). This applies to cov(A_q)
and to the anchor-derived retrieval metadata.

The exact, word-bounded rule (qcover.retrievers.mentions.text_mentions_entity)
stays: it reproduces the REAfiner exp2 / exp4 fields, and new results report
it side by side as a sensitivity analysis.

    anchors_mentioned(question, candidates, rule="fuzzy")

`candidates` is the set the question is checked against, and it matters for
"partial": a partial match must contain a word that no OTHER candidate has,
and must match no other candidate as well. Callers pass the natural set --
the planned anchors of a generation group (cov_mentioned), or the entities of
the region (retrieval metadata).
"""
from __future__ import annotations

from qcover import config
from qcover.generate.checks import question_mentions_anchor
from qcover.retrievers.mentions import text_mentions_entity

RULES = ("fuzzy", "exact")


def default_rule():
    return config.default()["mentions"]["rule"]


def anchors_mentioned(question, candidates, rule=None, fuzz_min=None):
    """The candidates the question mentions, in candidate order.

    rule "fuzzy"  question_mentions_anchor(c, question, others=candidates) is
                  exact or partial   -- the definition for new results
    rule "exact"  text_mentions_entity(question, c) -- legacy / sensitivity
    """
    rule = rule or default_rule()
    if rule not in RULES:
        raise ValueError("mention rule must be one of %s, got %r" % (RULES, rule))
    question = question or ""
    candidates = list(candidates)
    if rule == "exact":
        return [c for c in candidates if text_mentions_entity(question, c)]
    return [c for c in candidates
            if question_mentions_anchor(c, question, others=candidates,
                                        fuzz_min=fuzz_min)["status"] in ("exact", "partial")]
