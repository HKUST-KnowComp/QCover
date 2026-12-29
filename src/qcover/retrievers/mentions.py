"""Does a text mention an entity name? -- the EXACT detector.

qcover has two mention detectors, deliberately kept apart:

    text_mentions_entity      here: exact, word-bounded, case-insensitive regex,
                              for any text. Today it produces the retrieval
                              metadata: whether a retrieved triple
                              ("head relation tail") mentions an anchor
                              (`anchor_names_in_text`), whether the question
                              names an endpoint of a retrieved triple
                              (`contains_query_entity`), which region entities
                              the question names (`mentioned_region_entities`).
    question_mentions_anchor  qcover.generate.checks: fuzzy (exact / partial /
                              missing). Checks that a generated question names
                              its anchors.

Decided (docs/open_questions.md, OQ-1): new results define "the question
mentions anchor a" by question_mentions_anchor, exact or partial
(qcover.mentions); this exact rule reproduces the REAfiner fields and is
reported alongside as a sensitivity analysis.

Merging them would change the retrieval metadata of the reported exp2 / exp4
runs, so they stay separate. Both reproduce those runs exactly
(tests/regression/test_mentions_regression.py).

Legacy source: REAfiner cheap_probes/exp2_run.py (mention_regex, mentions).
"""
from __future__ import annotations

import re
from functools import lru_cache


@lru_cache(maxsize=None)
def mention_regex(name):
    """Case-insensitive, word-bounded. A plain substring test would let
    'America' match inside 'American'."""
    return re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", re.IGNORECASE)


def text_mentions_entity(text, name):
    """True iff `name` occurs in `text` as a whole word sequence, ignoring case.

    Any text: a question, a retrieved triple rendered as "head relation tail",
    a passage. No normalisation -- punctuation must match literally ("s'appelle"
    does not match "s appelle"); the fuzzy generation check is
    qcover.generate.checks.question_mentions_anchor.
    """
    return bool(mention_regex(name).search(text))
