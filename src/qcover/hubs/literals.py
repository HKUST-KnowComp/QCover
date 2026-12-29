"""Literal nodes (dates, years, numbers), detected from the node name alone.

The patterns live in resources/literal_patterns.yaml; see the comments there
for the ordering rule and the deliberate non-literals.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from qcover import config

_HAS_DIGIT = re.compile(r"\d")


@lru_cache(maxsize=None)
def patterns():
    """[(kind, compiled pattern)] in match order."""
    raw = config.load_yaml(str(config.resources_dir() / "literal_patterns.yaml"))
    out = []
    for p in raw["patterns"]:
        src = p["pattern"].replace("{MONTH}", raw["month"])
        out.append((p["kind"], re.compile(src, re.I if p.get("ignore_case") else 0)))
    return out


def literal_kind(name):
    """The kind of the first pattern the whole (stripped) name matches, or None."""
    s = str(name or "").strip()
    if not s:
        return None
    for kind, pat in patterns():
        if pat.match(s):
            return kind
    return None


def literal_mask(names):
    """(bool mask over names, kind per name)."""
    kinds = [literal_kind(nm) for nm in names]
    return np.array([k is not None for k in kinds], dtype=bool), kinds


def has_digit(name):
    return bool(_HAS_DIGIT.search(str(name or "")))
