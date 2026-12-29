"""Prompt templates (resources/prompts/<version>.yaml, versioned, verbatim) and
the messages built from them.

A released version is never edited: a change is a new file with a new version
name, and every generation record carries the version it used.

Legacy source: REAfiner cheap_probes/exp4_gen.py (triple_lines, build_messages)
and exp2_run.py (the naive-v1 template).
"""
from __future__ import annotations

from functools import lru_cache

from qcover import config


@lru_cache(maxsize=None)
def load_prompt(version: str) -> dict:
    path = config.resources_dir() / "prompts" / (version + ".yaml")
    doc = config.load_yaml(str(path))
    if doc.get("version") != version:
        raise ValueError("%s declares version %r" % (path, doc.get("version")))
    return doc


def triple_lines(row):
    """Every triple of the region (hub triples included) as "[id] h | r | t",
    by edge_list_idx; returns (text, ids)."""
    items = set()
    for key in ("triples", "hub_triples"):
        for tr in row[key]:
            if tr["edge_list_idx"] is None:
                continue
            items.add((tr["edge_list_idx"], tr["head"], tr["relation"], tr["tail"]))
    items = sorted(items)
    return "\n".join("[%d] %s | %s | %s" % it for it in items), [it[0] for it in items]


def n_questions(row):
    rule = config.default()["generate"]["n_questions"]
    return rule["n_many"] if len(triple_lines(row)[1]) >= rule["threshold"] else rule["n_few"]


def build_messages(row, anchors, n, ablation=False, version=None):
    """Chat messages for one generation call; returns (messages, shown ids).

    `ablation`: no anchor line, no hint, the generic first requirement."""
    p = load_prompt(version or config.default()["generate"]["prompt_version"])
    triples, ids = triple_lines(row)
    hints = {int(k): v for k, v in p["hints"].items()}
    user = p["user"].format(
        TRIPLES=triples,
        ANCHOR_LINE="" if ablation else p["anchor_line"] % "; ".join(anchors),
        N=n,
        REQ1=p["req1_ablation"] if ablation else p["req1_anchor"],
        ANCHOR_HINT="" if ablation else hints.get(len(anchors), hints[3]))
    return [{"role": "system", "content": p["system"]},
            {"role": "user", "content": user}], ids


def build_naive_messages(facts, version="naive-v1"):
    """The exp2 baseline prompt; `facts` is the pre-formatted fact block."""
    p = load_prompt(version)
    return [{"role": "system", "content": p["system"]},
            {"role": "user", "content": p["user"].format(facts=facts)}]
