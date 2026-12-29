"""Edit precision: is a KG edit DeepRefine made correct according to the passages
it was given (the query's original_chunk)?

  sample_edits   n top-level writes that changed the KG (outcome added /
                 deleted / replaced), seeded
  describe_edit  the edit as text: inserted fact; deleted fact with its
                 relation in kg_before; replaced entity and its new name
  judge_edit     the judge (prompt edit-v1, temperature 0, through the call
                 cache): correct / incorrect / unknown and a reason; version
                 edit-v1-nq for an edit that has no question (control N1)
"""
from __future__ import annotations

import hashlib

import numpy as np

VERSION = "edit-v1"
VERDICTS = ("correct", "incorrect", "unknown")


def sample_edits(records, n, seed):
    """records: a refine run's queries.jsonl rows -> [(record, write index, write)]."""
    cand = [(r, j, w) for r in records for j, w in enumerate(r["writes"])
            if w.get("outcome") in ("added", "deleted", "replaced")]
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(cand), size=min(n, len(cand)), replace=False)) if cand else []
    return [cand[i] for i in pick], len(cand)


def _key(name):
    return hashlib.sha256((name + "_entity").encode("utf-8")).hexdigest()


def describe_edit(w, kg_before=None):
    a = w["args"]
    if w["op"] == "insert_edge":
        return "Insert the fact: (%s, %s, %s)" % (a[0], a[1], a[-1])
    if w["op"] == "delete_edge":
        rel = "?"
        if kg_before is not None:
            u, v = _key(a[0]), _key(a[-1])
            if kg_before.has_edge(u, v):
                rel = kg_before.edges[u, v].get("relation", "?")
        return "Delete the fact: (%s, %s, %s)" % (a[0], rel, a[-1])
    return 'Replace the entity "%s" by "%s" (its facts move to the new name)' % (a[0], a[-1])


def edit_messages(question, edit, passages, version=VERSION):
    from qcover.generate.prompts import load_prompt
    p = load_prompt(version)
    block = "\n\n".join("[P%d] %s" % (k + 1, t) for k, t in enumerate(passages)) or "(none)"
    user = p["user"].format(QUESTION=question, EDIT=edit, PASSAGES=block)
    return [{"role": "system", "content": p["system"]}, {"role": "user", "content": user}]


def parse_verdict(raw):
    import json_repair
    if raw is None or not str(raw).strip():
        return "empty", None, None
    try:
        d = json_repair.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return "parse_error", None, type(exc).__name__ + ": " + str(exc)
    v = str(d.get("verdict", "")).strip().lower() if isinstance(d, dict) else ""
    if v in VERDICTS:
        return "ok", dict(verdict=v, reason=str(d.get("reason") or "")), None
    return "parse_error", None, "verdict not one of %s" % (VERDICTS,)


def judge_edit(client, model, extra_body, item, max_tokens=300, parse_retries=2, version=VERSION):
    """item: dict(key, question, edit, passages[str]) -> dict(verdict | None, reason, status). edit-v1-nq ignores
    the question."""
    from qcover.generate.llm import chat_request
    body = chat_request(model, edit_messages(item.get("question", ""), item["edit"], item["passages"], version=version), 0.0, max_tokens,
                        extra_body=extra_body or None)
    res, draw = None, 0
    for call in range(parse_retries + 1):
        res = client.complete(body, {"phase": "edit_judge", "key": item["key"], "call": call}, draw=draw,
                              parse=parse_verdict)
        if res["status"] != "ok" or res["parse_status"] == "ok":
            break
        draw += 1
    ok = res["status"] == "ok" and res.get("parse_status") == "ok"
    return dict(verdict=res["parsed"]["verdict"] if ok else None, reason=res["parsed"]["reason"] if ok else None,
                status=res["status"] if res["status"] != "ok" else res.get("parse_status"), raw=res.get("text"),
                model=model, prompt_version=version)
