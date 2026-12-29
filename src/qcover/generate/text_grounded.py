"""Text-grounded question generation: questions from the passages, not the triples.

Same partition and the same anchors as query_set_v2_onepr; the generator sees
no triples.

  region mode   a region of the CERT partition: its anchor (the anchor of the
                region's query_set_v2_onepr main question), the names of its
                entities, and the passages around the anchor (anchor_passages):
                the source passages of the anchor's triples plus up to 3 of its
                non-hub neighbours' triples, a passage titled with the anchor first
  passage mode  one passage of the corpus, no partition, no anchor (control)

Prompt text-v1 (resources/prompts/text-v1.yaml): anchor-v2's anchor and
combination requirements; the answer must be stated in the passages; the
evidence sentences are quoted verbatim and the combination is declared. Request
settings are the generator's (configs generate: model, extra_body,
user_suffix, temperature, max_new_tokens, parse_retries), through the call
cache and the attempts log.

Checks (check_text_question) -- the premise checks of check_question_v2 that do
not need triples, and their text counterparts:
  check_format        question str, answer str / number, evidence a non-empty list of str
  check_anchor        OQ-1 verdict per anchor (question_mentions_anchor); n/a without anchor
  anchor_is_answer    an anchor the question does not name matches the answer
  check_anchor_v2     every anchor is named or is the answer
  check_banned        generate.banned_phrases and TEXT_BANNED not in the question
  check_evidence      every evidence sentence is in the passages (normalised
                      substring, else rapidfuzz partial_ratio >= EVIDENCE_FUZZ)
  check_answer        the answer is in an evidence sentence (normalised
                      substring, else partial_ratio >= generate.anchor_fuzz_min)
  composed            combination declared chain / constraint / comparison and
                      >= 2 evidence sentences (comparison: >= 1)
  all_checks_pass_text  format, banned, evidence, answer, anchor_v2
"""
from __future__ import annotations

import json

import numpy as np
from rapidfuzz import fuzz

from qcover import config
from qcover.generate.checks import _banned, answer_matches, joined_question, norm, question_mentions_anchor
from qcover.generate.llm import chat_request, parse_questions
from qcover.generate.prompts import load_prompt

VERSION = "text-v1"
SOURCE = "text_grounded"
TEXT_BANNED = ("passage", "the text", "document", "the above")
EVIDENCE_FUZZ = 90
V2 = config.REPO / "runs" / "query_set_v2_onepr"


# ---------------------------------------------------------------- sampling
def stratified(rows, key, n, rng):
    """Proportional allocation by `key` (largest remainder), uniform within a
    stratum, then a seeded shuffle of the sample. -> (sample, allocation)."""
    strata = {}
    for r in rows:
        strata.setdefault(key(r), []).append(r)
    names = sorted(strata)
    quota = {s: n * len(strata[s]) / len(rows) for s in names}
    alloc = {s: int(quota[s]) for s in names}
    for s in sorted(names, key=lambda s: quota[s] - alloc[s], reverse=True)[:n - sum(alloc.values())]:
        alloc[s] += 1
    out = []
    for s in names:
        idx = rng.choice(len(strata[s]), size=alloc[s], replace=False)
        out += [strata[s][i] for i in sorted(idx)]
    return [out[i] for i in rng.permutation(len(out))], alloc


def _jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def main_questions():
    """region -> its query_set_v2_onepr main question."""
    return {q["region"]: q for q in _jsonl(V2 / "questions.jsonl") if q.get("is_main")}


def sample_regions(n, seed=None):
    """n regions with a main question, stratified by position (core /
    periphery) x size bin. -> (region records, allocation {"position|bin": k})."""
    mains = main_questions()
    regions = [r for r in _jsonl(V2 / "regions.jsonl") if r["region"] in mains]
    rng = np.random.default_rng(config.seed() if seed is None else seed)
    rows, alloc = stratified(regions, lambda r: "%s|%s" % (r["position"], r["size_bin"]), n, rng)
    return rows, alloc


# ---------------------------------------------------------------- inputs
def title(text):
    """The title of a corpus passage ("Title: text")."""
    return str(text).split(":", 1)[0].strip()


MAX_NEIGHBOUR_PASSAGES = 3


def anchor_passages(region, anchor, sources, edge_list=None, hub_keys=(), max_extra=MAX_NEIGHBOUR_PASSAGES):
    """The passages around the anchor, from the triples' own sources
    (qcover.refine.passages.TripleSources: the passage each triple was
    extracted from), over the region's triples (triples + hub_triples):

      1. the sources of the triples with the anchor as head or tail
         (normalised name), in triple order
      2. then, if `edge_list` is given, up to `max_extra` more passages: the
         sources of the region triples of the anchor's direct neighbours --
         the other endpoints of the anchor's triples, hubs and literals
         (`hub_keys`, H_rel + literals as the partition uses) excluded --
         neighbours ranked by the number of triples they share with the
         anchor (more first, ties by name)
      3. a passage titled with the anchor first
    -> [(text_id, text)]."""
    a = norm(anchor)
    tri = region["triples"] + region["hub_triples"]
    touching = [t for t in tri if norm(t["head"]) == a or norm(t["tail"]) == a]
    out = sources.passages_for_edges([t["edge_list_idx"] for t in touching])
    if edge_list is not None and max_extra > 0:
        hub_keys = set(hub_keys)
        shared, names = {}, {}
        for t in touching:
            u, v = edge_list[t["edge_list_idx"]]
            k, nm = (v, t["tail"]) if norm(t["head"]) == a else (u, t["head"])
            if k in hub_keys or norm(nm) == a:
                continue
            shared[k] = shared.get(k, 0) + 1
            names[k] = nm
        have = {p[0] for p in out}
        extra = []
        for k in sorted(shared, key=lambda k: (-shared[k], norm(names[k]))):
            ids = [t["edge_list_idx"] for t in tri if t not in touching and k in edge_list[t["edge_list_idx"]]]
            for p in sources.passages_for_edges(ids):
                if p[0] not in have and len(extra) < max_extra:
                    have.add(p[0])
                    extra.append(p)
            if len(extra) >= max_extra:
                break
        out = out + extra
    lead = [p for p in out if norm(title(p[1])) == a]
    return lead + [p for p in out if p not in lead]


def build_text_messages(passages, anchor=None, entities=None, version=VERSION):
    """Chat messages for one call. `passages`: [(file_id, text)]; `anchor` None
    for passage mode."""
    p = load_prompt(version)
    block = "\n\n".join("[P%d] %s" % (k + 1, t) for k, (_f, t) in enumerate(passages))
    user = p["user"].format(
        ENTITIES_LINE=p["entities_line"] % "; ".join(entities) if entities else "",
        PASSAGES=block,
        ANCHOR_LINE=p["anchor_line"] % anchor if anchor else "",
        REQ1=p["req1_anchor"] if anchor else p["req1_free"],
        HINT=p["hint_anchor"] if anchor else "")
    return [{"role": "system", "content": p["system"]}, {"role": "user", "content": user}]


# ---------------------------------------------------------------- checks
def in_passages(sentence, passages, fuzz_min=EVIDENCE_FUZZ):
    s = norm(sentence)
    if not s:
        return False
    texts = [norm(t) for _f, t in passages]
    return any(s in t for t in texts) or any(fuzz.partial_ratio(s, t) >= fuzz_min for t in texts)


def check_text_question(q, anchors, passages, fuzz_min=None):
    fuzz_min = config.default()["generate"]["anchor_fuzz_min"] if fuzz_min is None else fuzz_min
    question = q.get("question") if isinstance(q.get("question"), str) else ""
    ev = q.get("evidence")
    ev = [e for e in ev if isinstance(e, str) and e.strip()] if isinstance(ev, list) else []
    res = dict(question=q.get("question"), answer=q.get("answer"), evidence=ev,
               combination=str(q.get("combination") or "").strip().lower())
    res["check_format"] = bool(question.strip() and isinstance(q.get("answer"), (str, int, float))
                               and str(q.get("answer")).strip() and ev)
    matches = [question_mentions_anchor(a, question, others=anchors, fuzz_min=fuzz_min) for a in anchors]
    res["anchor_matches"] = matches
    if not anchors:
        res["check_anchor"] = "n/a"
    elif any(m["status"] == "missing" for m in matches):
        res["check_anchor"] = "has_missing"
    elif all(m["status"] == "exact" for m in matches):
        res["check_anchor"] = "all_exact"
    else:
        res["check_anchor"] = "has_partial"
    missing = [m["anchor"] for m in matches if m["status"] == "missing"]
    as_answer = [a for a in missing if answer_matches(q.get("answer"), a, fuzz_min)]
    res["anchor_is_answer"] = bool(as_answer)
    res["check_anchor_v2"] = len(as_answer) == len(missing)
    low = question.lower()
    hits = [w for w in tuple(_banned()) + TEXT_BANNED if w in low]
    res["check_banned"] = not hits
    res["banned_hits"] = hits
    res["evidence_in_passages"] = [in_passages(e, passages) for e in ev]
    res["check_evidence"] = bool(ev) and all(res["evidence_in_passages"])
    # the passage each evidence sentence comes from (the first one it is found in)
    src = []
    for e in ev:
        hit = next((f for f, t in passages if in_passages(e, [(f, t)])), None)
        if hit is not None and hit not in src:
            src.append(hit)
    res["evidence_passages"] = src
    res["cross_passage"] = len(src) >= 2
    ans = norm(q.get("answer"))
    res["check_answer_strict"] = bool(ans) and any(ans in norm(e) or fuzz.partial_ratio(ans, norm(e)) >= fuzz_min
                                                   for e in ev)
    # relaxed: the evidence may name the answer by a pronoun or a short form --
    # the answer then matches the anchor or the title of an evidence passage
    ev_titles = [title(t) for _f, t in passages if any(in_passages(e, [(_f, t)]) for e in ev)]
    res["answer_matches_anchor"] = any(answer_matches(q.get("answer"), a, fuzz_min) for a in anchors)
    res["answer_matches_title"] = any(answer_matches(q.get("answer"), t, fuzz_min) for t in ev_titles)
    res["check_answer"] = bool(res["check_answer_strict"] or res["answer_matches_anchor"]
                               or res["answer_matches_title"])
    res.update(joined_question(question, q.get("answer")))
    comb = res["combination"]
    res["composed"] = comb in ("chain", "constraint", "comparison") and \
        (len(ev) >= 2 or comb == "comparison")
    res["all_checks_pass_text"] = bool(res["check_format"] and res["check_banned"] and res["check_evidence"]
                                       and res["check_answer"] and res["check_anchor_v2"]
                                       and res["check_not_joined"])
    return res


# ---------------------------------------------------------------- one call
def generate_text_one(client, job, model, extra_body, version=VERSION, sample_idx=0):
    """job: dict(kind="region"|"passage", key, passages, anchor, entities, meta
    [, version, check_anchors]) -> generation record (the question, its checks,
    the request). `check_anchors` (default [anchor]) are the entities the
    anchor checks look for -- in passage mode the passage title, which the
    prompt does not name as an anchor."""
    s = config.default()["generate"]
    version = job.get("version", version)
    parse_retries, suffix = int(s["parse_retries"]), s.get("user_suffix") or ""
    messages = build_text_messages(job["passages"], job.get("anchor"), job.get("entities"), version)
    if suffix:
        messages = [messages[0], dict(messages[1], content=messages[1]["content"] + "\n\n" + suffix)]
    body = chat_request(model, messages, s["temperature"], int(s["max_new_tokens"]), extra_body=extra_body)
    meta = dict(source=SOURCE, kind=job["kind"], key=job["key"], prompt_version=version)
    res, draw, calls = None, 0, 0
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    for call in range(parse_retries + 1):
        calls += 1
        res = client.complete(body, dict(meta, call=call), draw=draw, parse=parse_questions, sample_idx=sample_idx)
        if not res.get("cached"):
            for k in usage:
                usage[k] += int(((res.get("usage") or {}).get(k)) or 0)
        if res["status"] == "ok" and res["parse_status"] == "ok":
            break
        if res["status"] == "ok":
            draw += 1
        elif res["status"] == "missing_recording":
            break
    q = (res.get("parsed") or [{}])[0] if res["status"] == "ok" and res.get("parse_status") == "ok" else {}
    status = "ok" if q else (res["status"] if res["status"] != "ok" else "parse_failed")
    anchors = job.get("check_anchors") or ([job["anchor"]] if job.get("anchor") else [])
    checks = check_text_question(q, anchors, job["passages"]) if q else {}
    return dict(source=SOURCE, kind=job["kind"], key=job["key"], status=status, error=res.get("error"),
                anchor=job.get("anchor"), check_anchors=anchors, entities=job.get("entities"),
                passage_ids=[f for f, _t in job["passages"]], n_passages=len(job["passages"]),
                passage_words=sum(len(t.split()) for _f, t in job["passages"]),
                raw=res.get("text"), n_calls=calls, draw=draw, usage=usage, model=model,
                extra_body=dict(extra_body or {}), user_suffix=suffix, prompt_version=version,
                user_prompt=messages[1]["content"], **job.get("meta", {}), **checks)
