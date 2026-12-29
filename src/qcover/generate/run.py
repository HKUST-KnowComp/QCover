"""Plan and run generation calls; write generations.jsonl (and, through the
LLMClient, attempts.jsonl).

Arms (REAfiner exp4, task 2):
    anchor    one call per anchor group of the region
    split     if any group has more than one anchor: one call per anchor, alone
              (group_index 1000 + i), so "one group of k" and "k groups of one"
              compare on the same region
    ablation  no anchors, generic prompt, for the sources in `ablation_sources`

A call whose reply does not parse is asked again as a new draw, up to
generate.parse_retries more times; a transport failure is retried inside the
LLMClient. Resumable: jobs already in generations.jsonl are skipped.

Legacy source: REAfiner cheap_probes/exp4_gen.py (generate).
"""
from __future__ import annotations

import json
from pathlib import Path

from qcover.generate.llm import chat_request, parse_questions, settings
from qcover.generate.prompts import build_messages, n_questions


# The request settings of the runs made before the configured generator moved
# on (configs generate.*): REAfiner exp4 and exp5 (model qwen3-8b) and prompt_v2_pilot
# (qwen3.6-27b) all sent these. Their drivers and tests pass them explicitly so
# that a re-run sends the same requests and replays from the call cache.
EXP4_REQUEST = dict(extra_body={"enable_thinking": False}, max_tokens=1200, user_suffix="")


def plan_jobs(rows, groups, ablation_sources=("exp2_50",), only_regions=None,
              extra_ablation_regions=()):
    """rows: exported region records; groups: anchor_groups outputs.
    -> [(row, group, group_index, anchors, n_questions, mode)] in legacy order.

    The ablation arm runs for every region of `ablation_sources`, plus the
    (source, region) keys in `extra_ablation_regions`."""
    extra = set(extra_ablation_regions)
    by_region = {(g["source"], g["region"]): g for g in groups}
    jobs = []
    for row in rows:
        key = (row["source"], row["region"])
        if only_regions is not None and key not in only_regions:
            continue
        g = by_region[key]
        n_q = n_questions(row)
        for gi, anchors in enumerate(g["groups"]):
            jobs.append((row, g, gi, anchors, n_q, "anchor"))
        if any(len(x) > 1 for x in g["groups"]):
            for ai, anchor in enumerate(a for x in g["groups"] for a in x):
                jobs.append((row, g, 1000 + ai, [anchor], n_q, "split"))
        if row["source"] in ablation_sources or key in extra:
            jobs.append((row, g, -1, [], n_q, "ablation"))
    return jobs


def job_key(source, region, group_index, mode):
    return (source, int(region), int(group_index), mode)


def generate_one(client, row, g, gi, anchors, n_q, mode, model, extra_body, version=None,
                 cache_scope=None, sample_idx=0, parse_retries=None, user_suffix=None,
                 max_tokens=None):
    """One job -> its generation record (the LLM calls go through `client`).

    `cache_scope` (default generate.cache_scope): "request" -- identical
    requests share one cached reply; "job" -- the job key is part of the cache
    key, so every job is its own call. `sample_idx` > 0 asks for another
    sample of the same request on purpose (a separate cache key); the record
    carries it. `parse_retries` (default generate.parse_retries): how many new
    draws an unparseable reply may cost; a larger value on a re-run replays the
    draws already cached and asks only the new ones. `user_suffix` (default
    generate.user_suffix): text appended to the user prompt after a blank line
    (e.g. "/no_think"); "" appends nothing. The record carries it."""
    s = settings()
    parse_retries = s["parse_retries"] if parse_retries is None else int(parse_retries)
    user_suffix = (s.get("user_suffix") or "") if user_suffix is None else user_suffix
    max_tokens = int(s["max_new_tokens"] if max_tokens is None else max_tokens)
    cache_scope = cache_scope or s["cache_scope"]
    if cache_scope not in ("request", "job"):
        raise ValueError("cache_scope must be 'request' or 'job', got %r" % cache_scope)
    scope = (list(job_key(row["source"], row["region"], gi, mode))
             if cache_scope == "job" else None)
    version = version or s["prompt_version"]
    messages, ids = build_messages(row, anchors, n_q, ablation=(mode == "ablation"),
                                   version=version)
    if user_suffix:
        messages = [messages[0], dict(messages[1], content=messages[1]["content"] + "\n\n" + user_suffix)]
    body = chat_request(model, messages, s["temperature"], max_tokens,
                        extra_body=extra_body)
    meta = dict(source=row["source"], region=row["region"], group_index=gi, mode=mode,
                anchors=anchors, n_requested=n_q, prompt_version=version)
    res, draw, calls = None, 0, 0
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for call in range(parse_retries + 1):
        calls += 1
        res = client.complete(body, dict(meta, call=call), draw=draw, parse=parse_questions,
                              scope=scope, sample_idx=sample_idx)
        for k in usage:
            usage[k] += int(((res.get("usage") or {}).get(k)) or 0)
        if res["status"] == "ok" and res["parse_status"] == "ok":
            break
        if res["status"] == "ok":
            draw += 1                         # an unparseable reply: ask for a new draw
        elif res["status"] == "missing_recording":
            break
    if res["status"] != "ok":
        status, error, raw, qs = res["status"], res["error"], None, []
    elif res["parse_status"] == "ok":
        status, error, raw, qs = "ok", None, res["text"], res["parsed"]
    else:
        status, error, raw, qs = "parse_failed", res["parse_error"], res["text"], []
    return dict(source=row["source"], region=row["region"], group_index=gi, mode=mode,
                anchors=anchors, n_requested=n_q, n_calls=calls, status=status, error=error,
                chosen_k=g["chosen_k"], rho_planned=g["rho_planned"],
                size_bin=row["size_bin"], position=row["position"],
                shown_edge_ids=ids, prompt_version=version,
                system_prompt=messages[0]["content"], user_prompt=messages[1]["content"],
                raw=raw, questions=qs, model=model, usage=usage, sample_idx=int(sample_idx),
                temperature=s["temperature"], extra_body=dict(extra_body or {}),
                draw=draw, parse_retries=parse_retries, user_suffix=user_suffix,
                max_tokens=max_tokens)


def generate(jobs, client, gen_path, model, extra_body, version=None, log=None,
             cache_scope=None, parse_retries=None, user_suffix=None, max_tokens=None):
    """Run the jobs not yet in `gen_path`, appending one record per job."""
    gen_path = Path(gen_path)
    done = set()
    if gen_path.exists():
        for line in open(gen_path, encoding="utf-8"):
            d = json.loads(line)
            done.add(job_key(d["source"], d["region"], d["group_index"], d["mode"]))
    todo = [j for j in jobs if job_key(j[0]["source"], j[0]["region"], j[2], j[5]) not in done]
    out = []
    with open(gen_path, "a", encoding="utf-8") as fg:
        for n, (row, g, gi, anchors, n_q, mode) in enumerate(todo, 1):
            rec = generate_one(client, row, g, gi, anchors, n_q, mode, model, extra_body, version,
                               cache_scope, parse_retries=parse_retries,
                               user_suffix=user_suffix, max_tokens=max_tokens)
            fg.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fg.flush()
            out.append(rec)
            if log:
                log("%3d/%d %-8s region %5d group %4d %-8s -> %-14s %d questions"
                    % (n, len(todo), row["source"], row["region"], gi, mode, rec["status"],
                       len(rec["questions"])))
    return out


def default_endpoint(model=None, extra_body=None):
    """(model, extra_body) for generation: configs generate.model /
    generate.extra_body unless given (qcover.generate.llm.generation_endpoint)."""
    from qcover.generate.llm import generation_endpoint
    return generation_endpoint(model, extra_body)
