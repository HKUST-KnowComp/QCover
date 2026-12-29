"""Dataset-free helpers of a guarded refine experiment (the rules v4cap / n1_v4 use on 2wiki, importable under any
DQ_SETTING): stop a refine stage on a batch's API error before the run's finish, a 401 / 402 / 403 written to a log after
a mark, a judge file's completion (every verdict), moving a failed judge file aside, the truncation diagnosis of a refine
run (groups after the last group with an edit), the attempts that got no reply, and the paired permutation test.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

AUTH_ERR = re.compile(rb"Error code: 40[123]")


def _jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


# ---------------------------------------------------------------- stops
def stop_on_api_error():
    """A batch record with an API error ends the stage before run.finish (no completion marker)."""
    from qcover.refine import batch as BB
    orig = BB.BatchRun._record
    if getattr(orig, "_stop_api_error", False):
        return

    def rec(self, i, prop, *a, **k):
        r = orig(self, i, prop, *a, **k)
        if r.get("parse_status") == "api_error":
            raise SystemExit("refine batch %s: api_error (%s); stopped before finish" % (r.get("qid"), str(r.get("error"))[:160]))
        return r
    rec._stop_api_error = True
    BB.BatchRun._record = rec


def log_sizes(paths):
    return {Path(p): (Path(p).stat().st_size if Path(p).exists() else 0) for p in paths}


def new_auth_error(paths, mark):
    """A 401 / 402 / 403 written to one of the logs after the mark (sizes); a log not in the mark counts from 0."""
    for p in map(Path, paths):
        n = mark.get(p, 0)
        if p.exists() and p.stat().st_size > n:
            with open(p, "rb") as fh:
                fh.seek(n)
                m = AUTH_ERR.search(fh.read())
                if m:
                    return m.group(0).decode()
    return None


def done_judge(p):
    """A judge file exists and every row has a verdict."""
    if p is None or not Path(p).exists():
        return False
    rows = _jsonl(p) if Path(p).stat().st_size else []
    return all(r.get("verdict") is not None for r in rows)


def aside(p):
    """A judge file with failed verdicts is moved aside (its good calls replay from the cache)."""
    if p is not None and Path(p).exists() and not done_judge(p):
        dest = Path(p).with_name("%s.failed-%s" % (Path(p).name, time.strftime("%Y%m%d-%H%M%S")))
        shutil.move(str(p), str(dest))
        print("moved aside %s (failed verdicts)" % dest, flush=True)


# ---------------------------------------------------------------- truncation diagnosis
def group_of(qid):
    m = re.search(r"-g(\d+)-\d+$", qid or "")
    return int(m.group(1)) if m else None


def calls_of(rd, keys):
    """{batch key: [the last ok record of each call, in call order]}."""
    last = {}
    for a in _jsonl(Path(rd) / "llm_attempts.jsonl"):
        if a.get("status") == "ok" and a.get("key") in keys:
            last[(a["key"], a.get("call", 0))] = a
    out = defaultdict(list)
    for (k, _c), a in sorted(last.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        out[k].append(a)
    return out


def diag_run(rd, lim_fn, n_of=None):
    """Per batch of a run: cut or not (the final reply's finish_reason is length), edits parsed, limit, groups (the
    distinct groups of its question ids, in question order), the last group with an edit (edits attributed by qid); and
    the totals. Groups left without an edit by the cut (estimate) = the groups after the last group with an edit in the
    cut batches - the uncut batches' mean share of such groups x the cut batches' groups (at least 0). n_of(record): the
    number the limit is a function of (default: the batch's question ids)."""
    recs = _jsonl(Path(rd) / "queries.jsonl")
    calls = calls_of(rd, {r["qid"] for r in recs})
    rows, tail_share, ordered, n_uncut, speed = [], [], 0, 0, []
    for r in recs:
        cs = calls.get(r["qid"], [])
        for a in cs:
            u = a.get("usage") or {}
            if a.get("finish_reason") == "length" and not a.get("cached") and (a.get("latency_s") or 0) > 0:
                speed.append(u.get("completion_tokens", 0) / a["latency_s"])
        qids = r.get("batch_qids") or []
        groups = list(dict.fromkeys(g for g in (group_of(q) for q in qids) if g is not None))
        ed = r.get("edits") or []
        eg = [group_of(e.get("qid")) for e in ed]
        with_edit = {g for g in eg if g is not None}
        pos = [groups.index(g) + 1 for g in eg if g in groups]
        last = max(pos) if pos else 0
        cut = bool(cs) and cs[-1].get("finish_reason") == "length" and r.get("parse_status") == "ok"
        row = dict(key=r["qid"], questions=len(qids), groups=len(groups), limit=lim_fn(n_of(r) if n_of else len(qids)), parsed=len(ed),
                   ok=sum(1 for e in ed if e.get("status") == "ok"), last=last, after=len(groups) - last,
                   zero=sum(1 for g in groups if g not in with_edit), unattributed=sum(1 for g in eg if g not in groups),
                   cut=cut, failed=r.get("parse_status") != "ok", trunc_calls=r.get("llm_truncated", 0), calls=r.get("llm_calls", 0),
                   completion=cs[-1].get("usage", {}).get("completion_tokens", 0) if cs else 0)
        rows.append(row)
        if not cut and not row["failed"] and groups:
            n_uncut += 1
            tail_share.append(row["after"] / len(groups))
            ordered += all(a <= b for a, b in zip(pos, pos[1:]))
    cut_rows = [x for x in rows if x["cut"]]
    share = float(np.mean(tail_share)) if tail_share else 0.0
    tot = dict(batches=len(rows), calls=sum(x["calls"] for x in rows), trunc_calls=sum(x["trunc_calls"] for x in rows),
               batches_with_trunc=sum(1 for x in rows if x["trunc_calls"]), cut=len(cut_rows), failed=sum(1 for x in rows if x["failed"]),
               cut_questions=sum(x["questions"] for x in cut_rows), cut_groups=sum(x["groups"] for x in cut_rows),
               cut_parsed=sum(x["parsed"] for x in cut_rows), cut_ok=sum(x["ok"] for x in cut_rows), cut_limit=sum(x["limit"] for x in cut_rows),
               cut_at_limit=sum(1 for x in cut_rows if x["parsed"] >= x["limit"]), cut_after=sum(x["after"] for x in cut_rows),
               cut_zero=sum(x["zero"] for x in cut_rows), uncut_tail_share=share, uncut=n_uncut, uncut_ordered=ordered,
               groups_all=sum(x["groups"] for x in rows), zero_all=sum(x["zero"] for x in rows),
               lost_groups_est=max(0.0, sum(x["after"] for x in cut_rows) - share * sum(x["groups"] for x in cut_rows)),
               cut_speed_median=float(np.median(speed)) if speed else None, cut_speed_p10=float(np.percentile(speed, 10)) if speed else None)
    return rows, tot


def failed_attempts(p):
    """{status: (attempts, seconds waited)} for the attempts in an llm_attempts file that got no reply (status other than ok)."""
    out = {}
    for a in (_jsonl(p) if Path(p).exists() else []):
        st = a.get("status")
        if st != "ok":
            n, s = out.get(st, (0, 0.0))
            out[st] = (n + 1, s + float(a.get("latency_s") or 0))
    return out


# ---------------------------------------------------------------- statistics
def perm_p(sa, sb, n=10000, seed=2026):
    """Paired permutation test of the mean per-question pooled F1 difference (random sign flips, two-sided,
    p = (1 + #{|mean*| >= |mean|}) / (1 + n))."""
    import pooled as P
    pa, pb = P.pooled(sa, "f1"), P.pooled(sb, "f1")
    d = np.array([pa[q] - pb[q] for q in pa if q in pb])
    if not len(d):
        return None
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    hits = 0
    for at in range(0, n, 1000):                        # 1000 resamples at a time (memory)
        m = min(1000, n - at)
        null = np.abs((rng.choice((-1.0, 1.0), size=(m, len(d))) * d).mean(axis=1))
        hits += int((null >= obs - 1e-12).sum())
    return (1 + hits) / (n + 1)
