"""Check mode: compare a region's triples with source passages, edit by quoted evidence.

DeepRefine's own refine() is not used (no retrieval, no answerability judgement,
no abduction). For every item -- a region (triples + its passages, with or
without its question) or a passage (its passage + the triples extracted from
it) -- one LLM call with prompt check-v1 / check-v1-question proposes edits as
JSON; each edit is validated and then written through DeepRefine's own
_insert_edge / _delete_edge (recorded by runner.WriteLog). No DeepRefine code
is changed.

  insert   _insert_edge(s, r, o)
  delete   _delete_edge(s, o) of a target triple given in the input
  replace  _delete_edge of the target triple, then _insert_edge of the new triple
           (a triple-level replacement; replace_node, which renames an entity
           everywhere, is never used)

Validation (an edit failing it is recorded with its status and not written):
op one of the three; a triple of three non-empty strings for insert / replace;
target one of the input's triple ids for replace / delete; evidence found word
for word in the input passages (case, quotes and whitespace ignored); at most
MAX_EDITS edits per item (the rest: over_limit).

Order: items are written one at a time in their fixed order on one KG copy
(cumulative, single writer). Calls run ahead in parallel on the input as the KG
stood when the call was sent; before an item is written its input is rendered
again from the current KG, and if it changed (an earlier item deleted or
replaced one of its triples) the item is asked again with the new input -- the
result equals a strictly sequential run.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from qcover.refine.runner import RefineRun, changed_kg

MAX_EDITS = 10
MAX_PASSAGES, MAX_WORDS = 6, 1500
OPS = ("insert", "replace", "delete")
PARSE_RETRIES = 2


# ---------------------------------------------------------------- inputs
def select_passages(cands, first_titles=(), max_passages=MAX_PASSAGES, max_words=MAX_WORDS):
    """cands: [(text_id, text, weight)] in their natural order. Passages whose title is
    in `first_titles` first, then by weight (descending), ties in the given order; at
    most max_passages and max_words words (the first passage is cut to max_words if
    longer). -> (chosen [(text_id, text)], dropped passages, words cut)."""
    from qcover.generate.text_grounded import title
    first = {t.strip().lower() for t in first_titles}
    order = sorted(range(len(cands)), key=lambda i: (title(cands[i][1]).strip().lower() not in first,
                                                     -cands[i][2], i))
    chosen, words, dropped, cut = [], 0, 0, 0
    for k, i in enumerate(order):
        tid, text, _w = cands[i]
        n = len(text.split())
        if len(chosen) >= max_passages or (chosen and words + n > max_words):
            dropped = len(order) - k
            break
        if not chosen and n > max_words:
            cut = n - max_words
            text = " ".join(text.split()[:max_words])
            n = max_words
        chosen.append((tid, text))
        words += n
    return chosen, dropped, cut


def render(kg, edges, passages):
    """-> (triple lines "[Tk] s | r | o", {Tk: (u, v, s, r, o)}, passage lines "[Pk] text")
    for the edges still in the KG (current relation)."""
    tmap, lines = {}, []
    for u, v in edges:
        if not kg.has_edge(u, v):
            continue
        tid = "T%d" % (len(tmap) + 1)
        s, r, o = kg.nodes[u].get("id", u), kg.edges[u, v].get("relation", ""), kg.nodes[v].get("id", v)
        tmap[tid] = (u, v, s, r, o)
        lines.append("[%s] %s | %s | %s" % (tid, s, r, o))
    plines = ["[P%d] %s" % (k + 1, t) for k, (_tid, t) in enumerate(passages)]
    return lines, tmap, plines


def messages(version, triple_lines, passage_lines, question=None, max_edits=MAX_EDITS):
    from qcover.generate.prompts import load_prompt
    p = load_prompt(version)
    fmt = dict(TRIPLES="\n".join(triple_lines) or "(none)", PASSAGES="\n\n".join(passage_lines) or "(none)",
               MAX_EDITS=max_edits)
    if question is not None:
        fmt["QUESTION"] = question
    return [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"].format(**fmt)}]


# ---------------------------------------------------------------- reply
def parse_reply(raw):
    """-> (status, [edit dicts], error): ok with the edits list (possibly empty)."""
    import json_repair
    if raw is None or not str(raw).strip():
        return "empty", None, None
    try:
        d = json_repair.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return "parse_error", None, type(exc).__name__ + ": " + str(exc)
    if isinstance(d, dict):
        d = d.get("edits")
    if not isinstance(d, list) or not all(isinstance(e, dict) for e in d):
        return "parse_error", None, "no edits list"
    return "ok", d, None


_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def norm_text(s):
    s = str(s or "").translate(_QUOTES).lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" \"'.,;:")


def evidence_ok(evidence, passage_text_norm):
    e = norm_text(evidence)
    return bool(e) and e in passage_text_norm


def validate(edits, tmap, passages, max_edits=MAX_EDITS):
    """-> [dict(op, target, old, triple, evidence, status)] in reply order."""
    ptext = " ".join(norm_text(t) for _tid, t in passages)
    out = []
    for e in edits:
        op = str(e.get("op", "")).strip().lower()
        target = str(e.get("target", "") or "").strip().strip("[]")
        tri = e.get("triple")
        row = dict(op=op, target=target or None, old=None, triple=None, evidence=str(e.get("evidence", "") or ""),
                   status="ok")
        if op not in OPS:
            row["status"] = "bad_op"
        elif op in ("insert", "replace") and not (isinstance(tri, (list, tuple)) and len(tri) == 3
                                                    and all(str(x).strip() for x in tri)):
            row["status"] = "bad_triple"
        elif op in ("replace", "delete") and target not in tmap:
            row["status"] = "bad_target"
        elif not evidence_ok(row["evidence"], ptext):
            row["status"] = "bad_evidence"
        if op in ("insert", "replace") and isinstance(tri, (list, tuple)) and len(tri) == 3:
            row["triple"] = [str(x).strip() for x in tri]
        if target in tmap:
            row["old"] = list(tmap[target][2:])
        if row["status"] == "ok" and sum(1 for r in out if r["status"] == "ok") >= max_edits:
            row["status"] = "over_limit"
        out.append(row)
    return out


def describe(edit):
    if edit["op"] == "insert":
        return "Insert the fact: (%s, %s, %s)" % tuple(edit["triple"])
    if edit["op"] == "delete":
        return "Delete the fact: (%s, %s, %s)" % tuple(edit["old"])
    return "Replace the fact (%s, %s, %s) by (%s, %s, %s)" % (tuple(edit["old"]) + tuple(edit["triple"]))


# ---------------------------------------------------------------- run
class CheckRun(RefineRun):
    """items: [dict(key, question (None = not shown), edges [(u, v)], passages
    [(text_id, text)], meta)] in their fixed order. `client` an LLMClient (the call
    cache and attempts log), `model` / `extra` the request body's model and
    extra_body."""

    def __init__(self, run_name, items, client, model, extra, root=None, settings=None, workers=8,
                 version_question="check-v1-question", version_plain="check-v1", max_tokens=2048):
        queries = [dict(qid=it["key"], query=it.get("question") or it["key"]) for it in items]
        super().__init__(run_name, queries, root=root, settings=settings)
        self.items, self.client, self.model, self.extra = items, client, model, extra
        self.workers, self.max_tokens = workers, max_tokens
        self.versions = (version_question, version_plain)

    # one call (and its parse retries) on a rendered input
    def _version(self, item):
        return self.versions[0] if item.get("question") is not None else self.versions[1]

    def _input(self, item):
        lines, tmap, plines = render(self.dr.kg, item["edges"], item["passages"])
        return lines, tmap, plines

    def _propose(self, item, lines, plines):
        from qcover.generate.llm import chat_request
        body = chat_request(self.model, messages(self._version(item), lines, plines, item.get("question")),
                            0.0, self.max_tokens, extra_body=self.extra or None)
        stats = Counter()
        res, draw = None, 0
        t0 = time.monotonic()
        for call in range(PARSE_RETRIES + 1):
            res = self.client.complete(body, {"phase": "check", "key": item["key"], "call": call}, draw=draw,
                                       parse=parse_reply)
            stats["calls"] += 1
            stats["cached"] += bool(res.get("cached"))
            u = res.get("usage") or {}
            if not res.get("cached"):
                stats["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
                stats["completion_tokens"] += int(u.get("completion_tokens") or 0)
            stats["thinking"] += bool(res.get("thinking"))
            stats["truncated"] += res.get("finish_reason") == "length"
            if res["status"] != "ok" or res.get("parse_status") == "ok":
                break
            draw += 1
        stats["seconds"] = time.monotonic() - t0
        ok = res["status"] == "ok" and res.get("parse_status") == "ok"
        return dict(status=res["status"] if res["status"] != "ok" else res.get("parse_status"),
                    edits=res.get("parsed") if ok else None, raw=res.get("text"), stats=dict(stats))

    def _apply(self, edit):
        dr = self.dr
        if edit["op"] == "insert":
            calls = [("_insert_edge", tuple(edit["triple"]))]
        elif edit["op"] == "delete":
            calls = [("_delete_edge", (edit["old"][0], edit["old"][2]))]
        else:
            calls = [("_delete_edge", (edit["old"][0], edit["old"][2])), ("_insert_edge", tuple(edit["triple"]))]
        err = None
        for name, args in calls:
            try:
                getattr(dr, name)(*args)
            except Exception as exc:  # noqa: BLE001 -- recorded, the run goes on
                err = type(exc).__name__ + ": " + str(exc)
                break
        writes = self.writes.take()
        eff = bool(writes) and err is None and len(writes) == len(calls) and all(changed_kg(w) for w in writes)
        return writes, eff, err

    def refine_all(self, stop_after=None):
        """Every remaining item in order; checkpoint every settings['checkpoint_every'].
        `stop_after` stops after that many items of this call, without a checkpoint."""
        every = int(self.settings["checkpoint_every"])
        n = 0
        ahead = max(1, 2 * self.workers)
        pool = ThreadPoolExecutor(max_workers=self.workers)
        pending = {}                                 # index -> (rendered input, future)
        try:
            while self.done < len(self.items):
                if stop_after is not None and n >= stop_after:
                    return False
                last = len(self.items) if stop_after is None else min(len(self.items), self.done + stop_after - n)
                for j in range(self.done, min(last, self.done + ahead)):
                    if j not in pending:
                        lines, _tmap, plines = self._input(self.items[j])
                        pending[j] = ((lines, plines), pool.submit(self._propose, self.items[j], lines, plines))
                i = self.done
                sent, fut = pending.pop(i)
                prop = fut.result()
                lines, tmap, plines = self._input(self.items[i])
                reproposed = (lines, plines) != sent
                if reproposed:
                    prop2 = self._propose(self.items[i], lines, plines)
                    for k, v in prop["stats"].items():
                        if k != "seconds":
                            prop2["stats"][k] = prop2["stats"].get(k, 0) + v
                    prop = prop2
                self._record(i, prop, lines, tmap, plines, reproposed)
                self.done += 1
                n += 1
                if every and self.done % every == 0 and self.done < len(self.items):
                    self.checkpoint()
            return True
        finally:
            for _s, f in pending.values():
                f.cancel()
            pool.shutdown(wait=True)

    def _record(self, i, prop, lines, tmap, plines, reproposed):
        item = self.items[i]
        t0 = time.monotonic()
        enc0 = Counter(self.encoder.stats)
        nodes0, edges0 = self.dr.kg.number_of_nodes(), self.dr.kg.number_of_edges()
        edits = validate(prop["edits"] or [], tmap, item["passages"]) if prop["edits"] is not None else []
        writes = []
        for k, e in enumerate(edits):
            e["description"] = describe(e) if e["status"] == "ok" else None
            if e["status"] != "ok":
                continue
            ws, eff, err = self._apply(e)
            e.update(effective=eff, error=err, write_outcomes=[w.get("outcome") for w in ws])
            for w in ws:
                w["edit"] = k
            writes += ws
        st = prop["stats"]
        write_s = time.monotonic() - t0
        rec = dict(index=i, qid=item["key"], query=item.get("question") or "", set=self.name,
                   time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   question_shown=item.get("question") is not None, meta=item.get("meta"),
                   n_triples=len(lines), n_passages=len(plines), reproposed=reproposed,
                   parse_status=prop["status"], raw=prop["raw"], edits=edits,
                   edit_status=dict(Counter(e["status"] for e in edits)),
                   effective=dict(Counter(e["op"] for e in edits if e.get("effective"))),
                   latency_s=round(st.get("seconds", 0) + write_s, 3), error=None,
                   time_split=dict(llm_wait_s=round(st.get("seconds", 0), 3),
                                   embed_s=round(self.encoder.stats["seconds"] - enc0["seconds"], 3),
                                   write_s=round(write_s, 3), local_s=0.0),
                   llm_calls=st.get("calls", 0), llm_cached=st.get("cached", 0), llm_failed=int(prop["status"] != "ok"),
                   llm_attempts=st.get("calls", 0), llm_thinking=st.get("thinking", 0),
                   llm_truncated=st.get("truncated", 0), prompt_tokens=st.get("prompt_tokens", 0),
                   completion_tokens=st.get("completion_tokens", 0),
                   total_tokens=st.get("prompt_tokens", 0) + st.get("completion_tokens", 0),
                   embed_calls=self.encoder.stats["calls"] - enc0["calls"],
                   embed_texts=self.encoder.stats["texts"] - enc0["texts"],
                   embed_texts_cached=self.encoder.stats["texts_cached"] - enc0["texts_cached"],
                   steps=0, judgements=[], answerable_first=False, answerable_last=False, abduction=False,
                   actions_raw=None, actions_proposed=len(edits),
                   actions_executed=sum(1 for e in edits if e["status"] == "ok"),
                   inserts_deletes_changing_kg=sum(1 for w in writes if changed_kg(w)),
                   writes_changing_kg=sum(1 for w in writes if changed_kg(w)),
                   write_outcomes=dict(Counter("%s:%s" % (w["op"], w.get("outcome")) for w in writes)),
                   writes=writes,
                   kg_nodes_delta=self.dr.kg.number_of_nodes() - nodes0,
                   kg_edges_delta=self.dr.kg.number_of_edges() - edges0,
                   kg_nodes=self.dr.kg.number_of_nodes(), kg_edges=self.dr.kg.number_of_edges())
        with open(self.p("queries.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec
