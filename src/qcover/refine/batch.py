"""Batch refine: one call refines a batch of questions about one part of the graph.

Prompts batch-v1 (per-question judgements, then edits) and batch-v1-direct (edits only).
Input: the triples of the part (no retrieval), the batch's passages, the batch's questions
numbered Q1..Qn. Output JSON: {"judgements": [{qid, answerable, problem, evidence}],
"edits": [{qid, op, target?, triple, evidence}]}.
batch-v1-nq (control N1 of batch-v1-direct): the same triples and passages, no question
anywhere -- not in the prompt, no qid on an edit, and the relation update of an edit gets an
empty question (_se_query ""); the edit limit is still max_edits_for(the batch's size). batch-v2-nq: batch-v1-nq
with one more paragraph (as batch-v2-direct over batch-v1-direct). batch-v1-nq-chain / batch-v1-nq-mh (multi-hop
pilot): batch-v1-nq with a chain sentence / with questions generated from the passages (shown, never a qid).
An item may set its own edit limit (max_edits; control N3: passage batches without questions).
batch-v3-direct (action space v2): insert and replace only, each with a passage id; see the block above validate_v3
for its write rules (no relation merge by default, replace = old_fact-confirmed delete + insert). batch-v3-direct-noq:
batch-v3-direct without the query set (as batch-v1-nq: no question in the prompt, no qid on an edit, old_fact judged
with an empty question); the item's own edit limit.

Edits: insert (a new triple) and fix_relation (a triple of the input, same subject and
object, corrected relation). Both are written through the DeepRefine instance's
_insert_edge -- with qcover.refine.single_edge's subclass (insert_only) an insert onto a
pair that already has an edge becomes that subclass's relation update (replace or merge,
judged on the edit's question and the batch's passages), exactly as in a single-question
refine. Nothing is deleted. Validation (a failing edit is recorded and not written): op
one of the two; a triple of three non-empty strings; qid one of the batch's; evidence a
passage sentence found word for word (case, quotes and whitespace ignored); for
fix_relation, a target among the input's triple ids whose subject and object the triple
keeps; at most max_edits edits (the rest: over_limit).
Order, re-asking and records as qcover.refine.check.CheckRun (cumulative, single writer).
"""
from __future__ import annotations

import json
import time
from collections import Counter

from qcover.refine.check import CheckRun, evidence_ok, norm_text, render
from qcover.refine.node_source import evidence_source
from qcover.refine.runner import changed_kg

OPS = ("insert", "fix_relation")
PARSE_RETRIES = 2
NO_QUERY_VERSIONS = ("batch-v1-nq", "batch-v2-nq", "batch-v1-nq-chain", "batch-v1-nq-mh", "batch-v1-nq-2step", "batch-v3-direct-noq",
                     "batch-v3-direct-noq2")
NQ_WITH_QUESTIONS = ("batch-v1-nq-mh",)        # no qid on an edit, but generated questions in the prompt


def no_query(version):
    return version in NO_QUERY_VERSIONS


def max_edits_for(n_queries):
    return max(10, 3 * n_queries)


def item_max_edits(item):
    """The item's own limit (max_edits), else max_edits_for(its questions)."""
    return item.get("max_edits") or max_edits_for(len(item["qids"]))


def query_lines(questions):
    return ["[Q%d] %s" % (k + 1, q) for k, q in enumerate(questions)]


def messages(version, triple_lines, passage_lines, questions, max_edits):
    from qcover.generate.prompts import load_prompt
    p = load_prompt(version)
    fmt = dict(TRIPLES="\n".join(triple_lines) or "(none)", PASSAGES="\n\n".join(passage_lines) or "(none)",
               QUERIES="\n".join(query_lines(questions)), MAX_EDITS=max_edits)
    if no_query(version) and version not in NQ_WITH_QUESTIONS:
        del fmt["QUERIES"]                          # a template asking for {QUERIES} fails here instead of being filled
    return [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"].format(**fmt)}]


def parse_reply(raw):
    """-> (status, dict(judgements [..] or None, edits [..]), error)."""
    import json_repair
    if raw is None or not str(raw).strip():
        return "empty", None, None
    try:
        d = json_repair.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return "parse_error", None, type(exc).__name__ + ": " + str(exc)
    if not isinstance(d, dict):
        return "parse_error", None, "not an object"
    edits = d.get("edits")
    js = d.get("judgements")
    if not isinstance(edits, list) or not all(isinstance(e, dict) for e in edits):
        return "parse_error", None, "no edits list"
    if js is not None and not (isinstance(js, list) and all(isinstance(j, dict) for j in js)):
        return "parse_error", None, "judgements not a list"
    return "ok", dict(judgements=js, edits=edits), None


def _qid(x, n):
    s = str(x or "").strip().strip("[]").upper()
    if s.startswith("Q") and s[1:].isdigit() and 1 <= int(s[1:]) <= n:
        return int(s[1:]) - 1
    return None


def judgements_by_query(js, n):
    """-> list of n entries: None (no judgement) or dict(answerable, problem, evidence); the first per query counts."""
    out = [None] * n
    for j in js or []:
        k = _qid(j.get("qid"), n)
        if k is None or out[k] is not None:
            continue
        a = j.get("answerable")
        if isinstance(a, str):
            a = {"true": True, "yes": True, "false": False, "no": False}.get(a.strip().lower())
        out[k] = dict(answerable=a if isinstance(a, bool) else None, problem=j.get("problem"), evidence=str(j.get("evidence") or ""))
    return out


def validate(edits, tmap, passages, n, max_edits, need_qid=True):
    """-> [dict(op, qindex, target, old, triple, evidence, status)] in reply order. need_qid False (batch-v1-nq): no
    question check, qindex None (a qid in the reply is ignored)."""
    ptext = " ".join(norm_text(t) for _tid, t in passages)
    out = []
    for e in edits:
        op = str(e.get("op", "")).strip().lower()
        target = str(e.get("target", "") or "").strip().strip("[]")
        tri = e.get("triple")
        k = _qid(e.get("qid"), n) if need_qid else None
        row = dict(op=op, qindex=k, target=target or None, old=None, triple=None, evidence=str(e.get("evidence", "") or ""), status="ok")
        ok_tri = isinstance(tri, (list, tuple)) and len(tri) == 3 and all(str(x).strip() for x in tri)
        if ok_tri:
            row["triple"] = [str(x).strip() for x in tri]
        if target in tmap:
            row["old"] = list(tmap[target][2:])
        if op not in OPS:
            row["status"] = "bad_op"
        elif not ok_tri:
            row["status"] = "bad_triple"
        elif need_qid and k is None:
            row["status"] = "bad_qid"
        elif op == "fix_relation" and target not in tmap:
            row["status"] = "bad_target"
        elif op == "fix_relation" and (norm_text(row["triple"][0]) != norm_text(row["old"][0]) or
                                       norm_text(row["triple"][2]) != norm_text(row["old"][2])):
            row["status"] = "endpoints_changed"
        elif not evidence_ok(row["evidence"], ptext):
            row["status"] = "bad_evidence"
        if row["status"] == "ok" and sum(1 for r in out if r["status"] == "ok") >= max_edits:
            row["status"] = "over_limit"
        out.append(row)
    return out


def describe(edit):
    if edit.get("op") == "replace" and edit.get("old"):
        return "Replace the fact: (%s, %s, %s) -> (%s, %s, %s)" % (tuple(edit["old"]) + tuple(edit["triple"]))
    return "Insert the fact: (%s, %s, %s)" % tuple(edit["triple"])


# ---------------------------------------------------------------- action space v2 (batch-v3-direct)
# insert (s, r, o): a fact of the passages none of the triples gives. On a pair that already has an edge (either
# direction): the same relation under the loose rule (rel_loose) -> noop_synonym, no write; another relation ->
# skipped_existing_pair (existing_pair="skip") or the single_edge relation update as before (existing_pair="merge").
# replace (old -> new): old must be one of the batch's input triples (each part equal after norm_text), new keeps one
# of its ends; the evidence check as insert's; then the old_fact judge on the old triple (judge(question, (s, r, o),
# passages) -> verdict): "correct" -> old_not_wrong (rejected); else the old edge is deleted and the new one inserted
# (new nodes as needed, no node deleted). A new pair (not the old one) that already has an edge: same relation -> the
# old edge is deleted only (replaced_existing); another relation -> new_pair_exists (rejected; "merge": inserted as
# insert would be).
V3_VERSIONS = ("batch-v3-direct", "batch-v3-direct-noq", "batch-v3-direct-noq2")   # -noq: no query set (control N1 of V4-500); -noq2: its minimal-deletion task sentence
OPS_V3 = ("insert", "replace")
AUX = {"was", "is", "were", "are", "has", "had", "been"}
PREP = {"by", "in", "on", "at", "of", "to", "for", "from", "with", "as", "into", "onto", "upon"}
_STEM = []


def is_v3(version):
    return version in V3_VERSIONS


def rel_strict(r):
    """Lowercase; "_" and "-" to spaces; leading was / is / were / are / has / had / been dropped; spaces collapsed."""
    ws = str(r).lower().replace("_", " ").replace("-", " ").split()
    while ws and ws[0] in AUX:
        ws = ws[1:]
    return " ".join(ws)


def rel_loose(r):
    """rel_strict, then trailing prepositions dropped (one word kept) and every word Porter-stemmed."""
    if not _STEM:
        from nltk.stem import PorterStemmer
        _STEM.append(PorterStemmer())
    ws = rel_strict(r).split()
    while len(ws) > 1 and ws[-1] in PREP:
        ws = ws[:-1]
    return " ".join(_STEM[0].stem(w) for w in ws)


def same_relation(existing, new):
    """`new` equals one of the ("; "-separated) relations of `existing` under the loose rule."""
    n = rel_loose(new)
    return any(rel_loose(x) == n for x in (str(existing).split(";") or [""]) if x.strip()) or rel_loose(existing) == n


def norm_triple(t):
    return tuple(norm_text(x) for x in t)


def match_old(old, tmap):
    """The input triple id whose (s, r, o) equals `old` part by part after norm_text, else None."""
    key = norm_triple(old)
    for tid, (_u, _v, s, r, o) in tmap.items():
        if norm_triple((s, r, o)) == key:
            return tid
    return None


def keeps_end(old, new):
    ends = {norm_text(old[0]), norm_text(old[2])}
    return norm_text(new[0]) in ends or norm_text(new[2]) in ends


def _tri(x):
    return [str(v).strip() for v in x] if isinstance(x, (list, tuple)) and len(x) == 3 and all(str(v).strip() for v in x) else None


def validate_v3(edits, tmap, passages, n, max_edits, need_qid=True):
    """batch-v3-direct's reply -> [dict(op, qindex, target, old, triple, passage, evidence, status)] in reply order.
    status: ok / bad_op / bad_triple / bad_qid / old_not_in_input / no_shared_end / bad_evidence / over_limit."""
    ptext = " ".join(norm_text(t) for _tid, t in passages)
    out = []
    for e in edits:
        op = str(e.get("op", "")).strip().lower()
        k = _qid(e.get("qid"), n) if need_qid else None
        tri, old = _tri(e.get("triple")), _tri(e.get("old"))
        row = dict(op=op, qindex=k, target=None, old=old, triple=tri, passage=str(e.get("passage", "") or "").strip() or None,
                   evidence=str(e.get("evidence", "") or ""), status="ok")
        if op not in OPS_V3:
            row["status"] = "bad_op"
        elif tri is None or (op == "replace" and old is None):
            row["status"] = "bad_triple"
        elif need_qid and k is None:
            row["status"] = "bad_qid"
        elif op == "replace" and match_old(old, tmap) is None:
            row["status"] = "old_not_in_input"
        elif op == "replace" and not keeps_end(old, tri):
            row["status"] = "no_shared_end"
        elif not evidence_ok(row["evidence"], ptext):
            row["status"] = "bad_evidence"
        if op == "replace" and old is not None:
            row["target"] = match_old(old, tmap)
        if row["status"] == "ok" and sum(1 for r in out if r["status"] == "ok") >= max_edits:
            row["status"] = "over_limit"
        out.append(row)
    return out


class BatchRun(CheckRun):
    """items: [dict(key, qids [..], questions [..], edges [(u, v)], passages [(text_id, text)], meta, max_edits?)] in their fixed
    order; `version` batch-v1, batch-v1-direct or batch-v1-nq. The DeepRefine instance must be single_edge's subclass
    (insert_only) for relation fixes; its _se_query / _se_passages are set to the edit's question (batch-v1-nq: "")
    and the batch's passages before each write."""

    def __init__(self, run_name, items, client, model, extra, version="batch-v1", root=None, settings=None, workers=8,
                 max_tokens=8192):
        super().__init__(run_name, items, client, model, extra, root=root, settings=settings, workers=workers, max_tokens=max_tokens)
        self.version = version
        self.no_query = no_query(version)
        self.v3 = is_v3(version)
        self.existing_pair = "skip"           # batch-v3-direct: "skip" (skipped_existing_pair) or "merge" (single_edge's rule)
        self.judge = None                     # batch-v3-direct replace: judge(question, (s, r, o), passages) -> verdict

    # Snapshot inputs (w/o Partition: overlapping regions). Off by default. On: every item's input is rendered from
    # kg_before (the KG before any write), so an input never changes and no item is asked again; the writes stay
    # cumulative in item order. An ok edit whose target changed since kg_before (by an earlier item's writes; checked
    # before the item's own first write) is not written: status / outcome "conflict_stale", conflict = deleted /
    # relation_changed / added. Target: a replace's old triple (its edge as rendered); an insert's entity pair
    # (_se_key, both directions: the edges and relations on the pair).
    # relax_conflicts (off by default; the w/o Partition sensitivity replay): an insert whose conflict is "added" or
    # "relation_changed" is split by the relation earlier items wrote on the pair (_written_parts): "synonym" (equal to
    # one of them under rel_loose) / "different" / "none" (only deletions). A "different" one is written: onto the
    # same-direction edge merged as "old; new" without the is_wrong judgment (single_edge's _se_no_judge), else as a new
    # edge; marked relaxed = its conflict kind. The others stay conflict_stale (conflict_relation = synonym / none);
    # replace conflicts and "deleted" as before.
    snapshot_inputs = False
    relax_conflicts = False
    # name_rules (off by default; batch-v3-direct): new ends are linked to the node with the same normalized name, and a
    # triple whose entities (or nodes of the same normalized names) already have an equivalent relation is not written
    # (qcover.refine.name_link). An edit's record gets linked = {name in the reply: node used} and `written`, the triple
    # after linking; outcomes "noop_equivalent" (the relation is on another pair of nodes with these names) and
    # "noop_self_loop" (both ends became one node).
    name_rules = False

    def _names(self):
        if getattr(self, "_name_index", None) is None:
            from qcover.refine.name_link import NameIndex
            self._name_index = NameIndex(self.dr)
        return self._name_index

    def _link(self, edit):
        """The triple to write: new ends replaced by the node that has their normalized name."""
        s, r, o = edit["triple"]
        to = {x: self._names().link(x) for x in dict.fromkeys((s, o))}
        to = {a: b for a, b in to.items() if b is not None}
        if to:
            edit["linked"] = to
            edit["written"] = [to.get(s, s), r, to.get(o, o)]
        return edit.get("written") or edit["triple"]

    def _equivalent_elsewhere(self, s, r, o, exclude=()):
        """Another pair of nodes with these two normalized names has an edge (either direction) with an equivalent relation."""
        dr, ix = self.dr, self._names()
        (u, sn), (v, on) = dr._se_key(s), dr._se_key(o)
        if sn is None or on is None:
            return False
        for a in ix.same(sn, u if u in dr.kg.nodes else None):
            for b in ix.same(on, v if v in dr.kg.nodes else None):
                for e in ((a, b), (b, a)):
                    if a != b and e not in exclude and dr.kg.has_edge(*e) and same_relation(dr.kg.edges[e].get("relation", ""), r):
                        return True
        return False

    def _written_parts(self, edges):
        """The "; "-separated relation parts on these edges that kg_before did not have (a new edge: all its parts)."""
        kg, snap = self.dr.kg, self._snapshot()
        out = []
        for e in edges:
            if not kg.has_edge(*e):
                continue
            now = [x.strip() for x in str(kg.edges[e].get("relation", "")).split(";") if x.strip()]
            was = [x.strip() for x in str(snap.edges[e].get("relation", "")).split(";") if x.strip()] if snap.has_edge(*e) else None
            if was is not None and now == was:
                continue
            out += [x for x in now if x not in set(was or ())] or now
        return out

    def _conflict_relation(self, edit):
        u, v = self.dr._se_key(edit["triple"][0])[0], self.dr._se_key(edit["triple"][2])[0]
        w = self._written_parts(((u, v), (v, u))) if u is not None and v is not None else []
        if not w:
            return "none"
        n = rel_loose(edit["triple"][1])
        return "synonym" if any(rel_loose(x) == n for x in w) else "different"

    def _apply_relaxed(self, edit, item):
        """-> (writes, relation updates, error, outcome): _insert_edge with no is_wrong judgment."""
        dr = self.dr
        dr._se_query = "" if self.no_query else item["questions"][edit["qindex"]]
        dr._se_passages = [t for _tid, t in item["passages"]]
        dr._se_source = evidence_source(edit, item["passages"])          # a new node's passage: the one the edit cites
        n0 = len(getattr(dr, "relation_updates", []) or [])
        err = None
        dr._se_no_judge = True
        try:
            dr._insert_edge(*edit["triple"])
        except Exception as exc:  # noqa: BLE001 -- recorded, the run goes on
            err = type(exc).__name__ + ": " + str(exc)
        finally:
            dr._se_no_judge = False
        writes = self.writes.take()
        ups = (getattr(dr, "relation_updates", []) or [])[n0:]
        outs, modes = [w.get("outcome") for w in writes], [u["mode"] for u in ups]
        outcome = "added" if "added" in outs else next((m for m in ("merge", "replace") if m in modes), "noop")
        return writes, ups, err, outcome

    def _snapshot(self):
        if getattr(self, "_snap", None) is None:
            import pickle
            with open(self.p("kg_before") / "kg.pkl", "rb") as fh:
                self._snap = pickle.load(fh)
        return self._snap

    def _input(self, item):
        if not self.snapshot_inputs:
            return super()._input(item)
        return render(self._snapshot(), item["edges"], item["passages"])

    def _stale(self, edit, tmap):
        """Why the target of an ok edit differs from kg_before in the current KG, else None."""
        kg, snap = self.dr.kg, self._snapshot()

        def rel(g, e):
            return str(g.edges[e].get("relation", "")) if g.has_edge(*e) else None
        if edit["op"] in ("replace", "fix_relation", "delete") and edit.get("target") in tmap:
            u, v, _s, r, _o = tmap[edit["target"]]
            now = rel(kg, (u, v))
            return "deleted" if now is None else "relation_changed" if now != str(r) else None
        tri = edit.get("triple")
        if not tri:
            return None
        u, v = self.dr._se_key(tri[0])[0], self.dr._se_key(tri[2])[0]
        if u is None or v is None:
            return None
        es = ((u, v), (v, u))
        a, b = {e: rel(snap, e) for e in es}, {e: rel(kg, e) for e in es}
        if a == b:
            return None
        return "added" if all(x is None for x in a.values()) else "deleted" if all(x is None for x in b.values()) else "relation_changed"

    def _propose(self, item, lines, plines):
        from qcover.generate.llm import chat_request
        qs = item["questions"] if not self.no_query or self.version in NQ_WITH_QUESTIONS else []
        body = chat_request(self.model, messages(self.version, lines, plines, qs, item_max_edits(item)),
                            0.0, self.max_tokens, extra_body=self.extra or None)
        stats = Counter()
        res, draw = None, 0
        t0 = time.monotonic()
        for call in range(PARSE_RETRIES + 1):
            res = self.client.complete(body, {"phase": self.version, "key": item["key"], "call": call}, draw=draw, parse=parse_reply)
            stats["calls"] += 1
            stats["cached"] += bool(res.get("cached"))
            u = res.get("usage") or {}
            if not res.get("cached"):
                stats["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
                stats["completion_tokens"] += int(u.get("completion_tokens") or 0)
            stats["parse_failed"] += res["status"] == "ok" and res.get("parse_status") != "ok"
            stats["truncated"] += res.get("finish_reason") == "length"
            if res["status"] != "ok" or res.get("parse_status") == "ok":
                break
            draw += 1
        stats["seconds"] = time.monotonic() - t0
        ok = res["status"] == "ok" and res.get("parse_status") == "ok"
        return dict(status=res["status"] if res["status"] != "ok" else res.get("parse_status"),
                    reply=res.get("parsed") if ok else None, edits=(res.get("parsed") or {}).get("edits") if ok else None,
                    raw=res.get("text"), stats=dict(stats))

    def _apply(self, edit, item):
        dr = self.dr
        dr._se_query = "" if self.no_query else item["questions"][edit["qindex"]]
        dr._se_passages = [t for _tid, t in item["passages"]]
        dr._se_source = evidence_source(edit, item["passages"])          # a new node's passage: the one the edit cites
        n0, d0 = len(getattr(dr, "relation_updates", []) or []), len(getattr(dr, "dropped_writes", []) or [])
        err = None
        try:
            dr._insert_edge(*edit["triple"])
        except Exception as exc:  # noqa: BLE001 -- recorded, the run goes on
            err = type(exc).__name__ + ": " + str(exc)
        writes = self.writes.take()
        ups = (getattr(dr, "relation_updates", []) or [])[n0:]
        return writes, ups, err

    def _pair_state(self, s, r, o, exclude=()):
        """None (the pair has no edge, either direction) / "synonym" / "different" for inserting (s, r, o)."""
        dr = self.dr
        (u, _sn), (v, _on) = dr._se_key(s), dr._se_key(o)
        if u is None or v is None:
            return None
        es = [e for e in ((u, v), (v, u)) if dr.kg.has_edge(*e) and e not in exclude]
        if not es:
            return None
        return "synonym" if any(same_relation(dr.kg.edges[e].get("relation", ""), r) for e in es) else "different"

    def _apply_v3(self, edit, item, tmap):
        """-> (writes, relation updates, error, outcome, status): status "ok" or a rejection decided at write time
        (old_not_wrong / new_pair_exists / old_missing / delete_failed)."""
        dr = self.dr
        q = "" if self.no_query else item["questions"][edit["qindex"]]
        dr._se_query = q
        dr._se_passages = [t for _tid, t in item["passages"]]
        dr._se_source = evidence_source(edit, item["passages"])          # a new node's passage: the one the edit cites
        n0 = len(getattr(dr, "relation_updates", []) or [])
        err, outcome, status = None, None, "ok"

        def call(name, *args):
            try:
                getattr(dr, name)(*args)
            except Exception as exc:  # noqa: BLE001 -- recorded, the run goes on
                return type(exc).__name__ + ": " + str(exc)
            return None
        tri = self._link(edit) if self.name_rules else edit["triple"]
        loop = self.name_rules and edit.get("linked") and dr._se_key(tri[0])[0] == dr._se_key(tri[2])[0]
        if edit["op"] == "insert":
            st = self._pair_state(*tri)
            if loop:
                outcome = "noop_self_loop"
            elif st == "synonym":
                outcome = "noop_synonym"
            elif self.name_rules and self._equivalent_elsewhere(*tri):
                outcome = "noop_equivalent"
            elif st == "different" and self.existing_pair == "skip":
                outcome = "skipped_existing_pair"
            else:
                err = call("_insert_edge", *tri)
                outcome = None
        else:
            u0, v0, s0, r0, o0 = tmap[edit["target"]]
            if not dr.kg.has_edge(u0, v0):
                status = "old_missing"
            elif loop:
                outcome = "noop_self_loop"
            elif edit.get("linked") and (dr._se_key(tri[0])[0], dr._se_key(tri[2])[0]) == (u0, v0) and same_relation(r0, tri[1]):
                outcome = "noop_equivalent"                          # linked, it is the old triple itself
            else:
                st = self._pair_state(*tri, exclude={(u0, v0)})
                if self.name_rules and st != "synonym" and self._equivalent_elsewhere(*tri, exclude={(u0, v0)}):
                    st = "synonym"
                if st == "different" and self.existing_pair == "skip":
                    status = "new_pair_exists"
                else:
                    verdict = self.judge(q, (s0, r0, o0), dr._se_passages)
                    edit["old_verdict"] = verdict
                    if verdict == "correct":
                        status = "old_not_wrong"
                    else:
                        err = call("_delete_edge", s0, o0)
                        if err is None and dr.kg.has_edge(u0, v0):
                            status = "delete_failed"
                        elif err is None:
                            if st == "synonym":
                                outcome = "replaced_existing"
                            else:
                                err = call("_insert_edge", *tri)
                                outcome = "replaced"
        writes = self.writes.take()
        ups = (getattr(dr, "relation_updates", []) or [])[n0:]
        if outcome is None and status == "ok":
            outs = [w.get("outcome") for w in writes]
            modes = [u["mode"] for u in ups]
            outcome = "added" if "added" in outs else next((m for m in ("replace", "merge") if m in modes), "noop")
        return writes, ups, err, outcome, status

    def _record(self, i, prop, lines, tmap, plines, reproposed):
        item = self.items[i]
        t0 = time.monotonic()
        enc0 = Counter(self.encoder.stats)
        n = len(item["qids"])
        reply = prop.get("reply") or {}
        judg = judgements_by_query(reply.get("judgements"), n) if prop["status"] == "ok" else [None] * n
        check = validate_v3 if self.v3 else validate
        edits = check(reply.get("edits") or [], tmap, item["passages"], n, item_max_edits(item),
                      need_qid=not self.no_query) if prop["status"] == "ok" else []
        writes, updates = [], []
        stale = {k: self._stale(e, tmap) for k, e in enumerate(edits) if e["status"] == "ok"} if self.snapshot_inputs else {}
        relax = {k: self._conflict_relation(edits[k]) for k, s in stale.items()
                 if s in ("added", "relation_changed") and edits[k]["op"] == "insert"} if self.relax_conflicts else {}
        for k, e in enumerate(edits):
            e["qid"] = item["qids"][e["qindex"]] if e["qindex"] is not None else None
            e["description"] = describe(e) if e["status"] == "ok" else None
            if e["status"] != "ok":
                continue
            if stale.get(k) and relax.get(k) == "different":
                ws, ups, err, outcome = self._apply_relaxed(e, item)
                e.update(outcome=outcome, relaxed=stale[k])
            elif stale.get(k):
                e.update(status="conflict_stale", outcome="conflict_stale", conflict=stale[k])
                if k in relax:
                    e["conflict_relation"] = relax[k]
                continue
            elif self.v3:
                ws, ups, err, outcome, status = self._apply_v3(e, item, tmap)
                e.update(status=status, outcome=outcome)
            else:
                ws, ups, err = self._apply(e, item)
            e.update(error=err, write_outcomes=[w.get("outcome") for w in ws], relation_updates=ups,
                     effective=any(changed_kg(w) for w in ws) or any(u["mode"] in ("replace", "merge") for u in ups))
            for w in ws:
                w["edit"] = k
                w["qid"] = e["qid"]
            for u in ups:
                updates.append(dict(u, edit=k, qid=e["qid"]))
            writes += ws
        st = prop["stats"]
        write_s = time.monotonic() - t0
        changing = sum(1 for w in writes if changed_kg(w))
        rec = dict(index=i, qid=item["key"], batch_qids=item["qids"], questions=item["questions"], set=self.name, version=self.version,
                   error=None, answerable_first=False, actions_executed=sum(1 for e in edits if e["status"] == "ok"),
                   inserts_deletes_changing_kg=changing, writes_changing_kg=changing, llm_thinking=0,
                   total_tokens=st.get("prompt_tokens", 0) + st.get("completion_tokens", 0),
                   embed_calls=self.encoder.stats["calls"] - enc0["calls"], embed_texts=self.encoder.stats["texts"] - enc0["texts"],
                   time_split=dict(llm_wait_s=round(st.get("seconds", 0), 3), embed_s=round(self.encoder.stats["seconds"] - enc0["seconds"], 3),
                                   write_s=round(write_s, 3), local_s=0.0),
                   time=time.strftime("%Y-%m-%dT%H:%M:%S"), meta=item.get("meta"), n_triples=len(lines), n_passages=len(plines),
                   reproposed=reproposed, parse_status=prop["status"], raw=prop["raw"],
                   judgements=[dict(j, qid=item["qids"][k]) if j else None for k, j in enumerate(judg)],
                   edits=edits, edit_status=dict(Counter(e["status"] for e in edits)), relation_updates=updates,
                   writes=writes, write_outcomes=dict(Counter("%s:%s" % (w["op"], w.get("outcome")) for w in writes)),
                   llm_calls=st.get("calls", 0), llm_cached=st.get("cached", 0), llm_parse_failed=st.get("parse_failed", 0),
                   llm_failed=int(prop["status"] != "ok"), llm_truncated=st.get("truncated", 0),
                   prompt_tokens=st.get("prompt_tokens", 0), completion_tokens=st.get("completion_tokens", 0),
                   latency_s=round(st.get("seconds", 0) + write_s, 3),
                   kg_nodes=self.dr.kg.number_of_nodes(), kg_edges=self.dr.kg.number_of_edges())
        with open(self.p("queries.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec


__all__ = ["BatchRun", "messages", "parse_reply", "validate", "judgements_by_query", "max_edits_for", "item_max_edits", "no_query", "render"]
