"""kb-agent-v2 refine: per region one call whose reply is Python code that edits the region graph G (a networkx.DiGraph,
qcover.refine.kb_diff.build_graph) in the executor (qcover.refine.kb_exec); the diff G before -> G after, grouped into
operations (kb_diff.classify), is checked and written to the run's DeepRefine instance through
qcover.refine.kb_api.AlignedKB (rows, faiss indexes and id maps aligned).

Items: batch-v3-direct's (key, qids, questions, edges [(u, v)], passages [(text_id, text)], max_edits, meta.region) in
their fixed order. The prompt (kb-agent-v2) lists the region's triples, passages and questions as batch-v3-direct does,
plus the graph's attribute structure and the region's hubs; G and the prompt are built from the source KG (kg_before), so
the regions are independent inputs. Diffs are written in item order by this process alone; calls are sent ahead in
parallel (`workers`).

Per region: call (phase = the prompt version, kb-agent-v2 by default) -> run -> on a failure (no_code, syntax_error, ast_rejected, runtime_error,
bad_graph, timeout, over_limit: more operations than the item's max_edits, attribute changes not counted) one more call
with the code and the error (phase <version>-retry) -> run again. A region whose last run failed writes nothing.
An API error (401 / 402 / 403 ...) stops the run.

Checks and sync of a diff (each item's outcome is recorded):
  - an operation that removes a hub (rename of a hub, merge of a hub into another node, a hub deleted -- including a hub
    absorbed by an endpoint / split operation) is rejected with all its items (rejected_hub_rename / rejected_hub_delete)
  - an E+ without a relation: rejected_bad_edge
  - A items: type / file_id recorded_only, read-only annotations ignored_annotation (nothing written)
  - order: E- deleted (skipped_missing if the KB no longer has it), R written (set_rel), E+ added, removed nodes deleted
  - an E+ end that is not in G0 is resolved by name in the global KB (entity_to_id, else sha256(name + "_entity")): an
    existing node is used (applied_existing_entity; cross_region when it is not one of G0's nodes), else created (a rename's
    new node takes the old node's passage link); the pair already has an edge in the KB -> skipped_global_synonym (an
    equivalent relation) / skipped_global_pair_exists
  - a removed node that still has edges in the KB (outside G) is kept: node_kept_outside_edges
  - new and changed edges: verify_edges (row = the encoding of the edge's text, the edge finds itself in faiss);
    check_alignment of the whole KB after the region.
"""
from __future__ import annotations

import contextlib
import json
import pickle
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from qcover.refine import kb_diff as KD
from qcover.refine.runner import RefineRun, changed_kg

VERSION = "kb-agent-v2"                  # the default prompt; KBAgentRun(version=...) picks another (phases <version>, <version>-retry)
TB_LINES = 20
FAILED = ("no_code", "syntax_error", "ast_rejected", "runtime_error", "bad_graph", "timeout", "crashed", "over_limit")


def query_lines(questions):
    return ["[Q%d] %s" % (k + 1, q) for k, q in enumerate(questions)]


def _parse(raw):
    from qcover.refine.kb_exec import extract_code
    code, how = extract_code(raw)
    return "ok", dict(code=code, how=how), None


def label_index(x, prefix, n):
    """The first label of `prefix` in x ("P3", "[P3]", "P3, P5") naming one of n inputs, 0-based; else None."""
    import re
    for m in re.findall(r"%s(\d+)" % prefix, str(x or ""), re.I):
        if 1 <= int(m) <= n:
            return int(m) - 1
    return None


class KBAgentRun(RefineRun):
    def __init__(self, run_name, items, client, model, extra, hubs, root=None, settings=None, workers=8, max_tokens=32768,
                 exec_timeout=60, sources=None, on_record=None, version=VERSION):
        super().__init__(run_name, [dict(qid=it["key"], query=it["key"]) for it in items], root=root, settings=settings)
        self.items, self.client, self.model, self.extra = items, client, model, extra
        self.hubs = set(hubs)
        self.workers, self.max_tokens, self.exec_timeout = workers, max_tokens, exec_timeout
        self.sources, self.on_record, self.version = sources, on_record, version
        self.executor = None

    # ---------------------------------------------------------------- start / stop
    def start(self, encoder, llm, dataset=None, source_data=None, run_info=None):
        from qcover.refine.kb_api import AlignedKB
        from qcover.refine.kb_exec import Executor
        super().start(encoder, llm, dataset=dataset, source_data=source_data, run_info=run_info)
        self.kb = AlignedKB(self.dr)
        with open(self.p("kg_before", "kg.pkl"), "rb") as fh:
            self.kg0 = pickle.load(fh)
        self.norm = {}
        for n, a in self.dr.kg.nodes(data=True):
            self.norm.setdefault(KD.norm_name(a.get("id", n)), set()).add(n)
        self.executor = Executor(timeout=self.exec_timeout)
        return self

    def close(self):
        if self.executor is not None:
            self.executor.close()
            self.executor = None

    # ---------------------------------------------------------------- input and calls
    def region_input(self, item):
        from qcover.refine.check import render
        lines, _tmap, plines = render(self.kg0, item["edges"], item["passages"])
        G0, keymap = KD.build_graph(self.kg0, item["edges"], self.hubs, item["passages"], self.sources)
        hubs_here = sorted(k for k in G0.nodes if G0.nodes[k]["hub"])
        return dict(lines=lines, plines=plines, G0=G0, keymap=keymap, hubs=hubs_here)

    def messages(self, item, inp):
        from qcover.generate.prompts import load_prompt
        p = load_prompt(self.version)
        G0 = inp["G0"]
        user = p["user"].format(TRIPLES="\n".join(inp["lines"]) or "(none)", PASSAGES="\n\n".join(inp["plines"]) or "(none)",
                                QUERIES="\n".join(query_lines(item["questions"])) or "(none)", HUBS=", ".join(inp["hubs"]) or "(none)",
                                N_NODES=G0.number_of_nodes(), N_EDGES=G0.number_of_edges(), N_HUBS=len(inp["hubs"]),
                                MAX_CHANGES=item["max_edits"])
        return [{"role": "system", "content": p["system"]}, {"role": "user", "content": user}]

    def _call(self, item, msgs, phase):
        from qcover.generate.llm import chat_request
        body = chat_request(self.model, msgs, 0.0, self.max_tokens, extra_body=self.extra or None)
        t0 = time.monotonic()
        res = self.client.complete(body, {"phase": phase, "key": item["key"], "call": 0}, draw=0, parse=_parse)
        u = res.get("usage") or {}
        cached = bool(res.get("cached"))
        parsed = res.get("parsed") or {}
        return dict(phase=phase, status=res["status"], error=res.get("error"), raw=res.get("text"), code=parsed.get("code"),
                    code_how=parsed.get("how"), cached=cached, truncated=res.get("finish_reason") == "length",
                    thinking=bool(res.get("thinking")), prompt_tokens=0 if cached else int(u.get("prompt_tokens") or 0),
                    completion_tokens=0 if cached else int(u.get("completion_tokens") or 0), seconds=round(time.monotonic() - t0, 3))

    def _first(self, i):
        item = self.items[i]
        inp = self.region_input(item)
        msgs = self.messages(item, inp)
        return dict(inp=inp, msgs=msgs, call=self._call(item, msgs, self.version))

    def retry_messages(self, msgs, call, res):
        from qcover.generate.prompts import load_prompt
        p = load_prompt(self.version)
        err = res.get("error") or res["status"]
        if res.get("traceback"):
            err = "%s\n%s" % (err, "\n".join(str(res["traceback"]).splitlines()[-TB_LINES:]))
        user = p["retry_user"].format(CODE=call.get("code") or "(no python code block found)", ERROR=err)
        return msgs + [{"role": "assistant", "content": call.get("raw") or ""}, {"role": "user", "content": user}]

    # ---------------------------------------------------------------- run
    def refine_all(self, stop_after=None):
        every = int(self.settings["checkpoint_every"])
        n = 0
        ahead = max(1, 2 * self.workers)
        pool = ThreadPoolExecutor(max_workers=self.workers)
        pending = {}
        try:
            while self.done < len(self.items):
                if stop_after is not None and n >= stop_after:
                    return False
                last = len(self.items) if stop_after is None else min(len(self.items), self.done + stop_after - n)
                for j in range(self.done, min(last, self.done + ahead)):
                    if j not in pending:
                        pending[j] = pool.submit(self._first, j)
                self._region(self.done, pending.pop(self.done).result())
                self.done += 1
                n += 1
                if every and self.done % every == 0 and self.done < len(self.items):
                    self.checkpoint()
            return True
        finally:
            for f in pending.values():
                f.cancel()
            pool.shutdown(wait=True)

    def _exec(self, item, G0, call):
        """-> result dict; on ok also diff items, ops and the change count (over_limit is a failure)."""
        if call["status"] != "ok":
            return dict(status="llm_failed", error="%s: %s" % (call["status"], call.get("error")), traceback=None, stdout="", graph=None,
                        seconds=0.0, wall_s=0.0)
        res = self.executor.run(G0, call["code"])
        if res["status"] == "ok":
            items = KD.diff(G0, res["graph"])
            ops = KD.classify(items, G0, res["graph"])
            res.update(items=items, ops=ops, n_changes=KD.n_changes(ops))
            if res["n_changes"] > item["max_edits"]:
                res.update(status="over_limit", error="the code made %d changes; at most %d are allowed" % (res["n_changes"], item["max_edits"]))
        return res

    def _region(self, i, first):
        item, inp = self.items[i], first["inp"]
        t0 = time.monotonic()
        enc0 = Counter(self.encoder.stats)
        call = first["call"]
        if call["status"] == "api_error":
            raise SystemExit("kb-agent region %s: api_error (%s); stopped before the record" % (item["key"], str(call.get("error"))[:160]))
        attempts = [(call, self._exec(item, inp["G0"], call))]
        if attempts[0][1]["status"] in FAILED:
            call2 = self._call(item, self.retry_messages(first["msgs"], call, attempts[0][1]), self.version + "-retry")
            if call2["status"] == "api_error":
                raise SystemExit("kb-agent region %s: api_error on the retry (%s)" % (item["key"], str(call2.get("error"))[:160]))
            attempts.append((call2, self._exec(item, inp["G0"], call2)))
        res = attempts[-1][1]
        committed = res["status"] == "ok"
        t_w = time.monotonic()
        items, ops = res.get("items") or [], res.get("ops") or []
        stats, verify, writes = Counter(), {}, []
        if committed:
            with open(self.p("deeprefine_stdout.log"), "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
                writes, verify, stats = self.sync(inp, res["graph"], items, ops)
        else:
            for it in items:
                it["outcome"] = "not_committed"
            for o in ops:
                o["outcome"] = "not_committed"
        write_s = time.monotonic() - t_w
        nq, npas = len(item["questions"]), len(inp["plines"])
        for it in items:
            if it["kind"] in ("E+", "R"):
                it["passage_index"] = label_index(it.get("passage"), "P", npas)
                k = label_index(it.get("qid"), "Q", nq)
                it["qid_label"], it["qid"] = it.get("qid"), (item["qids"][k] if k is not None else None)
        edits = self.edits(items, ops, res.get("graph"), inp["G0"]) if committed else []
        calls = [c for c, _r in attempts]
        llm_wait = sum(c["seconds"] for c in calls)
        total = time.monotonic() - t0 + call["seconds"]
        embed_s = self.encoder.stats["seconds"] - enc0["seconds"]
        G0 = inp["G0"]
        rec = dict(index=i, qid=item["key"], batch_qids=item["qids"], questions=item["questions"], set=self.name, version=self.version,
                   meta=item.get("meta"), n_triples=len(inp["lines"]), n_passages=npas, max_writes=item["max_edits"],
                   graph_before=dict(nodes=G0.number_of_nodes(), edges=G0.number_of_edges(), hubs=len(inp["hubs"])), hubs_in_region=inp["hubs"],
                   error=None,
                   attempts=[dict(phase=c["phase"], llm_status=c["status"], llm_error=c.get("error"), code_how=c["code_how"], truncated=c["truncated"],
                                  cached=c["cached"], prompt_tokens=c["prompt_tokens"], completion_tokens=c["completion_tokens"], llm_s=c["seconds"],
                                  exec_status=r["status"], exec_error=r.get("error"), traceback=r.get("traceback"), n_items=len(r.get("items") or []),
                                  n_changes=r.get("n_changes"), stdout=(r.get("stdout") or "")[:2000], exec_s=r.get("seconds", 0.0),
                                  wall_s=r.get("wall_s", 0.0)) for c, r in attempts],
                   raw=calls[0]["raw"], code=calls[0]["code"], raw_retry=calls[1]["raw"] if len(calls) > 1 else None,
                   code_retry=calls[1]["code"] if len(calls) > 1 else None,
                   exec=dict(first_status=attempts[0][1]["status"], status=res["status"], retried=len(attempts) > 1, committed=committed),
                   parse_status="ok" if calls[-1]["status"] == "ok" else calls[-1]["status"],
                   diff=items, ops=[{k: v for k, v in o.items()} for o in ops], n_changes=res.get("n_changes"),
                   op_counts=dict(Counter("%s:%s" % (o["category"], o["subtype"]) for o in ops)),
                   item_outcomes=dict(Counter(it.get("outcome") for it in items)), sync=dict(stats), verify=verify,
                   edits=edits, edit_status=dict(Counter(e["status"] for e in edits)),
                   write_outcomes=dict(Counter("%s:%s" % (e["op"], e["outcome"]) for e in edits if e["status"] == "ok")),
                   writes=writes, relation_updates=[], actions_proposed=len(ops), actions_executed=sum(1 for o in ops if o.get("outcome") == "applied"),
                   inserts_deletes_changing_kg=sum(1 for w in writes if changed_kg(w)), writes_changing_kg=sum(1 for w in writes if changed_kg(w)),
                   llm_calls=len(calls), llm_cached=sum(c["cached"] for c in calls), llm_failed=int(calls[-1]["status"] != "ok"),
                   llm_thinking=sum(c["thinking"] for c in calls), llm_truncated=sum(c["truncated"] for c in calls),
                   prompt_tokens=sum(c["prompt_tokens"] for c in calls), completion_tokens=sum(c["completion_tokens"] for c in calls),
                   total_tokens=sum(c["prompt_tokens"] + c["completion_tokens"] for c in calls),
                   embed_calls=self.encoder.stats["calls"] - enc0["calls"], embed_texts=self.encoder.stats["texts"] - enc0["texts"],
                   steps=0, judgements=[], answerable_first=False, answerable_last=False, abduction=False, actions_raw=None,
                   time_split=dict(llm_wait_s=round(llm_wait, 3), embed_s=round(embed_s, 3), write_s=round(max(0.0, write_s - embed_s), 3),
                                   local_s=round(max(0.0, total - llm_wait - write_s), 3)),
                   latency_s=round(total, 3), time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   kg_nodes=self.dr.kg.number_of_nodes(), kg_edges=self.dr.kg.number_of_edges())
        with open(self.p("queries.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        if self.on_record is not None:
            self.on_record(rec)
        return rec

    # ---------------------------------------------------------------- the diff -> the KB
    def sync(self, inp, G1, items, ops):
        from qcover.refine.kb_api import check_alignment
        kb, g, keymap, G0 = self.kb, self.dr.kg, inp["keymap"], inp["G0"]
        stats = Counter()
        region_keys = set(keymap.values())
        by_op = {o["id"]: o for o in ops}
        # hub rule, bad edges, attributes
        for o in ops:
            hub_gone = [n for n in o["nodes_removed"] if keymap.get(n) in self.hubs]
            if hub_gone:
                o["outcome"] = "rejected_hub_rename" if o["category"] == "rename" else "rejected_hub_delete"
                for m in o["items"]:
                    items[m]["outcome"] = o["outcome"]
        for it in items:
            if "outcome" in it:
                continue
            if it["kind"] == "A":
                it["outcome"] = "ignored_annotation" if it["sub"] == "annotation" else "recorded_only"
            elif it["kind"] == "E+" and not (it.get("rel") or "").strip():
                it["outcome"] = "rejected_bad_edge"

        def gkey(n):
            """KB key of a G1 node: G0's mapping, else by name."""
            return keymap[n] if n in keymap else kb.key_of(n)

        def gname(n):
            k = gkey(n)
            return kb.name(k) if k in g else n
        todo = lambda kind: [it for it in items if it["kind"] == kind and "outcome" not in it]  # noqa: E731
        renamed = {o["new"]: o["old"] for o in ops if o["category"] == "rename" and not o.get("outcome")}
        # 1. deletions
        for it in todo("E-"):
            u, v = gkey(it["u"]), gkey(it["v"])
            if g.has_edge(u, v):
                kb.del_edge(u, v)
                it["outcome"] = "applied"
            else:
                it["outcome"] = "skipped_missing"
            it["writes"] = kb.take()
        # 2. relation changes
        changed = []
        r_items = todo("R")
        kb.warm([kb.edge_text(gkey(it["u"]), gkey(it["v"]), it["rel"]) for it in r_items if g.has_edge(gkey(it["u"]), gkey(it["v"]))], [])
        for it in r_items:
            u, v = gkey(it["u"]), gkey(it["v"])
            if g.has_edge(u, v):
                kb.set_rel(u, v, str(it["rel"]))
                it["outcome"] = "applied"
                changed.append((u, v))
            else:
                it["outcome"] = "skipped_missing"
            it["writes"] = kb.take()
        # 3. additions
        adds = todo("E+")
        texts, names = [], []
        for it in adds:
            texts.append("%s %s %s" % (gname(it["u"]), it["rel"], gname(it["v"])))
            names += [gname(n) for n in (it["u"], it["v"]) if gkey(n) not in g]
        kb.warm(texts, names)
        created = set()
        for it in adds:
            u, v = gkey(it["u"]), gkey(it["v"])
            ends = []
            for n, k in ((it["u"], u), (it["v"], v)):
                if n in G0:
                    ends.append("region")
                elif k in g:
                    ends.append("existing_outside" if k not in region_keys else "region")
                else:
                    ends.append("new")
            it["ends"] = ends
            it["cross_region"] = "existing_outside" in ends
            if g.has_edge(u, v):
                it["outcome"] = "skipped_global_synonym" if KD.same_rel(g.edges[u, v].get("relation"), it["rel"]) else "skipped_global_pair_exists"
                it["writes"] = []
                continue
            for n, k in ((it["u"], u), (it["v"], v)):
                if k not in g and k not in created:
                    created.add(k)
                    old = keymap.get(renamed.get(n))
                    if self.norm.get(KD.norm_name(n), set()) - {old}:
                        stats["new_entity_norm_dup"] += 1
                        it.setdefault("norm_dup", []).append(n)
                    if old is not None:
                        kb.inherit(k, old)
            kb.add_edge(u, v, gname(it["u"]), str(it["rel"]), gname(it["v"]))
            for k in (u, v):
                self.norm.setdefault(KD.norm_name(kb.name(k)), set()).add(k)
            it["outcome"] = "applied_existing_entity" if "existing_outside" in ends else "applied"
            stats["cross_region_edges"] += int(it["cross_region"])
            changed.append((u, v))
            it["writes"] = kb.take()
        # 4. nodes
        for it in todo("N-"):
            k = keymap.get(it["node"])
            if k is None or k not in g:
                it["outcome"] = "skipped_missing"
            elif g.degree(k):
                it["outcome"] = "node_kept_outside_edges"
            else:
                nm = kb.name(k)
                kb.remove_node(k)
                s = self.norm.get(KD.norm_name(nm))
                if s is not None:
                    s.discard(k)
                it["outcome"] = "applied"
            it["writes"] = kb.take()
        for it in todo("N+"):
            k = gkey(it["node"])
            if k in created:
                it["outcome"] = "applied"
            elif k in g:
                it["outcome"] = "applied_existing_entity" if k not in region_keys else "applied"
            else:
                if self.norm.get(KD.norm_name(it["node"]), set()) - {keymap.get(renamed.get(it["node"]))}:
                    stats["new_entity_norm_dup"] += 1
                    it["norm_dup"] = [it["node"]]
                kb.add_node(k, it["node"])
                self.norm.setdefault(KD.norm_name(it["node"]), set()).add(k)
                it["outcome"] = "applied"
            it["writes"] = kb.take()
        for it in items:
            it.setdefault("outcome", "applied")
            it.setdefault("writes", [])
            stats["item:" + it["outcome"]] += 1
        for o in ops:
            if not o.get("outcome"):
                outs = {items[m]["outcome"] for m in o["items"]}
                ok = {"applied", "applied_existing_entity"}
                o["outcome"] = "applied" if outs <= ok | {"node_kept_outside_edges", "recorded_only", "ignored_annotation"} and outs & ok else \
                    ("ignored_annotation" if outs == {"ignored_annotation"} else "recorded_only" if outs <= {"recorded_only", "ignored_annotation"}
                     else ("partial" if outs & ok else "skipped"))
            stats["op:%s:%s" % (o["category"], o["outcome"])] += 1
        verify = kb.verify_edges(changed)
        verify["alignment"] = check_alignment(self.dr)
        writes = []
        for it in items:
            for w in it.get("writes") or []:
                writes.append(dict(w, item=it["i"], op=w["op"], diff_op=it.get("op")))
        for o in by_op.values():
            o["n_items"] = len(o["items"])
        return writes, verify, stats

    @staticmethod
    def edits(items, ops, G1, G0):
        """edit_types-shaped rows: one per E+ / R item of the edge operations (new_edge, relation, endpoint, split, rename, merge),
        op = the operation's category, outcome added (E+) / merge / replace (R, the operation's subtype)."""
        out = []
        cat = {o["id"]: o for o in ops}
        for it in items:
            if it["kind"] not in ("E+", "R"):
                continue
            o = cat.get(it.get("op"))
            if o is None:
                continue
            oc = "added" if it["kind"] == "E+" else (o["subtype"] if o["category"] == "relation" else "replace")
            out.append(dict(op=o["category"], subtype=o["subtype"], outcome=oc, item=it["i"],
                            status="ok" if it.get("outcome") in ("applied", "applied_existing_entity") else "not_applied",
                            item_outcome=it.get("outcome"), triple=[it["u"], it["rel"], it["v"]], old=it.get("old"),
                            passage=it.get("passage"), passage_index=it.get("passage_index"), qid=it.get("qid"), qid_label=it.get("qid_label"),
                            evidence=it.get("evidence"), ends=it.get("ends")))
        return out


def meta_missing(items):
    """Over E+ / R items: evidence / passage / qid not given, or naming no input passage / question."""
    c = Counter()
    for it in items:
        if it["kind"] not in ("E+", "R"):
            continue
        c["items"] += 1
        c["evidence_none"] += not (it.get("evidence") or "").strip()
        c["passage_none"] += not (it.get("passage") or "").strip()
        c["passage_bad"] += bool((it.get("passage") or "").strip()) and it.get("passage_index") is None
        c["qid_none"] += not (it.get("qid_label") or "").strip()
        c["qid_bad"] += bool((it.get("qid_label") or "").strip()) and it.get("qid") is None
    return c
