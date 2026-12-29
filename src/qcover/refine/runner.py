"""Run DeepRefine over a query set on an isolated copy of the KG.

    run = RefineRun("pilot_5", queries)                     # runs/refine/pilot_5/
    run.start(dataset="2wiki", encoder=..., llm=...)        # or source_data=... (tests)
    run.refine_all()                                        # resumable
    run.finish()                                            # kg_after, changes, export

Protocol (DeepRefine's benchmark script, and the paper): ONE DeepRefine
instance refines the queries in order, and every query sees the KG the
previous ones left (cumulative, single writer).

Isolation and backups -- the source KG and retrieval data are never modified:
  source/        a copy of the source files (dataset mode), MANIFEST.json; the
                 run reads only this copy and checks at the end that neither
                 the copy nor the originals changed
  kg_before/     snapshot right after DeepRefine was built (qcover.refine.state)
  checkpoints/   a snapshot every `checkpoint_every` queries (the newest
                 `keep_checkpoints` are kept) + progress.json
  kg_after/      snapshot after the last query
  changes/       kg_after against kg_before: added / removed nodes and edges,
                 changed relations; plus a consistency check of kg_after
  export/        kg_after as retrieval data with contiguous ids (qcover.refine.export)

Per query (queries.jsonl): LLM calls (and how many came from the cache),
tokens, the answerable judgement of every step, whether an abduction and an
action were produced, the actions proposed, every KG write actually executed
(insert_edge / delete_edge / replace_node, with the writes a replace_node
made inside), embedding calls, time, and any error. attempts.jsonl logs every
LLM attempt, embed_attempts.jsonl every encode call.

Resume: progress.json names the newest checkpoint and how many queries it
covers. A restart loads that snapshot (state.load + restore_bookkeeping),
moves query records written after it to queries_discarded.jsonl and goes on;
the LLM replies of the redone queries replay from the call cache.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import threading
import time
import traceback
from collections import Counter
from pathlib import Path

from qcover import config
from qcover.refine import state as S

CTOR_KEYS = ("base_top_k", "max_hops", "max_triple_num", "max_triple_num_by_step", "history_horizon_size",
             "if_gen_answer", "seed", "ground_inserts", "ground_mode", "require_query_overlap",
             "skip_generic_objects", "skip_conflict_inserts", "skip_action_if_answerable",
             "max_actions", "max_format_retry")


def refine_settings(**over):
    s = dict(config.default()["refine"])
    s.update(over)
    return s


def default_root():
    return config.REPO / "runs" / "refine"


def fingerprint(queries):
    h = hashlib.sha256()
    for q in queries:
        h.update(json.dumps([q["qid"], q["query"]], ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


class LoggedEncoder:
    """Logs every encode call (texts, how many were cached, status, latency)
    to a JSONL file; `stats` adds up calls, texts and the seconds spent in
    the encoder (the cache lookups for the log are not counted)."""

    def __init__(self, inner, path):
        self.inner, self.path = inner, Path(path)
        self.stats = Counter()
        self.lock = threading.Lock()

    def encode(self, texts, query_type=None, **kw):
        many = not isinstance(texts, str)
        lst = list(texts) if many else [texts]
        cached = None
        cache = getattr(self.inner, "cache", None)
        if cache is not None and hasattr(self.inner, "_request"):
            opts = {k: kw[k] for k in sorted(kw)}
            cached = sum(cache.get(self.inner.KIND, self.inner._request(t, query_type, opts)) is not None
                         for t in dict.fromkeys(lst))
        t0 = time.monotonic()
        line = dict(kind="embedding", query_type=query_type, n_texts=len(lst), n_cached=cached,
                    first_text=lst[0][:120] if lst else None)
        try:
            out = self.inner.encode(texts, query_type=query_type, **kw)
        except Exception as exc:  # noqa: BLE001 -- logged, then re-raised
            dt = time.monotonic() - t0
            with self.lock:
                self.stats["seconds"] += dt
            self._write(dict(line, status="error", error=type(exc).__name__ + ": " + str(exc),
                             latency_s=round(dt, 3)))
            raise
        dt = time.monotonic() - t0
        with self.lock:
            self.stats["calls"] += 1
            self.stats["texts"] += len(lst)
            self.stats["seconds"] += dt
            if cached is not None:
                self.stats["texts_cached"] += cached
        self._write(dict(line, status="ok", latency_s=round(dt, 3)))
        return out

    def _write(self, line):
        line["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with self.lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")


CHANGED = ("added", "deleted", "replaced")


class WriteLog:
    """Instruments a DeepRefine instance's three KG writes. Top-level writes
    (depth 0) are the executed actions; writes made inside replace_node are
    recorded under it as effects.

    Every write gets an `outcome`, read off the KG before and after with
    DeepRefine's own name -> key rule (state is never touched):
      insert_edge   added | noop_existing_edge (the pair already had an edge;
                    DeepRefine then adds nothing and keeps the old relation,
                    recorded as existing_relation) | refused_unresolved | noop_other
      delete_edge   deleted | noop_missing_edge | refused_unresolved | noop_other
      replace_node  replaced | noop_missing_node | refused_unresolved | noop_other
      any           error (the write raised)
    and its wall time `seconds`, of which `embed_s` was spent in the encoder."""

    OPS = ("_insert_edge", "_delete_edge", "_replace_node")

    def __init__(self, dr, encoder=None):
        self.dr, self.encoder, self.entries, self.stack = dr, encoder, [], []
        for name in self.OPS:
            setattr(dr, name, self._wrap(name, getattr(dr, name)))

    def _key(self, name):
        """DeepRefine's key for an action argument (_resolve_entity_arg, then
        _get_node_id without minting), None when it would refuse."""
        dr = self.dr
        r = dr._resolve_entity_arg(name)
        if r is None:
            return None
        if dr._looks_like_internal_id(r):
            return r if r in dr.kg.nodes else None
        return dr.entity_to_id.get(r) or hashlib.sha256((r + "_entity").encode("utf-8")).hexdigest()

    def _embed_s(self):
        return self.encoder.stats["seconds"] if self.encoder is not None else 0.0

    def _wrap(self, name, orig):
        op = name.strip("_")

        def wrapped(*args):
            kg = self.dr.kg
            entry = dict(op=op, args=[str(a) for a in args],
                         nodes_before=kg.number_of_nodes(), edges_before=kg.number_of_edges(), effects=[])
            keys = [self._key(a) for a in (args[:1] + args[-1:] if op != "replace_node" else args[:2])]
            if op == "insert_edge" and None not in keys and kg.has_edge(*keys):
                entry["existing_relation"] = kg.edges[keys[0], keys[1]].get("relation")
            existed = None if None in keys else (kg.has_edge(*keys) if op != "replace_node" else kg.has_node(keys[0]))
            parent = self.stack[-1] if self.stack else None
            self.stack.append(entry)
            t0, e0 = time.monotonic(), self._embed_s()
            try:
                orig(*args)
                entry["ok"] = True
            except Exception as exc:
                entry["ok"] = False
                entry["error"] = type(exc).__name__ + ": " + str(exc)
                raise
            finally:
                self.stack.pop()
                entry["seconds"] = round(time.monotonic() - t0, 4)
                entry["embed_s"] = round(self._embed_s() - e0, 4)
                entry["nodes_after"], entry["edges_after"] = kg.number_of_nodes(), kg.number_of_edges()
                entry["outcome"] = self._outcome(op, entry, keys, existed)
                (parent["effects"] if parent is not None else self.entries).append(entry)
        return wrapped

    def _outcome(self, op, entry, keys, existed):
        kg = self.dr.kg
        if not entry.get("ok"):
            return "error"
        if None in keys:
            return "refused_unresolved"
        if op == "insert_edge":
            if existed:
                return "noop_existing_edge"
            return "added" if kg.has_edge(*keys) else "noop_other"
        if op == "delete_edge":
            if not existed:
                return "noop_missing_edge"
            return "deleted" if not kg.has_edge(*keys) else "noop_other"
        if not existed:
            return "noop_missing_node"
        return "replaced" if (not kg.has_node(keys[0]) or entry["effects"]) else "noop_other"

    def take(self):
        out, self.entries = self.entries, []
        return out


def changed_kg(write):
    """A write that changed the KG: its outcome is added / deleted / replaced.
    Records without an outcome (before it existed): an insert_edge /
    delete_edge that changed the node or edge count. DeepRefine's _insert_edge
    adds nothing when the (subject, object) pair already has an edge, whatever
    the relation, and _delete_edge nothing when it has none."""
    if "outcome" in write:
        return write["outcome"] in CHANGED
    return write["op"] in ("insert_edge", "delete_edge") and write.get("ok") and \
        (write["nodes_after"], write["edges_after"]) != (write["nodes_before"], write["edges_before"])


def build_deeprefine(data, encoder, llm, settings):
    from qcover.retrievers._pins import load_deeprefine
    DR = load_deeprefine().DeepRefine
    return DR(data=data, sentence_encoder=encoder, llm_generator=llm,
              **{k: settings[k] for k in CTOR_KEYS})


def copy_dataset_source(dataset, dst):
    """Copy the KG pickle and the retrieval precompute of `dataset` into `dst`
    (MANIFEST.json); -> (data dict read from the copy, {original path: sha256})."""
    from qcover.io import data as qdata, datasets
    dst = Path(dst)
    (dst / "precompute").mkdir(parents=True, exist_ok=True)
    originals = {datasets.kg_path(dataset): dst / "kg.pkl"}
    for key, p in qdata.dataset_paths(dataset).items():
        originals[Path(p)] = dst / "precompute" / Path(p).name
    for src, tgt in originals.items():
        shutil.copyfile(src, tgt)                      # follows the data-root symlinks
    S.write_manifest(dst, ["kg.pkl"] + ["precompute/" + t.name for s, t in originals.items()
                                        if t.parent.name == "precompute"])
    orig_sha = {str(s): S.sha256(s) for s in originals}
    return orig_sha


def load_copied_source(dst, dataset):
    import faiss
    import pickle
    from qcover.io import data as qdata, datasets
    dst = Path(dst)
    S.verify_manifest(dst)
    spec = datasets.spec(dataset)
    paths = qdata.precompute_paths(dst / "precompute", spec["kg_name"], spec["encoder_model"])
    with open(dst / "kg.pkl", "rb") as fh:
        data = {"KG": pickle.load(fh)}
    for key in qdata.PICKLE_KEYS:
        with open(paths[key], "rb") as fh:
            data[key] = pickle.load(fh)
    for key in qdata.FAISS_KEYS:
        data[key] = faiss.read_index(str(paths[key]))
    return data


class RefineRun:
    def __init__(self, run_name, queries, root=None, settings=None):
        self.name = run_name
        self.dir = Path(root or default_root()) / run_name
        self.queries = list(queries)
        self.settings = settings or refine_settings()
        self.dr = None

    # ---------------------------------------------------------------- paths
    def p(self, *parts):
        return self.dir.joinpath(*parts)

    def _progress(self):
        f = self.p("progress.json")
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    def _write_progress(self, prog):
        tmp = self.p("progress.json.tmp")
        tmp.write_text(json.dumps(prog, indent=1), encoding="utf-8")
        tmp.replace(self.p("progress.json"))

    # ---------------------------------------------------------------- start / resume
    def start(self, encoder, llm, dataset=None, source_data=None, run_info=None):
        """Fresh run: copy the source, build DeepRefine, snapshot kg_before.
        Existing run: verify it is the same query set and settings, and
        resume from its newest checkpoint (or kg_before)."""
        self.dir.mkdir(parents=True, exist_ok=True)
        self.encoder = LoggedEncoder(encoder, self.p("embed_attempts.jsonl"))
        self.llm = llm
        fp = fingerprint(self.queries)
        info_path = self.p("run.json")
        if info_path.exists():
            info = json.loads(info_path.read_text(encoding="utf-8"))
            if info["queries_fingerprint"] != fp or info["settings"] != self.settings:
                raise RuntimeError("%s holds another run (query set or settings differ)" % self.dir)
            prog = self._progress()
            snap = self.p(prog["checkpoint"]) if prog and prog.get("checkpoint") else self.p("kg_before")
            data, maps, self.passages, meta = S.load(snap)
            self.dr = build_deeprefine(data, self.encoder, llm, self.settings)
            S.restore_bookkeeping(self.dr, maps)
            self.done = meta.get("queries_done", 0)
            self._discard_after(self.done)
            self._log("resumed from %s (%d queries done)" % (snap.name, self.done))
        else:
            if dataset is not None:
                orig_sha = copy_dataset_source(dataset, self.p("source"))
                data = load_copied_source(self.p("source"), dataset)
            else:
                orig_sha = {}
                data = source_data
            self.passages = S.passage_info(data["KG"])
            self.dr = build_deeprefine(S.prepare_source(data), self.encoder, llm, self.settings)
            S.save(self.dr, self.p("kg_before"), self.passages, meta=dict(queries_done=0))
            self.done = 0
            info = dict(run=self.name, created=time.strftime("%Y-%m-%dT%H:%M:%S"), dataset=dataset,
                        queries=len(self.queries), queries_fingerprint=fp, settings=self.settings,
                        source_originals_sha256=orig_sha, **(run_info or {}))
            info_path.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
            self._write_progress(dict(done=0, checkpoint=None))
            self._log("started: %d queries" % len(self.queries))
        self.writes = WriteLog(self.dr, self.encoder)
        return self

    def _discard_after(self, n_done):
        f = self.p("queries.jsonl")
        if not f.exists():
            return
        rows = [json.loads(line) for line in open(f, encoding="utf-8")]
        keep = [r for r in rows if r["index"] < n_done]
        extra = [r for r in rows if r["index"] >= n_done]
        if extra:
            with open(self.p("queries_discarded.jsonl"), "a", encoding="utf-8") as fh:
                for r in extra:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            with open(f, "w", encoding="utf-8") as fh:
                for r in keep:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _log(self, msg):
        with open(self.p("run.log"), "a", encoding="utf-8") as fh:
            fh.write("%s %s\n" % (time.strftime("%H:%M:%S"), msg))

    # ---------------------------------------------------------------- refine
    def refine_one(self, i):
        q = self.queries[i]
        dr = self.dr
        self.llm.reset_stats(qid=q["qid"], index=i, run=self.name)
        enc0 = Counter(self.encoder.stats)
        nodes0, edges0 = dr.kg.number_of_nodes(), dr.kg.number_of_edges()
        t0 = time.monotonic()
        err, rr = None, None
        with open(self.p("deeprefine_stdout.log"), "a", encoding="utf-8") as out, \
                contextlib.redirect_stdout(out):
            print("=== query %d %s" % (i, q["qid"]))
            try:
                _ans, _data, rr = dr.refine(query=q["query"], original_chunk=q.get("original_chunk"))
            except Exception as exc:  # noqa: BLE001 -- recorded, the run goes on
                err = type(exc).__name__ + ": " + str(exc)
                print(traceback.format_exc())
        total = time.monotonic() - t0
        hist = list(getattr(rr, "interaction_history", None) or [])
        executed = self.writes.take()
        llm_wait = self.llm.stats["wait_s"]
        embed_s = self.encoder.stats["seconds"] - enc0["seconds"]
        write_s = sum(w["seconds"] - w["embed_s"] for w in executed)
        rec = dict(index=i, qid=q["qid"], query=q["query"], set=q.get("set"),
                   latency_s=round(total, 3), error=err,
                   time_split=dict(llm_wait_s=round(llm_wait, 3), embed_s=round(embed_s, 3),
                                   write_s=round(write_s, 3),
                                   local_s=round(total - llm_wait - embed_s - write_s, 3)),
                   llm_call_latencies=[c["latency_s"] for c in self.llm.calls],
                   llm_call_cached=[c["cached"] for c in self.llm.calls],
                   llm_calls=self.llm.stats["calls"], llm_cached=self.llm.stats["cached"],
                   llm_failed=self.llm.stats["failed"], llm_attempts=self.llm.stats["attempts"],
                   llm_thinking=self.llm.stats["thinking"], llm_truncated=self.llm.stats["truncated"],
                   prompt_tokens=self.llm.stats["prompt_tokens"],
                   completion_tokens=self.llm.stats["completion_tokens"],
                   total_tokens=self.llm.stats["total_tokens"],
                   embed_calls=self.encoder.stats["calls"] - enc0["calls"],
                   embed_texts=self.encoder.stats["texts"] - enc0["texts"],
                   embed_texts_cached=self.encoder.stats["texts_cached"] - enc0["texts_cached"],
                   steps=len(hist), judgements=[bool(h.answerable) for h in hist],
                   answerable_first=bool(hist and hist[0].answerable),
                   answerable_last=bool(hist and hist[-1].answerable),
                   abduction=bool(rr is not None and rr.error_abduction_reason),
                   actions_raw=getattr(rr, "refinement_action_raw", None),
                   actions_proposed=len(getattr(rr, "refinement_action_list", None) or []),
                   actions_executed=len(executed),
                   inserts_deletes_changing_kg=sum(1 for w in executed
                                                   if w["op"] != "replace_node" and changed_kg(w)),
                   writes_changing_kg=sum(1 for w in executed if changed_kg(w)),
                   write_outcomes=dict(Counter("%s:%s" % (w["op"], w.get("outcome")) for w in executed)),
                   writes=executed,
                   kg_nodes_delta=dr.kg.number_of_nodes() - nodes0,
                   kg_edges_delta=dr.kg.number_of_edges() - edges0,
                   kg_nodes=dr.kg.number_of_nodes(), kg_edges=dr.kg.number_of_edges())
        with open(self.p("queries.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def checkpoint(self):
        name = "ckpt_%06d" % self.done
        t0 = time.monotonic()
        S.save(self.dr, self.p("checkpoints", name), self.passages, meta=dict(queries_done=self.done))
        self._write_progress(dict(done=self.done, checkpoint="checkpoints/" + name))
        keep = int(self.settings["keep_checkpoints"])
        old = sorted(d for d in self.p("checkpoints").iterdir() if d.is_dir() and not d.name.endswith(".tmp"))
        for d in old[:-keep] if keep > 0 else []:
            shutil.rmtree(d)
        self._log("checkpoint %s (%.1f s)" % (name, time.monotonic() - t0))

    def refine_all(self, stop_after=None):
        """Refine the remaining queries in order; checkpoint every
        settings['checkpoint_every']. `stop_after` (tests) stops after that
        many queries of this call, without a checkpoint."""
        every = int(self.settings["checkpoint_every"])
        n = 0
        while self.done < len(self.queries):
            if stop_after is not None and n >= stop_after:
                return False
            self.refine_one(self.done)
            self.done += 1
            n += 1
            if every and self.done % every == 0 and self.done < len(self.queries):
                self.checkpoint()
        return True

    # ---------------------------------------------------------------- finish
    def finish(self, export=True, kg_name="2wikimultihopqa", encoder_model="Qwen/Qwen3-Embedding-0.6B"):
        from qcover.refine import export as X
        S.save(self.dr, self.p("kg_after"), self.passages, meta=dict(queries_done=self.done))
        self._write_progress(dict(done=self.done, checkpoint="kg_after", finished=True))
        ch = S.diff(self.p("kg_before"), self.p("kg_after"))
        self.p("changes").mkdir(exist_ok=True)
        for key, rows in ch.items():
            with open(self.p("changes", key + ".jsonl"), "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        consistency = S.check(self.p("kg_after"))
        recs = [json.loads(line) for line in open(self.p("queries.jsonl"), encoding="utf-8")] \
            if self.p("queries.jsonl").exists() else []
        ops = Counter(w["op"] for r in recs for w in r["writes"])
        info = json.loads(self.p("run.json").read_text(encoding="utf-8"))
        src_ok = None
        if info.get("source_originals_sha256"):
            S.verify_manifest(self.p("source"))
            src_ok = all(S.sha256(p) == h for p, h in info["source_originals_sha256"].items())
        summary = dict(
            run=self.name, queries=len(recs), errors=sum(1 for r in recs if r["error"]),
            llm_calls=sum(r["llm_calls"] for r in recs), llm_cached=sum(r["llm_cached"] for r in recs),
            llm_failed=sum(r["llm_failed"] for r in recs),
            llm_thinking=sum(r.get("llm_thinking", 0) for r in recs),
            llm_truncated=sum(r.get("llm_truncated", 0) for r in recs),
            prompt_tokens=sum(r["prompt_tokens"] for r in recs),
            completion_tokens=sum(r["completion_tokens"] for r in recs),
            total_tokens=sum(r["total_tokens"] for r in recs),
            embed_calls=sum(r["embed_calls"] for r in recs), embed_texts=sum(r["embed_texts"] for r in recs),
            answerable_first=sum(r["answerable_first"] for r in recs),
            with_actions=sum(1 for r in recs if r["actions_executed"]),
            actions_executed=sum(r["actions_executed"] for r in recs), executed_by_op=dict(ops),
            inserts_deletes_changing_kg=sum(r["inserts_deletes_changing_kg"] for r in recs),
            writes_changing_kg=sum(r.get("writes_changing_kg", 0) for r in recs),
            write_outcomes=dict(sum((Counter(r.get("write_outcomes") or {}) for r in recs), Counter())),
            time_split_s={k: round(sum((r.get("time_split") or {}).get(k, 0) for r in recs), 1)
                          for k in ("llm_wait_s", "embed_s", "write_s", "local_s")},
            seconds=round(sum(r["latency_s"] for r in recs), 1),
            changes={k: len(v) for k, v in ch.items()}, consistency=consistency,
            source_unchanged=src_ok)
        price_in, price_out = config.env("QCOVER_REFINE_PRICE_IN_PER_MTOK"), config.env("QCOVER_REFINE_PRICE_OUT_PER_MTOK")
        if price_in and price_out:
            summary["cost_estimate"] = (summary["prompt_tokens"] * float(price_in)
                                        + summary["completion_tokens"] * float(price_out)) / 1e6
        if export:
            summary["export"] = X.export(self.p("kg_after"), self.p("export"), kg_name=kg_name,
                                         encoder_model=encoder_model)
        self.p("summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
        self._log("finished")
        return summary
