"""Experiment 6a: retrieve every question of two query sets with F, E100 and D.

    python experiments/retrieval_coverage_retrieve.py questions   # runs/retrieval_coverage/questions.jsonl (ours + bench)
    python experiments/retrieval_coverage_retrieve.py embed       # query vectors into the call cache, in batches
    python experiments/retrieval_coverage_retrieve.py retrieve [--workers N]   # runs/retrieval_coverage/records.jsonl (resumable)

Query sets
  ours   every main question of experiment 5 (split design, runs/query_set_v1/questions.jsonl)
  bench  the 1000 2WikiMultihopQA questions the 2wiki KG was built from
         (data root: benchmarks/2wikimultihopqa.json, see data/MANIFEST.md)

Retrieval is qcover.retrievers.retrieve_one (REAfiner exp4's record, mention
rule = config mentions.rule). An ours question is scored against its own
region: the region's vertices under the exp5 dp partition, and as the region's
triple set E the triples its generation call was shown (induced edges + hub
triples). A bench question has no region: it is scored against an empty region,
so the region-relative fields (category "own", recall, mentioned region
entities, anchor distances) are empty or null; R(q) and the per-triple fields
that do not depend on a region are as for ours.

R_X(q) is the edge_list_idx set of retriever X's final context
(`retrieved_ids`). records.jsonl has one line per question x retriever.

Every embedding goes through the call cache (qcover.cache, runs/cache); every
encode call -- cache hit or API call -- is one line of runs/retrieval_coverage/attempts.jsonl,
and an API exception is logged there and re-raised. `retrieve` runs with
QCOVER_OFFLINE=1, so a vector missing from the cache is an error, never a call.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import networkx as nx
import numpy as np

from qcover import config

OUT = config.REPO / "runs" / "retrieval_coverage"
EXP5 = config.REPO / "runs" / "query_set_v1"
RETRIEVERS = ("F", "E100", "D")
BATCH = 32


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


# ---------------------------------------------------------------- query sets
def bench_path():
    return config.data_root() / "benchmarks" / "2wikimultihopqa.json"


def cmd_questions(_args):
    from qcover.io.datasets import sha256
    from qcover.io.setup_data import load_sources
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for q in _jsonl(EXP5 / "questions.jsonl"):
        if q["is_main"]:
            rows.append(dict(set="ours", qid=q["qid"], question=q["question"],
                             region=q["region"], group_index=q["group_index"],
                             anchors=q["anchors"], position=q["position"],
                             size_bin=q["size_bin"], all_checks_pass=q["all_checks_pass"]))
    path = bench_path()
    want = [f for f in load_sources()["files"] if f["target"] == "benchmarks/2wikimultihopqa.json"]
    got = sha256(path)
    if not want or got not in want[0]["sha256"]:
        raise SystemExit("%s: sha256 %s not in the manifest" % (path, got))
    bench = json.load(open(path, encoding="utf-8"))
    if len(bench) != 1000:
        raise SystemExit("expected 1000 bench questions, found %d" % len(bench))
    for q in bench:
        rows.append(dict(set="bench", qid="bench-" + q["_id"], question=q["question"],
                         region=None, type=q["type"], answer=q["answer"]))
    with open(OUT / "questions.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = dict(bench_path=str(path.resolve()), bench_sha256=got, n_bench=len(bench),
                n_ours=sum(r["set"] == "ours" for r in rows))
    (OUT / "questions_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log("ours %d, bench %d (%s, sha256 %s)" % (meta["n_ours"], len(bench), path.resolve(), got))


# ---------------------------------------------------------------- logged encoder
class LoggedEncoder:
    """A qcover.cache.CachedEncoder whose every encode call writes one line to
    attempts.jsonl: texts, how many came from the cache, latency, status and
    any exception (logged, then re-raised)."""

    def __init__(self, cached, log_path):
        self.cached = cached
        self.log_path = log_path

    def _write(self, line):
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")

    def encode(self, texts, query_type=None, **kw):
        texts = [texts] if isinstance(texts, str) else list(texts)
        opts = {k: kw[k] for k in sorted(kw)}
        n_hit = sum(self.cached.cache.get(self.cached.KIND,
                                          self.cached._request(t, query_type, opts)) is not None
                    for t in dict.fromkeys(texts))
        base = dict(kind="embedding", model=self.cached.model, query_type=query_type,
                    n_texts=len(texts), n_distinct=len(dict.fromkeys(texts)), n_cached=n_hit,
                    first_text=texts[0][:120] if texts else None, pid=os.getpid())
        t0 = time.monotonic()
        try:
            out = self.cached.encode(texts, query_type=query_type, **kw)
        except Exception as exc:  # noqa: BLE001 -- logged, then re-raised
            self._write(dict(base, status="error", error=type(exc).__name__ + ": " + str(exc),
                             latency_s=round(time.monotonic() - t0, 3), time=_now()))
            raise
        self._write(dict(base, status="ok", error=None, cached=(n_hit == base["n_distinct"]),
                         latency_s=round(time.monotonic() - t0, 3), time=_now()))
        return out


def _now():
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def cmd_embed(args):
    from qcover.retrievers.encoders import cached_sentence_encoder
    qs = _jsonl(OUT / "questions.jsonl")
    texts = list(dict.fromkeys(q["question"] for q in qs))
    enc = LoggedEncoder(cached_sentence_encoder(), OUT / "attempts.jsonl")
    log("%d distinct question texts, batches of %d" % (len(texts), args.batch))
    for i in range(0, len(texts), args.batch):
        batch = texts[i:i + args.batch]
        for attempt in range(5):
            try:
                enc.encode(batch, query_type="edge")
                break
            except Exception as exc:  # noqa: BLE001 -- already logged by LoggedEncoder
                if attempt == 4:
                    raise
                log("batch %d: %s -- retry %d" % (i, exc, attempt + 1))
                time.sleep(4 * 2 ** attempt)
        if (i // args.batch) % 20 == 0:
            log("%d/%d embedded" % (min(i + args.batch, len(texts)), len(texts)))
    log("done")


# ---------------------------------------------------------------- retrieval
_W = {}


def _empty_region(ctx, labels):
    from qcover.retrievers.context import Region
    n = ctx.A.shape[0]
    return Region(region=-1, labels=labels, S=np.zeros(0, dtype=np.int64),
                  in_S=np.zeros(n, dtype=bool), eidx=[], G=nx.Graph(),
                  dist=np.full(n, np.inf), adj_regions=set())


def _init_worker():
    os.environ["QCOVER_OFFLINE"] = "1"            # every vector must come from the cache
    from qcover import hubs
    from qcover.io import data as qdata, datasets
    from qcover.retrievers.context import RetrievalContext
    from qcover.retrievers.deeprefine import DeepRefineRetrievers
    from qcover.retrievers.encoders import cached_sentence_encoder
    g, st = datasets.load("2wiki"), datasets.load_store("2wiki")
    data = qdata.load_retrieval_data("2wiki")
    h_rel = hubs.hub_sets(g, st, datasets.spec("2wiki")["hub_degree"])["H_rel"]
    enc = LoggedEncoder(cached_sentence_encoder(), OUT / "attempts.jsonl")
    ctx = RetrievalContext(g, data, enc, h_rel)
    rt = DeepRefineRetrievers(ctx, data)
    pos = {nid: i for i, nid in enumerate(g.node_ids)}
    labels = np.full(g.A.shape[0], -1, dtype=np.int64)
    shown = {}
    for r in _jsonl(EXP5 / "regions.jsonl"):
        for nid in r["entity_node_ids"]:
            labels[pos[nid]] = r["region"]
        shown[r["region"]] = sorted({tr["edge_list_idx"] for k in ("triples", "hub_triples")
                                     for tr in r[k]})
    _W.update(ctx=ctx, rt=rt, labels=labels, shown=shown, regions={})
    _W["empty"] = _empty_region(ctx, labels)


def _region(rid):
    from qcover.retrievers.context import Region
    if rid not in _W["regions"]:
        if len(_W["regions"]) > 64:
            _W["regions"].clear()
        _W["regions"][rid] = Region.build(_W["ctx"], rid, _W["labels"], eidx=_W["shown"][rid])
    return _W["regions"][rid]


def _retrieve(q):
    from qcover.retrievers.retrieve import retrieve_one
    t0 = time.monotonic()
    reg = _W["empty"] if q["region"] is None else _region(q["region"])
    rec = retrieve_one(_W["ctx"], _W["rt"], reg, q["question"])
    rows = []
    for x in RETRIEVERS:
        r = rec["retrievers"][x]
        rows.append(dict(
            set=q["set"], qid=q["qid"], question=q["question"], region=q["region"], retriever=x,
            R=rec["retrieved_ids"][x], n_R=len(rec["retrieved_ids"][x]),
            params=r["params"], metrics=r["metrics"], retrieval=r["retrieval"],
            mention_rule=rec.get("mention_rule", "exact"),
            mentioned_region_entities=rec["mentioned_region_entities"],
            mentioned_region_entities_exact=rec.get("mentioned_region_entities_exact"),
            unmapped_triples=rec["unmapped_triples"].get(x, []),
            latency_s=round(time.monotonic() - t0, 3)))
    return rows


def cmd_retrieve(args):
    qs = _jsonl(OUT / "questions.jsonl")
    rec_path = OUT / "records.jsonl"
    done = set()
    if rec_path.exists():
        for line in open(rec_path, encoding="utf-8"):
            d = json.loads(line)
            done.add((d["qid"], d["retriever"]))
    todo = [q for q in qs if not all((q["qid"], x) in done for x in RETRIEVERS)]
    if args.limit:
        todo = todo[:args.limit]
    log("%d questions, %d to retrieve, %d workers" % (len(qs), len(todo), args.workers))
    with open(rec_path, "a", encoding="utf-8") as fh, \
            get_context("fork").Pool(args.workers, initializer=_init_worker) as pool:
        for n, rows in enumerate(pool.imap_unordered(_retrieve, todo, chunksize=4), 1):
            for r in rows:
                if (r["qid"], r["retriever"]) not in done:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 200 == 0 or n == len(todo):
                log("%d/%d" % (n, len(todo)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("questions")
    p = sub.add_parser("embed")
    p.add_argument("--batch", type=int, default=BATCH)
    p = sub.add_parser("retrieve")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"questions": cmd_questions, "embed": cmd_embed, "retrieve": cmd_retrieve}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
