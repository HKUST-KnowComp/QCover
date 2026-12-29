"""DeepRefine's own RAG QA evaluation, on any KG, through qcover's call cache.

    python -m qcover.refine.rag_eval --data original --n 20 --out runs/rag_eval/<name>
    python -m qcover.refine.rag_eval --data runs/refine/<run>/export --n 20 --out ...

What it runs is DeepRefine's code, unchanged: the AutoSchemaKG copy of
atlas_rag bundled in third_party/DeepRefine (the one
benchmark/autograph/benchmarking_graph_refiner.py imports) --
RAGBenchmark._process_single_sample for every question: each retriever returns
topN triples, the reader answers with generate_with_context_kg (edge
retrievers), QAJudger.split_answer + judge give EM / F1, QAJudger.recall the
passage recall@2 / @5. That copy of atlas_rag cannot share a process with the
vendored one DeepRefine's refine runs on, so this module runs as its own
process and never imports qcover.retrievers._pins.

Model calls go through qcover:
  reader    an OpenAI client whose chat.completions.create is replaced: every
            request (model, messages, temperature, max_tokens, extra_body) goes
            through qcover.generate.llm.LLMClient -- cached, every attempt in
            attempts.jsonl. atlas_rag turns a failed call into the answer "[]"
            and scores it 0 without a word; the failures are therefore counted
            here and the affected questions flagged.
  encoder   qcover.retrievers.encoders.cached_sentence_encoder (the same cached
            Qwen3-Embedding calls as every other qcover retrieval).

Reader model, endpoint, key and extra_body: QCOVER_READER_MODEL /
_BASE_URL / _API_KEY / _EXTRA_BODY (environment / .env only). Retrievers and
topN: configs rag_eval. Dataset: --dataset (configs/datasets/<name>.yaml, default
2wiki): the original KG's retrieval data, the benchmark file (`benchmark`, e.g.
benchmarks/2wikimultihopqa.json) and the InferenceConfig keyword (`label`).
Questions: that benchmark file, the first --n, or --qids; or --questions.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from types import SimpleNamespace

from qcover import config

AUTOSCHEMAKG = config.REPO / "third_party" / "DeepRefine" / "AutoSchemaKG"


def reader_endpoint(prefix="QCOVER_READER"):
    from qcover.refine.llm import refine_endpoint
    return refine_endpoint(prefix)


class CountingTransport:
    """Counts the requests sent and the transport failures by status
    (rate_limited, timeout, ...: qcover.generate.llm.classify)."""

    def __init__(self, inner):
        self.inner, self.calls, self.errors = inner, 0, Counter()
        self.lock = threading.Lock()

    def __call__(self, body):
        from qcover.generate.llm import classify
        with self.lock:
            self.calls += 1
        try:
            return self.inner(body)
        except Exception as exc:
            with self.lock:
                self.errors[classify(exc)[0]] += 1
            raise


def qcover_openai_client(client, model_extra_body, stats, local=None, stochastic_sample=0, fixed_sample=None):
    """A real OpenAI object (atlas_rag checks the type) whose
    chat.completions.create goes through an LLMClient. `stats` is shared
    (updated under a lock).

    The cache sample (LLMClient.complete sample_idx) of a call: `fixed_sample`
    if given (one client per sample); else `stochastic_sample` for calls with a
    temperature above 0 (or none), 0 for temperature-0 calls -- a second pass
    with stochastic_sample=1 redraws exactly the sampled calls. (Thread-local
    state does not work here: atlas_rag's LLMGenerator runs every request in
    its own ThreadPoolExecutor, so `local` -- `local.sample_idx`, `local.failed`
    -- is only seen by calls made on the setting thread itself.)"""
    from openai import NOT_GIVEN, OpenAI
    oa = OpenAI(api_key="unused", base_url="http://127.0.0.1:9/unused")
    lock = threading.Lock()

    def bump(k, v=1):
        with lock:
            stats[k] += v

    def create(model, messages, extra_body=None, **params):
        if params.get("stream"):
            raise ValueError("streaming reader calls are not supported")
        body = {"model": model, "messages": messages}
        for k, v in params.items():                    # everything atlas sends but the timeout
            if k not in ("timeout", "stream") and v is not NOT_GIVEN and v is not None:
                body[k] = v
        extra = dict(model_extra_body or {})
        if extra_body and extra_body is not NOT_GIVEN:
            extra.update(extra_body)
        if extra:
            body["extra_body"] = extra
        bump("calls")
        sample = fixed_sample
        if sample is None and local is not None:
            sample = getattr(local, "sample_idx", None)
        if sample is None:
            t = body.get("temperature")
            sample = stochastic_sample if (t is None or float(t) > 0) else 0
        if sample:
            bump("sampled_calls")
        res = client.complete(body, {"phase": "reader"}, sample_idx=int(sample))
        if res.get("cached"):
            bump("cached")
        if res["status"] != "ok":
            bump("failed")
            if local is not None:
                local.failed = getattr(local, "failed", 0) + 1
            raise RuntimeError("reader call failed: %s %s" % (res["status"], res.get("error")))
        if res.get("thinking"):
            bump("thinking")
        if res.get("finish_reason") == "length":
            bump("truncated")
        usage = dict(res.get("usage") or {})
        for k, v in usage.items():
            if v and not res.get("cached"):
                bump(k, int(v))
        msg = SimpleNamespace(content=res["text"], reasoning_content=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=None)],
                               usage=SimpleNamespace(model_dump=lambda: dict(usage)))

    oa.chat.completions.create = create
    return oa


def attempt_totals(path):
    """Calls, cache hits, tokens, failures, thinking and truncated replies of
    every session of a run, from its attempts.jsonl (one line per attempt;
    a call is its transport_attempt-0 line, a failure a call whose last
    attempt is not ok)."""
    tot = Counter()
    try:
        fh = open(path, encoding="utf-8")
    except FileNotFoundError:
        return tot
    with fh:
        for line in fh:
            try:
                a = json.loads(line)
            except ValueError:
                continue
            if a.get("transport_attempt", 0) == 0:
                tot["calls"] += 1
            st = a.get("status")
            if st == "ok":
                if a.get("cached"):
                    tot["cached"] += 1
                else:
                    u = a.get("usage") or {}
                    tot["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
                    tot["completion_tokens"] += int(u.get("completion_tokens") or 0)
                tot["thinking"] += bool(a.get("thinking"))
                tot["truncated"] += a.get("finish_reason") == "length"
            else:
                tot["not_ok_attempts"] += 1
                tot["status_" + str(st)] += 1
                if not a.get("will_retry"):
                    tot["failed"] += 1
    return tot


def load_done(path, samples):
    """Rows of an interrupted run's results.jsonl whose _index still names the
    same question (a cut-off last line is skipped) -> {index: row}."""
    done = {}
    try:
        fh = open(path, encoding="utf-8")
    except FileNotFoundError:
        return done
    with fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            i = r.get("_index")
            if isinstance(i, int) and 0 <= i < len(samples) and samples[i]["_id"] == r.get("_id"):
                done[i] = r
    return done


def load_data(spec, dataset="2wiki"):
    if spec == "original":
        from qcover.io import data as qdata
        return qdata.load_retrieval_data(dataset)
    from qcover.io import datasets
    from qcover.refine.export import load_export
    s = datasets.spec(dataset)
    return load_export(spec, kg_name=s["kg_name"], encoder_model=s["encoder_model"])


def hipporag_empty_fallback(r, hits, normalize=None):
    """Wrap a HippoRAGRetriever's query -> personalization step: when the reader's triple filter
    keeps no fact (query2edge returns {}, and PageRank would raise ZeroDivisionError), the facts
    before the filter go through query2edge's own filtered-fact steps -- the path it takes when the
    filter output cannot be parsed. `hits` collects the queries that fell back."""
    import numpy as np
    if normalize is None:
        from atlas_rag.retriever.hipporag import min_max_normalize as normalize
    first = r.q2kg_fn

    def q2kg(query, topN=10):
        d = first(query, topN=topN)
        if d:
            return d
        hits.add(query)
        q = r.sentence_encoder.encode([query], query_type="edge")
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        scores = normalize(r.edge_embeddings @ q[0].T)
        facts = []
        for i in np.argsort(scores)[-topN:][::-1]:
            e = r.edge_list[i]
            if e[0] in r.KG.nodes and e[1] in r.KG.nodes and e in r.KG.edges:
                facts.append([r.KG.nodes[e[0]]["id"], r.KG.edges[e]["relation"], r.KG.nodes[e[1]]["id"]])
        nodes = {}
        for f in facts:
            _d, ii = r.edge_faiss_index.search(r.sentence_encoder.encode(["%s %s %s" % tuple(f)], query_type="search"), 1)
            i = ii[0][0]
            e = r.edge_list[i]
            for n in (e[0], e[1]):
                nodes.setdefault(n, []).append(scores[i])
        nodes = {n: sum(v) / len(v) for n, v in nodes.items()}
        k = r.inference_config.topk_nodes
        if len(nodes) > k:
            nodes = dict(sorted(nodes.items(), key=lambda x: x[1], reverse=True)[:k])
        return nodes
    r.q2kg_fn = q2kg                    # retrieve() calls q2kg_fn (bound to query2edge in __init__)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="'original' or an export directory")
    ap.add_argument("--dataset", default="2wiki", help="qcover dataset (configs/datasets/<name>.yaml): original KG, "
                                                       "benchmark file, retriever keyword")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--qids", help="file with one benchmark _id per line (instead of --n)")
    ap.add_argument("--retrievers", default=None, help="comma list (default configs rag_eval.retrievers)")
    ap.add_argument("--workers", type=int, default=1, help="questions evaluated at once (read only)")
    ap.add_argument("--reader-env", default="QCOVER_READER",
                    help="env prefix of the reader's model / base url / key / extra_body")
    ap.add_argument("--questions", help="JSONL of samples (_id, question, answer, supporting_facts, context) "
                                        "instead of the benchmark file")
    ap.add_argument("--stochastic-sample", type=int, default=0,
                    help="cache sample_idx of the calls with temperature > 0 (0 = the default sample)")
    ap.add_argument("--resume", action="store_true",
                    help="keep the questions already in --out/results.jsonl and do the rest")
    ap.add_argument("--topn", type=int, default=None, help="topN passed to the retrievers (default configs rag_eval.topN)")
    ap.add_argument("--hipporag-empty-fallback", action="store_true",
                    help="HippoRAG: when the triple filter keeps nothing, use the facts before the filter "
                         "(hipporag_empty_fallback); a question that fell back gets HippoRAGRetriever_fallback = 1")
    ap.add_argument("--backoff-min", type=int, default=3,
                    help="halve the workers after a batch with at least this many 429 / timeout failures ...")
    ap.add_argument("--backoff-share", type=float, default=0.05, help="... that are also above this share of its requests")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(AUTOSCHEMAKG))
    import atlas_rag  # noqa: F401  -- DeepRefine's bundled copy
    from atlas_rag.evaluation import BenchMarkConfig, RAGBenchmark
    from atlas_rag.evaluation.evaluation import QAJudger
    from atlas_rag.llm_generator import LLMGenerator
    from atlas_rag.llm_generator.generation_config import GenerationConfig
    from atlas_rag.retriever import SimpleGraphRetriever, SubgraphRetriever, TogV3Retriever
    from atlas_rag.retriever.hipporag import HippoRAGRetriever
    from atlas_rag.retriever.hipporag2 import HippoRAG2Retriever
    from atlas_rag.retriever.inference_config import InferenceConfig
    if not Path(atlas_rag.__file__).is_relative_to(AUTOSCHEMAKG):
        raise SystemExit("atlas_rag resolved to %s, not DeepRefine's copy" % atlas_rag.__file__)

    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient
    from qcover.refine.llm import openai_transport
    from qcover.retrievers.encoders import cached_sentence_encoder

    s = config.default()["rag_eval"]
    topn = int(args.topn if args.topn is not None else s["topN"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, base_url, api_key, extra = reader_endpoint(args.reader_env)
    stats, local = Counter(), threading.local()
    att = open(out / "attempts.jsonl", "a", encoding="utf-8")
    transport = None if config.env("QCOVER_OFFLINE") else CountingTransport(openai_transport(base_url, api_key))
    client = LLMClient(transport, CallCache(), att)
    cfg = GenerationConfig()
    cfg.chat_template_kwargs = {"enable_thinking": False}          # as the benchmark script
    reader = LLMGenerator(client=qcover_openai_client(client, extra, stats, local, args.stochastic_sample),
                          model_name=model, default_config=cfg)
    encoder = cached_sentence_encoder()
    data = load_data(args.data, args.dataset)

    from qcover.io import datasets
    from qcover.io.datasets import sha256
    ds = datasets.spec(args.dataset)
    keyword = ds["label"]                                          # 2wiki: "2wikimultihopqa", configs rag_eval.dataset
    bench_path = config.data_root() / ds["benchmark"]
    if args.questions:
        bench_path = Path(args.questions)
        samples = [json.loads(line) for line in open(bench_path, encoding="utf-8")]
    else:
        samples = json.load(open(bench_path, encoding="utf-8"))
    if args.qids:
        want = [x.strip() for x in open(args.qids, encoding="utf-8") if x.strip()]
        by = {q["_id"]: q for q in samples}
        samples = [by[q] for q in want]
    else:
        samples = samples[:args.n]

    names = (args.retrievers.split(",") if args.retrievers else list(s["retrievers"]))
    # as DeepRefine's benchmark script builds them (benchmarking_graph_refiner.py): SimpleGraph and
    # Subgraph without a config, ToG with InferenceConfig(keyword=<dataset>); HippoRAG / HippoRAG2
    # (not used by that script) with the same config, atlas_rag's defaults otherwise
    make = {"SimpleGraphRetriever": lambda: SimpleGraphRetriever(reader, encoder, data),
            "SubgraphRetriever": lambda: SubgraphRetriever(reader, encoder, data),
            "TogV3Retriever": lambda: TogV3Retriever(reader, encoder, data,
                                                     inference_config=InferenceConfig(keyword=keyword)),
            "HippoRAGRetriever": lambda: HippoRAGRetriever(reader, encoder, data,
                                                           inference_config=InferenceConfig(keyword=keyword)),
            "HippoRAG2Retriever": lambda: HippoRAG2Retriever(reader, encoder, data,
                                                             inference_config=InferenceConfig(keyword=keyword))}
    retrievers, patches, hippo_hits = [], [], set()
    for n in names:
        r = make[n]()
        # atlas_rag's HippoRAGRetriever.query2edge searches self.edge_faiss_index
        # (hipporag.py line 153) that its __init__ never sets; the instance gets
        # the data's edge index (DeepRefine's source is not changed)
        if n == "HippoRAGRetriever" and not hasattr(r, "edge_faiss_index"):
            r.edge_faiss_index = data["edge_faiss_index"]
            patches.append("HippoRAGRetriever.edge_faiss_index = data['edge_faiss_index']")
        if n == "HippoRAGRetriever" and args.hipporag_empty_fallback:
            hipporag_empty_fallback(r, hippo_hits)
            patches.append("HippoRAGRetriever.q2kg_fn: empty triple filter -> the facts before the filter")
        retrievers.append(r)
    bench = RAGBenchmark(config=BenchMarkConfig(dataset_name=keyword, question_file=str(bench_path),
                                                reader_model_name=model, topN=topn,
                                                number_of_samples=len(samples), result_dir=str(out)),
                         logger=None)
    judge = QAJudger()
    rows, events = [], []
    t0 = time.time()

    def one(idx):
        """Each retriever on its own (the same calls, in the same order, as
        _process_single_sample with the whole list), so that one retriever
        raising -- e.g. HippoRAGRetriever's PageRank on an empty personalization
        after the triple filter kept nothing -- loses only its own result:
        `<retriever>_error` / `<retriever>_error_trace`."""
        import traceback
        sample = samples[idx]
        r = dict(question=sample["question"], answer=sample["answer"])
        for name, ret in zip(names, retrievers):
            try:
                r.update(bench._process_single_sample(sample, [ret], reader, judge))
            except Exception as exc:  # noqa: BLE001 -- recorded on the question, the run goes on
                r[name + "_error"] = type(exc).__name__ + ": " + str(exc)[:300]
                r[name + "_error_trace"] = traceback.format_exc()[-1500:]
        if args.hipporag_empty_fallback and "HippoRAGRetriever" in names:
            r["HippoRAGRetriever_fallback"] = int(sample["question"] in hippo_hits)
        errs = [n for n in names if r.get(n + "_error")]
        return dict(r, _id=sample["_id"], _index=idx,
                    fallback_answers=sum(1 for n in names if r.get(n + "_generated_answer") == "[]"),
                    error=("; ".join("%s: %s" % (n, r[n + "_error"]) for n in errs) or None))

    # a rolling pool: a question starts as soon as one finishes; every
    # `check_every` finished questions, too many 429 / timeouts halve the pool
    workers = max(1, int(args.workers))
    check_every = max(8, 4 * workers)
    by_index = load_done(out / "results.jsonl", samples) if args.resume else {}
    if by_index:
        print("resuming: %d of %d questions done" % (len(by_index), len(samples)), flush=True)
    pending, active = [i for i in range(len(samples)) if i not in by_index][::-1], {}
    calls0 = transport.calls if transport else 0
    err0 = Counter(transport.errors) if transport else Counter()
    since = 0
    with open(out / "results.jsonl", "a" if args.resume else "w", encoding="utf-8") as fh, \
            ThreadPoolExecutor(max_workers=workers) as ex:
        while pending or active:
            while pending and len(active) < workers:
                i = pending.pop()
                active[ex.submit(one, i)] = i
            done, _ = wait(list(active), return_when=FIRST_COMPLETED)
            for f in done:
                active.pop(f)
                r = f.result()
                by_index[r["_index"]] = r
                fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
                since += 1
            fh.flush()
            if transport is not None and since >= check_every:
                err = Counter(transport.errors) - err0
                bad = err["rate_limited"] + err["timeout"]
                sent = transport.calls - calls0
                if workers > 1 and bad >= args.backoff_min and bad > args.backoff_share * max(sent, 1):
                    events.append(dict(after_questions=len(by_index), requests=sent,
                                       rate_limited=err["rate_limited"], timeout=err["timeout"],
                                       workers_before=workers, workers_after=max(1, workers // 2)))
                    workers = max(1, workers // 2)
                    print("concurrency lowered:", json.dumps(events[-1]), flush=True)
                calls0, err0, since = transport.calls, Counter(transport.errors), 0
    rows = [by_index[i] for i in range(len(samples))]                # question order
    with open(out / "results.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    att.flush()
    # totals of every session of this run directory (a resumed run included)
    tot = attempt_totals(out / "attempts.jsonl")
    for k in ("calls", "cached", "failed", "thinking", "truncated", "prompt_tokens", "completion_tokens"):
        stats[k] = tot[k]                  # replace (Counter.update would add the session counts again)
    stats["total_tokens"] = stats["prompt_tokens"] + stats["completion_tokens"]
    summary = dict(data=args.data, dataset=args.dataset, questions=len(rows), bench_sha256=sha256(bench_path),
                   questions_with_errors=sum(1 for r in rows if r.get("error")),
                   errors={n: dict(Counter(r[n + "_error"].split(":")[0] for r in rows if r.get(n + "_error")))
                           for n in names if any(r.get(n + "_error") for r in rows)},
                   reader_model=model, reader_extra_body=extra, retrievers=names, topN=topn,
                   reader_calls=stats["calls"], reader_cached=stats["cached"], reader_failed=stats["failed"],
                   reader_thinking=stats["thinking"], reader_truncated=stats["truncated"],
                   # a failed call becomes atlas_rag's fallback answer "[]" (per-question
                   # failure counts through thread-local state do not work, see above)
                   questions_with_failures=sum(1 for r in rows if any(
                       r.get(n + "_generated_answer") == "[]" for n in names)),
                   tokens=dict(prompt=stats["prompt_tokens"], completion=stats["completion_tokens"],
                               total=stats["total_tokens"]),
                   workers_start=int(args.workers), workers_end=workers, concurrency_events=events,
                   reader_env=args.reader_env, harness_patches=patches,
                   questions_file=str(bench_path), stochastic_sample=args.stochastic_sample,
                   sampled_calls=stats["sampled_calls"],
                   transport_requests=transport.calls if transport else 0,
                   # not-ok attempts by status over every session of the run directory
                   transport_errors={k[7:]: v for k, v in tot.items() if k.startswith("status_")},
                   seconds=round(time.time() - t0, 1))
    for n in names:
        summary["%s_fallback_answers" % n] = sum(1 for r in rows if r.get("%s_generated_answer" % n) == "[]")
        summary["%s_scored" % n] = sum(1 for r in rows if r.get("%s_f1" % n) is not None)
        summary["%s_errors" % n] = sum(1 for r in rows if r.get("%s_error" % n))
        for m in ("em", "f1", "recall@2", "recall@5"):
            vals = [r.get("%s_%s" % (n, m)) for r in rows if r.get("%s_%s" % (n, m)) is not None]
            summary["%s_%s" % (n, m)] = sum(vals) / len(vals) if vals else None
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    att.close()
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()
