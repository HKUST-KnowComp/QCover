"""Guard evaluation: do the refined KGs still answer qcover's own questions?

No new refine: the KG backups of experiments/refine_downstream.py
(runs/refine/downstream/<group>/kg_before, kg_after, changes, export) are read.

Questions: the main questions of query_set_v2_onepr (one per region; 3726),
as rag_eval samples (_id = qid, question, answer; no supporting_facts /
context, so atlas_rag's passage recall is 0 and not used). A question is
correct when atlas_rag's QAJudger gives EM 1 (after split_answer); F1 is its
token-level F1.

  flips             per question: correct in the original KG and not in a
                    refined one (negative flip), the reverse (positive), same
  region_changes    the refine edits around a question's region: removed /
                    relation-changed edges among or touching the region's
                    triples, added edges touching its entities
  support_status    whether each support triple is still an edge of the KG,
                    with the same relation
  edit_stats        removed / relation-changed / added edges of a refine run,
                    and how many removed or changed edges support a qcover question
  pass rate         python -m qcover.refine.guard_eval passrate ... : each
                    question answered `samples` times at `temperature`,
                    closed book (atlas_rag's cot_system_instruction_no_doc, as
                    LLMGenerator.generate_cot) or with SubgraphRetriever's
                    context (generate_with_context_kg); the retrieval is the
                    default sample, the k-th answer uses cache sample k
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from qcover import config

V2 = config.REPO / "runs" / "query_set_v2_onepr"
META = ("region", "position", "size_bin", "composed", "composed_types", "support_ids")


# ---------------------------------------------------------------- questions
def main_questions(path=None):
    """query_set_v2_onepr main questions -> rag_eval samples (meta fields kept)."""
    path = Path(path or V2 / "questions.jsonl")
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            q = json.loads(line)
            if not q.get("is_main"):
                continue
            out.append(dict(_id=q["qid"], question=q["question"], answer=q["answer"], supporting_facts=[],
                            context=[], type="qcover", n_support=len(q["support_ids"]),
                            **{k: q[k] for k in META}))
    return out


def write_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_results(path):
    with open(path, encoding="utf-8") as fh:
        return {r["_id"]: r for r in (json.loads(line) for line in fh)}


# ---------------------------------------------------------------- flips
def correct(row, rt):
    em = row.get(rt + "_em")
    return None if em is None else em == 1


def flips(base, rows, rt, ids=None):
    """Per-question comparison of `rows` against `base` (both {_id: result})
    for retriever `rt`, over the questions scored on both sides."""
    ids = [i for i in (ids if ids is not None else base) if i in rows and correct(base[i], rt) is not None
           and correct(rows[i], rt) is not None]
    pos = [i for i in ids if not correct(base[i], rt) and correct(rows[i], rt)]
    neg = [i for i in ids if correct(base[i], rt) and not correct(rows[i], rt)]
    n = len(ids)

    def mean(key, rs):
        return sum(rs[i][rt + key] for i in ids) / n if n else None
    df = [rows[i][rt + "_f1"] - base[i][rt + "_f1"] for i in ids]
    return dict(n=n, pos=len(pos), neg=len(neg), same=n - len(pos) - len(neg), pos_ids=pos, neg_ids=neg,
                f1_base=mean("_f1", base), f1=mean("_f1", rows), em_base=mean("_em", base), em=mean("_em", rows),
                f1_up=sum(d > 1e-9 for d in df), f1_down=sum(d < -1e-9 for d in df),
                df1=(sum(df) / n) if n else None)


# ---------------------------------------------------------------- KG edits
def load_changes(run_dir):
    run_dir = Path(run_dir)
    out = {}
    for key in ("added_edges", "removed_edges", "relation_changed", "added_nodes", "removed_nodes"):
        p = run_dir / "changes" / (key + ".jsonl")
        out[key] = [json.loads(line) for line in open(p, encoding="utf-8")] if p.exists() else []
    return out


def region_changes(region_keys, changes):
    """Edits around one region. `region_keys`: the (u, v) node keys of its
    triples (triples + hub_triples). -> [dict(kind, in_region, head, relation, tail)]."""
    region_keys = set(map(tuple, region_keys))
    ents = {n for e in region_keys for n in e}
    out = []
    for kind, key in (("removed", "removed_edges"), ("relation_changed", "relation_changed"),
                      ("added", "added_edges")):
        for c in changes[key]:
            k = (c["head_key"], c["tail_key"])
            if k in region_keys or c["head_key"] in ents or c["tail_key"] in ents:
                rel = c.get("relation") if kind != "relation_changed" else "%s -> %s" % (c["before"], c["after"])
                out.append(dict(kind=kind, in_region=k in region_keys, head=c["head"], relation=rel,
                                tail=c["tail"]))
    return out


def support_status(kg_before, kg_after, keys):
    """-> [dict(present, same_relation)] per support edge key (u, v)."""
    out = []
    for u, v in keys:
        present = kg_after.has_edge(u, v)
        same = present and kg_before.has_edge(u, v) and \
            kg_after.edges[u, v].get("relation") == kg_before.edges[u, v].get("relation")
        out.append(dict(present=present, same_relation=bool(same)))
    return out


def edit_stats(run_dir, support_keys):
    """Removed / relation-changed / added edges of a refine run (kg_before ->
    kg_after) and how many of the removed or changed ones support a question.
    `support_keys`: {(u, v): [qid, ...]}."""
    ch = load_changes(run_dir)
    removed = [(c["head_key"], c["tail_key"]) for c in ch["removed_edges"]]
    changed = [(c["head_key"], c["tail_key"]) for c in ch["relation_changed"]]
    hit_r = [k for k in removed if k in support_keys]
    hit_c = [k for k in changed if k in support_keys]
    return dict(removed=len(removed), relation_changed=len(changed), added=len(ch["added_edges"]),
                added_nodes=len(ch["added_nodes"]), removed_nodes=len(ch["removed_nodes"]),
                removed_support=len(hit_r), changed_support=len(hit_c),
                questions_losing_support=len({q for k in hit_r for q in support_keys[k]}),
                questions_with_changed_support=len({q for k in hit_c for q in support_keys[k]}))


def histogram(counts, k):
    """counts of correct answers per question (0..k) -> [n_0, ..., n_k]."""
    h = [0] * (k + 1)
    for c in counts:
        h[int(c)] += 1
    return h


# ---------------------------------------------------------------- semantic judge
JUDGE_VERSION = "equiv-v1"
JUDGE_ENV = "QCOVER_JUDGE"


def judge_messages(question, reference, candidate, passages, version=JUDGE_VERSION):
    """Chat messages of one equivalence judgement (resources/prompts/equiv-v1.yaml)."""
    from qcover.generate.prompts import load_prompt
    p = load_prompt(version)
    block = "\n\n".join("[P%d] %s" % (k + 1, t) for k, (_f, t) in enumerate(passages)) or "(none)"
    user = p["user"].format(QUESTION=question, REFERENCE=reference, CANDIDATE=candidate if candidate else "(empty)",
                            PASSAGES=block)
    return [{"role": "system", "content": p["system"]}, {"role": "user", "content": user}]


def parse_judgment(raw):
    """-> (status, {"equivalent": bool, "reason": str} | None, error)."""
    import json_repair
    if raw is None or not str(raw).strip():
        return "empty", None, None
    try:
        d = json_repair.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return "parse_error", None, type(exc).__name__ + ": " + str(exc)
    if isinstance(d, dict) and isinstance(d.get("equivalent"), bool):
        return "ok", dict(equivalent=d["equivalent"], reason=str(d.get("reason") or "")), None
    return "parse_error", None, "no boolean 'equivalent' in reply"


def judge_one(client, model, extra_body, item, max_tokens=300, parse_retries=2):
    """item: dict(key, question, reference, candidate, passages[(id, text)])
    -> record with `equivalent` (None when no parseable reply) and `reason`;
    temperature 0, through the call cache."""
    from qcover.generate.llm import chat_request
    body = chat_request(model, judge_messages(item["question"], item["reference"], item["candidate"],
                                              item["passages"]), 0.0, max_tokens, extra_body=extra_body or None)
    res, draw = None, 0
    for call in range(parse_retries + 1):
        res = client.complete(body, {"phase": "judge", "key": item["key"], "call": call}, draw=draw,
                              parse=parse_judgment)
        if res["status"] == "ok" and res["parse_status"] == "ok":
            break
        if res["status"] != "ok":
            break
        draw += 1
    ok = res["status"] == "ok" and res.get("parse_status") == "ok"
    return dict({k: v for k, v in item.items() if k != "passages"}, n_passages=len(item["passages"]),
                status=res["status"] if res["status"] != "ok" else res.get("parse_status"),
                equivalent=res["parsed"]["equivalent"] if ok else None,
                reason=res["parsed"]["reason"] if ok else None, raw=res.get("text"), draw=draw,
                cached=bool(res.get("cached")), model=model, prompt_version=JUDGE_VERSION)


def flip_items(base, runs, questions, regions, sources, retrievers):
    """What the judge sees for every EM flip of each run in `runs` ({name:
    results}) against `base`: the answer on the EM-wrong side, the
    reference, and the source passages (sources: refine.passages.TripleSources)
    of the question's region triples. -> {(qid, candidate): item}; one item per
    (question, answer), however many runs share it."""
    items = {}
    for rows in runs.values():
        for rt in retrievers:
            f = flips(base, rows, rt)
            for qids, side in ((f["pos_ids"], base), (f["neg_ids"], rows)):
                for q in qids:
                    cand = str(side[q].get(rt + "short_answer", "")).strip()
                    if (q, cand) in items:
                        continue
                    reg = regions[questions[q]["region"]]
                    items[(q, cand)] = dict(key="%s|%s" % (q, cand), qid=q, question=questions[q]["question"],
                                            reference=questions[q]["answer"], candidate=cand,
                                            passages=sources.passages_for_edges(
                                                [t["edge_list_idx"] for t in reg["triples"] + reg["hub_triples"]]))
    return items


def semantic_flips(base, rows, rt, judged, ids=None):
    """Flips after the judgement: a side is correct when its EM is 1 or its
    answer was judged equivalent (`judged`: {(qid, candidate): bool}); only
    the EM flips are judged. -> dict(em_pos, em_neg, sem_pos, sem_neg,
    em_flip_sem_same, unjudged)."""
    f = flips(base, rows, rt, ids)
    out = dict(em_pos=f["pos"], em_neg=f["neg"], sem_pos=0, sem_neg=0, em_flip_sem_same=0, unjudged=0)
    for kind, qids, wrong_side in (("pos", f["pos_ids"], base), ("neg", f["neg_ids"], rows)):
        for q in qids:
            v = judged.get((q, str(wrong_side[q].get(rt + "short_answer", "")).strip()))
            if v is None:
                out["unjudged"] += 1
            elif v:
                out["em_flip_sem_same"] += 1
            else:
                out["sem_" + kind] += 1
    return out


# ---------------------------------------------------------------- pass rate (own process)
def passrate(argv=None):
    from qcover.refine import rag_eval as R
    ap = argparse.ArgumentParser(prog="python -m qcover.refine.guard_eval passrate")
    ap.add_argument("--data", default="original")
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["closed", "subgraph"], required=True)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--reader-env", default="QCOVER_PAPER_READER")
    ap.add_argument("--resume", action="store_true", help="keep the questions already in --out/results.jsonl")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(R.AUTOSCHEMAKG))
    import atlas_rag  # noqa: F401  -- DeepRefine's bundled copy
    from atlas_rag.evaluation.evaluation import QAJudger
    from atlas_rag.llm_generator import LLMGenerator
    from atlas_rag.llm_generator.generation_config import GenerationConfig
    from atlas_rag.llm_generator.prompt.rag_prompt import cot_system_instruction_no_doc
    from atlas_rag.retriever import SubgraphRetriever
    if not Path(atlas_rag.__file__).is_relative_to(R.AUTOSCHEMAKG):
        raise SystemExit("atlas_rag resolved to %s, not DeepRefine's copy" % atlas_rag.__file__)
    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient
    from qcover.refine.llm import openai_transport
    from qcover.retrievers.encoders import cached_sentence_encoder

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, base_url, api_key, extra = R.reader_endpoint(args.reader_env)
    stats = Counter()
    att = open(out / "attempts.jsonl", "a", encoding="utf-8")
    transport = None if config.env("QCOVER_OFFLINE") else R.CountingTransport(openai_transport(base_url, api_key))
    client = LLMClient(transport, CallCache(), att)
    cfg = GenerationConfig()
    cfg.chat_template_kwargs = {"enable_thinking": False}          # as DeepRefine's benchmark script
    # the retrieval uses the default sample (it replays rag_eval's); the k-th
    # answer goes through a client fixed to cache sample k (atlas_rag runs each
    # request in its own thread pool, so the sample cannot be set per thread)
    reader = LLMGenerator(client=R.qcover_openai_client(client, extra, stats), model_name=model,
                          default_config=cfg)
    answerers = [LLMGenerator(client=R.qcover_openai_client(client, extra, stats, fixed_sample=k),
                              model_name=model, default_config=cfg) for k in range(args.samples)]
    retriever = None
    if args.mode == "subgraph":
        retriever = SubgraphRetriever(reader, cached_sentence_encoder(), R.load_data(args.data))
    judge = QAJudger()
    samples = [json.loads(line) for line in open(args.questions, encoding="utf-8")]
    topn = int(config.default()["rag_eval"]["topN"])

    def answer(k, s, ctx):
        if ctx is None:
            msgs = [{"role": "system", "content": "".join(cot_system_instruction_no_doc)},
                    {"role": "user", "content": s["question"]}]
            return answerers[k].generate_response(msgs, max_new_tokens=2048, temperature=args.temperature)
        return answerers[k].generate_with_context_kg(s["question"], ctx, max_new_tokens=2048,
                                                     temperature=args.temperature)

    def one(s):
        """One question: the retrieval, then its `samples` answers at once."""
        import traceback
        row = dict(_id=s["_id"], mode=args.mode, answers=[], em=[], f1=[], error=None)
        try:
            ctx = None
            if retriever is not None:                  # the default sample: replays rag_eval's retrieval
                lines, _ids = retriever.retrieve(s["question"], topN=topn)
                ctx = "\n".join(lines)
                row["context_lines"] = len(lines)
            with ThreadPoolExecutor(max_workers=args.samples) as inner:
                texts = list(inner.map(lambda k: answer(k, s, ctx), range(args.samples)))
            for text in texts:                         # in sample order
                short = judge.split_answer(text)
                em, f1 = judge.judge(short, s["answer"])
                row["answers"].append(short.strip())
                row["em"].append(int(em))
                row["f1"].append(float(f1))
        except Exception as exc:  # noqa: BLE001 -- recorded on the question
            row["error"] = type(exc).__name__ + ": " + str(exc)[:300]
            row["error_trace"] = traceback.format_exc()[-1500:]
        row["n_correct"] = sum(row["em"])
        return row

    rf = out / "results.jsonl"
    done = {}
    if args.resume and rf.exists():
        ids = {s["_id"] for s in samples}
        for line in open(rf, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:                          # a line cut off by the interruption
                continue
            if r.get("_id") in ids and (len(r.get("em") or []) == args.samples or r.get("error")):
                done[r["_id"]] = r
        print("resuming: %d of %d questions done" % (len(done), len(samples)), flush=True)
    todo = [s for s in samples if s["_id"] not in done]
    t0 = time.time()
    from concurrent.futures import as_completed
    with open(rf, "a" if args.resume else "w", encoding="utf-8") as fh, \
            ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in as_completed([ex.submit(one, s) for s in todo]):
            r = f.result()
            done[r["_id"]] = r
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
    rows = [done[s["_id"]] for s in samples]
    write_jsonl(rows, rf)                               # question order
    att.flush()
    tot = R.attempt_totals(out / "attempts.jsonl")      # every session of this run
    summary = dict(data=args.data, mode=args.mode, questions=len(rows), samples=args.samples,
                   temperature=args.temperature, reader_model=model, reader_extra_body=extra,
                   errors=sum(1 for r in rows if r["error"]), reader_calls=tot["calls"],
                   reader_cached=tot["cached"], reader_failed=tot["failed"],
                   reader_thinking=tot["thinking"], reader_truncated=tot["truncated"],
                   tokens=dict(prompt=tot["prompt_tokens"], completion=tot["completion_tokens"]),
                   transport_errors={k[7:]: v for k, v in tot.items() if k.startswith("status_")},
                   histogram=histogram([r["n_correct"] for r in rows if not r["error"]], args.samples),
                   seconds=round(time.time() - t0, 1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    att.close()
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "passrate":
        passrate(sys.argv[2:])
    else:
        raise SystemExit("usage: python -m qcover.refine.guard_eval passrate --questions F --out D --mode closed|subgraph")
