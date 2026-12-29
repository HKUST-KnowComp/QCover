"""Replay part of a finished refine run's writes on its kg_before, without the LLM.

    out = replay_writes(run_dir, out_dir, encoder, keep=lambda w, r: w["op"] == "insert_edge")

A fresh DeepRefine instance is built from the run's kg_before snapshot (as a
resumed run is: state.load, the run's settings, restore_bookkeeping); then the
run's top-level writes that `keep(write, query record)` selects are called again, in their original
order, through DeepRefine's own _insert_edge / _delete_edge / _replace_node with
their recorded arguments. Writes made inside a replace_node are not top-level
and are not replayed on their own. No DeepRefine code is changed; the LLM is
never called (llm_generator=None); embeddings go through `encoder` (the call
cache replays the vectors the run computed).

out_dir/
  writes.jsonl   one line per replayed write: query index / qid / write index,
                 op, args, the original outcome, the replayed outcome
                 (runner.WriteLog's rule), the (subject, object) keys at replay
                 time, whether that pair had an edge in kg_before
  kg_after/      snapshot after the last replayed write (kg_before is the run's)
  changes/       kg_after against the run's kg_before (state.diff), consistency
  export/        retrieval data (refine.export)
  summary.json
"""
from __future__ import annotations

import json
import pickle
from collections import Counter
from pathlib import Path

from qcover.refine import state as S
from qcover.refine.runner import LoggedEncoder, WriteLog, build_deeprefine

OPS = {"insert_edge": "_insert_edge", "delete_edge": "_delete_edge", "replace_node": "_replace_node"}


def _jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def replay_writes(run_dir, out_dir, encoder, keep, export=True, kg_name="2wikimultihopqa",
                  encoder_model="Qwen/Qwen3-Embedding-0.6B"):
    from qcover.refine import export as X
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["settings"]
    data, maps, passages, _meta = S.load(run_dir / "kg_before")
    with open(run_dir / "kg_before" / "kg.pkl", "rb") as fh:
        kg0 = pickle.load(fh)
    enc = LoggedEncoder(encoder, out_dir / "embed_attempts.jsonl")
    dr = build_deeprefine(data, enc, None, settings)
    S.restore_bookkeeping(dr, maps)
    log = WriteLog(dr, enc)
    rows = []
    for r in _jsonl(run_dir / "queries.jsonl"):
        for j, w in enumerate(r["writes"]):
            if not keep(w, r):
                continue
            args = list(w["args"])
            ends = args[:1] + args[-1:] if w["op"] != "replace_node" else args[:2]
            keys = [log._key(a) for a in ends]
            err = None
            try:
                getattr(dr, OPS[w["op"]])(*args)
            except Exception as exc:  # noqa: BLE001 -- recorded (WriteLog has the outcome "error")
                err = type(exc).__name__ + ": " + str(exc)
            got = log.take()
            new = got[0] if got else {}
            rows.append(dict(index=r["index"], qid=r["qid"], write=j, edit=w.get("edit"), op=w["op"], args=args,
                             original_outcome=w.get("outcome"), outcome=new.get("outcome"),
                             existing_relation=new.get("existing_relation"), error=err,
                             keys=keys, pair_in_kg_before=None not in keys and w["op"] != "replace_node"
                             and kg0.has_edge(*keys)))
    with open(out_dir / "writes.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    S.save(dr, out_dir / "kg_after", passages, meta=dict(replayed_from=str(run_dir), writes=len(rows)))
    ch = S.diff(run_dir / "kg_before", out_dir / "kg_after")
    (out_dir / "changes").mkdir(exist_ok=True)
    for key, rr in ch.items():
        with open(out_dir / "changes" / (key + ".jsonl"), "w", encoding="utf-8") as fh:
            for x in rr:
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    summary = dict(run=str(run_dir), writes=len(rows),
                   outcomes=dict(Counter("%s:%s" % (x["op"], x["outcome"]) for x in rows)),
                   transitions=dict(Counter("%s -> %s" % (x["original_outcome"], x["outcome"]) for x in rows)),
                   changes={k: len(v) for k, v in ch.items()}, consistency=S.check(out_dir / "kg_after"),
                   embed=dict(enc.stats))
    if export:
        summary["export"] = X.export(out_dir / "kg_after", out_dir / "export", kg_name=kg_name,
                                     encoder_model=encoder_model)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    return summary
