"""GraphRefine baseline (prompt version, on GraphJudge's per-triple judgement flow): one LLM call per KG triple with its
source passages, the refiner prompt of GraphRefine (Kim et al., ACL 2026, Figure 10), write-back by its Eq. 11-13.

    PYTHONPATH=src:third_party:experiments python experiments/graphrefine.py pilot        # 200 triples per dataset
    PYTHONPATH=src:third_party:experiments python experiments/graphrefine.py report_pilot

Code source: GraphJudge (https://github.com/hhy-huang/GraphJudge, commit 0ae5913d49d8b530c254cbc0cefa71a57d107bb5, MIT),
cloned to third_party/GraphJudge, not modified. Its Graph Judgement step (datasets/prepare_KGCom.ipynb: one prompt per
triple; graph_judger/lora_infer_batch.py / chat/run_chatgpt_gj.py: one call per prompt; notebook "Filter the generated
graphs": per-triple verdict -> the triples kept) is followed with three changes:
  - the judge is our refine LLM (QCOVER_REFINE: DeepSeek-V4.1-Flash), temperature 0, reasoning off (the endpoint's
    extra_body), not fine-tuned (GraphJudge: a LoRA Llama-2-7B; its API script run_chatgpt_gj.py uses gpt-4o-mini at
    temperature 0.7);
  - the prompt is GraphRefine's refiner prompt (PROMPT: transcribed from the page image of Figure 10; lines the figure
    wraps at about 90 characters are joined, one sentence per line; blank lines and line breaks between items kept; no
    character-level spaces added), one user message, $TRIPLE$ = ['head', 'relation', 'tail'] (a Python list literal,
    the output format's), $TEXT$ = the triple's source passages;
  - the reply is parsed as one of KEEP / DELETE / FIX / REWRITE and a triple (the prompt's format: a Python literal;
    else the literal inside the reply; else the format's shape with unescaped quotes in a name, split at "', '").
GraphJudge's entity-centric text denoising (ECTD) and its fine-tuning (KASFT) are not used.
Triples: the original KG's relation edges between two different entities (w(E) of §3: 2wiki 38,600, HotpotQA 42,248);
self-loops are not refined (kept). Source passages = qcover.refine.passages.TripleSources (the passages the AutoSchemaKG
extraction record says the triple was extracted from), "Title: text" as in the corpus, in corpus (text_dict) order, joined
by a blank line, at most DOC_CHARS characters: whole passages while they fit; a passage that does not fit is cut at the
last whitespace before the limit and the passages after it are dropped.
Write-back (Eq. 13, no evidence or old_fact check): KEEP -> the triple stays; DELETE -> removed; FIX / REWRITE -> replaced
by the output triple. A name equal to an existing entity name maps to that node (several nodes with the name: the first
in node order), else a new node (key sha256(name + "_entity"), file_id = the judged triple's source passage, new_node_sources).
The legacy DiGraph holds one relation per (head, tail): an output triple whose pair is held by a kept triple, or by an
earlier output (edge_list order), is dropped (counted). Rebuild: new / changed edges get the precompute's edge vectors
(export.reencode_edges' encoding), new nodes DeepRefine's node vectors; the export is checked by action_v2.check_alignment.
A reply that cannot be parsed leaves the triple unchanged (counted). Failed calls are rerun up to 3 rounds; still failed:
the triple unchanged (counted); a 401 / 402 / 403 stops the run without a completion mark.
Output: runs/graphrefine/<dataset>/..., reports/graphrefine/pilot.md. Numbers only.
"""
from __future__ import annotations

import ast
import json
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from qcover import config

REPO = config.REPO
sys.path.insert(0, str(REPO / "experiments"))

OUT = REPO / "runs" / "graphrefine"
REP = config.reports_dir() / "graphrefine"
DATASETS = ("2wiki", "hotpotqa")
TITLE = {"2wiki": "2wiki", "hotpotqa": "HotpotQA"}
SEED = config.seed()
PILOT_N = 200
DOC_CHARS = 8000
MAX_TOKENS = 512
WORKERS = 16                 # the pilot's concurrency
FULL_WORKERS, FULL_LOW = 16, None     # confirmed: 16 in flight, fixed (429s and timeouts are counted)
TIMEOUT_DOWN = 10            # timeouts among the last 200 transport requests that lower the concurrency
MAX_RERUN = 3
LIMIT_USD = 20.0
OPS = ("KEEP", "DELETE", "FIX", "REWRITE")
GRAPHJUDGE_COMMIT = "0ae5913d49d8b530c254cbc0cefa71a57d107bb5"

PROMPT = """Given a source document and a candidate triple extracted from it, decide how to refine the triple based only on the document.

Choose exactly one operation: KEEP, DELETE, FIX, or REWRITE.
- KEEP: The triple is supported by the document and its representation is appropriate; keep it unchanged.
- DELETE: The triple is not supported by the document or is factually wrong; remove it.
- FIX: The document supports a similar fact, but the candidate triple's meaning is incorrect (e.g., wrong entity or relation); correct it to match the document.
- REWRITE: The fact is supported, but the triple's representation is ambiguous, imprecise, or verbose; rewrite it to a clearer and more consistent form without changing the meaning.

Return ONLY one item in the exact format:
['OPERATION', ['ENTITY 1', 'RELATIONSHIP', 'ENTITY 2']]
If OPERATION is DELETE, return:
['DELETE', ['NULL', 'NULL', 'NULL']]

Do not output any additional text. Do not explain your decision.

document: $TEXT$
triple: $TRIPLE$
output:"""


def _jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


# ---------------------------------------------------------------- inputs
def kg_inputs(ds):
    """The refinable triples of the original KG: [(edge_list index, head key, relation, tail key, head name, tail name)],
    their source text ids, the corpus, and the data dict."""
    from qcover.io import data as qdata
    from qcover.refine.passages import TripleSources
    data = qdata.load_retrieval_data(ds)
    kg = data["KG"]
    ts = TripleSources(data, dataset=ds)
    rows, self_loops = [], 0
    for i, (u, v) in enumerate(data["edge_list"]):
        if u == v:
            self_loops += 1
            continue
        rows.append((i, u, str(kg.edges[u, v].get("relation", "")), v, str(kg.nodes[u].get("id", u)), str(kg.nodes[v].get("id", v))))
    return dict(data=data, rows=rows, sources=ts.sources, self_loops=self_loops)


def document(text, order, tids):
    """-> (document, n passages, n used, truncated)."""
    tids = sorted(dict.fromkeys(tids), key=order.__getitem__)
    parts, used, cut = [], 0, False
    for t in tids:
        p = text[t]
        cur = sum(len(x) for x in parts) + 2 * len(parts)
        room = DOC_CHARS - cur - (2 if parts else 0)
        if len(p) <= room:
            parts.append(p)
            used += 1
            continue
        if room > 0:
            c = p[:room]
            k = c.rfind(" ")
            parts.append(c[:k] if k > 0 else c)
            used += 1
        cut = True
        break
    return "\n\n".join(parts), len(tids), used, cut


def fmt_triple(h, r, t):
    return str([h, r, t])


def prompt_of(doc, triple):
    return re.sub(r"\$(TEXT|TRIPLE)\$", lambda m: doc if m.group(1) == "TEXT" else triple, PROMPT)


def parse(text):
    """-> (status, parsed, error): ok (the reply is exactly the literal), ok_lenient (the literal found inside the reply),
    or fail; parsed = dict(op, triple)."""
    def check(v):
        if not (isinstance(v, (list, tuple)) and len(v) == 2 and isinstance(v[0], str)):
            return None
        op = v[0].strip().upper()
        tr = v[1]
        if op not in OPS or not (isinstance(tr, (list, tuple)) and len(tr) == 3 and all(isinstance(x, str) for x in tr)):
            return None
        return dict(op=op, triple=[x for x in tr])
    s = (text or "").strip()
    try:
        got = check(ast.literal_eval(s))
        if got:
            return "ok", got, None
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        pass
    for m in re.finditer(r"\[\s*['\"](?:KEEP|DELETE|FIX|REWRITE)['\"]", s, re.I):
        depth = 0
        for j in range(m.start(), len(s)):
            depth += {"[": 1, "]": -1}.get(s[j], 0)
            if depth == 0:
                try:
                    got = check(ast.literal_eval(s[m.start():j + 1]))
                except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                    got = None
                if got:
                    return "ok_lenient", got, None
                break
    # the prompt's format with unescaped quotes inside a name (e.g. 'Declan O'Brien'): split at the separators
    m = re.match(r"^\[\s*['\"](KEEP|DELETE|FIX|REWRITE)['\"]\s*,\s*\[\s*['\"](.*)['\"]\s*\]\s*\]$", s, re.S | re.I)
    if m:
        parts = re.split(r"['\"]\s*,\s*['\"]", m.group(2))
        if len(parts) == 3:
            return "ok_split", dict(op=m.group(1).upper(), triple=parts), None
    return "fail", None, "no [OPERATION, [e1, r, e2]] literal"


# ---------------------------------------------------------------- calls
class TransportStats:
    """Counts every transport request and its failures (qcover.generate.llm.classify), with a rolling window."""

    def __init__(self, window=200):
        self.lock = threading.Lock()
        self.counts = Counter()
        self.recent = []
        self.window = window

    def wrap(self, inner):
        from qcover.generate.llm import classify

        def send(body):
            try:
                out = inner(body)
            except Exception as exc:  # noqa: BLE001
                self.note(classify(exc)[0])
                raise
            self.note("ok")
            return out
        return send

    def note(self, status):
        with self.lock:
            self.counts["requests"] += 1
            self.counts[status] += 1
            self.recent = (self.recent + [status])[-self.window:]

    def window_timeouts(self):
        with self.lock:
            return sum(1 for s in self.recent if s == "timeout")


def client(out_dir, stats=None):
    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient
    from qcover.refine.llm import openai_transport, refine_endpoint
    model, base_url, api_key, extra = refine_endpoint("QCOVER_REFINE")
    out_dir.mkdir(parents=True, exist_ok=True)
    att = open(out_dir / "llm_attempts.jsonl", "a", encoding="utf-8")
    tr = None if config.env("QCOVER_OFFLINE") else openai_transport(base_url, api_key)
    if tr is not None and stats is not None:
        tr = stats.wrap(tr)
    return LLMClient(tr, CallCache(), att), model, extra, att


class Gate:
    """At most `n` calls in flight; `n` can be lowered while running."""

    def __init__(self, n):
        self.n, self.active, self.peak = n, 0, 0
        self.cv = threading.Condition()

    def __enter__(self):
        with self.cv:
            while self.active >= self.n:
                self.cv.wait()
            self.active += 1
            self.peak = max(self.peak, self.active)

    def __exit__(self, *_a):
        with self.cv:
            self.active -= 1
            self.cv.notify_all()

    def lower(self, n):
        with self.cv:
            self.n = min(self.n, n)
            self.cv.notify_all()


def price():
    return float(config.env("QCOVER_REFINE_PRICE_IN_PER_MTOK", "0")), float(config.env("QCOVER_REFINE_PRICE_OUT_PER_MTOK", "0"))


def attempts_cost(paths):
    from qcover.refine.rag_eval import attempt_totals
    pin, pout = price()
    tot = dict(calls=0, cached=0, prompt_tokens=0, completion_tokens=0)
    for p in paths:
        if Path(p).exists():
            a = attempt_totals(p)
            for k in tot:
                tot[k] += a[k]
    return tot, (tot["prompt_tokens"] * pin + tot["completion_tokens"] * pout) / 1e6


AUTH = re.compile(r"Error code: 40[123]")                   # as refine_guard.AUTH_ERR
ILLEGAL_XML = re.compile("[\x00-\x08\x0B\x0C\x0E-\x1F\uD800-\uDFFF￾￿]")   # DeepRefine's _safe_sanitize


def sanitize(s):
    return ILLEGAL_XML.sub("", str(s))


def run_calls(items, out_dir, limit_usd, workers=WORKERS, low=None, cost_paths=None):
    """items: [dict(key, prompt, ...)] -> ({key: result}, wall seconds, run stats); results also appended to
    out_dir/calls.jsonl (one line per item, the last line of a key wins). One triple per call; up to `workers` calls in
    flight; with `low`, the first 429 or TIMEOUT_DOWN timeouts among the last 200 transport requests lower it to `low`
    for the rest of the run (recorded). Reruns failed calls up to MAX_RERUN rounds. Raises SystemExit on 401 / 402 / 403
    or when the attempts cost (cost_paths, default this run's) exceeds limit_usd."""
    tstats = TransportStats()
    gate = Gate(workers)
    cost_paths = sorted(set(map(Path, cost_paths or [])) | {out_dir / "llm_attempts.jsonl"})   # always this run's own
    events = []
    llm, model, extra, att = client(out_dir, tstats)
    from qcover.generate.llm import chat_request
    done = {}
    p = out_dir / "calls.jsonl"
    if p.exists():
        for r in _jsonl(p):
            done[r["key"]] = r
    lock = threading.Lock()
    stop = {"why": None}
    fh = open(p, "a", encoding="utf-8")

    def one(it):
        if stop["why"]:
            return None
        body = chat_request(model, [{"role": "user", "content": it["prompt"]}], 0, MAX_TOKENS, extra_body=extra)
        with gate:
            if stop["why"]:
                return None
            r = llm.complete(body, meta=dict(run="graphrefine", key=it["key"]), parse=parse)
        if low and gate.n > low:
            why = None
            if tstats.counts["rate_limited"]:
                why = "429 (rate limited)"
            elif tstats.window_timeouts() >= TIMEOUT_DOWN:
                why = "%d timeouts among the last %d transport requests" % (tstats.window_timeouts(), tstats.window)
            if why:
                gate.lower(low)
                events.append(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), from_=workers, to=low, why=why,
                                   done=len(done), requests=tstats.counts["requests"]))
        rec = dict(key=it["key"], status=r["status"], raw=r.get("text"), usage=r.get("usage"), cached=r.get("cached"),
                   finish_reason=r.get("finish_reason"), thinking=r.get("thinking"), parse_status=r.get("parse_status"),
                   parsed=r.get("parsed"), error=r.get("error"))
        if r["status"] != "ok" and AUTH.search(str(r.get("error") or "")):
            stop["why"] = "auth error: %s" % str(r["error"])[:200]
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            done[it["key"]] = rec
        return rec
    t0 = time.time()
    rounds = []
    for rnd in range(MAX_RERUN + 1):
        todo = [it for it in items if done.get(it["key"], {}).get("status") != "ok"]
        if not todo:
            break
        rounds.append(dict(round=rnd, calls=len(todo)))
        with ThreadPoolExecutor(workers) as ex:
            for k, _r in enumerate(ex.map(one, todo)):
                if k % 500 == 499:
                    _t, usd = attempts_cost(cost_paths)
                    if usd > limit_usd:
                        stop["why"] = "spending guard: $%.4f over $%.2f" % (usd, limit_usd)
                    print("%s %d / %d calls (round %d), in flight <= %d, spent $%.4f" % (time.strftime("%H:%M:%S"), k + 1, len(todo), rnd,
                                                                                          gate.n, usd), flush=True)
                if stop["why"]:
                    break
        if stop["why"]:
            fh.close()
            att.close()
            raise SystemExit(stop["why"])
    fh.close()
    att.close()
    stats = dict(workers_start=workers, workers_end=gate.n, peak_in_flight=gate.peak, events=events, rounds=rounds,
                 transport=dict(tstats.counts))
    return done, time.time() - t0, stats


# ---------------------------------------------------------------- write-back (Eq. 11-13)
def assemble(inp, decisions):
    """decisions {edge_list index: dict(op, triple) or None (unchanged)} -> the refined KG's triples in edge_list order and
    counts. Eq. 13: KEEP {tau}; DELETE {}; FIX / REWRITE {tau_hat}."""
    data = inp["data"]
    kg = data["KG"]
    first = {}
    for n in data["node_list"]:
        nm = str(kg.nodes[n].get("id", n))
        first.setdefault(nm, n)
    names = Counter(str(kg.nodes[n].get("id", n)) for n in data["node_list"])
    import hashlib
    out, held, c = [], set(), Counter()
    new_nodes = {}

    def key_of(name):
        if name in first:
            c["name_existing"] += 1
            c["name_ambiguous"] += names[name] > 1
            return first[name], False
        k = hashlib.sha256((name + "_entity").encode("utf-8")).hexdigest()
        new_nodes.setdefault(k, name)
        return k, True
    rows = {r[0]: r for r in inp["rows"]}
    # pass 1: kept triples (self-loops and KEEP / unparsed / failed) hold their pairs
    plan = []
    for i, (u, v) in enumerate(data["edge_list"]):
        rel = str(kg.edges[u, v].get("relation", ""))
        d = decisions.get(i) if i in rows else None
        op = d["op"] if d else None
        if i not in rows:
            plan.append((i, "self_loop", (u, rel, v)))
            c["self_loop_kept"] += 1
        elif op is None:
            plan.append((i, "unchanged", (u, rel, v)))
            c["unchanged_no_decision"] += 1
        elif op == "KEEP":
            plan.append((i, "KEEP", (u, rel, v)))
        elif op == "DELETE":
            plan.append((i, "DELETE", None))
        else:
            plan.append((i, op, tuple(d["triple"])))
    for i, op, t in plan:
        if op in ("self_loop", "unchanged", "KEEP"):
            held.add((t[0], t[2]))
            out.append((i, op, t[0], t[1], t[2]))
    # pass 2: FIX / REWRITE outputs, edge_list order
    repl = {}
    for i, op, t in plan:
        if op in ("FIX", "REWRITE"):
            h, r, tl = (sanitize(x) for x in t)
            (a, na), (b, nb) = key_of(h), key_of(tl)
            if (a, b) in held:
                c["dropped_pair_held"] += 1
                continue
            held.add((a, b))
            repl[i] = (i, op, a, r, b)
            c["self_loop_output"] += a == b
    kept = {x[0]: x for x in out}
    final = []
    for i, _op, _t in plan:
        if i in kept:
            final.append(kept[i])
        elif i in repl:
            final.append(repl[i])
    used = {x[2] for x in final} | {x[4] for x in final}
    c["new_nodes"] = sum(1 for k in new_nodes if k in used)
    return final, {k: v for k, v in new_nodes.items() if k in used}, c


def new_node_sources(inp, final, new_nodes):
    """{new node: file_id}: a source passage of the first output triple that creates it (several sources: the one that names
    the entity, node_source.context_source); a triple without a source record: the other end's file_id, as DeepRefine's
    insert_edge (None when there is none)."""
    from qcover.refine.node_source import context_source
    data = inp["data"]
    kg, text = data["KG"], data["text_dict"]
    order = {k: i for i, k in enumerate(text)}
    name = lambda n: new_nodes[n] if n in new_nodes else str(kg.nodes[n].get("id", n))  # noqa: E731 -- a name can be ""
    out, other = {}, {}
    for i, _op, a, r, b in final:
        for x, y in ((a, b), (b, a)):
            if x not in new_nodes:
                continue
            if y not in new_nodes:
                other.setdefault(x, kg.nodes[y].get("file_id"))          # the first edge with an original end
            if x not in out:
                ids = sorted(dict.fromkeys(inp["sources"][i]), key=order.__getitem__)
                out[x] = context_source(new_nodes[x], r, name(y), ids, text)[0] if ids else None
    return {n: out.get(n) or other.get(n) for n in new_nodes}


def write_back(ds, inp, decisions, out_dir, encoder=None):
    """Build the refined KG, export it (contiguous ids) and check alignment -> dict."""
    import action_v2 as A
    from qcover.io import datasets
    from qcover.refine import export as EX
    from qcover.refine.node_source import split_ids
    from qcover.retrievers.encoders import cached_sentence_encoder
    enc = encoder or cached_sentence_encoder()
    data = inp["data"]
    kg0 = data["KG"]
    final, new_nodes, c = assemble(inp, decisions)
    kg = kg0.copy()
    rel_edges = [(u, v) for u, v in data["edge_list"]]
    kg.remove_edges_from(rel_edges)
    tmpl = None
    for u, v, a in kg0.edges(data=True):
        if a.get("type") != "Relation":
            tmpl = dict(a)
            break
    fid = new_node_sources(inp, final, new_nodes)
    for k, name in new_nodes.items():
        kg.add_node(k, id=name, type="entity", file_id=fid[k])
        for t in split_ids(fid[k]):
            if t in kg0.nodes and tmpl is not None:
                kg.add_edge(k, t, **tmpl)
    for _i, _op, a, r, b in final:
        kg.add_edge(a, b, relation=r, type="Relation")
    pos0 = {e: i for i, e in enumerate(data["edge_list"])}
    edge_list, edge_rows, changed = [], [], []
    for _i, _op, a, r, b in final:
        j = pos0.get((a, b))
        same = j is not None and str(kg0.edges[a, b].get("relation", "")) == r
        edge_list.append((a, b))
        edge_rows.append(data["edge_embeddings"][j] if same else None)
        if not same:
            changed.append(len(edge_list) - 1)
    texts = ["%s %s %s" % (kg.nodes[edge_list[i][0]]["id"], kg.edges[edge_list[i]]["relation"], kg.nodes[edge_list[i][1]]["id"]) for i in changed]
    for at in range(0, len(changed), 256):
        vecs = np.asarray(enc.encode(texts[at:at + 256], normalize_embeddings=False))
        for i, vv in zip(changed[at:at + 256], vecs):
            edge_rows[i] = vv
    node_list = list(data["node_list"]) + list(new_nodes)
    node_rows = list(data["node_embeddings"])
    if new_nodes:
        nv = np.asarray(enc.encode(list(new_nodes.values()), query_type="node"))
        node_rows += [r for r in nv.reshape(len(new_nodes), -1)]
    nd = dict(data, edge_list=edge_list, edge_embeddings=edge_rows, node_list=node_list, node_embeddings=node_rows)
    s = datasets.spec(ds)
    info = dict(method="graphrefine", graphjudge_commit=GRAPHJUDGE_COMMIT, triples=len(final), new_nodes=len(new_nodes),
                changed_edges=len(changed), counts=dict(c), kg_name=s["kg_name"], encoder_model=s["encoder_model"],
                ids="contiguous: faiss id = list position")
    EX._write(nd, kg, out_dir, s["kg_name"], s["encoder_model"], info)
    d = EX.load_export(out_dir, kg_name=s["kg_name"], encoder_model=s["encoder_model"])
    al = A.check_alignment(d, data, enc)
    al["validate"] = EX.validate(d)
    al["ok"] = al["ok"] and not al["validate"]
    return dict(info, alignment=al)


# ---------------------------------------------------------------- pilot
def pilot_ds(ds):
    import action_v2  # noqa: F401  (imported early: it reads DQ_SETTING at import)
    od = OUT / ds / "pilot"
    if (od / "done.json").exists():
        return json.loads((od / "done.json").read_text(encoding="utf-8"))
    inp = kg_inputs(ds)
    data = inp["data"]
    text = data["text_dict"]
    order = {k: i for i, k in enumerate(text)}
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(inp["rows"]), PILOT_N, replace=False).tolist())
    items = []
    for j in pick:
        i, u, r, v, hn, tn = inp["rows"][j]
        doc, n_src, n_used, cut = document(text, order, inp["sources"][i])
        tr = fmt_triple(hn, r, tn)
        items.append(dict(key="e%d" % i, edge=i, triple=[hn, r, tn], sources=list(inp["sources"][i]), n_src=n_src, n_used=n_used,
                          truncated=cut, doc_chars=len(doc), doc=doc, prompt=prompt_of(doc, tr)))
    od.mkdir(parents=True, exist_ok=True)
    with open(od / "items.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({k: v for k, v in it.items() if k != "prompt"}, ensure_ascii=False) + "\n")
    res, wall, _st = run_calls(items, od, LIMIT_USD)
    # doc length over every refinable triple (for the full-run estimate)
    lens, cuts, nsrc = [], 0, Counter()
    for i, *_x in inp["rows"]:
        doc, n_src, _u, cut = document(text, order, inp["sources"][i])
        lens.append(len(doc))
        cuts += cut
        nsrc[min(n_src, 5)] += 1
    dec = {it["edge"]: (parse(res[it["key"]]["raw"])[1] if res[it["key"]]["status"] == "ok" else None) for it in items}
    wb = write_back(ds, inp, dec, od / "export_fixed")
    summ = dict(ds=ds, n=len(items), wall_s=round(wall, 1), refinable=len(inp["rows"]), self_loops=inp["self_loops"],
                edge_list=len(data["edge_list"]), doc_chars_all=dict(mean=float(np.mean(lens)), median=float(np.median(lens)),
                                                                     p90=float(np.percentile(lens, 90)), max=int(max(lens)), truncated=cuts),
                n_sources_all={str(k): v for k, v in sorted(nsrc.items())}, write_back=wb)
    (od / "done.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    return summ


def all_attempts():
    return sorted(OUT.rglob("*attempts*.jsonl"))


def full_ds(ds):
    """Every refinable triple, judged on the original KG (one call per triple, FULL_WORKERS in flight), then one
    write-back by Eq. 11-13, the export and its alignment check."""
    import action_v2  # noqa: F401  (imported early: it reads DQ_SETTING at import)
    od = OUT / ds / "full"
    if (od / "done.json").exists():
        return json.loads((od / "done.json").read_text(encoding="utf-8"))
    inp = kg_inputs(ds)
    data = inp["data"]
    text = data["text_dict"]
    order = {k: i for i, k in enumerate(text)}
    items = []
    od.mkdir(parents=True, exist_ok=True)
    with open(od / "items.jsonl", "w", encoding="utf-8") as f:
        for i, u, r, v, hn, tn in inp["rows"]:
            doc, n_src, n_used, cut = document(text, order, inp["sources"][i])
            it = dict(key="e%d" % i, edge=i, triple=[hn, r, tn], sources=list(inp["sources"][i]), n_src=n_src, n_used=n_used,
                      truncated=cut, doc_chars=len(doc))
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
            items.append(dict(it, prompt=prompt_of(doc, fmt_triple(hn, r, tn))))
    print("%s %s: %d calls" % (time.strftime("%H:%M:%S"), ds, len(items)), flush=True)
    res, wall, st = run_calls(items, od, LIMIT_USD, workers=FULL_WORKERS, low=FULL_LOW, cost_paths=all_attempts())
    del items
    dec = {}
    for i, *_x in inp["rows"]:
        r = res.get("e%d" % i)
        dec[i] = parse(r["raw"])[1] if r and r["status"] == "ok" else None
    t1 = time.time()
    wb = write_back(ds, inp, dec, od / "export_fixed")
    if not wb["alignment"]["ok"]:
        raise SystemExit("alignment check failed for %s: %s" % (ds, wb["alignment"]))
    summ = dict(ds=ds, n=len(inp["rows"]), self_loops=inp["self_loops"], edge_list=len(data["edge_list"]), wall_s=round(wall, 1),
                rebuild_s=round(time.time() - t1, 1), calls=st, write_back=wb)
    (od / "done.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    return summ


# ---------------------------------------------------------------- money, stops, log
def log(msg):
    OUT.mkdir(parents=True, exist_ok=True)
    line = "%s %s" % (time.strftime("%F %T"), msg)
    print(line, flush=True)
    with open(OUT / "run.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def price_of(path):
    """Price of an attempts file under OUT: the refine calls (QCOVER_REFINE), the edit judge and equiv-v1 (QCOVER_JUDGE),
    the reader (evaluations, reader correction)."""
    import refine_downstream_paper_eval as PE
    import text_grounded_generate as TG
    p = Path(path)
    if p.name == "llm_attempts.jsonl":
        return price()
    if "edit_judge" in p.parts or any("equiv" in x for x in p.parts):
        return TG._price("QCOVER_JUDGE")
    return TG._price(PE.READER_ENV)


def spent_parts():
    from qcover.refine.rag_eval import attempt_totals
    out = []
    for p in sorted(OUT.rglob("*attempts.jsonl")):
        if p.name == "embed_attempts.jsonl":
            continue
        a, b = price_of(p)
        t = attempt_totals(p)
        out.append((p, t, (t["prompt_tokens"] * a + t["completion_tokens"] * b) / 1e6))
    return out


def spent_total():
    return sum(x[2] for x in spent_parts())


def log_paths():
    return [p for p in OUT.rglob("*attempts.jsonl")] + list(OUT.rglob("stdout.log"))


def watch(p, what, mark):
    import refine_guard as RG
    t_guard = 0.0
    while p.poll() is None:
        time.sleep(5)
        why = None
        err = RG.new_auth_error(log_paths(), mark)
        if err:
            why = "a call got %s" % err
        elif time.time() - t_guard > 30:
            t_guard = time.time()
            s = spent_total()
            (OUT / "spent.txt").write_text("%.4f\n" % s, encoding="utf-8")
            why = "spent $%.4f > $%.2f" % (s, LIMIT_USD) if s > LIMIT_USD else None
        if why:
            p.terminate()
            (OUT / "STOPPED").write_text("%s in %s\n" % (why, what), encoding="utf-8")
            raise SystemExit("stopped: %s in %s" % (why, what))
    err = RG.new_auth_error(log_paths(), mark)
    if err:
        (OUT / "STOPPED").write_text("a call got %s in %s\n" % (err, what), encoding="utf-8")
        raise SystemExit("stopped: a call got %s in %s" % (err, what))
    if p.returncode:
        raise SystemExit("%s failed (rc %d)" % (what, p.returncode))


# ---------------------------------------------------------------- edit precision (stratified by operation)
JUDGE_N = 30
JUDGE_VERSION = {"DELETE": "edit-v1-nq-del", "FIX": "edit-v1-nq", "REWRITE": "edit-v1-nq"}


def applied(ds):
    """The full run's decisions and the edge_list indices whose FIX / REWRITE output went into the KG (Eq. 13 after
    the pair rule) -> (inp, decisions, {edge: op} of the applied changes)."""
    inp = kg_inputs(ds)
    od = OUT / ds / "full"
    res = {}
    for r in _jsonl(od / "calls.jsonl"):
        res[r["key"]] = r
    dec = {}
    for i, *_x in inp["rows"]:
        r = res.get("e%d" % i)
        dec[i] = parse(r["raw"])[1] if r and r["status"] == "ok" else None
    final, _new, _c = assemble(inp, dec)
    written = {x[0] for x in final if x[1] in ("FIX", "REWRITE")}
    ch = {}
    for i, d in dec.items():
        if d and (d["op"] == "DELETE" or (d["op"] in ("FIX", "REWRITE") and i in written)):
            ch[i] = d["op"]
    return inp, dec, ch


def judge_ds(ds):
    """edit-v1-nq on JUDGE_N random applied changes per operation (seed 2026): DELETE -- is the original triple not
    supported by / wrong according to its source passages (edit-v1-nq-del); FIX / REWRITE -- is the output triple
    supported (edit-v1-nq, "Insert the fact")."""
    import batch_nq as N
    od = OUT / ds / "edit_judge"
    if (od / "edit_judge.jsonl").exists():
        return
    inp, dec, ch = applied(ds)
    text = inp["data"]["text_dict"]
    order = {k: i for i, k in enumerate(text)}
    rows = {r[0]: r for r in inp["rows"]}
    rng = np.random.default_rng(SEED)
    todo = []
    for op in ("DELETE", "FIX", "REWRITE"):
        pool = sorted(i for i, o in ch.items() if o == op)
        pick = sorted(pool[k] for k in rng.choice(len(pool), min(JUDGE_N, len(pool)), replace=False)) if pool else []
        for i in pick:
            _i, _u, r, _v, hn, tn = rows[i]
            tids = sorted(dict.fromkeys(inp["sources"][i]), key=order.__getitem__)
            if op == "DELETE":
                edit = "Delete the fact: (%s, %s, %s)" % (hn, r, tn)
            else:
                edit = "Insert the fact: (%s, %s, %s)" % tuple(dec[i]["triple"])
            todo.append((dict(key="%s|%s|e%d" % (ds, op, i), op=op, edge=i, original=[hn, r, tn], output=dec[i]["triple"], question="",
                              edit=edit, passages=[text[t] for t in tids], pool=len(pool)), JUDGE_VERSION[op]))
    N.stage_judge(ds, out=od, todo=todo)


# ---------------------------------------------------------------- evaluation (main table protocol)
SG2 = "SubgraphRetriever"


def export_dir(ds):
    return OUT / ds / "full" / "export_fixed"


def splits(ds):
    return ("dev", "test") if ds == "2wiki" else ("bench",)


def eval_dir(ds, name):
    return OUT / ds / "eval" / name


def eval_jobs(ds):
    """[(name, out dir, retrievers, command)]: topN 10 (five retrievers), topN 20 (SimpleGraph, ToG), Subgraph at two
    hops (subgraph_2hop.py rag), per split."""
    import batch_nq as N
    import dense_v4 as D
    jobs = []
    for sp in splits(ds):
        for t in (10, 20):
            rts = tuple(D.topn_rts(t))
            d = eval_dir(ds, "%s@%d" % (sp, t))
            jobs.append(("%s@%d" % (sp, t), d, rts, N.job_cmd(ds, sp, t, rts, data=export_dir(ds), out=d)))
        d = eval_dir(ds, "%s@10_2hop" % sp)
        cmd = N.job_cmd(ds, sp, 10, (SG2,), data=export_dir(ds), out=d)
        assert cmd[1:3] == ["-m", "qcover.refine.rag_eval"], cmd[:3]
        jobs.append(("%s@10 Subgraph 2-hop" % sp, d, (SG2,), [sys.executable, str(REPO / "experiments" / "subgraph_2hop.py"), "rag"] + cmd[3:]))
    return jobs


def post_root(ds):
    return OUT / ds / "post"


def eval_ds(ds):
    """Every job, one at a time (48 workers, no backoff); reruns of failed reader calls (at most 3 rounds); then the
    reader correction + equiv-v1 (own post store)."""
    import batch_nq as N
    import ext_eval as X
    import pooled as P
    import refine_guard as RG
    import retrieval_budget as RB
    import os
    import subprocess
    if not (export_dir(ds) / "MANIFEST.json").exists() or not (OUT / ds / "full" / "done.json").exists():
        raise SystemExit("no GraphRefine export for %s" % ds)
    for name, d, rts, cmd in eval_jobs(ds):
        t0 = time.time()
        while True:
            if not N.eval_ok(d):
                d.mkdir(parents=True, exist_ok=True)
                log("eval %s %s" % (ds, name))
                mark = RG.log_sizes(log_paths())
                p = subprocess.Popen(cmd, cwd=REPO, env=X._env(), stdout=open(d / "stdout.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT)
                watch(p, "eval %s %s" % (ds, name), mark)
                if not N.eval_ok(d):
                    raise SystemExit("evaluation %s %s: errors or a 402; see %s" % (ds, name, d))
            if not RB.needs_rerun(d, rts):
                break
            pairs, nq = RB.strip_failed(d, rts)
            log("rerun %s %s round %d: %d failed pairs in %d questions" % (ds, name, len(RB.rerun_state(d)["rounds"]), pairs, nq))
        if time.time() - t0 > 30:
            log("eval %s %s done in %.0f s, spent $%.4f" % (ds, name, time.time() - t0, spent_total()))
    dirs = [d for _n, d, _r, _c in eval_jobs(ds)]
    if not P.done_post(post_root(ds), dirs):
        log("post %s" % ds)
        mark = RG.log_sizes(log_paths())
        p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "post_ds", ds], cwd=REPO, env=dict(os.environ, DQ_SETTING=ds))
        watch(p, "post " + ds, mark)
    log("%s evaluated, spent $%.4f" % (ds, spent_total()))


def post_ds(ds):
    import batch_nq as N
    import pooled as P
    from qcover.refine import guard_eval as GE
    sets = []
    for name, d, rts, _c in eval_jobs(ds):
        t = 20 if "@20" in name else 10
        sets.append((t, rts, P.drop_failed(GE.read_results(d / "results.jsonl"), list(rts))[0]))
    N.stage_post((ds,), root=post_root(ds), sets=sets)


def pre_eval(ds):
    """Stop before any evaluation call when the money so far plus the evaluation estimate would pass the guard."""
    est = EVAL_EST[ds]
    s = spent_total()
    if s + est > LIMIT_USD:
        raise SystemExit("spent $%.4f + evaluation estimate $%.2f > $%.2f" % (s, est, LIMIT_USD))


EVAL_EST = {"2wiki": 1.0, "hotpotqa": 1.5}          # upper estimates of a dataset's evaluation + post (pilot report)


# ---------------------------------------------------------------- statistics (offline)
ROLE = {"2wiki": dict(base="original", q="(Q-dev)", ours="V4-500-cap", gr="GraphRefine"),
        "hotpotqa": dict(base="original", q="(Q-A)", ours="V4-472", gr="GraphRefine")}
SETS = {"2wiki": [("dev 500（seen）", ("dev",)), ("test 500（unseen）", ("test",)), ("合并 1000", ("dev", "test"))],
        "hotpotqa": [("A 472（seen）", "A"), ("B 472（unseen）", "B"), ("合并 944", "all")]}


def stats_ds(ds):
    import batch_nq as N
    import chain_check as C
    import four_retrievers as FR
    import pooled as P
    import subgraph_2hop as S2
    from qcover.refine import guard_eval as GE
    role = ROLE[ds]
    with C.NetGuard() as g:
        cx, get = FR.rows_2wiki() if ds == "2wiki" else FR.rows_hotpot()
        for root in (S2.post_root(ds), post_root(ds)):
            cx.fix.update(N.n1_fixes(root))
            cx.jd.update(N.n1_judged(root))
        right = cx.right(10)
        gr = {}
        for name, d, _r, _c in eval_jobs(ds):
            key = ("2hop" if "2-hop" in name else 20 if "@20" in name else 10, name.split("@")[0])
            gr[key] = cx.corr(GE.read_results(d / "results.jsonl"), "graphrefine %s %s" % (ds, name))
        two = {}
        for kg in (role["base"], role["q"], role["ours"]):
            m = {}
            for sp in S2.SPLITS[ds]:
                m.update(GE.read_results(S2.eval_dir(ds, kg, sp) / "results.jsonl"))
            two[kg] = cx.corr(m, "2hop %s %s" % (ds, kg))
        if ds == "hotpotqa":
            import heldout_hotpot as HP
            sp = HP.split()
            ids_of = {"A": set(sp["A"]), "B": set(sp["B"]), "all": set(sp["A"]) | set(sp["B"])}
        else:
            spl = json.loads((REPO / "runs" / "refine" / "two_level" / "bench_split.json").read_text(encoding="utf-8"))
            ids_of = {("dev",): set(spl["dev"]), ("test",): set(spl["test"]), ("dev", "test"): set(spl["dev"]) | set(spl["test"])}

        def gr_rows(kind, key):
            ids = ids_of[key]
            out = {}
            for (k, _sp), rows in gr.items():
                if k == kind:
                    out.update({q: v for q, v in rows.items() if q in ids})
            return out
        kgs = (role["base"], role["q"], role["ours"], role["gr"])
        pairs = [(role["gr"], role["base"]), (role["ours"], role["gr"]), (role["gr"], role["q"])]
        variants = [("topN 10 四检索器", 10, ["SubgraphRetriever", "TogV3Retriever", "HippoRAGRetriever", "HippoRAG2Retriever"]),
                    ("topN 10 五检索器", 10, list(FR.RT10)), ("topN 20 ToG", 20, ["TogV3Retriever"]),
                    ("topN 20 SimpleGraph + ToG", 20, list(FR.RT20)), ("Subgraph 2 跳", "2hop", [SG2])]
        res = []
        for set_name, key in SETS[ds]:
            for vname, t, rts in variants:
                if t == "2hop":
                    rows = {k: {q: v for q, v in two[k].items() if q in ids_of[key]} for k in kgs[:3]}
                else:
                    rows = get(key, t)
                rows[role["gr"]] = gr_rows(t, key)
                sc = {k: P.scores_dropped(rows[k], rts, right if t != 20 else None)[0] for k in kgs if k in rows}
                f1 = {k: dict(n=len(q), f1=100 * float(np.mean(list(P.pooled(q, "f1").values()))),
                              per=[100 * float(np.mean([q[x][rt]["f1"] for x in q])) for rt in rts]) for k, q in sc.items()}
                cmp = {"%s − %s" % (a, b): FR.stats(sc, a, b, rts) for a, b in pairs if a in sc and b in sc}
                res.append(dict(set=set_name, variant=vname, rts=rts, f1=f1, cmp=cmp))
        missing2 = sum(v for k, v in cx.missing.items() if k.startswith("graphrefine "))
    out = dict(ds=ds, res=res, missing_graphrefine=missing2, net=g.calls)
    (OUT / ds / "stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("%s: %d tables, net %d" % (ds, len(res), g.calls))


# ---------------------------------------------------------------- report
def _cells(c):
    return "%d | %+.2f | [%+.2f, %+.2f] | %.3g | %d / %d" % (c["n"], c["mean"], c["lo"], c["hi"], c["perm"], c["up"], c["down"])


def report():
    import difflib
    import four_retrievers as FR
    L = ["# GraphRefine 基线（prompt 版本，基于 GraphJudge 的逐三元组判断）", "",
         "代码：`experiments/graphrefine.py`；新 prompt 版本 `resources/prompts/edit-v1-nq-del.yaml`；结果在 `runs/graphrefine/`（git 忽略）。只列数字，不作结论。"
         "实现与 200 条试跑见 `reports/graphrefine/pilot.md`。", "",
         "## 设置", "",
         "- 代码来源：GraphJudge（https://github.com/hhy-huang/GraphJudge，commit `%s`，MIT License），克隆在 `third_party/GraphJudge`，未修改、未提交；"
         "沿用其逐三元组判断流程（每个三元组一条 prompt、一次调用，按逐条结果组装），不用 ECTD 与 KASFT。" % GRAPHJUDGE_COMMIT,
         "- 判断器：QCOVER_REFINE（DeepSeek-V4.1-Flash），温度 0，关闭推理（与我们方法的所有调用一致），不微调；GraphJudge 的 API 版本（`chat/run_chatgpt_gj.py`）为 gpt-4o-mini、温度 0.7。",
         "- prompt：GraphRefine 论文 Figure 10 的 refiner prompt，按页面图像转写；图中约 90 字符处的折行视为排版折行，同一句合并为一行（如 \"decide how to refine the triple based only on the document.\" 为一行）；"
         "各项之间的换行与 4 处空行保留，不加字符级空格。$TRIPLE$ = `['头', '关系', '尾']`；$TEXT$ = 该三元组的来源段落（TripleSources），语料中的「标题: 正文」，按语料顺序以空行拼接，上限 %d 字符"
         "（整段放得下就放；放不下的那一段在上限前最后一个空白处截断，其后丢弃；全量中没有截断）。" % DOC_CHARS,
         "- 处理范围：原始 KG 中两端为不同实体的关系边（§3 的 w(E)）；自环不处理、原样保留，与我们方法的处理范围一致（qcover.io.graph 口径 A 去掉自环，区域与 Cov 都只含非自环三元组）。",
         "- 所有判断都基于原始 KG，全部调用完成后按 GraphRefine 公式 11–13 统一写回：KEEP 保留，DELETE 删除，FIX / REWRITE 以输出三元组替换原三元组；不加 old_fact 或证据校验；不采用 GraphJudge「一篇文档三元组全被删时保留原列表」的规则。"
         "输出实体名与已有节点名完全一致则对应到该节点，否则新建节点；一个 (头, 尾) 只有一个关系，输出的 (头, 尾) 已被保留的三元组或更早的输出占用时丢弃。回复无法解析或调用最终失败：该三元组不变。",
         "- 重建：新增或关系改变的边按 precompute 方式编码，新节点按 DeepRefine 的节点编码；导出后对齐校验（action_v2.check_alignment + export.validate）。",
         "- 调用：每次调用只输入一个三元组，并发 %d（固定），调用缓存、失败重跑至多 %d 轮、流式读取（无数据 120 秒 / 总 900 秒）；401 / 402 / 403 立即终止；预算守卫 $%.0f（本实验全部调用）。" % (FULL_WORKERS, MAX_RERUN, LIMIT_USD),
         "- 评测与主表口径一致：2wiki dev 500（seen）/ test 500（unseen），HotpotQA A 472（seen）/ B 472（unseen）；topN 10 五检索器（另列四检索器合并）、topN 20 SimpleGraph + ToG（另列只 ToG）、Subgraph 2 跳；"
         "读者修正 + equiv-v1（topN 20 判对按 EM）；失败的阅读调用重跑至多 3 轮，仍失败的剔除；逐题合并；10000 次配对 bootstrap（种子 2026）95% 区间；置换检验（逐题差随机变号 10000 次，种子 2026，双侧）。"
         "original / (Q) / Ours 的行与 `reports/paper/four_retrievers.md`、`reports/paper/subgraph_2hop.md` 相同。", ""]
    D = {}
    for ds in DATASETS:
        p = OUT / ds / "full" / "done.json"
        D[ds] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    # 1. refine run
    L += ["## 1. refine 运行", "", "| 项 | 2wiki | HotpotQA |", "|---|---|---|"]
    info = {}
    for ds in DATASETS:
        if D[ds] is None:
            continue
        od = OUT / ds / "full"
        res = {}
        for r in _jsonl(od / "calls.jsonl"):
            if r["status"] == "ok":
                r["parse_status"], r["parsed"], _e = parse(r["raw"])
            res[r["key"]] = r
        items = {it["key"]: it for it in _jsonl(od / "items.jsonl")}
        ok = [r for r in res.values() if r["status"] == "ok"]
        ps = Counter(r["parse_status"] for r in ok)
        ops = Counter(r["parsed"]["op"] for r in ok if r["parsed"])
        keep_ch = sum(1 for r in ok if r["parsed"] and r["parsed"]["op"] == "KEEP" and r["parsed"]["triple"] != items[r["key"]]["triple"])
        same = sum(1 for r in ok if r["parsed"] and r["parsed"]["op"] in ("FIX", "REWRITE") and r["parsed"]["triple"] == items[r["key"]]["triple"])
        tot, usd = attempts_cost([od / "llm_attempts.jsonl"])
        fr = Counter(r.get("finish_reason") for r in ok)
        info[ds] = dict(n=len(items), ok=len(ok), failed=len(items) - len(ok), ps=ps, ops=ops, keep_ch=keep_ch, same=same, tot=tot, usd=usd, fr=fr,
                        think=sum(1 for r in ok if r.get("thinking")))

    def row(name, fn):
        L.append("| %s | %s |" % (name, " | ".join(fn(ds) if D[ds] is not None and ds in info else "—" for ds in DATASETS)))
    row("三元组（调用数）/ edge_list / 自环（不处理）", lambda ds: "%d / %d / %d" % (D[ds]["n"], D[ds]["edge_list"], D[ds]["self_loops"]))
    row("调用成功 / 最终失败（三元组不变）", lambda ds: "%d / %d" % (info[ds]["ok"], info[ds]["failed"]))
    row("重跑轮次（每轮调用数）", lambda ds: "；".join("第 %d 轮 %d" % (x["round"], x["calls"]) for x in D[ds]["calls"]["rounds"]))
    row("解析：严格 / 宽松 / 按格式拆分 / 失败（三元组不变）", lambda ds: "%d / %d / %d / %d" % tuple(info[ds]["ps"][k] for k in ("ok", "ok_lenient", "ok_split", "fail")))
    row("finish_reason；含推理的回复", lambda ds: "%s；%d" % ("，".join("%s %d" % kv for kv in info[ds]["fr"].most_common()), info[ds]["think"]))
    row("**KEEP / DELETE / FIX / REWRITE**", lambda ds: " / ".join("%d（%.1f%%）" % (info[ds]["ops"][o], 100.0 * info[ds]["ops"][o] / max(info[ds]["ok"], 1)) for o in OPS))
    row("KEEP 但输出三元组不同（按公式 13 保留原三元组）；FIX / REWRITE 输出与输入相同", lambda ds: "%d；%d" % (info[ds]["keep_ch"], info[ds]["same"]))
    row("写回后关系边（含自环）/ 新建节点 / 改变的边", lambda ds: "%d / %d / %d" % (D[ds]["write_back"]["triples"], D[ds]["write_back"]["new_nodes"], D[ds]["write_back"]["changed_edges"]))
    row("输出 (头, 尾) 已被占用而丢弃；输出为自环；输出实体名对上已有节点（同名多节点）",
        lambda ds: "%d；%d；%d（%d）" % tuple(D[ds]["write_back"]["counts"].get(k, 0) for k in ("dropped_pair_held", "self_loop_output", "name_existing", "name_ambiguous")))
    row("对齐校验", lambda ds: "%s（edge_list %d = 向量行 %d = faiss %d；改动边向量最大绝对差 %.1e）" % (
        "通过" if D[ds]["write_back"]["alignment"]["ok"] else "未通过", D[ds]["write_back"]["alignment"]["edge_list"], D[ds]["write_back"]["alignment"]["rows"],
        D[ds]["write_back"]["alignment"]["faiss"], D[ds]["write_back"]["alignment"]["max_abs_diff"]))
    row("**实际并发**（设定 / 结束时 / 同时在途峰值）", lambda ds: "%d / %d / %d" % (D[ds]["calls"]["workers_start"], D[ds]["calls"]["workers_end"], D[ds]["calls"]["peak_in_flight"]))
    row("**总墙钟**（调用；重建与校验）", lambda ds: "%.0f 秒（%.2f 小时）；%.0f 秒" % (D[ds]["wall_s"], D[ds]["wall_s"] / 3600, D[ds]["rebuild_s"]))
    row("**传输请求 / 限流（429）/ 超时 / 连接错误 / 服务端错误 / 其他 API 错误**", lambda ds: " / ".join(
        "%d" % D[ds]["calls"]["transport"].get(k, 0) for k in ("requests", "rate_limited", "timeout", "connection_error", "server_error", "api_error")))
    row("调用（未命中缓存 / 命中缓存）；输入 / 输出 token；费用", lambda ds: "%d / %d；%d / %d；$%.4f" % (
        info[ds]["tot"]["calls"] - info[ds]["tot"]["cached"], info[ds]["tot"]["cached"], info[ds]["tot"]["prompt_tokens"], info[ds]["tot"]["completion_tokens"], info[ds]["usd"]))
    L.append("")
    # 2. edit precision
    L += ["## 2. 编辑精度（按操作分层抽样，edit-v1-nq）", "",
          "每个数据集对写入 KG 的 DELETE、FIX、REWRITE 各随机抽 %d 条（不足则全取；种子 %d）。DELETE 的判定问题：原三元组是否确实不被来源段落支持或有误"
          "（`Delete the fact: (原三元组)`，edit-v1-nq-del）；FIX / REWRITE：修正后的三元组是否被来源段落支持（`Insert the fact: (输出三元组)`，edit-v1-nq）。来源段落 = 给 refiner 的那些段落。"
          "精度 = correct / 判定数。" % (JUDGE_N, SEED), "",
          "| 数据集 | 操作 | 可抽总数 | 判定数 | correct / incorrect / unknown | 精度 |", "|---|---|---|---|---|---|"]
    for ds in DATASETS:
        p = OUT / ds / "edit_judge" / "edit_judge.jsonl"
        if not p.exists():
            continue
        rows = _jsonl(p)
        for op in ("DELETE", "FIX", "REWRITE"):
            rs = [r for r in rows if r["op"] == op]
            c = Counter(r["verdict"] for r in rs)
            L.append("| %s | %s | %d | %d | %d / %d / %d | %s |" % (TITLE[ds], op, rs[0]["pool"] if rs else 0, len(rs), c["correct"], c["incorrect"], c["unknown"],
                                                                 "%.1f%%" % (100.0 * c["correct"] / len(rs)) if rs else "—"))
    from qcover.generate.prompts import load_prompt
    a, b = load_prompt("edit-v1-nq"), load_prompt("edit-v1-nq-del")
    diff = list(difflib.unified_diff(("system:\n" + a["system"] + "\nuser:\n" + a["user"]).splitlines(),
                                     ("system:\n" + b["system"] + "\nuser:\n" + b["user"]).splitlines(), "edit-v1-nq", "edit-v1-nq-del", lineterm="", n=2))
    L += ["", "edit-v1-nq 对删除的 correct 条件是「a deleted fact is wrong according to the passages, or repeats a fact that is stated better elsewhere」，"
          "段落未提及的删除会判为 unknown，与 DELETE 的判定问题（不被支持或有误）不一致，故另起版本 edit-v1-nq-del，只改这一句（system 与其余文字不变）。prompt diff：", "",
          "```diff"] + diff + ["```", ""]
    # 3. downstream
    L += ["## 3. 下游（读者修正 + equiv-v1）", "",
          "F1 为读者修正后的 F1；逐题合并 = 每题对所列检索器等权平均后对题取均值（只取所列检索器都有结果的题）；单检索器列为同一组题上的单检索器 F1。"
          "Δ 为逐题差的均值（百分点，只取两边都有结果的题）；95% 区间为 bootstrap；p 为置换检验；变好 / 变差 = 逐题差 > 0 / < 0 的题数。", ""]
    for ds in DATASETS:
        p = OUT / ds / "stats.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        role = ROLE[ds]
        L += ["### %s" % TITLE[ds], ""]
        # main-table rows
        by = {(r["set"], r["variant"]): r for r in d["res"]}
        sets = [s for s, _k in SETS[ds]]
        L += ["#### 主表口径的单检索器 F1（seen / unseen；与 `reports/paper/main_table.csv` 同口径：topN 10 四个检索器取四检索器都有结果的题）", "",
              "| retriever | KG | %s |" % " | ".join(sets), "|---|---|%s" % ("---|" * len(sets))]
        for lab, var, j in (("Subgraph", "topN 10 四检索器", 0), ("ToG", "topN 10 四检索器", 1), ("HippoRAG", "topN 10 四检索器", 2), ("HippoRAG2", "topN 10 四检索器", 3),
                            ("ToG (top-20)", "topN 20 ToG", 0), ("Subgraph (2-hop)", "Subgraph 2 跳", 0)):
            for k in (role["base"], role["q"], role["ours"], role["gr"]):
                cells = []
                for s in sets:
                    f = by[(s, var)]["f1"].get(k)
                    cells.append("%.2f（%d）" % (f["per"][j], f["n"]) if f else "—")
                L.append("| %s | %s | %s |" % (lab, k, " | ".join(cells)))
        L += ["", "括号内为题数。", ""]
        for var in ("topN 10 四检索器", "topN 10 五检索器", "topN 20 ToG", "topN 20 SimpleGraph + ToG", "Subgraph 2 跳"):
            rts = by[(sets[0], var)]["rts"]
            L += ["#### %s（%s）" % (var, "、".join(FR.SHORT[r] for r in rts)), "",
                  "| 题集 | KG | 题数 | F1（逐题合并） | %s |" % " | ".join(FR.SHORT[r] for r in rts), "|---|---|---|---|%s" % ("---|" * len(rts))]
            for s in sets:
                for k in (role["base"], role["q"], role["ours"], role["gr"]):
                    f = by[(s, var)]["f1"].get(k)
                    if f:
                        L.append("| %s | %s | %d | %.2f | %s |" % (s, k, f["n"], f["f1"], " | ".join("%.2f" % x for x in f["per"])))
            L += ["", "| 题集 | 比较 | 题数 | ΔF1（百分点） | 95% 区间（bootstrap） | p（置换检验） | 变好 / 变差 | 各检索器 ΔF1 |", "|---|---|---|---|---|---|---|---|"]
            for s in sets:
                for k, c in by[(s, var)]["cmp"].items():
                    L.append("| %s | %s | %s | %s |" % (s, k, _cells(c), " / ".join("%+.2f" % x for x in c["per"])))
            L.append("")
        L += ["GraphRefine 输出中读者修正找不到修正回复的数：%d；统计时的联网连接尝试：%d 次。" % (d["missing_graphrefine"], d["net"]), ""]
    # 4. evaluation runs and money
    L += ["## 4. 评测运行记录", ""]
    for ds in DATASETS:
        for name, dd, _r, _c in (eval_jobs(ds) if (OUT / ds / "eval").exists() else []):
            s = dd / "summary.json"
            if s.exists():
                x = json.loads(s.read_text(encoding="utf-8"))
                L.append("- %s %s：`%s`；阅读调用 %d（命中缓存 %d），失败 %d，截断回复 %d；重跑后仍有失败调用的题 %d。" % (
                    TITLE[ds], name, dd.relative_to(REPO), x.get("reader_calls", 0), x.get("reader_cached", 0), x.get("reader_failed", 0),
                    x.get("reader_truncated", 0), x.get("questions_with_failures", 0)))
    L += ["", "## 5. 费用", "", "| 项 | 调用（未命中缓存 / 命中缓存） | 输入 / 输出 token | 费用 |", "|---|---|---|---|"]
    groups = {}
    for p, t, usd in spent_parts():
        rel = p.relative_to(OUT).parts
        ds = rel[0] if rel[0] in DATASETS else "-"
        kind = ("试跑 refine" if "pilot" in rel else "refine" if p.name == "llm_attempts.jsonl" else "编辑判定" if "edit_judge" in rel
                else "equiv-v1" if any("equiv" in x for x in rel) else "读者修正" if any("reader_fix" in x for x in rel) else "评测")
        g = groups.setdefault((ds, kind), [0, 0, 0, 0, 0.0])
        g[0] += t["calls"] - t["cached"]
        g[1] += t["cached"]
        g[2] += t["prompt_tokens"]
        g[3] += t["completion_tokens"]
        g[4] += usd
    total = 0.0
    for (ds, kind), g in sorted(groups.items()):
        L.append("| %s %s | %d / %d | %d / %d | $%.4f |" % (TITLE.get(ds, ds), kind, g[0], g[1], g[2], g[3], g[4]))
        total += g[4]
    L += ["| **合计** | | | **$%.4f** |" % total, "",
          "向量编码（改动边与新节点）经调用缓存的嵌入端点，不计入上表。运行日志：`runs/graphrefine/run.log`、`runs/graphrefine/chain.log`。", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "graphrefine.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def run_stage(stage, ds):
    import subprocess
    import os
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), stage, ds], cwd=REPO, env=dict(os.environ, DQ_SETTING=ds))
    if r.returncode:
        raise SystemExit("%s %s stopped (rc %d)" % (stage, ds, r.returncode))


def pilot():
    import subprocess
    import os
    for ds in DATASETS:
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "pilot_ds", ds], cwd=REPO, env=dict(os.environ, DQ_SETTING=ds))
        if r.returncode:
            raise SystemExit("pilot %s stopped (rc %d)" % (ds, r.returncode))
    report_pilot()


def report_pilot():
    pin, pout = price()
    L = ["# GraphRefine 基线：实现与 200 条试跑", "",
         "代码：`experiments/graphrefine.py`；结果在 `runs/graphrefine/<数据集>/pilot/`（git 忽略）。只列数字，不作结论。", "",
         "## 实现", "",
         "- 代码来源：GraphJudge（https://github.com/hhy-huang/GraphJudge，commit `%s`，MIT License），克隆在 `third_party/GraphJudge`，未修改、未提交。"
         "`https://github.com/hhyhuang/GraphJudge` 不存在。" % GRAPHJUDGE_COMMIT,
         "- 沿用 GraphJudge 的逐三元组判断流程（`datasets/prepare_KGCom.ipynb` 每个三元组一条 prompt；`graph_judger/lora_infer_batch.py` / `chat/run_chatgpt_gj.py` 每条 prompt 一次调用；"
         "notebook「Filter the generated graphs」按逐条结果组装三元组），改动三处：",
         "  - 判断器：QCOVER_REFINE（DeepSeek-V4.1-Flash），温度 0，关闭推理（端点的 extra_body，与我们方法的所有调用一致），不微调。GraphJudge 原为 LoRA 微调的 Llama-2-7B；其 API 脚本 `run_chatgpt_gj.py` 用 gpt-4o-mini、温度 0.7。",
         "  - prompt：GraphRefine 论文 Figure 10 的 refiner prompt，按页面图像逐字转写；图中约 90 字符处的折行视为排版折行，同一句合并为一行；各项之间的换行与 4 处空行保留；不加字符级空格。作为一条 user 消息发送。"
         "$TRIPLE$ = `['头', '关系', '尾']`（Python 列表字面量，与输出格式一致）；$TEXT$ = 该三元组的来源段落。",
         "  - 输出解析为 KEEP / DELETE / FIX / REWRITE 之一及三元组（prompt 的格式）：回复整体是该字面量 = 严格解析；回复中含该字面量 = 宽松解析；"
         "回复整体是 `['OP', ['…', '…', '…']]` 的形状但名字中的引号未转义（如 `'Declan O'Brien'`）、按 `', '` 分隔恰好得到三段 = 按格式拆分；否则解析失败。",
         "- 不使用 GraphJudge 的 ECTD（实体中心文本去噪）与 KASFT（微调）。",
         "- 三元组：原始 KG 中两端为不同实体的关系边（§3 的 w(E)），自环不处理（保留）。来源段落 = TripleSources（AutoSchemaKG 抽取记录中抽出该三元组的段落），语料中的「标题: 正文」，"
         "按语料（text_dict）顺序以空行拼接，上限 %d 字符：整段放得下就放；放不下的那一段在上限前最后一个空白处截断，其后的段落丢弃。" % DOC_CHARS,
         "- 写回（GraphRefine 公式 11–13，不加 old_fact 校验或证据校验；不采用 GraphJudge notebook「一篇文档三元组全被删时保留原列表」的规则）：KEEP 保留；DELETE 删除；FIX / REWRITE 以输出三元组替换原三元组。"
         "输出实体名与已有节点名完全一致 → 该节点（同名多节点取节点表中第一个），否则新建节点（key = sha256(名字 + \"_entity\")，file_id 取另一端节点的，同 DeepRefine insert_edge）。"
         "legacy DiGraph 一个 (头, 尾) 只有一个关系：输出三元组的 (头, 尾) 已被保留的三元组或更早的输出（edge_list 顺序）占用时丢弃（计数）。",
         "- 重建：新增或关系改变的边按 precompute 方式重新编码（同 export.reencode_edges），新节点按 DeepRefine 的节点编码；导出后用 action_v2.check_alignment 校验（列表、向量行、faiss 条数一致；关系边 = edge_list；改动边的向量 = 编码器对其文本的向量）。",
         "- 回复无法解析：该三元组不变（计数）。调用失败重跑至多 %d 轮，仍失败的不变（计数）；401 / 402 / 403 立即终止，不写完成标记。max_tokens %d，并发 %d。" % (MAX_RERUN, MAX_TOKENS, WORKERS), ""]
    for ds in DATASETS:
        od = OUT / ds / "pilot"
        s = json.loads((od / "done.json").read_text(encoding="utf-8"))
        items = {it["key"]: it for it in _jsonl(od / "items.jsonl")}
        res = {}
        for r in _jsonl(od / "calls.jsonl"):
            if r["status"] == "ok":                       # parsed again with the current parser
                r["parse_status"], r["parsed"], _e = parse(r["raw"])
            res[r["key"]] = r
        st = Counter(r["status"] for r in res.values())
        ps = Counter(r["parse_status"] for r in res.values() if r["status"] == "ok")
        ok = [r for r in res.values() if r["status"] == "ok" and r["parsed"]]
        ops = Counter(r["parsed"]["op"] for r in ok)
        keep_changed = sum(1 for r in ok if r["parsed"]["op"] == "KEEP" and r["parsed"]["triple"] != items[r["key"]]["triple"])
        same_out = Counter(r["parsed"]["op"] for r in ok if r["parsed"]["op"] in ("FIX", "REWRITE") and r["parsed"]["triple"] == items[r["key"]]["triple"])
        del_nonnull = sum(1 for r in ok if r["parsed"]["op"] == "DELETE" and r["parsed"]["triple"] != ["NULL", "NULL", "NULL"])
        trunc = Counter(r["finish_reason"] for r in res.values() if r["status"] == "ok")
        think = sum(1 for r in res.values() if r.get("thinking"))
        tot, usd = attempts_cost([od / "llm_attempts.jsonl"])
        att = [a for a in _jsonl(od / "llm_attempts.jsonl") if a.get("status") == "ok"]
        pt = [a["usage"]["prompt_tokens"] for a in att if a.get("usage")]
        ct = [a["usage"]["completion_tokens"] for a in att if a.get("usage")]
        lat = [a["latency_s"] for a in att if not a.get("cached")]
        n_all = s["refinable"]
        est_usd = n_all * (np.mean(pt) * pin + np.mean(ct) * pout) / 1e6
        est_h = n_all * (np.mean(lat) if lat else 0) / WORKERS / 3600
        docs = [it["doc_chars"] for it in items.values()]
        L += ["## %s" % TITLE[ds], "",
              "原始 KG：edge_list %d 条关系边，其中自环 %d（不处理），可处理三元组 %d（= w(E)）。" % (s["edge_list"], s["self_loops"], n_all), "",
              "| 项 | 数 |", "|---|---|",
              "| 抽样（种子 %d，不放回） | %d |" % (SEED, s["n"]),
              "| 调用：成功 / 失败（重跑 %d 轮后） | %d / %d |" % (MAX_RERUN, st["ok"], len(res) - st["ok"]),
              "| 解析：严格 / 宽松（回复中含字面量）/ 按格式拆分（名字中引号未转义）/ 失败 | %d / %d / %d / %d |" % (ps["ok"], ps["ok_lenient"], ps["ok_split"], ps["fail"]),
              "| **解析失败率**（失败 / 成功调用） | **%.1f%%** |" % (100.0 * ps["fail"] / max(st["ok"], 1)),
              "| finish_reason | %s |" % "，".join("%s %d" % kv for kv in trunc.most_common()),
              "| 含推理的回复 | %d |" % think,
              "| **KEEP / DELETE / FIX / REWRITE** | **%s** |" % " / ".join("%d（%.1f%%）" % (ops[o], 100.0 * ops[o] / max(len(ok), 1)) for o in OPS),
              "| KEEP 但输出三元组与输入不同（按公式 13 仍保留原三元组） | %d |" % keep_changed,
              "| FIX / REWRITE 但输出三元组与输入相同 | %d / %d |" % (same_out["FIX"], same_out["REWRITE"]),
              "| DELETE 但三元组不是 NULL（不影响写回） | %d |" % del_nonnull,
              "| 来源段落数（抽样）：1 / 2 / 3+ | %d / %d / %d |" % (sum(1 for it in items.values() if it["n_src"] == 1), sum(1 for it in items.values() if it["n_src"] == 2),
                                                          sum(1 for it in items.values() if it["n_src"] >= 3)),
              "| 文档字符数（抽样）：中位数 / p90 / 最大；截断 | %.0f / %.0f / %d；%d |" % (np.median(docs), np.percentile(docs, 90), max(docs), sum(it["truncated"] for it in items.values())),
              "| 文档字符数（全部 %d 条）：均值 / 中位数 / p90 / 最大；截断 | %.0f / %.0f / %.0f / %d；%d |" % (n_all, s["doc_chars_all"]["mean"], s["doc_chars_all"]["median"], s["doc_chars_all"]["p90"],
                                                                         s["doc_chars_all"]["max"], s["doc_chars_all"]["truncated"]),
              "| 来源段落数（全部）：%s | |" % "，".join("%s%s：%d" % (k, "+" if k == "5" else "", v) for k, v in s["n_sources_all"].items()),
              "| 试跑调用：未命中缓存 / 命中缓存；输入 / 输出 token；费用 | %d / %d；%d / %d；$%.4f |" % (tot["calls"] - tot["cached"], tot["cached"], tot["prompt_tokens"], tot["completion_tokens"], usd),
              "| 试跑墙钟 | %.0f 秒（并发 %d） |" % (s["wall_s"], WORKERS),
              "| 每次调用 输入 / 输出 token（均值） | %.0f / %.1f |" % (np.mean(pt), np.mean(ct)),
              "| 每次调用延迟（未命中缓存，均值 / 中位数） | %.2f / %.2f 秒 |" % (np.mean(lat) if lat else 0, np.median(lat) if lat else 0),
              "| **全量估算**：%d 次调用的费用 / 耗时（并发 %d） | **$%.2f / %.1f 小时** |" % (n_all, WORKERS, est_usd, est_h), ""]
        wb = s["write_back"]
        al = wb["alignment"]
        c = wb["counts"]
        L += ["写回演练（只把这 %d 条的结果写回原始 KG，其余不变）：三元组 %d，新建节点 %d，改变的边 %d；输出 (头, 尾) 已被占用而丢弃 %d，输出为自环 %d，输出实体名对上已有节点 %d 次（其中同名多节点 %d）；"
              "对齐校验 %s（edge_list %d = 向量行 %d = faiss %d，edge_list = KG 关系边 %s，改动边向量最大绝对差 %.2e%s）。" % (
                  s["n"], wb["triples"], wb["new_nodes"], wb["changed_edges"], c.get("dropped_pair_held", 0), c.get("self_loop_output", 0),
                  c.get("name_existing", 0), c.get("name_ambiguous", 0), "通过" if al["ok"] else "**未通过**", al["edge_list"], al["rows"], al["faiss"],
                  al["list_equals_kg"], al["max_abs_diff"], "；" + "；".join(al["validate"]) if al["validate"] else ""), ""]
        rng = np.random.default_rng(SEED)
        for o in OPS:
            pool = sorted((r for r in ok if r["parsed"]["op"] == o), key=lambda r: items[r["key"]]["edge"])
            if not pool:
                continue
            pick = [pool[k] for k in sorted(rng.choice(len(pool), min(10, len(pool)), replace=False).tolist())]
            L += ["### %s %s 随机 %d 例（种子 %d）" % (TITLE[ds], o, len(pick), SEED), "",
                  "| # | 原三元组 | 来源段落摘要（前 160 字符） | 输出 |", "|---|---|---|---|"]
            for k, r in enumerate(pick, 1):
                it = items[r["key"]]
                esc = lambda x: str(x).replace("|", "\\|").replace("\n", " ")  # noqa: E731
                L.append("| %d | %s | %s%s | `%s` |" % (k, esc(fmt_triple(*it["triple"])), esc(it["doc"][:160]), "…" if len(it["doc"]) > 160 else "",
                                                       esc((r["raw"] or "").strip())))
            L.append("")
        fails = [r for r in res.values() if r["status"] == "ok" and r["parse_status"] == "fail"]
        if fails:
            L += ["解析失败的回复（全部 %d 条，前 200 字符）：" % len(fails), ""]
            for r in fails:
                L.append("- `%s`" % (r["raw"] or "").strip()[:200].replace("`", "'").replace("\n", " "))
            L.append("")
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "pilot.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    if cmd == "pilot":
        pilot()
    elif cmd == "pilot_ds":
        print(json.dumps(pilot_ds(sys.argv[2]), ensure_ascii=False)[:2000])
    elif cmd == "report_pilot":
        report_pilot()
    elif cmd == "full_ds":
        print(json.dumps(full_ds(sys.argv[2]), ensure_ascii=False)[:3000])
    elif cmd == "refine":
        for ds in DATASETS:
            run_stage("full_ds", ds)
    elif cmd in ("judge_ds", "eval_ds", "post_ds", "stats_ds"):
        ds = sys.argv[2]
        import os
        if os.environ.get("DQ_SETTING") != ds:
            raise SystemExit("run with DQ_SETTING=%s" % ds)
        if cmd == "stats_ds":
            os.environ["QCOVER_OFFLINE"] = "1"
        if cmd == "eval_ds":
            pre_eval(ds)
        {"judge_ds": judge_ds, "eval_ds": eval_ds, "post_ds": post_ds, "stats_ds": stats_ds}[cmd](ds)
    elif cmd == "rest":
        for ds in DATASETS:
            run_stage("judge_ds", ds)
        for ds in DATASETS:
            run_stage("eval_ds", ds)
        for ds in DATASETS:
            run_stage("stats_ds", ds)
        report()
    elif cmd == "stats":
        for ds in DATASETS:
            run_stage("stats_ds", ds)
        report()
    elif cmd == "report":
        report()
    else:
        raise SystemExit("usage: graphrefine.py pilot | pilot_ds <ds> | report_pilot")


if __name__ == "__main__":
    main()
