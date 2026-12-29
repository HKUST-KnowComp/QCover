"""Content-addressed cache of model calls: every embedding and every LLM call a
run makes is stored with its request, its response and (for embeddings) its
vector, keyed by a hash of the request content. Re-running an experiment
replays from the cache and calls no API; with QCOVER_OFFLINE set, a miss is an
error instead of a call.

    key     sha256 over kind + canonical JSON of the request (sorted keys, no
            whitespace): the model, the full input and every parameter that
            can change the output -- never the endpoint or the API key
    record  {"kind", "key", "request", "response", "created", "meta"}; vectors
            are packed as base64 of their raw bytes (exact, not decimal)
    layout  <root>/<kind>/<key[:2]>/<key>.json, written atomically
    root    QCOVER_CACHE_DIR, default <repo>/runs/cache (git-ignored)

Only successful responses are stored, so a failed call is retried next time.
A request is replayed verbatim: an LLM call at temperature > 0 with the same
request (same seed) returns the same stored reply -- vary the request (e.g. the
seed) to draw a new sample.
"""
from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import json
import os
import threading
from pathlib import Path

import numpy as np

from qcover import config


class MissingRecording(KeyError):
    """Offline (or replay-only) and the request is not in the cache."""


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False)


def request_key(kind: str, request) -> str:
    return hashlib.sha256((kind + "\n" + canonical(request)).encode("utf-8")).hexdigest()


def pack_array(a) -> dict:
    a = np.ascontiguousarray(a)
    return {"dtype": str(a.dtype), "shape": list(a.shape),
            "b64": base64.b64encode(a.tobytes()).decode("ascii")}


def unpack_array(d) -> np.ndarray:
    return np.frombuffer(base64.b64decode(d["b64"]), dtype=d["dtype"]).reshape(d["shape"]).copy()


def default_root() -> Path:
    return Path(config.env("QCOVER_CACHE_DIR") or (config.REPO / "runs" / "cache"))


def offline() -> bool:
    return bool(os.environ.get("QCOVER_OFFLINE"))


class CallCache:
    def __init__(self, root=None):
        self.root = Path(root) if root is not None else default_root()
        self.hits = self.misses = self.writes = self.races = 0

    def path(self, kind, key) -> Path:
        return self.root / kind / key[:2] / (key + ".json")

    def get(self, kind, request):
        """The stored record, or None. A record whose request does not match
        (hash collision or a corrupted file) is an error, not a miss."""
        key = request_key(kind, request)
        p = self.path(kind, key)
        if not p.is_file():
            self.misses += 1
            return None
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("request") != json.loads(canonical(request)) or rec.get("key") != key:
            raise RuntimeError("cache record %s does not match its request" % p)
        self.hits += 1
        return rec

    def put(self, kind, request, response, meta=None) -> dict:
        """Store a record unless one is already there; -> the stored record.

        The first writer wins: two processes (or threads) that miss the same
        request at once both call the API, and the replies of a sampled -- or
        a temperature-0 but nondeterministic -- call can differ; the record is
        linked into place atomically and never replaced, so every caller ends
        up with the one stored reply (fetch returns it)."""
        key = request_key(kind, request)
        rec = {"kind": kind, "key": key, "request": json.loads(canonical(request)),
               "response": response, "meta": meta or {},
               "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
        p = self.path(kind, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp%d.%d" % (os.getpid(), threading.get_ident()))
        tmp.write_text(canonical(rec), encoding="utf-8")
        try:
            os.link(tmp, p)                      # atomic, fails if a record exists
            self.writes += 1
        except FileExistsError:
            self.races += 1
            rec = json.loads(p.read_text(encoding="utf-8"))
        finally:
            tmp.unlink(missing_ok=True)
        return rec

    def fetch(self, kind, request, compute, meta=None):
        """(response, hit). `compute(request)` runs only on a miss, never when
        offline; its result is stored only if it returns without raising."""
        rec = self.get(kind, request)
        if rec is not None:
            return rec["response"], True
        if offline():
            raise MissingRecording("%s call not in the cache and QCOVER_OFFLINE is set (key %s)"
                                   % (kind, request_key(kind, request)[:12]))
        response = compute(request)
        stored = self.put(kind, request, response, meta)
        return stored["response"], False         # another writer's reply if it was first


class CachedEncoder:
    """A sentence encoder that goes through the cache one text at a time.

    Each text is its own request {model, input, query_type, options}; the
    misses of one call are embedded together in one batch (the API embeds
    each input independently). `inner=None` replays only: a miss raises
    MissingRecording.
    """

    KIND = "embedding"

    def __init__(self, inner, model, cache=None, meta=None, sleep=None):
        self.inner, self.model = inner, model
        self.cache = cache if cache is not None else CallCache()
        self.meta = meta or {}
        self.sleep = sleep
        self.retried = []          # transient failures that were retried: (status, error)

    def _embed(self, todo, query_type, kw):
        """inner.encode with the LLM client's retry policy (configs generate:
        transport_attempts, backoff_s) for transient failures (429, timeouts,
        5xx, connection errors); anything else, or the last failure, raises."""
        import time
        from qcover.generate.llm import classify, settings
        s = settings()
        attempts, backoff = int(s["transport_attempts"]), list(s["backoff_s"])
        sleep = self.sleep or time.sleep
        for attempt in range(attempts):
            try:
                return np.asarray(self.inner.encode(todo, query_type=query_type, **kw))
            except Exception as exc:  # noqa: BLE001
                status, retryable = classify(exc)
                if not retryable or attempt + 1 >= attempts:
                    raise
                self.retried.append((status, type(exc).__name__ + ": " + str(exc)[:200]))
                sleep(backoff[min(attempt, len(backoff) - 1)])

    def _request(self, text, query_type, options):
        return {"model": self.model, "input": text, "query_type": query_type,
                "options": options}

    def encode(self, texts, query_type=None, **kw):
        texts = [texts] if isinstance(texts, str) else list(texts)
        options = {k: kw[k] for k in sorted(kw)}
        out, todo = {}, []
        for t in dict.fromkeys(texts):
            rec = self.cache.get(self.KIND, self._request(t, query_type, options))
            if rec is not None:
                out[t] = unpack_array(rec["response"]["vector"])
            else:
                todo.append(t)
        if todo:
            if self.inner is None or offline():
                raise MissingRecording("%d embedding(s) not in the cache (replay only), e.g. %r"
                                       % (len(todo), todo[0]))
            vecs = self._embed(todo, query_type, kw)
            for t, v in zip(todo, vecs):
                rec = self.cache.put(self.KIND, self._request(t, query_type, options),
                                     {"vector": pack_array(np.asarray(v))}, self.meta)
                out[t] = unpack_array(rec["response"]["vector"])      # the stored vector
        return np.stack([out[t] for t in texts])
