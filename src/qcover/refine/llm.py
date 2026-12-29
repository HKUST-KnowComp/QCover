"""The LLM a DeepRefine instance talks to, through qcover's call cache.

DeepRefine (autorefiner/src/deeprefine.py) only calls
`llm_generator.generate_response(messages, temperature=..., max_new_tokens=...)`
during refine (and `generate_with_context_kg` when if_gen_answer is on, which
qcover leaves off). RefineLLM provides that method on top of
qcover.generate.llm.LLMClient: every call is a chat request whose body (model,
messages, temperature, max_tokens, extra_body) is the cache key, every attempt
is a line of attempts.jsonl, and a failed call raises -- DeepRefine catches the
exception and ends that query before writing anything to the KG, so a failure
never leaves a half-applied refinement.

The model, endpoint, key and extra_body come only from the environment /
.env (QCOVER_REFINE_MODEL, QCOVER_REFINE_BASE_URL, QCOVER_REFINE_API_KEY,
QCOVER_REFINE_EXTRA_BODY), see refine_endpoint().
"""
from __future__ import annotations

import copy
import json
import threading
import time
from collections import Counter

from qcover import config
from qcover.generate.llm import chat_request


class RefineLLMError(RuntimeError):
    """A refine LLM call failed after the client's retries (status in the message)."""


def refine_endpoint(prefix="QCOVER_REFINE"):
    """(model, base_url, api_key, extra_body) from the environment / .env only."""
    model = config.env(prefix + "_MODEL", required=True)
    base_url = config.env(prefix + "_BASE_URL", required=True)
    api_key = config.env(prefix + "_API_KEY", required=True)
    raw = config.env(prefix + "_EXTRA_BODY")
    return model, base_url, api_key, (json.loads(raw) if raw else {})


def http_timeouts():
    """(total seconds, idle seconds or None): QCOVER_HTTP_TIMEOUT (default 120) and QCOVER_HTTP_STREAM_IDLE.
    With an idle time the call streams: no new data for that long ends it, and the whole call ends at the total."""
    idle = config.env("QCOVER_HTTP_STREAM_IDLE")
    return float(config.env("QCOVER_HTTP_TIMEOUT", "120")), (float(idle) if idle else None)


def assemble_stream(chunks):
    """chat.completion.chunk dicts -> a dict shaped like ChatCompletion.model_dump() (id, model, created,
    choices[0].message content / reasoning_content and finish_reason, usage from the chunk that carries it),
    plus streamed=True. content stays None when no chunk carried any (as a non-streamed reply's would)."""
    rid = model = created = fr = usage = None
    content, reasoning, seen = [], [], False
    for ch in chunks:
        rid, model, created = rid or ch.get("id"), model or ch.get("model"), created or ch.get("created")
        if ch.get("usage"):
            usage = ch["usage"]
        for c in ch.get("choices") or []:
            if c.get("index", 0) != 0:
                continue
            d = c.get("delta") or {}
            if d.get("content") is not None:
                seen = True
                content.append(d["content"])
            r = d.get("reasoning_content") or d.get("reasoning")
            if r:
                reasoning.append(r)
            if c.get("finish_reason"):
                fr = c["finish_reason"]
    msg = dict(role="assistant", content="".join(content) if seen else None)
    if reasoning:
        msg["reasoning_content"] = "".join(reasoning)
    return dict(id=rid, object="chat.completion", created=created, model=model,
                choices=[dict(index=0, message=msg, finish_reason=fr)], usage=usage, streamed=True)


def streamed_call(create, total, idle, clock=time.monotonic):
    """One streamed call: `create()` -> the openai Stream. A timer closes it at `total` seconds from the start
    (-> TimeoutError); a read with no data for `idle` seconds (httpx read timeout) -> TimeoutError; any other
    transport failure while reading -> ConnectionError, so both stay retryable (generate.llm.classify)."""
    import httpx
    t0 = clock()
    stream = create()
    fired = threading.Event()

    def stop():
        fired.set()
        stream.close()
    timer = threading.Timer(max(0.0, total - (clock() - t0)), stop)
    timer.daemon = True
    timer.start()
    try:
        chunks = [c.model_dump() for c in stream]
    except Exception as exc:  # noqa: BLE001 -- mapped to the retryable classes below
        if fired.is_set():
            raise TimeoutError("streamed call over the total timeout of %.0f s" % total) from exc
        if isinstance(exc, httpx.TimeoutException):
            raise TimeoutError("no data for %.0f s" % idle) from exc
        if isinstance(exc, httpx.TransportError):
            raise ConnectionError("%s: %s" % (type(exc).__name__, exc)) from exc
        raise
    finally:
        timer.cancel()
    if fired.is_set():
        raise TimeoutError("streamed call over the total timeout of %.0f s" % total)
    return assemble_stream(chunks)


def openai_transport(base_url, api_key):
    """request body -> response dict, for an explicit endpoint (refuses offline). The body (the cache key) is the
    same whether the call streams or not (http_timeouts)."""
    config.assert_online("openai_transport")
    from openai import OpenAI
    total, idle = http_timeouts()
    if idle:
        import httpx
        timeout = httpx.Timeout(total, read=idle)
    else:
        timeout = total
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)

    def send(body):
        body = dict(body)
        extra = body.pop("extra_body", None)
        if idle:
            return streamed_call(lambda: client.chat.completions.create(
                **body, extra_body=extra, stream=True, stream_options={"include_usage": True}), total, idle)
        return client.chat.completions.create(**body, extra_body=extra).model_dump()

    return send


class RefineLLM:
    """generate_response() for DeepRefine, through an LLMClient.

    `stats` counts calls, attempts served from the cache, failures, token
    usage and the seconds spent waiting for calls since the last
    reset_stats(); `calls` lists every call (wall latency including retries,
    cached, status, attempts, tokens). The runner reads both per query. Both
    are per thread, so one instance can serve DeepRefine's parallel
    propose-only refine (apply_actions=False).

    `sample_idx` (LLMClient.complete) keys the cache: a run with its own
    sample_idx makes its own calls instead of replaying another run's."""

    def __init__(self, client, model, extra_body=None, default_max_new_tokens=None, meta=None,
                 sample_idx=0, clock=time.monotonic):
        self.client = client
        self.model = model
        self.extra_body = dict(extra_body or {})
        self.default_max_new_tokens = int(default_max_new_tokens or
                                          config.default()["refine"]["default_max_new_tokens"])
        self.meta = dict(meta or {})
        self.sample_idx = int(sample_idx)
        self.clock = clock
        self._tls = threading.local()
        self.reset_stats()

    @property
    def stats(self):
        if not hasattr(self._tls, "stats"):
            self.reset_stats()
        return self._tls.stats

    @property
    def calls(self):
        if not hasattr(self._tls, "calls"):
            self.reset_stats()
        return self._tls.calls

    def reset_stats(self, **meta):
        self._tls.stats = Counter()
        self._tls.calls = []
        self._tls.call_meta = dict(self.meta, **meta)

    def generate_response(self, messages, temperature=0.0, max_new_tokens=None, **_ignored):
        msgs = copy.deepcopy(messages)
        body = chat_request(self.model, msgs, temperature,
                            int(max_new_tokens or self.default_max_new_tokens),
                            extra_body=self.extra_body or None)
        stats = self.stats
        stats["calls"] += 1
        t0 = self.clock()
        res = self.client.complete(body, dict(self._tls.call_meta, call=stats["calls"]),
                                   sample_idx=self.sample_idx)
        wait = self.clock() - t0
        stats["wait_s"] += wait
        stats["attempts"] += res.get("n_attempts", 1)
        if res.get("cached"):
            stats["cached"] += 1
        usage = res.get("usage") or {}
        for k, v in usage.items():
            if v and not res.get("cached"):
                stats[k] += int(v)
        if res.get("thinking"):
            stats["thinking"] += 1
        if res.get("finish_reason") == "length":
            stats["truncated"] += 1
        self.calls.append(dict(latency_s=round(wait, 3), cached=bool(res.get("cached")), status=res["status"],
                               attempts=res.get("n_attempts", 1), prompt_tokens=usage.get("prompt_tokens"),
                               completion_tokens=usage.get("completion_tokens"),
                               finish_reason=res.get("finish_reason"), thinking=res.get("thinking")))
        if res["status"] != "ok":
            stats["failed"] += 1
            raise RefineLLMError("%s: %s" % (res["status"], res.get("error")))
        return res["text"]

    def generate_with_context_kg(self, *_a, **_k):
        raise NotImplementedError("qcover runs DeepRefine with if_gen_answer=False")
