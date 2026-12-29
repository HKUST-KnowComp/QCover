"""LLM calls: request body, transport, cache, retries, attempts log.

    chat_request(...)      the chat.completions body. It is also the cache key,
                           so it holds everything that can change the reply and
                           nothing else (no endpoint, no key)
    generation_endpoint()  (model, extra_body) of the generator: configs
                           generate.model / generate.extra_body, or an explicit
                           model -- what goes in the body (not secret)
    live_transport()       OpenAI-compatible client from env / .env only
                           (QCOVER_GEN_BASE_URL, QCOVER_GEN_API_KEY, timeouts);
                           refuses under QCOVER_OFFLINE
    LLMClient.complete()   one logical call: cache hit -> no API; miss -> the
                           transport, retried on transient failures with
                           back-off. EVERY attempt -- success, exception, retry,
                           cache hit, missing recording -- writes one line to
                           attempts.jsonl with its status, error, latency,
                           token usage and response id
    parse_questions(raw)   ok / empty / parse_error, exactly as REAfiner exp4

The body matches what REAfiner exp4 sent through atlas_rag's LLMGenerator and
its client wrapper: model, messages, temperature, max_tokens, and extra_body
{"enable_thinking": false} merged in at the client. It carries no seed when
seed is None. The reply text gets the same post-processing: `reasoning_content`
when content is None, and everything up to the last `</think>` dropped.
qcover calls the API directly instead of through LLMGenerator, which swallows
every exception into the string "[]" and discards token usage.

Parse retries are "draws": attempt k of the same body is cached under
{"body", "draw": k}, so re-asking after an unparseable reply really asks again,
and a replay reproduces every draw. An optional `scope` (the job key, with
generate.cache_scope = "job") is added to the key as well, making identical
requests from different jobs separate calls.

Deliberate repeated sampling of one request needs an explicit `sample_idx`
(> 0 goes into the key as {"sample": i}); without it the cache returns the
same stored reply for every repetition. See docs/caching.md.
"""
from __future__ import annotations

import datetime as _dt
import json
import time

import json_repair

from qcover import config
from qcover.cache import CallCache, MissingRecording, request_key


def settings():
    return config.default()["generate"]


def chat_request(model, messages, temperature, max_tokens, seed=None, extra_body=None):
    body = {"model": model, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens}
    if seed is not None:
        body["seed"] = seed
    if extra_body:
        body["extra_body"] = dict(extra_body)
    return body


def generation_endpoint(model=None, extra_body=None):
    """(model, extra_body) of the generator -- what goes in the request body.

    Defaults: configs generate.model and generate.extra_body. The model is a
    run parameter, not a secret, so it lives in the config (and in every
    generation record), not in .env; QCOVER_GEN_MODEL / QCOVER_GEN_EXTRA_BODY
    are no longer read, and setting them is an error so they cannot be
    silently ignored."""
    stale = [v for v in ("QCOVER_GEN_MODEL", "QCOVER_GEN_EXTRA_BODY") if config.env(v)]
    if stale:
        raise RuntimeError("%s set in the environment / .env: the generation model and "
                           "extra_body are configs/default.yaml generate.model / "
                           "generate.extra_body now -- remove them" % ", ".join(stale))
    s = settings()
    model = model or s["model"]
    extra = dict(s.get("extra_body") or {}) if extra_body is None else dict(extra_body)
    if not model:
        raise ValueError("no generation model: set configs generate.model")
    return model, extra


def live_transport():
    """request body -> response dict (ChatCompletion.model_dump())."""
    config.assert_online("live_transport")
    from openai import OpenAI
    client = OpenAI(base_url=config.env("QCOVER_GEN_BASE_URL", required=True),
                    api_key=config.env("QCOVER_GEN_API_KEY", required=True),
                    timeout=float(config.env("QCOVER_HTTP_TIMEOUT", "120")),
                    max_retries=0)                    # retries are ours, and logged

    def send(body):
        body = dict(body)
        extra = body.pop("extra_body", None)
        return client.chat.completions.create(**body, extra_body=extra).model_dump()

    return send


def reply_text(response):
    """The reply text, post-processed like atlas_rag's LLMGenerator."""
    msg = response["choices"][0]["message"]
    content = msg.get("content")
    if content is None:
        content = msg.get("reasoning_content")
    content = "" if content is None else str(content)
    if "</think>" in content:
        content = content.split("</think>")[-1].strip()
    return content


def parse_questions(raw):
    """-> (status, questions, error); status ok / empty / parse_error."""
    if raw is None or not str(raw).strip():
        return "empty", None, None
    err = None
    try:
        parsed = json_repair.loads(raw)
    except Exception as exc:  # noqa: BLE001
        parsed, err = None, type(exc).__name__ + ": " + str(exc)
    qs = parsed.get("questions") if isinstance(parsed, dict) else None
    if isinstance(qs, list) and qs:
        return "ok", qs, None
    return "parse_error", None, err or "no non-empty 'questions' list in reply"


def classify(exc):
    """(status, retryable) for a transport exception."""
    name = type(exc).__name__
    if name in ("APITimeoutError", "TimeoutError", "ReadTimeout") or isinstance(exc, TimeoutError):
        return "timeout", True
    if name == "RateLimitError":
        return "rate_limited", True
    if name in ("APIConnectionError", "ConnectionError") or isinstance(exc, ConnectionError):
        return "connection_error", True
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status >= 500:
        return "server_error", True
    return "api_error", False


def _usage(response):
    u = (response or {}).get("usage") or {}
    return {k: u.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}


def reply_meta(response):
    """-> dict(finish_reason, thinking, reasoning_tokens): whether the reply
    carries reasoning (message.reasoning_content / reasoning, a <think> block
    in the content, or usage.completion_tokens_details.reasoning_tokens > 0)."""
    ch = ((response or {}).get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    det = ((response or {}).get("usage") or {}).get("completion_tokens_details") or {}
    rt = det.get("reasoning_tokens") or 0
    return dict(finish_reason=ch.get("finish_reason"), reasoning_tokens=rt,
                thinking=bool(str(reasoning).strip()) or "<think>" in str(msg.get("content") or "") or rt > 0)


class LLMClient:
    """One logical call = cache lookup, else transport with retries; every
    attempt is logged. `attempts` is a writable text file (attempts.jsonl) or
    None; `transport` is None for replay-only."""

    KIND = "chat"

    def __init__(self, transport=None, cache=None, attempts=None, sleep=time.sleep,
                 clock=time.monotonic):
        s = settings()
        self.transport = transport
        self.cache = cache if cache is not None else CallCache()
        self.attempts = attempts
        self.max_attempts = int(s["transport_attempts"])
        self.backoff = list(s["backoff_s"])
        self.sleep, self.clock = sleep, clock

    def _log(self, meta, **fields):
        if self.attempts is None:
            return
        line = dict(meta, **fields,
                    time=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"))
        self.attempts.write(json.dumps(line, ensure_ascii=False) + "\n")
        self.attempts.flush()

    def complete(self, body, meta=None, draw=0, parse=None, scope=None, sample_idx=0):
        """-> dict(status, text, usage, error, response_id, cached, n_attempts
        [, parse_status, parsed, parse_error]).

        status: ok, missing_recording, or the last transport failure
        (timeout / rate_limited / connection_error / server_error / api_error).
        `parse(text) -> (parse_status, parsed, error)` runs on a reply and its
        outcome is logged on the same attempts line."""
        key_payload = {"body": body, "draw": draw}
        if scope is not None:
            key_payload["scope"] = scope
        if sample_idx:                     # 0 = the one default sample: keys stay unchanged
            key_payload["sample"] = int(sample_idx)
        meta = dict(meta or {}, draw=draw, sample_idx=int(sample_idx),
                    request_key=request_key(self.KIND, key_payload))
        last = None
        for attempt in range(self.max_attempts):
            t0 = self.clock()
            try:
                if self.transport is None:
                    rec = self.cache.get(self.KIND, key_payload)
                    if rec is None:
                        raise MissingRecording("chat call not in the cache (replay only)")
                    response, hit = rec["response"], True
                else:
                    response, hit = self.cache.fetch(
                        self.KIND, key_payload, lambda p: self.transport(p["body"]),
                        meta={"model": body.get("model")})
            except MissingRecording as exc:
                self._log(meta, transport_attempt=attempt, status="missing_recording",
                          error=str(exc), latency_s=round(self.clock() - t0, 3), cached=False)
                return dict(status="missing_recording", text=None, usage=None, error=str(exc),
                            response_id=None, cached=False, n_attempts=attempt + 1)
            except Exception as exc:  # noqa: BLE001
                status, retryable = classify(exc)
                err = type(exc).__name__ + ": " + str(exc)
                will_retry = retryable and attempt + 1 < self.max_attempts
                self._log(meta, transport_attempt=attempt, status=status, error=err,
                          latency_s=round(self.clock() - t0, 3), cached=False,
                          will_retry=will_retry)
                last = dict(status=status, text=None, usage=None, error=err, response_id=None,
                            cached=False, n_attempts=attempt + 1)
                if not will_retry:
                    return last
                self.sleep(self.backoff[min(attempt, len(self.backoff) - 1)])
                continue
            text = reply_text(response)
            out = dict(status="ok", text=text, usage=_usage(response), error=None,
                       response_id=response.get("id"), cached=hit, n_attempts=attempt + 1,
                       **reply_meta(response))
            extra = {}
            if parse is not None:
                pstatus, parsed, perr = parse(text)
                out.update(parse_status=pstatus, parsed=parsed, parse_error=perr)
                extra = dict(parse_status=pstatus, parse_error=perr,
                             n_questions=len(parsed or []))
            self._log(meta, transport_attempt=attempt, status="ok", error=None,
                      latency_s=round(self.clock() - t0, 3), cached=hit, usage=out["usage"],
                      response_id=out["response_id"], model=response.get("model"), raw=text,
                      finish_reason=out["finish_reason"], thinking=out["thinking"], **extra)
            return out
        return last
