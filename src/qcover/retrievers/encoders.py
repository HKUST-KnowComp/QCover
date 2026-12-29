"""Sentence encoders for retrieval: the live API one, a caching wrapper, and a
replaying one for tests.

    cached_sentence_encoder()     what pipelines use: the live encoder behind the
                                  content-addressed call cache (qcover.cache);
                                  replay-only under QCOVER_OFFLINE
    sentence_encoder_from_env()   Qwen3Emb over an OpenAI-compatible endpoint,
                                  configured only from the environment / .env
                                  (QCOVER_EMB_BASE_URL, QCOVER_EMB_API_KEY,
                                  QCOVER_EMB_MODEL, QCOVER_HTTP_TIMEOUT,
                                  QCOVER_HTTP_MAX_RETRIES). Refuses under
                                  QCOVER_OFFLINE.
    CachingEncoder                one API call per distinct (texts, query_type);
                                  D, F and E share it, so they rank with the SAME
                                  query vector
    ReplayEncoder                 recorded vectors only; a text it was not given
                                  is an error, never a network call

Legacy source: REAfiner cheap_probes/exp2_run.CachingEncoder,
query_gen_exp/clients.get_sentence_encoder.
"""
from __future__ import annotations

import numpy as np

from qcover import config
from qcover.cache import CachedEncoder, CallCache, MissingRecording, offline  # noqa: F401

DEFAULT_EMB_MODEL = "Qwen/Qwen3-Embedding-0.6B"     # the faiss indexes were built with it


def sentence_encoder_from_env():
    """The live embedding encoder. Keys and endpoint only from env / .env."""
    config.assert_online("sentence_encoder_from_env")
    from openai import OpenAI

    from atlas_rag_min.vectorstore.embedding_model import Qwen3Emb

    client = OpenAI(
        base_url=config.env("QCOVER_EMB_BASE_URL", required=True),
        api_key=config.env("QCOVER_EMB_API_KEY", required=True),
        timeout=float(config.env("QCOVER_HTTP_TIMEOUT", "120")),
        max_retries=int(config.env("QCOVER_HTTP_MAX_RETRIES", "2")),
    )
    return Qwen3Emb(client, model_name=config.env("QCOVER_EMB_MODEL", DEFAULT_EMB_MODEL))


def cached_sentence_encoder(cache=None):
    """The embedding encoder for real runs. Every vector is stored in and
    replayed from `cache` (default qcover.cache.CallCache()); offline, only
    replay is possible and a miss raises MissingRecording."""
    model = config.env("QCOVER_EMB_MODEL", DEFAULT_EMB_MODEL)
    inner = None if offline() else sentence_encoder_from_env()
    meta = {"endpoint": config.env("QCOVER_EMB_BASE_URL")} if inner is not None else {}
    return CachedEncoder(inner, model, cache if cache is not None else CallCache(), meta)


class CachingEncoder:
    """Wraps an encoder so every consumer sees the same vector for the same
    query -- one call per query, and D's and F/E's rankings cannot drift."""

    def __init__(self, inner):
        self.inner = inner
        self.cache = {}
        self.calls = 0

    def encode(self, texts, query_type=None, **kw):
        key = (tuple(texts), query_type)
        if key not in self.cache:
            self.calls += 1
            self.cache[key] = self.inner.encode(texts, query_type=query_type, **kw)
        return self.cache[key]


class ReplayEncoder:
    """Returns recorded vectors: {text: vector} (optionally per query_type).

    Used by tests and by re-analysis of stored runs; an unrecorded text raises
    MissingRecording instead of being embedded.
    """

    def __init__(self, vectors, by_query_type=None):
        self.vectors = {t: np.asarray(v, dtype=np.float32) for t, v in vectors.items()}
        self.by_query_type = {
            qt: {t: np.asarray(v, dtype=np.float32) for t, v in d.items()}
            for qt, d in (by_query_type or {}).items()}

    @classmethod
    def from_npz(cls, path):
        """An .npz with `texts` (str array) and `vectors` (n x d float array)."""
        z = np.load(path, allow_pickle=False)
        return cls(dict(zip(z["texts"].tolist(), z["vectors"])))

    def encode(self, texts, query_type=None, **kw):
        texts = [texts] if isinstance(texts, str) else list(texts)
        table = self.by_query_type.get(query_type, self.vectors)
        missing = [t for t in texts if t not in table]
        if missing:
            raise MissingRecording("no recorded vector for %d text(s), e.g. %r"
                                   % (len(missing), missing[0]))
        return np.stack([table[t] for t in texts]).astype(np.float32)
