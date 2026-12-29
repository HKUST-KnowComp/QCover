"""Named datasets: configs/datasets/<name>.yaml -> files under the data root."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from qcover import config
from qcover.io import graph as _graph
from qcover.io import store as _store


def names():
    return sorted(p.stem for p in (config.configs_dir() / "datasets").glob("*.yaml"))


def spec(name) -> dict:
    path = config.configs_dir() / "datasets" / ("%s.yaml" % name)
    if not path.exists():
        raise KeyError("no dataset %r (known: %s)" % (name, names()))
    return config.load_yaml(str(path))


def kg_path(name) -> Path:
    return config.data_root() / spec(name)["kg"]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digests(value):
    """A config sha256 entry -> tuple of accepted digests (str or list)."""
    return (value,) if isinstance(value, str) else tuple(value)


@lru_cache(maxsize=None)
def _verified(path: str, expected) -> bool:
    ok = digests(expected)
    got = sha256(path)
    if got not in ok:
        raise ValueError("%s: sha256 %s does not match the manifest (%s)"
                         % (path, got, " or ".join(ok)))
    return True


def load_store(name, verify=True, mode="legacy_digraph") -> _store.TripleStore:
    s = spec(name)
    path = kg_path(name)
    if not path.exists():
        raise FileNotFoundError("%s not found -- see data/MANIFEST.md" % path)
    if verify and s.get("sha256"):
        _verified(str(path), digests(s["sha256"]))
    st = _store.load(path, fmt=s.get("format", "auto"), mode=mode)
    st.source.update(dataset=name)
    return st


def load(name, verify=True, mode="legacy_digraph") -> _graph.Graph:
    """The analysis graph of a named dataset (legacy_digraph = 口径 A)."""
    return _graph.to_graph(load_store(name, verify=verify, mode=mode), mode=mode)


def precompute_dir(name) -> Path:
    s = spec(name)
    if not s.get("precompute"):
        raise KeyError("dataset %r has no retrieval data (precompute: null)" % name)
    return config.data_root() / s["precompute"]
