"""Locations and shared settings.

Nothing in qcover hard-codes a machine path. Two roots, both overridable:

    QCOVER_CONFIGS    the configs/ directory   (default: <repo>/configs)
    QCOVER_DATA_ROOT  the data/ directory      (default: <repo>/data)

Data never lives in git; data/MANIFEST.md says what goes under the data root and
where each file came from.

Secrets (API keys, endpoints) come only from the environment or from the
git-ignored `.env` at the repo root (see `.env.example`), never from code or
config files: `env("QCOVER_EMB_API_KEY", required=True)`. A variable already
set in the environment wins over `.env`. With QCOVER_OFFLINE=1 (the test suite
sets it) anything that would reach a model API refuses to be built.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def configs_dir() -> Path:
    return Path(os.environ.get("QCOVER_CONFIGS", REPO / "configs"))


def resources_dir() -> Path:
    return Path(os.environ.get("QCOVER_RESOURCES", REPO / "resources"))


def data_root() -> Path:
    return Path(os.environ.get("QCOVER_DATA_ROOT", REPO / "data"))


def reports_dir() -> Path:
    """Where the experiment scripts write their reports (QCOVER_REPORTS, default <repo>/outputs/reports)."""
    return Path(env("QCOVER_REPORTS") or REPO / "outputs" / "reports")


@lru_cache(maxsize=None)
def load_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def default() -> dict:
    return load_yaml(str(configs_dir() / "default.yaml"))


def seed() -> int:
    return int(default()["seed"])


def dotenv_path() -> Path:
    return Path(os.environ.get("QCOVER_DOTENV", REPO / ".env"))


@lru_cache(maxsize=None)
def _dotenv(path: str) -> dict:
    """KEY=VALUE lines; blank lines and # comments ignored; optional quotes."""
    out = {}
    p = Path(path)
    if not p.is_file():
        return out
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
        out[key] = val
    return out


class MissingSetting(KeyError):
    pass


def env(name: str, default=None, required: bool = False):
    """Environment first, then .env; empty values count as unset."""
    val = os.environ.get(name)
    if not val:
        val = _dotenv(str(dotenv_path())).get(name)
    if not val:
        if required:
            raise MissingSetting("%s is not set (environment or %s)" % (name, dotenv_path()))
        return default
    return val


class OfflineError(RuntimeError):
    """A model API client was requested while QCOVER_OFFLINE is set."""


def assert_online(what: str) -> None:
    if os.environ.get("QCOVER_OFFLINE"):
        raise OfflineError("%s needs a model API, but QCOVER_OFFLINE is set" % what)
