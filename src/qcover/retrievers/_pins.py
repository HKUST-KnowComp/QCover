"""Load DeepRefine @ 41e6868 on top of the vendored atlas_rag, verifiably.

DeepRefine is a git submodule (third_party/DeepRefine, pinned at 41e6868, the
latest public commit; after ecd53ce, which REAfiner ran, it changes only
README.md, so every file qcover imports is byte-identical to ecd53ce). It is
not pip-installable: its pyproject only packages `verl`, and `autorefiner/` is a
bare namespace directory. So it goes on sys.path here, and every DeepRefine
file qcover depends on is checked BY CONTENT (git blob hash) before
it is imported and again after, wherever the checkout lives. Contents, not a
path, so the same check accepts any clean checkout of that commit.

DeepRefine imports `atlas_rag.*`. The REAfiner F/E results ran it on the fixed
atlas_rag (REAfiner 34cae16), not on DeepRefine's own bundled copy, which
differs. qcover serves those imports from third_party/atlas_rag_min (vendored
from 34cae16) by registering each module DeepRefine needs under its
`atlas_rag.*` name. Nothing else can be imported as `atlas_rag.*` while the
alias is active. The alias cannot coexist with a real `atlas_rag` in the same
process: load_deeprefine() refuses if one is already imported.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.abc
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

DEEPREFINE_URL = "https://github.com/HKUST-KnowComp/DeepRefine"
DEEPREFINE_COMMIT = "41e6868939244cba2ef835c262d5e23dcc2e3d45"
# every DeepRefine file that is imported, with its git blob hash (the same at
# 41e6868 and at ecd53ce, the commit REAfiner's F / E results ran)
DEEPREFINE_FILES = {
    "autorefiner/src/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "autorefiner/src/deeprefine.py": "ea9fc4e811043fa4f07f295224d3be6a045ea168",
    "autorefiner/src/rag_server/deeprefine_prompt.py": "c48a2714e403698ce68c55680f0ef318c6f1cdde",
    "autorefiner/src/rag_server/incremental_graph_retriever.py":
        "3355d45d6852a3e19c0cbd0f522df63a2968ee5c",
}
# what DeepRefine imports from atlas_rag, and the packages above them
ATLAS_ALIASES = (
    "", ".retriever", ".retriever.base", ".retriever.inference_config",
    ".retriever.simple_retriever", ".retriever.hipporag",
    ".llm_generator", ".llm_generator.llm_generator", ".llm_generator.generation_config",
    ".vectorstore", ".vectorstore.embedding_model",
    ".evaluation", ".evaluation.evaluation",
)


class PinError(RuntimeError):
    """The environment does not provide exactly the pinned code."""


def deeprefine_root() -> Path:
    return Path(os.environ.get("QCOVER_DEEPREFINE_ROOT", REPO / "third_party" / "DeepRefine"))


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def verify_deeprefine(root=None) -> Path:
    """Every pinned file exists under `root` with the pinned content."""
    root = Path(root or deeprefine_root())
    bad = []
    for rel, want in DEEPREFINE_FILES.items():
        p = root / rel
        if not p.is_file():
            bad.append("%s: missing" % rel)
            continue
        got = git_blob_sha1(p.read_bytes())
        if got != want:
            bad.append("%s: %s != %s" % (rel, got[:10], want[:10]))
    if bad:
        raise PinError("DeepRefine at %s is not the pinned DeepRefine (git submodule update --init?):\n  %s"
                       % (root, "\n  ".join(bad)))
    return root


class _NoOtherAtlasRag(importlib.abc.MetaPathFinder):
    """While the alias is active, any `atlas_rag.*` module that is not an alias
    is an error -- it would otherwise load vendored files a second time under
    another name, or silently need code that was never vendored."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "atlas_rag" or fullname.startswith("atlas_rag."):
            raise ImportError("%s is not provided by atlas_rag_min (qcover.retrievers._pins)"
                              % fullname)
        return None


def _alias_atlas_rag():
    real = sys.modules.get("atlas_rag")
    if real is not None and getattr(real, "__name__", None) != "atlas_rag_min":
        raise PinError("a real atlas_rag is already imported from %s; DeepRefine must run on "
                       "the vendored one -- load it in a fresh process"
                       % getattr(real, "__file__", "?"))
    for suffix in ATLAS_ALIASES:
        sys.modules["atlas_rag" + suffix] = importlib.import_module("atlas_rag_min" + suffix)
    if not any(isinstance(f, _NoOtherAtlasRag) for f in sys.meta_path):
        sys.meta_path.insert(0, _NoOtherAtlasRag())


def _check_loaded(root: Path):
    """After import: every autorefiner module came from a pinned file."""
    pinned = {rel.replace("/", ".")[:-3].replace(".__init__", "") for rel in DEEPREFINE_FILES}
    for name, mod in list(sys.modules.items()):
        if not (name == "autorefiner" or name.startswith("autorefiner.")):
            continue
        f = getattr(mod, "__file__", None)
        if f is None:                                   # namespace package
            continue
        if name not in pinned:
            raise PinError("unpinned DeepRefine module imported: %s (%s)" % (name, f))
        rel = next(r for r in DEEPREFINE_FILES
                   if r.replace("/", ".")[:-3].replace(".__init__", "") == name)
        if git_blob_sha1(Path(f).read_bytes()) != DEEPREFINE_FILES[rel]:
            raise PinError("%s was imported from %s, which is not the pinned content" % (name, f))


def load_deeprefine():
    """Return the `autorefiner.src.deeprefine` module, pinned and verified."""
    root = verify_deeprefine()
    ns = sys.modules.get("autorefiner")
    if ns is not None:
        paths = [str(Path(p).resolve()) for p in getattr(ns, "__path__", [])]
        if str((root / "autorefiner").resolve()) not in paths:
            raise PinError("another `autorefiner` package is already imported (%s)" % paths)
    _alias_atlas_rag()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    mod = importlib.import_module("autorefiner.src.deeprefine")
    _check_loaded(root)
    from atlas_rag_min.retriever.simple_retriever import SimpleGraphRetriever
    igr = importlib.import_module("autorefiner.src.rag_server.incremental_graph_retriever")
    if SimpleGraphRetriever not in igr.IncrementalGraphRetriever.__mro__:
        raise PinError("IncrementalGraphRetriever does not sit on the vendored SimpleGraphRetriever")
    return mod
