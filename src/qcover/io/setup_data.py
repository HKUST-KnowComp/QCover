"""Build and verify the data root from configs/data_sources.yaml.

    python -m qcover.io.setup_data [--copy] [--check] [--only SUBSTRING]

For every file listed there:
  * already present: its sha256 must be one of the listed digests;
  * else, if its source ($ROOT_VAR/relative/path) exists with a listed digest:
    link it (default) or copy it (--copy);
  * else, if it has `convert_from` and that graphml is present: rebuild it
    with qcover.io.convert and check the digest;
  * else: reported missing, with the source it expects.
--check only verifies. Sources are never written. Exit status 1 if anything is
missing or does not match.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from qcover import config
from qcover.io.datasets import sha256


def load_sources():
    return config.load_yaml(str(config.configs_dir() / "data_sources.yaml"))


def source_path(entry, sources):
    """The absolute source path, or None when its root variable is not set."""
    src = entry.get("source")
    if not src:
        return None
    var = sources["roots"][src["root"]]
    root = config.env(var)
    return (Path(root) / src["path"]) if root else None


def _digests(entry):
    d = entry["sha256"]
    return [d] if isinstance(d, str) else list(d)


def setup(data_root=None, mode="link", check=False, only=None, sources=None, log=print):
    """-> [(target, status)]; status: present / linked / copied / converted /
    missing: ... / MISMATCH: ..."""
    sources = sources if sources is not None else load_sources()
    root = Path(data_root) if data_root is not None else config.data_root()
    report = []
    for entry in sources["files"]:
        target = entry["target"]
        if only and only not in target:
            continue
        dst, ok = root / target, _digests(entry)
        if dst.exists():
            got = sha256(dst)
            status = "present" if got in ok else "MISMATCH: sha256 %s" % got
        elif check:
            status = "missing"
        else:
            status = _obtain(entry, dst, ok, root, mode, sources)
        report.append((target, status))
        log("%-12s %s" % (status.split(":")[0], target) + (
            "  (%s)" % status.split(": ", 1)[1] if ": " in status else ""))
    return report


def _obtain(entry, dst, ok, root, mode, sources):
    src = source_path(entry, sources)
    if src is not None and src.exists():
        got = sha256(src)
        if got not in ok:
            return "MISMATCH: source %s has sha256 %s" % (src, got)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if mode == "copy":
            shutil.copy2(src, dst)
            return "copied"
        os.symlink(src.resolve(), dst)
        return "linked"
    gm = entry.get("convert_from")
    if gm and (root / gm).exists():
        from qcover.io.convert import convert
        info = convert(root / gm, dst)
        if info["sha256"] not in ok:
            dst.unlink()
            return "MISMATCH: converted from %s, sha256 %s" % (gm, info["sha256"])
        return "converted"
    where = entry.get("source")
    want = ("$%s/%s" % (sources["roots"][where["root"]], where["path"])) if where else "(no source)"
    return "missing: source %s%s" % (want, " or convert from %s" % gm if gm else "")


def main(argv=None):
    ap = argparse.ArgumentParser(description="build / verify the qcover data root")
    ap.add_argument("--copy", action="store_true", help="copy instead of symlinking")
    ap.add_argument("--check", action="store_true", help="verify only, change nothing")
    ap.add_argument("--only", help="only targets containing this substring")
    a = ap.parse_args(argv)
    report = setup(mode="copy" if a.copy else "link", check=a.check, only=a.only)
    bad = [t for t, s in report if s.startswith(("missing", "MISMATCH"))]
    print("%d files, %d not ready (data root %s)" % (len(report), len(bad), config.data_root()))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
