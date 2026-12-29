"""The DeepRefine runs the paper's tables read (reports/paper/).

Since 2026-12-13: experiments/deeprefine_full.py's runs with DeepRefine's own actions (runs/deeprefine_full). The earlier runs
(insert_only, reports/edit_quality/deeprefine_noop.md) are read with QCOVER_DEEPREFINE=old; the tables made from them are kept in
reports/paper/archive_before_deeprefine_rerun. The reports outside reports/paper (reports/heldout, reports/musique, reports/locomo)
describe the earlier runs and their scripts are not redirected, except where they share a function with a paper table.

run_dir / eval_dir: the refine run and the evaluation of a dataset. patch(ds): the experiment modules' eval_dir of the DeepRefine
KG ("Qdev" / "QA") returns this run's. corrections(cx, ds): this run's reader corrections and equiv-v1 judgments. out(p): where
a table's intermediate files go (the earlier ones are kept).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
NEW = os.environ.get("QCOVER_DEEPREFINE", "new") != "old"
ROOT = RUNS / "deeprefine_full"
NAME = "bench_deeprefine"
OLD = {"2wiki": RUNS / "heldout" / "2wiki" / "Qdev", "hotpotqa": RUNS / "heldout" / "hotpotqa" / "QA" / "q",
       "musique": RUNS / "musique" / "full" / "QA" / "q", "locomo": RUNS / "locomo" / "full" / "QA" / "q"}
KG = ("Qdev", "QA", "(Q-dev)", "(Q-A)")
NOTE = ("DeepRefine 的数字来自 2026-12-13 的重跑（`runs/deeprefine_full/`，`experiments/deeprefine_full.py`）：插入、删除、节点替换全部执行，在已有边上插入不做改动，"
        "每题最多 5 个动作。此前的版本在 `reports/paper/archive_before_deeprefine_rerun/`，新旧对照见 `reports/edit_quality/deeprefine_rerun.md`。")


def old_run_dir(ds):
    return OLD[ds] / "runs" / NAME


def run_dir(ds):
    return ROOT / ds / "q" / "runs" / NAME if NEW else old_run_dir(ds)


def out(p):
    return p.with_name(p.name + "_rerun") if NEW else p


def eval_dir(ds, split, n):
    """n: "@10", "@20" (with SimpleGraph merged in) or "@10_2hop"."""
    ev = ROOT / ds / "eval"
    if "2hop" in n:
        return ev / (split + n)
    dst = ROOT / ds / "merged" / (split + n)
    if not (dst / "summary.json").exists():
        _merge([ev / (split + n), ev / (split + n + "_simple")], dst)
    return dst


def _merge(parts, dst):
    """One results.jsonl with every retriever's columns: the same questions, evaluated in two jobs."""
    from qcover.refine import guard_eval as GE
    rows = [GE.read_results(p / "results.jsonl") for p in parts]
    assert all(set(r) == set(rows[0]) for r in rows), parts
    dst.mkdir(parents=True, exist_ok=True)
    key = [json.loads(line) for line in open(parts[0] / "results.jsonl", encoding="utf-8")]
    ids = list(rows[0])
    assert len(key) == len(ids)
    with open(dst / "results.jsonl", "w", encoding="utf-8") as fh:
        for q in ids:
            x = {}
            for r in reversed(rows):
                x.update(r[q])
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    assert set(GE.read_results(dst / "results.jsonl")) == set(ids)
    s = [json.loads((p / "summary.json").read_text(encoding="utf-8")) for p in parts]
    (dst / "summary.json").write_text(json.dumps({**s[1], **s[0], "retrievers": s[0]["retrievers"] + s[1]["retrievers"], "merged_from": [str(p.relative_to(REPO)) for p in parts]},
                                                 ensure_ascii=False), encoding="utf-8")


def patch(ds):
    """The experiment module's eval_dir (imported in this process for DQ_SETTING = ds) gives this run's directories."""
    if not NEW:
        return
    if ds == "2wiki":
        import heldout_half as M
        new = lambda orig: lambda kg, t, split="test": eval_dir(ds, M.split_of(kg, split), "@%d" % t) if kg == "Qdev" else orig(kg, t, split)  # noqa: E731
    elif ds == "hotpotqa":
        import heldout_hotpot as M
        new = lambda orig: lambda kg, t: eval_dir(ds, "bench", "@%d" % t) if kg == "QA" else orig(kg, t)  # noqa: E731
    else:
        if ds == "musique":
            import musique_full as M
        else:
            import locomo_full as M
        new = lambda orig: lambda kg, n: eval_dir(ds, "bench", n) if kg == "QA" else orig(kg, n)  # noqa: E731
    if not getattr(M, "_deeprefine_runs", False):
        M.eval_dir = new(M.eval_dir)
        M._deeprefine_runs = True


def corrections(cx, ds):
    if not NEW:
        return cx
    import batch_nq as N
    for kind in ("post", "post_extra", "post_simple"):
        cx.fix.update(N.n1_fixes(ROOT / ds / kind))
        cx.jd.update(N.n1_judged(ROOT / ds / kind))
    return cx
