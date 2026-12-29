"""Thin wrapper: the evaluation jobs and the reader correction of experiments/musique_full.py or experiments/locomo_b.py,
in the order their `run` command runs them, without `run`'s cost estimate and spending guard. It has no logic of its own:
the job list, the commands, the output directories, the environment and the rerun rule for failed reader calls (at most
three rounds) are the driver's.

    python scripts/evaluate.py --dataset musique            # every job of the driver, then the reader correction (post)
    python scripts/evaluate.py --dataset locomo --kg V4-500B --no-post
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=("musique", "locomo"))
    ap.add_argument("--kg", action="append", help="only these KGs of the driver's job list (repeatable); default: all")
    ap.add_argument("--no-post", action="store_true", help="skip the reader correction / equiv-v1 stage (it needs every job)")
    a = ap.parse_args()
    os.environ["DQ_SETTING"] = a.dataset
    if a.dataset == "musique":
        import musique_full as F
        me = REPO / "experiments" / "musique_full.py"
    else:
        import locomo_b  # noqa: F401  -- plan B's settings on locomo_full (the paper's LoCoMo configuration)
        import locomo_full as F
        me = REPO / "experiments" / "locomo_b.py"
    import batch_nq as N
    import retrieval_budget as RB
    for kg, n, t, rts in F.jobs():
        if a.kg and kg not in a.kg:
            continue
        d = F.eval_dir(kg, n)
        while True:
            if not N.eval_ok(d):
                d.mkdir(parents=True, exist_ok=True)
                print("eval %s bench%s" % (kg, n), flush=True)
                with open(d / "stdout.log", "a", encoding="utf-8") as fh:
                    subprocess.call(F.job_cmd(kg, n, t, rts), cwd=REPO, env=F._env(False), stdout=fh, stderr=subprocess.STDOUT)
                if not N.eval_ok(d):
                    raise SystemExit("evaluation %s bench%s: errors or a 402; see %s" % (kg, n, d))
            if not RB.needs_rerun(d, rts):
                break
            pairs, nq = RB.strip_failed(d, rts)
            print("rerun %s bench%s: %d failed pairs in %d questions" % (kg, n, pairs, nq), flush=True)
    if not a.no_post:
        subprocess.check_call([sys.executable, str(me), "post"], cwd=REPO, env=F._env(False))


if __name__ == "__main__":
    main()
