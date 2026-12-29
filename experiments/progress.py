"""Live progress of a long run (runs/batch_full/progress/*.json, written by the run's stages).

    python experiments/progress.py            # refresh every 10 s (Ctrl-C to stop)
    python experiments/progress.py --once     # print once
    python experiments/progress.py --dir runs/batch_full

Every stage writes its own <stage>.json atomically (stage, status, done, total, elapsed_s, eta_s, cost_usd,
failures, retries, last_error, updated); this script merges them, prints progress bars, and rewrites
<dir>/progress.json and <dir>/progress.md with the merged view. Standard library only.

Usage:
    python experiments/progress.py --dir runs/batch_full
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "runs" / "batch_full"


def _fmt_s(s):
    if s is None:
        return "-"
    s = int(s)
    return "%d:%02d:%02d" % (s // 3600, s % 3600 // 60, s % 60)


def load(d):
    rows = []
    for p in sorted((Path(d) / "progress").glob("*.json")):
        try:
            rows.append(json.loads(p.read_text(encoding="utf-8")))
        except (ValueError, OSError):
            continue
    order = {"pending": 2, "running": 0, "done": 1, "failed": 0}
    return sorted(rows, key=lambda r: (r.get("seq", 99), order.get(r.get("status"), 3), r.get("stage", "")))


def _atomic(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def merged(d, rows):
    total_cost = sum(r.get("cost_usd") or 0 for r in rows)
    view = dict(updated=time.strftime("%Y-%m-%d %H:%M:%S"), total_cost_usd=round(total_cost, 4), stages=rows)
    _atomic(Path(d) / "progress.json", json.dumps(view, ensure_ascii=False, indent=1))
    L = ["# 进度（%s）" % view["updated"], "", "累计费用：$%.4f" % total_cost, "",
         "| 阶段 | 状态 | 已完成 / 总数 | 已用时 | 预计剩余 | 费用 $ | 失败 | 重问 | 最近报错 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| %s | %s | %s / %s | %s | %s | %.4f | %s | %s | %s |" % (
            r.get("stage"), r.get("status"), r.get("done"), r.get("total"), _fmt_s(r.get("elapsed_s")), _fmt_s(r.get("eta_s")),
            r.get("cost_usd") or 0, r.get("failures", 0), r.get("retries", 0), str(r.get("last_error") or "").replace("|", "/")[:120]))
    _atomic(Path(d) / "progress.md", "\n".join(L) + "\n")
    return view


def render(view, width=30):
    out = ["进度  %s   累计费用 $%.4f" % (view["updated"], view["total_cost_usd"]), ""]
    for r in view["stages"]:
        done, total = r.get("done") or 0, r.get("total") or 0
        frac = done / total if total else (1.0 if r.get("status") == "done" else 0.0)
        bar = "#" * int(round(frac * width)) + "." * (width - int(round(frac * width)))
        out.append("%-22s %-8s [%s] %6.1f%%  %s/%s  用时 %s  剩余 %s  $%.4f  失败 %s  重问 %s" % (
            r.get("stage", "")[:22], r.get("status", ""), bar, 100 * frac, done, total, _fmt_s(r.get("elapsed_s")),
            _fmt_s(r.get("eta_s")), r.get("cost_usd") or 0, r.get("failures", 0), r.get("retries", 0)))
        if r.get("last_error"):
            out.append("%22s 最近报错：%s" % ("", str(r["last_error"])[:150]))
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--every", type=float, default=10.0)
    a = ap.parse_args(argv)
    while True:
        view = merged(a.dir, load(a.dir))
        text = render(view)
        if a.once:
            print(text)
            return
        sys.stdout.write("\x1b[2J\x1b[H" + text + "\n\n(每 %g 秒刷新，Ctrl-C 退出)\n" % a.every)
        sys.stdout.flush()
        try:
            time.sleep(a.every)
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
