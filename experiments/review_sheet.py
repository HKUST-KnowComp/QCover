"""Writing a blank manual-review sheet without destroying an annotated one.

The report scripts regenerate their review sheet (a CSV with blank annotation
columns) on every run. Once the sheet has been annotated, a re-run must not
blank it: write_blank_sheet() then leaves it alone and says so.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ANNOTATION_COLUMNS = ("自然度(1-3)", "可由支撑三元组回答(是/否)", "答案正确(是/否)", "类型(A/B/C/D)", "备注")


def is_annotated(path, columns=ANNOTATION_COLUMNS) -> bool:
    path = Path(path)
    if not path.exists():
        return False
    for enc in ("utf-8-sig", "gb18030"):
        try:
            d = pd.read_csv(path, encoding=enc, keep_default_na=False, dtype=str)
            break
        except UnicodeDecodeError:
            continue
    else:
        return True                       # unreadable: treat as precious
    cols = [c for c in columns if c in d.columns]
    return any((d[c].str.strip() != "").any() for c in cols)


def write_blank_sheet(df, path, annotation_columns=ANNOTATION_COLUMNS) -> bool:
    """Write `df` (UTF-8 with BOM) unless `path` already holds annotations in
    `annotation_columns`. Returns True when written."""
    if is_annotated(path, annotation_columns):
        print("kept %s: it already holds annotations" % path)
        return False
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return True
