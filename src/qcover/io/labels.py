"""Saved partitions: {"node_ids": [...], "label": [...]} as gzipped JSON.

The node order is stored with the labels and checked on load -- a label array
is meaningless against a graph whose entities are ordered differently.
"""
from __future__ import annotations

import gzip
import json

import numpy as np


def load_saved_labels(path, node_ids):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        saved = json.load(fh)
    if list(saved["node_ids"]) != list(node_ids):
        raise ValueError("%s was written over a different node order" % path)
    return np.asarray(saved["label"], dtype=np.int32)


def save_labels(path, node_ids, label):
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump({"node_ids": list(node_ids), "label": [int(x) for x in label]}, fh)
