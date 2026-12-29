"""graphml -> cache pickle, the way REAfiner built its caches.

    python -m qcover.io.convert <in.graphml> <out.pkl> [--dataset NAME]

networkx.read_graphml, then pickle.dump with the highest protocol -- exactly what
REAfiner's exp1b_core.dataset() did for hotpotqa. Prints the sha256 of the
result; with --dataset it also checks that digest against
configs/datasets/<NAME>.yaml and exits 1 on a mismatch. The graphml is only
read. `python -m qcover.io.setup_data` uses this to rebuild a missing KG
cache from its graphml.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import networkx as nx

from qcover.io.datasets import sha256


def convert(graphml, out):
    t0 = time.time()
    G = nx.read_graphml(graphml)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump(G, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return dict(nodes=G.number_of_nodes(), edges=G.number_of_edges(),
                seconds=round(time.time() - t0, 1), sha256=sha256(out))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("graphml")
    ap.add_argument("out")
    ap.add_argument("--dataset", help="check the digest against configs/datasets/<NAME>.yaml")
    a = ap.parse_args(argv)
    info = convert(a.graphml, a.out)
    print("wrote %s: %d nodes, %d edges in %.1fs\nsha256 %s"
          % (a.out, info["nodes"], info["edges"], info["seconds"], info["sha256"]))
    if a.dataset:
        from qcover.io.datasets import digests, spec
        ok = digests(spec(a.dataset)["sha256"])
        print("matches %s: %s" % (a.dataset, info["sha256"] in ok))
        return 0 if info["sha256"] in ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
