"""The source passages of a query: what DeepRefine gets as `original_chunk`.

DeepRefine's refine prompt grounds its actions in `original_chunk`
(DeepRefine.format_original_chunk normalises it to text). Where it comes from:

  benchmark questions   DeepRefine's benchmark script passes the sample's
                        whole `context` (_original_chunk_from_sample:
                        sample["context"] or sample["paragraphs"] or
                        sample["original_chunk"]) -- for 2WikiMultihopQA the
                        10 [title, sentences] paragraphs, distractors included.
                        qcover passes it the same way (bench_chunk).
  our questions         no context of their own. Every KG entity carries the
                        passage it was extracted from (node attribute file_id,
                        a key of text_dict). A question's passages are those of
                        the endpoints of its support triples (edge_list_idx),
                        in support order, head before tail, without repeats
                        (passages_for_edges). original_chunk is that list of
                        passage texts ("Title: text").
  triple sources        TripleSources: the passage each triple was extracted
                        from (the AutoSchemaKG extraction record), not the
                        endpoints' file_id -- used by text-grounded generation
"""
from __future__ import annotations


class PassageIndex:
    """edge_list_idx -> endpoint keys -> file_id -> passage text, for one
    retrieval data dict (qcover.io.data.load_retrieval_data)."""

    def __init__(self, data):
        kg = data["KG"]
        self.edge_list = data["edge_list"]
        self.text = data["text_dict"]
        self.file_of = {n: a.get("file_id") for n, a in kg.nodes(data=True) if a.get("type") != "passage"}

    def passages_for_edges(self, edge_ids):
        """-> [(file_id, text)] in support order (head before tail), no repeats;
        ids outside the edge list and entities without a known passage are skipped."""
        out, seen = [], set()
        for e in edge_ids or []:
            if not isinstance(e, int) or not 0 <= e < len(self.edge_list):
                continue
            for n in self.edge_list[e]:
                fid = self.file_of.get(n)
                if fid is None or fid in seen or fid not in self.text:
                    continue
                seen.add(fid)
                out.append((fid, self.text[fid]))
        return out


EXTRACTION_RECORD = ("data/kg/2wikimultihopqa_output/kg_extraction/"
                     "2wikimultihopqa_extraction_record.json")


def extraction_record_path(dataset="2wiki"):
    """A dataset KG's AutoSchemaKG extraction record (data/MANIFEST.md): the dataset config's
    `extraction_record` ({root: <env variable of a source checkout>, path}); 2wiki's is
    EXTRACTION_RECORD under QCOVER_REAFINER_ROOT."""
    from pathlib import Path

    from qcover import config
    from qcover.io import datasets
    rec = datasets.spec(dataset).get("extraction_record") or dict(root="QCOVER_REAFINER_ROOT", path=EXTRACTION_RECORD)
    return Path(config.env(rec["root"], required=True)) / rec["path"]


class TripleSources:
    """edge_list_idx -> the passages the triple was extracted from.

    The extraction record has one line per corpus passage: its text
    ("Title: text", matched to text_dict by value) and the triples extracted
    from it (triple_extraction_output). A KG edge is matched to every passage
    whose triples contain (head name, relation, tail name). Unlike the node
    file_id (one passage per entity, for a hub or a literal any passage that
    mentions it), this is the passage that states the triple; every 2wiki
    edge has at least one."""

    def __init__(self, data, path=None, dataset="2wiki"):
        import json
        from collections import defaultdict
        kg = data["KG"]
        self.edge_list = data["edge_list"]
        self.text = data["text_dict"]
        tid = {}
        for k, v in self.text.items():
            tid.setdefault(v, k)
        src = defaultdict(list)
        self.path = path or extraction_record_path(dataset)
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                t = tid.get(r["original_text"])
                if t is None:
                    continue
                try:
                    triples = json.loads(r["triple_extraction_output"])
                except ValueError:
                    import json_repair
                    triples = json_repair.loads(r["triple_extraction_output"])
                for x in triples if isinstance(triples, list) else []:
                    if isinstance(x, dict) and all(k in x for k in ("subject", "relation", "object")):
                        key = (str(x["subject"]).strip(), str(x["relation"]).strip(), str(x["object"]).strip())
                        if t not in src[key]:
                            src[key].append(t)
        self.sources = []
        for u, v in self.edge_list:
            key = (str(kg.nodes[u].get("id", u)).strip(), str(kg.edges[u, v].get("relation", "")).strip(),
                   str(kg.nodes[v].get("id", v)).strip())
            self.sources.append(src.get(key, []))

    def passages_for_edges(self, edge_ids):
        """-> [(text_id, text)] of the triples' source passages, in triple order,
        no repeats; ids outside the edge list are skipped."""
        out, seen = [], set()
        for e in edge_ids or []:
            if not isinstance(e, int) or not 0 <= e < len(self.sources):
                continue
            for t in self.sources[e]:
                if t not in seen and t in self.text:
                    seen.add(t)
                    out.append((t, self.text[t]))
        return out


def bench_chunk(sample):
    """What DeepRefine's benchmark script passes for a benchmark sample."""
    return sample.get("context") or sample.get("paragraphs") or sample.get("original_chunk")
