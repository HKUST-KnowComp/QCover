# atlas_rag_min

A minimal vendored subset of `atlas_rag` (package `atlas-rag` 0.0.5, part of
AutoSchemaKG by HKUST-KnowComp). Licensed under the MIT License; the license
text is in [LICENSE](LICENSE), copied unchanged.

## Source

| | |
|---|---|
| repository | REAfiner (the project this code was migrated from) |
| commit | `34cae16f20c19e9f73875ef32352c88b03f1f2a5` (2026-03-11, "fix: adapt benchmark process for LOCOMO") |
| original path | `code/AutoSchemaKG/atlas_rag/<same relative path>` |
| license | `code/AutoSchemaKG/LICENSE` at the same commit (MIT, Copyright (c) 2025 HKUST-KnowComp) |

This is the "fixed" atlas_rag that the REAfiner pipeline pinned onto
`sys.path[0]` (cheap_probes/exp2_run.py). The REAfiner working tree matches
34cae16 for every file listed here. The atlas_rag directory entered REAfiner
in `9f163e7` ("rm subrepo, up autoschemakg"). The AutoSchemaKG upstream commit
it was taken from is not recorded anywhere.

## What is vendored

The four modules qcover uses:

| module | used for |
|---|---|
| `retriever/simple_retriever.py` | `SimpleGraphRetriever.retrieve`: retriever D |
| `llm_generator/llm_generator.py` | `LLMGenerator.generate_response`: generation, judge |
| `vectorstore/embedding_model.py` | `Qwen3Emb.encode`: query / edge embeddings |
| `vectorstore/create_graph_index.py` | `create_embeddings_and_index`: only when a faiss cache is missing |

**Plus the seven modules those four import at module level**. Without them the
four do not import:
`llm_generator/generation_config.py`, `llm_generator/prompt/{rag_prompt,lkg_prompt}.py`,
`llm_generator/format/{validate_json_output,validate_json_schema}.py`,
`retriever/{base,inference_config}.py`.

**Plus two modules that exist here only because DeepRefine needs them.**
qcover never imports them itself:

| module | why |
|---|---|
| `retriever/hipporag.py` | `deeprefine.py` imports `HippoRAGRetriever` (it is never instantiated) |
| `evaluation/evaluation.py` | `DeepRefine.__init__` builds a `QAJudger`, whose `split_answer` it calls |

DeepRefine @ ecd53ce (`third_party/DeepRefine`, a submodule) imports
`atlas_rag.*`. `qcover.retrievers._pins.load_deeprefine()` serves those
imports from this package, so DeepRefine runs on exactly the fixed atlas_rag
that the REAfiner F/E results were produced with. DeepRefine's own bundled
`AutoSchemaKG/atlas_rag` is a different version and is not used.

The package `__init__.py` files of `llm_generator/` (and its `prompt/` and
`format/` subpackages) and of `vectorstore/` are vendored too. Nothing else
from atlas_rag is included.

## Changes relative to the source

Made mechanically by [`../vendor_atlas_rag.py`](../vendor_atlas_rag.py). The
test `tests/unit/test_atlas_rag_min.py::test_vendored_files_match_source`
checks the result byte for byte.

1. `from atlas_rag.` → `from atlas_rag_min.` in import statements. The package
   has its own name, so importing it never shadows an installed `atlas_rag`.
   DeepRefine's `atlas_rag` imports are mapped onto it explicitly and only
   inside `load_deeprefine()`.
2. A 4-line provenance header at the top of each module.
3. Three `__init__.py` files are qcover's own:
   - the package root (upstream's imports a logging module);
   - `retriever/` (upstream's imports the HippoRAG2 and ToG retrievers);
   - `evaluation/` (upstream's imports the benchmark runner).

   None of those modules are vendored.

No code was changed.

## How the source differs from stock atlas_rag

The comparison point is the editable install
`AutoGraph-R1-dev/AutoSchemaKG/atlas_rag` (github.com/hhy-huang/AutoGraph-R1-dev
@ `8763d58`). That is what `import atlas_rag` gives without the pin. Diffed
ignoring whitespace:

- **`retriever/simple_retriever.py`**:
  - `SimpleGraphRetriever` restricts `KG` to `node_list`.
  - `retrieve` maps faiss ids through `edge_faiss_id_to_list_idx` when that
    attribute is set. The fixed version's `SimpleGraphRetriever.__init__` does
    not set it, and qcover's data has no such map, so faiss ids are used as
    `edge_list` positions directly.
  - `retrieve` drops ids `>= len(edge_list)` and edges not in `KG`.
  - `SubgraphRetriever` reads `node_faiss_id_to_list_idx` /
    `edge_faiss_id_to_list_idx` from `data`, and `SimpleTextRetriever` gets
    the same kind of bounds checks.
- **`vectorstore/create_graph_index.py`**: an optional `use_flat_index`
  (`IndexIDMap(IndexFlatIP)` with sequential ids, for incremental updates).
  It is off by default.
- **`llm_generator/generation_config.py`**: the default `max_tokens` is 2048
  (stock: 8192). qcover always passes an explicit limit.
- **`vectorstore/embedding_model.py`**: comments translated. No code change
  relative to stock; the code change came in 9f163e7 → 34cae16 (24 lines,
  batching of API embedding calls).
- **`llm_generator/format/validate_json_output.py`**: one duplicate-triple
  `print` is commented out in stock and active here.
- **`llm_generator/llm_generator.py`**: whitespace only.

## Known issue, kept unchanged

`SimpleGraphRetriever.retrieve`'s bounds check `i < len(edge_list)` lets faiss's
`-1` (returned when `topN` exceeds the index size) through, and `edge_list[-1]`
then yields the last edge.
- Never triggered in the reported experiments: retriever D calls it with
  topN = 30 (exp2_run.py `TOPN`), against an index of tens of thousands of
  edges. F and E go through DeepRefine's own retriever, not this one.
- Pinned by a strict xfail in `tests/unit/test_atlas_rag_min.py`.
