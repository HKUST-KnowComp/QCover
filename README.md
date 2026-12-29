<div align="center">

# QCover: Coverage-Guaranteed Query Synthesis for Knowledge Self-Improvement

[![arXiv](https://img.shields.io/badge/arXiv-2612.44536-b31b1b.svg)](https://arxiv.org/abs/2612.44536)

🧩 *Ask your knowledge graph what it should know*

</div>

## Overview

QCover improves a knowledge graph (KG) that an LLM extracted from a corpus, without user questions: it writes its own.
It splits the KG into regions, asks questions aimed at the likely defects of each region, and lets a refiner fix each
region with the region's triples, source passages and questions in view. The partition ensures that every covered
triple of a region with queries reaches the refiner in exactly one batch.

<p align="center"><img src="assets/overview.png" alt="QCover overview" width="90%"></p>

- **Coverage-guaranteed partition.** The KG is split into capacity-bounded regions, and each region again into small
  groups with anchors. This step makes no model call.
- **Defect-oriented query synthesis.** For each group, the synthesizer writes questions aimed at likely defects. The
  answer, evidence and defect type it produces are withheld from the refiner.
- **Region-batched refinement.** One refiner call per region sees the region's triples, passages and questions and
  proposes `insert` and `replace` edits. A `replace` is written only after the old-fact judge confirms the old triple.

This repository contains the code of the paper's experiments as it was run: the two-level partition, query synthesis,
refinement, the RAG evaluation, the two baselines (DeepRefine, GraphRefine) and the significance tests, on
2WikiMultihopQA, HotpotQA, MuSiQue and LoCoMo.

### Repository layout

```
src/qcover/            core library: KG I/O, hubs, partition (CERT, tree DP), anchors, refinement, RAG evaluation, call cache
experiments/           the scripts of the paper's runs (drivers, stages, evaluation, tables)
scripts/evaluate.py    thin wrapper: runs a driver's evaluation jobs in order (MuSiQue, LoCoMo)
resources/             prompts (resources/prompts/<version>.yaml), relation families, literal patterns
configs/               run settings (default.yaml), dataset configs, paper_settings.yaml (descriptive)
third_party/           atlas_rag_min (a vendored subset of atlas-rag, MIT), DeepRefine (git submodule)
assets/                the overview figure
```

## 🪜 Environment

The paper's runs used Python 3.10.19 on Linux with the packages pinned in `requirements.txt`.

```bash
git clone --recursive https://github.com/HKUST-KnowComp/QCover.git
cd QCover
conda create -n qcover python=3.10 -y
conda activate qcover
pip install -r requirements.txt
export PYTHONPATH=src:third_party:experiments
```

DeepRefine is a git submodule pinned at commit `41e6868`. Its evaluation code (its bundled AutoSchemaKG `atlas_rag`) is
used for the RAG evaluation. If you cloned without `--recursive`, run `git submodule update --init third_party/DeepRefine`.

### Configuration

- **Model endpoints.** Copy `.env.example` to `.env` and fill it in. Each role reads `<PREFIX>_MODEL`, `_BASE_URL`,
  `_API_KEY` and `_EXTRA_BODY` (JSON):
  - `QCOVER_JUDGE`: query synthesis and the old-fact judge. The paper uses DeepSeek-V4.1-Flash with reasoning off.
  - `QCOVER_REFINE`: refinement. The paper uses DeepSeek-V4.1-Flash with reasoning off.
  - `QCOVER_PAPER_READER`: the reader of the RAG evaluation. The paper uses Llama-3.1-8B-Instruct.
  - `QCOVER_EMB_*`: embeddings. The paper uses Qwen3-Embedding-0.6B.

  The `_PRICE_IN_PER_MTOK` / `_PRICE_OUT_PER_MTOK` variables are only used for the cost reports and guards.
- **Directories.** `QCOVER_DATA_ROOT` (default `data/`), `QCOVER_CACHE_DIR` (default `runs/cache/`), and
  `QCOVER_REPORTS` (default `outputs/reports/`, where the scripts write their reports). Run outputs go to `runs/`.
- **Call cache.** Every LLM and embedding request goes through a content-addressed cache keyed by the request (model,
  messages, parameters). A repeated request is answered from the cache. With `QCOVER_OFFLINE=1`, a request that is not
  in the cache raises an error instead of calling the API.
- **Dataset configs.**
  - `configs/datasets/2wiki.yaml` and `hotpotqa.yaml` hold the file locations and the hub threshold of these datasets.
  - MuSiQue and LoCoMo are registered at run time by `experiments/musique_data.py` and `experiments/locomo_data.py`
    (`patch_specs`).
- **Paper settings.** `configs/paper_settings.yaml` lists every dataset's settings (Appendix G): hub threshold,
  N, B, b, the passage rule, the edit limit and the output limit. Each entry names the constant or config entry the scripts
  actually read. The file itself is not read by any script.

## 📊 Data Preparation

Each dataset needs three things under `data/`:

- the KG as graphml, converted to a pickle;
- the retrieval precompute: node, edge and passage embeddings with faiss indexes, built by AutoSchemaKG's
  `create_embeddings_and_index` with Qwen3-Embedding-0.6B (events and concepts off, flat inner-product indexes);
- AutoSchemaKG's extraction record, which maps every triple to the passages it came from.

**Corpora and questions.** The DeepRefine submodule ships them in `third_party/DeepRefine/benchmark/`:

| Dataset | Questions | Corpus |
|---|---|---|
| 2WikiMultihopQA | `2wikimultihopqa.json` | `2wikimultihopqa_corpus_kg_input.json` |
| HotpotQA | `hotpotqa.json` | `hotpotqa_corpus_kg_input.json` |
| MuSiQue | `musique.json` | `musique_corpus_kg_input.json` |
| LoCoMo | `locomo.json` | `autograph/locomo/locomo_corpus_kg_input.jsonl` |

LoCoMo's conversations (`locomo10.json`, used for the speaker hubs) come from the original LoCoMo release.

**KG extraction.** The KGs are built with AutoSchemaKG's triple extraction, using DeepRefine's
`benchmark/autograph/custom_kg_extraction.py` (custom triple schema, concepts off). The extraction models are listed in
Appendix G:

| Dataset | Extraction model |
|---|---|
| 2WikiMultihopQA, LoCoMo | Qwen2.5-3B-Instruct |
| HotpotQA, MuSiQue | the AutoGraph-R1 checkpoint `20260301_010653_qwen2.5-3B-autograph-easy-docsize15-textlinkingFalse-loose/global_step_50` |

After extraction, run AutoSchemaKG's JSON → CSV → graphml conversion and `create_embeddings_and_index`. The extraction
script writes to fixed output directories, so set them before running it.

**Ingestion, per dataset** (no model call except the HotpotQA precompute):

```bash
# 2WikiMultihopQA: graphml, precompute, extraction record and benchmark at the paths of configs/data_sources.yaml / 2wiki.yaml
python -m qcover.io.convert data/kg/graphml/2wikimultihopqa_graph.graphml data/kg/kg_2wikimultihopqa.pkl --dataset 2wiki

# HotpotQA: graphml at data/kg/graphml/hotpotqa_graph.graphml
python -m qcover.io.convert data/kg/graphml/hotpotqa_graph.graphml data/kg/kg_hotpotqa.pkl --dataset hotpotqa
python experiments/hotpot_data.py bench          # the 944 distinct benchmark questions
python experiments/hotpot_data.py precompute     # embedding API, through the call cache
python experiments/hotpot_data.py verify

# MuSiQue: the extraction output under $QCOVER_AUTOGRAPH_R1_ROOT
python experiments/musique_data.py ingest        # copy into data/, KG pickle, sha256
python experiments/musique_data.py check         # consistency checks, questions in HotpotQA format, A / B split

# LoCoMo: the extraction output under $QCOVER_AUTOGRAPH_R1_DEV_ROOT, the LoCoMo release under $QCOVER_LOCOMO_ROOT
python experiments/locomo_data.py ingest
python experiments/locomo_data.py check
```

`python -m qcover.io.setup_data --check` verifies the 2WikiMultihopQA and HotpotQA files against the digests in
`configs/data_sources.yaml`.

## 🚀 Running QCover

The commands below and in [Evaluation](#-evaluation) are for MuSiQue. For LoCoMo, replace `musique_full.py` with `locomo_b.py` and
`DQ_SETTING=musique` with `DQ_SETTING=locomo`. `locomo_b.py` runs `locomo_full.py`'s code with the paper's LoCoMo
setting: B = 16, and the conversation speakers as hubs. Outputs go to `runs/musique/full/` and `runs/locomo/planB/`.

**1. Partition and grouping** (Appendix G: non-empty regions, Cov(P1)). This step makes no model call.

```bash
DQ_SETTING=musique python experiments/musique_full.py prepare
```

It runs the first level (hubs, CERT inside components over capacity, first-fit packing at B) and the second level (b = 5
groups and their anchors), and assigns each region its passages. It writes `partition.json` and `V4-500/sample.json`.

**2. Query synthesis.** One `defect-gen-dense-v2` call per group, then within-group deduplication. The `check` stage
(`defect-check-v1` on a sample) is optional and changes nothing downstream.

```bash
DQ_SETTING=musique python experiments/musique_full.py gen
DQ_SETTING=musique python experiments/musique_full.py dedup
```

**3. Refinement.** One `batch-v3-direct` call per region, with regions in order on one cumulative copy of the KG. The
write rules include the old-fact judge, and the edit limit is min(240, max(30, n)). `rebuild` re-encodes the new and
changed edges and checks that the vector index is aligned.

```bash
DQ_SETTING=musique QCOVER_HTTP_TIMEOUT=900 QCOVER_HTTP_STREAM_IDLE=120 python experiments/musique_full.py refine
DQ_SETTING=musique python experiments/musique_full.py rebuild
```

The baselines and the ablation run as stages of the same driver:

- `qarefine`: DeepRefine on the seen half;
- `grrefine`: GraphRefine;
- `n1refine` / `n1rebuild`: refinement without the queries.

On LoCoMo, `qarefine` and `grrefine` are stages of `locomo_full.py`; `n1refine` and `n1rebuild` are stages of
`locomo_b.py`.

## 🔍 Evaluation

**4. Evaluation** (Table 1). This runs every evaluation job of the driver in its order: topN 10 with the five retrievers,
topN 20 with SimpleGraph and ToG, and Subgraph at 2 hops. Failed reader calls are asked again for up to three rounds.
It then runs the reader correction and equiv-v1.

```bash
python scripts/evaluate.py --dataset musique     # LoCoMo: --dataset locomo
```

**5. Tables and significance tests** (Table 1). HippoRAG / HippoRAG2 are re-evaluated on the graphs whose new
nodes carry their source passages. Then the per-question F1 of every dataset is collected, and the paired permutation
tests (10,000 sign flips, seed 2026) are run.

```bash
python experiments/node_source_fix.py graphs
python experiments/hippo_rerun.py run
for ds in 2wiki hotpotqa musique locomo; do DQ_SETTING=$ds python experiments/final_tables.py scores $ds; done
python experiments/final_tables.py tables
```

**2WikiMultihopQA and HotpotQA.** Their final configurations are run by `experiments/v4cap.py` (2WikiMultihopQA) and
`experiments/heldout_hotpot.py` (HotpotQA). The partition step alone is `python experiments/heldout_half.py bsearch`
(2WikiMultihopQA; it writes `runs/heldout/2wiki/b500.json`). Both drivers build on earlier runs (see Reproducibility).
The full command sequence for these two datasets is not yet listed here.

## 📘 Reproducibility

- **Deterministic steps.** The partition, the groups, the anchors and the region passages use no randomness and no model
  call.
  - In this repository, `python experiments/heldout_half.py bsearch` reproduces the paper run's
    `runs/heldout/2wiki/b500.json` byte for byte: B = 123, 501 regions, 500 non-empty, coverage 0.9742.
  - Each of the 500 regions has the same triples as in the paper run.
  - Splits, samples and permutation tests use seed 2026.
- **LLM calls.** Synthesis, refinement and the judges run at temperature 0 with reasoning off. The API does not
  guarantee identical replies at temperature 0. Every reply is therefore stored in the call cache, keyed by the request.
  With the cache of the paper's runs, re-running the stages reproduces the runs exactly. With an empty cache, new replies
  can differ, and so can the questions, the edits and the scores. For example, replaying LoCoMo's synthesis, refinement
  and export offline from the cache gives the same question files and the same refined graph as the paper.
- **Evaluation.** A reader call that fails is asked again, for up to three rounds. A (question, retriever) pair that
  still fails scores 0. When the reader's output contains no answer, the reader is asked once more for a final answer
  (`finalize-v1`), for every KG alike.

<details>
<summary><b>Re-proposal</b> (refinement re-asks a region whose input changed)</summary>

- **Re-proposal.** Refinement writes regions back in order. To run calls in parallel, it sends the requests for up to
  2 × workers later regions early, rendered on the KG as it was at that moment. When a region's turn comes, its input is
  rendered again on the current KG. If earlier edits changed its triples or passages, it is asked again with the new
  input, and the first reply is dropped. Which regions this happens to depends on thread timing. The reply that is
  written back is always the one for the current input. The paper's runs re-proposed 2 / 3 / 5 / 103 regions
  (2WikiMultihopQA / HotpotQA / MuSiQue / LoCoMo); these calls are counted in the cost table. A reply that cannot be
  parsed is asked again as a new draw (3 regions on MuSiQue).

</details>

<details>
<summary><b>Dependence on earlier runs</b> (2WikiMultihopQA, HotpotQA, estimates, HippoRAG cells)</summary>

- **Dependence on earlier runs.**
  - 2WikiMultihopQA's final KG (V4-500-cap) refines again the deduplicated questions of the V4-500 run with the final
    output and edit limits.
  - In V4-500, and in HotpotQA's V4-472, an anchor that already had a passing question in an earlier question set keeps
    that question's focus passage.
  - `batch_refine.setup` on 2WikiMultihopQA also reads the regions file of an earlier question set
    (`runs/query_set_v2_onepr/regions.jsonl`) to map those questions to regions.
  - The `estimate` command, which the drivers' `run` requires, reads reference rates from earlier runs (MuSiQue: HotpotQA's
    V4-472; LoCoMo plan B: plan A). `scripts/evaluate.py` runs the evaluation without it.
  - Table 1's HippoRAG / HippoRAG2 cells come from the re-evaluation on graphs with corrected new-node source passages
    (`node_source_fix.py`, `hippo_rerun.py`). The current export code writes these source passages directly.

</details>

The code of the DeepSeek re-extraction experiments (Appendix O) is not included in this repository.

## 📖 Citation

```bibtex
@article{wei2026qcover,
  title   = {QCover: Coverage-Guaranteed Query Synthesis for Knowledge Self-Improvement},
  author  = {Wei, Yang and Huang, Haoyu and Gao, Yisen and Bai, Jiaxin and Song, Yangqiu},
  journal = {arXiv preprint arXiv:2612.44536},
  year    = {2026}
}
```
