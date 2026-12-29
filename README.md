<div align="center">

# QCover: Coverage-Guaranteed Query Synthesis for Knowledge Self-Improvement

[![arXiv](https://img.shields.io/badge/arXiv-2612.44536-b31b1b.svg)](https://arxiv.org/abs/2612.44536) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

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
  proposes `insert` and `replace` edits. A `replace` is written only if the old-fact judge, a separate LLM call, does
  not find the old triple supported by the passages.

This repository contains the code of the paper's experiments as it was run: the two-level partition, query synthesis,
refinement, the RAG evaluation, the two baselines (DeepRefine, GraphRefine) and the significance tests, on
2WikiMultihopQA, HotpotQA, MuSiQue and LoCoMo.

### Repository layout

```
src/qcover/            core library: KG I/O, hubs, partition (CERT, the paper's partition algorithm), anchors, refinement,
                       RAG evaluation, call cache
experiments/           the scripts of the paper's runs (drivers, stages, evaluation, tables)
scripts/evaluate.py    thin wrapper: runs a driver's evaluation jobs in order (MuSiQue, LoCoMo)
resources/             prompts, one file per version (resources/prompts/<version>.yaml; the text below names prompts by
                       version, e.g. defect-gen-dense-v2), relation families, literal patterns, and two small
                       2WikiMultihopQA files of the paper's runs (resources/paper/)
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

All commands below are run from the repository root with this `PYTHONPATH`.

DeepRefine is a git submodule pinned at commit `41e6868`. Its evaluation code (its bundled AutoSchemaKG `atlas_rag`) is
used for the RAG evaluation. If you cloned without `--recursive`, run `git submodule update --init third_party/DeepRefine`.

### Configuration

- **Model endpoints.** Copy `.env.example` to `.env` and fill it in. Each role reads `<PREFIX>_MODEL`, `_BASE_URL`,
  `_API_KEY` and `_EXTRA_BODY`. `_EXTRA_BODY` is a JSON object added to every request body of the role, for example
  the provider's switch that turns reasoning off.
  - `QCOVER_JUDGE`: query synthesis and the old-fact judge. The paper uses DeepSeek-V4.1-Flash with reasoning off.
  - `QCOVER_REFINE`: refinement. The paper uses DeepSeek-V4.1-Flash with reasoning off.
  - `QCOVER_PAPER_READER`: the reader of the RAG evaluation. The paper uses Llama-3.1-8B-Instruct.
  - `QCOVER_EMB_*`: embeddings. The paper uses Qwen3-Embedding-0.6B.

  The `_PRICE_IN_PER_MTOK` / `_PRICE_OUT_PER_MTOK` variables (dollars per million tokens) are only used for the cost
  reports and for the money limits that the drivers check before and during a run.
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

These hold the same questions and passages as the copies the paper's runs read (equal as JSON). Apart from
`musique.json`, they are formatted differently, so their sha256 differs from the digests in `configs/data_sources.yaml`.
LoCoMo's conversations (`locomo10.json`, used for the speaker hubs) come from the original LoCoMo release.

**KG extraction.** The KGs are built with AutoSchemaKG's triple extraction, using DeepRefine's
`benchmark/autograph/custom_kg_extraction.py` (custom triple schema, concepts off). The extraction models are listed in
Appendix G:

| Dataset | Extraction model |
|---|---|
| 2WikiMultihopQA, LoCoMo | Qwen2.5-3B-Instruct |
| HotpotQA, MuSiQue | the AutoGraph-R1 checkpoint `20260301_010653_qwen2.5-3B-autograph-easy-docsize15-textlinkingFalse-loose/global_step_50` |

After extraction, run AutoSchemaKG's JSON → CSV → graphml conversion and `create_embeddings_and_index`. The extraction
script writes to fixed output directories, so set them before running it. An extraction run with an LLM does not give
the same KG twice, so a new extraction gives a KG that differs from the paper's.

**The paper's extraction outputs.** The paper's runs read the KGs, precomputes and extraction records of earlier
extraction runs, kept in checkouts outside this repository and not published with it. The ingestion steps below take
them from these checkouts, named by environment variables:

- `QCOVER_REAFINER_ROOT`: 2WikiMultihopQA's extraction run. It holds the graphml, the precompute and the extraction
  record under `data/kg/2wikimultihopqa_output/`, and the benchmark files under `code/benchmark/`
  (`2wikimultihopqa.json`, `2wikimultihopqa_corpus.json`). The extraction record is read as
  `data/kg/2wikimultihopqa_output/kg_extraction/2wikimultihopqa_extraction_record.json`
  (`configs/datasets/2wiki.yaml`); name or link your record so.
- `QCOVER_AUTOGRAPH_R1_ROOT`: the extraction outputs of the AutoGraph-R1 checkpoint (HotpotQA and MuSiQue) and its
  `benchmark/` files.
- `QCOVER_AUTOGRAPH_R1_DEV_ROOT`: LoCoMo's extraction run and its `benchmark/` files.
- `QCOVER_LOCOMO_ROOT`: the LoCoMo release (`data/locomo10.json`).

`configs/data_sources.yaml` lists the 2WikiMultihopQA and HotpotQA files that `setup_data` takes from these checkouts,
each with the sha256 of the paper's copy.

**Ingestion, per dataset** (no model call except the HotpotQA precompute):

```bash
# 2WikiMultihopQA and HotpotQA: link (or with --copy, copy) the files of configs/data_sources.yaml into data/, checking
# their sha256; a missing KG pickle is converted from its graphml
python -m qcover.io.setup_data
# 2WikiMultihopQA with your own graphml at data/kg/graphml/2wikimultihopqa_graph.graphml: convert it to the pickle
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
`configs/data_sources.yaml` without changing anything.

## 🚀 Running QCover

<details>
<summary><b>Run labels</b> (the names the scripts, their output directories and the sections below give the paper's runs)</summary>

- `V4-500` (MuSiQue, 2WikiMultihopQA), `V4-472` (HotpotQA), `V4-500B` (LoCoMo): QCover's final configuration (called
  V4 in the code), with the first level's capacity B chosen for about 500 / 472 / 500 regions with triples. On
  2WikiMultihopQA, `V4-500` is an intermediate run.
- `V4-500-cap` (2WikiMultihopQA; directory `V4c`): `V4-500`'s questions refined again with the output limit 32768 and
  the edit limit min(240, max(30, n)); this is 2WikiMultihopQA's final KG. The other datasets' runs above already use
  these limits.
- `B*` regions: an earlier first level, with B chosen for about as many regions with triples as there are benchmark
  questions (2WikiMultihopQA: B* = 56, HotpotQA: B* = 55).
- `V4-cap1` (directory `V4d` of `experiments/dense_v4.py`): the V4 configuration on the B* regions, with the output
  limit 8192 and the edit limit min(120, max(30, n)).
- `(F)`: an earlier question set, single-v3 questions over the B* regions (`batch_full.py`, `hotpot_full.py`), and the
  KG refined with them by prompt batch-v1-direct; `(E)` is the same with prompt batch-v1.
- `(Q)`, `(Q-dev)`, `(Q-A)` / `QA`: DeepRefine driven by the benchmark questions, one question at a time, on all
  questions or on the seen half only (2WikiMultihopQA: `dev`; the other datasets: `A`). `(Q-test)`: the same on
  2WikiMultihopQA's `test` half.
- `N1-…`: refinement without the queries (the w/o Query ablation). `original`: the KG before refinement.
- Seen / unseen: the half of the questions a baseline was refined on, and the other half (2WikiMultihopQA: `dev` /
  `test`; HotpotQA, MuSiQue, LoCoMo: `A` / `B`).

</details>

The commands below and in [Evaluation](#-evaluation) are for MuSiQue. For LoCoMo, replace `musique_full.py` with `locomo_b.py` and
`DQ_SETTING=musique` with `DQ_SETTING=locomo`. `locomo_b.py` runs `locomo_full.py`'s code with the paper's LoCoMo
setting: B = 16, and the conversation speakers as hubs. Outputs go to `runs/musique/full/` and `runs/locomo/planB/`.

**1. Partition and grouping** (Appendix G: non-empty regions, Cov(P1)). This step makes no model call.

```bash
DQ_SETTING=musique python experiments/musique_full.py prepare
```

It runs the first level and the second level, and assigns each region its passages:

- The first level sets the hubs aside: objects of type relations (`resources/relation_families.yaml`) whose weighted
  degree reaches the dataset's hub threshold, and literal nodes such as dates and numbers (on LoCoMo also the
  conversation speakers). A hub's triples count toward the load of the regions they touch. It then runs CERT inside
  every connected component over capacity, and packs the other components first-fit into regions of load at most B.
- The second level splits each region into groups of load at most b = 5 and gives each group an anchor entity (hubs
  and literals are not allowed). The anchors' focus passages come first among the region's passages; a group without
  an allowed anchor gets no questions.

It writes `partition.json` and `V4-500/sample.json`.

**2. Query synthesis.** One `defect-gen-dense-v2` call per group, then within-group deduplication. The `check` stage
(`defect-check-v1` on a sample) is optional and changes nothing downstream.

```bash
DQ_SETTING=musique python experiments/musique_full.py gen
DQ_SETTING=musique python experiments/musique_full.py dedup
```

**3. Refinement.** One `batch-v3-direct` call per region, with regions in order on one cumulative copy of the KG. The
write rules, which decide which proposed edits are written, include the old-fact judge. The edit limit is
min(240, max(30, n)), n being the region's deduplicated questions. `rebuild` re-encodes the new and changed edges and
checks that the vector index is aligned.

```bash
DQ_SETTING=musique QCOVER_HTTP_TIMEOUT=900 QCOVER_HTTP_STREAM_IDLE=120 python experiments/musique_full.py refine
DQ_SETTING=musique python experiments/musique_full.py rebuild
```

The baselines and the ablation run as stages of the same driver:

- `qarefine`: DeepRefine on the seen half (`QA`; Table 1's DeepRefine rows come from the rerun in
  [Evaluation](#-evaluation), which reads this run's questions and settings);
- `grrefine`: GraphRefine;
- `n1refine` / `n1rebuild`: refinement without the queries.

On LoCoMo, `qarefine` and `grrefine` are stages of `locomo_full.py`; `n1refine` and `n1rebuild` are stages of
`locomo_b.py`.

<details>
<summary><b>2WikiMultihopQA and HotpotQA</b> (the chain of runs their final KGs build on)</summary>

These two datasets were run first, and their final KGs (`V4-500-cap`, `V4-472`) come at the end of a chain of runs:
each run reads files that an earlier one wrote. The commands below are the paper's runs in the order they ran, limited
to the runs whose outputs the final KGs and Table 1 read. A driver's `run` does all of its stages and evaluation jobs
in order, and stops at once unless its `estimate` has been run (the estimate reads the calls of earlier runs and
sets the money limit). The stages can also be run one by one (`python experiments/<driver>.py <stage>`), as for
MuSiQue.

**Files from earlier 2WikiMultihopQA experiments.** The 2WikiMultihopQA chain reads these files of the project's earlier
experiments. This repository provides the first two (`resources/paper/`), so that the October analysis chain that
wrote them need not be run again. Copy them to the path the scripts read:

```bash
mkdir -p runs/refine/two_level && cp resources/paper/bench_split.json resources/paper/facts.jsonl runs/refine/two_level/
```

| File | Content | Written by |
|---|---|---|
| `runs/refine/two_level/bench_split.json` (provided: `resources/paper/bench_split.json`) | the dev / test halves of the 1000 benchmark questions (Table 1's seen / unseen), as benchmark `_id`s | `two_level.bench_split()`: the questions of `facts.jsonl` keep their half, the others fill the halves in a random order (seed 2026) |
| `runs/refine/two_level/facts.jsonl` (provided: `resources/paper/facts.jsonl`) | the 244 recoverable missing facts of an earlier error analysis, with their half: the question `_id`, the supporting sentence, an LLM classification of the fact (prompt gap-v1) and where the fact's entity sits in the KG | `two_level.facts()`, from the outputs of `miss_attrib.py all` and `oracle_query.py all`; `v4cap.py`'s `hits` stage, which judges the written triples that match one of these facts, reads it too |
| `runs/refine/downstream/queries/bench_1000.jsonl` | the 1000 benchmark questions in benchmark order as DeepRefine queries: `query` = the question, `answer`, and `original_chunk` = the question's own `context` passages | `refine_downstream.py inputs`, which copies `runs/query_sets/bench_1000.jsonl` (written by an earlier script that is not in this repository) |
| `runs/query_set_v2_onepr/regions.jsonl`, `runs/refine/two_level/step2/questions_b.jsonl` | an earlier question set and its regions | an earlier script that is not in this repository, and `two_level.py`'s step 2. `batch_refine.setup()` opens both files, but their contents do not enter the (F) questions or V4-500's regions, groups and passages: with both files empty, `batch_full.py`'s question generation and `heldout_half.py prepare` write the same files |

**2WikiMultihopQA** (outputs under `runs/batch_full/`, `runs/fix/`, `runs/dense_v4/`, `runs/heldout/2wiki/`,
`runs/n1_v4/2wiki/`, `runs/v4cap/2wiki/`):

```bash
# (F): first level at B* = 56, b = 5 groups, single-v3 questions -> runs/batch_full/questions.jsonl;
# then the (E) / (F) refinement and their evaluation
python experiments/batch_full.py run
# (Q): DeepRefine on the 1000 questions of bench_1000.jsonl -> runs/fix/q/2wiki/questions_bench.jsonl (each with its half);
# the (F), (E) and two_level step 2's (b) KGs re-encoded and evaluated again
python experiments/fix_rerun.py run
# V4-cap1 on the B* = 56 regions
# region passages and groups of the B* regions -> runs/defect_q/2wiki/sample.json (without DQ_SETTING, defect_q.py
# builds the 100-region sample of an earlier study instead)
DQ_SETTING=2wiki python experiments/defect_q.py sample
python experiments/dense_v4.py prepare           # -> runs/dense_v4/sample.json
python experiments/dense_v4.py estimate
python experiments/dense_v4.py run
# V4-500 and (Q-dev)
python experiments/heldout_half.py bsearch       # B = 123: 501 regions, 500 with triples -> runs/heldout/2wiki/b500.json
python experiments/heldout_half.py prepare       # groups, anchors, region passages -> runs/heldout/2wiki/V4-500/sample.json
python experiments/heldout_half.py estimate
python experiments/heldout_half.py run           # V4-500 (gen, dedup, refine, rebuild, judge), (Q-dev) (qrefine, qjudge), both on test
python experiments/heldout_half.py estimate-seen
python experiments/heldout_half.py run-seen      # (Q-dev) on dev, the half it was refined on
# N1 on V4-500's items (v4cap.py's estimate reads its calls and timing, and stops without them)
python experiments/n1_v4.py estimate
python experiments/n1_v4.py run
# V4-500-cap, the final KG
python experiments/v4cap.py estimate
python experiments/v4cap.py run                  # refine, rebuild, judge, hits; evaluation on dev and test; reader correction
```

What each run takes from the earlier ones:

- `heldout_half.py prepare` reads the (F) questions (`runs/batch_full/questions.jsonl`): an anchor whose B* region and
  name got a passing (F) question keeps that question's focus passage as its first passage. The other groups take the
  passage titled by the anchor, else the first passage of the anchor's region context. It also reads
  `runs/dense_v4/sample.json`, only to count the groups whose generation prompt equals one of V4-cap1's (`reuse.json`;
  such a call is answered from the cache).
- `heldout_half.py gen` reads only `V4-500/sample.json`, `dedup` only the generated questions.
- `heldout_half.py qrefine` takes the dev rows of `runs/fix/q/2wiki/questions_bench.jsonl`, in their order.
- `v4cap.py refine` reads `V4-500/sample.json` and `V4-500/dense/questions_dedup.jsonl`; the questions are not
  generated again.
- The estimates read the calls, timings and evaluations of V4-cap1 and (Q) (`heldout_half.py`), and of V4-500 and N1
  (`v4cap.py`). They decide only whether `run` starts.

The paper also ran the dev fold (`heldout_half.py estimate-dev`, `run-dev`: (Q-test), and V4-500 on dev), which
Table 1 does not read.

**HotpotQA** (outputs under `runs/hotpot/full/`, `runs/fix/q/hotpotqa/`, `runs/dense_v4/hotpotqa/`,
`runs/heldout/hotpotqa/`):

```bash
# (F) and the original KG's evaluation: B* = 55 -> runs/hotpot/full/b_star.json, single-v3 questions -> runs/hotpot/full/questions.jsonl;
# the (F) and (Q) refinement; original, (F) and (Q) evaluated on the 944 questions and on HotpotQA's extended set (536)
python experiments/hotpot_full.py run
# (Q) again after a fix to the encoding of new and changed edges: the same fix_rerun.py run as above, covering both datasets
#   -> runs/fix/q/hotpotqa/q/questions_bench.jsonl
python experiments/fix_rerun.py run
# V4-cap1 on the B* = 55 regions (the second round of dense_v4.py)
DQ_SETTING=hotpotqa python experiments/defect_q.py sample     # -> runs/defect_q/hotpotqa/sample.json
DQ_SETTING=hotpotqa python experiments/dense_v4.py prepare    # -> runs/dense_v4/hotpotqa/sample.json
python experiments/dense_v4.py round-start                    # the second round's money limit, both datasets
DQ_SETTING=hotpotqa python experiments/dense_v4.py estimate2
DQ_SETTING=hotpotqa python experiments/dense_v4.py run
# V4-472 (the final KG), (Q-A) and N1-472
DQ_SETTING=hotpotqa python experiments/heldout_hotpot.py prepare    # A / B split (seed 2026), B = 111, groups, passages
DQ_SETTING=hotpotqa python experiments/heldout_hotpot.py estimate
DQ_SETTING=hotpotqa python experiments/heldout_hotpot.py run        # gen ... qajudge; QA, V4-472, N1-472 evaluated on the 944 questions
```

- `heldout_hotpot.py prepare` reads `runs/hotpot/full/b_star.json` and `questions.jsonl` (the (F) focus passages, as
  on 2WikiMultihopQA) and `runs/dense_v4/hotpotqa/sample.json` (only for `reuse.json`). It writes the split
  (`split.json`, `A.txt`, `B.txt`): the 944 questions in file order, permuted with numpy's `default_rng(2026)`, A = the
  first 472.
- `qarefine` takes the A rows of `runs/fix/q/hotpotqa/q/questions_bench.jsonl`, in their order.
- `heldout_hotpot.py estimate` reads the calls of HotpotQA's V4-cap1 and (Q).

</details>

## 🔍 Evaluation

**Retrievers.** The scripts use AutoSchemaKG's class names: `SubgraphRetriever` is the paper's Subgraph retriever,
`TogV3Retriever` its ToG, and `HippoRAGRetriever` / `HippoRAG2Retriever` its HippoRAG / HippoRAG2. The evaluation jobs
also run a fifth retriever, `SimpleGraphRetriever` (SimpleGraph), which the paper does not report. "Subgraph at 2 hops"
is the paper's Subgraph (2-hop), and ToG at topN 20 its ToG (top-20).

**4. Evaluation** (Table 1). This runs every evaluation job of the driver in its order: topN 10 with the five retrievers,
topN 20 with SimpleGraph and ToG, and Subgraph at 2 hops. Failed reader calls are asked again for up to three rounds.
It then runs the post stage, which writes to the run's post store:

- the reader correction: an output without an answer section gets the reader's reply to `finalize-v1` as its answer;
- equiv-v1: an LLM judgment of whether an answer that misses the exact match is equivalent to the gold answer. It is
  used only for correctness counts, not for the F1 of Table 1.

```bash
python scripts/evaluate.py --dataset musique     # LoCoMo: --dataset locomo
```

**5. Baselines rerun, tables and significance tests** (Table 1). These commands run after all four datasets:

- `deeprefine_full.py` runs DeepRefine again with DeepRefine's own actions on the questions of each dataset's `(Q-dev)` /
  `QA` run, and evaluates it. It checks that the questions file and the refine settings equal those of that run.
- HippoRAG / HippoRAG2 are re-evaluated on the graphs whose new nodes carry their source passages.
- Then the per-question F1 of every dataset is collected, and the paired permutation tests (10,000 sign flips, seed
  2026) are run.

```bash
python experiments/deeprefine_full.py run        # DeepRefine on the four datasets: refinement, evaluation at topN 10, reader correction
python experiments/deeprefine_full.py extra      # its ToG at topN 20 and Subgraph at 2 hops
python experiments/node_source_fix.py graphs
python experiments/hippo_rerun.py run
for ds in 2wiki hotpotqa musique locomo; do DQ_SETTING=$ds python experiments/final_tables.py scores $ds; done
python experiments/final_tables.py tables
```

<details>
<summary><b>2WikiMultihopQA and HotpotQA</b> (the evaluations Table 1 reads)</summary>

The drivers of the chain above evaluate their own KGs (`v4cap.py run`, `heldout_half.py run` / `run-seen`,
`heldout_hotpot.py run`). The evaluations below come from other runs. They all run before `final_tables.py`, and the
GraphRefine and Subgraph (2-hop) runs also before `node_source_fix.py graphs`.

**The original KG on 2WikiMultihopQA.** These are the paper's evaluation jobs. The first was run by `text_full.py`,
with `PYTHONHASHSEED=0`; the others by `two_level_s3.py` and `two_level_s4.py`:

```bash
# topN 10, the five retrievers, the 1000 questions
PYTHONHASHSEED=0 python -m qcover.refine.rag_eval --data original --out runs/refine/downstream/eval_paper_seed0/original \
  --n 1000 --workers 16 --reader-env QCOVER_PAPER_READER \
  --retrievers SubgraphRetriever,TogV3Retriever,HippoRAGRetriever,HippoRAG2Retriever,SimpleGraphRetriever --resume
# HippoRAG again, with the empty-filter fallback, on the questions the job above left without a HippoRAG score
python experiments/two_level_s3.py job --kind fix --kg original --split dev
python experiments/two_level_s4.py job --kind fix --kg original --split test
# topN 20, SimpleGraph and ToG
python experiments/two_level_s4.py job --kind eval --kg original --split dev@20
python experiments/two_level_s4.py job --kind eval --kg original --split test@20
```

On HotpotQA, `hotpot_full.py run` evaluates the original KG.

**Subgraph (2-hop) and GraphRefine.**

```bash
# Subgraph at 2 hops: original, (Q-dev) / (Q-A), V4-500-cap / V4-472 and N1 on both datasets
python experiments/subgraph_2hop.py estimate
python experiments/subgraph_2hop.py run
# GraphRefine: one judgment per triple, write-back, evaluation (topN 10, topN 20, Subgraph at 2 hops), reader correction
python experiments/graphrefine.py refine
python experiments/graphrefine.py rest
```

**What `final_tables.py scores` reads.** This list comes from hiding the earlier runs' outputs from
`final_tables.py scores` one at a time in this repository. Whatever could be hidden without changing its output is
left out.

- **The cells.** The cells come from these evaluations:
  - the original KG: the jobs above on 2WikiMultihopQA, and `hotpot_full.py run`'s on HotpotQA;
  - QCover: `v4cap.py run` and `heldout_hotpot.py run`;
  - DeepRefine and GraphRefine: `deeprefine_full.py` and `graphrefine.py`;
  - Subgraph (2-hop): `subgraph_2hop.py`; HippoRAG / HippoRAG2: `hippo_rerun.py`.
- **Required but not in the cells.**
  - The questions and their order come from the `(Q-dev)` / `QA` evaluations (`runs/heldout/2wiki/eval/Qdev/` from
    `heldout_half.py run` and `run-seen`; `runs/heldout/hotpotqa/eval/QA/` from `heldout_hotpot.py run`).
  - The row builders, written for the project's reports, also open the `(F)` and `(Q)` evaluations of
    `fix_rerun.py run` (`runs/fix/eval/<dataset>/F/`, `Q/`). These are not in Table 1, but `scores` stops without
    them.
- **Reader corrections.** A correction is the reader's final answer for an output without one. It is looked up by
  (question, reader output) in the post stores of all the runs above. A post stage asks only for the corrections that
  no store holds yet. So Table 1 reads the stores of earlier runs too:
  - both datasets: `fix_rerun.py` and `reader_fix.py all`;
  - 2WikiMultihopQA: `batch_full.py`, two_level's steps 2–4 and the first N1 run (`runs/batch_nq/`);
  - HotpotQA: `hotpot_full.py`.

  If they are absent, each post stage asks for its own missing corrections; with the cache, these are the same
  requests.

</details>

## 📘 Reproducibility

- **Deterministic steps.** The partition, the groups, the anchors and the region passages use no randomness and no model
  call.
  - In this repository, `python experiments/heldout_half.py bsearch` reproduces the paper run's
    `runs/heldout/2wiki/b500.json` byte for byte: B = 123, 501 regions, 500 non-empty, coverage 0.9742.
  - Each of the 500 regions has the same triples as in the paper run.
  - `heldout_half.py prepare` and `heldout_hotpot.py prepare` reproduce V4-500's and V4-472's `sample.json` (and
    HotpotQA's A / B split) byte for byte. So do `defect_q.py sample` and `dense_v4.py prepare` for V4-cap1's
    samples of both datasets.
  - Splits, samples and permutation tests use seed 2026.
- **LLM calls.** Synthesis, refinement and the judges run at temperature 0 with reasoning off. The API does not
  guarantee identical replies at temperature 0. Every reply is therefore stored in the call cache, keyed by the request.
  With the cache of the paper's runs, re-running the stages reproduces the runs exactly. With an empty cache, new replies
  can differ, and so can the questions, the edits and the scores. Examples replayed offline from the cache in this
  repository:
  - LoCoMo's synthesis, refinement and export give the same question files and the same refined graph as the paper.
  - The (F) questions of both datasets come out byte for byte, and so do 2WikiMultihopQA's facts and dev / test split.
  - 2WikiMultihopQA's V4-500 generation and deduplication come out byte for byte, and so does HotpotQA's V4-472.
  - V4-500-cap's and V4-472's refinement and rebuild write the same edits and the same vectors and indexes.
  - Their graphs equal the graphs with corrected new-node source passages that Table 1's HippoRAG / HippoRAG2 cells
    were evaluated on. HotpotQA's `edge_list.pkl` holds the same edges, but its pickled bytes differ.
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
    V4-472; LoCoMo's final run, plan B (`locomo_b.py`): the earlier plan A (`locomo_full.py`, N = 100)). `scripts/evaluate.py` runs the evaluation without it.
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
