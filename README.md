<p align="center"><img src="assets/logo.svg" alt="Zleap AI" width="220" /></p>

# SAG2

**English** | [简体中文](README-CN.md)

**SAG2: embedding-free multi-hop evidence retrieval.** SQLite FTS5, BM25 and JEV follow **question → passages → terms → new passages** at query time. Indexing builds a local lexical index. Agentic SAG2 and local reranking are optional extensions.

| Method to reproduce | Documentation and code |
|---|---|
| **SAG2**: BM25, JEV and term expansion | This README and `scripts/` |
| **Original SAG paper**: events, entities and graph retrieval | **[Original SAG reproduction guide](https://github.com/Zleap-AI/SAG)**; a separate repository |

[Original SAG paper](https://arxiv.org/abs/2606.15971) · [SAG project](https://github.com/Zleap-AI/SAG) · [Results and provenance](results/README.md)

**Contents**

- **SAG2**
  - [Benchmark Score Reproduction](#benchmark-score-reproduction)
  - [Method Figures](#method-figures)
  - [Quick Start](#quick-start)
  - [Datasets](#datasets)
  - [Retrieval Configuration](#retrieval-configuration)
  - [Outputs and Resume](#outputs-and-resume)
  - [Common Scripts](#common-scripts)
- **Extensions**
  - [Agentic SAG2](#agentic-sag2)
  - [Local Reranking](#local-reranking)
  - [Run External Methods](https://github.com/Zleap-AI/SAG)
- **Code and Reproduction**
  - [Documentation](#documentation)
  - [Repository Layout](#repository-layout)
  - [Reproduction Notes and Ablations](#reproduction-notes-and-ablations)
  - [Original SAG Paper Readers](#original-sag-paper-readers)
  - [Indexing and Cost](#indexing-and-cost)
  - [Indexes and Evaluation Settings](#indexes-and-evaluation-settings)
  - [Offline Verification](#offline-verification)

## Benchmark Score Reproduction

SAG2 was evaluated on **1,000 questions each** from MuSiQue, 2WikiMultiHopQA and HotpotQA. R@10 is **86.62%, 97.43% and 99.00%**, respectively. EnterpriseRAG-Bench covers **511,962 source documents**, with document R@5 of **77.16%** (R@10 81.12%) over 470 labeled questions.

The paper's main table is below; see the [evaluation settings](#indexes-and-evaluation-settings) for its configuration. Values are percentages; bold denotes the column maximum. R@k is the mean fraction of labeled evidence recovered in the first k deduplicated results; AE@k is the fraction of questions with all evidence recovered. **R@k reports evidence recall.**

<table>
  <thead>
    <tr><th rowspan="2">Method</th><th colspan="4">MuSiQue</th><th colspan="4">2WikiMultiHopQA</th><th colspan="4">HotpotQA</th></tr>
    <tr><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th></tr>
  </thead>
  <tbody>
    <tr><th colspan="13">Lexical and dense retrieval</th></tr>
    <tr><td>BM25</td><td align="right">28.71</td><td align="right">37.50</td><td align="right">47.66</td><td align="right">54.50</td><td align="right">40.10</td><td align="right">57.93</td><td align="right">67.05</td><td align="right">71.50</td><td align="right">39.75</td><td align="right">57.95</td><td align="right">74.40</td><td align="right">86.90</td></tr>
    <tr><td>Contriever</td><td align="right">24.50</td><td align="right">33.54</td><td align="right">45.32</td><td align="right">53.58</td><td align="right">34.40</td><td align="right">48.60</td><td align="right">59.25</td><td align="right">65.20</td><td align="right">39.30</td><td align="right">57.45</td><td align="right">74.85</td><td align="right">82.75</td></tr>
    <tr><th colspan="13">Large embedding models</th></tr>
    <tr><td>BGE-Large-EN-v1.5</td><td align="right">29.42</td><td align="right">41.68</td><td align="right">56.32</td><td align="right">64.08</td><td align="right">41.48</td><td align="right">62.28</td><td align="right">69.83</td><td align="right">73.75</td><td align="right">45.45</td><td align="right">76.20</td><td align="right">89.20</td><td align="right">93.35</td></tr>
    <tr><td>GTE-Qwen2-7B</td><td align="right">35.19</td><td align="right">48.06</td><td align="right">61.92</td><td align="right">70.80</td><td align="right">43.45</td><td align="right">65.58</td><td align="right">74.18</td><td align="right">78.63</td><td align="right">46.40</td><td align="right">73.95</td><td align="right">88.45</td><td align="right">93.55</td></tr>
    <tr><td>GritLM-7B</td><td align="right">34.86</td><td align="right">50.70</td><td align="right">66.22</td><td align="right">75.19</td><td align="right">41.85</td><td align="right">66.23</td><td align="right">75.62</td><td align="right">79.40</td><td align="right">46.40</td><td align="right">81.15</td><td align="right">93.40</td><td align="right">97.20</td></tr>
    <tr><td>NV-Embed-v2</td><td align="right">34.02</td><td align="right">51.08</td><td align="right">68.84</td><td align="right">77.27</td><td align="right">43.23</td><td align="right">68.93</td><td align="right">77.00</td><td align="right">80.75</td><td align="right">46.90</td><td align="right">85.55</td><td align="right">95.25</td><td align="right">97.70</td></tr>
    <tr><th colspan="13">Structure-enhanced retrieval</th></tr>
    <tr><td>HippoRAG 2</td><td align="right">30.65</td><td align="right">49.52</td><td align="right">65.13</td><td align="right">73.76</td><td align="right">42.38</td><td align="right">76.55</td><td align="right">90.35</td><td align="right">93.40</td><td align="right">44.40</td><td align="right">78.35</td><td align="right">94.35</td><td align="right">97.15</td></tr>
    <tr><td>SAG (Ours)</td><td align="right"><strong>36.82</strong></td><td align="right"><strong>63.62</strong></td><td align="right">80.36</td><td align="right">83.37</td><td align="right"><strong>43.81</strong></td><td align="right">83.93</td><td align="right">93.34</td><td align="right">93.57</td><td align="right">47.80</td><td align="right">91.55</td><td align="right">96.50</td><td align="right">97.70</td></tr>
    <tr><td><strong>SAG2 (Ours)</strong></td><td align="right">34.30</td><td align="right">62.18</td><td align="right"><strong>80.68</strong></td><td align="right"><strong>86.62</strong></td><td align="right">43.55</td><td align="right"><strong>85.50</strong></td><td align="right"><strong>97.35</strong></td><td align="right"><strong>97.43</strong></td><td align="right"><strong>48.30</strong></td><td align="right"><strong>93.60</strong></td><td align="right"><strong>98.45</strong></td><td align="right"><strong>99.00</strong></td></tr>
  </tbody>
</table>

BM25 uses the paper's fixed lexical reference; cited baselines and provenance are in [main table data](results/paper/main-results.json). These are fixed development subsets; MuSiQue has 518 two-hop, 316 three-hop and 166 four-hop questions and was used for method development. Enterprise results are shown below. [Ablations](#reproduction-notes-and-ablations) and Agentic results are reported in later sections.

EnterpriseRAG-Bench contains 511,962 source documents. The table reports document R@10 (%) on the 470 labeled questions. SAG2 was run with the `legacy-boundaries-v0` chunker at `--chunk-chars 1000`, JEV version jev-1.14 and concurrency 10. "BM25, same run" is the initial BM25 ranking that the same run records on the same index, before any JEV scoring.

| Question type | n | BM25† | Vector† | Bash Agent† | BM25, same run | **SAG2 (Ours)** |
| --- | --- | --- | --- | --- | --- | --- |
| Basic retrieval | 175 | 77.7 | 48.6 | 61.7 | 76.00 | 89.71 |
| Semantic retrieval | 125 | 43.2 | 24.8 | 29.6 | 38.40 | 56.80 |
| Within-document reasoning | 40 | 90.0 | 57.5 | 75.0 | 97.50 | 100.00 |
| Project-related | 40 | 65.5 | 49.2 | 43.2 | 58.52 | 79.14 |
| Constrained | 30 | 85.0 | 83.3 | 78.3 | 90.00 | 96.67 |
| Conflicting information | 20 | 82.5 | 55.0 | 72.5 | 87.50 | 90.00 |
| Completeness | 20 | 46.5 | 33.4 | 59.0 | 56.64 | 73.10 |
| Miscellaneous | 20 | 90.0 | 75.0 | 100.0 | 90.00 | 100.00 |
| Overall | 470 | 68.4 | 46.0 | 55.8 | 67.50 | 81.12 |

† Cited from the [dataset paper](https://arxiv.org/abs/2605.05253), not run here. Bash Agent returns a variable number of documents; every other column takes the first ten documents. Overall document R@5 is 77.16 for SAG2 and 59.66 for the same-run BM25. The commands are in the [EnterpriseRAG-Bench guide](docs/enterprise.md).

## Method Figures

![SAG2 indexing and retrieval](assets/sag2-workflow.png)

1. **Index source text.** Tokenize titles and text into SQLite FTS5; retain source identity, headings and term statistics. No embeddings or offline semantic extraction are required.
2. **Retrieve passages from the question.** BM25 returns up to 100 candidates. JEV `noul` scores whether each passage supplies necessary evidence for the original question and available context.
3. **Select terms from passages.** Up to 10 expansion seeds contribute up to 20 terms, using frequency, rarity, query context and JEV scores.
4. **Retrieve more evidence.** Search each term, interleave and deduplicate results, retain earlier evidence and score again. The default adds two expansion rounds.
5. **Return sources.** Sort by JEV score and term fusion score, then return the top ten.

JSON corpus text is treated as plain text by default; a supplied `path` selects Markdown or code parsing by its file extension. No generated annotations are added to source text. Gold answers and evidence labels are used only for evaluation. The algorithm, prompts and query optimizations are in [scripts/sag2.py](scripts/sag2.py). The original event/entity approach is documented in the [SAG project](https://github.com/Zleap-AI/SAG).

## Quick Start

Run the following commands from the repository root. Original SAG readers should instead follow the [SAG project](https://github.com/Zleap-AI/SAG), which has its own environment and dependencies.

### 1. Install

Requirements: Python **3.11+**, [uv](https://docs.astral.sh/uv/getting-started/installation/) and a C compiler. The SQLite scoring extension compiles on first use: Xcode Command Line Tools on macOS, GCC or Clang on Linux, or MSVC Build Tools on Windows. Default SAG2 needs no Docker, MySQL, Elasticsearch or GPU. Shell examples use Bash (Linux, macOS or WSL); in PowerShell, use Copy-Item for the configuration copy. Paper-control scripts currently require a Unix-like environment.

```bash
git clone https://github.com/Zleap-AI/SAG-Benchmark.git
cd SAG-Benchmark
uv sync --frozen
```

For an existing checkout, run the remaining SAG2 commands from the repository root, using `.venv/`.

The default install covers BM25 + JEV on every dataset. Other features need an optional extra, installed with `uv sync --frozen --extra <name>` (repeat `--extra` to combine several):

| Extra | Needed for |
|---|---|
| `langfuse` | `--langfuse-trace` |
| `crud` | `scripts/run_crud_judge.py` |
| `bge` | `--chunk-policy bge-tokens-v1` |
| `parquet` | `scripts/convert_decisionrag_datasets.py`, `scripts/materialize_enterprise_tier.py` |
| `paper-bm25` | `scripts/enterprise_paper_bm25.py` |
| `stem` | `--tokenizer anserini` |
| `ner` | `--name-extractor spacy` and `--tokenizer regex_stop`, `regex_clean` or `spacy`; also needs the `en_core_web_sm` model wheel |

Local reranking uses the dependency groups `local` and `local-mlx` instead (see [Local Reranking](#local-reranking)). The [configuration guide](docs/configuration.md) lists every environment variable.

### 2. Configure JEV

Create the configuration once, preserving an existing file:

```bash
test -f .env || cp .env.example .env
```

Set these values in `.env` at the repository root:

```dotenv
OPENROUTER_API_KEY=your_api_key
JEV_BASE_URL=https://openrouter.ai/api/alpha/decisions
JEV_MODEL=typesafe/jev-1.13
```

The key can be given as `OPENROUTER_API_KEY` or `JEV_API_KEY`; when both are set, `OPENROUTER_API_KEY` is used. The default answer type is `noul`. The paper runs recorded `typesafe/jev-1.13-20260917` as the returned model; provider versions may change, so check the model recorded in your own output. Keys are read from environment variables or `--env-file`, never passed as command-line arguments. `.env.example` also has sections for the optional features; fill in only the ones you use. To point the scripts at another JEV-compatible service, see the [configuration guide](docs/configuration.md).

### 3. Prepare Data and Indexes

```bash
# Download the missing files of the three paper datasets and index them; no model requests
uv run python scripts/run_sag2_benchmark.py --datasets paper --download --index-only
```

`--datasets paper` means `musique`, `2wikimultihopqa` and `hotpotqa`. `--datasets all`, the default, means the ten datasets of the [Datasets](#datasets) table other than `limit_*`. `--download` fetches only the three paper datasets; the other datasets must already be in `dataset/` (see [Datasets](#datasets)), otherwise the run exits with an error that lists each missing file and the script that generates it. An index with the same corpus and chunking configuration is reused. The terminal prints source count, chunk count and question count; the suite summary reports `indexed`. Indexes default to `.cache/sag2/`. Use `--dataset musique` to prepare only one dataset.

### 4. Run Ten Questions First

```bash
uv run python scripts/run_sag2_benchmark.py \
  --dataset musique --limit 10 --concurrency 10 \
  --output-dir output/sag2/musique-smoke
```

`--limit` changes the question count, not the corpus size. This step uses the Jev API. The terminal prints recall metrics; per-question results are in `output/sag2/musique-smoke/musique/details.jsonl`, with `metrics.json` in the same directory.

### 5. Run the Full Benchmarks

```bash
# The three paper datasets, 1,000 questions each
uv run python scripts/run_sag2_benchmark.py --datasets paper --concurrency 10

# Or choose specific datasets
uv run python scripts/run_sag2_benchmark.py \
  --datasets hotpotqa 2wikimultihopqa --concurrency 10
```

Add `--output-dir output/sag2/my-run` for an explicit destination; it must not already exist for a new run. Check dependencies, data and the small run before starting full evaluation. Leaving out `--datasets` runs all ten datasets and needs all of their files in `dataset/`.

### Code Defaults and the Reported Configuration

The commands above use the code defaults: `--chunk-chars 1200`, `--jev-payload-style stateful`, `--concurrency 10` and `JEV_MODEL=typesafe/jev-1.13`. The reported runs used other values for these settings:

| Result | Configuration |
|---|---|
| Main table, three datasets (MuSiQue R@10 86.62) | jev-1.13 |
| MuSiQue baseline of the ablations in the [reproduction guide](docs/reproduction.md): R@1/2/5/10 = 34.96 / 62.94 / 80.75 / 87.33, AE@10 70.7 | `--chunk-chars 2200 --jev-payload-style inline --concurrency 20`, jev-1.14; candidates 100, two expansion rounds and a last-round cap of 20 new candidates are the code defaults |
| EnterpriseRAG-Bench table | `legacy-boundaries-v0` chunker, `--chunk-chars 1000`, jev-1.14, concurrency 10 |

To reproduce the MuSiQue baseline, set `JEV_MODEL` to a jev-1.14 model and pass the options explicitly. Concurrency changes run time, not scores. Each ablation changes one setting of this baseline; the [reproduction guide](docs/reproduction.md) has the command for each one.

```bash
uv run python scripts/run_sag2_benchmark.py --dataset musique \
  --chunk-chars 2200 --jev-payload-style inline --concurrency 20 \
  --output-dir output/sag2/musique-baseline
```

## Datasets

| Dataset argument | Questions | Source passages / documents | Evaluation unit |
|---|---:|---:|---|
| `musique` | 1,000 | 11,656 | Supporting passage |
| `2wikimultihopqa` | 1,000 | 6,119 | Supporting passage |
| `hotpotqa` | 1,000 | 9,811 | Supporting passage |
| `crud_1doc` | 800 | 86,834 | Supporting passage |
| `crud_2docs` | 797 | 86,834 | Supporting passage |
| `crud_3docs` | 797 | 86,834 | Supporting passage |
| `multidoc2dial` | 4,496 | 35,659 | Supporting passage |
| `conditionalqa` | 271 | 69,195 | Supporting passage |
| `mtrag_cloud` | 188 | 72,439 | Supporting passage |
| `naturalquestions` | 3,610 | 2,681,511 | Supporting passage |
| `limit_full` | 1,000 | 50,000 | Supporting passage |
| `limit_small` | 1,000 | 46 | Supporting passage |
| `limit_small_synonyms` | 1,000 | 46 | Supporting passage |
| EnterpriseRAG-Bench, separate entry point | 470 labeled | 511,962 | Source document |

`--datasets paper` selects the first three rows and `--datasets all` the first ten; the three `limit_*` datasets run only when named, and EnterpriseRAG-Bench uses the separate entry point below.

**Where to get the files.** The author's HuggingFace page is <https://huggingface.co/XiaoGuaiLi>.

- [`XiaoGuaiLi/RAG-dataset`](https://huggingface.co/datasets/XiaoGuaiLi/RAG-dataset) holds the converted `<name>.json` and `<name>_corpus.json` of seven datasets (`musique`, `2wikimultihopqa`, `hotpotqa`, `multidoc2dial`, `conditionalqa`, `mtrag_cloud`, `naturalquestions`); download them into `dataset/` and they are ready to use.
- [`XiaoGuaiLi/ERrag-Corpus-growth`](https://huggingface.co/datasets/XiaoGuaiLi/ERrag-Corpus-growth) holds the 28 corpus tiers of EnterpriseRAG-Bench as `corpus.parquet` files plus `questions.jsonl`; `scripts/materialize_enterprise_tier.py` expands one tier into a directory that the index builder reads.

The three paper datasets can also be fetched by `--download` from the HippoRAG 2 release `osunlp/HippoRAG_2` at revision `5ec05b38deecc3318bb432c69865959c56058990`. CRUD's three splits carry literal gold titles (`news1`/`news2`/`news3`) that do not match the corpus titles, so recall is not meaningful there; those are scored by `scripts/run_crud_judge.py` (`NO_RECALL_DATASETS` in `run_sag2_benchmark.py`). The four DecisionRAG datasets (`multidoc2dial`, `conditionalqa`, `mtrag_cloud`, `naturalquestions`) can be rebuilt from source data with `scripts/convert_decisionrag_datasets.py`, CRUD with `scripts/convert_crud_dataset.py` and LIMIT with `scripts/convert_limit_dataset.py`. Sources, downloads and conversion commands are in the [dataset guide](docs/datasets.md); file formats and licenses are in [dataset/README.md](dataset/README.md).

### EnterpriseRAG-Bench

Download the official dataset ([`onyx-dot-app/EnterpriseRAG-Bench`](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench)) into a directory that contains `documents/`, `questions.jsonl` and `download_manifest.json`. Pass that directory as `--dataset-dir`, or export `SAG_ENTERPRISE_DIR` once and leave the option out; the variable is read from the shell environment only, so writing it in `.env` has no effect.

```bash
export SAG_ENTERPRISE_DIR=/path/to/EnterpriseRAG-Bench

# Build the full index; no model requests
uv run python scripts/build_enterprise_index.py \
  --chunk-policy legacy-boundaries-v0 --chunk-chars 1000 \
  --index-path .cache/sag2/enterprise-legacy-c1000.sqlite \
  --output-dir output/enterprise/index-legacy-c1000

# Evaluate the 470 labeled questions on that index
uv run python scripts/run_enterprise.py \
  --index-summary output/enterprise/index-legacy-c1000/summary.json \
  --output-dir output/enterprise/evaluation-legacy-c1000 --concurrency 10
```

`--chunk-policy legacy-boundaries-v0` (`scripts/chunking_legacy.py`) cuts at the paragraph, sentence or whitespace boundary nearest the target and never exceeds 120% of it; it is the policy of the Enterprise table above. Without these options the builder uses `desktop-sentences-v1` at 1,200 characters and writes `.cache/sag2/enterprise.sqlite` and `output/enterprise/index`. `run_enterprise.py` defaults to `--index-summary output/enterprise/index/summary.json` and `--output-dir output/enterprise/evaluation`, so pass both when the index is elsewhere. Its retrieval settings are fixed in the script (100 candidates, 10 seeds, two expansion rounds, 20 expansion terms, inline payload) and have no command-line options. `--concurrency` accepts 1 to 20.

The evaluator opens the index read-only and writes `progress.json`, `summary.json`, `questions.json`, per-question `qst_*.json` files and `requests/`. Repeating the same command reuses saved results; use a new output directory when changing models, data or settings. `run_enterprise.py` reads the JEV key, `JEV_BASE_URL` and `JEV_MODEL` from the env file, but `JEV_CONTEXT_BUDGET`, `JEV_QUESTION_LIMIT` and `JEV_COST_FIELD` only from the shell environment, so `export` those three. The 28-tier scaling study, the answer score and the paper-style BM25 baseline are covered in the [EnterpriseRAG-Bench guide](docs/enterprise.md).

## Retrieval Configuration

| Argument | Default | Purpose |
|---|---|---|
| `--mode` | `sag2` | `sag2`, `agentic` or `local` |
| `--dataset` / `--datasets` | `all` | `all` (ten datasets, used alone), `paper` (three), or any list of dataset names |
| `--dataset-dir` | `dataset/` | Directory holding `<name>_corpus.json` and `<name>.json` |
| `--download` | Off | Fetch missing files of the three paper datasets; other datasets are never downloaded |
| `--index-only` | Off | Prepare and validate indexes without model requests |
| `--limit` / `--offset` | All / `0` | Question range; corpus stays complete |
| `--concurrency` | `10` | Concurrent questions |
| `--jev-concurrency` | `JEV_MAX_CONCURRENCY` or `10` | Jev requests in flight across all questions |
| `--index-workers` | `8` | Index-building processes, separate from query concurrency |
| `--candidate-k` | `100` | Lexical candidates per round |
| `--seed-k` | `10` | Expansion seeds per round |
| `--expansions` / `--max-hops` | `2` for SAG2; `1` for Agentic | Additional rounds after the initial retrieval; 0 to 4 |
| `--expansion-term-limit` | `20` | Expansion terms per round |
| `--top-k` / `--k-list` | `10` / `1 2 5 10` | Output size and evaluation cutoffs |
| `--chunk-chars` | `1200` | Chunk target in UTF-16 units |
| `--chunk-policy` | `desktop-sentences-v1` | Chunking method. `bge-tokens-v1` cuts by BGE tokenizer token counts and needs `uv sync --extra bge`; each method keeps its own index |
| `--bge-body-tokens` | `410` | `bge-tokens-v1` only: body token budget per chunk |
| `--bge-overlap-tokens` | `100` | `bge-tokens-v1` only: overlap token budget |
| `--bge-content-tokens` | `510` | `bge-tokens-v1` only: overlap plus body token budget |
| `--jev-base-url` / `--jev-model` | `JEV_BASE_URL` / `JEV_MODEL` | Override the JEV endpoint and model of the env file |
| `--jev-question-type` | `noul` | `noul` reads a 0-1 score; `choice` reads the probability of the true option |
| `--timeout` | `300` | Seconds per model request |
| `--cache-dir` | `.cache/sag2` | SQLite index directory |
| `--output-dir` | Timestamped directory | Destination for a new run |
| `--resume` | Unset | Continue an existing run with its original settings |
| `--env-file` | `.env` at the repository root | Configuration file; `SAG_ENV_FILE`, exported in the shell, changes the default |

```bash
# One expansion round, still using 100 candidates and 10 seeds
uv run python scripts/run_sag2_benchmark.py \
  --dataset musique --limit 10 --expansions 1 --candidate-k 100 --seed-k 10

uv run python scripts/run_sag2_benchmark.py --help
```

Changing models, chunking or retrieval parameters changes the experiment. Match the model version, corpus, questions, chunking policy and metric units when comparing with published scores.

### Ablation and Replacement Options

Each option below changes one part of the pipeline. Commands and results are in the [reproduction guide](docs/reproduction.md).

| Argument | Default | What it changes |
|---|---|---|
| `--tokenizer` | `current` | Replaces the whole tokenization scheme; eight choices, each with its own index. `anserini` needs the `stem` extra; `regex_stop`, `regex_clean` and `spacy` need the `ner` extra |
| `--jev-payload-style` | `stateful` | How candidates are packed into a JEV request: `stateful` puts them in the shared state, `inline` writes each candidate's text into its own instruction |
| `--jev-criterion` | `necessity` | Scoring criterion: `relevance` judges topical relevance only; `no_entity_constraint` keeps necessity without the entity and relation constraints |
| `--jev-instruction-style` | `numbered` | Wording of the question under the stateful payload: `natural` uses one natural-language sentence |
| `--hop2-incoming-cap` | `20` | New candidates admitted to the scoring pool in the second expansion round |
| `--hop2-no-rescore-history` | Off | The last scoring round judges only new candidates; earlier candidates keep their previous scores |
| `--hop2-no-score-context` | Off | Evidence passages of the last scoring round carry no provisional scores |
| `--expansion-seed-query` | Off | Skips term selection: all deduplicated tokens of the top `--seed-k` seeds become the expansion query |
| `--name-extractor` | `regex` | How name phrases are extracted for expansion terms: `spacy` uses spaCy NER (`ner` extra) |
| `--first-stage` | `bm25` | `dense` takes the initial candidates from an embedding service and Elasticsearch kNN that you provide |
| `--expansion-retrieval` | `bm25` | `dense` retrieves each expansion term through the same embedding service and Elasticsearch index |
| `--scorer` | `jev` | Replaces JEV scoring with `embedding`, `qwen-chat` or `qwen-rank`; each needs its own service |
| `--agentic-search` | `sag2` | Search engine behind the Agentic tool: `bm25` or `dense` return results without JEV |

The dense options and the alternative scorers need services that this repository does not provide: an Elasticsearch vector index, an embedding service or a chat model. The required fields and variables are in `.env.example` and the [configuration guide](docs/configuration.md).

## Outputs and Resume

The following paths are relative to the repository root. Default output layout:

```text
output/sag2/<timestamp>/
├── summary.json
└── <dataset>/
    ├── config.json
    ├── details.jsonl
    ├── metrics.json
    ├── search_results.json
    ├── bm25_results.json
    └── requests/          # Agentic / local reranking modes
```

| File | Content and completion checks |
|---|---|
| `summary.json` | Final per-dataset summary; index-only runs report `indexed` |
| `config.json` | Model, settings, data and code hashes |
| `details.jsonl` | One completed question per line, with retrieval, metrics and usage |
| `metrics.json` | Final dataset metrics, all-evidence recall and usage |
| `search_results.json` | Final retrieved source text per question, for QA or analysis |
| `bm25_results.json` | Initial BM25 results for the same questions |
| `requests/` | Agentic and local request/response records for recovery |

```bash
# Reuse the original datasets, range, model and settings
uv run python scripts/run_sag2_benchmark.py \
  --dataset musique --limit 10 --concurrency 10 \
  --resume output/sag2/musique-smoke
```

Plain SAG2 resumes completed questions. Agentic and local modes also reuse successful identical requests. Plain SAG2 does not persist each Jev request separately for recovery, so an interrupted question may send its requests again. Keep different model/configuration runs in separate output directories. `config.json` records hashes of the data and source files, and `--resume` refuses to continue when any of them differs, so a run cannot be resumed after the code changes.

`metrics.json` records the Jev usage: `requests` (completed scoring requests), `judgments` (candidate passages sent to Jev), `input_tokens`, `output_tokens` and their sum `total_tokens`; the dataset summary print shows the first four. Per-question usage is in the `jev_usage` field of each `details.jsonl` line (`reranker_usage` in `--mode local`), whose `batches` keep the token count and model of every request. `run_sag2_badcase.py` writes the usage of its replay into the "JEV 用量" section of `sag2_badcase_summary.md`, including the rounds already scored for failed questions.

### Per-question retrieval traces (optional)

`--langfuse-trace` writes each question's retrieval process to [Langfuse](https://langfuse.com). One trace is split into spans: `hop{j}·retrieve` (terms and candidates of that round), `hop{j}·judge` (candidates Jev scored, their scores and evidence passages), `hop{j}·pool` (the candidate pool), and `gold{n}·situation` (which round each gold passage appeared in, its rank, and how reachable each of its title and body terms is). Recall metrics are recorded as trace scores. The trace id is derived from the dataset name, `--langfuse-run-tag` and the question id, so rerunning the same batch updates the same traces instead of adding new ones.

```bash
# Fill LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST in .env first
uv sync --extra langfuse
uv run --extra langfuse python scripts/run_sag2_benchmark.py --dataset musique --limit 10 \
  --langfuse-trace --langfuse-run-tag my-batch
```

Without the credentials or the langfuse package the flag is a no-op; retrieval and metrics do not change. Tracing only reads results that were already computed.

## Common Scripts

| Script | Purpose |
|---|---|
| `scripts/run_sag2_benchmark.py` | Indexing, SAG2, Agentic and local evaluation on the datasets of the table above |
| `scripts/build_enterprise_index.py` | Full Enterprise index construction |
| `scripts/run_enterprise.py` | Enterprise evaluation over an existing read-only index |
| `scripts/materialize_enterprise_tier.py` | Expand one tier's `corpus.parquet` into a directory the Enterprise index builder reads |
| `scripts/enterprise_source_recall.py` | Enterprise document-level and chunk-level recall, split into four groups by document source |
| `scripts/run_paper_controls.py` | MuSiQue paper controls, including model calls |
| `scripts/verify_paper_results.py` | Recalculate retained paper experiments, eight controls, and enterprise retrieval results |
| `scripts/verify_agentic_results.py` | Recompute the 3,000 retained Agentic question records |
| `scripts/verify_rerank_results.py` | Recompute the retained reranking results |
| `scripts/search_local.py` | Query a custom JSON corpus with local reranking |
| `scripts/run_sag2_badcase.py` | Rerun the questions whose Recall@10 is below 1 (or all questions with `--all-questions`), classify each missed gold and write `details.jsonl` |
| `scripts/analyze_sag2_badcase.py` | Reconstruct miss reasons from Langfuse traces without rerunning retrieval |
| `scripts/sweep_sag2_expansion.py` | Offline sweep of the expansion step: scoring formula, term budget and recall depth |
| `scripts/merge_runs.py` | Merge runs done in segments, or overlay rerun questions on a base run |
| `scripts/paired_difference.py` | Per-question difference between two runs with a bootstrap 95% interval |
| `scripts/metrics_by_hops.py` | Recall@k split by the hop count of the question |
| `scripts/jev_timing.py` | Measured time, conversion parameters and converted time; subcommands `musique`, `enterprise`, `formula` |
| `scripts/replay_local_timing.py` | Replay and time the local retrieval steps of a run, without model requests |

The current SAG2 entry points return evidence. The original SAG upload, answer-generation and LLM Judge workflows are preserved separately in the [SAG project](https://github.com/Zleap-AI/SAG).

Every script in `scripts/`, with its inputs, outputs and required arguments, is listed in [scripts/README.md](scripts/README.md).

## Agentic SAG2

**Optional extension.** An LLM retains the original question and retrieval history, calls SAG2 as a tool, decides when to search or stop, and ranks the final ten passages. It adds no generated text at index time.

The retained results over 1,000 questions per dataset are below. MuSiQue reaches **92.20% R@5**, a gain of 11.53 percentage points over a single SAG2 run using unrounded values, and **95.39% R@10**. R@5 is 99.88% on 2WikiMultiHopQA and 99.30% on HotpotQA.

<table>
  <thead>
    <tr><th rowspan="2">Method</th><th colspan="4">MuSiQue</th><th colspan="4">2WikiMultiHopQA</th><th colspan="4">HotpotQA</th></tr>
    <tr><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th></tr>
  </thead>
  <tbody>
    <tr><td>SAG2</td><td align="right">34.30</td><td align="right">62.18</td><td align="right">80.68</td><td align="right">86.62</td><td align="right">43.55</td><td align="right">85.50</td><td align="right">97.35</td><td align="right">97.43</td><td align="right">48.30</td><td align="right">93.60</td><td align="right">98.45</td><td align="right">99.00</td></tr>
    <tr><td><strong>Agentic SAG2</strong></td><td align="right"><strong>38.21</strong></td><td align="right"><strong>71.99</strong></td><td align="right"><strong>92.20</strong></td><td align="right"><strong>95.39</strong></td><td align="right"><strong>44.08</strong></td><td align="right"><strong>88.00</strong></td><td align="right"><strong>99.88</strong></td><td align="right"><strong>99.88</strong></td><td align="right"><strong>49.10</strong></td><td align="right"><strong>96.45</strong></td><td align="right"><strong>99.30</strong></td><td align="right"><strong>99.65</strong></td></tr>
  </tbody>
</table>

Evaluation settings: `gpt-6.1-sol`, `high` reasoning, one expansion per SAG2 call, at most three tool calls per question, 20 passages returned per call and 10 final passages.

**Where the scores come from.** The retained scores were produced by the Codex CLI calling SAG2 as a native MCP tool; [`results/agentic/provenance.json`](results/agentic/provenance.json) records this as `"evaluation_harness": "Native MCP (Codex CLI)"`. The `--mode agentic` entry point in this repository calls a model API directly and needs no Codex account or CLI, but the retained scores were not produced through it. A run through this entry point is therefore a new run, and its scores can differ from the table. `scripts/verify_agentic_results.py` recomputes the table from the retained question records without model calls.

```dotenv
LLM_API_KEY=your_llm_key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-6.1-sol
LLM_API=responses
LLM_REASONING_EFFORT=high
```

```bash
uv run python scripts/run_sag2_benchmark.py --mode agentic \
  --dataset musique --limit 10 --expansions 1 --max-tool-calls 3 --return-k 20
```

Configure `--llm-model`, `--llm-base-url`, `--llm-api responses|chat`, `--llm-api-key-env` and `--reasoning-effort`; without them the values come from `LLM_MODEL`, `LLM_BASE_URL`, `LLM_API`, `LLM_API_KEY` and `LLM_REASONING_EFFORT`. `--max-tool-calls` defaults to 6 and `--return-k` to 20. The provider must support the selected tool-calling format. See the [Agentic guide](docs/agentic.md) and the [retained results](results/agentic/README.md) for configuration, tokens and costs.

## Local Reranking

**Optional extension.** Replace each Jev scoring round with a local model while keeping BM25, term expansion and the final score ordering. After preparing weights and data, queries can run offline.

The results below cover 1,000 questions per dataset. The reranker rows were scored through a hosted rerank API, not with local weights, and the two-expansion reranker rows were run with a final diversity reordering of the top ten that has since been removed from the code, so the current repository cannot reproduce those rows exactly.

<table>
  <thead>
    <tr><th rowspan="2">Method</th><th colspan="4">MuSiQue</th><th colspan="4">2WikiMultiHopQA</th><th colspan="4">HotpotQA</th></tr>
    <tr><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th></tr>
  </thead>
  <tbody>
    <tr><td>BM25</td><td align="right">28.71</td><td align="right">37.50</td><td align="right">47.66</td><td align="right">54.50</td><td align="right">40.25</td><td align="right">58.18</td><td align="right">67.08</td><td align="right">71.58</td><td align="right">39.75</td><td align="right">58.05</td><td align="right">74.45</td><td align="right">86.95</td></tr>
    <tr><td>SAG2 + Jev（paired control）</td><td align="right">34.24</td><td align="right">62.34</td><td align="right">80.59</td><td align="right">86.61</td><td align="right">43.55</td><td align="right">85.50</td><td align="right">97.35</td><td align="right">97.43</td><td align="right">48.30</td><td align="right">93.60</td><td align="right">98.45</td><td align="right">99.00</td></tr>
    <tr><td>SAG2 + Jina（two expansions）</td><td align="right">31.03</td><td align="right">50.38</td><td align="right">65.61</td><td align="right">72.13</td><td align="right">43.10</td><td align="right">70.15</td><td align="right">80.80</td><td align="right">86.95</td><td align="right">46.75</td><td align="right">85.55</td><td align="right">94.35</td><td align="right">97.00</td></tr>
  </tbody>
</table>

<details>
<summary>MuSiQue model and pipeline ablations</summary>

| MuSiQue ablation | R@1 | R@2 | R@5 | R@10 | AE@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 28.71 | 37.50 | 47.66 | 54.50 | 17.50 |
| BM25＋Qwen single scoring round | 31.66 | 45.44 | 60.17 | 66.88 | 32.50 |
| BM25＋Jina single scoring round | 35.01 | 52.18 | 63.04 | 67.43 | 34.70 |
| SAG2＋Qwen two expansions | 22.64 | 34.75 | 55.55 | 71.61 | 44.60 |
| SAG2＋Qwen 0.6B two expansions | 25.67 | 40.81 | 62.54 | 74.18 | 48.40 |
| SAG2＋Jina two expansions | 31.03 | 50.38 | 65.61 | 72.13 | 43.80 |
| SAG2＋Jev baseline | 34.24 | 62.34 | 80.59 | 86.61 | 69.00 |

Single-round runs use the original query and standard relevance instructions. Two-expansion runs use SAG2 evidence instructions and context, so these comparisons change both pipeline and prompts. `qwen3-rerank` and Qwen 0.6B are distinct models.
</details>

```bash
# Prepare dependencies and pinned weights while online
uv sync --frozen --group local
uv run --group local hf download Qwen/Qwen3-Reranker-0.6B \
  --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 --local-dir models/qwen3-reranker-0.6b

# Run ten questions offline once data and weights are ready
uv run --offline --group local python scripts/run_sag2_benchmark.py \
  --mode local --reranker qwen --model-path models/qwen3-reranker-0.6b \
  --dataset musique --limit 10 --expansions 2 --concurrency 10
```

The `hf download` command above needs `huggingface_hub`, which is not a project dependency; install it separately with `uv pip install huggingface_hub`.

Available backends include Qwen Transformers, Jina Transformers and Jina MLX on Apple Silicon; `--backend http` scores through an HTTP `/rerank` service that you provide (`RERANK_BASE_URL`). Qwen weights use Apache-2.0; Jina uses CC BY-NC 4.0 and requires additional permission for commercial use. See the [local reranking guide](docs/local-rerank.md) for custom corpora, memory, batch sizes and full ablations.

## Documentation

| Document | Content |
|---|---|
| [docs/datasets.md](docs/datasets.md) | Data sources, downloads and conversion scripts |
| [docs/reproduction.md](docs/reproduction.md) | Commands for the main experiments and each ablation; result summary scripts |
| [docs/enterprise.md](docs/enterprise.md) | EnterpriseRAG-Bench: full corpus, 28 tiers, answer score, paper-style BM25 |
| [docs/configuration.md](docs/configuration.md) | `.env`, every environment variable, using another scoring service |
| [docs/agentic.md](docs/agentic.md) | Agentic SAG2 |
| [docs/local-rerank.md](docs/local-rerank.md) | Local reranking |
| [scripts/README.md](scripts/README.md) | Index of every script |
| [dataset/README.md](dataset/README.md) | Dataset file formats and licenses |
| [results/README.md](results/README.md) | Retained result records and how to recompute them (in Chinese) |
| [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) | Development setup and change history (in Chinese) |

## Repository Layout

```text
SAG-Benchmark/                  # this repository
├── README.md / README-CN.md    # English and Chinese docs
├── CHANGELOG.md / CONTRIBUTING.md / CODE_OF_CONDUCT.md / SECURITY.md
├── CITATION.cff / LICENSE / NOTICE
├── pyproject.toml / uv.lock / requirements.txt / .env.example
├── .github/                    # CI workflow, issue and pull request templates
├── scripts/                    # every module and entry point; index in scripts/README.md
├── prompts/                    # SAG2 and Agentic prompts
├── tests/                      # pytest suite
├── dataset/                    # dataset files go here; only the README files are tracked
├── datasets_enterprise_frozen/ # frozen EnterpriseRAG-Bench tier split and reference results (tracked)
├── docs/                       # datasets, reproduction, enterprise, configuration, agentic, local-rerank
├── assets/                     # logo and figures
├── results/                    # retained paper / Agentic / rerank result records (tracked)
├── output/                     # run artifacts, created at run time (gitignored)
└── .cache/sag2/                # SQLite indexes, created at run time (gitignored)
```

This repository contains the SAG2 project only. The original SAG implementation lives in the separate [SAG project](https://github.com/Zleap-AI/SAG); it has its own environment, dataset and output paths.

## Reproduction Notes and Ablations

The commands for each ablation, and the list of reported experiments whose code is no longer in the repository, are in the [reproduction guide](docs/reproduction.md).

### Original SAG Paper Readers

Original SAG stores passages, events and entities, links evidence through shared entities, and combines SQL, dense retrieval and LLM selection. Its paper implementation uses MySQL/Elasticsearch, BGE-Large-EN-v1.5 and Qwen3.6-Flash. SAG2 keeps query-time evidence expansion while using a lexical index and JEV scoring.

Start with the [SAG project](https://github.com/Zleap-AI/SAG): install, initialize storage, upload, retrieve, generate answers, run Judge and reproduce ablations. The original code and documentation retain the BGE-Large-EN-v1.5 / Qwen3.6-Flash configuration. SAG2 Jev settings do not replace it. Check legacy Docker container names, ports and volumes if services already exist.

### Indexing and Cost

| MuSiQue index and cost | Paper record |
|---|---:|
| Source passages / indexed units | 11,656 / 11,656 |
| Index construction | 2.36 seconds |
| SQLite file | 25.87 MiB |
| Offline model calls / cost | 0 / USD 0 |
| Model cost / 100 questions | USD 0.433769 |
| Model cost / 1,000 questions | USD 4.326379 |

Construction time is the median of three builds on Apple M4 Pro, 64 GiB, eight processes. It includes tokenization, index writes, statistics and query initialization; it excludes imports, corpus loading and validation, and does not clear the OS file cache. Costs are the amounts reported in the API responses of the paper run and exclude compute rental and answer generation. See [paper data](results/paper/).

<details>
<summary>Full MuSiQue controlled experiments, 1,000 questions each</summary>

| Method | R@1 | R@2 | R@5 | R@10 | AE@5 | AE@10 |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 | 28.71 | 37.50 | 47.66 | 54.50 | 12.20 | 17.50 |
| BM25+JEV (H=0) | 31.13 | 46.79 | 60.78 | 67.93 | 26.60 | 36.00 |
| SAG2 (Ours), H=1 | 34.35 | 61.44 | 77.89 | 83.36 | 54.60 | 63.10 |
| SAG2 (Ours), H=2 | 34.30 | 62.18 | 80.68 | 86.62 | 59.00 | 69.50 |
| BM25+JEV，matched budget | 30.64 | 46.58 | 61.57 | 69.82 | 29.10 | 39.60 |
| SAG2 (Ours)，without context | 31.20 | 48.04 | 66.32 | 76.25 | 37.20 | 52.20 |
| Lexical expansion, final JEV only | 31.23 | 45.43 | 57.17 | 61.34 | 25.50 | 29.60 |
| RM3 | 21.79 | 28.50 | 39.69 | 47.83 | 9.80 | 15.70 |
| RM3+final JEV | 30.88 | 45.76 | 60.19 | 66.93 | 29.80 | 37.20 |
| GAR-BM25+final JEV | 30.91 | 48.61 | 64.63 | 73.11 | 34.70 | 46.10 |

H counts expansion rounds after initial retrieval; H0/H1/H2 come from the same run. The matched-budget control matches passage judgments, not tokens or cost. [Control data](results/paper/controlled-study.json) · [Analysis](results/paper/controlled-analysis.json)
</details>

### Indexes and Evaluation Settings

The default chunk policy `desktop-sentences-v1` (`scripts/chunking.py`) splits text into whole sentences and packs them into chunks. The target, `--chunk-chars`, defaults to 1,200 UTF-16 units and is a soft limit: a sentence is never cut, so a sentence longer than the target becomes one oversized chunk. With a target of 160 or more, each chunk also starts with up to 80 units of trailing sentences from the previous chunk under the same heading. Indexes store source ranges and no LLM annotations. At the default target the MuSiQue corpus of 11,656 passages yields 12,125 chunks; at `--chunk-chars 2200` it yields 11,656, one per passage.

The index signature includes the corpus fingerprint, the index schema, the chunk policy and target, and any non-default tokenizer. Matching configurations reuse an index; any other configuration builds its own file under `--cache-dir`. Changing chunking changes candidate boundaries and scores. The Enterprise reader rejects an index whose schema differs from the current one; rebuild it with `scripts/build_enterprise_index.py`.

### Offline Verification

Run these commands from the repository root. The three `verify_*` scripts make no model requests; they need the three paper datasets in `dataset/` (step 3 of the Quick Start), because they check the retained records against the corpus and question files.

```bash
uv run python scripts/verify_paper_results.py
uv run python scripts/verify_agentic_results.py
uv run python scripts/verify_rerank_results.py
uv run pytest -q
uv run ruff check scripts tests
```

Paper verification requires the three question files (`musique.json`, `2wikimultihopqa.json`, and `hotpotqa.json`) from HippoRAG 2 revision `5ec05b38deecc3318bb432c69865959c56058990`. It reads `dataset/` by default; use `--dataset-dir /path/to/dataset` to reuse existing data. The script uses the Python standard library, recalculates retained results offline, and updates `results/verification.json`. Its scope is the retained paper runs. Evaluating the current algorithm requires a separate benchmark run.

A JEV request that returns HTTP 499 is retried without limit; other temporary failures such as 500 and timeouts are retried a bounded number of times. What each retained result directory contains is described in [results/README.md](results/README.md).
