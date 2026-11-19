# EnterpriseRAG-Bench: reproducing every experiment

**English** | [简体中文](enterprise-CN.md)

This page gives the commands for every EnterpriseRAG-Bench experiment in this repository: full-corpus retrieval recall, the 28-tier corpus ladder, answer scoring, the BM25 baseline of the paper *BM25 Wins at Scale*, and the tokenizer comparison on the smallest tier. All commands are run from the repository root.

**Contents**

1. [Overview](#1-overview)
2. [Preparing the data](#2-preparing-the-data)
3. [Full-corpus retrieval recall (baseline)](#3-full-corpus-retrieval-recall-baseline)
4. [The 28-tier corpus ladder](#4-the-28-tier-corpus-ladder)
5. [Answer scoring](#5-answer-scoring)
6. [Reproducing the paper's BM25](#6-reproducing-the-papers-bm25)
7. [Changing the tokenizer on the smallest tier](#7-changing-the-tokenizer-on-the-smallest-tier)
8. [Usage and timing](#8-usage-and-timing)
9. [Limits and notes](#9-limits-and-notes)

## 1. Overview

EnterpriseRAG-Bench is a corpus of about 510,000 documents of a simulated company (511,962 source files) with 500 questions. 470 questions list the documents that support the answer (`expected_doc_ids`); the other 30 (`high_level` and `info_not_found`) have none.

- **What is measured.** Recall is counted per document: of a question's supporting documents, the share that appears among the first k retrieved documents. Only the 470 labeled questions are scored.
- **How SAG2 gets documents.** SAG2 indexes and retrieves chunks. The ranked chunks are mapped back to their documents, repeated documents are dropped keeping the best-ranked chunk, and the first 10 documents are kept.
- **Two rankings per run.** Every run of `run_enterprise.py` reports `sag2` (the final SAG2 ranking) and `bm25` (the round-0 BM25 ranking from the same index, before any JEV call). This page calls the second one "same-run BM25".
- **Fixed retrieval parameters.** `run_enterprise.py` has no command-line options for the retrieval parameters. They are fixed in the script: 100 initial candidates, 10 seed passages, 2 expansion rounds, 20 expansion terms, and the `inline` way of building JEV requests (each candidate's text goes into its own question of the request).

Scripts used on this page:

| Script | What it does | Calls a model |
|---|---|---|
| `scripts/build_enterprise_index.py` | Builds and verifies an index | no |
| `scripts/run_enterprise.py` | Retrieval and document recall on one index | JEV |
| `scripts/prepare_enterprise_tiers.py` | Writes the document list of each tier from the upstream corpus | no |
| `scripts/run_enterprise_tiers.py` | Builds and evaluates several tiers in sequence | JEV |
| `scripts/summarize_enterprise_tiers.py` | Collects per-tier results into one CSV | no |
| `scripts/materialize_enterprise_tier.py` | Expands one tier's parquet file into a directory | no |
| `scripts/enterprise_paper_bm25.py` | The paper's BM25 on one tier | no |
| `scripts/enterprise_combined_judge.py` | Reader answers, then judge scores | reader and judge |
| `scripts/enterprise_source_recall.py` | Recall split by where the supporting documents come from | no |
| `scripts/jev_timing.py enterprise` | Measured and converted timing | no |

The JEV key, endpoint and model are read from the env file or the process environment; see [configuration.md](configuration.md).

## 2. Preparing the data

There are two routes. Route A starts from the upstream release and is required for the full-corpus experiment. Route B downloads one tier that is already cut and is the shortest way to a tier experiment.

### Route A: the upstream release

Upstream is [`onyx-dot-app/EnterpriseRAG-Bench`](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) (code and release files at <https://github.com/onyx-dot-app/EnterpriseRAG-Bench>). The scripts here read the corpus as one text file per document, named `<dsid>__<slug>.txt`, which is how the upstream document archives name their files. This repository has no script that converts the upstream parquet files into that layout.

Arrange the local directory like this:

```
/path/to/EnterpriseRAG-Bench/
├── documents/               one <dsid>__<slug>.txt per document
├── questions.jsonl          the 500 questions
├── download_manifest.json   needed only for the full-corpus index
└── scaffolds/               needed only for the tier ladder and the paper's BM25
```

Which script needs which part:

| Script | `documents/` | `questions.jsonl` | `download_manifest.json` | `scaffolds/` |
|---|:---:|:---:|:---:|:---:|
| `build_enterprise_index.py` without `--documents-jsonl` | yes (subdirectories allowed) | yes | yes | no |
| `build_enterprise_index.py --documents-jsonl` | yes | yes | no | yes, if the list contains the two background documents |
| `run_enterprise.py` | yes (the index reads chunk text from these files) | yes | no | same as the index |
| `prepare_enterprise_tiers.py` | yes (files directly in `documents/`, no subdirectories) | yes | no | yes |
| `enterprise_paper_bm25.py` | no | yes | no | yes |
| `enterprise_combined_judge.py` | yes with `--context document` | yes | no | same as the index |

`questions.jsonl` is the file of that name in the upstream repository (sha256 `f9524b91…` at commit `d36685e2…`, recorded in `datasets_enterprise_frozen/benchmark_source.json`).

`download_manifest.json` is a small JSON file that describes the download. Neither this repository nor its scripts create it; write it after extracting the documents. `build_enterprise_index.py` reads two fields from it:

```json
{"release": "<name of the upstream release you downloaded>", "extraction": {"documents": 511962}}
```

`extraction.documents` must equal the number of `.txt` files under `documents/`, otherwise the build stops. `release` is copied into the index's `config.json`.

`scaffolds/` holds the two company background documents that belong to the smallest tier but are not part of `documents/`. Take them from the upstream repository at the pinned commit and rename them:

| Upstream file | Local name under `scaffolds/` | sha256 |
|---|---|---|
| `generated_data/company_overview.md` | `__scaffold_company_overview__company-overview.txt` | `a889c45be24c8075c605e83771e704a437ccf60b33d4841f1dec7185333168d2` |
| `generated_data/initiatives.md` | `__scaffold_initiatives__initiatives.txt` | `b65f6fdc8956accb7266cfc7c2b2f72897bcb0995843e40bdc38d09c43199625` |

`prepare_enterprise_tiers.py` checks both sha256 values and stops if they differ.

Every enterprise script takes the directory through `--dataset-dir`. If the option is omitted, the value of the environment variable `SAG_ENTERPRISE_DIR` is used:

```bash
export SAG_ENTERPRISE_DIR=/path/to/EnterpriseRAG-Bench
```

`SAG_ENTERPRISE_DIR` is read from the process environment only; a line in `.env` has no effect.

### Route B: the 28 tiers published by the authors

[`XiaoGuaiLi/ERrag-Corpus-growth`](https://huggingface.co/datasets/XiaoGuaiLi/ERrag-Corpus-growth) holds one complete corpus per tier at `tiers/tier_XX_N<documents>/corpus.parquet`, plus `questions.jsonl`. Download one tier, expand it, and build its index:

```bash
uv sync --extra parquet

hf download XiaoGuaiLi/ERrag-Corpus-growth --repo-type dataset \
  --include "tiers/tier_01_N1144/*" "questions.jsonl" \
  --local-dir /path/to/enterprise-tiers

uv run python scripts/materialize_enterprise_tier.py \
  --parquet /path/to/enterprise-tiers/tiers/tier_01_N1144/corpus.parquet \
  --questions /path/to/enterprise-tiers/questions.jsonl \
  --out-dir /path/to/enterprise-tier-1144

uv run python scripts/build_enterprise_index.py \
  --dataset-dir /path/to/enterprise-tier-1144 \
  --documents-jsonl /path/to/enterprise-tier-1144/documents.jsonl \
  --chunk-policy legacy-boundaries-v0 --chunk-chars 1000 \
  --index-path .cache/sag2/<run>/enterprise-tier-1144.sqlite \
  --output-dir output/enterprise/<run>/1144/index
```

`materialize_enterprise_tier.py` writes three things into `--out-dir`: `documents/<filename>` (one text file per document, including the two background documents), `documents.jsonl` (one line per document with `dsid`, `path`, `sha256`, in parquet order) and a copy of `questions.jsonl`. It checks every row first and writes files only when all rows pass. The checks: the sha256 of `text` equals the `sha256` column; `filename` is a single file name that starts with `<dsid>__`; `dsid` and `filename` are not repeated; `position` increases row by row.

The expanded directory is then used as `--dataset-dir` for that tier in every later step.

**What has been verified.** Tier 1 (1,144 documents), built with the commands above, gives 1,143 indexed documents (one document is an exact duplicate of another and is skipped) and 7,633 chunks, chunk for chunk the same as the index behind the reported tier results. The other 27 tiers have the same format but have not been checked one by one.

## 3. Full-corpus retrieval recall (baseline)

The baseline uses the legacy chunker at 1,000 characters, the 1.14 version of the JEV model and concurrency 10. The code default for `JEV_MODEL` is `typesafe/jev-1.13`, so set `JEV_MODEL`, in the env file or in the shell, to the 1.14 model name of your judging service.

**Step 1: build the index.** No model is called.

```bash
uv run python scripts/build_enterprise_index.py \
  --dataset-dir /path/to/EnterpriseRAG-Bench \
  --chunk-policy legacy-boundaries-v0 --chunk-chars 1000 \
  --index-path .cache/sag2/enterprise-<run>.sqlite \
  --output-dir output/enterprise/<run>/index
```

`--index-workers` (default 8) sets the number of indexing processes. The script writes `config.json`, `documents.jsonl` (the index's document number for every source file), `progress.json` and, when the build and its checks succeed, `summary.json`. The checks are SQLite and FTS5 integrity, that every supporting document of every question is in the index, and that every skipped file is an exact duplicate (same title and same bytes) of an indexed one. The reference build indexed 510,650 of the 511,962 source files as 2,615,744 chunks in about 650 seconds with 6 processes; the index file is about 2 GB.

**Step 2: evaluate the 470 labeled questions.**

```bash
uv run python scripts/run_enterprise.py \
  --dataset-dir /path/to/EnterpriseRAG-Bench \
  --index-summary output/enterprise/<run>/index/summary.json \
  --output-dir output/enterprise/<run>/evaluation \
  --concurrency 10
```

`--concurrency` is the number of questions in progress at once (1 to 20, default 10). `--limit N` evaluates only the first N questions. Without `--index-summary` and `--output-dir` the script uses `output/enterprise/index/summary.json` and `output/enterprise/evaluation`.

**Step 3: read the results.** In `--output-dir`:

| File | Content |
|---|---|
| `summary.json` | Overall and per-question-type recall (`by_category`), JEV usage (`jev`), reported cost, HTTP status counts |
| `metrics_by_category.csv` | One row per question type and one `overall` row; columns `sag2_Recall@1/2/5/10` and `bm25_Recall@1/2/5/10` |
| `qst_<id>.json` | One file per question: the two document rankings, the trace of every retrieval round, JEV usage, `elapsed_ms` |
| `qst_<id>.error.json` | Written for a question that failed; removed when the question later succeeds |
| `requests/<id>/round_<n>/` | The request body, the response and one timing record per HTTP attempt |
| `config.json`, `questions.json`, `not_applicable.json`, `runtime.json`, `progress.json` | Run settings, a copy of the questions, the 30 unlabeled questions, process information, progress |

Running the same command again reuses finished questions and saved responses and only runs what is missing.

**Reference values** (document recall, %, 470 questions):

| | R@5 | R@10 |
|---|---:|---:|
| SAG2 | 77.16 | 81.12 |
| Same-run BM25 | 59.66 | 67.50 |

R@10 by question type:

| Question type (`question_type`) | Questions | SAG2 | Same-run BM25 |
|---|---:|---:|---:|
| Basic retrieval (`basic`) | 175 | 89.71 | 76.00 |
| Semantic retrieval (`semantic`) | 125 | 56.80 | 38.40 |
| Within-document reasoning (`intra_document_reasoning`) | 40 | 100.00 | 97.50 |
| Project-related (`project_related`) | 40 | 79.14 | 58.52 |
| Constrained (`constrained`) | 30 | 96.67 | 90.00 |
| Conflicting information (`conflicting_info`) | 20 | 90.00 | 87.50 |
| Completeness (`completeness`) | 20 | 73.10 | 56.64 |
| Miscellaneous (`miscellaneous`) | 20 | 100.00 | 90.00 |
| **Overall** | 470 | 81.12 | 67.50 |

The reference run used 1,427 JEV requests, 157,692 judgments and 70,366,833 input tokens.

### Comparing chunkers and chunk sizes

Two options of `build_enterprise_index.py` control chunking. Build one index per setting, each with its own `--index-path` and `--output-dir`, and evaluate each with the Step 2 command.

| `--chunk-policy` | Source file | How it cuts |
|---|---|---|
| `legacy-boundaries-v0` (the legacy chunker) | `scripts/chunking_legacy.py` | Cuts each chunk at the boundary nearest the target length, trying paragraph breaks first, then sentence punctuation, then whitespace. A boundary is accepted only between 80% and 120% of the target, so no chunk is longer than 120% of it. |
| `desktop-sentences-v1` (the default) | `scripts/chunking.py` | Splits text into whole sentences and packs sentences into chunks. The target, counted in UTF-16 code units, is a soft limit: a sentence is never cut, so a sentence longer than the target becomes an oversized chunk. With a target of 160 or more, a chunk also starts with up to 80 code units of trailing sentences from the previous chunk under the same heading. |

`--chunk-chars` is the target length (default 1,200). A third policy, `bge-tokens-v1`, is accepted by the option but was not used in the enterprise experiments.

Example for the default chunker at 2,200 characters:

```bash
uv run python scripts/build_enterprise_index.py \
  --dataset-dir /path/to/EnterpriseRAG-Bench \
  --chunk-policy desktop-sentences-v1 --chunk-chars 2200 \
  --index-path .cache/sag2/enterprise-<run>.sqlite \
  --output-dir output/enterprise/<run>/index
```

Reference values (470 questions, JEV 1.14, document recall in %):

| Chunker | `--chunk-chars` | JEV requests per question | JEV input tokens (millions) | SAG2 R@5 | SAG2 R@10 | Same-run BM25 R@5 |
|---|---:|---:|---:|---:|---:|---:|
| `desktop-sentences-v1` | 1,000 | 3.87 | 79.51 | 75.36 | 78.62 | 59.33 |
| `desktop-sentences-v1` | 1,100 | 4.24 | 84.21 | 75.80 | 79.07 | 60.69 |
| `desktop-sentences-v1` | 1,200 | 4.54 | 88.76 | 76.65 | 79.60 | 60.87 |
| `desktop-sentences-v1` | 2,200 | 6.00 | 128.56 | 78.25 | 80.87 | 63.20 |
| `legacy-boundaries-v0` (baseline) | 1,000 | 3.04 | 70.37 | 77.16 | 81.12 | 59.66 |

The two chunkers place boundaries differently, so the last row does not continue the size series of the first four rows.

## 4. The 28-tier corpus ladder

The ladder keeps the 500 questions fixed and grows the corpus from 1,144 to 511,959 documents. The split comes from the companion repository of the paper *BM25 Wins at Scale*; the files that define it are in `datasets_enterprise_frozen/`. The smallest tier holds every supporting document of every labeled question, so each tier can answer all 470 labeled questions. Tier N is the 1,144 documents of tier 1 plus the first N − 1,144 documents of a fixed order.

Document counts of the 28 tiers (also the value to pass as the tier size):

| Tier | Documents | Tier | Documents | Tier | Documents | Tier | Documents |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,144 | 8 | 5,568 | 15 | 27,097 | 22 | 131,876 |
| 2 | 1,434 | 9 | 6,980 | 16 | 33,970 | 23 | 165,327 |
| 3 | 1,798 | 10 | 8,750 | 17 | 42,587 | 24 | 207,263 |
| 4 | 2,254 | 11 | 10,970 | 18 | 53,389 | 25 | 259,837 |
| 5 | 2,826 | 12 | 13,753 | 19 | 66,932 | 26 | 325,746 |
| 6 | 3,543 | 13 | 17,241 | 20 | 83,909 | 27 | 408,373 |
| 7 | 4,441 | 14 | 21,614 | 21 | 105,193 | 28 | 511,959 |

Answer-score reference values exist for nine tiers: 1, 4, 9, 14, 17, 19, 22, 25 and 28 (1,144; 2,254; 6,980; 21,614; 42,587; 66,932; 131,876; 259,837; 511,959 documents). These are the tiers for which the paper reports BM25.

### Route A: three steps from the upstream corpus

**Step 1: write the document list of each tier.**

```bash
uv run python scripts/prepare_enterprise_tiers.py --dataset-dir /path/to/EnterpriseRAG-Bench
```

For each tier this writes `output/enterprise/tiers/<N>/documents.jsonl` (ordered, one line per document with `dsid`, `path`, `sha256`) and `tier.json`. `--tier N` (repeatable) writes only the named tiers; a tier whose list already exists is skipped. Before writing anything the script checks:

- the sha256 of `tier_sizes.json`, `bedrock_dsids.txt` and `ocean_order.txt.gz` in `datasets_enterprise_frozen/`;
- that the base set has 1,144 sorted, unique ids including the two background documents, that the remaining 510,815 ids are unique and disjoint from the base set, and that there are 28 tiers;
- that the hash of each tier's ordered id list and of its sorted id list equal the entries in `reference_checks.json`;
- that every id resolves to exactly one local file. Four ids exist as two local files each; the script fixes which one is used (the constant `LADDER_FILE`);
- that the two background documents are present under `scaffolds/` with the pinned sha256 (see [Route A in section 2](#route-a-the-upstream-release));
- that there are 500 questions, 470 of them labeled, naming 722 distinct supporting documents, all present in every tier.

The script computes the sha256 of every corpus file once and caches the result in `output/enterprise/tiers/local_content_hashes.json`.

**Step 2: build and evaluate tiers.**

```bash
uv run python scripts/run_enterprise_tiers.py \
  --dataset-dir /path/to/EnterpriseRAG-Bench \
  --only 1144 --only 2254 --only 6980 --only 21614 --only 42587 \
  --only 66932 --only 131876 --only 259837 --only 511959 \
  --chunk-policy legacy-boundaries-v0 --chunk-chars 1000 \
  --with-unlabeled --concurrency 10 \
  --output-root output/enterprise/<run> \
  --index-cache-dir .cache/sag2/<run>
```

For each tier the driver runs `build_enterprise_index.py --documents-jsonl …` and then `run_enterprise.py --tier <N>`, each as a separate process, so one tier's failure does not stop the others.

| Option | Meaning | Default |
|---|---|---|
| `--only N` | Run only this tier size; repeat for several | all 28 |
| `--chunk-policy`, `--chunk-chars`, `--tokenizer` | Passed to `build_enterprise_index.py` | the builder's defaults (`desktop-sentences-v1`, 1,200, `current`) |
| `--with-unlabeled` | After the labeled evaluation of a tier, also retrieve for the 30 unlabeled questions into `<N>/evaluation_unlabeled`. Needed for answer scoring. Skipped for a tier whose labeled evaluation failed. | off |
| `--output-root` | Where `<N>/index`, `<N>/evaluation` and `<N>/evaluation_unlabeled` go | `output/enterprise/tiers` |
| `--index-cache-dir` | Directory of the per-tier index files `enterprise-tier-<N>.sqlite` | `.cache/sag2` |
| `--concurrency` | Passed to `run_enterprise.py` | 10 |
| `--env-file` | Passed to `run_enterprise.py` | `.env` in the repository root |
| `--skip-build` | Evaluate only; the tier indexes must exist | off |
| `--skip-eval` | Build only | off |

Three things to know:

- The driver always reads the document lists from `output/enterprise/tiers/<N>/documents.jsonl`, whatever `--output-root` is. A tier without a list is skipped.
- The driver always appends its progress to `output/enterprise/tiers/driver.log` and one status line per step to `output/enterprise/tiers/status.jsonl`, whatever `--output-root` is. The output of each evaluation goes to `<output-root>/<N>/evaluation.log`.
- The index file name depends only on the tier size. To keep indexes of different chunkers or tokenizers side by side, give each setting its own `--index-cache-dir` and `--output-root`. Building a different setting onto an existing index file rebuilds that file in place.

**Step 3: collect the results.**

```bash
uv run python scripts/summarize_enterprise_tiers.py \
  --tiers-dir output/enterprise/<run> \
  --output output/enterprise/<run>/scaling_summary.csv
```

This writes one row per tier whose evaluation is complete (the columns are listed in [section 8](#8-usage-and-timing)), lists the missing tiers, and prints the change of each quantity per doubling of the corpus (a least-squares slope against log2 of the tier size). `--status-file` (default `output/enterprise/tiers/status.jsonl`) is where the evaluation wall-clock time of each tier is read from. To use an existing full-corpus run as one tier's row, pass `--anchor-tier N --anchor-index-summary <summary.json> --anchor-evaluation-dir <dir>`.

### Route B: one downloaded tier

Download and expand the tier and build its index as in [Route B of section 2](#route-b-the-28-tiers-published-by-the-authors). Then evaluate it directly:

```bash
# 470 labeled questions
uv run python scripts/run_enterprise.py \
  --dataset-dir /path/to/enterprise-tier-1144 --tier 1144 \
  --index-summary output/enterprise/<run>/1144/index/summary.json \
  --output-dir output/enterprise/<run>/1144/evaluation

# the 30 unlabeled questions, needed only for answer scoring
uv run python scripts/run_enterprise.py \
  --dataset-dir /path/to/enterprise-tier-1144 --tier 1144 --unlabeled \
  --index-summary output/enterprise/<run>/1144/index/summary.json \
  --output-dir output/enterprise/<run>/1144/evaluation_unlabeled
```

`--tier N` tells `run_enterprise.py` that the index is a tier of N documents. It checks that the index's `indexed_documents` plus `duplicate_full_documents_skipped` equals N. When `--index-summary` and `--output-dir` are omitted, `--tier N` sets them to `output/enterprise/tiers/<N>/index/summary.json` and `output/enterprise/tiers/<N>/evaluation` (`evaluation_unlabeled` with `--unlabeled`).

`run_enterprise_tiers.py` and `prepare_enterprise_tiers.py` work on a Route A directory. With Route B, run the commands above once per downloaded tier.

## 5. Answer scoring

Answer scoring takes saved retrieval results, has a reader model write an answer from the retrieved text, and has a judge model score the answer with the official EnterpriseRAG-Bench prompts, the way the paper *BM25 Wins at Scale* does. `scripts/enterprise_combined_judge.py` does both steps. For each question:

- `aligned`: whether the judge finds the answer consistent with the reference answer (one call);
- `completeness_pct`: the share of the question's `answer_facts` that the judge finds in the answer (one call per fact);
- `combined`: `completeness_pct` if `aligned`, otherwise 0. The **answer score** is the mean of `combined` over all 500 questions;
- `doc_recall_pct`: retrieved documents that are supporting documents, divided by the number of supporting documents. No model call.

### What must exist first

- Retrieval results for all 500 questions of the tier: the 470 labeled ones in `<tier>/evaluation` and the 30 unlabeled ones in `<tier>/evaluation_unlabeled`. The second directory comes from `run_enterprise_tiers.py --with-unlabeled` or from `run_enterprise.py --unlabeled`. For the paper's BM25 a single directory `evaluation_paper_bm25` covers all 500 questions (see [section 6](#6-reproducing-the-papers-bm25)).
- The tier's `documents.jsonl` (with `--context document`).
- Five variables, set in the env file or in the process environment. `enterprise_combined_judge.py` loads the file given by `--env-file` into the process environment without overwriting variables that are already set, so a value in the shell wins over the file. The script stops if any of the five is missing:

| Variable | Meaning |
|---|---|
| `ANSWER_LLM_BASE_URL` | Reader endpoint, OpenAI-style, including `/v1`; the script appends `/chat/completions` |
| `ANSWER_LLM_API_KEY` | Reader key |
| `ANSWER_LLM_MODEL` | Reader model name |
| `JUDGE_LLM_BASE_URL` | Judge endpoint, same form |
| `JUDGE_LLM_API_KEY` | Judge key |

The judge model name comes from `--judge-model`, not from `JUDGE_LLM_MODEL`. The other `ANSWER_LLM_*` and `JUDGE_LLM_*` variables are not used by this script. The reader is called with temperature 0, `max_tokens` 8192, `seed` 42 and `chat_template_kwargs: {"enable_thinking": false}`; the judge with temperature 0 and `max_tokens` 1024.

### Options

| Option | Meaning | Default |
|---|---|---|
| `--tier N` | Tier size. Required. | — |
| `--method` | Which saved ranking to score: `sag2` (final SAG2 ranking), `bm25` (same-run BM25), `paper_bm25` (output of `enterprise_paper_bm25.py`). Required. | — |
| `--top-k` | How many retrieved items go to the reader | 5 |
| `--context` | `document`: the full text of the top-k documents; `chunk`: only the retrieved chunks. `paper_bm25` requires `chunk`. | `document` |
| `--doc-char-budget` | With `--context document`, keep at most this many characters of each document, centered on the retrieved chunk | no limit |
| `--judge-model` | Judge model name sent to `JUDGE_LLM_BASE_URL` | `deepseek-v4-flash`, the default of the paper's judge script |
| `--reader-concurrency`, `--judge-concurrency` | Requests in flight | 8, 32 |
| `--dataset-dir` | Directory with `questions.jsonl` and `documents/` | `$SAG_ENTERPRISE_DIR` |
| `--manifest-dir` | Directory holding the tier's `documents.jsonl` | `output/enterprise/tiers/<N>` |
| `--retrieval-dir` | Directory holding `evaluation/`, `evaluation_unlabeled/` or `evaluation_paper_bm25/` | `output/enterprise/tiers/<N>` |
| `--output-dir` | Where results go | `output/enterprise/tiers/<N>/combined/<method>_<suffix>` |
| `--limit N` | Score only the first N saved questions | all |
| `--env-file` | Env file | `.env` in the repository root |

The suffix of the default output directory is `doc<k>` for `--context document`, `doc<k>_cap<budget>` with `--doc-char-budget`, and `k<k>` for `--context chunk`. The default output location does not follow `--retrieval-dir`, so pass `--output-dir` when the tier was evaluated outside `output/enterprise/tiers`.

### The SAG2 side

The reference setting gives the reader the first 5 documents, each cut to 5,100 characters around the retrieved chunk:

```bash
uv run python scripts/enterprise_combined_judge.py \
  --tier 1144 --method sag2 --top-k 5 \
  --context document --doc-char-budget 5100 \
  --judge-model <judge-model> \
  --dataset-dir /path/to/EnterpriseRAG-Bench \
  --retrieval-dir output/enterprise/<run>/1144 \
  --output-dir output/enterprise/<run>/1144/combined/sag2_doc5_cap5100
```

With a Route B tier, pass the expanded directory as both `--dataset-dir` and `--manifest-dir`.

### The paper's BM25 side

First produce the retrieval results with `enterprise_paper_bm25.py` ([section 6](#6-reproducing-the-papers-bm25)), then score its first 5 chunks:

```bash
uv run python scripts/enterprise_combined_judge.py \
  --tier 1144 --method paper_bm25 --top-k 5 --context chunk \
  --judge-model <judge-model> \
  --dataset-dir /path/to/EnterpriseRAG-Bench
```

### Output

Each scored question is written to `qst_<id>.json` in the output directory (the answer, `aligned`, the per-fact results, `completeness_pct`, `combined`, `doc_recall_pct`, the number of characters given to the reader). `summary.json` holds `overall` and `by_question_type`, each with `n`, `combined`, `correctness` (share of `aligned` questions, %), `completeness` and `doc_recall`, plus the reader's and judge's call and token counts for this invocation. Running the command again scores only the questions that have no result file; a question whose reader or judge call failed is printed as `FAIL` and is retried on the next run.

### Reference values

Nine tiers, 500 questions, values in %. SAG2 retrieval used the legacy chunker at 1,000 characters with the settings above. Both "ours" columns used the same reader (Qwen3.6-27B served locally) and `gpt-5.4` as the judge.

| Documents | Chunks in the SAG2 index | SAG2 answer score | SAG2 correctness | SAG2 completeness | SAG2 document recall@5 | Our BM25 answer score | Paper BM25 answer score† | BM25 document recall@5 (ours = paper†) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,144 | 7,633 | 77.302 | 91.2 | 81.808 | 97.54 | 74.44 | 74.70 | 90.264 |
| 2,254 | 13,317 | 77.896 | 91.2 | 81.985 | 97.27 | 70.98 | 71.43 | 87.054 |
| 6,980 | 37,379 | 74.736 | 88.4 | 79.061 | 96.03 | 68.03 | 70.10 | 84.596 |
| 21,614 | 112,180 | 74.288 | 86.8 | 79.362 | 92.85 | 62.87 | 64.89 | 79.849 |
| 42,587 | 219,011 | 72.178 | 84.2 | 77.237 | 89.59 | 60.53 | 61.16 | 76.092 |
| 66,932 | 343,145 | 71.182 | 83.6 | 76.365 | 88.33 | 59.43 | 59.45 | 74.000 |
| 131,876 | 674,870 | 68.288 | 79.4 | 73.745 | 85.24 | 55.27 | 55.24 | 70.520 |
| 259,837 | 1,328,825 | 65.626 | 76.0 | 72.618 | 81.54 | 52.14 | 53.03 | 66.003 |
| 511,959 | 2,615,744 | 62.528 | 74.0 | 69.389 | 77.16 | 50.17 | 50.46 | 62.395 |
| **Mean of nine tiers** | — | 71.558 | — | — | — | — | 62.275 | — |

† Taken from the result files of the paper *BM25 Wins at Scale*, stored in `datasets_enterprise_frozen/paper_results/` (`canonical_matrix.csv`, rows `bm25,BM25`). "Our BM25" is that paper's BM25 rerun with `enterprise_paper_bm25.py` and scored with `enterprise_combined_judge.py`; its document recall equals the paper's on all nine tiers.

Reader and judge outputs are not exactly repeatable. Scoring the same BM25 answers of the 42,587-document tier a second time gave 61.190 against 60.527 the first time.

### How much text the reader gets

Tier 1,144, 500 questions. Change `--doc-char-budget` (omit it for full documents):

| Text given to the reader | Command options | Answer score | Correctness | Completeness | Reader input tokens per question |
|---|---|---:|---:|---:|---:|
| SAG2, first 5 documents, 4,500 characters each | `--method sag2 --context document --doc-char-budget 4500` | 78.348 | 92.6 | 81.469 | 5,165 |
| SAG2, first 5 documents, 5,100 characters each (reference setting) | `--method sag2 --context document --doc-char-budget 5100` | 77.520 | 92.8 | 81.332 | 5,696 |
| SAG2, first 5 documents, 6,000 characters each | `--method sag2 --context document --doc-char-budget 6000` | 79.810 | 93.4 | 83.190 | 6,403 |
| SAG2, first 5 documents in full | `--method sag2 --context document` | 82.142 | 94.8 | 84.672 | 9,678 |
| Paper BM25, first 5 chunks | `--method paper_bm25 --context chunk` | 74.438 | 86.2 | 78.447 | 5,600 |

With the 5,100-character budget the reader input per question (5,696 tokens) is close to that of the paper's five chunks (5,600 tokens). The 5,100-character row here and the 1,144 row of the nine-tier table are two separate scoring runs.

## 6. Reproducing the paper's BM25

`scripts/enterprise_paper_bm25.py` reruns the BM25 baseline of *BM25 Wins at Scale* on one tier with the paper's own text, chunking, tokenizer and scoring:

- text: the `text` column of the paper's `enterprise_corpus_meta.parquet`, with the two background documents read from `<dataset-dir>/scaffolds/`, in the tier's document order;
- chunks: 1,200 `o200k_base` tokens with 100 tokens of overlap, never across documents. The chunk count must equal the paper's `reference_N_chunks` for the tier (in `datasets_enterprise_frozen/reference_checks.json`), otherwise the script stops;
- retrieval: `rank_bm25.BM25Okapi` over all chunks, lower-case `[a-z0-9]+` tokens minus the paper's 28-word stop list, the top-k chunks with no per-document deduplication.

```bash
uv sync --extra paper-bm25

uv run python scripts/enterprise_paper_bm25.py \
  --tier 1144 \
  --corpus-meta /path/to/enterprise_corpus_meta.parquet \
  --dataset-dir /path/to/EnterpriseRAG-Bench
```

| Option | Meaning | Default |
|---|---|---|
| `--tier N` | Tier size. Required. | — |
| `--corpus-meta` | The paper's corpus parquet. Required. | — |
| `--top-k` | Chunks kept per question | 5 |
| `--dataset-dir` | Directory with `questions.jsonl` and `scaffolds/` | `$SAG_ENTERPRISE_DIR` |
| `--output-dir` | Where results go | `output/enterprise/tiers/<N>/evaluation_paper_bm25` |

**Where `--corpus-meta` comes from.** `datasets_enterprise_frozen/benchmark_source.json` records it: file `reconstruction_seed/enterprise_corpus_meta.parquet` of the HuggingFace repository `Bstwpy/rag-scaling-rebuttal-artifacts` at revision `e565526a73f1195e59a4055599f3a9fbe50eb67d`, sha256 `41d8191e44616227a9be173a6e4a09340b873a07a8f03e3f283ecbde85547cd6`. The script computes the file's sha256 and stops if it differs. That repository does not answer anonymous requests, so you need access to it from the paper's authors; this repository does not redistribute the file.

With a Route B tier, the two background documents are in `documents/` and not in `scaffolds/`. Copy them (the bytes are the same as the pinned upstream files):

```bash
mkdir -p /path/to/enterprise-tier-1144/scaffolds
cp /path/to/enterprise-tier-1144/documents/__scaffold_* /path/to/enterprise-tier-1144/scaffolds/
```

The script writes one `qst_<id>.json` per question (all 500) with the top-k chunks, and `summary.json` with `doc_recall` (mean over the 470 labeled questions), `doc_recall_by_type`, the chunk count, the index build time and the mean query time. `uv sync --extra paper-bm25` installs exactly the listed extras; add the others you need to the same command, for example `uv sync --extra paper-bm25 --extra parquet`.

## 7. Changing the tokenizer on the smallest tier

This experiment fixes the corpus to tier 1 (1,144 documents) and changes only the tokenizer, which is applied both when building the index and when querying. The tokenizer is chosen at index time with `--tokenizer`; `run_enterprise.py` reads it from the index and uses the same one for queries.

| `--tokenizer` | What it does | Extra needed |
|---|---|---|
| `current` (default) | jieba word segmentation after NFKC normalization and lower-casing; words containing `.`, `_` or `-` are also split at those characters; 2- and 3-character substrings that are dictionary words are added; the built-in stop list is removed | none |
| `regex` | Lower-case `[a-z0-9]+` tokens. No stop words removed. | none |
| `regex_stop` | `regex`, then the 326-word stop list of spaCy's `en_core_web_sm` is removed | `ner` and the spaCy model |
| `regex_clean` | First strips code-like text (fenced code blocks, inline code, URLs, long hexadecimal and base64-like strings), then applies `regex_stop` | `ner` and the spaCy model |
| `paper_stop` | `regex`, then the 28-word stop list of the paper's BM25 is removed (the same tokenizer as `enterprise_paper_bm25.py`) | none |
| `anserini` | Removes possessive `'s`, takes `regex` tokens, removes the 33-word Lucene English stop list, then applies the Snowball English (Porter2) stemmer | `stem` |
| `spacy` | spaCy's tokenizer, lower-cased. No stop words removed. | `ner` and the spaCy model |
| `jieba_official` | jieba with its stock settings. No stop words removed. | none |

Install the extras with `uv sync --extra ner` or `uv sync --extra stem`. The spaCy model is not on PyPI and is installed separately; see [configuration.md](configuration.md#5-optional-dependencies).

The reference runs used the default chunker at 2,200 characters, which gives 4,231 chunks on tier 1. With Route A:

```bash
uv run python scripts/run_enterprise_tiers.py \
  --dataset-dir /path/to/EnterpriseRAG-Bench --only 1144 \
  --chunk-chars 2200 --tokenizer regex \
  --output-root output/enterprise/<run>-regex \
  --index-cache-dir .cache/sag2/<run>-regex
```

With Route B, add `--chunk-chars 2200 --tokenizer regex` to the `build_enterprise_index.py` command and omit `--chunk-policy`. Use a separate index file and output directory for each tokenizer.

### Recall by where the supporting documents come from

`scripts/enterprise_source_recall.py` puts each labeled question into one of four groups by the sources of its supporting documents:

| Group | Rule |
|---|---|
| `chat` | all from `slack`, `gmail`, `fireflies` |
| `prose` | all from `confluence`, `jira`, `linear`, `google_drive`, `hubspot` |
| `github` | at least one from `github` |
| `mixed` | everything else |

```bash
uv run python scripts/enterprise_source_recall.py \
  output/enterprise/<run>-regex/1144/evaluation \
  --index-summary output/enterprise/<run>-regex/1144/index/summary.json \
  --json output/enterprise/<run>-regex/1144/source_recall.json
```

| Argument | Meaning |
|---|---|
| `eval_dir` | Evaluation directory with the `qst_*.json` files |
| `--questions` | Question file with a `source_types` field (default: `questions.json` in the evaluation directory) |
| `--doc-sources` | A table from document id to source (JSON object, JSON array or JSONL with `dsid` or `source_id` and `source`, or a parquet with `dsid` and `source` columns). When given, each supporting document is looked up instead of using `source_types`. |
| `--index-summary` | The index's `summary.json`; used to find the index's `documents.jsonl`, which chunk-level recall needs |
| `--documents-manifest` | That `documents.jsonl` directly (each line has `document_id` and `source_id`) |
| `--json` | Also write the result as JSON |

For each group and for all labeled questions, and for both `sag2` and `bm25`, the output gives:

- document-level R@10: the ranked chunks are reduced to distinct documents and the first 10 documents are scored;
- chunk-level R@1, R@2, R@5, R@10: the first k chunks are taken without deduplication, and the share of supporting documents they cover is scored. The BM25 order is the round-0 candidate order; the SAG2 order is the order after the last JEV round. Without `--index-summary` or `--documents-manifest` only document-level recall is printed.

### Reference values

Tier 1,144, 470 questions, default chunker at 2,200 characters, values in %. The three SAG2 runs used concurrency 20. For `paper_stop` and `anserini` only the BM25 ranking was measured.

| `--tokenizer` | Ranking | Document R@10, `chat` (121) | `github` (60) | `mixed` (23) | `prose` (266) | All (470) | Chunk R@1 | Chunk R@2 | Chunk R@5 | Chunk R@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `current` | SAG2 | 99.9 | 99.8 | 100.0 | 99.8 | 99.8 | 84.84 | 93.19 | 98.20 | 99.84 |
| `current` | BM25 | 94.5 | 94.5 | 91.5 | 95.5 | 94.9 | 70.61 | 81.43 | 91.45 | 94.92 |
| `regex` | SAG2 | 99.8 | 100.0 | 99.3 | 99.8 | 99.8 | 85.16 | 92.31 | 97.93 | 99.82 |
| `regex` | BM25 | 92.0 | 93.5 | 92.0 | 95.8 | 94.4 | 70.58 | 82.20 | 90.35 | 94.35 |
| `regex_clean` | SAG2 | 99.0 | 99.6 | 100.0 | 99.8 | 99.6 | 85.48 | 92.66 | 97.82 | 99.59 |
| `regex_clean` | BM25 | 94.5 | 91.9 | 94.5 | 94.9 | 94.4 | 70.47 | 80.11 | 90.17 | 94.42 |
| `paper_stop` | BM25 | 93.7 | 95.7 | 92.0 | 95.8 | 95.0 | 70.12 | 78.40 | 87.80 | 92.92 |
| `anserini` | BM25 | 96.3 | 94.2 | 89.2 | 94.2 | 94.5 | 73.20 | 80.34 | 88.39 | 93.23 |

These indexes use a different chunker and chunk size from the nine-tier table in section 5, so the two sets of numbers are not comparable.

## 8. Usage and timing

### Columns of `summarize_enterprise_tiers.py`

| Column | Meaning |
|---|---|
| `tier` | Tier size |
| `indexed_documents`, `index_chunks` | Documents and chunks in the index |
| `index_mb` | Index file size in MiB |
| `build_seconds` | Index build time |
| `eval_wall_seconds` | Wall-clock time of the labeled evaluation, from `status.jsonl` |
| `questions` | Questions with a result file |
| `mean_question_seconds` | Mean of each question's `elapsed_ms` |
| `jev_requests`, `jev_judgments` | Successful JEV requests and candidate judgments |
| `input_tokens`, `output_tokens` | JEV tokens as reported by the service |
| `cost_usd` | Cost reported by the service, taken from `reported_cost_usd` of the evaluation: the sum over all JEV responses when every response reports a cost; empty when any response reports none |
| `models` | Model names returned by the service |
| `sag2_R@1/2/5/10`, `bm25_R@1/2/5/10` | Document recall in % |

The CSV covers the 470 labeled questions of each tier.

### `jev_timing.py enterprise`

```bash
uv run python scripts/jev_timing.py enterprise \
  output/enterprise/<run>/1144/evaluation \
  output/enterprise/<run>/1144/evaluation_unlabeled \
  --json output/enterprise/<run>/1144/timing.json
```

Several evaluation directories are combined into one set of figures; the same question must not appear in two of them. The script reads each question's `qst_*.json` and the per-attempt timing records under `requests/`. Options: `--slope` and `--intercept` (the two coefficients of the conversion line, defaults 0.00624075 ms per token and 260.519 ms), `--concurrency` (the concurrency used for converted batch times, default 10) and `--json`.

Output fields (the JSON keys; the terminal shows the same values with Chinese labels):

| Field | Meaning |
|---|---|
| `directories` | Per directory: question count, time from the first request start to the last request end, and the concurrency the run used |
| `questions`, `requests`, `input_tokens` | Totals: questions n, successful requests R, input tokens ΣN |
| `successful_http_rounds` | Rounds with a successful HTTP attempt |
| `measured_jev_request_per_question_mean_s` | Measured HTTP seconds of successful requests, mean per question |
| `measured_per_question_mean_s`, `measured_per_question_median_s` | Measured `elapsed_ms` per question |
| `measured_wall_s` | Measured wall-clock time: the sum of the directories' request time spans |
| `failed_attempt_seconds` | Seconds spent in failed HTTP attempts |
| `local_median_s`, `local_mean_s` | Per-question time of the local steps: elapsed time minus successful and failed request time |
| `slope_ms_per_token`, `intercept_ms`, `concurrency` | The conversion parameters used |
| `jev_per_question_s`, `jev_batch_s` | Converted JEV time per question and for the whole batch |
| `end_to_end_per_question_s`, `end_to_end_batch_s` | Converted JEV time plus the median local time |

The output also gives the number of questions whose successful and failed request seconds add up to more than the question's total elapsed time.

The conversion estimates the time of one JEV request from its input token count N as μ(N) = 0.00624075·N + 260.519 ms, so that runs made under different network and load conditions can be compared; the coefficients belong to one judging service and can be replaced with `--slope` and `--intercept`. The method is described in [reproduction.md](reproduction.md).

### Reference values for the nine tiers

SAG2 retrieval for all 500 questions (legacy chunker, 1,000 characters). Wall-clock time is the sum of the labeled and the unlabeled run.

| Documents | Judgments | JEV requests | JEV input tokens | Index build (s) | Local steps, median per question (s) | Measured time per question (s) | Wall-clock (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,144 | 166,316 | 1,500 | 73,898,715 | 2.27 | 0.156 | 10.60 | 558.8 |
| 2,254 | 166,607 | 1,500 | 74,370,816 | 3.29 | 0.182 | 10.75 | 553.7 |
| 6,980 | 166,875 | 1,502 | 74,720,530 | 7.37 | 0.219 | 11.12 | 564.7 |
| 21,614 | 167,085 | 1,505 | 74,875,920 | 21.18 | 0.317 | 10.68 | 550.1 |
| 42,587 | 167,207 | 1,513 | 74,932,090 | 40.41 | 0.422 | 12.28 | 630.5 |
| 66,932 | 167,326 | 1,511 | 74,952,113 | 65.07 | 0.546 | 11.83 | 610.7 |
| 131,876 | 167,430 | 1,512 | 74,882,211 | 129.15 | 0.923 | 11.74 | 601.4 |
| 259,837 | 167,612 | 1,509 | 74,799,522 | 260.03 | 1.849 | 12.77 | 653.0 |
| 511,959 | 167,752 | 1,517 | 74,811,139 | 652.79 | 3.592 | 18.51 | 975.7 |

JEV usage stays nearly constant across tiers because the number of candidates judged per question is fixed; the local steps grow with the corpus.

## 9. Limits and notes

- **Fixed retrieval parameters.** `run_enterprise.py` cannot change the number of candidates, seeds, expansion rounds, expansion terms or the way JEV requests are built.
- **Resuming.** A run continues in an existing output directory only if its settings equal the saved `config.json`. The comparison covers the endpoint, the model, `--concurrency`, `--limit`, `--tier`, the fixed retrieval parameters, the per-request token limit (`JEV_CONTEXT_BUDGET`), the index signature, the sha256 of `questions.jsonl`, and the sha256 of `scripts/run_enterprise.py`, `scripts/sag2.py` and `scripts/enterprise_index.py`. After any change to these, including a code update, the run stops with "Resume configuration differs"; use a new output directory.
- **How `run_enterprise.py` reads the env file.** It loads the file into the process environment without overwriting variables that are already set, so a value in the shell wins over the file. The key, `JEV_BASE_URL`, `JEV_MODEL`, `JEV_CONTEXT_BUDGET`, `JEV_QUESTION_LIMIT` and `JEV_COST_FIELD` can all be set in either place; the script has no command-line options for them. `JEV_MAX_CONCURRENCY` is not used by it; each question sends at most 10 JEV requests at once.
- **Cost figures.** The cost of each response is read from the `usage` field named by `JEV_COST_FIELD` (`cost` in `.env.example`). `reported_cost_usd` in `summary.json` is the sum over all responses when every response reports a cost. When the variable is empty or any response lacks the field, it is `null`.
- **`SAG_ENTERPRISE_DIR`** is read from the process environment only.
- **The index depends on the source files.** The index stores no document text; chunk text is read from the files under `documents/` at query time. The index signature includes the absolute path of `documents/` and each file's size and modification time. Keep the dataset directory in place and unchanged between building and evaluating; after moving it, build the index again.
- **Different chunkers are different experiments.** Results from `legacy-boundaries-v0` and `desktop-sentences-v1` indexes should not be placed on one chunk-size axis.
- **Unverified tiers.** Of the 28 published tier files, only tier 1 has been checked chunk for chunk against the reference index.
- **Paper BM25 input.** The corpus parquet that `enterprise_paper_bm25.py` requires is not anonymously downloadable.
- **Reader requests.** `enterprise_combined_judge.py` always sends `seed` and `chat_template_kwargs` in reader requests; a reader service that rejects unknown fields cannot be used without changing the script.
- **Removed experiment.** Scoring answers with the judge's reasoning effort turned on: the result is kept, the code has been removed, and it cannot be reproduced with the current repository.
- **Redistribution of `datasets_enterprise_frozen/`.** The directory holds about 10 MB of upstream files, kept byte for byte because the experiments depend on their exact content (`ocean_order.txt.gz` fixes the document order; `paper_results/` is the paper's reference baseline). Their licenses are those of the upstream sources, which this repository does not change: the tier files come from the HuggingFace repository `Bstwpy/rag-scaling-rebuttal-artifacts` and upstream `onyx-dot-app/EnterpriseRAG-Bench`, and `paper_results/` from <https://github.com/BstWPY/BM25-Wins-at-Scale>. Anyone who publishes these files under this repository's name must first confirm that they have the right to redistribute them. File-by-file sources and checksums are in [`datasets_enterprise_frozen/README.md`](../datasets_enterprise_frozen/README.md).
