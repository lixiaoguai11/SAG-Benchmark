# Datasets: sources and conversion

**English** | [简体中文](datasets-CN.md)

This page explains where each dataset comes from, how to place it under `dataset/`, and how to build its index. All commands are run from the repository root.

**Contents**

1. [Overview](#1-overview)
2. [File format](#2-file-format)
3. [Converted files published by the authors](#3-converted-files-published-by-the-authors)
4. [Preparing each dataset](#4-preparing-each-dataset)
5. [EnterpriseRAG-Bench](#5-enterpriserag-bench)
6. [Building indexes](#6-building-indexes)
7. [Licenses](#7-licenses)

## 1. Overview

Every dataset is a pair of files in `dataset/`: `<name>.json` (questions) and `<name>_corpus.json` (corpus). `<name>` is the value you pass to `--datasets` of `scripts/run_sag2_benchmark.py`.

| `--datasets` value | Questions | Corpus rows | Source | How to get it | In `all` | In `paper` |
|---|---:|---:|---|---|:---:|:---:|
| `musique` | 1,000 | 11,656 | HippoRAG 2 release `osunlp/HippoRAG_2` | `--download`, or the authors' converted files | yes | yes |
| `2wikimultihopqa` | 1,000 | 6,119 | same | same | yes | yes |
| `hotpotqa` | 1,000 | 9,811 | same | same | yes | yes |
| `crud_1doc` | 800 | 86,834 | CRUD-RAG, as preprocessed by the original SAG project | `scripts/convert_crud_dataset.py` | yes | no |
| `crud_2docs` | 797 | 86,834 (same file) | same | same | yes | no |
| `crud_3docs` | 797 | 86,834 (same file) | same | same | yes | no |
| `multidoc2dial` | 4,496 | 35,659 | MultiDoc2Dial | `scripts/convert_decisionrag_datasets.py`, or the authors' converted files | yes | no |
| `conditionalqa` | 271 | 69,195 | ConditionalQA, DAPR packaging (`UKPLab/dapr`) | same | yes | no |
| `mtrag_cloud` | 188 | 72,439 | MTRAG (`IBM/mt-rag-benchmark`), Cloud corpus | same | yes | no |
| `naturalquestions` | 3,610 | 2,681,511 | NaturalQuestions, DAPR packaging (`UKPLab/dapr`) | same | yes | no |
| `limit_full` | 1,000 | 50,000 | `orionweller/LIMIT` | `scripts/convert_limit_dataset.py` | no | no |
| `limit_small` | 1,000 | 46 | `orionweller/LIMIT-small` | same | no | no |
| `limit_small_synonyms` | 1,000 | 46 | `orionweller/LIMIT-small-synonyms` | same | no | no |

- `--datasets all` (the default) is the first ten rows and must be used alone. `--datasets paper` is the first three. The three `limit_*` datasets run only when named explicitly.
- `--download` fetches only the three paper datasets. For every other dataset the two files must already be in `dataset/`; if they are missing, the run stops before any model call and names the conversion script.
- The three CRUD splits are retrieval-only in `run_sag2_benchmark.py`: recall is not computed for them, and scoring goes through `scripts/run_crud_judge.py`.
- EnterpriseRAG-Bench is not a `--datasets` value. It has its own scripts and directory layout; see [section 5](#5-enterpriserag-bench).

## 2. File format

### Corpus file `<name>_corpus.json`

A JSON array. Every row needs:

- `title`: non-empty after stripping whitespace.
- `text`: non-empty.

Index building stops with an error on a row that has an empty title or text. Rows whose `title` + `"\n"` + `text` are identical are indexed once, so the number of indexed documents can be smaller than the number of rows (for example `multidoc2dial`: 35,659 rows, 32,795 distinct documents).

Files written by the conversion scripts in this repository also carry a unique `id` per row and, depending on the dataset, extra fields (`doc_id`, `url`, …) that retrieval does not read.

### Question file `<name>.json`, common format

A JSON array. Every row has:

| Field | Meaning |
|---|---|
| `id` | Unique within the dataset; duplicates are rejected when the file is loaded |
| `question` | Query text |
| `gold_docs` | Gold passages, one string each |
| `gold_ids` | `id` of the corpus row behind each gold passage, in the same order as `gold_docs` |
| `question_type` | Optional; `naturalquestions` sets it to `nq` |

`multidoc2dial`, `conditionalqa`, `mtrag_cloud`, `naturalquestions` and the three `limit_*` datasets use this format.

### How `gold_docs` is built

Each entry of `gold_docs` is exactly `f"{title}\n{text}"` of the corpus row named by the matching entry of `gold_ids`. The conversion scripts look every gold id up in the corpus they have just produced, not in the raw source, so the strings are the same ones the loader derives from the corpus file. Recall compares the `title\ntext` string of each retrieved document against `gold_docs`.

At load time (`scripts/benchmark_data.py`, `scripts/run_sag2_benchmark.py`):

- a question with an empty `gold_docs` list is an error;
- a gold passage that does not match any corpus document exactly produces a warning and counts as a miss.

### Formats that differ from the common one

`scripts/benchmark_data.py` (`DatasetLoader.get_question_records`) treats a question file as the common format when its first row has both `question` and `gold_docs`. Otherwise it converts while reading, by dataset name. Nothing is rewritten on disk.

| Dataset | Fields on disk | What the loader does |
|---|---|---|
| `musique` | `id`, `question`, `answer`, `answer_aliases`, `paragraphs` (each with `title`, `paragraph_text`, `is_supporting`), … | Gold passages are the paragraphs with `is_supporting` set, as `title\nparagraph_text`. `answer` and `answer_aliases` are kept as `gold_answers`. |
| `2wikimultihopqa` | `_id`, `question`, `context` (list of `[title, sentences]`), `supporting_facts`, … | Gold passages are the `context` entries whose title appears in `supporting_facts`; sentences are joined with a single space. |
| `hotpotqa` | same field names as 2WikiMultiHopQA | Same selection; sentences are joined with no separator. |
| `crud_1doc`, `crud_2docs`, `crud_3docs` | `id`, `question`, `answer` (a list holding one string), `answerable`, `paragraphs` (each with `title`, `paragraph_text`) | `gold_docs` is built from all `paragraphs`; `gold_answer` is the first element of `answer`; `gold_evidence` is the list of `paragraph_text`. |

For the three paper datasets the corpus rows have `title` and `text` only (HotpotQA also keeps the upstream `idx`). These files are used exactly as the upstream release provides them.

For CRUD, the paragraph titles in the question files are the literal strings `news1`, `news2`, `news3`, which do not match the corpus titles. Recall would be meaningless, so it is not computed; `gold_answer` and `gold_evidence` are what the LLM judge in `scripts/run_crud_judge.py` reads.

## 3. Converted files published by the authors

The authors publish converted files on HuggingFace: <https://huggingface.co/XiaoGuaiLi>.

The dataset repository [`XiaoGuaiLi/RAG-dataset`](https://huggingface.co/datasets/XiaoGuaiLi/RAG-dataset) holds `<name>.json` and `<name>_corpus.json` for seven datasets:

`musique`, `2wikimultihopqa`, `hotpotqa`, `multidoc2dial`, `conditionalqa`, `mtrag_cloud`, `naturalquestions`

These 14 files have the same byte sizes as the files produced by this repository (the `--download` path for the first three, `scripts/convert_decisionrag_datasets.py` for the other four) and can be placed in `dataset/` and used directly. The repository also contains `narrativeqa`, which this repository does not use, and its own `README.md`.

The `hf` command comes from `huggingface_hub`, which is not a project dependency:

```bash
uv pip install huggingface_hub
```

Download the seven datasets into `dataset/` (about 1.8 GB, of which `naturalquestions_corpus.json` is 1.6 GB):

```bash
hf download XiaoGuaiLi/RAG-dataset --repo-type dataset \
  --include "*.json" --exclude "narrativeqa*" --local-dir dataset
```

Keep the `--include "*.json"` filter: without it the download also writes the HuggingFace repository's `README.md` over `dataset/README.md`.

Download only some files:

```bash
hf download XiaoGuaiLi/RAG-dataset --repo-type dataset \
  --include "multidoc2dial*" "conditionalqa*" --local-dir dataset
```

CRUD and LIMIT are not in this repository; prepare them with the scripts in section 4.

Two more dataset repositories from the same account concern EnterpriseRAG-Bench: `XiaoGuaiLi/ERrag-Corpus-growth` (used in [section 5](#5-enterpriserag-bench)) and `XiaoGuaiLi/ERrag`, a JSON conversion of the full corpus that no script in this repository reads.

## 4. Preparing each dataset

### 4.1 MuSiQue, 2WikiMultiHopQA, HotpotQA

Source: the HippoRAG 2 release [`osunlp/HippoRAG_2`](https://huggingface.co/datasets/osunlp/HippoRAG_2), pinned to revision `5ec05b38deecc3318bb432c69865959c56058990`.

```bash
uv run python scripts/run_sag2_benchmark.py --datasets paper --download --index-only
```

- `--download` fetches whichever of the six files are missing from `--dataset-dir` (default `dataset/`) and leaves existing files alone. It never downloads any other dataset.
- `--index-only` builds the three indexes and exits without calling a model, so no API key is needed.
- The files are not converted. The loader derives the gold passages while reading (section 2).

### 4.2 CRUD: `crud_1doc`, `crud_2docs`, `crud_3docs`

Script: `scripts/convert_crud_dataset.py`.

```bash
uv run python scripts/convert_crud_dataset.py --source /path/to/crud-source --dest dataset
```

| Option | Default | Meaning |
|---|---|---|
| `--source` | required | Directory holding the input files listed below |
| `--dest` | `dataset/` | Output directory; created if missing |
| `--skip-row-check` | off | Skip the two corpus-size checks described below |

**Input** (all in `--source`):

- `crud_corpus.json`: a JSON array of rows with `title` and `text`.
- `crud_1doc.json`, `crud_2docs.json`, `crud_3docs.json`: JSON arrays of questions with `id`, `question`, `answer`, `answerable`, `paragraphs`.

The script expects the CRUD corpus as preprocessed by the original SAG project (<https://github.com/Zleap-AI/SAG>). The CRUD-RAG benchmark itself is published at <https://github.com/IAAR-Shanghai/CRUD_RAG>, but in a different layout that this script does not read. This repository does not provide a download address for the preprocessed input files.

**Output** (in `--dest`):

- `crud_1doc_corpus.json`: the corpus, written once.
- `crud_2docs_corpus.json`, `crud_3docs_corpus.json`: symbolic links to `crud_1doc_corpus.json`. The three splits share one corpus. An existing file or link of the same name is replaced.
- `crud_1doc.json`, `crud_2docs.json`, `crud_3docs.json`: the questions.

**What the script does**

- Corpus titles: a row whose title is empty after stripping is given `title = text[:40]`, stripped. This rule has no option. In the expected source, 7,971 rows are filled this way.
- Each output corpus row keeps only `title` and `text`.
- Questions: `question` is stripped; `id`, `answer`, `answerable` and `paragraphs` are copied unchanged.

**Checks**

- A corpus row with empty text, or a row whose filled title is still empty, is an error.
- The corpus must have 86,834 rows, and 86,832 distinct `title` + `text` documents after title filling. `--skip-row-check` turns these two checks off; use it when your source corpus is a different version.
- Every question's `answer` must be a non-empty list whose first element is a string.

On filesystems without symbolic links, copy `crud_1doc_corpus.json` to the other two names by hand.

### 4.3 DecisionRAG: `multidoc2dial`, `conditionalqa`, `mtrag_cloud`, `naturalquestions`

Script: `scripts/convert_decisionrag_datasets.py`. It reads parquet files, so install the extra first:

```bash
uv sync --extra parquet
```

One dataset per run:

```bash
uv run python scripts/convert_decisionrag_datasets.py --dataset multidoc2dial --raw-root /path/to/decisionrag-raw
uv run python scripts/convert_decisionrag_datasets.py --dataset conditionalqa --raw-root /path/to/decisionrag-raw
uv run python scripts/convert_decisionrag_datasets.py --dataset mtrag --raw-root /path/to/decisionrag-raw
uv run python scripts/convert_decisionrag_datasets.py --dataset naturalquestions --raw-root /path/to/decisionrag-raw
```

| Option | Default | Meaning |
|---|---|---|
| `--dataset` | required | `multidoc2dial`, `conditionalqa`, `mtrag` or `naturalquestions` |
| `--raw-root` | value of `SAG_DECISIONRAG_RAW` | Root of the raw files. Required unless the environment variable `SAG_DECISIONRAG_RAW` is set; the variable is read from the process environment, not from `.env` |
| `--out-dir` | `dataset/` | Output directory; created if missing |
| `--split` | `test` | `naturalquestions` only: `test` or `dev`, selects the query and qrel files |
| `--limit-questions` | none | `naturalquestions` only: keep the first N questions (the corpus is still written in full) |

**Raw files required under `--raw-root`, and output names**

| `--dataset` | Files read (relative to `--raw-root`) | Output |
|---|---|---|
| `multidoc2dial` | `multidoc2dial/extracted/multidoc2dial/multidoc2dial_doc.json`<br>`multidoc2dial/extracted/multidoc2dial/multidoc2dial_dial_validation.json` | `multidoc2dial.json`, `multidoc2dial_corpus.json` |
| `conditionalqa` | `dapr/ConditionalQA/corpus/0000.parquet`<br>`dapr/ConditionalQA/queries/dev.parquet`<br>`dapr/ConditionalQA/qrels/dev.parquet` | `conditionalqa.json`, `conditionalqa_corpus.json` |
| `mtrag` | `mtrag/repo/corpora/passage_level/cloud.jsonl.zip`<br>`mtrag/repo/mtrag-human/retrieval_tasks/cloud/cloud_questions.jsonl`<br>`mtrag/repo/mtrag-human/retrieval_tasks/cloud/qrels/dev.tsv` | `mtrag_cloud.json`, `mtrag_cloud_corpus.json` |
| `naturalquestions` | `dapr/NaturalQuestions/corpus/0000.parquet`<br>`dapr/NaturalQuestions/queries/<split>.parquet`<br>`dapr/NaturalQuestions/qrels/<split>.parquet` | `naturalquestions.json`, `naturalquestions_corpus.json` |

Note that `--dataset mtrag` writes files named `mtrag_cloud`, and `mtrag_cloud` is the name to pass to `--datasets` afterwards.

**Where the raw files come from**

- `multidoc2dial/extracted/`: unzip the MultiDoc2Dial v1.0 archive <https://doc2dial.github.io/multidoc2dial/file/multidoc2dial.zip> into this directory; the archive's top-level folder is `multidoc2dial/`.
- `dapr/`: the HuggingFace dataset [`UKPLab/dapr`](https://huggingface.co/datasets/UKPLab/dapr), which uses the same relative paths:

  ```bash
  hf download UKPLab/dapr --repo-type dataset \
    --include "ConditionalQA/corpus/*" "ConditionalQA/queries/dev.parquet" "ConditionalQA/qrels/dev.parquet" \
              "NaturalQuestions/corpus/*" "NaturalQuestions/queries/test.parquet" "NaturalQuestions/qrels/test.parquet" \
    --local-dir /path/to/decisionrag-raw/dapr
  ```

- `mtrag/repo/`: a clone of <https://github.com/IBM/mt-rag-benchmark>:

  ```bash
  git clone https://github.com/IBM/mt-rag-benchmark /path/to/decisionrag-raw/mtrag/repo
  ```

**What the script does, per dataset**

`multidoc2dial`

- Corpus: one row per document span. `id` is `{doc_id}:{id_sp}`, `title` is the document title (stripped), `text` is the span text (stripped). Spans with empty text are skipped. Extra fields: `doc_id`, `span_id`, `section_id`, `domain`, `tag`.
- Questions: one per user turn of the validation dialogues that carries references. `id` is `{dial_id}_{turn_id}`; `question` is that turn's utterance alone, without earlier turns. Gold ids are the referenced spans that were kept, without duplicates. A turn none of whose references resolve to a kept span is dropped, and the script prints how many were dropped. Extra fields: `domain`, `dial_id`, `turn_id`, `n_turns`.

`conditionalqa`

- Corpus: one row per parquet row; `id` is the source `_id`, `title` is stripped. Rows with empty text are skipped. Extra fields: `doc_id`, `paragraph_no`.
- Questions: the dev queries. Gold ids are the qrel rows with `score >= 1`, without duplicates.

`mtrag` (output `mtrag_cloud`)

- Corpus: the single file inside `cloud.jsonl.zip` (the script stops if the archive holds more than one file). Rows with empty text are skipped. Extra fields: `url`, `product` (the path segment after `/docs/` in the URL), `page` (the URL's `topic` query parameter, otherwise its fragment).
- Titles: the source title when it is non-empty; otherwise `page`; otherwise `product`; otherwise `IBM Cloud <tab>` from the URL's `tab` parameter; otherwise the URL path, the host name, or `IBM Cloud`.
- Questions: the `|user|:` prefix is removed from each line of the query text and the lines are joined with single spaces. Gold ids are the `dev.tsv` rows with a score of at least 1.
- Eight questions have two gold ids whose `title` + `text` are identical. Both entries stay in `gold_docs`, so it remains aligned with `gold_ids`; recall compares sets of strings, so the duplicate counts once.

`naturalquestions`

- Corpus: 2.68 million rows, streamed from parquet in batches of 50,000 and written row by row, so the whole corpus is never held in memory. Rows with empty text are skipped (506 rows; the script prints the count). A row with an empty title is an error. Extra fields: `doc_id`, `paragraph_no`.
- Questions: the queries of the chosen split. Gold ids are the qrel rows with `score >= 1`. Each question gets `question_type: "nq"`.
- The published numbers (3,610 questions, 2,681,511 corpus rows) are for `--split test` without `--limit-questions`.

**Checks, all four datasets**

- Every gold id is looked up in the corpus that was just produced. Ids not found there are counted and left out of `gold_ids`.
- After the two files are written, the script prints the row counts, the minimum / median / maximum number of gold passages per question, and the number of gold ids not found. If that number is not zero, it exits with an error.

### 4.4 LIMIT: `limit_full`, `limit_small`, `limit_small_synonyms`

Script: `scripts/convert_limit_dataset.py`. Upstream: the HuggingFace datasets [`orionweller/LIMIT`](https://huggingface.co/datasets/orionweller/LIMIT), [`orionweller/LIMIT-small`](https://huggingface.co/datasets/orionweller/LIMIT-small) and [`orionweller/LIMIT-small-synonyms`](https://huggingface.co/datasets/orionweller/LIMIT-small-synonyms).

`--raw-root` must contain one subdirectory per version, each holding `corpus.jsonl`, `queries.jsonl` and `qrels.jsonl`:

| Output name | Subdirectory of `--raw-root` |
|---|---|
| `limit_full` | `LIMIT/` |
| `limit_small` | `LIMIT-small/` |
| `limit_small_synonyms` | `LIMIT-small-synonyms/` |

```bash
hf download orionweller/LIMIT --repo-type dataset --include "*.jsonl" --local-dir /path/to/limit-raw/LIMIT
hf download orionweller/LIMIT-small --repo-type dataset --include "*.jsonl" --local-dir /path/to/limit-raw/LIMIT-small
hf download orionweller/LIMIT-small-synonyms --repo-type dataset --include "*.jsonl" --local-dir /path/to/limit-raw/LIMIT-small-synonyms

uv run python scripts/convert_limit_dataset.py --raw-root /path/to/limit-raw
```

| Option | Default | Meaning |
|---|---|---|
| `--raw-root` | required | Directory containing the subdirectories above |
| `--out-dir` | `dataset/` | Output directory; created if missing |
| `--datasets` | all three | One or more of `limit_full`, `limit_small`, `limit_small_synonyms`. A named version whose subdirectory is missing is an error, so name only the versions you downloaded |

**Output**: `<name>.json` and `<name>_corpus.json` for each version, in the common format.

**What the script does**

- Corpus: one row per source row. The source `title` is empty on every row, so the source `_id` (a person's name) is written to both `id` and `title`.
- Questions: `question` is the stripped query text. Gold ids are the qrel rows with `score >= 1`, without duplicates. In the published data every question has exactly two.

**Checks**: a repeated corpus `_id`, a question with no gold id, or a gold id missing from the corpus is an error.

These datasets are not part of `--datasets all`. Name them:

```bash
uv run python scripts/run_sag2_benchmark.py --datasets limit_full limit_small limit_small_synonyms --index-only
```

## 5. EnterpriseRAG-Bench

EnterpriseRAG-Bench is a corpus of 511,962 enterprise documents with 500 questions, of which 470 list the documents that support the answer. It does not use the `dataset/` format. Its corpus is a directory of text files, and it is indexed and evaluated by its own scripts (`build_enterprise_index.py`, `run_enterprise.py` and the tier scripts). Two experiments use it: retrieval over the full corpus, and a 28-tier study in which the corpus grows from 1,144 to 511,959 documents while the questions stay the same.

There are two ways to get the data.

**Upstream release.** [`onyx-dot-app/EnterpriseRAG-Bench`](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) is the original dataset. Point the scripts at your local copy with `--dataset-dir /path/to/EnterpriseRAG-Bench` or by exporting `SAG_ENTERPRISE_DIR` (read from the process environment, not from `.env`). Use this route for the full-corpus experiment; the tier scripts can also cut the 28 tiers out of it using the files in `datasets_enterprise_frozen/`.

**The 28 tiers as parquet.** [`XiaoGuaiLi/ERrag-Corpus-growth`](https://huggingface.co/datasets/XiaoGuaiLi/ERrag-Corpus-growth) holds one complete corpus per tier at `tiers/tier_XX_N<documents>/corpus.parquet`, plus `questions.jsonl`. Download a tier and expand it into a directory that `build_enterprise_index.py` can read:

```bash
uv sync --extra parquet

hf download XiaoGuaiLi/ERrag-Corpus-growth --repo-type dataset \
  --include "tiers/tier_01_N1144/*" "questions.jsonl" --local-dir /path/to/enterprise-tiers

uv run python scripts/materialize_enterprise_tier.py \
  --parquet /path/to/enterprise-tiers/tiers/tier_01_N1144/corpus.parquet \
  --questions /path/to/enterprise-tiers/questions.jsonl \
  --out-dir /path/to/enterprise-tier-01
```

`materialize_enterprise_tier.py` writes `documents/<filename>` (one text file per document), `documents.jsonl` (one line per document with `dsid`, `path`, `sha256`, in parquet order) and a copy of `questions.jsonl`. Before writing each row it checks that the sha256 of `text` equals the `sha256` column, that `filename` is a single file name, that `dsid` and `filename` are not repeated, and that `position` increases row by row.

Tier 1 (1,144 documents) has been checked end to end: indexed with the `legacy-boundaries-v0` chunker at 1,000 characters, it yields 1,143 documents and 7,633 chunks, the same chunks as the index used for the reported tier results. The other 27 tiers have the same format but have not been checked one by one.

The complete procedure (index building, the full-corpus run, the 28 tiers, answer scoring and the paper's BM25 baseline) is in [enterprise.md](enterprise.md).

### What `datasets_enterprise_frozen/` contains

This directory is tracked in git and holds the small files that define the 28 tiers, plus published reference results. It contains no document text.

| File | Content |
|---|---|
| `tier_sizes.json` | The 28 tier sizes, 1,144 to 511,959 |
| `bedrock_dsids.txt` | The 1,144 document ids of the smallest tier |
| `ocean_order.txt.gz` | The remaining 510,815 document ids, in the order in which they are added; tier N is the 1,144 base ids plus the first N − 1,144 ids of this list |
| `reference_checks.json`, `tier_manifest_summary.json` | Per-tier hashes of the id list, used to verify a rebuilt tier |
| `benchmark_source.json` | Where these files come from: repository, revision, and upstream file hashes |
| `paper_results/` | Results published with the paper *BM25 Wins at Scale*, and a copy of its judge script |

The tier split comes from the companion repository of that paper. Sources and checksums are listed in [`datasets_enterprise_frozen/README.md`](../datasets_enterprise_frozen/README.md).

## 6. Building indexes

`scripts/run_sag2_benchmark.py` builds a dataset's index the first time the dataset is used and reuses it afterwards. To build without running any question:

```bash
uv run python scripts/run_sag2_benchmark.py --datasets multidoc2dial conditionalqa --index-only
```

With `--index-only` no model is called and no API key is needed. For each dataset the script prints the number of documents, index chunks and questions.

**Where the index is stored.** One SQLite file per dataset in `--cache-dir` (default `.cache/sag2/` in the repository root):

```
<cache-dir>/<name><suffix>.sqlite
```

`<suffix>` depends on two options:

| Options | File for `musique` |
|---|---|
| defaults (`--chunk-policy desktop-sentences-v1`, `--tokenizer current`) | `musique.sqlite` |
| `--chunk-policy bge-tokens-v1` | `musique.bge-tokens-v1.sqlite` |
| `--tokenizer regex` | `musique.tok-regex.sqlite` |
| both | `musique.bge-tokens-v1.tok-regex.sqlite` |

So each chunk policy and each tokenizer setting gets its own index file, and switching between them does not disturb the others.

**When an index is rebuilt.** Each file records the settings it was built with: the sha256 of the corpus file, the chunk size (`--chunk-chars`, or `--bge-body-tokens` for `bge-tokens-v1`), the chunk policy and its options, and the tokenizer. If any of these differs on the next run, the index is rebuilt in the same file. `--chunk-chars` is not part of the file name, so two chunk sizes under one `--cache-dir` replace each other; give each its own `--cache-dir` to keep both.

**`--index-workers`** (default 8) is the number of processes used to chunk and tokenize documents. It is independent of `--concurrency`. With `--index-workers 1` everything runs in the main process.

**C compiler.** On first use, the SQLite scoring extension in `scripts/native/sag_rank.c` is compiled and cached under `$XDG_CACHE_HOME/sag2/native/` (`~/.cache/sag2/native/` when `XDG_CACHE_HOME` is not set). The compiler is taken from the `CC` environment variable, then from the one Python was built with, then `cc`; on Windows it is `cl` unless `CC` is set.

**Extras needed by non-default settings.** `--chunk-policy bge-tokens-v1` needs `uv sync --extra bge`. The tokenizers `regex_stop`, `regex_clean` and `spacy` need `uv sync --extra ner` and the spaCy model wheel; `anserini` needs `uv sync --extra stem`.

Large corpora take time and memory: `naturalquestions` has 2.68 million corpus rows in a 1.6 GB JSON file that is loaded into memory in full before indexing.

EnterpriseRAG-Bench indexes are built by `scripts/build_enterprise_index.py`; see [enterprise.md](enterprise.md).

## 7. Licenses

Third-party data keeps the license of its upstream release; this repository does not change those terms. The dataset JSON files in `dataset/` are ignored by git and are not part of the repository. Cite the upstream dataset when you use it.
