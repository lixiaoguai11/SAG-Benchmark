# Reproducing the Main Experiments and Ablations

**English** | [简体中文](reproduction-CN.md)

This guide gives the command for every experiment on the three paper datasets (mostly MuSiQue) and shows how to compute the reported statistics with the scripts in `scripts/`. Experiments on EnterpriseRAG-Bench are in [enterprise.md](enterprise.md).

All commands run from the repository root. Scores in the tables are percentages. `R@k` is passage Recall@k, `AE@10` is the share of questions whose top 10 contains every gold passage, and "judgments" is the number of candidate passages sent to the scoring model.

**Contents**

1. [Prerequisites and run outputs](#1-prerequisites-and-run-outputs)
2. [Baseline configuration](#2-baseline-configuration)
3. [Main comparison on three datasets](#3-main-comparison-on-three-datasets)
4. [Pipeline ablations](#4-pipeline-ablations)
5. [Replacing the scoring model](#5-replacing-the-scoring-model)
6. [The 200-question sample](#6-the-200-question-sample)
7. [Rerunning hard questions](#7-rerunning-hard-questions)
8. [Agentic retrieval with three search backends](#8-agentic-retrieval-with-three-search-backends)
9. [Computing the statistics](#9-computing-the-statistics)
10. [Cost and latency](#10-cost-and-latency)
11. [Experiments that cannot be reproduced from this repository](#11-experiments-that-cannot-be-reproduced-from-this-repository)
12. [Run-to-run variation](#12-run-to-run-variation)

## 1. Prerequisites and run outputs

Before running anything here:

- Install the project as described in the [README](../README.md#quick-start) (`uv sync --frozen`).
- Create `.env` from `.env.example` and fill in the JEV section. All variables are described in [configuration.md](configuration.md).
- Prepare the data as described in [datasets.md](datasets.md). For the three paper datasets this is one command that downloads the missing files and builds the indexes without calling any model:

```bash
uv run python scripts/run_sag2_benchmark.py --datasets paper --download --index-only
```

Each run writes one directory. `--output-dir` names it and must not exist yet; without the option the directory is `output/sag2/<UTC timestamp>/`.

```text
output/sag2/<run>/
├── summary.json
└── <dataset>/
    ├── config.json
    ├── details.jsonl
    ├── metrics.json
    ├── search_results.json
    ├── bm25_results.json
    └── requests/          # agentic mode, local mode, --scorer qwen-chat / qwen-rank
```

Where to read the scores:

| Quantity | File and field |
|---|---|
| Recall@1/2/5/10 | `<dataset>/metrics.json`, field `metrics` |
| AllEvidence@1/2/5/10 | `<dataset>/metrics.json`, field `all_evidence_metrics` |
| BM25 on the same questions and the same index | `<dataset>/metrics.json`, field `bm25_metrics` |
| Requests, judgments, input and output tokens | `<dataset>/metrics.json`, fields `requests`, `judgments`, `input_tokens`, `output_tokens`, `total_tokens` |
| Model name returned by the scoring service | `<dataset>/metrics.json`, field `actual_jev_models` |
| Cost reported by the scoring service | `<dataset>/metrics.json`, field `jev_provider_cost_usd`: the sum over all responses when every response reports a cost in the `usage` field named by `JEV_COST_FIELD`, otherwise `null` |
| Mean time per question (ms) and wall time of the last invocation (s) | `<dataset>/metrics.json`, fields `mean_query_ms`, `wall_seconds_this_invocation` |
| Per-question results | `<dataset>/details.jsonl`, one line per question with the same three metric groups, `jev_usage`, `elapsed_ms` and `trace` |
| Settings of the run | `<dataset>/config.json` |

The values in `metrics.json` are fractions between 0 and 1; the tables in this guide multiply them by 100. `bm25_metrics` is rounded to four decimals. When `--first-stage dense` is used, `bm25_metrics` holds the ranking of the dense first stage instead of BM25.

`config.json` records the options, the SHA256 of the corpus and question files, and the SHA256 of the source files that implement the run. To continue an interrupted run, repeat the original command and replace `--output-dir <dir>` with `--resume <dir>`. The resumed run must produce exactly the same `config.json`: same options, same `JEV_BASE_URL` and `JEV_MODEL`, same data files and unchanged source files. Otherwise the run stops with an error.

The index file for the default chunker and tokenizer is `.cache/sag2/<dataset>.sqlite`. Its name does not contain the chunk size, so the file is rebuilt whenever a command uses a different `--chunk-chars` than the one it was built with. Do not run two commands with different `--chunk-chars` on the same `--cache-dir` at the same time; give one of them its own `--cache-dir`.

## 2. Baseline configuration

Every ablation in section 4 starts from this configuration and changes one setting.

| Setting | Baseline value | Option | Code default |
|---|---|---|---|
| Dataset | MuSiQue, 1,000 questions, 11,656 passages | `--datasets musique` | `all` (ten datasets) |
| Round-0 retrieval | SQLite FTS5 BM25 | `--first-stage bm25` | same |
| Initial candidates B | 100 | `--candidate-k 100` | same |
| Expansion rounds H | 2 | `--expansions 2` | same |
| Seeds per round | 10 | `--seed-k 10` | same |
| Expansion terms per round | 20 | `--expansion-term-limit 20` | same |
| Expansion retrieval | BM25 | `--expansion-retrieval bm25` | same |
| Judging criterion | passage is necessary evidence for the answer | `--jev-criterion necessity` | same |
| Answer type | `noul` (score between 0 and 1) | `--jev-question-type noul` | same |
| New candidates admitted in the last round | at most 20 | `--hop2-incoming-cap 20` | same |
| Last round | rescores earlier candidates and shows their previous scores | no `--hop2-no-rescore-history`, no `--hop2-no-score-context` | same |
| Tokenizer | `current` | `--tokenizer current` | same |
| Name-phrase extraction | `regex` | `--name-extractor regex` | same |
| Chunker | `desktop-sentences-v1` | `--chunk-policy desktop-sentences-v1` | same |
| **Chunk size** | **2200** | `--chunk-chars 2200` | **1200** |
| **Request layout** | **inline** | `--jev-payload-style inline` | **stateful** |
| **Scoring model version** | **jev-1.14** | `JEV_MODEL` in `.env` or the shell, or `--jev-model` | **`typesafe/jev-1.13`** |
| Questions in flight | 20 | `--concurrency 20` | 10 |

Three settings differ from the code defaults and change the scores: the chunk size, the request layout and the scoring model version. They must be given explicitly. Concurrency changes the run time and not the scores.

The scoring model version is selected by `JEV_MODEL`. The exact model name depends on the scoring service you use; set it to the name under which that service offers jev-1.14. After a run, `actual_jev_models` in `metrics.json` shows the name the service reported. The baseline run reported `typesafe/jev-1.14-20261014`.

The commands in this guide are written for Bash and use two shell variables:

```bash
RUN="uv run python scripts/run_sag2_benchmark.py"
BASE="--datasets musique --chunk-chars 2200 --jev-payload-style inline --concurrency 20"
export JEV_MODEL=<jev-1.14-model-name>   # the name your scoring service uses for jev-1.14
```

A value exported in the shell takes precedence over the same key in `.env`.

Try ten questions first, then run all 1,000:

```bash
$RUN $BASE --limit 10 --output-dir output/sag2/<baseline-smoke>
$RUN $BASE --output-dir output/sag2/<baseline>
```

`--limit` reduces the number of questions; the corpus stays complete.

Reference scores of the baseline:

| R@1 | R@2 | R@5 | R@10 | AE@10 | Judgments | Requests | Input tokens | Output tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 34.96 | 62.94 | 80.75 | 87.33 | 70.7 | 331,029 | 2,999 | 103,031,322 | 6,958,993 |

Cost: one full MuSiQue run sends about 331,000 judgments in about 3,000 requests with about 103 million input tokens. Multiply by the price of your scoring service. The "judgments" column of each table below gives the size of the other runs relative to this one.

## 3. Main comparison on three datasets

The SAG2 row of the main table comes from runs with jev-1.13. Set `JEV_MODEL` to the jev-1.13 model of your service (the code default name is `typesafe/jev-1.13`) and run the three datasets:

```bash
JEV_MODEL=<jev-1.13-model-name> \
$RUN --datasets paper --chunk-chars 2200 --jev-payload-style inline --concurrency 20 \
  --output-dir output/sag2/<main>
```

`--datasets paper` selects `musique`, `2wikimultihopqa` and `hotpotqa`, 1,000 questions each. The BM25 row is `bm25_metrics` of the same run; it needs no extra command.

| Method | HotpotQA R@1 | R@2 | R@5 | R@10 | 2Wiki R@1 | R@2 | R@5 | R@10 | MuSiQue R@1 | R@2 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAG2 (`metrics`) | 48.30 | 93.60 | 98.45 | 99.00 | 43.55 | 85.50 | 97.35 | 97.43 | 34.30 | 62.18 | 80.68 | 86.62 |
| BM25 (`bm25_metrics`) | 39.75 | 58.05 | 74.45 | 86.95 | 40.25 | 58.18 | 67.08 | 71.58 | 28.71 | 37.50 | 47.66 | 54.50 |

The MuSiQue run with jev-1.13 made 331,325 judgments in 3,000 requests with 103,009,024 input tokens; its AE@10 is 69.5. The per-question records of the paper runs are kept in `results/`; see [results/README.md](../results/README.md).

The other rows of the main table (Contriever, BGE-Large-EN-v1.5, GTE-Qwen2-7B, GritLM-7B, NV-Embed-v2, the original SAG, HippoRAG 2) are quoted from other papers or were produced with other code bases. This repository contains no code for them. The original SAG method is at https://github.com/Zleap-AI/SAG.

## 4. Pipeline ablations

Each subsection states what changes, the command (the baseline command plus the listed options), the reference scores and remarks. Unless stated otherwise the runs use jev-1.14 and 1,000 MuSiQue questions. Rows of jev-1.13 and jev-1.14 must not be subtracted from each other.

Several ablation groups were run with `--hop2-incoming-cap 10` in both the changed run and its control. Those subsections say so and include the option in the command. To compare against a control of your own, run the control with the same options.

### 4.1 Expansion rounds H

Change: the number of expansion rounds after the initial retrieval. `--expansions` (alias `--max-hops`) accepts 0, 1, 2, 3 and 4; the default is 2.

```bash
$RUN $BASE --expansions 0 --output-dir output/sag2/<h0>
$RUN $BASE --expansions 1 --output-dir output/sag2/<h1>
$RUN $BASE --expansions 3 --output-dir output/sag2/<h3>
$RUN $BASE --expansions 4 --output-dir output/sag2/<h4>
```

| Configuration | JEV | R@1 | R@2 | R@5 | R@10 | AE@10 | Judgments |
|---|---|---:|---:|---:|---:|---:|---:|
| BM25 only, no scoring (`bm25_metrics`) | — | 28.71 | 37.50 | 47.66 | 54.50 | 17.5 | 0 |
| H=0 (BM25 and one scoring round) | 1.13 | — | — | 60.78 | 67.93 | 36.0 | 99,925 |
| H=1 | 1.13 | — | — | 77.89 | 83.36 | 63.1 | 211,081 |
| H=2 (baseline) | 1.14 | 34.96 | 62.94 | 80.75 | 87.33 | 70.7 | 331,029 |
| H=3 | 1.14 | 34.88 | 63.10 | 81.07 | 87.59 | 71.5 | 458,622 |
| H=4 | 1.14 | 34.64 | 62.91 | 81.16 | 87.66 | 71.4 | 597,452 |

Remarks: the H=0 and H=1 reference values come from jev-1.13. They are the intermediate stages of one H=2 run and are stored under `stages` in `results/controls/sag2_h2/summary.json`. A separate `--expansions 0` or `--expansions 1` run is a different run, and its numbers need not match these exactly. The H=0 and H=1 rows cannot be subtracted from the H=2 to H=4 rows.

### 4.2 Initial candidates B

Change: the number of lexical candidates fetched per round. Default 100.

```bash
$RUN $BASE --candidate-k 20  --output-dir output/sag2/<k20>
$RUN $BASE --candidate-k 50  --output-dir output/sag2/<k50>
$RUN $BASE --candidate-k 150 --output-dir output/sag2/<k150>
```

| B | R@1 | R@2 | R@5 | R@10 | AE@10 | Judgments |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 34.18 | 59.76 | 74.77 | 79.17 | 57.5 | 91,294 |
| 50 | 34.75 | 62.17 | 79.21 | 84.96 | 66.9 | 182,567 |
| 100 (baseline) | 34.96 | 62.94 | 80.75 | 87.33 | 70.7 | 331,029 |
| 150 | 34.76 | 62.87 | 81.06 | 87.33 | 71.4 | 474,256 |

Remarks: `--candidate-k` must not be smaller than `--seed-k` (10) or `--top-k` (10).

### 4.3 Last-round rescoring and the cap on new candidates

Change: what the last scoring round judges.

- `--hop2-incoming-cap N`: at most N new candidates enter the scoring pool of the last round. Default 20.
- `--hop2-no-rescore-history`: the last round judges only the new candidates; earlier candidates keep the score of the previous round.
- `--hop2-no-score-context`: evidence passages shown in the last round carry no previous score.

```bash
$RUN $BASE --hop2-no-rescore-history --output-dir output/sag2/<norescore>
$RUN $BASE --hop2-no-score-context   --output-dir output/sag2/<noctx>
$RUN $BASE --hop2-incoming-cap 0     --output-dir output/sag2/<cap0>
$RUN $BASE --hop2-incoming-cap 10    --output-dir output/sag2/<cap10>
$RUN $BASE --hop2-incoming-cap 50    --output-dir output/sag2/<cap50>
```

| Configuration | R@1 | R@2 | R@5 | R@10 | AE@10 | Judgments |
|---|---:|---:|---:|---:|---:|---:|
| Last round judges only new candidates | 34.90 | 62.59 | 79.11 | 84.95 | 66.6 | 230,684 |
| Cap 0 | 34.90 | 63.08 | 80.48 | 86.38 | 69.0 | 330,844 |
| Cap 10 | 35.01 | 62.70 | 80.73 | 87.29 | 70.2 | 330,678 |
| Cap 20 (baseline) | 34.96 | 62.94 | 80.75 | 87.33 | 70.7 | 331,029 |
| Cap 50 | 35.19 | 63.75 | 81.17 | 87.49 | 71.3 | 330,588 |

Remarks: no reference row is given for `--hop2-no-score-context`. `--hop2-no-rescore-history` cannot be combined with `--hop2-incoming-cap 0`; the run stops with an error because the last round would have nothing to judge.

### 4.4 Expansion term selection

Change: `--expansion-seed-query` skips the selection of 20 expansion terms. Every distinct token of the seed passages of the round is used as the query instead.

```bash
$RUN $BASE --hop2-incoming-cap 10 --expansion-seed-query --output-dir output/sag2/<seedquery>
```

| Configuration | R@1 | R@2 | R@5 | R@10 | AE@10 | Judgments |
|---|---:|---:|---:|---:|---:|---:|
| Term selection (control, cap 10) | 35.01 | 62.70 | 80.73 | 87.29 | 70.2 | 330,678 |
| No selection, all seed tokens as the query | 34.26 | 61.85 | 78.77 | 85.30 | 66.2 | 334,036 |

Remarks: both rows use `--hop2-incoming-cap 10`; the control is the "Cap 10" run of 4.3. The local retrieval step is much slower without term selection (median 1.891 s per question, against 0.050 s for the control). The option works only in `--mode sag2` and cannot be combined with `--first-stage dense` or `--expansion-retrieval dense`.

### 4.5 Judging criterion

Change: the criterion written into the scoring request. `--jev-criterion` accepts `necessity` (default: the passage is necessary evidence for the answer), `relevance` (the passage is on topic) and `no_entity_constraint` (necessity without the entity and relation constraints).

```bash
$RUN $BASE --hop2-incoming-cap 10 --jev-criterion relevance            --output-dir output/sag2/<relevance>
$RUN $BASE --hop2-incoming-cap 10 --jev-criterion no_entity_constraint --output-dir output/sag2/<noentity>
```

| Configuration | R@1 | R@2 | R@5 | R@10 | AE@10 | Judgments |
|---|---:|---:|---:|---:|---:|---:|
| `necessity` (control) | 34.67 | 62.92 | 80.82 | 87.08 | 70.5 | 330,874 |
| `relevance` | 33.26 | 58.63 | 78.30 | 84.87 | 66.5 | 330,410 |

Paired difference `relevance` − `necessity` in percentage points with 95% interval: R@1 −1.41 [−2.37, −0.45], R@2 −4.29 [−5.67, −2.91], R@5 −2.52 [−3.75, −1.28], R@10 −2.21 [−3.27, −1.15], AE@10 −4.00 [−6.19, −1.81].

Remarks: the `relevance` run used `--hop2-incoming-cap 10`. The control row was assembled from three partial runs covering the 1,000 questions (see `merge_runs.py` in section 6). No reference row is given for `no_entity_constraint`. The same comparison on the 200-question sample is in section 6.

### 4.6 Tokenizer

Change: the whole tokenization scheme of the index and the queries. `--tokenizer` accepts `current` (default), `regex`, `regex_stop`, `regex_clean`, `paper_stop`, `anserini`, `spacy` and `jieba_official`. Reference scores exist for `current` and for three others:

- `regex`: lowercase, split by `[a-z0-9]+`, no stop words. No extra dependency.
- `spacy`: spaCy tokenization, no stop words. Needs the `ner` extra and the spaCy model wheel.
- `jieba_official`: jieba with its default settings, no stop words. No extra dependency.

```bash
# only for --tokenizer spacy
uv sync --frozen --extra ner
uv pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl

$RUN $BASE --hop2-incoming-cap 10 --tokenizer regex          --output-dir output/sag2/<tok-regex>
uv run --extra ner python scripts/run_sag2_benchmark.py $BASE --hop2-incoming-cap 10 \
  --tokenizer spacy --output-dir output/sag2/<tok-spacy>
$RUN $BASE --hop2-incoming-cap 10 --tokenizer jieba_official --output-dir output/sag2/<tok-jieba>
```

| Tokenizer | R@1 | R@2 | R@5 | R@10 | AE@10 | Judgments |
|---|---:|---:|---:|---:|---:|---:|
| `current` (control, cap 10) | 34.85 | 62.86 | 80.81 | 87.00 | 69.9 | 331,206 |
| `regex` | 34.68 | 62.92 | 80.59 | 86.97 | 70.5 | 331,500 |
| `spacy` | 34.51 | 62.47 | 80.41 | 86.45 | 69.8 | 331,025 |
| `jieba_official` | 34.88 | 62.41 | 80.32 | 86.37 | 69.1 | 331,183 |

Paired differences against `current`, percentage points with 95% interval:

| Comparison | R@1 | R@2 | R@5 | R@10 | AE@10 |
|---|---|---|---|---|---|
| `regex` − `current` | −0.17 [−0.66, +0.33] | +0.07 [−0.68, +0.81] | −0.22 [−0.99, +0.56] | −0.02 [−0.72, +0.67] | +0.60 [−0.81, +2.01] |
| `spacy` − `current` | −0.34 [−0.89, +0.21] | −0.38 [−1.11, +0.34] | −0.40 [−1.15, +0.35] | −0.55 [−1.23, +0.13] | −0.10 [−1.58, +1.38] |
| `jieba_official` − `current` | +0.03 [−0.47, +0.52] | −0.45 [−1.13, +0.23] | −0.49 [−1.24, +0.26] | −0.63 [−1.31, +0.04] | −0.80 [−2.21, +0.61] |

Remarks: all four runs use `--hop2-incoming-cap 10`. Each tokenizer other than `current` has its own index file, `.cache/sag2/<dataset>.tok-<tokenizer>.sqlite`, built on first use. `regex_stop` and `regex_clean` also need the `ner` extra and the model wheel; `anserini` needs `uv sync --extra stem`.

### 4.7 Name-phrase extraction

Change: how name phrases are extracted for the expansion terms. `--name-extractor regex` (default) takes runs of capitalized words; `--name-extractor spacy` takes spaCy NER entities and needs the `ner` extra and the model wheel shown in 4.6.

```bash
uv run --extra ner python scripts/run_sag2_benchmark.py $BASE \
  --name-extractor spacy --output-dir output/sag2/<ner-spacy>
```

Remarks: no reference row is given for this group. With `spacy`, `config.json` additionally records `name_extractor` and `ner_model`.

### 4.8 Dense retrieval in the first stage and in the expansion rounds

Change: where the candidates come from.

- `--first-stage dense`: the question is embedded and the round-0 candidates come from an Elasticsearch kNN search. Default `bm25`.
- `--expansion-retrieval dense`: each expansion term is embedded and searched by kNN, and the results are interleaved by rank. Default `bm25`.
- `--dense-expansion-text term|query_term`: only with `--expansion-retrieval dense`; the text embedded per term is the term alone (`term`, default) or the question followed by the term (`query_term`).

These options need an Elasticsearch vector index and an embedding service that you provide. The repository does not build the vector index. The required index fields and the environment variables (`ES_HOST`, `ES_PORT`, `ES_SCHEME`, `ES_USERNAME`, `ELASTIC_PASSWORD`, `ES_INDEX`, `ES_DATA_SOURCE_ID`, `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL_NAME`, `EMBEDDING_API_KEY`) are described in [configuration.md](configuration.md). `--es-index`, `--es-data-source-id` and `--embedding-model` override the corresponding variables.

The reference runs use the 200-question sample of section 6. Each command below is run twice, once with `--offset 0 --limit 100` and once with `--offset 900 --limit 100`:

```bash
# BM25 first stage and BM25 expansion (control)
$RUN $BASE --hop2-incoming-cap 10 --offset 0 --limit 100 --output-dir output/sag2/<bm25-first100>
# dense first stage, BM25 expansion
$RUN $BASE --hop2-incoming-cap 10 --first-stage dense \
  --offset 0 --limit 100 --output-dir output/sag2/<dense0-first100>
# dense first stage, dense expansion
$RUN $BASE --hop2-incoming-cap 10 --first-stage dense \
  --expansion-retrieval dense --dense-expansion-text query_term \
  --offset 0 --limit 100 --output-dir output/sag2/<alldense-first100>
```

| Configuration (200 questions, embedding model bge-large-en-v1.5) | R@1 | R@2 | R@5 | R@10 | AE@10 | Judgments |
|---|---:|---:|---:|---:|---:|---:|
| BM25 first stage, BM25 expansion (control) | 34.38 | 63.04 | 81.42 | 87.63 | 71.5 | 65,939 |
| Dense first stage, BM25 expansion | 32.83 | 62.00 | 80.17 | 86.54 | 71.0 | 65,764 |
| Dense first stage, dense expansion | 34.00 | 63.46 | 80.54 | 87.46 | 70.0 | 66,589 |

On all 1,000 questions, the dense first stage alone (no expansion, no scoring) reaches R@1/2/5/10 = 29.73 / 41.55 / 55.71 / 64.05. In a run with `--first-stage dense` this ranking is the `bm25_metrics` field.

Remarks: all three reference rows use `--hop2-incoming-cap 10`. The differences on 200 questions are within the variation of the sample itself (section 12). Both dense options work only in `--mode sag2`.

### 4.9 Two layouts of the scoring request

Change: how candidates are packed into a scoring request. `--jev-payload-style inline` writes the text of each candidate into its own instruction. `--jev-payload-style stateful` (code default) puts the candidates into the shared state of the request, and each instruction carries only a candidate number.

```bash
$RUN --datasets musique --chunk-chars 2200 --concurrency 20 --limit 10 \
  --jev-payload-style inline   --output-dir output/sag2/<inline-10>
$RUN --datasets musique --chunk-chars 2200 --concurrency 20 --limit 10 \
  --jev-payload-style stateful --output-dir output/sag2/<stateful-10>
```

| Layout (first 10 questions, B=100) | R@10 | Requests | Input tokens | Input tokens per judgment |
|---|---:|---:|---:|---:|
| `inline` | 94.17 | 30 | 984,749 | 305 |
| `stateful` | 95.00 | 30 | 816,362 | 244 |
| BM25, no scoring | 43.33 | — | — | — |

Remarks: the comparison covers 10 questions only; there is no full 1,000-question run with the stateful layout. Under the stateful layout, `--jev-instruction-style numbered|natural` selects the wording of each instruction (default `numbered`).

### 4.10 Controlled experiments

`scripts/run_paper_controls.py` runs eight MuSiQue variants in one invocation, 1,000 questions each:

| Directory | Variant | R@1 | R@2 | R@5 | R@10 | AE@10 | Judgments |
|---|---|---:|---:|---:|---:|---:|---:|
| `sag2_h2` | Full SAG2, H=2 | 34.30 | 62.18 | 80.67 | 86.62 | 69.5 | 331,325 |
| `bm25_jev_matched_budget` | The same number of judgments spent on one large BM25 pool, no expansion, no evidence context | 30.64 | 46.58 | 61.57 | 69.82 | 39.6 | 329,194 |
| `sag2_no_context` | Expansion kept, scoring without the evidence already selected | 31.20 | 48.04 | 66.32 | 76.25 | 52.2 | 330,990 |
| `lexical_final_jev` | Lexical expansion, one final scoring round | 31.23 | 45.43 | 57.17 | 61.34 | 29.6 | 98,836 |
| `rm3` | RM3 | 21.79 | 28.50 | 39.69 | 47.83 | 15.7 | 0 |
| `rm3_final_jev` | RM3 and one final scoring round | 30.88 | 45.76 | 60.19 | 66.93 | 37.2 | 100,000 |
| `gar_bm25` | GAR-BM25 | 28.71 | 37.50 | 47.66 | 54.50 | 17.5 | 0 |
| `gar_bm25_final_jev` | GAR-BM25 and one final scoring round | 30.91 | 48.61 | 64.62 | 73.11 | 46.1 | 100,000 |

These reference values were produced with jev-1.13. The per-question results and summaries are kept in `results/controls/<directory>/` (`questions.jsonl`, `summary.json`), and can be inspected without running anything.

```bash
uv run python scripts/run_paper_controls.py \
  --output-dir output/<controls> \
  --jev-model <jev-1.13-model-name> \
  --expected-model <model-name-reported-by-the-service>
```

| Option | Default | Meaning |
|---|---|---|
| `--output-dir` | `output/paper-controls` | Destination; every request and response is saved here, and a rerun with the same arguments reuses the successful ones |
| `--dataset-dir` | `dataset` | Directory with `musique.json` and `musique_corpus.json` |
| `--request-caps` | `results/controls/request_caps.json` | Per-question limit on successful scoring requests |
| `--env-file` | `.env` | Configuration file |
| `--concurrency` | 20 | Questions in flight, 1 to 20 |
| `--jev-base-url` | `JEV_BASE_URL` | Scoring endpoint |
| `--jev-model` | `JEV_MODEL` | Model name sent in each request |
| `--expected-model` | unset | The run fails unless every response reports exactly this model name; without it the reported name is only recorded |

The output directory contains one subdirectory per variant with `summary.json` (metrics for all questions and for 2-, 3- and 4-hop questions, and per-stage metrics), `details.jsonl` and `questions/<number>/result.json`, plus `manifest.json`, `status.json`, `actual-model.json`, `index-cost.json`, `cost-100.json` and `gar-graph-cost.json`.

Remarks:

- The script requires Linux or macOS (its run lock uses `fcntl`).
- The chunk size is fixed at 2200 and cannot be changed. The script builds its own index under `<output-dir>/cache/`.
- The script has no option for the request layout; its SAG2 calls use the code default (stateful).
- `manifest.json` records the source hashes, the endpoint, the model names, the concurrency and the request caps. A rerun into the same directory with any of them changed is refused.

## 5. Replacing the scoring model

The pipeline stays the same (B=100, H=2); only the scoring model changes. The services and models in this section are not provided by the repository; you need your own.

### 5.1 Another service with the JEV interface

Point the run at the service through `.env` or the shell. Details are in [configuration.md](configuration.md).

| Variable | Meaning |
|---|---|
| `JEV_BASE_URL` | Base URL or the complete `/decisions` endpoint |
| `JEV_MODEL` | Model name sent in each request |
| `OPENROUTER_API_KEY` or `JEV_API_KEY` | Key; the first one wins when both are set |
| `JEV_CONTEXT_BUDGET` | Input-token limit of one request, default 64000; set it below the hard limit of the service |
| `JEV_QUESTION_LIMIT` | Maximum number of candidates per request; 0 or unset means no limit |
| `JEV_COST_FIELD` | Name of the field in the response `usage` that holds the cost of the request. `.env.example` sets it to `cost`, the field the default endpoint uses; leave it empty for a service that reports no cost, and costs are recorded as `null` |

```bash
JEV_BASE_URL=<endpoint> JEV_MODEL=<model> \
$RUN $BASE --output-dir output/sag2/<other-judge>
```

`--jev-base-url` and `--jev-model` override the two variables on the command line. Use `--jev-payload-style stateful` instead of `inline` if the service is meant to be used with the stateful layout, and `--jev-question-type choice` if scores should be read from the probability of the `true` choice.

### 5.2 `--scorer embedding`, `qwen-chat`, `qwen-rank`

`--scorer` replaces the JEV client inside the same pipeline and works only in `--mode sag2`.

| Value | Scoring | Required configuration |
|---|---|---|
| `jev` (default) | JEV | JEV section of `.env` |
| `embedding` | Cosine similarity of embeddings | `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL_NAME`, `EMBEDDING_API_KEY`; `--embedding-model` overrides the model name |
| `qwen-chat` | An OpenAI-compatible chat model returns a score per candidate | `QWEN_BASE_URL`, `QWEN_MODEL`, `QWEN_API_KEY` |
| `qwen-rank` | The same chat model returns a ranking of the candidates; ranks are converted to scores | same as `qwen-chat` |

```bash
$RUN --datasets musique --chunk-chars 2200 --concurrency 20 \
  --scorer embedding --output-dir output/sag2/<scorer-embedding>
$RUN --datasets musique --chunk-chars 2200 --concurrency 20 \
  --scorer qwen-rank --output-dir output/sag2/<scorer-qwen-rank>
```

These three scorers reject the JEV options `--jev-base-url`, `--jev-model`, `--jev-question-type`, `--jev-payload-style`, `--jev-instruction-style`, `--jev-criterion`, `--hop2-no-score-context` and `--hop2-no-rescore-history` when they differ from the code defaults, so `$BASE` (which contains `--jev-payload-style inline`) cannot be used here. With `--scorer embedding`, `--jev-concurrency` limits the embedding requests in flight; the two chat scorers ignore it.

### 5.3 `--mode local`

`--mode local` scores with a reranker loaded from local weights (`--model-path`, `--reranker qwen|jina`, `--backend transformers|mlx`) or with an HTTP `/rerank` service (`--backend http`, `RERANK_BASE_URL`, `RERANK_MODEL_NAME`, `RERANK_API_KEY`). Installation, weights and commands are in [local-rerank.md](local-rerank.md).

```bash
$RUN --mode local --reranker qwen --backend http \
  --datasets musique --chunk-chars 2200 --output-dir output/sag2/<local-http>
```

### 5.4 Reference scores

MuSiQue, 1,000 questions, B=100 unless noted. The route column names the subsection that applies.

| Scoring model | Route | R@1 | R@2 | R@5 | R@10 | AE@10 | Judgments |
|---|---|---:|---:|---:|---:|---:|---:|
| JEV 1.14 (baseline) | — | 34.96 | 62.94 | 80.75 | 87.33 | 70.7 | 331,029 |
| d1-ultra | 5.1 | 37.57 | 68.93 | 86.12 | 89.72 | 76.2 | 330,583 |
| knowline-35b, stateful layout | 5.1 | 32.58 | 60.85 | 81.14 | 86.80 | 70.1 | 331,429 |
| elephant-9B | 5.1 | 34.91 | 63.23 | 79.68 | 84.38 | 66.6 | — |
| knowline-4b, stateful layout | 5.1 | 32.67 | 57.73 | 75.98 | 81.73 | 61.8 | 332,780 |
| Qwen3-Reranker-8B, HTTP `/rerank` | 5.3 | 33.30 | 56.11 | 73.66 | 81.27 | 59.5 | 331,268 |
| Qwen3.6-35B-A3B, ranking output | 5.2 `qwen-rank` | 33.38 | 56.49 | 72.90 | 76.90 | 53.4 | 327,215 |
| Qwen3-Reranker-0.6B | 5.3 | — | — | 62.54 | 74.18 | — | — |
| d1-3B, `--candidate-k 79` | 5.1 | 24.04 | 40.99 | 61.57 | 72.98 | 49.3 | 269,511 |
| Jina v3.5 | 5.3 | — | — | 65.61 | 72.13 | — | — |
| qwen3-rerank (hosted, closed weights) | — | — | — | 55.55 | 71.61 | — | — |
| bge-large-en-v1.5, cosine similarity | 5.2 `embedding` | 28.73 | 41.22 | 57.12 | 66.31 | 36.4 | 329,647 |

R@10 by number of hops (computed with `metrics_by_hops.py`, section 9):

| Scoring model | 2 hops (518 questions) | 3 hops (316) | 4 hops (166) |
|---|---:|---:|---:|
| JEV 1.14 (baseline) | 93.34 | 86.50 | 70.18 |
| Qwen3.6-35B-A3B, ranking output | 85.04 | 74.05 | 56.93 |
| bge-large-en-v1.5, cosine similarity | 77.22 | 63.40 | 37.80 |

Every model in this table other than JEV runs on a service or on weights that you provide. The retained records of the reranker runs are described in [results/rerank/README.md](../results/rerank/README.md).

## 6. The 200-question sample

The small ablations use the first 100 and the last 100 MuSiQue questions. Run the same configuration twice, with different question ranges and different output directories:

```bash
$RUN $BASE --hop2-incoming-cap 10 --jev-criterion relevance \
  --offset 0   --limit 100 --output-dir output/sag2/<relevance-first100>
$RUN $BASE --hop2-incoming-cap 10 --jev-criterion relevance \
  --offset 900 --limit 100 --output-dir output/sag2/<relevance-last100>
```

`scripts/merge_runs.py` merges the two runs by question id and prints one score:

```bash
uv run python scripts/merge_runs.py \
  output/sag2/<relevance-first100> output/sag2/<relevance-last100> \
  --dataset musique \
  --json output/sag2/<relevance-first100>/merged-200.json \
  --out-details output/sag2/<relevance-first100>/merged-200.jsonl
```

| Argument | Meaning |
|---|---|
| positional `runs` | Run directories or `details.jsonl` files (those written by `--out-details` or by `run_sag2_badcase.py` included). A `sag2_badcase.jsonl` file is rejected: it has one line per missed gold passage, not one line per question |
| `--dataset` | Dataset name, default `musique` |
| `--base` | A run whose per-question results are the starting point; questions that appear in the other inputs replace it (section 7) |
| `--prefer-last` | When a question appears in several inputs, take the later input instead of stopping with an error |
| `--json` | Write the printed summary as JSON |
| `--out-details` | Write the merged per-question lines; this file can be passed to the other scripts in place of a run directory |

The output lists the number of questions, how many questions each input contributed, the mean of `metrics`, `all_evidence_metrics` and `bm25_metrics` as percentages, and the totals of requests, judgments, input tokens and output tokens. Totals count only the lines kept after merging.

Reference scores on the 200 questions (jev-1.14, `--hop2-incoming-cap 10`):

| Group | Configuration | R@1 | R@2 | R@5 | R@10 | AE@10 | Judgments |
|---|---|---:|---:|---:|---:|---:|---:|
| Criterion | `necessity` (control) | 34.08 | 63.42 | 80.96 | 87.42 | 71.0 | 66,097 |
| Criterion | `relevance` | 33.88 | 59.21 | 77.50 | 84.71 | 65.5 | 65,546 |
| Candidate source | BM25 first stage, BM25 expansion (control) | 34.38 | 63.04 | 81.42 | 87.63 | 71.5 | 65,939 |
| Candidate source | Dense first stage, BM25 expansion | 32.83 | 62.00 | 80.17 | 86.54 | 71.0 | 65,764 |
| Candidate source | Dense first stage, dense expansion | 34.00 | 63.46 | 80.54 | 87.46 | 70.0 | 66,589 |

Paired difference `relevance` − `necessity` on the 200 questions: R@1 −0.21 [−2.10, +1.68], R@2 −4.21 [−7.16, −1.25], R@5 −3.46 [−6.08, −0.84], R@10 −2.71 [−5.12, −0.30], AE@10 −5.50 [−10.92, −0.08].

Two runs of the same configuration on these 200 questions differ by about ±1.25 points of R@10 (section 12).

## 7. Rerunning hard questions

`scripts/run_sag2_badcase.py` reads the `details.jsonl` of a finished run, selects the questions whose Recall@10 is below 1 and runs them again. It writes into `--output-dir`:

- `sag2_badcase.jsonl`: one line per gold passage that is still outside the final top k, with its position in each round and the classified reason;
- `sag2_badcase_summary.md`: counts of those reasons and the JEV usage of the rerun;
- `details.jsonl`: one line per question that was rerun successfully, in the format of `run_sag2_benchmark.py`. Questions whose rerun failed are not written.

```bash
# same parameters as the original run
uv run python scripts/run_sag2_badcase.py --dataset musique \
  --run-dir output/sag2/<base> --output-dir output/sag2/<rerun> --no-langfuse
# larger candidate pool
uv run python scripts/run_sag2_badcase.py --dataset musique \
  --run-dir output/sag2/<base> --output-dir output/sag2/<rerun-k200> \
  --candidate-k 200 --no-langfuse
# larger cap on new candidates in the last round
uv run python scripts/run_sag2_badcase.py --dataset musique \
  --run-dir output/sag2/<base> --output-dir output/sag2/<rerun-cap100> \
  --hop2-incoming-cap 100 --no-langfuse
# every question of the original run, not only the incomplete ones
uv run python scripts/run_sag2_badcase.py --dataset musique \
  --run-dir output/sag2/<base> --output-dir output/sag2/<rerun-all-cap100> \
  --hop2-incoming-cap 100 --all-questions --no-langfuse
```

| Option | Default | Meaning |
|---|---|---|
| `--dataset` | `musique` | Dataset name |
| `--dataset-dir` | `dataset` | Directory with the corpus and question files |
| `--run-dir` | newest directory under `output/sag2/` | The run to read `<dataset>/details.jsonl` and `<dataset>/config.json` from |
| `--output-dir` | `output/sag2/badcase` | Destination; existing files there are overwritten |
| `--all-questions` | off | Rerun every question of the original run |
| `--max-questions` | 0 | Rerun only the first N selected questions; 0 means all |
| `--candidate-k` | 100 | Candidates per round |
| `--hop2-incoming-cap` | 20 | Cap on new candidates in the last round |
| `--sag2-max-hops` | 2 | Expansion rounds |
| `--top-k` / `--k-values` | 10 / `1,2,5,10` | Output size and cutoffs; questions are selected by the largest cutoff |
| `--max-concurrency` / `--bench-size` | 8 / 16 | Questions in flight, and questions per batch written to disk |
| `--sag2-cache-dir` | `.cache/sag2` | Index directory |
| `--env-file` | `.env` | Configuration file |
| `--langfuse-run-tag` | `badcase-<date>` | Batch name of the traces |
| `--no-langfuse` | off | Write files only. Without it the script also writes traces when the Langfuse credentials and the `langfuse` extra are present |

Merge the rerun with the remaining questions of the original run to obtain a score over all questions, then compare with the original run:

```bash
uv run python scripts/merge_runs.py --base output/sag2/<base> \
  output/sag2/<rerun-all-cap100>/details.jsonl \
  --out-details output/sag2/<rerun-all-cap100>/merged.jsonl
uv run python scripts/paired_difference.py \
  --a output/sag2/<base> --b output/sag2/<rerun-all-cap100>/merged.jsonl
```

**Limitation on matching the original run.** The rerun takes only two settings from the original run's `config.json`: the answer type (`jev_question_type`) and the name-phrase extraction (`name_extractor`). Everything else comes from the rerun script's own options or from the code defaults: chunk size 1200, tokenizer `current`, stateful request layout, criterion `necessity`, 10 seeds, 20 expansion terms, and the `JEV_BASE_URL` and `JEV_MODEL` in effect when the rerun starts. The script has options for the candidate count, the last-round cap and the number of rounds, and none for the chunk size, the tokenizer, the request layout or the criterion. A rerun can therefore be merged only with an original run that used the code defaults for those four settings. A run made with `$BASE` (chunk size 2200, inline layout) cannot be matched, and its rerun must not be merged with it. Use a base run with the code defaults instead:

```bash
$RUN --datasets musique --concurrency 20 --output-dir output/sag2/<base>
```

The rerun opens `<cache-dir>/<dataset>.sqlite` with chunk size 1200 and rebuilds that file if it was built with another chunk size. Pass `--sag2-cache-dir` to keep a separate index.

Reference results. The original run used B=100 and a last-round cap of 20; 272 of its 1,000 questions had Recall@10 below 1. Mean Recall@10 is given in percent.

| Question set | Configuration | Mean Recall@10 | Questions fully recalled | Gold passages still missed | Judgments | Input tokens |
|---|---|---:|---:|---:|---:|---:|
| 272 hard questions | Original run (B=100, cap 20) | 56.37 | 0 | 374 | — | — |
| 272 hard questions | Rerun with the same parameters | 58.21 | 14 | 360 | 90,650 | 28,444,058 |
| 272 hard questions | B=200, cap 20 | 61.40 | 31 | 329 | 169,092 | 53,066,366 |
| 272 hard questions | B=100, cap 100 | 59.59 | 25 | 351 | 90,535 | 28,680,959 |
| Other 728 questions | B=100, cap 20 | 98.25 | 693 | 35 | 239,748 | 74,411,781 |
| Other 728 questions | B=100, cap 100 | 96.53 | 664 | 66 | 240,325 | 75,554,626 |
| All 1,000 questions | Original run (B=100, cap 20) | 87.42 | 711 | 394 | — | — |
| All 1,000 questions | B=100, cap 20 (272 original, 728 rerun) | 87.36 | 707 | 395 | — | — |
| All 1,000 questions | B=100, cap 100 (272 original, 728 rerun) | 86.48 | 689 | 417 | — | — |

| Paired comparison | Questions | Mean difference (points) | 95% interval | Up / down / unchanged |
|---|---:|---:|---|---|
| B=200 − B=100 | 272 | +3.19 | — | 49 / 21 / 202 |
| Rerun with the same parameters − original run | 272 | +1.84 | [+0.52, +3.19] | 25 / 12 / 235 |
| Cap 100 − cap 20 | 272 | +1.38 | [−0.58, +3.34] | 36 / 24 / 212 |
| Cap 100 − cap 20 | 728 | −1.72 | [−2.66, −0.85] | 21 / 50 / 657 |
| Cap 100 − cap 20 | 1,000 | −0.88 | [−1.74, −0.03] | — |

The 272 questions were selected because they failed, so their mean must not be read as a gain over the whole dataset. The second row of the comparison table shows how much the same parameters move on these questions when rerun.

## 8. Agentic retrieval with three search backends

In `--mode agentic` an LLM calls a search tool, decides the next query itself and finally selects ten passages. `--agentic-search` selects what the tool does: `sag2` (default; full SAG2 including JEV), `bm25` (FTS5 BM25 order, no JEV) or `dense` (cosine order from the Elasticsearch vector index, no JEV; same prerequisites as 4.8). Model configuration, request records and recovery are described in [agentic.md](agentic.md).

The reference runs used a locally served Qwen3.6-35B-A3B through the chat interface, at most 3 successful searches per question, 20 passages per search, one expansion round per SAG2 call and chunk size 2200. `--max-tool-calls` defaults to 6 in the code, so 3 must be passed explicitly. The agent prompt in `prompts/agentic_sag2.txt` also states three calls and twenty passages.

```bash
AGENT="--mode agentic --datasets musique --chunk-chars 2200 \
  --expansions 1 --max-tool-calls 3 --return-k 20 --top-k 10 \
  --llm-api chat --llm-base-url <llm-base-url> \
  --llm-model <llm-model-name> --reasoning-effort default"

$RUN $AGENT --agentic-search sag2  --output-dir output/sag2/<agentic-sag2>
$RUN $AGENT --agentic-search bm25  --output-dir output/sag2/<agentic-bm25>
$RUN $AGENT --agentic-search dense --output-dir output/sag2/<agentic-dense>
```

`<llm-base-url>` is an OpenAI-compatible base URL that ends in `/v1`. The LLM key is read from the variable named by `--llm-api-key-env` (default `LLM_API_KEY`), then from `OPENAI_API_KEY`; one of them must be non-empty. The `bm25` and `dense` backends need no JEV key. Add `--limit 10` for a first try.

| Method | R@1 | R@2 | R@5 | R@10 | AE@10 | Successful searches | Agent requests | Agent input tokens (M) | JEV requests | JEV input tokens (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Agentic, SAG2 search | 36.03 | 67.03 | 87.21 | 91.62 | 79.8 | 2,648 | 5,614 | 35.78 | 5,296 | 185.67 |
| Agentic, BM25 search | 35.49 | 63.33 | 81.21 | 83.85 | 63.9 | 2,790 | 6,147 | 37.29 | 0 | 0 |
| Agentic, bge dense search | 35.15 | 62.73 | 80.72 | 84.20 | 65.1 | 2,702 | 6,056 | 38.34 | 0 | 0 |
| SAG2 baseline (not agentic) | 34.96 | 62.94 | 80.75 | 87.33 | 70.7 | — | — | — | 2,999 | 103.03 |
| BM25 (not agentic) | 28.71 | 37.50 | 47.66 | 54.50 | 17.5 | — | — | — | 0 | 0 |
| Paper agentic run (gpt-6.1-sol) | 38.21 | 71.99 | 92.20 | 95.39 | 89.1 | — | — | — | — | — |

The agentic SAG2 run made 555,729 JEV judgments. In agentic mode, `metrics.json` additionally contains `search_calls` and `llm_usage`.

R@10 by number of hops (`metrics_by_hops.py`, section 9):

| Hops | Questions | Agentic, SAG2 search | SAG2 baseline | Paper agentic run | Agentic − baseline [95% interval] |
|---|---:|---:|---:|---:|---|
| 2 | 518 | 95.75 | 93.34 | 98.07 | +2.41 [+1.06, +3.86] |
| 3 | 316 | 92.09 | 86.50 | 97.36 | +5.59 [+3.27, +7.91] |
| 4 | 166 | 77.86 | 70.18 | 83.28 | +7.68 [+4.52, +10.99] |
| All | 1,000 | 91.62 | 87.33 | 95.39 | +4.29 [+3.16, +5.46] |

The paper agentic run is kept in `results/agentic/` and can be checked offline with `uv run python scripts/verify_agentic_results.py`; its settings are in [agentic.md](agentic.md).

Remarks:

- In agentic mode the SAG2 calls of the tool always use the stateful request layout. `--jev-payload-style` is written to `config.json` but does not change the requests.
- The final answer of each question includes a short answer string. `scripts/score_agentic_answers.py` scores it offline with exact match and token-level F1, without calling any model. Its arguments are the dataset subdirectories of the runs:

```bash
uv run python scripts/score_agentic_answers.py \
  output/sag2/<agentic-sag2>/musique output/sag2/<agentic-bm25>/musique \
  --dataset musique --write
```

It prints, per directory, `rows`, `scored`, `missing_answer_field`, `empty_answer`, `metrics.exact_match`, `metrics.f1` and the same two metrics grouped by the number of searches (`by_search_calls`). `--write` also saves the summary and the per-question scores to `qa_answer_metrics.json` in each directory. Answers are normalized before comparison: lowercase, punctuation removed, the words a/an/the removed, whitespace collapsed.

## 9. Computing the statistics

Both scripts accept run directories or `details.jsonl` files (including the output of `merge_runs.py --out-details`) and align the runs by question id.

### 9.1 Paired difference and 95% interval

```bash
uv run python scripts/paired_difference.py \
  --a output/sag2/<control> --b output/sag2/<changed> \
  --dataset musique --resamples 5000 --seed 0 \
  --json output/sag2/<changed>/paired.json
```

| Option | Default | Meaning |
|---|---|---|
| `--a`, `--b` | required | The two runs; the difference is b − a |
| `--dataset` | `musique` | Dataset name |
| `--metrics` | `Recall@1 Recall@2 Recall@5 Recall@10 AllEvidence@10` | Metrics to compare |
| `--resamples` | 5000 | Bootstrap resamples |
| `--seed` | 0 | Random seed; each metric starts from this seed |
| `--json` | unset | Write the result as JSON |

The two runs must contain the same set of questions; otherwise the script stops and reports how many questions each side has in excess. Output per metric (JSON field in parentheses), in percentage points:

- mean of a and mean of b (`mean_a`, `mean_b`);
- mean of the per-question differences b − a (`difference`);
- percentile bootstrap 95% interval (`ci_low`, `ci_high`): the per-question differences are resampled with replacement `--resamples` times, the mean of each resample is taken, and the 2.5th and 97.5th percentiles of those means are reported;
- number of questions where b is higher, lower or equal (`improved`, `worsened`, `unchanged`), and the number of questions (`questions`).

### 9.2 Split by number of hops

```bash
uv run python scripts/metrics_by_hops.py \
  output/sag2/<baseline> output/sag2/<agentic-sag2> \
  --dataset musique --k 10 --json output/sag2/<agentic-sag2>/by-hops.json
```

| Option | Default | Meaning |
|---|---|---|
| positional `runs` | required | One or more runs |
| `--dataset` | `musique` | Dataset name |
| `--dataset-dir` | `dataset` | Directory with the question file |
| `--k` | 10 | One or more cutoffs of Recall@k |
| `--resamples`, `--seed` | 5000, 0 | Bootstrap settings, used when exactly two runs are given |
| `--json` | unset | Write the result as JSON |

The number of hops is read from the question id in `<dataset-dir>/<dataset>.json`: MuSiQue ids start with `2hop`, `3hop` or `4hop`. A dataset whose ids lack this prefix is rejected. The output gives, per run, the number of questions and Recall@k (percent) for each hop count and for all questions (`runs` in the JSON). With exactly two runs it also gives, for each hop count, the paired difference second − first with the same fields as in 9.1 (`paired_difference`); the two runs must then contain the same questions.

## 10. Cost and latency

Measured latencies of different runs are not comparable: the runs were made on different days, under different service load and with different numbers of retries. The reported JEV latencies are therefore converted from the number of input tokens with a fixed formula.

### 10.1 Formula

- One request with N input tokens takes on average μ(N) = 0.00624075 · N + 260.519 ms. N is the input token count reported by the service; output tokens do not enter.
- The standard deviation of one request is σ(N) = max(309.7907 − 0.00771606 · N, 30) ms.
- JEV time of one question = sum of μ over its successful requests (the requests of a question run one after another).
- JEV time of a whole run = sum over all questions ÷ concurrency. The conversion uses concurrency 10.
- End-to-end time per question = mean JEV time per question + M, where M is the median time per question of the local steps (BM25 queries, expansion-term selection, SQLite reads, candidate merging). End-to-end time of a run = JEV time of the run + M · n ÷ concurrency.

Because μ is a straight line, the sum over all requests needs only the total input tokens ΣN, the number of successful requests R and the number of questions n:

```text
JEV time per question (s) = (0.00624075 · ΣN + 260.519 · R) / (1000 · n)
JEV time of the run (s)   = (0.00624075 · ΣN + 260.519 · R) / (1000 · 10)
end-to-end per question   = JEV time per question + M
end-to-end of the run     = JEV time of the run + M · n / 10
```

**Range of validity.** The line is drawn through two measured means at concurrency 10: 394.6933 ms at 21,499.7 input tokens per request and 496.0368 ms at 37,738.7. It covers requests of about 21,500 to 37,739 input tokens; values outside this range are extrapolated along the line. The coefficients belong to the scoring service on which they were measured. For another service, measure two points of your own and pass the new line with `--slope` and `--intercept`.

### 10.2 `jev_timing.py`

The script has three subcommands. All accept `--slope` (default 0.00624075 ms per token), `--intercept` (default 260.519 ms), `--concurrency` (default 10, used for the converted run time) and `--json`.

```bash
# measured and converted values of one or more runs of the paper datasets
uv run python scripts/jev_timing.py musique output/sag2/<baseline> --local-median 0.049

# several EnterpriseRAG-Bench evaluation directories, merged; see enterprise.md
uv run python scripts/jev_timing.py enterprise <evaluation-dir> [<evaluation-dir> ...]

# formula only, from ΣN, R and n
uv run python scripts/jev_timing.py formula \
  --input-tokens 103031322 --requests 2999 --questions 1000 --local-median 0.049
```

- `musique <run>...` (with `--dataset`, default `musique`) reads `details.jsonl` and `metrics.json`. Measured values: mean and median time per question (`measured_per_question_mean_s`, `measured_per_question_median_s`), their sum (`measured_elapsed_sum_s`), the wall time of the last invocation (`measured_wall_last_invocation_s`; too small for a resumed run) and their ratio (`implied_concurrency`). Conversion inputs: `questions`, `requests`, `input_tokens`. Converted values: `jev_per_question_s`, `jev_batch_s`, and, when `--local-median` is given, `end_to_end_per_question_s` and `end_to_end_batch_s`.
- `enterprise <eval_dir>...` reads the per-question files and the saved request attempts of the EnterpriseRAG-Bench evaluation. Because those runs save the HTTP time of every attempt, the script computes the local-step median itself and prints all four converted values.
- `formula` reads no run. `--input-tokens`, `--requests` and `--questions` are required; `--local-median` adds the two end-to-end values; `--request-tokens N` additionally prints μ(N) and σ(N) of a single request.

### 10.3 Local-step median with `replay_local_timing.py`

Runs on the paper datasets do not save the HTTP time of each request, so the local-step time cannot be obtained by subtraction. `replay_local_timing.py` re-executes the local retrieval calls of a finished run from its `config.json` and the `trace` in `details.jsonl`, times them and sends no model request:

```bash
uv run python scripts/replay_local_timing.py output/sag2/<baseline> \
  --dataset musique --json output/sag2/<baseline>/local_timing.json
```

Options: `--dataset` (default `musique`), `--dataset-dir` (default `dataset`), `--cache-dir` (default `.cache/sag2`), `--limit N` (replay only the N questions with the smallest index) and `--json`. The script opens the index with the chunker, chunk size and tokenizer recorded in `config.json` and builds it if the file is missing. It prints the median, mean, minimum and maximum time per question (`median_s`, `mean_s`, `min_s`, `max_s`), the median time of each kind of call, and the number of questions whose replayed round-0 candidates equal the recorded trace. If that number is lower than the number of questions, the index differs from the one used by the run. Rounds that used dense retrieval are not executed locally and are not timed. Pass `median_s` to `jev_timing.py musique --local-median`.

### 10.4 Worked example

Baseline: ΣN = 103,031,322 input tokens, R = 2,999 requests, n = 1,000 questions, M = 0.049 s.

```text
0.00624075 × 103,031,322 + 260.519 × 2,999 = 1,424,289 ms
JEV time per question = 1,424,289 / (1000 × 1000) = 1.42 s
JEV time of the run   = 1,424,289 / 10,000       = 142.43 s
end-to-end per question = 1.42 + 0.049             = 1.47 s
end-to-end of the run   = 142.43 + 0.049 × 1000/10 = 147.3 s
```

For comparison, the baseline run itself, at 20 questions in flight, measured 10.20 s per question and 515.59 s of wall time; these values include waiting for a request slot and retries.

Reference usage of the two full MuSiQue runs:

| Run | JEV | Questions | Requests | Judgments | Input tokens | Output tokens | Local-step median (s) | Converted JEV time per question (s) | Converted end-to-end per question (s) | Converted end-to-end of the run (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Paper run | 1.13 | 1,000 | 3,000 | 331,325 | 103,009,024 | 6,966,868 | 0.05 | 1.42 | 1.47 | 147.29 |
| Baseline | 1.14 | 1,000 | 2,999 | 331,029 | 103,031,322 | 6,958,993 | 0.049 | 1.42 | 1.47 | 147.3 |

Building the MuSiQue index calls no model: 11,656 passages, about 2 to 3 seconds with eight processes, and a file of about 26 MiB.

## 11. Experiments that cannot be reproduced from this repository

For the first five items the results are kept, the code has been removed, and the experiment cannot be reproduced with the current repository.

| Experiment | What it was | Reference result | Why it cannot be reproduced |
|---|---|---|---|
| Diversity rerank of the final top 10 (DPP) | A rerank of the final ten passages for diversity | With the rerank: R@1/2/5/10 = 34.45 / 62.86 / 80.73 / 87.14, AE@10 70.7. Without it (baseline): 34.96 / 62.94 / 80.75 / 87.33, AE@10 70.7 | Code removed |
| Two tokenization schemes measured on round-0 BM25 only | spaCy tokenization with the spaCy stop-word list; a jieba and spaCy mix | R@1/2/5/10 and R@100: current scheme 28.71 / 37.50 / 47.66 / 54.50 and 73.15; spaCy with spaCy stop words 26.92 / 35.63 / 46.00 / 53.21 and 72.88; jieba and spaCy mix 26.75 / 35.27 / 45.58 / 52.82 and 72.60 | Code removed |
| Five alternative round-0 scoring formulas | Sum of per-term scores; fusion of the top 50 followed by IDF-ordered interleaving; RRF (k=60); per-term interleaved recall; recall with the rarest term only | Gold passages among the top 100, out of 2,648: current formula 1,886; top-50 fusion with IDF interleaving 1,830; RRF 1,803; per-term interleaving 1,550 and 1,539 (two variants); rarest term only 1,053 | Code removed |
| Answer judging with reasoning effort enabled | The answer-quality judge run with a reasoning-effort setting | — | Code removed |
| Six one-off checking scripts | Scripts that re-checked individual results against the authors' local run outputs | — | Scripts removed; they depended on run outputs that are not distributed |
| Dense retrieval (4.8, and `--agentic-search dense` in section 8) | Candidates from a vector index | See 4.8 and section 8 | Code is included, but it needs an Elasticsearch vector index and an embedding service that you provide |
| Other scoring models (section 5) | JEV-compatible services, chat models, rerankers, embedding similarity | See 5.4 | Code is included, but the services and weights are not provided |
| Agentic runs (section 8) | LLM-driven retrieval | See section 8 | Code is included, but it needs an LLM service that you provide; the paper run used gpt-6.1-sol |
| Other rows of the main table | Dense retrievers, the original SAG, HippoRAG 2 | See the main table in the [README](../README.md) | Quoted from other papers or produced with other code bases; no code here. Original SAG: https://github.com/Zleap-AI/SAG |

## 12. Run-to-run variation

The scoring service is not deterministic. Two runs with identical settings give close aggregate scores, while individual questions can differ.

- Aggregate scores on 1,000 questions are stable across repeated runs of the same configuration.
- Individual questions change. When the 272 incomplete questions of one full run were rerun with the same parameters, 25 improved, 12 got worse and 235 stayed the same (section 7).
- On the 200-question sample, two runs of the same configuration differ by about ±1.25 points of R@10. A difference of that size on 200 questions says nothing about the change under test.
- Compare a changed run with a control run through the paired difference and its interval (section 9.1), not through two aggregate numbers alone, and do not compare runs question by question.
- Runs with different JEV versions, different chunk sizes or different request layouts are different experiments. Check `config.json` and `actual_jev_models` before subtracting two rows.
