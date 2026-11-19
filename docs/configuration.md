# Configuration: environment variables and services

**English** | [简体中文](configuration-CN.md)

This page lists every environment variable the scripts read, how the env file is applied, what a replacement judging service must provide, what the dense-retrieval index must look like, and which optional dependencies belong to which feature.

**Contents**

1. [How `.env` takes effect](#1-how-env-takes-effect)
2. [All variables](#2-all-variables)
3. [Using a different judging service](#3-using-a-different-judging-service)
4. [The Elasticsearch index for dense retrieval](#4-the-elasticsearch-index-for-dense-retrieval)
5. [Optional dependencies](#5-optional-dependencies)

## 1. How `.env` takes effect

Copy the template and fill in what you use. For the default flow (BM25 and JEV) the JEV section is enough.

```bash
cp .env.example .env
```

**Which file is read.** Scripts that use an env file take its path from `--env-file`. The default of that option is the value of the environment variable `SAG_ENV_FILE`, or `.env` in the repository root when `SAG_ENV_FILE` is not set.

```bash
uv run python scripts/run_sag2_benchmark.py --datasets musique --env-file /path/to/other.env
# or
export SAG_ENV_FILE=/path/to/other.env
```

**What each script does with the file.** Every script that has `--env-file` loads the whole file into the process environment and then reads variables from the environment. A variable already set in the process environment is not overwritten by the file.

| Script | How it uses the env file |
|---|---|
| `run_sag2_benchmark.py` | Loads the file into the process environment. Every variable in section 2 that it uses can be set in the file or in the shell. |
| `run_paper_controls.py`, `run_sag2_badcase.py` | Load the file into the process environment (through `jev_settings` in `scripts/sag2_common.py`). |
| `analyze_sag2_badcase.py`, `sweep_sag2_expansion.py` | Load the file into the process environment before reading the Langfuse credentials. |
| `run_crud_answers.py`, `run_crud_judge.py` | Load the file into the process environment. |
| `run_enterprise.py` | Loads the file into the process environment. Reads `OPENROUTER_API_KEY`, `JEV_API_KEY`, `JEV_BASE_URL`, `JEV_MODEL`, `JEV_CONTEXT_BUDGET`, `JEV_QUESTION_LIMIT` and `JEV_COST_FIELD`; it has no command-line option for any of them. |
| `run_enterprise_tiers.py` | Reads nothing from the file itself; passes `--env-file` on to `run_enterprise.py`. The child processes inherit the shell environment. |
| `enterprise_combined_judge.py` | Loads the file into the process environment. Reads `ANSWER_LLM_BASE_URL`, `ANSWER_LLM_API_KEY`, `ANSWER_LLM_MODEL`, `JUDGE_LLM_BASE_URL` and `JUDGE_LLM_API_KEY`; a missing variable stops the script. |
| All other scripts | Have no `--env-file` and read no env file. Those that read environment variables (the path variables, `CC`, `XDG_CACHE_HOME`) read the process environment. |

**Order of precedence.**

- Where a script has a command-line option for a variable: command-line option, then process environment, then env file, then the default in the code.
- Where there is no option (all variables of `run_enterprise.py`, for example): process environment, then env file, then the default in the code.
- `enterprise_combined_judge.py`: process environment, then env file; the five variables have no default. The judge model name is the `--judge-model` option and is not read from any variable.

An empty value in the file (`NAME=`) sets the variable to an empty string, which every script treats the same as leaving the line out.

## 2. All variables

"Option" is the command-line option that overrides the variable. "—" means there is none.

### JEV judging service

| Variable | Meaning | Default | Read by | Option |
|---|---|---|---|---|
| `OPENROUTER_API_KEY` | Key for the judging service. Used when set. | none | `run_sag2_benchmark.py`, `run_paper_controls.py`, `run_sag2_badcase.py`, `run_enterprise.py` | — |
| `JEV_API_KEY` | Key for the judging service, used when `OPENROUTER_API_KEY` is empty. One of the two is required whenever JEV is called. | none | same | — |
| `JEV_BASE_URL` | Endpoint of the judging service. If it does not end in `/decisions` or `/systemone`, `/systemone` is appended. | `https://openrouter.ai/api/alpha/decisions` | same | `--jev-base-url` (`run_sag2_benchmark.py`, `run_paper_controls.py`) |
| `JEV_MODEL` | Model name sent in each request | `typesafe/jev-1.13` | same | `--jev-model` (`run_sag2_benchmark.py`, `run_paper_controls.py`) |
| `JEV_MAX_CONCURRENCY` | Maximum JEV requests in flight across all questions | 10 | `run_sag2_benchmark.py`, `run_sag2_badcase.py` | `--jev-concurrency` (`run_sag2_benchmark.py`) |
| `JEV_CONTEXT_BUDGET` | Input-token limit of one request, counted locally with `o200k_base` | 64000 | every script that calls JEV (read in `scripts/sag2.py`) | — |
| `JEV_QUESTION_LIMIT` | Maximum candidates in one request; empty or 0 means no limit | no limit | same | — |
| `JEV_COST_FIELD` | Name of the field in the response's `usage` that holds the cost of the request. `.env.example` sets it to `cost`, the field the default endpoint uses. | not set or empty: cost is recorded as `null` | same | — |

`run_enterprise.py` does not use `JEV_MAX_CONCURRENCY`; each of its questions sends at most 10 JEV requests at once. Cost totals (`jev_provider_cost_usd` in `metrics.json`, `reported_cost_usd` in the `summary.json` of `run_enterprise.py`) are given only when every response reported a cost; otherwise the total is `null`.

### LLM for Agentic SAG2

Used by `run_sag2_benchmark.py --mode agentic`. See [agentic.md](agentic.md).

| Variable | Meaning | Default | Option |
|---|---|---|---|
| `LLM_API_KEY` | Key of the agent's LLM. The variable name itself can be changed with `--llm-api-key-env`. | none; required in agentic mode | `--llm-api-key-env NAME` reads the key from variable `NAME` |
| `OPENAI_API_KEY` | Used when the variable named by `--llm-api-key-env` is empty | none | — |
| `LLM_BASE_URL` | OpenAI-compatible base URL, including `/v1` | `https://api.openai.com/v1` | `--llm-base-url` |
| `LLM_MODEL` | Model name | `gpt-6.1-sol` | `--llm-model` |
| `LLM_API` | `responses` or `chat` | `responses` | `--llm-api` |
| `LLM_REASONING_EFFORT` | Reasoning effort; one of `default`, `none`, `low`, `medium`, `high`, `xhigh`, `max` | `high` | `--reasoning-effort` |

### Reader and judge for CRUD and enterprise answer scoring

The reader variables are used by `run_crud_answers.py` and `enterprise_combined_judge.py`; the judge variables by `run_crud_judge.py` and `enterprise_combined_judge.py`. Both call an OpenAI-style `chat/completions` endpoint. These keys are separate from the agentic `LLM_*` keys.

| Variable | Meaning | Default | Read by | Option |
|---|---|---|---|---|
| `ANSWER_LLM_BASE_URL` | Reader base URL; `/chat/completions` is appended | none; required | `run_crud_answers.py`, `enterprise_combined_judge.py` | `--base-url` (`run_crud_answers.py`) |
| `ANSWER_LLM_MODEL` | Reader model name | none; required | same | `--model` (`run_crud_answers.py`) |
| `ANSWER_LLM_API_KEY` | Reader key | empty | same | — |
| `ANSWER_LLM_TEMPERATURE` | Reader temperature | 0.7 | `run_crud_answers.py` | — |
| `ANSWER_LLM_MAX_TOKENS` | Reader `max_tokens`; empty means the field is not sent | not sent | `run_crud_answers.py` | — |
| `ANSWER_LLM_ENABLE_THINKING` | `1` or `0`: sent as `chat_template_kwargs.enable_thinking`. Leave it empty or remove the line to send nothing | not sent | `run_crud_answers.py` | — |
| `JUDGE_LLM_BASE_URL` | Judge base URL; `/chat/completions` is appended | none; required | `run_crud_judge.py`, `enterprise_combined_judge.py` | `--base-url` (`run_crud_judge.py`) |
| `JUDGE_LLM_API_KEY` | Judge key | none; required | same | — |
| `JUDGE_LLM_MODEL` | Judge model name. `enterprise_combined_judge.py` does not read it and uses `--judge-model`. | none; required by `run_crud_judge.py` | `run_crud_judge.py` | `--model` |
| `JUDGE_LLM_MAX_ASYNC` | Judge requests in flight | 32 | `run_crud_judge.py` | `--concurrency` |
| `JUDGE_LLM_TIMEOUT` | Request timeout in seconds | 180 | `run_crud_judge.py` | `--timeout` |
| `JUDGE_LLM_MAX_TOKENS` | Judge `max_tokens`; empty means not sent | not sent | `run_crud_judge.py` | — |
| `JUDGE_LLM_ENABLE_THINKING` | `1` or `0`, as for the reader; empty means not sent | not sent | `run_crud_judge.py` | — |

In `enterprise_combined_judge.py` the temperature, `max_tokens`, seed and thinking switch are fixed in the script; see [enterprise.md](enterprise.md#5-answer-scoring).

### Local and HTTP reranking

Used by `run_sag2_benchmark.py --mode local`. See [local-rerank.md](local-rerank.md). With `--backend transformers` or `--backend mlx` the model is loaded from `--model-path` and no variable is needed; the script itself sets `HF_HUB_OFFLINE`, `HF_HUB_DISABLE_TELEMETRY` and `TRANSFORMERS_OFFLINE` to `1` so that nothing is downloaded at run time. The variables below apply to `--backend http`.

| Variable | Meaning | Default | Option |
|---|---|---|---|
| `RERANK_BASE_URL` | URL of the rerank service; must end in `/rerank`. The script also queries `/v1/models` at the same root to check the model name. | none; required for `--backend http` | `--rerank-base-url` |
| `RERANK_MODEL_NAME` | Served model name, as listed by `/v1/models` | `Qwen/Qwen3-Reranker-8B` | `--rerank-model` |
| `RERANK_API_KEY` | Key; empty for a service without authentication | empty | — |

### Elasticsearch and embedding for dense retrieval

Used by `run_sag2_benchmark.py` with `--first-stage dense`, `--expansion-retrieval dense` or `--agentic-search dense`. All of `ES_HOST`, `ES_INDEX`, `ES_DATA_SOURCE_ID`, `ES_USERNAME`, `ELASTIC_PASSWORD` and the three embedding variables must be non-empty, otherwise the run stops and names the missing ones. The index itself is described in [section 4](#4-the-elasticsearch-index-for-dense-retrieval).

| Variable | Meaning | Default | Option |
|---|---|---|---|
| `ES_HOST` | Elasticsearch host name | none | — |
| `ES_PORT` | Port | 9200 | — |
| `ES_SCHEME` | `http` or `https` | `http` | — |
| `ES_USERNAME`, `ELASTIC_PASSWORD` | Credentials, sent as HTTP Basic authentication | none | — |
| `ES_INDEX` | Name of the index that holds the vectors | none | `--es-index` |
| `ES_DATA_SOURCE_ID` | Value of `data_source_id` that selects this corpus inside the index | none | `--es-data-source-id` |
| `EMBEDDING_BASE_URL` | OpenAI-compatible base URL of the embedding service, including `/v1`; `/embeddings` is appended | none | — |
| `EMBEDDING_MODEL_NAME` | Model name on that service; must be the model used to build the vectors in the index | none | `--embedding-model` |
| `EMBEDDING_API_KEY` | Key; must be non-empty | none | — |

The three `EMBEDDING_*` variables are also required by `--scorer embedding`, which ranks candidates by embedding similarity and does not call JEV.

### A chat model in place of JEV

Used by `run_sag2_benchmark.py --scorer qwen-chat` and `--scorer qwen-rank`. All three must be non-empty.

| Variable | Meaning | Default |
|---|---|---|
| `QWEN_BASE_URL` | OpenAI-compatible base URL, including `/v1`; `/chat/completions` is appended | none |
| `QWEN_MODEL` | Model name | none |
| `QWEN_API_KEY` | Key | none |

### Langfuse

Used by `run_sag2_benchmark.py --langfuse-trace`, by `run_sag2_badcase.py` (unless `--no-langfuse`), and for reading records back by `analyze_sag2_badcase.py` and `sweep_sag2_expansion.py`. Writing needs the `langfuse` extra. When the two keys are not set, `--langfuse-trace` writes nothing and retrieval and evaluation are unaffected.

| Variable | Meaning | Default |
|---|---|---|
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Project keys | none |
| `LANGFUSE_HOST` | Address of the Langfuse instance; write the full address for a self-hosted instance | `http://localhost:3000` |

### Paths and build

These are read from the process environment. Set them with `export`; do not rely on `.env`. The first three are read while the command line is parsed, before any env file is read, and `build_enterprise_index.py` and the conversion scripts read no env file at all.

| Variable | Meaning | Default | Read by |
|---|---|---|---|
| `SAG_ENV_FILE` | Path of the env file; default of every `--env-file` | `.env` in the repository root | every script with `--env-file` |
| `SAG_ENTERPRISE_DIR` | Local EnterpriseRAG-Bench directory; default of `--dataset-dir` | none; then `--dataset-dir` is required | `build_enterprise_index.py`, `run_enterprise.py`, `prepare_enterprise_tiers.py`, `run_enterprise_tiers.py`, `enterprise_paper_bm25.py`, `enterprise_combined_judge.py` |
| `SAG_DECISIONRAG_RAW` | Root directory of the DecisionRAG source data; default of `--raw-root` | none; then `--raw-root` is required | `convert_decisionrag_datasets.py` |
| `SAG_BGE_VOCAB` | Path of a BGE vocabulary file, used to count tokens for `--chunk-policy bge-tokens-v1` and `--scorer embedding` | `scripts/assets/bge-large-en-v1.5-vocab.txt` | `scripts/chunking_bge.py` |
| `CC` | C compiler command for the ranking extension (see [section 5](#5-optional-dependencies)) | the compiler Python was built with, else `cc`; `cl` on Windows | `scripts/sag2_rank.py` |
| `XDG_CACHE_HOME` | Parent of the directory where the compiled extension is cached | `~/.cache` | `scripts/sag2_rank.py` |

## 3. Using a different judging service

The judging service is reached at `JEV_BASE_URL` with `Authorization: Bearer <key>`. Each request is a JSON object with `model`, `state` (one string) and `questions` (one entry per candidate). The response must contain `answers` with exactly the same keys as `questions`, the `model` name, and `usage` with `input_tokens` and `output_tokens`. Each answer has a `type` equal to the question type and a score between 0 and 1 in the field `noul` (with `--jev-question-type choice`, a probability for each choice instead).

**What to set.**

| Variable | When it is needed |
|---|---|
| `JEV_BASE_URL` | Always. Give the full endpoint; a URL that ends in neither `/decisions` nor `/systemone` gets `/systemone` appended. |
| `JEV_MODEL` | Always: the model name on that service. |
| `JEV_API_KEY` (or `OPENROUTER_API_KEY`) | Always. If both are set, `OPENROUTER_API_KEY` is used, so leave it empty when the key for the new service is in `JEV_API_KEY`. |
| `JEV_CONTEXT_BUDGET` | When the service accepts fewer input tokens per request than the default budget of 64,000. |
| `JEV_QUESTION_LIMIT` | When the service limits how many questions one request may carry. |
| `JEV_COST_FIELD` | Set it to the name of the `usage` field in which the service reports the cost of a request. Leave it empty when the service reports no cost. |

**`JEV_CONTEXT_BUDGET`.** The client estimates the size of a request with the `o200k_base` tokenizer: the `state` string plus an allowance of 1,024 tokens, plus each question plus 64 tokens. When adding the next candidate would take the estimate over the budget, the client closes the current request and starts another one with the same `state`. The service counts tokens with its own tokenizer, so set the budget somewhat below the service's hard limit. Not set, the budget is 64,000.

**`JEV_QUESTION_LIMIT`.** A request is also closed when it holds this many candidates. Empty or 0 means requests are split by the token budget only.

**`JEV_COST_FIELD`.** With the variable set to a field name, the value of that field in each response's `usage` is recorded as the cost of the request. `.env.example` sets it to `cost` because the default endpoint returns the cost in `usage.cost`. When the variable is empty, or a response lacks the field, the cost of that request is recorded as `null`. A total over a run is the sum of the request costs when every response reported one, and `null` otherwise. Token counts are always taken from `usage.input_tokens` and `usage.output_tokens`.

**The two ways of building a request, and the service's input limit.** `run_sag2_benchmark.py` chooses with `--jev-payload-style`; `run_enterprise.py` always uses `inline`.

| | `stateful` (default of `run_sag2_benchmark.py`) | `inline` |
|---|---|---|
| Where the candidate text goes | The text of all candidates of the round goes into `state`, numbered; each question holds only a candidate number | Each candidate's title and text go into its own question; `state` holds the original question, the evidence found so far and the search history |
| Size of `state` | Grows with the number and length of candidates | Does not depend on the candidates |
| What happens with many or long candidates | `state` cannot be split. The client raises an error for the question when `state` plus one question exceeds 32,000 tokens. | Candidates are spread over several requests by `JEV_CONTEXT_BUDGET`; each request repeats `state` |

Two consequences:

- The check "`state` plus one question at most 32,000 tokens" is fixed in `scripts/sag2.py` and applies to both styles. It is not changed by `JEV_CONTEXT_BUDGET`. With `stateful`, a round of 100 long candidates can exceed it; this is why the enterprise corpus uses `inline`. Text is never truncated to fit: the question fails with an error instead.
- With `stateful`, a request is at least as large as `state`, so a service whose input limit is below the size of `state` cannot be used with it, whatever the budget. Use `inline` and set `JEV_CONTEXT_BUDGET` below the service's limit. With `inline`, a single candidate together with `state` must still fit in the service's limit.

Requests that fail with a retryable status or a connection error are retried a limited number of times; a request the service rejects is written to a file in the system temporary directory and the question fails.

## 4. The Elasticsearch index for dense retrieval

This repository does not build vector indexes and has no script for it. To use `--first-stage dense`, `--expansion-retrieval dense` or `--agentic-search dense` you must prepare an Elasticsearch index yourself and run an embedding service.

**Fields.** One record per chunk of the local index (for the datasets whose passages each fit in one chunk, that is one record per passage):

| Field | Type | Content |
|---|---|---|
| `content_vector` | `dense_vector` | The vector of the passage, computed with the model named by `EMBEDDING_MODEL_NAME` |
| `data_source_id` | `keyword` | The same value for every record of one corpus; `ES_DATA_SOURCE_ID` selects it |
| `heading` | text | The passage title, equal to `title` in the dataset's corpus file |
| `content` | text | `"# "` + title + newline + passage text |

**How the index is used.** At query time the script embeds the query (or, in expansion rounds, each expansion term) with the embedding service and runs a kNN search on `content_vector`, filtered by `data_source_id`. Elasticsearch only returns record ids. Titles, passage text, statistics and the document ids used for recall all come from the local SQLite index.

**Why title and text must match the local corpus character for character.** At the start of each run the script reads `heading` and `content` of every record with that `data_source_id`, removes the first line of `content`, and looks up the pair (heading, remaining text) among the local chunks' (title, text). This is the only link between an Elasticsearch record and a local chunk; there is no shared id. The run stops with an error if any Elasticsearch record has no identical local chunk, or if any local chunk is left without a record. Different whitespace, a different normalization or a truncated passage therefore prevents the run from starting.

The vectors must come from the same embedding model that the queries are embedded with at run time.

## 5. Optional dependencies

`uv sync` installs the base dependencies, which cover the default flow: BM25, JEV, and the default chunker and tokenizer. Extras and groups add the rest. Each `uv sync` installs exactly what the command lists and removes other extras, so name everything you need in one command, for example `uv sync --extra parquet --extra paper-bm25`.

**Extras** (`[project.optional-dependencies]`):

| Extra | Packages | Needed for | Install |
|---|---|---|---|
| `langfuse` | `langfuse>=2.60,<3` | Writing records with `--langfuse-trace`. Pinned to 2.x. | `uv sync --extra langfuse` |
| `crud` | `json-repair`, `pydantic` | The CRUD LLM judge (`run_crud_judge.py`) | `uv sync --extra crud` |
| `bge` | `tokenizers` | `--chunk-policy bge-tokens-v1` and `--scorer embedding`, which count tokens with the BGE vocabulary | `uv sync --extra bge` |
| `parquet` | `pyarrow` | `convert_decisionrag_datasets.py`, `materialize_enterprise_tier.py`, and `enterprise_source_recall.py --doc-sources` with a parquet file | `uv sync --extra parquet` |
| `paper-bm25` | `rank-bm25`, `numpy`, `pyarrow` | `enterprise_paper_bm25.py` | `uv sync --extra paper-bm25` |
| `stem` | `snowballstemmer` | `--tokenizer anserini` | `uv sync --extra stem` |
| `ner` | `spacy>=3.8,<3.9` | `--name-extractor spacy`, and `--tokenizer regex_stop`, `regex_clean`, `spacy` | `uv sync --extra ner`, then install the model (below) |

**Dependency groups** (`[dependency-groups]`):

| Group | Packages | Needed for | Install |
|---|---|---|---|
| `dev` | `pytest`, `ruff` | Tests and linting | installed by `uv sync` by default |
| `local` | `torch`, `transformers`, `safetensors` | `--mode local --backend transformers` | `uv sync --group local` |
| `local-mlx` | `mlx`, `mlx-lm` (macOS on Apple silicon only) | `--mode local --backend mlx` | `uv sync --group local-mlx` |

**The spaCy model is installed separately.** The `ner` extra installs spaCy but not the model `en_core_web_sm`, which is not published on PyPI. Install the wheel from the spaCy models release:

```bash
uv sync --extra ner
uv pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

The model is not in the lock file, so a later `uv sync` removes it; run the second command again afterwards. Without the model, the options that need it stop with a message that names it.

**A C compiler is needed on first run.** BM25 ranking uses a small SQLite FTS5 extension written in C (`scripts/native/sag_rank.c`). The first time an index is opened, `scripts/sag2_rank.py` compiles it and stores the result under `$XDG_CACHE_HOME/sag2/native/<hash>/` (`~/.cache/sag2/native/<hash>/` when `XDG_CACHE_HOME` is not set); later runs reuse it. The hash covers the C sources, the operating system and the CPU architecture, so a changed source or a different machine type is compiled again.

- The compiler command is the value of `CC` if set, otherwise the compiler Python was built with, otherwise `cc`. On Windows it is `CC` or `cl`.
- If no compiler is found, the first indexing or retrieval command fails at this step. Install a C compiler, or set `CC` to one, and run the command again.
- Python's `sqlite3` module must allow loading extensions.
