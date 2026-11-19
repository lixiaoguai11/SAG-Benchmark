# Local reranking: running SAG2 without JEV

**English** | [简体中文](local-rerank-CN.md)

Run every command on this page from the repository root. Related pages: [SAG2 README](../README.md) · [Reproduction commands](reproduction.md) · [Environment variables and configuration](configuration.md) · [Datasets](datasets.md) · [Original SAG project](https://github.com/Zleap-AI/SAG)

Local mode (`--mode local`) keeps SAG2's SQLite FTS5 index, BM25, term expansion and score-based ranking, and replaces the JEV scoring of every round with a reranker model. The reranker can run in two ways:

- From model weights on this machine (Transformers or MLX backend). Once dependencies, weights and the corpus are in place, queries make no network calls and need no model API key.
- Through an HTTP `/rerank` service (`--backend http`); see [Scoring through an HTTP /rerank service](#scoring-through-an-http-rerank-service).

Neither way modifies the source corpus or adds annotations to it.

## Models and runtime

| Model | Backend | Notes | Weight licence |
|---|---|---|---|
| Qwen/Qwen3-Reranker-0.6B | Transformers on CPU / CUDA / MPS | General local deployment | Apache-2.0 |
| jinaai/jina-reranker-v3.5 | Transformers on CPU / CUDA / MPS | Multilingual; ranks all candidates jointly in one pass | CC BY-NC 4.0 |
| jinaai/jina-reranker-v3.5-mlx | MLX on Apple Silicon | Local inference on a Mac | CC BY-NC 4.0 |

The official pages are authoritative for licences and model interfaces: [Qwen](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B), [Jina](https://huggingface.co/jinaai/jina-reranker-v3.5), [Jina MLX](https://huggingface.co/jinaai/jina-reranker-v3.5-mlx). Commercial use of Jina requires a separate licence. You download the weights yourself; they are not part of this repository.

## Installation and downloads

Install dependencies and download weights while you have network access. A plain `uv sync` does not install the local-model dependencies.

```bash
# Transformers backend for Qwen / Jina
uv sync --frozen --group local

# Pin the model revision; after the download you can run offline
uv run --group local hf download Qwen/Qwen3-Reranker-0.6B \
  --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 \
  --local-dir models/qwen3-reranker-0.6b

# Optional: Jina weights for Transformers (includes the official model code)
uv run --group local hf download jinaai/jina-reranker-v3.5 \
  --revision e8a93f33f0b22108f8c2364f8484ce3422552fbc \
  --local-dir models/jina-reranker
```

On Apple Silicon you can use the official MLX build:

```bash
uv sync --frozen --group local-mlx
uv run --group local-mlx hf download jinaai/jina-reranker-v3.5-mlx \
  --revision 3dd4ac901ccdcac85abe3815df0a0aaaf44e4a21 \
  --local-dir models/jina-reranker-mlx
```

Download the three paper datasets and build their indexes (no model is called):

```bash
uv run python scripts/run_sag2_benchmark.py --datasets paper --download --index-only
```

Data sources and the preparation of the other datasets are covered in [Datasets](datasets.md).

Both Jina backends execute the official code inside the model directory, so use the pinned revisions above. The program accepts only an existing local directory that contains `.safetensors` weights. On load it sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `HF_HUB_DISABLE_TELEMETRY=1`; it never downloads a model and never falls back to a cloud service.

## Evaluating with local weights

```bash
# Qwen: first 10 MuSiQue questions, full corpus, 2 expansion rounds
uv run --offline --group local python scripts/run_sag2_benchmark.py \
  --mode local --reranker qwen --model-path models/qwen3-reranker-0.6b \
  --dataset musique --limit 10 --expansions 2 --concurrency 10

# All three paper datasets in full; no request to JEV or any other cloud model
uv run --offline --group local python scripts/run_sag2_benchmark.py \
  --mode local --reranker qwen --model-path models/qwen3-reranker-0.6b \
  --datasets paper --expansions 2 --concurrency 10

# Mac: Jina MLX
uv run --offline --group local-mlx python scripts/run_sag2_benchmark.py \
  --mode local --reranker jina --backend mlx --model-path models/jina-reranker-mlx \
  --dataset musique --limit 10 --expansions 2

# Single-round control: original question + generic relevance instruction, no expansion
uv run --offline --group local python scripts/run_sag2_benchmark.py \
  --mode local --reranker qwen --model-path models/qwen3-reranker-0.6b \
  --dataset musique --expansions 0 --rerank-protocol standard
```

Options used by this mode (`uv run python scripts/run_sag2_benchmark.py --help` is authoritative):

| Option | Default | Notes |
|---|---|---|
| `--reranker` | `qwen` | `qwen` or `jina` |
| `--backend` | `transformers` | `transformers`, `mlx` (only with `--reranker jina`) or `http` (only with `--reranker qwen`) |
| `--model-path` | none | Local weight directory; required for the `transformers` and `mlx` backends |
| `--device` | `auto` | `auto`, `cpu`, `cuda` or `mps`; `auto` picks CUDA, then MPS, then CPU. The MLX backend always uses the GPU |
| `--batch-size` | 4 | Passages Qwen scores at once |
| `--rerank-protocol` | `sag2` | `sag2` or `standard`; `standard` requires `--expansions 0` |
| `--expansions` / `--max-hops` | 2 | Expansion rounds, 0–4 |
| `--concurrency` | 10 | Questions processed at the same time |

With `--rerank-protocol sag2`, every round uses SAG2's evidence criterion as the instruction, and the query carries the original question plus the evidence found so far. Passing `--expansions 0` without changing this option still uses that instruction. `--rerank-protocol standard` uses a generic relevance instruction with the original question and ranks directly by reranker score. Single-round `standard` and multi-round `sag2` therefore differ in instruction, query content and number of expansion rounds at once, so the score gap between them cannot be attributed to expansion alone.

`--concurrency` is the number of questions processed at the same time. With local weights, inference on one model instance runs one call at a time so that several long inputs never occupy memory together; compute and memory grow with input length and candidate count. Weights load as float32 on CPU and as bfloat16 on other devices.

## Searching your own corpus

Prepare a JSON file containing a non-empty list whose items have string fields `title` and `text`:

```json
[
  {"title": "Project overview", "text": "The project is being built by Company A."},
  {"title": "Company profile", "text": "Company A is headquartered in Hangzhou."}
]
```

Run a query:

```bash
uv run --offline --group local python scripts/search_local.py \
  --corpus my-corpus.json --query "Where is the company building the project headquartered?" \
  --reranker qwen --model-path models/qwen3-reranker-0.6b --expansions 2
```

The program prints one JSON object to standard output: `query`, `model_api_requests` (always 0) and `passages`. `passages` holds the top `--top-k` passages (10 by default) after deduplication by document, each with `rank`, `title`, `heading`, `text` (the source text) and `score`. This entry point retrieves evidence only and generates no answer, so it can sit in front of your own question-answering program.

Options of `search_local.py`: `--corpus`, `--query` and `--model-path` (all three required), `--reranker` (`qwen` / `jina`), `--backend` (`transformers` / `mlx`), `--device`, `--batch-size` (default 4), `--chunk-chars`, `--candidate-k` (default 100), `--top-k` (default 10), `--expansions` (0, 1 or 2; default 2) and `--cache-dir` (default `.cache/local-search` under the repository root, holding the index and previously computed scores). It supports neither the `http` backend nor `--rerank-protocol`.

## Inputs, scores and output files

Under the `sag2` protocol, each scoring call receives the original question, the evidence passages found so far and the source text of all candidates. The Qwen score is the probability of yes against no (0–1). Jina's raw cosine score is mapped to 0–1 by `(score + 1) / 2` so it can serve as a weight during expansion. The output keeps the field name `jev_score` for the reranker score; it does not mean JEV was called.

The program truncates neither source text nor the evidence inside the query. With local weights, an input longer than the model context raises an error; reduce `--candidate-k` or `--chunk-chars` and run again. The Jina MLX backend sets the query length limit to the model's context length (the official default would truncate the evidence) and keeps the official grouping logic; the Transformers backend puts all candidates into one input. The MLX and Transformers builds differ in model format and prompt.

The default run directory is `output/sag2/<timestamp>/` under the repository root (the timestamp is UTC, formatted `YYYYMMDD_HHMMSS_microseconds`), with each dataset's files in a `<dataset>/` subdirectory. `--output-dir` names the run directory itself, which must not exist yet.

- `config.json`: `local_model` records the model, backend, device, batch size and the SHA256 of every file in the model directory; `rerank_protocol` is recorded as well.
- `requests/<question index>/`: the input of each scoring call (`<hash>.request.json`) and the model output (`<hash>.json`).
- `details.jsonl`: per-question retrieval results; `reranker_usage` records the number of scoring calls, candidates and input tokens.
- `metrics.json`: overall scores. With local weights, `jev_requests`, `model_api_requests` and `model_api_cost_usd` are all 0; hardware and electricity costs are not counted.

To resume, repeat all original options and add `--resume output/sag2/<run>` (it cannot be combined with `--output-dir`). Finished questions are skipped, and a scoring call with the same model configuration and the same input reads the saved output. Resuming requires an identical `config.json`, including the code files and model files whose SHA256 is recorded. On failure the program raises an error; it never switches model or service.

## Scoring through an HTTP /rerank service

`--backend http` sends Qwen scoring to a vLLM-style `/rerank` service (for example one serving Qwen3-Reranker-8B). The rest of the retrieval pipeline is the same as with local weights:

```bash
uv run python scripts/run_sag2_benchmark.py \
  --mode local --reranker qwen --backend http \
  --dataset musique --concurrency 4
```

You must deploy the service yourself; this repository does not provide one. The environment variables involved (they match `.env.example`; full details are in [Environment variables and configuration](configuration.md)):

| Environment variable | Meaning | Command-line override |
|---|---|---|
| `RERANK_BASE_URL` | Service URL; must end with `/rerank`; required | `--rerank-base-url` |
| `RERANK_MODEL_NAME` | Model name the service lists under `/v1/models`; defaults to `Qwen/Qwen3-Reranker-8B` | `--rerank-model` |
| `RERANK_API_KEY` | Leave empty for a service without authentication; never written to `config.json` or request files | none |

This backend needs neither `--model-path` nor the `local` dependency group, and works only with `--mode local` and `--reranker qwen`. `--concurrency` is also the limit on concurrent requests to the service.

At startup the program calls the service's `/v1/models`, `/version` and `/tokenize` (their base address is `RERANK_BASE_URL` with the trailing `/rerank`, and a `/v1` before it, removed). The service must therefore expose these three endpoints, and `/v1/models` must list the model named by `RERANK_MODEL_NAME`.

The prompt template is assembled by this program: vLLM's `/rerank` endpoint does not apply Qwen's prompt template and does not use the `instruction` field of the request. The program builds the system prompt, `<Instruct>`, `<Query>`, `<Document>` and the closing tokens itself and sends them as the text of `query` and `documents`. A self-check runs at startup: a relevant passage must score above 0.5, an irrelevant one below 0.5, and the `prompt_tokens` reported by the service must equal the token count `/tokenize` gives for the same text. If any of these fails, the program exits with an error.

The service has a context limit (`max_model_len`). An over-long request gets HTTP 400 from the service rather than being truncated. Under the `sag2` protocol the program then drops the last evidence passage and resends, repeating until the request fits; if it is still too long with no evidence left, an error is raised. Scoring calls that dropped evidence record `evidence_dropped` (the number of passages dropped) under `reranker_usage.batches` in `details.jsonl`, and `metrics.json` sums them as `evidence_trimmed_rounds`. Candidate text is never truncated.

Timeouts, connection errors and HTTP 408, 429, 500, 502, 503 and 504 are retried, with at most 6 attempts per request.

`local_model` in `config.json` records the service URL, the model name, `max_model_len` and `server_version`; after the service changes version or model, `--resume` refuses to continue because the configuration differs. With this backend, `model_api_requests` in `metrics.json` equals the number of scoring requests and `model_api_cost_usd` is `null`. Resending the same request may return scores that differ on the order of 1e-3; to reproduce a run question by question, use the outputs saved under `requests/<question index>/` (that is, use `--resume`).

## Retained ablation results

[`results/rerank/summary.json`](../results/rerank/summary.json) keeps the summaries of 7 evaluations of 1,000 questions each, 6 of them with per-question records (described in [`results/rerank/README.md`](../results/rerank/README.md)). Values are percentages; "All evidence@10" is the share of questions whose top 10 passages contain all gold evidence.

MuSiQue:

| Method | Reranker | R@1 | R@2 | R@5 | R@10 | All evidence@10 |
|---|---|---:|---:|---:|---:|---:|
| BM25 | none | 28.71 | 37.50 | 47.66 | 54.50 | 17.5 |
| BM25 + single-round rerank | `qwen3-rerank` | 31.66 | 45.44 | 60.17 | 66.88 | 32.5 |
| BM25 + single-round rerank | `jina-reranker-v3.5` | 35.01 | 52.18 | 63.04 | 67.43 | 34.7 |
| SAG2, three scoring rounds | `qwen3-rerank` | 22.64 | 34.75 | 55.55 | 71.61 | 44.6 |
| SAG2, three scoring rounds | `Qwen/Qwen3-Reranker-0.6B` | 25.67 | 40.81 | 62.54 | 74.18 | 48.4 |
| SAG2, three scoring rounds | `jina-reranker-v3.5` | 31.03 | 50.38 | 65.61 | 72.13 | 43.8 |
| SAG2 + JEV (control from the same batch) | none | 34.24 | 62.34 | 80.59 | 86.61 | 69.0 |

SAG2 with three scoring rounds (`jina-reranker-v3.5`) on the three datasets, with controls from the same batch:

| Dataset | Method | R@1 | R@2 | R@5 | R@10 | All evidence@10 |
|---|---|---:|---:|---:|---:|---:|
| MuSiQue | BM25 | 28.71 | 37.50 | 47.66 | 54.50 | 17.5 |
| MuSiQue | SAG2 + Jina | 31.03 | 50.38 | 65.61 | 72.13 | 43.8 |
| MuSiQue | SAG2 + JEV | 34.24 | 62.34 | 80.59 | 86.61 | 69.0 |
| 2WikiMultiHopQA | BM25 | 40.25 | 58.18 | 67.08 | 71.58 | 41.5 |
| 2WikiMultiHopQA | SAG2 + Jina | 43.10 | 70.15 | 80.80 | 86.95 | 67.9 |
| 2WikiMultiHopQA | SAG2 + JEV | 43.55 | 85.50 | 97.35 | 97.43 | 93.1 |
| HotpotQA | BM25 | 39.75 | 58.05 | 74.45 | 86.95 | 74.4 |
| HotpotQA | SAG2 + Jina | 46.75 | 85.55 | 94.35 | 97.00 | 94.3 |
| HotpotQA | SAG2 + JEV | 48.30 | 93.60 | 98.45 | 99.00 | 98.1 |

What to keep in mind when reading these tables:

- All 7 reranker scores were obtained through a third-party `/rerank` API; no full evaluation was run with weights on a local machine. They are not evidence that a local backend yields the same numbers.
- `qwen3-rerank` is a model ID on that third-party API. Its parameter count is unknown, and it is not the same as `Qwen/Qwen3-Reranker-0.6B`.
- The "three scoring rounds" runs (initial retrieval plus 2 expansion rounds) also applied a diversity rerank (DPP) to the final top 10. That code has been removed from the repository, so these 5 results are kept but cannot be reproduced with the current repository; local mode in the current code does not include that step. The two single-round runs did not use it.
- Single-round and three-round runs differ in instruction, query content, final reranking and number of expansion rounds at once.
- The `Qwen/Qwen3-Reranker-0.6B` run keeps only its aggregate scores, with no per-question records.
- SAG2 + JEV in these tables is a control run from the same batch as these evaluations. It is a different run from the paper result used in the main table of the [SAG2 README](../README.md).

Offline verification:

```bash
uv run python scripts/verify_rerank_results.py
uv run pytest -q
```

`verify_rerank_results.py` takes no command-line options. It checks the SHA256 of the 6 per-question record files, checks question identity against the questions in `dataset/`, and recomputes recall per question and in aggregate, with no inference and no network access. The files of the three paper datasets must be present first (see the download command above).

## Jina MLX inference time

On an M4 Pro with 64 GB and BF16 weights, the median of three measurements after warm-up was 0.082 s for 512 input tokens, 1.054 s for 4,096 tokens and 41.616 s for 32,768 tokens; loading the model took about 2.02 s. The inputs were synthetic English candidates. A full retrieval involves several scoring rounds plus lexical expansion and takes longer than a single scoring call.
