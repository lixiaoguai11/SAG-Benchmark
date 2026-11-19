# Agentic SAG2: an optional extension of SAG2

**English** | [简体中文](agentic-CN.md)

Run every command on this page from the repository root. Related pages: [SAG2 README](../README.md) · [Reproduction commands](reproduction.md) · [Environment variables and configuration](configuration.md) · [Datasets](datasets.md) · [Original SAG project](https://github.com/Zleap-AI/SAG)

Agentic SAG2 is an optional mode built on SAG2. It uses the same SQLite FTS5 index and the same retrieval code as plain SAG2.

- **SAG2** retrieves passages for the question, picks terms from the evidence, retrieves linked passages, and has JEV score every round.
- **Agentic SAG2** hands SAG2 to an LLM as a tool. With each tool call the LLM passes the relations it has confirmed and the ones still unresolved. It decides what to search next and when to stop, then selects and ranks the final passages from those the tool returned.

This mode runs against an OpenAI-compatible model API (`/responses` or `/chat/completions`). It needs neither the Codex CLI nor a Codex account. The model, the API type, the reasoning effort and the number of expansion rounds per SAG2 call are all configurable.

Indexing is local text processing only: no LLM calls, no embedding model, and no passage graph built in advance.

## Retained retrieval results

Each dataset has 1,000 questions; values are percentages. The SAG row is quoted from Table 4 of the original SAG paper, the SAG2 row is the paper's main-table result, and the Agentic SAG2 row comes from the per-question records kept under [`results/agentic/`](../results/agentic/README.md).

![Retrieval results for SAG, SAG2 and Agentic SAG2](../assets/agentic-retrieval.png)

| Method | MuSiQue R@5 / R@10 | 2Wiki R@5 / R@10 | HotpotQA R@5 / R@10 |
|---|---:|---:|---:|
| SAG | 80.36 / 83.37 | 93.34 / 93.57 | 96.50 / 97.70 |
| SAG2 | 80.675 / 86.617 | 97.350 / 97.425 | 98.450 / 99.000 |
| **Agentic SAG2** | **92.200 / 95.392** | **99.875 / 99.875** | **99.300 / 99.650** |

| Questions whose top 10 contain all gold evidence | MuSiQue | 2Wiki | HotpotQA |
|---|---:|---:|---:|
| SAG2 | 695 | 931 | 981 |
| Agentic SAG2 | 891 | 997 | 994 |

### Where the retained results come from

[`results/agentic/provenance.json`](../results/agentic/provenance.json) records the settings of this run:

| Field | Value |
|---|---|
| `model` | `gpt-6.1-sol` |
| `reasoning_effort` | `high` |
| `max_sag2_calls` (searches allowed per question) | 3 |
| `atomic_expansions` (expansion rounds per SAG2 call) | 1 |
| `return_k` (passages returned per call) | 20 |
| `final_k` (passages selected at the end) | 10 |
| `concurrency` | 20 |
| `evaluation_harness` | `Native MCP (Codex CLI)` |

Three things to know:

- These scores were produced inside the Codex CLI with SAG2 exposed as a native MCP tool. They were not produced by `scripts/run_sag2_benchmark.py --mode agentic`.
- The repository holds no record of a full run of the three datasets through the `--mode agentic` entry point with the same settings, so whether that entry point reproduces the same scores has not been verified.
- `provenance.json` does not record the JEV model version or the chunk length used in that run. The retained `questions.jsonl` files have no `answer` field either, while the prompt of the current entry point also asks the model for an answer (see [The answer field and EM/F1](#the-answer-field-and-emf1)).

The retained results can be checked offline; see [Offline verification](#offline-verification).

## How retrieval proceeds

1. The LLM receives the original question and the retrieval rules. Its first `sag2_search` call must use the original question verbatim; otherwise the tool returns an error and runs no search.
2. The tool runs SAG2 once: BM25 first, then the configured number of term-expansion rounds with JEV scoring. It returns the ID, title and text of the top `--return-k` passages to the LLM.
3. The LLM reads the results and updates `confirmed_relations` (each must cite passage IDs that were returned) and `unresolved_relations`. It may call the tool again for a missing relation, or finish.
4. The LLM outputs the final JSON: `answer`, `ranked_ids`, `confirmed_relations` and `unresolved_relations`. The program checks that `ranked_ids` holds exactly `--top-k` distinct passage IDs that the tool actually returned, maps them back to the source passages, deduplicates by document and computes recall.

The model decides what to search, when to stop and how to rank; there is no separate planning or review step. The JEV scoring prompt is unchanged. From the second search on, the request sent to JEV also carries the original question, the earlier queries and the evidence passages already returned, so scoring stays tied to the original question. At most the 40 most recent evidence passages are included; if a request exceeds the 32,000-token limit, the program retries with 20 and then with none.

The prompt and tool definitions are in `prompts/agentic_sag2.txt`, `prompts/sag2_tool.json` and `prompts/agentic_result.json`. When `--max-tool-calls`, `--return-k` or `--top-k` differs from the numbers written in the prompt (3, 20 and 10), the program rewrites those numbers in the prompt.

## Options

The table lists defaults under `--mode agentic`. `uv run python scripts/run_sag2_benchmark.py --help` is authoritative.

| Option | Default | Notes |
|---|---:|---|
| `--llm-model` | `gpt-6.1-sol` | Falls back to `LLM_MODEL` |
| `--llm-base-url` | `https://api.openai.com/v1` | Falls back to `LLM_BASE_URL`; must include `/v1` |
| `--llm-api` | `responses` | `responses` or `chat`; falls back to `LLM_API` |
| `--llm-api-key-env` | `LLM_API_KEY` | Name of the environment variable holding the model API key; if it is empty, `OPENAI_API_KEY` is read instead |
| `--reasoning-effort` | `high` | `default`, `none`, `low`, `medium`, `high`, `xhigh` or `max`; `default` sends no reasoning parameter; falls back to `LLM_REASONING_EFFORT` |
| `--expansions` / `--max-hops` | 1 | Expansion rounds per SAG2 call, 0–4 |
| `--max-tool-calls` | 6 | Maximum number of searches executed per question |
| `--return-k` | 20 | Passages returned per tool call |
| `--top-k` | 10 | Passages selected at the end |
| `--candidate-k` | 100 | Lexical candidate limit per search |
| `--seed-k` | 10 | Number of expansion seeds |
| `--expansion-term-limit` | 20 | Expansion terms per round |
| `--concurrency` | 10 | Questions processed at the same time; the HTTP connection limit takes the same value |
| `--agentic-search` | `sag2` | Search method behind the tool: `sag2`, `bm25` or `dense` |

Constraint: `5 <= --top-k <= --return-k <= --candidate-k`.

The three values of `--agentic-search`:

- `sag2`: full SAG2. Needs a JEV key (`OPENROUTER_API_KEY` or `JEV_API_KEY`).
- `bm25`: returns passages in FTS5 BM25 order with no term expansion, no JEV call and no reranking. It serves as a like-for-like control and needs no JEV key.
- `dense`: sends the query to an embedding service and takes candidates by cosine similarity from an Elasticsearch vector index, without calling JEV. You must provide the vector index and the embedding service yourself; this repository does not. Set `ES_HOST`, `ES_INDEX`, `ES_DATA_SOURCE_ID`, `ES_USERNAME`, `ELASTIC_PASSWORD`, `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL_NAME` and `EMBEDDING_API_KEY` (`--es-index`, `--es-data-source-id` and `--embedding-model` override three of them). The required index fields are described in [Environment variables and configuration](configuration.md) and in `.env.example`.

With `bm25` or `dense`, `config.json` gains an `agentic_search` field; with the default `sag2` the field is not written.

In this mode the SAG2 search inside the tool takes only `--candidate-k`, `--seed-k`, `--expansions` and `--expansion-term-limit`. Options such as `--jev-payload-style`, `--jev-criterion`, `--jev-question-type`, `--jev-concurrency`, `--name-extractor` and `--hop2-*` are not passed to it, so the search inside the tool always runs with the code defaults of those options. `--first-stage dense`, `--expansion-retrieval dense`, `--scorer embedding|qwen-chat|qwen-rank` and `--expansion-seed-query` work only with `--mode sag2`.

Behaviour of the two API types:

- `responses`: uses native tool calling and structured output (JSON Schema). The conversation history keeps every output item, including encrypted reasoning items. The provider must support both features.
- `chat`: the conversation history keeps full messages, tool calls, tool results and any reasoning fields the provider returns. When a response has no structured `tool_calls` field, the program parses tool calls written as `<function=...>` / `<parameter=...>` tags in the message text. The final JSON is also extracted from the text and may be surrounded by prose or a Markdown code block. Every request carries `chat_template_kwargs: {"enable_thinking": false}`, and there is no command-line switch for it; the endpoint must accept this extra field (vLLM and SGLang do; some OpenAI-compatible gateways return 400 on unknown fields).

The program never switches API type or model on failure.

## Quick start

You need Python 3.11+, `uv` and a C compiler. The first run compiles the SQLite ranking extension automatically; install Xcode Command Line Tools on macOS or GCC on Linux.

```bash
uv sync --frozen
test -f .env || cp .env.example .env
```

Fill in `.env`. For an OpenAI-compatible Responses API:

```dotenv
OPENROUTER_API_KEY=your_jev_key
JEV_BASE_URL=https://openrouter.ai/api/alpha/decisions
JEV_MODEL=typesafe/jev-1.13

LLM_API_KEY=your_llm_api_key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-6.1-sol
LLM_API=responses
LLM_REASONING_EFFORT=high
```

All environment variables are listed in [Environment variables and configuration](configuration.md).

```bash
# Download the missing files of the three paper datasets and build indexes; no model is called
uv run python scripts/run_sag2_benchmark.py --datasets paper --download --index-only

# Try the first 10 MuSiQue questions; retrieval still covers the full corpus
uv run python scripts/run_sag2_benchmark.py --mode agentic --dataset musique --limit 10 \
  --max-tool-calls 3 --output-dir output/sag2/agentic-musique

# Resume that run; the model, API type and all other options must match the original run
uv run python scripts/run_sag2_benchmark.py --mode agentic --dataset musique --limit 10 \
  --max-tool-calls 3 --resume output/sag2/agentic-musique

# Use a model served by OpenRouter and reuse its API key
uv run python scripts/run_sag2_benchmark.py --mode agentic --dataset musique --limit 10 \
  --llm-base-url https://openrouter.ai/api/v1 --llm-model openai/gpt-6.1-sol \
  --llm-api responses --llm-api-key-env OPENROUTER_API_KEY

# Use 2 expansion rounds per SAG2 call
uv run python scripts/run_sag2_benchmark.py --mode agentic --dataset musique --expansions 2

# Use a model behind the Chat API and send no reasoning parameter
uv run python scripts/run_sag2_benchmark.py --mode agentic --llm-api chat \
  --llm-model "$MODEL_ID" --reasoning-effort default --dataset musique --limit 10

# BM25-only tool (control); needs no JEV key
uv run python scripts/run_sag2_benchmark.py --mode agentic --agentic-search bm25 \
  --dataset musique --limit 10

# Plain SAG2 for comparison: 2 expansion rounds by default
uv run python scripts/run_sag2_benchmark.py --mode sag2 --datasets paper
```

The model API is called directly from the machine running the command. API keys are read from the environment or `.env` and are never written to `config.json`, command-line arguments or request records. `--env-file` selects a different configuration file.

`--limit` only limits the number of questions evaluated; the corpus stays complete. `--datasets paper` means musique, 2wikimultihopqa and hotpotqa. `--datasets all` (the default) covers 10 datasets, of which only these three can be fetched with `--download`. Data sources are described in [Datasets](datasets.md) and [dataset/README.md](../dataset/README.md).

### Full run of the three datasets with the retained settings

```bash
uv run python scripts/run_sag2_benchmark.py --mode agentic --datasets paper \
  --llm-model gpt-6.1-sol --llm-api responses --reasoning-effort high \
  --expansions 1 --max-tool-calls 3 --return-k 20 --top-k 10 --concurrency 20
```

The code default of `--max-tool-calls` is 6 and the retained results used 3, so `--max-tool-calls 3` must be passed explicitly. Every value in this command matches `provenance.json`, but as stated in [Where the retained results come from](#where-the-retained-results-come-from), it has not been verified that this command yields the retained scores. Commands for the other experiments are in [Reproduction commands](reproduction.md).

## Output files and resuming

The default run directory is `output/sag2/<timestamp>/` under the repository root (the timestamp is UTC, formatted `YYYYMMDD_HHMMSS_microseconds`). `--output-dir` selects a directory instead, which must not exist yet. `summary.json` in the run directory aggregates all datasets; the files below sit in each `<dataset>/` subdirectory:

- `config.json`: options, plus SHA256 hashes of the data files and code files.
- `details.jsonl`: one line per question with the retrieved passages, recall metrics, `final` (the model's final JSON), `ranked_chunk_ids`, `search_calls`, `llm_usage` and `jev_usage`.
- `metrics.json`: overall scores, all-evidence rates, search count, token counts, request counts and cost.
- `search_results.json` / `bm25_results.json`: the final retrieval results and the BM25 comparison on the same questions.
- `requests/<question index>/`: `llm/` and `jev/` hold every request with its response (the API key is replaced by `<REDACTED>`); `conversation.json` holds the full conversation, the tool-call trace and the final JSON.

Resume with `--resume <run directory>`; it cannot be combined with `--output-dir`. Resuming requires an identical `config.json`: the same options and data files, and no change to `scripts/sag2.py`, `scripts/agentic_sag2.py`, the prompts or any other file whose SHA256 is recorded. Finished questions are skipped. For unfinished questions, a request whose content is identical to one that already succeeded reads the saved response and is not sent again.

What happens when a request fails:

- Timeouts, connection errors and HTTP 408, 429, 500, 502, 503 and 504 are retried up to 3 times; HTTP 499 is retried without limit. Every attempt is saved separately as `<request hash>.attempt-<number>.json`. Any other status raises an error.
- A response that returned 200 but cannot be parsed, or that carries an `error` field, raises an error and stays on disk. When a later run meets the same request, it asks you to inspect that file first and does not resend automatically.
- A model response that did not finish normally raises an error (Responses `status` other than `completed`, or Chat `finish_reason` other than `stop` / `tool_calls`).
- When the final JSON fails validation, or the model calls a tool that does not exist, the program appends a correction message and requests again (the message differs, so it is billed as a new request). Each question gets at most 2 corrections. On a further failure no error is raised: the program ranks the passages already retrieved for that question by their best rank across the searches, takes the top `--top-k`, writes the question to `details.jsonl` as usual, and records `fallback_rationale` (the reason) and `rejected_final` (the last rejected output) in `final`.
- The number of model request rounds per question is capped at `--max-tool-calls` plus 10; reaching the cap is handled the same way as the previous item.

## The answer field and EM/F1

`answer` in the final JSON is the model's answer to the original question. The prompt asks for the shortest span supported by the retrieved passages (a name, a date or yes/no) and for an empty string when the passages do not answer the question. A missing or non-string `answer` fails validation. It is stored as `final.answer` in each line of `details.jsonl`.

`scripts/score_agentic_answers.py` computes EM and F1 for these answers offline, without calling any model:

```bash
# Score one dataset subdirectory and write the summary and per-question results to qa_answer_metrics.json there
uv run python scripts/score_agentic_answers.py output/sag2/<run>/musique --dataset musique --write

# Compare several runs
uv run python scripts/score_agentic_answers.py output/sag2/<run-a>/musique output/sag2/<run-b>/musique
```

- The positional arguments are one or more dataset subdirectories containing `details.jsonl`. `--dataset` defaults to `musique`; gold answers are read from that dataset's file under `dataset/`.
- Normalization: lowercase, remove English punctuation, drop the whole words `a` / `an` / `the`, collapse whitespace. EM is 1 when the normalized prediction equals any gold answer (aliases included). F1 is the maximum token-level F1 over the gold answers.
- The output is JSON with one item per directory: `rows`, `scored`, `missing_answer_field` (lines without an `answer` field, excluded from the denominator), `empty_answer`, `metrics.exact_match`, `metrics.f1`, and scores grouped by `search_calls`. Without `--write` the script only prints and writes no file.

## Cost and tokens

When the provider reports a cost in `usage.cost` of the response, it is recorded as `provider_cost_usd`. If any request lacks that field, the aggregate is `null`; an unknown cost is never treated as 0. Input token counts already include cached input, and output token counts already include reasoning tokens, so the parts must not be added again.

![Tokens and cost of SAG2 and Agentic SAG2](../assets/agentic-tokens-cost.png)

Token counts and costs of the retained results are in `results/agentic/<dataset>/summary.json`. The model cost there (`sol_api_equivalent_usd`) is an estimate from token counts at standard API prices, not an actual bill. The JEV cost (`jev_equivalent_usd`) is computed over all requests, including those answered from saved responses without being sent again; the cost of requests actually sent is recorded separately as `jev_recorded_new_usd`. In a `--mode agentic` run, `llm_provider_cost_usd` and `jev_provider_cost_usd` in `metrics.json` record the costs returned by the providers.

## Offline verification

```bash
# Check the 3,000 retained Agentic results without calling a model
uv run python scripts/verify_agentic_results.py

uv run pytest -q
uv run ruff check scripts tests
```

`verify_agentic_results.py` checks the SHA256 of the files under `results/agentic/` and recomputes recall for every question from the questions and gold evidence in `dataset/`, so the files of the three paper datasets must be present first (see the download command above). It takes no command-line options.
