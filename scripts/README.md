# Script Index

**English** | [简体中文](README-CN.md)

Every Python file under `scripts/`, grouped by what it is for. Paths are relative to the repository root, and commands are run from there:

```bash
uv run python scripts/<name>.py --help
```

The scripts are flat files that import each other directly; there is no package to install. Every script with a command-line entry accepts `--help`, except the two `verify_*` scripts, which take no arguments.

How to read the tables:

- **Required arguments** lists only the arguments that must be given. "None" means the script runs with its defaults.
- **Model service** names the service the script sends requests to. "None" means it runs offline.
- **Extra** is the optional dependency to install first, with `uv sync --extra <name>` or, for the local reranker, `uv sync --group <name>`.
- JEV settings (`JEV_BASE_URL`, `JEV_MODEL`, the API key) and the other service settings come from `.env`; see the [configuration guide](../docs/configuration.md).

Related documents: [reproduction guide](../docs/reproduction.md) · [dataset guide](../docs/datasets.md) · [EnterpriseRAG-Bench guide](../docs/enterprise.md)

## Core Libraries

Imported by the other scripts; none of them has a command-line entry.

| File | Purpose | Model service | Extra |
|---|---|---|---|
| `sag2.py` | The SAG2 algorithm: corpus index (`CorpusIndex`), tokenizers, BM25 retrieval, term expansion, the JEV client (`JevClient`) and `search_sag2` | JEV | `ner` for the spaCy-based options, `stem` for `--tokenizer anserini` |
| `sag2_common.py` | Shared defaults (`K_LIST`, candidate and seed counts, default JEV endpoint and model), index opening, JEV settings from `.env`, per-round metric reconstruction | JEV (through `sag2.py`) | None |
| `sag2_rank.py` | Compiles and loads the SQLite FTS5 ranking extension from `scripts/native/`; needs a C compiler on first use | None | None |
| `sag2_langfuse.py` | Writes one Langfuse trace per question for `--langfuse-trace` | Langfuse | `langfuse` |
| `sag2_controls.py` | Retrieval protocols of the MuSiQue paper controls (RM3, GAR-BM25, final-JEV-only and others) and a JEV client that saves every request | JEV | None |
| `chunking.py` | Default chunk policy `desktop-sentences-v1`: whole sentences packed to a target counted in UTF-16 units; defines `DEFAULT_CHUNK_CHARS` | None | None |
| `chunking_legacy.py` | Chunk policy `legacy-boundaries-v0`: cuts at the nearest paragraph, sentence or whitespace boundary, at most 120% of the target | None | None |
| `chunking_bge.py` | Chunk policy `bge-tokens-v1`: cuts by BGE WordPiece token counts, using the vocabulary in `scripts/assets/` or `SAG_BGE_VOCAB` | None | `bge` |
| `dense_retriever.py` | Dense candidates for `--first-stage dense` and `--expansion-retrieval dense`: embedding requests plus Elasticsearch kNN | Embedding service and Elasticsearch, both supplied by you | None |
| `embedding_scorer.py` | `--scorer embedding`: cosine similarity of embeddings in place of JEV scores | Embedding service | `bge` (token counting) |
| `qwen_chat_scorer.py` | `--scorer qwen-chat` and `qwen-rank`: an OpenAI-compatible chat model in place of JEV | Chat model service | None |
| `local_reranker.py` | Rerank engines for `--mode local`: local Qwen or Jina weights, or an HTTP `/rerank` service | Local weights, or your `/rerank` service with `--backend http` | group `local` or `local-mlx` |
| `model_api.py` | Provider-neutral HTTP requests with retries, on-disk replay of identical requests (`RequestJournal`) and usage accounting | The service of its caller | None |
| `agentic_sag2.py` | Agentic SAG2: a model calls SAG2 as a tool, then ranks the final passages; prompts are in `prompts/` | LLM API | None |
| `benchmark_data.py` | `DatasetLoader`: reads `<name>.json` and `<name>_corpus.json` in the three supported question-file shapes | None | None |
| `sample_identity.py` | Checks that result records carry an explicit dataset-native question id and cover the expected question set | None | None |
| `fileio.py` | JSON and JSONL read/write helpers | None | None |
| `enterprise_index.py` | Opens an EnterpriseRAG-Bench index read-only and checks its schema | None | None |
| `enterprise_official_prompts.py` | The official EnterpriseRAG-Bench answer-evaluation prompts, copied verbatim with the upstream commit and hash | None | None |

## Main Entry Points

| Script | Purpose | Required arguments | Reads | Writes | Model service | Extra |
|---|---|---|---|---|---|---|
| `run_sag2_benchmark.py` | Builds indexes and runs SAG2 (`--mode sag2`), Agentic SAG2 (`--mode agentic`) or local reranking (`--mode local`) on the registered datasets | None; `--datasets` defaults to `all` | `dataset/<name>.json`, `dataset/<name>_corpus.json`, `.env` | `.cache/sag2/*.sqlite`; `output/sag2/<run>/summary.json` and, per dataset, `config.json`, `details.jsonl`, `metrics.json`, `search_results.json`, `bm25_results.json`, `requests/` | JEV by default; LLM API in agentic mode; other services with `--scorer`, `--first-stage dense`, `--backend http`; none with `--index-only` | Depends on the options: `langfuse`, `bge`, `ner`, `stem`, group `local` |
| `search_local.py` | Searches your own JSON corpus with SAG2 and a local reranker; prints the results | `--corpus`, `--query`, `--model-path` | The corpus file and the model directory | `.cache/local-search/` (index); results go to the terminal | Local weights only | group `local` or `local-mlx` |

## Dataset Conversion

Each converter writes `<name>.json` and `<name>_corpus.json` into `dataset/` by default. None calls a model. Sources and download locations are in the [dataset guide](../docs/datasets.md).

| Script | Purpose | Required arguments | Reads | Writes | Extra |
|---|---|---|---|---|---|
| `convert_crud_dataset.py` | Converts the three CRUD splits and fills empty corpus titles with the first 40 characters of the text | `--source` | `<source>/crud_corpus.json` and the three `crud_*.json` question files | `crud_1doc.json`, `crud_2docs.json`, `crud_3docs.json`, `crud_1doc_corpus.json`, and two symlinks to that corpus | None |
| `convert_decisionrag_datasets.py` | Converts one of `multidoc2dial`, `conditionalqa`, `mtrag`, `naturalquestions` | `--dataset`; `--raw-root` unless `SAG_DECISIONRAG_RAW` is exported | The extracted source tree under `--raw-root` | `<name>.json`, `<name>_corpus.json` (`mtrag` writes `mtrag_cloud*`) | `parquet` |
| `convert_limit_dataset.py` | Converts the three LIMIT versions | `--raw-root` | `<raw-root>/LIMIT/`, `LIMIT-small/`, `LIMIT-small-synonyms/`, each with `corpus.jsonl`, `queries.jsonl`, `qrels.jsonl` | `limit_full*`, `limit_small*`, `limit_small_synonyms*` | None |

## EnterpriseRAG-Bench

`--dataset-dir` is the downloaded EnterpriseRAG-Bench directory. Every script below that has this option takes its default from `SAG_ENTERPRISE_DIR`, which must be exported in the shell; one of the two is required. The full workflow is in the [EnterpriseRAG-Bench guide](../docs/enterprise.md).

| Script | Purpose | Required arguments | Reads | Writes | Model service | Extra |
|---|---|---|---|---|---|---|
| `build_enterprise_index.py` | Builds and verifies an index of the full corpus, or of one tier with `--documents-jsonl` | `--dataset-dir` | `<dataset-dir>/documents/`, `questions.jsonl`, `download_manifest.json` | `--index-path` (default `.cache/sag2/enterprise.sqlite`); `--output-dir` (default `output/enterprise/index`) with `config.json`, `documents.jsonl`, `progress.json`, `summary.json` | None | `bge`, `ner` or `stem` only for the matching non-default options |
| `run_enterprise.py` | Runs SAG2 on the labeled questions (or the 30 unlabeled ones with `--unlabeled`) and reports document recall overall and by question type | `--dataset-dir` | The builder's `summary.json` (`--index-summary`), the index, `questions.jsonl`, `.env` | `--output-dir` (default `output/enterprise/evaluation`): `questions.json`, `progress.json`, `summary.json`, `qst_*.json`, `requests/` | JEV | None |
| `materialize_enterprise_tier.py` | Expands one tier's `corpus.parquet` from `XiaoGuaiLi/ERrag-Corpus-growth` into a directory that `build_enterprise_index.py` reads | `--parquet`, `--questions`, `--out-dir` | The parquet file and `questions.jsonl` | `<out-dir>/documents/`, `documents.jsonl`, `questions.jsonl` | None | `parquet` |
| `prepare_enterprise_tiers.py` | Writes the ordered document manifest of each of the 28 tiers from the frozen split, after checking it against the reference hashes | `--dataset-dir` | `datasets_enterprise_frozen/`, `<dataset-dir>/documents/`, `<dataset-dir>/scaffolds/`, `questions.jsonl` | `output/enterprise/tiers/<N>/documents.jsonl`, `tier.json`, and `local_content_hashes.json` | None | None |
| `run_enterprise_tiers.py` | Runs the tiers one after another: builds each tier index, then evaluates it, each in a subprocess | `--dataset-dir` | The manifests written by `prepare_enterprise_tiers.py` | `output/enterprise/tiers/<N>/index`, `<N>/evaluation`, `driver.log`, `status.jsonl`; indexes under `.cache/sag2/` | JEV (through `run_enterprise.py`) | None |
| `summarize_enterprise_tiers.py` | Collects the per-tier index and evaluation results into one table | None | `output/enterprise/tiers/` and `status.jsonl` | `output/enterprise/tiers/scaling_summary.csv` | None | None |
| `enterprise_combined_judge.py` | Answer score of one tier: a reader model answers from the retrieved text, then a judge model scores the answer with the official prompts | `--tier`, `--method`, `--dataset-dir` | The tier's `qst_*.json` retrieval results and `documents.jsonl`, `questions.jsonl`, `.env` | `output/enterprise/tiers/<N>/combined/<method>_.../`: one JSON per question and `summary.json` | Reader (`ANSWER_LLM_*`) and judge (`JUDGE_LLM_BASE_URL`, `JUDGE_LLM_API_KEY`, `--judge-model`) | None |
| `enterprise_paper_bm25.py` | The BM25 baseline of the paper *BM25 Wins at Scale* on one tier: 1,200-token chunks, `rank_bm25` scoring | `--tier`, `--corpus-meta`, `--dataset-dir` | The paper's `enterprise_corpus_meta.parquet`, `datasets_enterprise_frozen/`, `<dataset-dir>/scaffolds/`, `questions.jsonl` | `output/enterprise/tiers/<N>/evaluation_paper_bm25/qst_*.json` | None | `paper-bm25` |
| `enterprise_source_recall.py` | Splits the questions into four groups by the source of their gold documents and reports document-level R@10 and chunk-level R@1/2/5/10, for SAG2 and the same-run BM25 | The evaluation directory (positional) | `qst_*.json` and `questions.json` of that directory; optionally `--index-summary`, `--doc-sources`, `--documents-manifest` | Terminal; a JSON file with `--json` | None | `parquet` only when `--doc-sources` is a parquet file |

## CRUD

The three CRUD datasets are scored by an LLM judge instead of recall. Run `run_sag2_benchmark.py` first; these two scripts work inside its output directory.

| Script | Purpose | Required arguments | Reads | Writes | Model service | Extra |
|---|---|---|---|---|---|---|
| `run_crud_answers.py` | Generates an answer for each question from the retrieved passages | `--suite`, `--dataset` | `<suite>/<dataset>/search_results.json`, `.env` | `<suite>/<dataset>/judge/answers.jsonl` and the saved requests | Answer model (`ANSWER_LLM_*`) | None |
| `run_crud_judge.py` | Scores answers and retrieved context on four metrics: `answer_correctness`, `coverage_score`, `context_relevancy`, `evidence_recall` | `--suite`, `--dataset` | `judge/answers.jsonl`, `dataset/<dataset>.json`, `.env` | `judge/judge_results.jsonl`, `judge/judge_metrics.json` | Judge model (`JUDGE_LLM_*`) | `crud` |
| `crud_judge/` | Library used by the two scripts above: chat client (`chat.py`), judge prompts (`prompts.py`), JSON parsing (`parser.py`), context preparation (`context_utils.py`), the answer prompt (`quest_answer.txt`) and the four metrics in `metrics/` | No command-line entry | — | — | Judge model | `crud` |

## Controls and Reruns

| Script | Purpose | Required arguments | Reads | Writes | Model service | Extra |
|---|---|---|---|---|---|---|
| `run_paper_controls.py` | Runs the eight MuSiQue paper controls; a rerun with the same arguments reuses the saved successful requests. Linux and macOS only | None | `dataset/musique*.json`, `results/controls/request_caps.json`, `.env` | `output/paper-controls/` (every request and response, and the summaries) | JEV | None |
| `run_sag2_badcase.py` | Reruns the questions of an earlier run whose Recall@10 is below 1, or all of them with `--all-questions`, and classifies why each missed gold passage was missed | None; `--run-dir` defaults to the newest run under `output/sag2/` | `<run-dir>/<dataset>/details.jsonl` and `config.json`, the dataset files, `.env` | `output/sag2/badcase/` by default: `sag2_badcase.jsonl`, `sag2_badcase_summary.md`, `details.jsonl`; Langfuse traces unless `--no-langfuse` | JEV; Langfuse when credentials are set | `langfuse` for traces |
| `analyze_sag2_badcase.py` | Works out the miss reasons from existing Langfuse traces without rerunning retrieval | `--langfuse-run-tag` | Langfuse traces, `<run-dir>/<dataset>/details.jsonl`, the local index | `output/sag2/badcase/sag2_badcase_analysis.jsonl` and `.md` | Langfuse (read only) | None |
| `sweep_sag2_expansion.py` | Offline study of the expansion step: alternative term-scoring formulas, larger term budgets, deeper recall. `--build-snapshot` first builds a snapshot from Langfuse traces | None for the offline pass (it needs an existing snapshot); `--langfuse-run-tag` with `--build-snapshot` | The snapshot, the local index | `output/sag2/sweep_snapshot.jsonl`, `output/sag2/sweep_report.md` | Langfuse (read only) with `--build-snapshot`; otherwise none | None |

Limits of `run_sag2_badcase.py`: it takes only the JEV answer type and the name extractor from the original run's `config.json`. Chunking, tokenizer and payload style are not carried over, and the script has options only for `--sag2-max-hops`, `--candidate-k` and `--hop2-incoming-cap`. Merge its `details.jsonl` with the original run only when the original run used the defaults for the settings it cannot set.

## Result Summaries and Timing

These scripts read finished runs and send no model requests. They print to the terminal; `--json` also saves the output to a file.

| Script | Purpose | Required arguments | Reads | Writes | Extra |
|---|---|---|---|---|---|
| `merge_runs.py` | Merges runs done in segments into one score, or with `--base` overlays rerun questions on a full run. Questions are matched by `dataset_sample_id` | One or more runs (positional), or `--base` plus runs | Run directories, `details.jsonl` files, or `sag2_badcase.jsonl` | `--json`, `--out-details` when given | None |
| `paired_difference.py` | Per-question difference between two runs with a percentile bootstrap 95% interval | `--a`, `--b` | Two run directories or `details.jsonl` files | `--json` when given | None |
| `metrics_by_hops.py` | Recall@k split by hop count; with exactly two runs, also the paired difference per hop count. Needs question ids that start with the hop count, as in MuSiQue | One or more runs (positional) | Run directories, `dataset/<dataset>.json` | `--json` when given | None |
| `jev_timing.py` | Measured time and time converted from input token counts. Subcommands: `musique` (run directories), `enterprise` (evaluation directories), `formula` (numbers only) | A subcommand; `musique` and `enterprise` take directories; `formula` takes `--input-tokens`, `--requests`, `--questions` | `details.jsonl` and `metrics.json`, or `qst_*.json` and `requests/` | `--json` when given | None |
| `replay_local_timing.py` | Re-executes the local retrieval steps of a run from its saved traces and times them; reports the per-question median | The run directory (positional) | `<run>/<dataset>/config.json` and `details.jsonl`, the dataset files, the index under `.cache/sag2/` | `--json` when given | None |
| `score_agentic_answers.py` | Exact match and F1 of the final answers of agentic runs | One or more run directories (positional) | `details.jsonl` of each directory, `dataset/<dataset>.json` | `qa_answer_metrics.json` in each directory with `--write` | None |

## Result Verification

Both scripts take no arguments, make no model requests and need the three paper datasets in `dataset/`.

| Script | Purpose | Reads | Writes |
|---|---|---|---|
| `verify_paper_results.py` | Recalculates the retained paper results from question records: three 1,000-question datasets, eight controls and 470 EnterpriseRAG-Bench questions; `--dataset-dir` selects the question files | `results/`, `dataset/` | `results/verification.json` |
| `verify_agentic_results.py` | Checks the file hashes in `results/agentic/provenance.json`, recomputes recall for the 3,000 retained question records against the dataset files and compares with the retained summaries | `results/agentic/`, `dataset/` | Terminal only |
| `verify_rerank_results.py` | Checks hashes and recomputes the metrics of the six rerank experiments that have question records; the seventh is kept as a summary only | `results/rerank/`, `dataset/` | Terminal only |

## Other Files

| Path | Content |
|---|---|
| `native/` | C source of the SQLite FTS5 ranking extension (`sag_rank.c`) and the SQLite headers it compiles against; built on first use by `sag2_rank.py` |
| `assets/` | `bge-large-en-v1.5-vocab.txt`, the BGE WordPiece vocabulary used to count tokens, and a README stating its source |

## Which Scripts Write to `output/`

Nothing under `output/` or `.cache/` is tracked by git.

| Directory | Written by |
|---|---|
| `output/sag2/<timestamp>/` or `--output-dir` | `run_sag2_benchmark.py` |
| `output/sag2/badcase/` | `run_sag2_badcase.py`, `analyze_sag2_badcase.py` |
| `output/sag2/sweep_snapshot.jsonl`, `output/sag2/sweep_report.md` | `sweep_sag2_expansion.py` |
| `output/paper-controls/` | `run_paper_controls.py` |
| `output/enterprise/index/`, `output/enterprise/evaluation/` | `build_enterprise_index.py`, `run_enterprise.py` |
| `output/enterprise/tiers/` | `prepare_enterprise_tiers.py`, `run_enterprise_tiers.py`, `run_enterprise.py --tier`, `enterprise_paper_bm25.py`, `enterprise_combined_judge.py`, `summarize_enterprise_tiers.py` |
| Inside an existing run directory | `run_crud_answers.py` and `run_crud_judge.py` (`<dataset>/judge/`), `score_agentic_answers.py --write` |

The summary and timing scripts write a file only when `--json` or `--out-details` is given, at the path you name.

`run_sag2_benchmark.py` records in each `config.json` the hashes of the corpus, the question file and the source files it depends on. With `--resume` it recomputes them and refuses to continue if anything differs, so a run can be resumed only with the same arguments, data and code.
