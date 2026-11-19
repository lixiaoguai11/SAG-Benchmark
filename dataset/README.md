# dataset/

**English** | [简体中文](README-CN.md)

This directory holds the benchmark data that `scripts/run_sag2_benchmark.py` reads. The JSON files are ignored by git, so a fresh clone contains only the two README files; you download or generate the data yourself.

Each dataset is a pair of files:

- `<name>.json`: the questions.
- `<name>_corpus.json`: the corpus.

`<name>` is the value passed to `--datasets`: `musique`, `2wikimultihopqa`, `hotpotqa`, `crud_1doc`, `crud_2docs`, `crud_3docs`, `multidoc2dial`, `conditionalqa`, `mtrag_cloud`, `naturalquestions`, `limit_full`, `limit_small`, `limit_small_synonyms`.

Sources, question and corpus counts, file format, conversion scripts and index building are documented in [docs/datasets.md](../docs/datasets.md). EnterpriseRAG-Bench is not stored here; see [docs/enterprise.md](../docs/enterprise.md).

## Common commands

Run from the repository root.

Download MuSiQue, 2WikiMultiHopQA and HotpotQA from the pinned HippoRAG 2 release and build their indexes:

```bash
uv run python scripts/run_sag2_benchmark.py --datasets paper --download --index-only
```

Download the converted files the authors publish for seven datasets (the three above plus `multidoc2dial`, `conditionalqa`, `mtrag_cloud`, `naturalquestions`):

```bash
uv pip install huggingface_hub
hf download XiaoGuaiLi/RAG-dataset --repo-type dataset \
  --include "*.json" --exclude "narrativeqa*" --local-dir dataset
```

Keep `--include "*.json"`; without it the download overwrites this README.

Build the index of any dataset whose two files are present, without calling a model:

```bash
uv run python scripts/run_sag2_benchmark.py --datasets multidoc2dial --index-only
```

CRUD and LIMIT are produced with `scripts/convert_crud_dataset.py` and `scripts/convert_limit_dataset.py`; the four DecisionRAG datasets can also be rebuilt from raw data with `scripts/convert_decisionrag_datasets.py`. See [docs/datasets.md](../docs/datasets.md#4-preparing-each-dataset).

Third-party data keeps the license of its upstream release.
