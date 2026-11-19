# 贡献指南

## 环境准备

本仓库用 [uv](https://docs.astral.sh/uv/) 管理依赖，需要 Python >= 3.11。

```bash
uv sync
```

按需装可选依赖（对应 `pyproject.toml` 里的 extras）：

```bash
uv sync --extra langfuse    # --langfuse-trace 写侧 SDK
uv sync --extra crud        # CRUD 的 LLM judge 容错解析
uv sync --extra bge         # BGE WordPiece 词表数 token（--chunk-policy bge-tokens-v1、--scorer embedding）
uv sync --extra parquet     # 读 parquet：convert_decisionrag_datasets.py、materialize_enterprise_tier.py
uv sync --extra paper-bm25  # scripts/enterprise_paper_bm25.py
uv sync --extra stem        # --tokenizer anserini 的词干化
uv sync --extra ner         # spaCy：--name-extractor spacy 与 --tokenizer regex_stop / regex_clean / spacy
```

`ner` 还需要 `en_core_web_sm` 模型，它不在 PyPI 上，安装命令写在 `pyproject.toml` 的注释里。
一次装多个可选依赖时重复写 `--extra`。本地 Rerank 用依赖组：`uv sync --group local`
（Apple Silicon 上的 MLX 后端用 `--group local-mlx`）。

没有装 `parquet` 或 `bge` 时，依赖它们的测试会被跳过，不算失败。

## 跑测试

```bash
uv run pytest -q
```

## Lint

```bash
uv run ruff check scripts tests
```

ruff 配置在 `pyproject.toml`：line-length 100，target py311。

## CI

`.github/workflows/ci.yml` 在 push / pull_request 时跑：`uv sync --frozen`、
`uv run ruff check scripts tests`、`uv run pytest -q`。本地照上面两条命令跑即可。

## 不要手改 requirements.txt

`requirements.txt` 由 `uv export` 生成。依赖改动改 `pyproject.toml` 后重新导出，
不要直接手改 `requirements.txt`。新增可选依赖后还要运行 `uv lock` 更新 `uv.lock`。

## 运行结果与代码注释

运行产物写在 `output/`，索引写在 `.cache/`，两者都已被 gitignore，不要提交。`results/` 下是
随仓库发布的结果记录；要新增或替换其中的记录时，请在 pull request 里写明运行命令、模型版本
和输出里的 `config.json`，并同步更新 `results/README.md`。

代码注释和 docstring 只说明代码现在做什么，不写改动原因、失败记录或迁移过程；这些内容写在
pull request 说明和 `CHANGELOG.md` 里。

新增或修改命令行选项、环境变量时，同步更新 `.env.example`、`scripts/README.md` 与
`scripts/README-CN.md`，以及 `docs/` 下对应的中英文文档。

## 新增数据集

新增数据集要交两个文件，放在 `dataset/` 下：

- `dataset/<name>_corpus.json` — 语料，JSON 数组，每行 `{"id", "title", "text", ...}`，
  `id` 唯一。
- `dataset/<name>.json` — 题目，JSON 数组，每行
  `{"id", "question", "gold_docs", "gold_ids", ...}`。

`gold_docs` 是按 `gold_ids` 从语料行拼出的 `"title\ntext"`，与
`DatasetLoader.get_docs()` 逐字节一致。转换器放 `scripts/`，配套测试放 `tests/`。
（语料文件被 gitignore，不随仓库提交。）

## 提交信息

中文或英文均可，说明这次改了什么。

## 不要提交密钥

不要提交 `.env` 或任何密钥；`.env` 已被 gitignore。提交前检查 diff，确认没带出密钥。

## 行为准则

参与本项目即表示同意遵守 [行为准则](CODE_OF_CONDUCT.md)。
