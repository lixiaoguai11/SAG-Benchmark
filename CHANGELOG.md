# Changelog

本文件记录对本项目的重要改动，格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [Semantic Versioning](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### Added

- `scripts/verify_paper_results.py`：离线复核保留的论文主实验、八组对照与企业检索结果。
- 结果汇总与耗时脚本：`merge_runs.py`（合并分段运行，或以一次运行为底覆盖重跑的题）、
  `paired_difference.py`（同题差值与 bootstrap 95% 区间）、`metrics_by_hops.py`（按跳数拆分
  Recall@k）、`jev_timing.py`（耗时实测值与换算值）、`replay_local_timing.py`（回放本地检索
  步骤并计时）、`enterprise_source_recall.py`（企业数据集按文档来源分四类的召回）。
- `materialize_enterprise_tier.py`：把 EnterpriseRAG-Bench 某一档的 `corpus.parquet` 展开成
  `build_enterprise_index.py` 能读的目录。
- `run_sag2_benchmark.py --datasets paper`：只选 `musique`、`2wikimultihopqa`、`hotpotqa`。
- `run_sag2_badcase.py` 写出 `details.jsonl`，并新增 `--all-questions`。
- `run_paper_controls.py` 新增 `--jev-base-url`、`--jev-model`、`--expected-model`。
- 可选依赖 `parquet`（pyarrow）、`paper-bm25`（rank-bm25、numpy、pyarrow）、`stem`
  （snowballstemmer）。
- 环境变量：`JEV_COST_FIELD`、`SAG_ENTERPRISE_DIR`、`ES_INDEX`、`ES_DATA_SOURCE_ID`。
- `.env.example` 补上 `JEV_API_KEY`、`JEV_MAX_CONCURRENCY`、`JEV_COST_FIELD`，稠密检索、
  embedding 服务与 `--scorer qwen-chat` / `qwen-rank` 各节，以及只从 shell 环境读取的四个
  路径类变量的说明。
- 文档：`docs/` 下的数据集、复现、EnterpriseRAG-Bench、配置四篇说明（中英文各一份），
  `scripts/README.md` 改为英文的脚本索引并新增 `scripts/README-CN.md`。

### Changed

- 以下各项改由环境变量或命令行选项给出，代码里不再有固定的路径或服务地址：
  - EnterpriseRAG-Bench 数据目录：各企业数据集脚本的 `--dataset-dir`，默认值取 `SAG_ENTERPRISE_DIR`；
  - 单次 JEV 请求的输入 token 上限、候选数上限与费用字段：只由 `JEV_CONTEXT_BUDGET`、
    `JEV_QUESTION_LIMIT`、`JEV_COST_FIELD` 决定；
  - 稠密检索的 Elasticsearch 索引名与数据源 id：`--es-index` / `ES_INDEX`、
    `--es-data-source-id` / `ES_DATA_SOURCE_ID`；
  - `run_paper_controls.py` 的 JEV 接口地址与模型名；
  - `run_paper_controls.py`、`run_enterprise.py` 等脚本的 `--env-file` 默认值也取 `SAG_ENV_FILE`。
- `--download` 只下载上游发布里有的三个论文数据集；其余数据集缺文件时报错并指出对应的转换脚本。
- 输出里的时间戳统一用 UTC。
- `run_enterprise_tiers.py --with-unlabeled` 在某一档有标签评测失败时跳过该档的无标签评测。
- 缺 pyarrow 或 tokenizers 时，对应的测试会被跳过；测试不再读取仓库根目录的 `.env`。

### Removed

- 六个依赖本地运行结果的检查脚本：`check_ner_ablation.py`、`check_tokenizer_ablation.py`、
  `check_dense_expansion.py`、`dump_stateful_requests.py`、
  `dump_evidence_ablation_requests.py`、`run_evidence_ablation.py`。

## [0.1.0] - 2026-11-06

首个随仓库记录的版本，汇总当前实现状态：

### Added

- SAG2 与 Agentic SAG2 检索实现（BM25 + JEV 打分，agentic 多跳流程）。
- 基准评测套件：MuSiQue、2WikiMultiHopQA、HotpotQA（HippoRAG 2 数据）、
  EnterpriseRAG-Bench、CRUD 三个切分、DecisionRAG 四个数据集
  （MultiDoc2Dial、ConditionalQA、MTRAG、NaturalQuestions）、LIMIT 三个版本
  （`limit_full`、`limit_small`、`limit_small_synonyms`，仅点名运行）的转换与检索评测。
- 离线验证脚本（`verify_agentic_results.py`、`verify_rerank_results.py`）
  及各类对照 / 消融脚本。
