# 脚本索引

[English](README.md) | **简体中文**

`scripts/` 下的全部 Python 文件，按用途分类。路径相对于仓库根目录，命令也在仓库根目录执行：

```bash
uv run python scripts/<name>.py --help
```

这些脚本是平铺的文件，彼此直接 import，不需要安装成包。有命令行入口的脚本都支持 `--help`；两个 `verify_*` 脚本例外，它们不接受任何参数。

表格的读法：

- **必填参数**只列必须给出的参数。「无」表示用默认值即可运行。
- **模型服务**是脚本会向其发请求的服务。「无」表示离线运行。
- **可选依赖**是需要先安装的可选依赖，用 `uv sync --extra <名称>` 安装；本地 Rerank 用 `uv sync --group <名称>`。
- JEV 的配置（`JEV_BASE_URL`、`JEV_MODEL`、密钥）和其他服务的配置来自 `.env`，见[配置说明](../docs/configuration-CN.md)。

相关文档：[复现指南](../docs/reproduction-CN.md) · [数据集说明](../docs/datasets-CN.md) · [EnterpriseRAG-Bench 指南](../docs/enterprise-CN.md)

## 核心库

被其他脚本 import，都没有命令行入口。

| 文件 | 用途 | 模型服务 | 可选依赖 |
|---|---|---|---|
| `sag2.py` | SAG2 算法：语料索引（`CorpusIndex`）、切词方案、BM25 检索、词项扩展、JEV 客户端（`JevClient`）和 `search_sag2` | JEV | 用到 spaCy 的选项需要 `ner`，`--tokenizer anserini` 需要 `stem` |
| `sag2_common.py` | 共用的默认值（`K_LIST`、候选数与起点数、默认 JEV 接口地址与模型名）、打开索引、从 `.env` 读 JEV 配置、按轮还原指标 | JEV（经 `sag2.py`） | 无 |
| `sag2_rank.py` | 编译并加载 `scripts/native/` 里的 SQLite FTS5 排序扩展；首次使用需要 C 编译器 | 无 | 无 |
| `sag2_langfuse.py` | 为 `--langfuse-trace` 把每道题写成一条 Langfuse trace | Langfuse | `langfuse` |
| `sag2_controls.py` | MuSiQue 论文对照实验的检索流程（RM3、GAR-BM25、仅最终 JEV 等），以及一个保存每次请求的 JEV 客户端 | JEV | 无 |
| `chunking.py` | 默认切块方法 `desktop-sentences-v1`：把完整句子装进片段，目标长度按 UTF-16 单位计；定义 `DEFAULT_CHUNK_CHARS` | 无 | 无 |
| `chunking_legacy.py` | 切块方法 `legacy-boundaries-v0`：在最近的段落、句子或空白处切开，长度不超过目标的 120% | 无 | 无 |
| `chunking_bge.py` | 切块方法 `bge-tokens-v1`：按 BGE WordPiece 的 token 数切，词表用 `scripts/assets/` 里的那份或 `SAG_BGE_VOCAB` 指定的文件 | 无 | `bge` |
| `dense_retriever.py` | 为 `--first-stage dense` 和 `--expansion-retrieval dense` 取稠密检索候选：请求 embedding，再做 Elasticsearch kNN | embedding 服务与 Elasticsearch，均需自备 | 无 |
| `embedding_scorer.py` | `--scorer embedding`：用 embedding 的余弦相似度代替 JEV 分数 | embedding 服务 | `bge`（数 token 用） |
| `qwen_chat_scorer.py` | `--scorer qwen-chat` 与 `qwen-rank`：用 OpenAI 兼容的 chat 模型代替 JEV | chat 模型服务 | 无 |
| `local_reranker.py` | `--mode local` 的评分引擎：本地 Qwen 或 Jina 权重，或 HTTP `/rerank` 服务 | 本地权重；`--backend http` 时为自备的 `/rerank` 服务 | 依赖组 `local` 或 `local-mlx` |
| `model_api.py` | 不绑定服务商的 HTTP 请求：带重试，相同请求从磁盘读回已保存的响应（`RequestJournal`），并统计用量 | 由调用它的脚本决定 | 无 |
| `agentic_sag2.py` | Agentic SAG2：模型把 SAG2 当作工具调用，最后对段落排序；提示词在 `prompts/` 下 | LLM API | 无 |
| `benchmark_data.py` | `DatasetLoader`：读取 `<name>.json` 与 `<name>_corpus.json`，支持三种题目文件格式 | 无 | 无 |
| `sample_identity.py` | 检查结果记录带有数据集自带的题目 id，且覆盖了应有的全部题目 | 无 | 无 |
| `fileio.py` | JSON 与 JSONL 的读写函数 | 无 | 无 |
| `enterprise_index.py` | 只读打开 EnterpriseRAG-Bench 索引并检查格式版本 | 无 | 无 |
| `enterprise_official_prompts.py` | EnterpriseRAG-Bench 官方的答案评测提示词，逐字照录，并注明上游提交与校验值 | 无 | 无 |

## 主入口

| 脚本 | 用途 | 必填参数 | 读什么 | 写什么 | 模型服务 | 可选依赖 |
|---|---|---|---|---|---|---|
| `run_sag2_benchmark.py` | 在已登记的数据集上建索引，并运行 SAG2（`--mode sag2`）、Agentic SAG2（`--mode agentic`）或本地 Rerank（`--mode local`） | 无；`--datasets` 默认 `all` | `dataset/<name>.json`、`dataset/<name>_corpus.json`、`.env` | `.cache/sag2/*.sqlite`；`output/sag2/<run>/summary.json`，以及每个数据集的 `config.json`、`details.jsonl`、`metrics.json`、`search_results.json`、`bm25_results.json`、`requests/` | 默认 JEV；agentic 模式为 LLM API；`--scorer`、`--first-stage dense`、`--backend http` 用各自的服务；`--index-only` 时不请求模型 | 取决于选项：`langfuse`、`bge`、`ner`、`stem`、依赖组 `local` |
| `search_local.py` | 用 SAG2 和本地 Rerank 模型检索自己的 JSON 语料，结果打印到终端 | `--corpus`、`--query`、`--model-path` | 语料文件与模型目录 | `.cache/local-search/`（索引）；结果只打印到终端 | 只用本地权重 | 依赖组 `local` 或 `local-mlx` |

## 数据集转换

每个转换脚本默认把 `<name>.json` 与 `<name>_corpus.json` 写到 `dataset/`，都不调用模型。数据来源与下载位置见[数据集说明](../docs/datasets-CN.md)。

| 脚本 | 用途 | 必填参数 | 读什么 | 写什么 | 可选依赖 |
|---|---|---|---|---|---|
| `convert_crud_dataset.py` | 转换 CRUD 的三个切分，并把空的语料标题补成正文的前 40 个字符 | `--source` | `<source>/crud_corpus.json` 与三个 `crud_*.json` 题目文件 | `crud_1doc.json`、`crud_2docs.json`、`crud_3docs.json`、`crud_1doc_corpus.json`，以及指向该语料的两个软链 | 无 |
| `convert_decisionrag_datasets.py` | 转换 `multidoc2dial`、`conditionalqa`、`mtrag`、`naturalquestions` 中的一个 | `--dataset`；`--raw-root`（已 `export SAG_DECISIONRAG_RAW` 时可不传） | `--raw-root` 下解压后的源数据目录 | `<name>.json`、`<name>_corpus.json`（`mtrag` 写出的是 `mtrag_cloud*`） | `parquet` |
| `convert_limit_dataset.py` | 转换 LIMIT 的三个版本 | `--raw-root` | `<raw-root>/LIMIT/`、`LIMIT-small/`、`LIMIT-small-synonyms/`，每个目录下有 `corpus.jsonl`、`queries.jsonl`、`qrels.jsonl` | `limit_full*`、`limit_small*`、`limit_small_synonyms*` | 无 |

## EnterpriseRAG-Bench 流程

`--dataset-dir` 是下载好的 EnterpriseRAG-Bench 目录。下面有这个选项的脚本，默认值都取自 `SAG_ENTERPRISE_DIR`，该变量必须在 shell 里 `export`；两者必须给一个。完整流程见 [EnterpriseRAG-Bench 指南](../docs/enterprise-CN.md)。

| 脚本 | 用途 | 必填参数 | 读什么 | 写什么 | 模型服务 | 可选依赖 |
|---|---|---|---|---|---|---|
| `build_enterprise_index.py` | 构建并校验全库索引；传 `--documents-jsonl` 时构建某一档的索引 | `--dataset-dir` | `<dataset-dir>/documents/`、`questions.jsonl`、`download_manifest.json` | `--index-path`（默认 `.cache/sag2/enterprise.sqlite`）；`--output-dir`（默认 `output/enterprise/index`）下的 `config.json`、`documents.jsonl`、`progress.json`、`summary.json` | 无 | 仅在使用对应的非默认选项时需要 `bge`、`ner` 或 `stem` |
| `run_enterprise.py` | 在有标签的题上运行 SAG2（加 `--unlabeled` 时改为 30 道无标签题），报告总体与各问题类型的文档召回 | `--dataset-dir` | 建索引脚本写出的 `summary.json`（`--index-summary`）、索引、`questions.jsonl`、`.env` | `--output-dir`（默认 `output/enterprise/evaluation`）：`questions.json`、`progress.json`、`summary.json`、`qst_*.json`、`requests/` | JEV | 无 |
| `materialize_enterprise_tier.py` | 把 `XiaoGuaiLi/ERrag-Corpus-growth` 中某一档的 `corpus.parquet` 展开成 `build_enterprise_index.py` 能读的目录 | `--parquet`、`--questions`、`--out-dir` | parquet 文件与 `questions.jsonl` | `<out-dir>/documents/`、`documents.jsonl`、`questions.jsonl` | 无 | `parquet` |
| `prepare_enterprise_tiers.py` | 按冻结的分档划分写出 28 档各自的有序文档清单，写之前与参考校验值逐项核对 | `--dataset-dir` | `datasets_enterprise_frozen/`、`<dataset-dir>/documents/`、`<dataset-dir>/scaffolds/`、`questions.jsonl` | `output/enterprise/tiers/<N>/documents.jsonl`、`tier.json`，以及 `local_content_hashes.json` | 无 | 无 |
| `run_enterprise_tiers.py` | 逐档运行：先建该档索引，再评测，每一步各起一个子进程 | `--dataset-dir` | `prepare_enterprise_tiers.py` 写出的文档清单 | `output/enterprise/tiers/<N>/index`、`<N>/evaluation`、`driver.log`、`status.jsonl`；索引写在 `.cache/sag2/` 下 | JEV（经 `run_enterprise.py`） | 无 |
| `summarize_enterprise_tiers.py` | 把各档的索引与评测结果汇总成一张表 | 无 | `output/enterprise/tiers/` 与 `status.jsonl` | `output/enterprise/tiers/scaling_summary.csv` | 无 | 无 |
| `enterprise_combined_judge.py` | 某一档的问答总分：reader 模型根据检索到的文本作答，judge 模型再用官方提示词给答案判分 | `--tier`、`--method`、`--dataset-dir` | 该档的 `qst_*.json` 检索结果与 `documents.jsonl`、`questions.jsonl`、`.env` | `output/enterprise/tiers/<N>/combined/<method>_.../`：每题一个 JSON，另有 `summary.json` | reader（`ANSWER_LLM_*`）与 judge（`JUDGE_LLM_BASE_URL`、`JUDGE_LLM_API_KEY`、`--judge-model`） | 无 |
| `enterprise_paper_bm25.py` | 在某一档上复现论文 *BM25 Wins at Scale* 的 BM25 基线：每片 1,200 token，用 `rank_bm25` 打分 | `--tier`、`--corpus-meta`、`--dataset-dir` | 论文的 `enterprise_corpus_meta.parquet`、`datasets_enterprise_frozen/`、`<dataset-dir>/scaffolds/`、`questions.jsonl` | `output/enterprise/tiers/<N>/evaluation_paper_bm25/qst_*.json` | 无 | `paper-bm25` |
| `enterprise_source_recall.py` | 按标准证据文档的来源把题分成四类，报告 SAG2 与同轮 BM25 的文档级 R@10 和片段级 R@1/2/5/10 | 评测目录（位置参数） | 该目录下的 `qst_*.json` 与 `questions.json`；可选 `--index-summary`、`--doc-sources`、`--documents-manifest` | 终端；加 `--json` 时写一个 JSON 文件 | 无 | 仅当 `--doc-sources` 是 parquet 文件时需要 `parquet` |

## CRUD 流程

CRUD 的三个数据集不算召回，由 LLM judge 评分。先运行 `run_sag2_benchmark.py`，下面两个脚本在它的输出目录里继续工作。

| 脚本 | 用途 | 必填参数 | 读什么 | 写什么 | 模型服务 | 可选依赖 |
|---|---|---|---|---|---|---|
| `run_crud_answers.py` | 根据检索到的段落为每道题生成答案 | `--suite`、`--dataset` | `<suite>/<dataset>/search_results.json`、`.env` | `<suite>/<dataset>/judge/answers.jsonl` 以及保存的请求记录 | 答案模型（`ANSWER_LLM_*`） | 无 |
| `run_crud_judge.py` | 对答案和检索上下文按四个指标评分：`answer_correctness`、`coverage_score`、`context_relevancy`、`evidence_recall` | `--suite`、`--dataset` | `judge/answers.jsonl`、`dataset/<dataset>.json`、`.env` | `judge/judge_results.jsonl`、`judge/judge_metrics.json` | judge 模型（`JUDGE_LLM_*`） | `crud` |
| `crud_judge/` | 上面两个脚本用到的库：chat 客户端（`chat.py`）、judge 提示词（`prompts.py`）、JSON 解析（`parser.py`）、上下文预处理（`context_utils.py`）、答案提示词（`quest_answer.txt`），以及 `metrics/` 下的四个指标 | 没有命令行入口 | — | — | judge 模型 | `crud` |

## 对照与重跑

| 脚本 | 用途 | 必填参数 | 读什么 | 写什么 | 模型服务 | 可选依赖 |
|---|---|---|---|---|---|---|
| `run_paper_controls.py` | 运行 MuSiQue 的八组论文对照；用相同参数重跑时复用已保存的成功请求。仅支持 Linux 与 macOS | 无 | `dataset/musique*.json`、`results/controls/request_caps.json`、`.env` | `output/paper-controls/`（每次请求与响应，以及汇总） | JEV | 无 |
| `run_sag2_badcase.py` | 重跑某次运行里 Recall@10 没满的题（加 `--all-questions` 时重跑全部题），并给每条漏掉的标准证据段落归类原因 | 无；`--run-dir` 默认取 `output/sag2/` 下最新的一次运行 | `<run-dir>/<dataset>/details.jsonl` 与 `config.json`、数据集文件、`.env` | 默认 `output/sag2/badcase/`：`sag2_badcase.jsonl`、`sag2_badcase_summary.md`、`details.jsonl`；不加 `--no-langfuse` 时还写 Langfuse trace | JEV；设了凭据时还有 Langfuse | 写 trace 需要 `langfuse` |
| `analyze_sag2_badcase.py` | 不重跑检索，从已有的 Langfuse trace 推出漏召回的原因 | `--langfuse-run-tag` | Langfuse trace、`<run-dir>/<dataset>/details.jsonl`、本地索引 | `output/sag2/badcase/sag2_badcase_analysis.jsonl` 与 `.md` | Langfuse（只读） | 无 |
| `sweep_sag2_expansion.py` | 离线分析扩展这一步：换扩展词打分公式、加扩展词名额、加召回深度。`--build-snapshot` 先从 Langfuse trace 建快照 | 离线分析无必填参数（需要已有快照）；`--build-snapshot` 时要给 `--langfuse-run-tag` | 快照、本地索引 | `output/sag2/sweep_snapshot.jsonl`、`output/sag2/sweep_report.md` | `--build-snapshot` 时为 Langfuse（只读）；否则无 | 无 |

`run_sag2_badcase.py` 的限制：它只从原运行的 `config.json` 里沿用 JEV 评分类型和名称抽取方式。切块、切词方案和请求装法不会沿用，脚本自己只有 `--sag2-max-hops`、`--candidate-k`、`--hop2-incoming-cap` 三个相关选项。只有当原运行在它无法设置的那些项上用的是默认值时，才能把它写出的 `details.jsonl` 与原运行合并。

## 结果汇总与耗时

这些脚本读取已完成的运行，不请求模型。结果打印到终端；加 `--json` 时同时存成文件。

| 脚本 | 用途 | 必填参数 | 读什么 | 写什么 | 可选依赖 |
|---|---|---|---|---|---|
| `merge_runs.py` | 把分段完成的几次运行合并成一个分数；加 `--base` 时以一次全量运行为底，用重跑的题覆盖。按 `dataset_sample_id` 对应题目 | 一个或多个运行（位置参数），或 `--base` 加若干运行 | 运行目录、`details.jsonl` 文件或 `sag2_badcase.jsonl` | 给了 `--json`、`--out-details` 时写对应文件 | 无 |
| `paired_difference.py` | 两次运行的同题差值与百分位 bootstrap 95% 区间 | `--a`、`--b` | 两个运行目录或 `details.jsonl` 文件 | 给了 `--json` 时写文件 | 无 |
| `metrics_by_hops.py` | 按跳数拆分 Recall@k；恰好给两个运行时，再输出每个跳数上的同题差值。要求题目 id 以跳数开头，如 MuSiQue | 一个或多个运行（位置参数） | 运行目录、`dataset/<dataset>.json` | 给了 `--json` 时写文件 | 无 |
| `jev_timing.py` | 耗时的实测值，以及由输入 token 数换算出的耗时。子命令：`musique`（运行目录）、`enterprise`（评测目录）、`formula`（只给数值） | 一个子命令；`musique` 与 `enterprise` 接目录；`formula` 要 `--input-tokens`、`--requests`、`--questions` | `details.jsonl` 与 `metrics.json`，或 `qst_*.json` 与 `requests/` | 给了 `--json` 时写文件 | 无 |
| `replay_local_timing.py` | 按保存的 trace 把一次运行的本地检索步骤重新执行一遍并计时，报告每题耗时的中位数 | 运行目录（位置参数） | `<run>/<dataset>/config.json` 与 `details.jsonl`、数据集文件、`.cache/sag2/` 下的索引 | 给了 `--json` 时写文件 | 无 |
| `score_agentic_answers.py` | 计算 agentic 运行最终答案的 EM 与 F1 | 一个或多个运行目录（位置参数） | 各目录的 `details.jsonl`、`dataset/<dataset>.json` | 加 `--write` 时在各目录写 `qa_answer_metrics.json` | 无 |

## 结果校验

两个脚本都不接受参数，不请求模型，要求 `dataset/` 下已有三个论文数据集。

| 脚本 | 用途 | 读什么 | 写什么 |
|---|---|---|---|
| `verify_paper_results.py` | 从逐题记录复核保留的论文结果：三个各 1,000 题的数据集、八组对照与 EnterpriseRAG-Bench 的 470 题；`--dataset-dir` 指定题目文件所在目录 | `results/`、`dataset/` | `results/verification.json` |
| `verify_agentic_results.py` | 核对 `results/agentic/provenance.json` 里的文件校验值，对照数据集文件重算 3,000 条保留的逐题记录的召回，并与保留的汇总比较 | `results/agentic/`、`dataset/` | 只打印到终端 |
| `verify_rerank_results.py` | 核对校验值，并重算有逐题记录的六组 Rerank 实验的指标；第七组只保留了汇总 | `results/rerank/`、`dataset/` | 只打印到终端 |

## 其他

| 路径 | 内容 |
|---|---|
| `native/` | SQLite FTS5 排序扩展的 C 源码（`sag_rank.c`）及编译所需的 SQLite 头文件；首次使用时由 `sag2_rank.py` 编译 |
| `assets/` | `bge-large-en-v1.5-vocab.txt`，数 token 用的 BGE WordPiece 词表；另有一份说明其来源的 README |

## 哪些脚本会写 `output/`

`output/` 与 `.cache/` 下的内容都不进 git。

| 目录 | 由谁写 |
|---|---|
| `output/sag2/<时间戳>/` 或 `--output-dir` | `run_sag2_benchmark.py` |
| `output/sag2/badcase/` | `run_sag2_badcase.py`、`analyze_sag2_badcase.py` |
| `output/sag2/sweep_snapshot.jsonl`、`output/sag2/sweep_report.md` | `sweep_sag2_expansion.py` |
| `output/paper-controls/` | `run_paper_controls.py` |
| `output/enterprise/index/`、`output/enterprise/evaluation/` | `build_enterprise_index.py`、`run_enterprise.py` |
| `output/enterprise/tiers/` | `prepare_enterprise_tiers.py`、`run_enterprise_tiers.py`、`run_enterprise.py --tier`、`enterprise_paper_bm25.py`、`enterprise_combined_judge.py`、`summarize_enterprise_tiers.py` |
| 已有的运行目录内 | `run_crud_answers.py` 与 `run_crud_judge.py`（`<dataset>/judge/`）、`score_agentic_answers.py --write` |

汇总与耗时脚本只在给了 `--json` 或 `--out-details` 时写文件，写到你指定的路径。

`run_sag2_benchmark.py` 在每个 `config.json` 里记录语料、题目文件及其依赖的源码文件的校验值。用 `--resume` 续跑时它会重新计算，只要有一项不同就拒绝继续，所以只有参数、数据和代码都相同时才能续跑。
