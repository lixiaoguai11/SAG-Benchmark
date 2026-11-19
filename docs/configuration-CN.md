# 配置：环境变量与服务

[English](configuration.md) | **简体中文**

本页列出各脚本读取的全部环境变量，说明 env 文件怎样生效、换一个判分服务需要提供什么、稠密检索用的索引要满足什么条件，以及各个可选依赖对应哪些功能。

**目录**

1. [`.env` 怎么生效](#1-env-怎么生效)
2. [变量总表](#2-变量总表)
3. [换一个判分服务](#3-换一个判分服务)
4. [稠密检索所需的 Elasticsearch 索引](#4-稠密检索所需的-elasticsearch-索引)
5. [可选依赖一览](#5-可选依赖一览)

## 1. `.env` 怎么生效

复制模板，按用到的功能填写。只跑默认流程（BM25 加 JEV）时，填 JEV 一节即可。

```bash
cp .env.example .env
```

**读哪个文件。** 用到 env 文件的脚本从 `--env-file` 取路径。这个选项的默认值是环境变量 `SAG_ENV_FILE` 的值；没有设置 `SAG_ENV_FILE` 时是仓库根目录的 `.env`。

```bash
uv run python scripts/run_sag2_benchmark.py --datasets musique --env-file /path/to/other.env
# 或者
export SAG_ENV_FILE=/path/to/other.env
```

**各脚本怎么用这个文件。** 凡是带 `--env-file` 的脚本，都把整个文件加载进进程环境，再从环境里读变量。进程环境里已经有的变量不会被文件覆盖。

| 脚本 | 怎么用 env 文件 |
|---|---|
| `run_sag2_benchmark.py` | 把文件加载进进程环境。第 2 节里它用到的变量，写在文件里或在 shell 里设置都可以。 |
| `run_paper_controls.py`、`run_sag2_badcase.py` | 把文件加载进进程环境（经由 `scripts/sag2_common.py` 的 `jev_settings`）。 |
| `analyze_sag2_badcase.py`、`sweep_sag2_expansion.py` | 先把文件加载进进程环境，再读 Langfuse 的凭据。 |
| `run_crud_answers.py`、`run_crud_judge.py` | 把文件加载进进程环境。 |
| `run_enterprise.py` | 把文件加载进进程环境。读 `OPENROUTER_API_KEY`、`JEV_API_KEY`、`JEV_BASE_URL`、`JEV_MODEL`、`JEV_CONTEXT_BUDGET`、`JEV_QUESTION_LIMIT`、`JEV_COST_FIELD`；这些项它都没有对应的命令行选项。 |
| `run_enterprise_tiers.py` | 自己不从文件里读任何值，只把 `--env-file` 转给 `run_enterprise.py`。子进程继承 shell 的环境。 |
| `enterprise_combined_judge.py` | 把文件加载进进程环境。读 `ANSWER_LLM_BASE_URL`、`ANSWER_LLM_API_KEY`、`ANSWER_LLM_MODEL`、`JUDGE_LLM_BASE_URL`、`JUDGE_LLM_API_KEY`；缺任何一项脚本都会中止。 |
| 其余脚本 | 没有 `--env-file`，不读 env 文件。其中读环境变量的（路径类变量、`CC`、`XDG_CACHE_HOME`）读的是进程环境。 |

**优先顺序。**

- 脚本为某个变量提供了命令行选项时：命令行选项 > 进程环境 > env 文件 > 代码里的默认值。
- 没有命令行选项时（例如 `run_enterprise.py` 的全部变量）：进程环境 > env 文件 > 代码里的默认值。
- `enterprise_combined_judge.py`：进程环境 > env 文件；那五个变量没有默认值。judge 的模型名由 `--judge-model` 选项给，不从任何变量读。

文件里的空值（`NAME=`）会把变量设成空字符串，各脚本都把它当作没有这一行。

## 2. 变量总表

「选项」一列是可以覆盖该变量的命令行选项，「—」表示没有。

### JEV 判分服务

| 变量 | 含义 | 默认值 | 哪些脚本读 | 选项 |
|---|---|---|---|---|
| `OPENROUTER_API_KEY` | 判分服务的 key。设了就用它。 | 无 | `run_sag2_benchmark.py`、`run_paper_controls.py`、`run_sag2_badcase.py`、`run_enterprise.py` | — |
| `JEV_API_KEY` | 判分服务的 key，`OPENROUTER_API_KEY` 为空时使用。只要调用 JEV，两者必须有一个。 | 无 | 同上 | — |
| `JEV_BASE_URL` | 判分服务的地址。结尾既不是 `/decisions` 也不是 `/systemone` 时，会在后面加 `/systemone`。 | `https://openrouter.ai/api/alpha/decisions` | 同上 | `--jev-base-url`（`run_sag2_benchmark.py`、`run_paper_controls.py`） |
| `JEV_MODEL` | 每个请求里发送的模型名 | `typesafe/jev-1.13` | 同上 | `--jev-model`（`run_sag2_benchmark.py`、`run_paper_controls.py`） |
| `JEV_MAX_CONCURRENCY` | 所有题合计同时在途的 JEV 请求数上限 | 10 | `run_sag2_benchmark.py`、`run_sag2_badcase.py` | `--jev-concurrency`（`run_sag2_benchmark.py`） |
| `JEV_CONTEXT_BUDGET` | 单次请求的输入 token 上限，按本地 `o200k_base` 计数 | 64000 | 所有调用 JEV 的脚本（在 `scripts/sag2.py` 里读） | — |
| `JEV_QUESTION_LIMIT` | 单次请求最多带几个候选；留空或 0 表示不限 | 不限 | 同上 | — |
| `JEV_COST_FIELD` | 响应的 `usage` 里表示本次请求费用的字段名。`.env.example` 里填的是 `cost`，即默认端点所用的字段。 | 不设或留空：费用记为 `null` | 同上 | — |

`run_enterprise.py` 不使用 `JEV_MAX_CONCURRENCY`；它的每道题同时最多发 10 个 JEV 请求。费用合计（`metrics.json` 的 `jev_provider_cost_usd`、`run_enterprise.py` 的 `summary.json` 里的 `reported_cost_usd`）只在每个响应都上报了费用时给出，否则是 `null`。

### Agentic SAG2 的 LLM

`run_sag2_benchmark.py --mode agentic` 使用。见 [agentic-CN.md](agentic-CN.md)。

| 变量 | 含义 | 默认值 | 选项 |
|---|---|---|---|
| `LLM_API_KEY` | agent 所用 LLM 的 key。变量名本身可以用 `--llm-api-key-env` 换成别的。 | 无；agentic 模式下必需 | `--llm-api-key-env NAME`：改从变量 `NAME` 读 key |
| `OPENAI_API_KEY` | `--llm-api-key-env` 指定的变量为空时使用 | 无 | — |
| `LLM_BASE_URL` | OpenAI 兼容接口的地址，写到 `/v1` 为止 | `https://api.openai.com/v1` | `--llm-base-url` |
| `LLM_MODEL` | 模型名 | `gpt-6.1-sol` | `--llm-model` |
| `LLM_API` | `responses` 或 `chat` | `responses` | `--llm-api` |
| `LLM_REASONING_EFFORT` | reasoning effort，取值为 `default`、`none`、`low`、`medium`、`high`、`xhigh`、`max` 之一 | `high` | `--reasoning-effort` |

### CRUD 与企业问答的 reader 和 judge

reader 的变量由 `run_crud_answers.py` 和 `enterprise_combined_judge.py` 使用；judge 的变量由 `run_crud_judge.py` 和 `enterprise_combined_judge.py` 使用。两者调用的都是 OpenAI 风格的 `chat/completions` 接口。这组键与 agentic 的 `LLM_*` 是分开的。

| 变量 | 含义 | 默认值 | 哪些脚本读 | 选项 |
|---|---|---|---|---|
| `ANSWER_LLM_BASE_URL` | reader 的地址；脚本在后面加 `/chat/completions` | 无；必需 | `run_crud_answers.py`、`enterprise_combined_judge.py` | `--base-url`（`run_crud_answers.py`） |
| `ANSWER_LLM_MODEL` | reader 的模型名 | 无；必需 | 同上 | `--model`（`run_crud_answers.py`） |
| `ANSWER_LLM_API_KEY` | reader 的 key | 空 | 同上 | — |
| `ANSWER_LLM_TEMPERATURE` | reader 的 temperature | 0.7 | `run_crud_answers.py` | — |
| `ANSWER_LLM_MAX_TOKENS` | reader 的 `max_tokens`；留空则不发这个字段 | 不发 | `run_crud_answers.py` | — |
| `ANSWER_LLM_ENABLE_THINKING` | `1` 或 `0`：作为 `chat_template_kwargs.enable_thinking` 发出。留空或删掉这一行时，请求里不带这个字段 | 不发 | `run_crud_answers.py` | — |
| `JUDGE_LLM_BASE_URL` | judge 的地址；脚本在后面加 `/chat/completions` | 无；必需 | `run_crud_judge.py`、`enterprise_combined_judge.py` | `--base-url`（`run_crud_judge.py`） |
| `JUDGE_LLM_API_KEY` | judge 的 key | 无；必需 | 同上 | — |
| `JUDGE_LLM_MODEL` | judge 的模型名。`enterprise_combined_judge.py` 不读它，用的是 `--judge-model`。 | 无；`run_crud_judge.py` 必需 | `run_crud_judge.py` | `--model` |
| `JUDGE_LLM_MAX_ASYNC` | 同时在途的 judge 请求数 | 32 | `run_crud_judge.py` | `--concurrency` |
| `JUDGE_LLM_TIMEOUT` | 请求超时，秒 | 180 | `run_crud_judge.py` | `--timeout` |
| `JUDGE_LLM_MAX_TOKENS` | judge 的 `max_tokens`；留空则不发 | 不发 | `run_crud_judge.py` | — |
| `JUDGE_LLM_ENABLE_THINKING` | `1` 或 `0`，与 reader 的同名变量相同；留空表示不发 | 不发 | `run_crud_judge.py` | — |

`enterprise_combined_judge.py` 的 temperature、`max_tokens`、seed 和 thinking 开关写在脚本里，见 [enterprise-CN.md](enterprise-CN.md#5-问答总分)。

### 本地与 HTTP rerank

`run_sag2_benchmark.py --mode local` 使用。见 [local-rerank-CN.md](local-rerank-CN.md)。`--backend transformers` 或 `--backend mlx` 时模型从 `--model-path` 加载，不需要任何变量；脚本自己会把 `HF_HUB_OFFLINE`、`HF_HUB_DISABLE_TELEMETRY`、`TRANSFORMERS_OFFLINE` 设为 `1`，保证运行时不下载任何东西。下面的变量用于 `--backend http`。

| 变量 | 含义 | 默认值 | 选项 |
|---|---|---|---|
| `RERANK_BASE_URL` | rerank 服务的地址，必须以 `/rerank` 结尾。脚本还会访问同一根地址下的 `/v1/models` 来核对模型名。 | 无；`--backend http` 时必需 | `--rerank-base-url` |
| `RERANK_MODEL_NAME` | 服务里的模型名，即 `/v1/models` 列出的名字 | `Qwen/Qwen3-Reranker-8B` | `--rerank-model` |
| `RERANK_API_KEY` | key；服务没有鉴权时留空 | 空 | — |

### 稠密检索的 Elasticsearch 与 embedding

`run_sag2_benchmark.py` 带 `--first-stage dense`、`--expansion-retrieval dense` 或 `--agentic-search dense` 时使用。`ES_HOST`、`ES_INDEX`、`ES_DATA_SOURCE_ID`、`ES_USERNAME`、`ELASTIC_PASSWORD` 以及三个 embedding 变量都不能为空，否则运行中止并列出缺少的变量。索引本身的要求见[第 4 节](#4-稠密检索所需的-elasticsearch-索引)。

| 变量 | 含义 | 默认值 | 选项 |
|---|---|---|---|
| `ES_HOST` | Elasticsearch 的主机名 | 无 | — |
| `ES_PORT` | 端口 | 9200 | — |
| `ES_SCHEME` | `http` 或 `https` | `http` | — |
| `ES_USERNAME`、`ELASTIC_PASSWORD` | 用户名与密码，以 HTTP Basic 方式发送 | 无 | — |
| `ES_INDEX` | 存向量的索引名 | 无 | `--es-index` |
| `ES_DATA_SOURCE_ID` | 在索引里选出这份语料的 `data_source_id` 值 | 无 | `--es-data-source-id` |
| `EMBEDDING_BASE_URL` | embedding 服务的地址，OpenAI 兼容，写到 `/v1` 为止；脚本在后面加 `/embeddings` | 无 | — |
| `EMBEDDING_MODEL_NAME` | 该服务上的模型名；必须是建索引里那些向量时用的同一个模型 | 无 | `--embedding-model` |
| `EMBEDDING_API_KEY` | key；不能为空 | 无 | — |

`--scorer embedding` 也需要这三个 `EMBEDDING_*` 变量：它按 embedding 相似度给候选排序，不调用 JEV。

### 用 chat 模型代替 JEV 判分

`run_sag2_benchmark.py --scorer qwen-chat` 与 `--scorer qwen-rank` 使用。三项都不能为空。

| 变量 | 含义 | 默认值 |
|---|---|---|
| `QWEN_BASE_URL` | OpenAI 兼容接口的地址，写到 `/v1` 为止；脚本在后面加 `/chat/completions` | 无 |
| `QWEN_MODEL` | 模型名 | 无 |
| `QWEN_API_KEY` | key | 无 |

### Langfuse

`run_sag2_benchmark.py --langfuse-trace` 和 `run_sag2_badcase.py`（不带 `--no-langfuse` 时）用它写记录；`analyze_sag2_badcase.py` 和 `sweep_sag2_expansion.py` 用它读回记录。写记录需要安装 `langfuse` 这个 extra。两个 key 没有设置时，`--langfuse-trace` 不写任何东西，检索与评测不受影响。

| 变量 | 含义 | 默认值 |
|---|---|---|
| `LANGFUSE_PUBLIC_KEY`、`LANGFUSE_SECRET_KEY` | 项目的两个 key | 无 |
| `LANGFUSE_HOST` | Langfuse 实例的地址；自建实例要写完整地址 | `http://localhost:3000` |

### 路径与编译

这些变量从进程环境读。用 `export` 设置，不要写在 `.env` 里：前三个在解析命令行时读取，早于读任何 env 文件；`build_enterprise_index.py` 和各转换脚本根本不读 env 文件。

| 变量 | 含义 | 默认值 | 哪些脚本读 |
|---|---|---|---|
| `SAG_ENV_FILE` | env 文件的路径；所有 `--env-file` 的默认值 | 仓库根目录的 `.env` | 所有带 `--env-file` 的脚本 |
| `SAG_ENTERPRISE_DIR` | 本地的 EnterpriseRAG-Bench 目录；`--dataset-dir` 的默认值 | 无；这时必须传 `--dataset-dir` | `build_enterprise_index.py`、`run_enterprise.py`、`prepare_enterprise_tiers.py`、`run_enterprise_tiers.py`、`enterprise_paper_bm25.py`、`enterprise_combined_judge.py` |
| `SAG_DECISIONRAG_RAW` | DecisionRAG 原始数据的根目录；`--raw-root` 的默认值 | 无；这时必须传 `--raw-root` | `convert_decisionrag_datasets.py` |
| `SAG_BGE_VOCAB` | BGE 词表文件的路径，`--chunk-policy bge-tokens-v1` 和 `--scorer embedding` 数 token 时用 | `scripts/assets/bge-large-en-v1.5-vocab.txt` | `scripts/chunking_bge.py` |
| `CC` | 编译排序扩展用的 C 编译器命令（见[第 5 节](#5-可选依赖一览)） | 构建 Python 时用的编译器，其次是 `cc`；Windows 上是 `cl` | `scripts/sag2_rank.py` |
| `XDG_CACHE_HOME` | 存放编译结果的缓存目录的上级目录 | `~/.cache` | `scripts/sag2_rank.py` |

## 3. 换一个判分服务

脚本向 `JEV_BASE_URL` 发请求，带 `Authorization: Bearer <key>`。每个请求是一个 JSON 对象，含 `model`、`state`（一个字符串）和 `questions`（每个候选一项）。响应必须含 `answers`（键与 `questions` 完全相同）、`model`（模型名）和 `usage`（含 `input_tokens` 与 `output_tokens`）。每个答案的 `type` 要与问题的类型相同，并在 `noul` 字段里给出 0 到 1 之间的分数（用 `--jev-question-type choice` 时改为每个选项一个概率）。

**需要设哪几项。**

| 变量 | 什么时候需要 |
|---|---|
| `JEV_BASE_URL` | 总是需要。写完整地址；结尾既不是 `/decisions` 也不是 `/systemone` 时会被加上 `/systemone`。 |
| `JEV_MODEL` | 总是需要：该服务上的模型名。 |
| `JEV_API_KEY`（或 `OPENROUTER_API_KEY`） | 总是需要。两个都设时用的是 `OPENROUTER_API_KEY`，所以新服务的 key 写在 `JEV_API_KEY` 里时，要把 `OPENROUTER_API_KEY` 留空。 |
| `JEV_CONTEXT_BUDGET` | 该服务单次请求能接受的输入 token 少于默认预算 64,000 时。 |
| `JEV_QUESTION_LIMIT` | 该服务限制单次请求能带的问题个数时。 |
| `JEV_COST_FIELD` | 设成该服务在 `usage` 里上报单次请求费用的字段名。服务不上报费用时留空。 |

**`JEV_CONTEXT_BUDGET`。** 客户端用 `o200k_base` 切词器估算请求的大小：`state` 字符串的 token 数加 1,024 的余量，再加每个问题的 token 数各加 64。加入下一个候选会让估算值超过预算时，客户端结束当前请求，另起一个带同样 `state` 的请求。服务端按自己的切词器计数，所以预算要设得比服务的硬上限小一些。不设时预算是 64,000。

**`JEV_QUESTION_LIMIT`。** 一个请求里的候选达到这个数时也会结束该请求。留空或 0 表示只按 token 预算分批。

**`JEV_COST_FIELD`。** 设成某个字段名后，每个响应 `usage` 里该字段的值被记为这次请求的费用。`.env.example` 里填的是 `cost`，因为默认端点在 `usage.cost` 里返回费用。变量留空，或者某个响应里没有这个字段时，这次请求的费用记为 `null`。一次运行的费用合计：每个响应都上报了费用时是各请求费用之和，否则是 `null`。token 数总是取 `usage.input_tokens` 与 `usage.output_tokens`。

**判分请求的两种组织方式，与服务输入上限的关系。** `run_sag2_benchmark.py` 用 `--jev-payload-style` 选择；`run_enterprise.py` 固定用 `inline`。

| | `stateful`（`run_sag2_benchmark.py` 的默认值） | `inline` |
|---|---|---|
| 候选正文放在哪里 | 本轮全部候选的正文编号后放进 `state`；每个问题里只有候选编号 | 每个候选的标题和正文放进它自己的那个问题；`state` 里是原始问题、已找到的证据和检索历史 |
| `state` 的大小 | 随候选的个数和长度增长 | 与候选无关 |
| 候选多或者长时会怎样 | `state` 不能拆分。`state` 加一个问题超过 32,000 token 时，客户端对这道题报错。 | 候选按 `JEV_CONTEXT_BUDGET` 分到多个请求里；每个请求都重复带上 `state` |

由此得到两点：

- 「`state` 加一个问题不超过 32,000 token」这项检查写在 `scripts/sag2.py` 里，对两种方式都生效，`JEV_CONTEXT_BUDGET` 改不了它。用 `stateful` 时，100 个较长的候选可能超过这个数；企业语料用 `inline` 就是这个原因。脚本不会为了放得下而截断正文，而是让这道题报错失败。
- 用 `stateful` 时，一个请求至少有 `state` 那么大，所以输入上限小于 `state` 的服务不能配合它使用，预算设成多少都一样。这时改用 `inline`，并把 `JEV_CONTEXT_BUDGET` 设得低于服务的上限。用 `inline` 时，单个候选连同 `state` 仍然要放得进服务的上限。

请求遇到可重试的状态码或连接错误时会重试有限的次数；被服务拒绝的请求会被写到系统临时目录下的一个文件里，这道题失败。

## 4. 稠密检索所需的 Elasticsearch 索引

本仓库不建向量索引，也没有建索引的脚本。要用 `--first-stage dense`、`--expansion-retrieval dense` 或 `--agentic-search dense`，需要自己准备一个 Elasticsearch 索引，并运行一个 embedding 服务。

**字段。** 本地索引里的每个片段对应一条记录（对于每个段落只切成一个片段的数据集，就是每个段落一条）：

| 字段 | 类型 | 内容 |
|---|---|---|
| `content_vector` | `dense_vector` | 用 `EMBEDDING_MODEL_NAME` 这个模型对该段落算出的向量 |
| `data_source_id` | `keyword` | 同一份语料的全部记录取同一个值；`ES_DATA_SOURCE_ID` 用它选出这份语料 |
| `heading` | 文本 | 段落标题，与数据集语料文件里的 `title` 相同 |
| `content` | 文本 | `"# "` + 标题 + 换行 + 段落正文 |

**这个索引怎么用。** 查询时，脚本用 embedding 服务把问题（扩展轮里是每个扩展词）变成向量，在 `content_vector` 上做 kNN 检索，并按 `data_source_id` 过滤。Elasticsearch 只返回记录的 id。标题、段落正文、统计量，以及计算召回用的文档 id，全部来自本地的 SQLite 索引。

**为什么标题与正文必须与本地语料逐字相同。** 每次运行开始时，脚本读出该 `data_source_id` 下每条记录的 `heading` 和 `content`，去掉 `content` 的第一行，然后用（标题，剩下的正文）这一对值，到本地片段的（标题，正文）里查找。Elasticsearch 的记录与本地片段之间只有这一种对应办法，两边没有共用的 id。只要有一条 Elasticsearch 记录找不到完全相同的本地片段，或者有一个本地片段没有对应的记录，运行就报错中止。所以空白字符不同、做过不同的归一化、正文被截断，都会让运行无法开始。

索引里的向量必须出自运行时给查询做 embedding 的同一个模型。

## 5. 可选依赖一览

`uv sync` 安装基础依赖，够跑默认流程：BM25、JEV、默认切块器和默认切词器。其余功能由 extra 和依赖组提供。每次 `uv sync` 只安装命令里列出的那些，别的 extra 会被卸掉，所以要把需要的都写在同一条命令里，例如 `uv sync --extra parquet --extra paper-bm25`。

**extra**（`[project.optional-dependencies]`）：

| extra | 包 | 对应的功能 | 安装 |
|---|---|---|---|
| `langfuse` | `langfuse>=2.60,<3` | 用 `--langfuse-trace` 写记录。版本固定在 2.x。 | `uv sync --extra langfuse` |
| `crud` | `json-repair`、`pydantic` | CRUD 的 LLM judge（`run_crud_judge.py`） | `uv sync --extra crud` |
| `bge` | `tokenizers` | `--chunk-policy bge-tokens-v1` 和 `--scorer embedding`，两者都用 BGE 词表数 token | `uv sync --extra bge` |
| `parquet` | `pyarrow` | `convert_decisionrag_datasets.py`、`materialize_enterprise_tier.py`，以及 `enterprise_source_recall.py --doc-sources` 传 parquet 文件时 | `uv sync --extra parquet` |
| `paper-bm25` | `rank-bm25`、`numpy`、`pyarrow` | `enterprise_paper_bm25.py` | `uv sync --extra paper-bm25` |
| `stem` | `snowballstemmer` | `--tokenizer anserini` | `uv sync --extra stem` |
| `ner` | `spacy>=3.8,<3.9` | `--name-extractor spacy`，以及 `--tokenizer regex_stop`、`regex_clean`、`spacy` | `uv sync --extra ner`，然后安装模型（见下） |

**依赖组**（`[dependency-groups]`）：

| 组 | 包 | 对应的功能 | 安装 |
|---|---|---|---|
| `dev` | `pytest`、`ruff` | 测试与代码检查 | `uv sync` 默认就会安装 |
| `local` | `torch`、`transformers`、`safetensors` | `--mode local --backend transformers` | `uv sync --group local` |
| `local-mlx` | `mlx`、`mlx-lm`（仅限 Apple 芯片的 macOS） | `--mode local --backend mlx` | `uv sync --group local-mlx` |

**spaCy 模型要另外安装。** `ner` 这个 extra 只安装 spaCy，不安装模型 `en_core_web_sm`，因为该模型没有发布在 PyPI 上。从 spaCy 模型的发布页安装 wheel：

```bash
uv sync --extra ner
uv pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

模型不在锁文件里，所以之后再运行 `uv sync` 会把它卸掉，这时把第二条命令再运行一遍。没有模型时，需要它的选项会报错中止，并在错误信息里写出模型名。

**首次运行需要 C 编译器。** BM25 排序用到一个 C 写的 SQLite FTS5 小扩展（`scripts/native/sag_rank.c`）。第一次打开索引时，`scripts/sag2_rank.py` 会编译它，结果存到 `$XDG_CACHE_HOME/sag2/native/<哈希>/`（没有设置 `XDG_CACHE_HOME` 时是 `~/.cache/sag2/native/<哈希>/`），以后直接使用。哈希由 C 源码、操作系统和 CPU 架构算出，所以源码变了或者换了一种机器，会重新编译。

- 编译器命令：设了 `CC` 就用它的值，否则用构建 Python 时的编译器，再否则用 `cc`。Windows 上是 `CC` 或 `cl`。
- 找不到编译器时，第一条建索引或检索的命令会在这一步失败。安装一个 C 编译器，或把 `CC` 设成一个可用的编译器，再运行一遍。
- Python 的 `sqlite3` 模块必须允许加载扩展。
