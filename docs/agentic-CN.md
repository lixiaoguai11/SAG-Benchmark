# Agentic SAG2：SAG2 的可选扩展

[English](agentic.md) | **简体中文**

本页命令都在仓库根目录执行。相关页面：[SAG2 首页](../README-CN.md) · [复现命令](reproduction-CN.md) · [环境变量与配置](configuration-CN.md) · [数据集](datasets-CN.md) · [原 SAG 项目](https://github.com/Zleap-AI/SAG)

Agentic SAG2 是 SAG2 之上的可选模式，与普通 SAG2 共用同一个 SQLite FTS5 索引和同一套检索代码。

- **SAG2**：从问题检索段落，从证据里选词项，再检索关联段落，每轮由 JEV 打分。
- **Agentic SAG2**：把 SAG2 作为工具交给一个 LLM。LLM 每次调用工具时带上已确认的关系和尚未解决的关系，自己决定继续查什么、何时停止，最后从工具返回过的段落里选出并排好前若干段。

本模式经 OpenAI 兼容的模型 API 运行（`/responses` 或 `/chat/completions`），不需要 Codex 命令行工具或账号。模型、接口类型、思考档位和每次 SAG2 的扩展轮数都可以配置。

建索引只做本地文本处理，不调用 LLM、不调用 embedding 模型，也不预先构建段落关系图。

## 保留的检索结果

三个数据集各 1,000 题，数值为百分比。SAG 一行引自原 SAG 论文 Table 4；SAG2 一行是论文主表结果；Agentic SAG2 一行来自 [`results/agentic/`](../results/agentic/README.md) 下保存的逐题记录。

![SAG、SAG2 与 Agentic SAG2 检索结果](../assets/agentic-retrieval.png)

| 方法 | MuSiQue R@5 / R@10 | 2Wiki R@5 / R@10 | HotpotQA R@5 / R@10 |
|---|---:|---:|---:|
| SAG | 80.36 / 83.37 | 93.34 / 93.57 | 96.50 / 97.70 |
| SAG2 | 80.675 / 86.617 | 97.350 / 97.425 | 98.450 / 99.000 |
| **Agentic SAG2** | **92.200 / 95.392** | **99.875 / 99.875** | **99.300 / 99.650** |

| 前 10 段包含全部标准证据的题数 | MuSiQue | 2Wiki | HotpotQA |
|---|---:|---:|---:|
| SAG2 | 695 | 931 | 981 |
| Agentic SAG2 | 891 | 997 | 994 |

### 保留结果的来源

[`results/agentic/provenance.json`](../results/agentic/provenance.json) 记录了这组结果的设置：

| 字段 | 取值 |
|---|---|
| `model` | `gpt-6.1-sol` |
| `reasoning_effort` | `high` |
| `max_sag2_calls`（每题最多检索次数） | 3 |
| `atomic_expansions`（每次 SAG2 的扩展轮数） | 1 |
| `return_k`（每次返回段落数） | 20 |
| `final_k`（最终选择段落数） | 10 |
| `concurrency` | 20 |
| `evaluation_harness` | `Native MCP (Codex CLI)` |

需要说明的三点：

- 这组分数是在 Codex CLI 中把 SAG2 作为原生 MCP 工具运行得到的，不是用 `scripts/run_sag2_benchmark.py --mode agentic` 跑出来的。
- 仓库里没有用 `--mode agentic` 入口按同样设置重跑三个数据集全量的记录，所以「用仓库入口重跑能否得到同样的分数」未验证。
- `provenance.json` 没有记录那次运行所用的 JEV 模型版本和切块长度。保留的 `questions.jsonl` 里也没有 `answer` 字段，而当前入口的提示词要求模型同时给出答案（见[答案字段与 EM/F1](#答案字段与-emf1)）。

保留结果可以离线复核，见[离线复核](#离线复核)。

## 检索过程

1. LLM 收到原问题和检索规则。第一次调用 `sag2_search` 必须使用原问题原文，否则工具返回错误、不执行检索。
2. 工具执行一次 SAG2：先做 BM25，再做指定轮数的词项扩展与 JEV 打分，把前 `--return-k` 段的编号、标题和原文返回给 LLM。
3. LLM 阅读结果，更新 `confirmed_relations`（已确认的关系，须引用返回过的段落编号）和 `unresolved_relations`（尚未解决的关系）。它可以针对缺失的关系继续调用工具，也可以结束。
4. LLM 输出最终 JSON：`answer`、`ranked_ids`、`confirmed_relations`、`unresolved_relations`。程序检查 `ranked_ids` 恰好是 `--top-k` 个互不相同、且确实由工具返回过的段落编号，再映射回原文段落、按文档去重后计算召回。

查什么、何时停、最后怎么排，都由模型决定，没有另外的规划或复核步骤。JEV 的打分提示词不变；从第二次检索起，发给 JEV 的请求里带上原问题、此前的查询记录和已返回的证据段落，使打分仍围绕原问题进行。证据段落最多带最近 40 段；单次请求超出 32,000 token 的限制时依次降到 20 段、0 段后重试。

提示词与工具定义在 `prompts/agentic_sag2.txt`、`prompts/sag2_tool.json`、`prompts/agentic_result.json`。`--max-tool-calls`、`--return-k`、`--top-k` 取非默认提示词数值（3、20、10）时，程序会相应改写提示词里的数字。

## 参数

下表是 `--mode agentic` 下的默认值，以 `uv run python scripts/run_sag2_benchmark.py --help` 为准。

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--llm-model` | `gpt-6.1-sol` | 未传时读 `LLM_MODEL` |
| `--llm-base-url` | `https://api.openai.com/v1` | 未传时读 `LLM_BASE_URL`；要包含 `/v1` |
| `--llm-api` | `responses` | `responses` 或 `chat`；未传时读 `LLM_API` |
| `--llm-api-key-env` | `LLM_API_KEY` | 存放模型 API key 的环境变量名；该变量为空时改读 `OPENAI_API_KEY` |
| `--reasoning-effort` | `high` | `default`、`none`、`low`、`medium`、`high`、`xhigh`、`max`；`default` 表示不发送思考参数；未传时读 `LLM_REASONING_EFFORT` |
| `--expansions` / `--max-hops` | 1 | 每次 SAG2 的扩展轮数，可取 0–4 |
| `--max-tool-calls` | 6 | 每题最多成功执行多少次检索 |
| `--return-k` | 20 | 每次工具调用返回的段落数 |
| `--top-k` | 10 | 最终选择的段落数 |
| `--candidate-k` | 100 | 每次检索的词法候选上限 |
| `--seed-k` | 10 | 扩展起点数 |
| `--expansion-term-limit` | 20 | 每轮扩展词项上限 |
| `--concurrency` | 10 | 同时处理的题数；HTTP 连接数上限取同一个值 |
| `--agentic-search` | `sag2` | 工具使用的搜索方式：`sag2`、`bm25` 或 `dense` |

约束：`5 <= --top-k <= --return-k <= --candidate-k`。

`--agentic-search` 的三个取值：

- `sag2`：完整的 SAG2，需要 JEV 的 key（`OPENROUTER_API_KEY` 或 `JEV_API_KEY`）。
- `bm25`：只按 FTS5 BM25 的名次返回，不做词项扩展、不调用 JEV、不重排，用作同条件对照。不需要 JEV 的 key。
- `dense`：把查询送 embedding 服务，在 Elasticsearch 向量索引里按余弦相似度取候选，不调用 JEV。向量索引和 embedding 服务需要自己准备，本仓库不提供；要设置 `ES_HOST`、`ES_INDEX`、`ES_DATA_SOURCE_ID`、`ES_USERNAME`、`ELASTIC_PASSWORD`、`EMBEDDING_BASE_URL`、`EMBEDDING_MODEL_NAME`、`EMBEDDING_API_KEY`（`--es-index`、`--es-data-source-id`、`--embedding-model` 可覆盖其中三项）。索引字段要求见 [环境变量与配置](configuration-CN.md) 和 `.env.example`。

取 `bm25` 或 `dense` 时，`config.json` 里会多一个 `agentic_search` 字段；取默认值 `sag2` 时不写这个字段。

本模式下工具内部的 SAG2 只接受 `--candidate-k`、`--seed-k`、`--expansions`、`--expansion-term-limit` 四项。`--jev-payload-style`、`--jev-criterion`、`--jev-question-type`、`--jev-concurrency`、`--name-extractor`、`--hop2-*` 等选项不会传给它，工具内的检索始终按这些选项的代码默认值运行。`--first-stage dense`、`--expansion-retrieval dense`、`--scorer embedding|qwen-chat|qwen-rank`、`--expansion-seed-query` 只能用于 `--mode sag2`。

两种接口的行为：

- `responses`：使用原生工具调用和结构化输出（JSON Schema），对话历史里保留全部输出项，包括加密的推理项。服务商需要同时支持这两项功能。
- `chat`：对话历史里保留完整消息、工具调用、工具结果和服务商返回的推理字段。响应里没有结构化的 `tool_calls` 字段时，程序会从正文解析 `<function=...>` / `<parameter=...>` 标签形式的工具调用；最终 JSON 也从正文提取，前后允许带说明文字或 Markdown 代码块。请求里固定带 `chat_template_kwargs: {"enable_thinking": false}`，没有对应的命令行开关；端点必须能接受这个扩展字段（vLLM、SGLang 可以；有些 OpenAI 兼容网关遇到未知字段会返回 400）。

程序不会在失败时自动换接口或换模型。

## 快速开始

需要 Python 3.11+、`uv` 和 C 编译器。首次运行会自动编译 SQLite 排序扩展；macOS 可安装 Xcode Command Line Tools，Linux 可用 GCC。

```bash
uv sync --frozen
test -f .env || cp .env.example .env
```

填写 `.env`。使用 OpenAI 兼容的 Responses API 时：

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

全部环境变量见 [环境变量与配置](configuration-CN.md)。

```bash
# 下载三个论文数据集中缺失的文件并建索引，不调用任何模型
uv run python scripts/run_sag2_benchmark.py --datasets paper --download --index-only

# 先在 MuSiQue 前 10 题上试跑；检索范围仍是完整语料
uv run python scripts/run_sag2_benchmark.py --mode agentic --dataset musique --limit 10 \
  --max-tool-calls 3 --output-dir output/sag2/agentic-musique

# 续跑上面这次运行；模型、接口和其余参数必须与原运行相同
uv run python scripts/run_sag2_benchmark.py --mode agentic --dataset musique --limit 10 \
  --max-tool-calls 3 --resume output/sag2/agentic-musique

# 模型由 OpenRouter 提供，并复用它的 API key
uv run python scripts/run_sag2_benchmark.py --mode agentic --dataset musique --limit 10 \
  --llm-base-url https://openrouter.ai/api/v1 --llm-model openai/gpt-6.1-sol \
  --llm-api responses --llm-api-key-env OPENROUTER_API_KEY

# 把每次 SAG2 的扩展轮数改成 2
uv run python scripts/run_sag2_benchmark.py --mode agentic --dataset musique --expansions 2

# 使用 Chat 接口的模型，不发送思考参数
uv run python scripts/run_sag2_benchmark.py --mode agentic --llm-api chat \
  --llm-model "$MODEL_ID" --reasoning-effort default --dataset musique --limit 10

# 工具只用 BM25（对照），不需要 JEV 的 key
uv run python scripts/run_sag2_benchmark.py --mode agentic --agentic-search bm25 \
  --dataset musique --limit 10

# 普通 SAG2 对照：默认扩展 2 轮
uv run python scripts/run_sag2_benchmark.py --mode sag2 --datasets paper
```

模型 API 从运行命令的机器直接调用。API key 从环境变量或 `.env` 读取，不写入 `config.json`、命令行参数或请求记录。`--env-file` 可指定别的配置文件。

`--limit` 只限制评测题数，不缩小语料。`--datasets paper` 指 musique、2wikimultihopqa、hotpotqa 三个数据集；`--datasets all`（默认）是 10 个数据集，其中只有这三个能用 `--download` 获取。数据来源见 [数据集](datasets-CN.md) 和 [dataset/README.md](../dataset/README.md)。

### 按保留结果的设置运行三个数据集全量

```bash
uv run python scripts/run_sag2_benchmark.py --mode agentic --datasets paper \
  --llm-model gpt-6.1-sol --llm-api responses --reasoning-effort high \
  --expansions 1 --max-tool-calls 3 --return-k 20 --top-k 10 --concurrency 20
```

`--max-tool-calls` 的代码默认值是 6，保留结果用的是 3，所以必须显式传 `--max-tool-calls 3`。这条命令的各项取值与 `provenance.json` 一致，但如[保留结果的来源](#保留结果的来源)所述，它能否得到与保留结果相同的分数未验证。其他实验的复现命令见 [复现命令](reproduction-CN.md)。

## 输出文件与续跑

默认运行目录是仓库根下的 `output/sag2/<时间戳>/`（时间戳为 UTC，格式 `年月日_时分秒_微秒`），也可以用 `--output-dir` 指定一个尚不存在的目录。目录内的 `summary.json` 汇总各数据集；下列文件在各自的 `<数据集>/` 子目录里：

- `config.json`：参数、数据文件与代码文件的 SHA256。
- `details.jsonl`：逐题一行，含检索结果、召回指标、`final`（模型的最终 JSON）、`ranked_chunk_ids`、`search_calls`、`llm_usage`、`jev_usage`。
- `metrics.json`：整体分数、完整证据比例、检索次数、Token 数、请求数和费用。
- `search_results.json` / `bm25_results.json`：最终检索结果，以及同一批题的 BM25 对照。
- `requests/<题号>/`：`llm/` 和 `jev/` 下是每个请求及其响应（API key 已替换为 `<REDACTED>`），`conversation.json` 是完整对话、工具调用记录和最终 JSON。

续跑用 `--resume <运行目录>`，不能同时传 `--output-dir`。续跑要求 `config.json` 完全一致：参数、数据文件相同，且 `scripts/sag2.py`、`scripts/agentic_sag2.py`、提示词等被记录了 SHA256 的文件没有改动。已完成的题直接跳过；未完成的题里，内容完全相同且已成功的请求读取保存的响应，不重新发送。

请求失败时的处理：

- 超时、连接错误，以及 HTTP 408、429、500、502、503、504 最多重试 3 次；HTTP 499 一直重试。每次尝试都单独保存为 `<请求哈希>.attempt-<序号>.json`。其余状态码直接报错。
- 已返回 200 但内容无法解析或带 `error` 字段的响应会报错并保留在磁盘上；再次运行遇到同一请求时要求先检查该文件，不会自动重发。
- 模型响应未正常结束（Responses 的 `status` 不是 `completed`，或 Chat 的 `finish_reason` 不是 `stop` / `tool_calls`）时报错。
- 最终 JSON 校验不通过，或模型调用了不存在的工具时，程序追加一条纠正消息后重新请求（消息内容不同，按新请求计费）。每题最多纠正 2 次。再失败时不报错：程序用该题已取回的段落按各次检索中的最好名次排出前 `--top-k` 段，照常写入 `details.jsonl`，并在 `final` 里记 `fallback_rationale`（原因）和 `rejected_final`（被拒的最后一次输出）。
- 每题的模型请求轮数上限是 `--max-tool-calls` 加 10，用尽时同样按上一条处理。

## 答案字段与 EM/F1

最终 JSON 里的 `answer` 是模型对原问题的回答：提示词要求它只依据取回的段落，给出最短的答案片段（名称、日期或 yes/no）；取回的段落回答不了时给空字符串。缺少 `answer` 或它不是字符串时按校验不通过处理。它保存在 `details.jsonl` 每行的 `final.answer`。

`scripts/score_agentic_answers.py` 离线计算答案的 EM 和 F1，不调用任何模型：

```bash
# 给一个数据集子目录打分，并把汇总与逐题结果写进该目录的 qa_answer_metrics.json
uv run python scripts/score_agentic_answers.py output/sag2/<run>/musique --dataset musique --write

# 多个运行一起比较
uv run python scripts/score_agentic_answers.py output/sag2/<run-a>/musique output/sag2/<run-b>/musique
```

- 位置参数是一个或多个含 `details.jsonl` 的数据集子目录；`--dataset` 默认 `musique`，标准答案从 `dataset/` 下对应的数据集文件读取。
- 归一化：转小写，删去英文标点，去掉整词 `a` / `an` / `the`，合并空白。EM：归一化后与任一标准答案（含别名）完全相同记 1。F1：对每个标准答案算 token 级 F1，取最大值。
- 输出为 JSON，每个目录一项：`rows`、`scored`、`missing_answer_field`（没有 `answer` 字段的行数，不计入分母）、`empty_answer`、`metrics.exact_match`、`metrics.f1`，以及按 `search_calls` 分组的分数。不加 `--write` 时只打印，不写文件。

## 费用与 Token

服务商在响应的 `usage.cost` 里给出费用时，结果中记为 `provider_cost_usd`；任何一个请求没有这个字段时，汇总值记为 `null`，不会把未知费用当作 0。输入 Token 数已包含缓存命中的部分，输出 Token 数已包含思考 Token，分项不能再相加。

![SAG2 与 Agentic SAG2 的 Token 和费用](../assets/agentic-tokens-cost.png)

保留结果的 Token 数和费用记录在 `results/agentic/<数据集>/summary.json`。其中模型费用（`sol_api_equivalent_usd`）是按 Token 数和标准 API 单价估算的金额，不是实际账单；JEV 费用（`jev_equivalent_usd`）按全部请求量计算，包含读取已保存响应而未重新发送的请求，实际新发出请求的费用另记为 `jev_recorded_new_usd`。用 `--mode agentic` 运行时，`metrics.json` 里的 `llm_provider_cost_usd` 和 `jev_provider_cost_usd` 记录服务商返回的费用。

## 离线复核

```bash
# 复核保留的 3,000 题 Agentic 结果，不调用模型
uv run python scripts/verify_agentic_results.py

uv run pytest -q
uv run ruff check scripts tests
```

`verify_agentic_results.py` 核对 `results/agentic/` 下各文件的 SHA256，并用 `dataset/` 里的题目和标准证据逐题重算召回，所以运行前要先有三个论文数据集的文件（上文的下载命令）。它没有命令行选项。
