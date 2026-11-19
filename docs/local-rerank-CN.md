# 本地 Rerank：不调用 JEV 运行 SAG2

[English](local-rerank.md) | **简体中文**

本页命令都在仓库根目录执行。相关页面：[SAG2 首页](../README-CN.md) · [复现命令](reproduction-CN.md) · [环境变量与配置](configuration-CN.md) · [数据集](datasets-CN.md) · [原 SAG 项目](https://github.com/Zleap-AI/SAG)

本地模式（`--mode local`）保留 SAG2 的 SQLite FTS5、BM25、词项扩展和按分数排序，把每一轮的 JEV 打分换成 Rerank 模型打分。Rerank 模型有两种运行方式：

- 加载本机的模型权重（Transformers 或 MLX 后端）。依赖、权重和语料准备好之后，查询过程不访问网络，不需要任何模型 API key。
- 经 HTTP 请求一个 `/rerank` 服务（`--backend http`），见[通过 HTTP /rerank 服务评分](#通过-http-rerank-服务评分)。

两种方式都不修改原始语料，也不给语料添加批注。

## 模型与运行环境

| 模型 | 后端 | 说明 | 权重许可 |
|---|---|---|---|
| Qwen/Qwen3-Reranker-0.6B | Transformers，CPU / CUDA / MPS | 通用本地部署 | Apache-2.0 |
| jinaai/jina-reranker-v3.5 | Transformers，CPU / CUDA / MPS | 多语言；所有候选一次联合排序 | CC BY-NC 4.0 |
| jinaai/jina-reranker-v3.5-mlx | MLX，Apple Silicon | Mac 上本地推理 | CC BY-NC 4.0 |

许可与模型接口以官方说明为准：[Qwen](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)、[Jina](https://huggingface.co/jinaai/jina-reranker-v3.5)、[Jina MLX](https://huggingface.co/jinaai/jina-reranker-v3.5-mlx)。Jina 的商业使用需另行取得许可。权重由使用者自行下载，本仓库不包含。

## 安装与下载

在有网络时安装依赖并下载权重。默认的 `uv sync` 不会安装本地模型的依赖。

```bash
# Qwen / Jina 的 Transformers 后端
uv sync --frozen --group local

# 固定模型修订号；下载完成后可以断网运行
uv run --group local hf download Qwen/Qwen3-Reranker-0.6B \
  --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 \
  --local-dir models/qwen3-reranker-0.6b

# 可选：Jina 的 Transformers 权重（含官方模型代码）
uv run --group local hf download jinaai/jina-reranker-v3.5 \
  --revision e8a93f33f0b22108f8c2364f8484ce3422552fbc \
  --local-dir models/jina-reranker
```

Apple Silicon 可以使用官方的 MLX 版本：

```bash
uv sync --frozen --group local-mlx
uv run --group local-mlx hf download jinaai/jina-reranker-v3.5-mlx \
  --revision 3dd4ac901ccdcac85abe3815df0a0aaaf44e4a21 \
  --local-dir models/jina-reranker-mlx
```

下载三个论文数据集并建索引（不调用任何模型）：

```bash
uv run python scripts/run_sag2_benchmark.py --datasets paper --download --index-only
```

数据来源与其他数据集的准备方法见 [数据集](datasets-CN.md)。

Jina 的两个后端都会执行模型目录里的官方代码，所以请使用上面的固定修订号。程序只接受已存在、且含 `.safetensors` 权重的本地目录；加载时设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`HF_HUB_DISABLE_TELEMETRY=1`，不会自动下载模型，也不会改用云端服务。

## 用本地权重评测

```bash
# Qwen：MuSiQue 前 10 题，完整语料，扩展 2 轮
uv run --offline --group local python scripts/run_sag2_benchmark.py \
  --mode local --reranker qwen --model-path models/qwen3-reranker-0.6b \
  --dataset musique --limit 10 --expansions 2 --concurrency 10

# 三个论文数据集全量；不请求 JEV 或其他云端模型
uv run --offline --group local python scripts/run_sag2_benchmark.py \
  --mode local --reranker qwen --model-path models/qwen3-reranker-0.6b \
  --datasets paper --expansions 2 --concurrency 10

# Mac：Jina MLX
uv run --offline --group local-mlx python scripts/run_sag2_benchmark.py \
  --mode local --reranker jina --backend mlx --model-path models/jina-reranker-mlx \
  --dataset musique --limit 10 --expansions 2

# 单轮对照：原始问题 + 通用相关性提示词，不扩展
uv run --offline --group local python scripts/run_sag2_benchmark.py \
  --mode local --reranker qwen --model-path models/qwen3-reranker-0.6b \
  --dataset musique --expansions 0 --rerank-protocol standard
```

本模式用到的选项（以 `uv run python scripts/run_sag2_benchmark.py --help` 为准）：

| 选项 | 默认值 | 说明 |
|---|---|---|
| `--reranker` | `qwen` | `qwen` 或 `jina` |
| `--backend` | `transformers` | `transformers`、`mlx`（只能配 `--reranker jina`）、`http`（只能配 `--reranker qwen`） |
| `--model-path` | 无 | 本地权重目录；`transformers` 和 `mlx` 后端必填 |
| `--device` | `auto` | `auto`、`cpu`、`cuda`、`mps`；`auto` 依次选 CUDA、MPS、CPU。MLX 后端固定用 GPU |
| `--batch-size` | 4 | Qwen 一次同时打分的段落数 |
| `--rerank-protocol` | `sag2` | `sag2` 或 `standard`；`standard` 必须同时传 `--expansions 0` |
| `--expansions` / `--max-hops` | 2 | 扩展轮数，可取 0–4 |
| `--concurrency` | 10 | 同时处理的题数 |

`--rerank-protocol sag2` 每一轮都使用 SAG2 的证据判据作为提示词，查询里带原问题和已有证据；只传 `--expansions 0` 而不改这个选项时，用的仍是这套提示词。`--rerank-protocol standard` 使用通用的相关性提示词和原始问题，最终按 Rerank 分数直接排序。所以「单轮 standard」与「多轮 sag2」之间同时变了提示词、查询内容和扩展轮数，两者的分数差不能全部算作扩展轮数的作用。

`--concurrency` 是同时处理的题数。加载本地权重时，同一个模型实例上的推理一次只执行一个，以免多个长输入同时占用显存；输入越长、候选越多，计算量和显存占用越大。CPU 上以 float32 加载，其他设备以 bfloat16 加载。

## 检索自己的语料

准备一个 JSON 文件，内容是非空列表，每项有字符串字段 `title` 和 `text`：

```json
[
  {"title": "项目说明", "text": "项目由甲公司承建。"},
  {"title": "公司资料", "text": "甲公司的总部位于杭州。"}
]
```

运行查询：

```bash
uv run --offline --group local python scripts/search_local.py \
  --corpus my-corpus.json --query "承建该项目的公司总部在哪里？" \
  --reranker qwen --model-path models/qwen3-reranker-0.6b --expansions 2
```

程序在标准输出打印一个 JSON：`query`、`model_api_requests`（恒为 0）和 `passages`。`passages` 是按文档去重后的前 `--top-k` 段（默认 10），每段含 `rank`、`title`、`heading`、`text`（原文）和 `score`。这个入口只做证据检索，不生成答案，可接到自己的问答程序前面。

`search_local.py` 的选项：`--corpus`、`--query`、`--model-path`（三项必填）、`--reranker`（`qwen` / `jina`）、`--backend`（`transformers` / `mlx`）、`--device`、`--batch-size`（默认 4）、`--chunk-chars`、`--candidate-k`（默认 100）、`--top-k`（默认 10）、`--expansions`（0、1、2，默认 2）、`--cache-dir`（默认仓库根下的 `.cache/local-search`，存放索引和已算过的打分结果）。它不支持 `http` 后端和 `--rerank-protocol`。

## 输入、分数与输出文件

`sag2` 协议下，每次打分的输入是原问题、已有证据段落和全部候选的原文。Qwen 的分数是 yes 相对 no 的概率（0–1）；Jina 的原始余弦分数按 `(score + 1) / 2` 换算到 0–1，供扩展时加权使用。输出里沿用 `jev_score` 这个字段名保存 Rerank 分数，不表示请求过 JEV。

程序不截断原文，也不截断查询里的已有证据。加载本地权重时，输入超过模型上下文长度会直接报错；可以减小 `--candidate-k` 或 `--chunk-chars` 后重新运行。Jina MLX 后端把查询长度上限设为模型的上下文长度（官方默认值会截断已有证据），分组方式仍用官方实现；Transformers 后端把全部候选放进一次输入。MLX 与 Transformers 两个版本的模型格式和提示词不同。

默认运行目录是仓库根下的 `output/sag2/<时间戳>/`（时间戳为 UTC，格式 `年月日_时分秒_微秒`），各数据集的文件在其中的 `<数据集>/` 子目录；`--output-dir` 指定的是运行目录本身，必须尚不存在。

- `config.json`：`local_model` 一项记录模型、后端、设备、批大小和模型目录内各文件的 SHA256；另有 `rerank_protocol`。
- `requests/<题号>/`：每次打分的输入（`<哈希>.request.json`）和模型输出（`<哈希>.json`）。
- `details.jsonl`：逐题检索结果；`reranker_usage` 记录打分次数、候选数和输入 Token 数。
- `metrics.json`：整体分数。加载本地权重时 `jev_requests`、`model_api_requests`、`model_api_cost_usd` 均为 0；硬件和电力成本不在统计之内。

续跑：用原来的全部参数，加上 `--resume output/sag2/<run>`（不能同时传 `--output-dir`）。已完成的题直接跳过；模型配置和输入都相同的打分读取已保存的输出。续跑要求 `config.json` 完全一致，包括被记录了 SHA256 的代码文件和模型文件。出错时程序直接报错，不会换模型或换服务。

## 通过 HTTP /rerank 服务评分

`--backend http` 把 Qwen 的打分交给一个 vLLM 风格的 `/rerank` 服务（例如部署 Qwen3-Reranker-8B），检索流程的其余部分与加载本地权重时相同：

```bash
uv run python scripts/run_sag2_benchmark.py \
  --mode local --reranker qwen --backend http \
  --dataset musique --concurrency 4
```

服务需要自己部署，本仓库不提供。相关环境变量（与 `.env.example` 一致，完整说明见 [环境变量与配置](configuration-CN.md)）：

| 环境变量 | 说明 | 命令行覆盖 |
|---|---|---|
| `RERANK_BASE_URL` | 服务地址，必须以 `/rerank` 结尾；必填 | `--rerank-base-url` |
| `RERANK_MODEL_NAME` | 服务在 `/v1/models` 里列出的模型名；不设时用 `Qwen/Qwen3-Reranker-8B` | `--rerank-model` |
| `RERANK_API_KEY` | 留空表示服务不需要鉴权；不写入 `config.json` 或请求文件 | 无 |

这个后端不需要 `--model-path`，也不需要 `local` 依赖组；它只能与 `--mode local`、`--reranker qwen` 一起用。`--concurrency` 同时是发往服务的并发请求数上限。

启动时程序访问服务的 `/v1/models`、`/version` 和 `/tokenize`（地址由 `RERANK_BASE_URL` 去掉末尾的 `/rerank` 以及其前的 `/v1` 得到），所以服务必须提供这三个接口，且 `/v1/models` 里要有 `RERANK_MODEL_NAME` 指定的模型。

提示词模板由本程序拼接：vLLM 的 `/rerank` 接口不套用 Qwen 的提示词模板，也不使用请求里的 `instruction` 字段。程序把系统提示、`<Instruct>`、`<Query>`、`<Document>` 和结尾标记拼好后，作为 `query` 与 `documents` 的文本发送。启动时会做一次自检：一个相关段落的分数应高于 0.5、一个无关段落应低于 0.5，并且服务返回的 `prompt_tokens` 要与 `/tokenize` 对同一段文本数出的 token 数相同；不满足时报错退出。

服务有上下文长度上限（`max_model_len`）。请求超长时服务返回 HTTP 400，不会截断。在 `sag2` 协议下，程序每次去掉最后一段已有证据后重发，直到请求放得下；证据全部去掉后仍超长则报错。去掉过证据的打分，在 `details.jsonl` 的 `reranker_usage.batches` 里记 `evidence_dropped`（去掉的段数），`metrics.json` 里汇总为 `evidence_trimmed_rounds`。候选原文不截断。

超时、连接错误和 HTTP 408、429、500、502、503、504 会重试，每个请求最多尝试 6 次。

`config.json` 的 `local_model` 记录服务地址、模型名、`max_model_len` 和 `server_version`；服务换了版本或模型之后，`--resume` 会因配置不一致而拒绝续跑。这个后端的 `metrics.json` 里 `model_api_requests` 等于打分请求数，`model_api_cost_usd` 为 `null`。同一请求重发时，服务返回的分数可能有 1e-3 量级的差异；要逐题重现某次运行，请用 `requests/<题号>/` 下保存的输出（即用 `--resume`）。

## 保留的消融结果

[`results/rerank/summary.json`](../results/rerank/summary.json) 保留 7 组 1,000 题评测的汇总，其中 6 组附逐题记录（说明见 [`results/rerank/README.md`](../results/rerank/README.md)）。数值为百分比；「完整证据@10」指前 10 段包含全部标准证据的题目比例。

MuSiQue：

| 方法 | Rerank 模型 | R@1 | R@2 | R@5 | R@10 | 完整证据@10 |
|---|---|---:|---:|---:|---:|---:|
| BM25 | 无 | 28.71 | 37.50 | 47.66 | 54.50 | 17.5 |
| BM25 + 单轮 Rerank | `qwen3-rerank` | 31.66 | 45.44 | 60.17 | 66.88 | 32.5 |
| BM25 + 单轮 Rerank | `jina-reranker-v3.5` | 35.01 | 52.18 | 63.04 | 67.43 | 34.7 |
| SAG2 三轮打分 | `qwen3-rerank` | 22.64 | 34.75 | 55.55 | 71.61 | 44.6 |
| SAG2 三轮打分 | `Qwen/Qwen3-Reranker-0.6B` | 25.67 | 40.81 | 62.54 | 74.18 | 48.4 |
| SAG2 三轮打分 | `jina-reranker-v3.5` | 31.03 | 50.38 | 65.61 | 72.13 | 43.8 |
| SAG2 + JEV（同批对照） | 无 | 34.24 | 62.34 | 80.59 | 86.61 | 69.0 |

三个数据集上的 SAG2 三轮打分（`jina-reranker-v3.5`）与同批对照：

| 数据集 | 方法 | R@1 | R@2 | R@5 | R@10 | 完整证据@10 |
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

读这两张表时要知道的事：

- 7 组 Rerank 分数都是经第三方 `/rerank` 接口评测得到的，没有用本机权重跑过全量；它们不能当作本机后端也会得到同样数值的依据。
- `qwen3-rerank` 是该第三方接口上的模型 ID，参数规模未知，不等同于 `Qwen/Qwen3-Reranker-0.6B`。
- 「三轮打分」各组（初始检索加 2 轮扩展）在最终前 10 名上还做了一步多样性重排（DPP）。这一步的代码已从仓库删除，所以这 5 组结果保留，但无法用当前仓库复现；当前代码的本地模式不含这一步。两组单轮结果没有这一步。
- 单轮与三轮之间同时变了提示词、查询内容、最终重排和扩展轮数。
- `Qwen/Qwen3-Reranker-0.6B` 一组只保留汇总分数，没有逐题记录。
- 表中 SAG2 + JEV 是与这些评测同批的对照运行，与 [SAG2 首页](../README-CN.md) 主表采用的论文结果是两次不同的运行。

离线复核：

```bash
uv run python scripts/verify_rerank_results.py
uv run pytest -q
```

`verify_rerank_results.py` 没有命令行选项。它核对 6 组逐题记录文件的 SHA256，用 `dataset/` 里的题目核对题目身份，并逐题重算召回和汇总分数，不做推理、不访问网络；运行前要先有三个论文数据集的文件（上文的下载命令）。

## Jina MLX 推理耗时

在 M4 Pro / 64GB、BF16 权重上，预热后取三次测量的中位数：512 个输入 Token 0.082 秒，4,096 个 Token 1.054 秒，32,768 个 Token 41.616 秒；模型加载约 2.02 秒。输入是合成的英文候选。一次完整检索包含多轮打分和词法扩展，耗时高于单次打分。
