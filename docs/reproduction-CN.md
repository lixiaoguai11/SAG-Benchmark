# 主实验与消融实验的复现方法

[English](reproduction.md) | **简体中文**

本文给出三个论文数据集（主要是 MuSiQue）上每一组实验的命令，并说明怎样用 `scripts/` 里的脚本算出文中的统计量。EnterpriseRAG-Bench 上的实验见 [enterprise-CN.md](enterprise-CN.md)。

所有命令都在仓库根目录执行。表中的分数都是百分数。`R@k` 是按段落计算的 Recall@k，`AE@10` 是前 10 条里包含全部标准证据段落的题目所占比例，「判断数」是送给判分模型的候选段落数。

**目录**

1. [前置条件与一次运行的输出](#1-前置条件与一次运行的输出)
2. [baseline 配置](#2-baseline-配置)
3. [三个数据集上的主对照](#3-三个数据集上的主对照)
4. [流程消融](#4-流程消融)
5. [换判分模型](#5-换判分模型)
6. [200 题小样本](#6-200-题小样本)
7. [难题重跑](#7-难题重跑)
8. [三种检索后端的 Agentic 检索](#8-三种检索后端的-agentic-检索)
9. [统计量的计算](#9-统计量的计算)
10. [成本与耗时](#10-成本与耗时)
11. [无法用当前仓库复现的实验](#11-无法用当前仓库复现的实验)
12. [重复运行之间的波动](#12-重复运行之间的波动)

## 1. 前置条件与一次运行的输出

运行本文的命令之前：

- 按 [README](../README-CN.md) 的「快速开始」安装项目（`uv sync --frozen`）。
- 从 `.env.example` 复制出 `.env`，填好 JEV 一节。全部变量的说明见 [configuration-CN.md](configuration-CN.md)。
- 按 [datasets-CN.md](datasets-CN.md) 准备数据。三个论文数据集只需要一条命令，它下载缺失的文件并建好索引，不调用任何模型：

```bash
uv run python scripts/run_sag2_benchmark.py --datasets paper --download --index-only
```

每次运行写出一个目录。`--output-dir` 指定这个目录，它必须尚不存在；不传时目录为 `output/sag2/<UTC 时间戳>/`。

```text
output/sag2/<run>/
├── summary.json
└── <数据集>/
    ├── config.json
    ├── details.jsonl
    ├── metrics.json
    ├── search_results.json
    ├── bm25_results.json
    └── requests/          # agentic 模式、local 模式、--scorer qwen-chat / qwen-rank
```

分数在哪里读：

| 数值 | 文件与字段 |
|---|---|
| Recall@1/2/5/10 | `<数据集>/metrics.json` 的 `metrics` |
| AllEvidence@1/2/5/10 | `<数据集>/metrics.json` 的 `all_evidence_metrics` |
| 同一批题、同一个索引上的 BM25 | `<数据集>/metrics.json` 的 `bm25_metrics` |
| 请求数、判断数、输入与输出 token | `<数据集>/metrics.json` 的 `requests`、`judgments`、`input_tokens`、`output_tokens`、`total_tokens` |
| 判分服务返回的模型名 | `<数据集>/metrics.json` 的 `actual_jev_models` |
| 判分服务上报的费用 | `<数据集>/metrics.json` 的 `jev_provider_cost_usd`：每个响应都在 `usage` 里以 `JEV_COST_FIELD` 为名的字段上报了费用时是各响应之和，否则是 `null` |
| 每题平均耗时（毫秒）与最后一次启动的整批耗时（秒） | `<数据集>/metrics.json` 的 `mean_query_ms`、`wall_seconds_this_invocation` |
| 逐题结果 | `<数据集>/details.jsonl`，每题一行，含同样的三组指标、`jev_usage`、`elapsed_ms` 和 `trace` |
| 这次运行的设置 | `<数据集>/config.json` |

`metrics.json` 里的数值是 0 到 1 之间的小数，本文的表把它们乘以 100。`bm25_metrics` 保留四位小数。使用 `--first-stage dense` 时，`bm25_metrics` 记的是稠密第一阶段的排序，而不是 BM25。

`config.json` 记录各选项的取值、语料文件与题目文件的 SHA256，以及实现这次运行的源码文件的 SHA256。续跑中断的运行时，重复原来的命令，把 `--output-dir <目录>` 换成 `--resume <目录>`。续跑生成的 `config.json` 必须与原来的完全相同：选项相同、`JEV_BASE_URL` 与 `JEV_MODEL` 相同、数据文件相同、源码文件未改动。否则程序报错停止。

默认切块器与默认切词器的索引文件是 `.cache/sag2/<数据集>.sqlite`。文件名里不含切块长度，所以某条命令的 `--chunk-chars` 与建这个文件时不同，文件就会被重建。不要让两条 `--chunk-chars` 不同的命令同时使用同一个 `--cache-dir`；给其中一条单独指定 `--cache-dir`。

## 2. baseline 配置

第 4 节的每一组消融都从这个配置出发，只改其中一项。

| 项目 | baseline 取值 | 选项 | 代码默认值 |
|---|---|---|---|
| 数据集 | MuSiQue，1,000 题，11,656 个段落 | `--datasets musique` | `all`（十个数据集） |
| 第 0 轮检索 | SQLite FTS5 BM25 | `--first-stage bm25` | 相同 |
| 初始候选数 B | 100 | `--candidate-k 100` | 相同 |
| 扩展轮数 H | 2 | `--expansions 2` | 相同 |
| 每轮起点段落数 | 10 | `--seed-k 10` | 相同 |
| 每轮扩展词数 | 20 | `--expansion-term-limit 20` | 相同 |
| 扩展轮检索 | BM25 | `--expansion-retrieval bm25` | 相同 |
| 判分标准 | 段落是否为答案所必需的证据 | `--jev-criterion necessity` | 相同 |
| 题型 | `noul`（0 到 1 的分数） | `--jev-question-type noul` | 相同 |
| 末轮放入的新候选 | 最多 20 条 | `--hop2-incoming-cap 20` | 相同 |
| 末轮 | 重评历史候选，并带上它们上一轮的分数 | 不传 `--hop2-no-rescore-history`，不传 `--hop2-no-score-context` | 相同 |
| 切词器 | `current` | `--tokenizer current` | 相同 |
| 名称短语抽取 | `regex` | `--name-extractor regex` | 相同 |
| 切块器 | `desktop-sentences-v1` | `--chunk-policy desktop-sentences-v1` | 相同 |
| **切块长度** | **2200** | `--chunk-chars 2200` | **1200** |
| **判分请求的组织方式** | **inline** | `--jev-payload-style inline` | **stateful** |
| **判分模型版本** | **jev-1.14** | `.env` 或 shell 里的 `JEV_MODEL`，或 `--jev-model` | **`typesafe/jev-1.13`** |
| 同时处理的题数 | 20 | `--concurrency 20` | 10 |

有三项与代码默认值不同，并且会改变分数：切块长度、判分请求的组织方式、判分模型版本。这三项必须显式给出。并发数只影响耗时，不影响分数。

判分模型版本由 `JEV_MODEL` 决定。具体的模型名取决于你使用的判分服务，把它设成该服务提供 jev-1.14 时所用的名字。运行结束后，`metrics.json` 的 `actual_jev_models` 显示服务实际返回的模型名。baseline 那次运行返回的是 `typesafe/jev-1.14-20261014`。

本文的命令按 Bash 写，用到两个 shell 变量：

```bash
RUN="uv run python scripts/run_sag2_benchmark.py"
BASE="--datasets musique --chunk-chars 2200 --jev-payload-style inline --concurrency 20"
export JEV_MODEL=<jev-1.14-model-name>   # 你的判分服务里 jev-1.14 的模型名
```

在 shell 里 export 的值优先于 `.env` 里的同名项。

先跑 10 题试一下，再跑全部 1,000 题：

```bash
$RUN $BASE --limit 10 --output-dir output/sag2/<baseline-smoke>
$RUN $BASE --output-dir output/sag2/<baseline>
```

`--limit` 只减少题数，语料仍是完整的。

baseline 的参考分数：

| R@1 | R@2 | R@5 | R@10 | AE@10 | 判断数 | 请求数 | 输入 token | 输出 token |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 34.96 | 62.94 | 80.75 | 87.33 | 70.7 | 331,029 | 2,999 | 103,031,322 | 6,958,993 |

费用：MuSiQue 全量跑一次，约 3,000 次请求、约 33.1 万次判断、约 1.03 亿输入 token。乘以你所用判分服务的单价即可。后面各表的「判断数」一列给出其他运行相对于它的规模。

## 3. 三个数据集上的主对照

主表里 SAG2 一行来自 jev-1.13 的运行。把 `JEV_MODEL` 设成你的服务里 jev-1.13 的模型名（代码默认的名字是 `typesafe/jev-1.13`），三个数据集一起跑：

```bash
JEV_MODEL=<jev-1.13-model-name> \
$RUN --datasets paper --chunk-chars 2200 --jev-payload-style inline --concurrency 20 \
  --output-dir output/sag2/<main>
```

`--datasets paper` 选中 `musique`、`2wikimultihopqa`、`hotpotqa`，各 1,000 题。BM25 一行就是同一次运行的 `bm25_metrics`，不需要另外的命令。

| 方法 | HotpotQA R@1 | R@2 | R@5 | R@10 | 2Wiki R@1 | R@2 | R@5 | R@10 | MuSiQue R@1 | R@2 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAG2（`metrics`） | 48.30 | 93.60 | 98.45 | 99.00 | 43.55 | 85.50 | 97.35 | 97.43 | 34.30 | 62.18 | 80.68 | 86.62 |
| BM25（`bm25_metrics`） | 39.75 | 58.05 | 74.45 | 86.95 | 40.25 | 58.18 | 67.08 | 71.58 | 28.71 | 37.50 | 47.66 | 54.50 |

jev-1.13 的 MuSiQue 运行共 3,000 次请求、331,325 次判断、103,009,024 输入 token，AE@10 为 69.5。论文运行的逐题记录保存在 `results/`，见 [results/README.md](../results/README.md)。

主表的其余各行（Contriever、BGE-Large-EN-v1.5、GTE-Qwen2-7B、GritLM-7B、NV-Embed-v2、原 SAG、HippoRAG 2）引自其他论文，或由其他代码库跑出。本仓库不包含它们的代码。原 SAG 方法见 https://github.com/Zleap-AI/SAG。

## 4. 流程消融

每一小节依次写：改了什么、命令（在 baseline 命令上加所列选项）、参考分数、备注。除另有说明外，各运行都是 jev-1.14、MuSiQue 1,000 题。jev-1.13 的行与 jev-1.14 的行不能相减。

有几组消融在改动的运行和它的对照运行里都用了 `--hop2-incoming-cap 10`。这些小节会注明，并把这个选项写进命令。要与自己跑的对照比较时，对照运行要用同样的选项。

### 4.1 扩展轮数 H

改动：初始检索之后的扩展轮数。`--expansions`（别名 `--max-hops`）可取 0、1、2、3、4，默认 2。

```bash
$RUN $BASE --expansions 0 --output-dir output/sag2/<h0>
$RUN $BASE --expansions 1 --output-dir output/sag2/<h1>
$RUN $BASE --expansions 3 --output-dir output/sag2/<h3>
$RUN $BASE --expansions 4 --output-dir output/sag2/<h4>
```

| 配置 | JEV | R@1 | R@2 | R@5 | R@10 | AE@10 | 判断数 |
|---|---|---:|---:|---:|---:|---:|---:|
| 只有 BM25，不判分（`bm25_metrics`） | — | 28.71 | 37.50 | 47.66 | 54.50 | 17.5 | 0 |
| H=0（BM25 加一轮判分） | 1.13 | — | — | 60.78 | 67.93 | 36.0 | 99,925 |
| H=1 | 1.13 | — | — | 77.89 | 83.36 | 63.1 | 211,081 |
| H=2（baseline） | 1.14 | 34.96 | 62.94 | 80.75 | 87.33 | 70.7 | 331,029 |
| H=3 | 1.14 | 34.88 | 63.10 | 81.07 | 87.59 | 71.5 | 458,622 |
| H=4 | 1.14 | 34.64 | 62.91 | 81.16 | 87.66 | 71.4 | 597,452 |

备注：H=0 与 H=1 的参考值来自 jev-1.13。它们是同一次 H=2 运行的中间阶段结果，保存在 `results/controls/sag2_h2/summary.json` 的 `stages` 里。单独用 `--expansions 0` 或 `--expansions 1` 跑出来的是另一次运行，数值不一定与这两行完全相同。H=0、H=1 两行不能与 H=2 至 H=4 各行相减。

### 4.2 初始候选数 B

改动：每轮取回的词法候选数，默认 100。

```bash
$RUN $BASE --candidate-k 20  --output-dir output/sag2/<k20>
$RUN $BASE --candidate-k 50  --output-dir output/sag2/<k50>
$RUN $BASE --candidate-k 150 --output-dir output/sag2/<k150>
```

| B | R@1 | R@2 | R@5 | R@10 | AE@10 | 判断数 |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 34.18 | 59.76 | 74.77 | 79.17 | 57.5 | 91,294 |
| 50 | 34.75 | 62.17 | 79.21 | 84.96 | 66.9 | 182,567 |
| 100（baseline） | 34.96 | 62.94 | 80.75 | 87.33 | 70.7 | 331,029 |
| 150 | 34.76 | 62.87 | 81.06 | 87.33 | 71.4 | 474,256 |

备注：`--candidate-k` 不能小于 `--seed-k`（10）和 `--top-k`（10）。

### 4.3 末轮重评与末轮新候选上限

改动：最后一轮判分判哪些候选。

- `--hop2-incoming-cap N`：最后一轮最多把 N 条新候选放进评分池，默认 20。
- `--hop2-no-rescore-history`：最后一轮只判新候选，历史候选保留上一轮的分数。
- `--hop2-no-score-context`：最后一轮给出的证据段落不带上一轮的分数。

```bash
$RUN $BASE --hop2-no-rescore-history --output-dir output/sag2/<norescore>
$RUN $BASE --hop2-no-score-context   --output-dir output/sag2/<noctx>
$RUN $BASE --hop2-incoming-cap 0     --output-dir output/sag2/<cap0>
$RUN $BASE --hop2-incoming-cap 10    --output-dir output/sag2/<cap10>
$RUN $BASE --hop2-incoming-cap 50    --output-dir output/sag2/<cap50>
```

| 配置 | R@1 | R@2 | R@5 | R@10 | AE@10 | 判断数 |
|---|---:|---:|---:|---:|---:|---:|
| 末轮只判新候选 | 34.90 | 62.59 | 79.11 | 84.95 | 66.6 | 230,684 |
| 上限 0 | 34.90 | 63.08 | 80.48 | 86.38 | 69.0 | 330,844 |
| 上限 10 | 35.01 | 62.70 | 80.73 | 87.29 | 70.2 | 330,678 |
| 上限 20（baseline） | 34.96 | 62.94 | 80.75 | 87.33 | 70.7 | 331,029 |
| 上限 50 | 35.19 | 63.75 | 81.17 | 87.49 | 71.3 | 330,588 |

备注：`--hop2-no-score-context` 没有参考分数行。`--hop2-no-rescore-history` 不能与 `--hop2-incoming-cap 0` 同时使用，否则最后一轮没有可判的候选，程序报错停止。

### 4.4 扩展选词

改动：`--expansion-seed-query` 跳过「选 20 个扩展词」这一步，把当轮起点段落里的全部去重词元直接当作查询。

```bash
$RUN $BASE --hop2-incoming-cap 10 --expansion-seed-query --output-dir output/sag2/<seedquery>
```

| 配置 | R@1 | R@2 | R@5 | R@10 | AE@10 | 判断数 |
|---|---:|---:|---:|---:|---:|---:|
| 选词（对照，上限 10） | 35.01 | 62.70 | 80.73 | 87.29 | 70.2 | 330,678 |
| 不选词，起点段落的全部词元当查询 | 34.26 | 61.85 | 78.77 | 85.30 | 66.2 | 334,036 |

备注：两行都用 `--hop2-incoming-cap 10`，对照就是 4.3 的「上限 10」那次运行。不选词时本地检索步骤慢得多（每题中位 1.891 秒，对照为 0.050 秒）。这个选项只能在 `--mode sag2` 下使用，不能与 `--first-stage dense` 或 `--expansion-retrieval dense` 同时使用。

### 4.5 判分标准

改动：写进判分请求的标准。`--jev-criterion` 可取 `necessity`（默认：段落是答案所必需的证据）、`relevance`（段落与主题相关）、`no_entity_constraint`（保留必要性，去掉实体与关系约束）。

```bash
$RUN $BASE --hop2-incoming-cap 10 --jev-criterion relevance            --output-dir output/sag2/<relevance>
$RUN $BASE --hop2-incoming-cap 10 --jev-criterion no_entity_constraint --output-dir output/sag2/<noentity>
```

| 配置 | R@1 | R@2 | R@5 | R@10 | AE@10 | 判断数 |
|---|---:|---:|---:|---:|---:|---:|
| `necessity`（对照） | 34.67 | 62.92 | 80.82 | 87.08 | 70.5 | 330,874 |
| `relevance` | 33.26 | 58.63 | 78.30 | 84.87 | 66.5 | 330,410 |

同题差值 `relevance` − `necessity`（百分点，方括号内为 95% 区间）：R@1 −1.41 [−2.37, −0.45]，R@2 −4.29 [−5.67, −2.91]，R@5 −2.52 [−3.75, −1.28]，R@10 −2.21 [−3.27, −1.15]，AE@10 −4.00 [−6.19, −1.81]。

备注：`relevance` 这次运行用了 `--hop2-incoming-cap 10`。对照行由覆盖 1,000 题的三段运行合并而成（合并方法见第 6 节的 `merge_runs.py`）。`no_entity_constraint` 没有参考分数行。200 题小样本上的同一对比见第 6 节。

### 4.6 切词器

改动：索引与查询的整套切词方案。`--tokenizer` 可取 `current`（默认）、`regex`、`regex_stop`、`regex_clean`、`paper_stop`、`anserini`、`spacy`、`jieba_official`。`current` 和下面三档有参考分数：

- `regex`：转小写后按 `[a-z0-9]+` 切词，不去停用词。不需要额外依赖。
- `spacy`：spaCy 切词，不去停用词。需要 `ner` 这个 extra 和 spaCy 模型的 wheel。
- `jieba_official`：jieba 的默认设置切词，不去停用词。不需要额外依赖。

```bash
# 只有 --tokenizer spacy 需要
uv sync --frozen --extra ner
uv pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl

$RUN $BASE --hop2-incoming-cap 10 --tokenizer regex          --output-dir output/sag2/<tok-regex>
uv run --extra ner python scripts/run_sag2_benchmark.py $BASE --hop2-incoming-cap 10 \
  --tokenizer spacy --output-dir output/sag2/<tok-spacy>
$RUN $BASE --hop2-incoming-cap 10 --tokenizer jieba_official --output-dir output/sag2/<tok-jieba>
```

| 切词器 | R@1 | R@2 | R@5 | R@10 | AE@10 | 判断数 |
|---|---:|---:|---:|---:|---:|---:|
| `current`（对照，上限 10） | 34.85 | 62.86 | 80.81 | 87.00 | 69.9 | 331,206 |
| `regex` | 34.68 | 62.92 | 80.59 | 86.97 | 70.5 | 331,500 |
| `spacy` | 34.51 | 62.47 | 80.41 | 86.45 | 69.8 | 331,025 |
| `jieba_official` | 34.88 | 62.41 | 80.32 | 86.37 | 69.1 | 331,183 |

与 `current` 的同题差值（百分点，方括号内为 95% 区间）：

| 对比 | R@1 | R@2 | R@5 | R@10 | AE@10 |
|---|---|---|---|---|---|
| `regex` − `current` | −0.17 [−0.66, +0.33] | +0.07 [−0.68, +0.81] | −0.22 [−0.99, +0.56] | −0.02 [−0.72, +0.67] | +0.60 [−0.81, +2.01] |
| `spacy` − `current` | −0.34 [−0.89, +0.21] | −0.38 [−1.11, +0.34] | −0.40 [−1.15, +0.35] | −0.55 [−1.23, +0.13] | −0.10 [−1.58, +1.38] |
| `jieba_official` − `current` | +0.03 [−0.47, +0.52] | −0.45 [−1.13, +0.23] | −0.49 [−1.24, +0.26] | −0.63 [−1.31, +0.04] | −0.80 [−2.21, +0.61] |

备注：四次运行都用 `--hop2-incoming-cap 10`。`current` 以外的每一档各有自己的索引文件 `.cache/sag2/<数据集>.tok-<切词器>.sqlite`，第一次使用时建立。`regex_stop` 与 `regex_clean` 同样需要 `ner` extra 和模型 wheel；`anserini` 需要 `uv sync --extra stem`。

### 4.7 名称短语抽取

改动：扩展词里名称短语的抽取方式。`--name-extractor regex`（默认）取连续的大写词；`--name-extractor spacy` 取 spaCy NER 识别出的实体，需要 4.6 里的 `ner` extra 和模型 wheel。

```bash
uv run --extra ner python scripts/run_sag2_benchmark.py $BASE \
  --name-extractor spacy --output-dir output/sag2/<ner-spacy>
```

备注：这一组没有参考分数行。使用 `spacy` 时，`config.json` 会多记 `name_extractor` 和 `ner_model` 两项。

### 4.8 第一阶段与扩展轮的稠密检索

改动：候选从哪里来。

- `--first-stage dense`：把问题送去算向量，第 0 轮候选来自 Elasticsearch 的 kNN 检索。默认 `bm25`。
- `--expansion-retrieval dense`：每个扩展词各算一次向量、各做一次 kNN 检索，结果按名次轮流合并。默认 `bm25`。
- `--dense-expansion-text term|query_term`：只在 `--expansion-retrieval dense` 时可用；每个扩展词送去算向量的文本是词本身（`term`，默认），或者「问题加词」（`query_term`）。

这些选项需要你自己准备 Elasticsearch 向量索引和 embedding 服务，本仓库不建向量索引。索引要有哪些字段、要设哪些环境变量（`ES_HOST`、`ES_PORT`、`ES_SCHEME`、`ES_USERNAME`、`ELASTIC_PASSWORD`、`ES_INDEX`、`ES_DATA_SOURCE_ID`、`EMBEDDING_BASE_URL`、`EMBEDDING_MODEL_NAME`、`EMBEDDING_API_KEY`），见 [configuration-CN.md](configuration-CN.md)。`--es-index`、`--es-data-source-id`、`--embedding-model` 可以覆盖对应的变量。

参考运行用的是第 6 节的 200 题小样本。下面每条命令各跑两次，一次用 `--offset 0 --limit 100`，一次用 `--offset 900 --limit 100`：

```bash
# BM25 第一阶段 + BM25 扩展（对照）
$RUN $BASE --hop2-incoming-cap 10 --offset 0 --limit 100 --output-dir output/sag2/<bm25-first100>
# 稠密第一阶段 + BM25 扩展
$RUN $BASE --hop2-incoming-cap 10 --first-stage dense \
  --offset 0 --limit 100 --output-dir output/sag2/<dense0-first100>
# 稠密第一阶段 + 稠密扩展
$RUN $BASE --hop2-incoming-cap 10 --first-stage dense \
  --expansion-retrieval dense --dense-expansion-text query_term \
  --offset 0 --limit 100 --output-dir output/sag2/<alldense-first100>
```

| 配置（200 题，向量模型 bge-large-en-v1.5） | R@1 | R@2 | R@5 | R@10 | AE@10 | 判断数 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 第一阶段 + BM25 扩展（对照） | 34.38 | 63.04 | 81.42 | 87.63 | 71.5 | 65,939 |
| 稠密第一阶段 + BM25 扩展 | 32.83 | 62.00 | 80.17 | 86.54 | 71.0 | 65,764 |
| 稠密第一阶段 + 稠密扩展 | 34.00 | 63.46 | 80.54 | 87.46 | 70.0 | 66,589 |

在全部 1,000 题上，只用稠密第一阶段（不扩展、不判分）的 R@1/2/5/10 为 29.73 / 41.55 / 55.71 / 64.05。在带 `--first-stage dense` 的运行里，这个排序就是 `bm25_metrics` 字段。

备注：三行参考分数都用 `--hop2-incoming-cap 10`。200 题上的这些差别都在小样本自身的波动范围内（第 12 节）。两个稠密选项都只能在 `--mode sag2` 下使用。

### 4.9 判分请求的两种组织方式

改动：候选怎样放进判分请求。`--jev-payload-style inline` 把每个候选的正文写进它自己那条 instruction。`--jev-payload-style stateful`（代码默认）把候选统一放进请求的共享 state，每条 instruction 只写候选编号。

```bash
$RUN --datasets musique --chunk-chars 2200 --concurrency 20 --limit 10 \
  --jev-payload-style inline   --output-dir output/sag2/<inline-10>
$RUN --datasets musique --chunk-chars 2200 --concurrency 20 --limit 10 \
  --jev-payload-style stateful --output-dir output/sag2/<stateful-10>
```

| 组织方式（前 10 题，B=100） | R@10 | 请求数 | 输入 token | 每次判断的输入 token |
|---|---:|---:|---:|---:|
| `inline` | 94.17 | 30 | 984,749 | 305 |
| `stateful` | 95.00 | 30 | 816,362 | 244 |
| BM25，不判分 | 43.33 | — | — | — |

备注：这个对比只有 10 题，stateful 方式没有 1,000 题的全量运行。在 stateful 方式下，`--jev-instruction-style numbered|natural` 决定每条 instruction 的写法（默认 `numbered`）。

### 4.10 对照实验

`scripts/run_paper_controls.py` 一次跑完 MuSiQue 上的八组对照，每组 1,000 题：

| 目录 | 对照 | R@1 | R@2 | R@5 | R@10 | AE@10 | 判断数 |
|---|---|---:|---:|---:|---:|---:|---:|
| `sag2_h2` | 完整 SAG2，H=2 | 34.30 | 62.18 | 80.67 | 86.62 | 69.5 | 331,325 |
| `bm25_jev_matched_budget` | 把同样多的判断数全部用在一次 BM25 大候选池上，不扩展，不带证据上下文 | 30.64 | 46.58 | 61.57 | 69.82 | 39.6 | 329,194 |
| `sag2_no_context` | 保留扩展，判分时不带已选出的证据 | 31.20 | 48.04 | 66.32 | 76.25 | 52.2 | 330,990 |
| `lexical_final_jev` | 词法扩展，只在最后判分一轮 | 31.23 | 45.43 | 57.17 | 61.34 | 29.6 | 98,836 |
| `rm3` | RM3 | 21.79 | 28.50 | 39.69 | 47.83 | 15.7 | 0 |
| `rm3_final_jev` | RM3，最后判分一轮 | 30.88 | 45.76 | 60.19 | 66.93 | 37.2 | 100,000 |
| `gar_bm25` | GAR-BM25 | 28.71 | 37.50 | 47.66 | 54.50 | 17.5 | 0 |
| `gar_bm25_final_jev` | GAR-BM25，最后判分一轮 | 30.91 | 48.61 | 64.62 | 73.11 | 46.1 | 100,000 |

这些参考值由 jev-1.13 跑出。逐题结果与汇总保存在 `results/controls/<目录>/`（`questions.jsonl`、`summary.json`），不运行任何命令也能查看。

```bash
uv run python scripts/run_paper_controls.py \
  --output-dir output/<controls> \
  --jev-model <jev-1.13-model-name> \
  --expected-model <model-name-reported-by-the-service>
```

| 选项 | 默认值 | 含义 |
|---|---|---|
| `--output-dir` | `output/paper-controls` | 输出目录；每次请求和响应都保存在这里，用相同参数重跑时复用已成功的请求 |
| `--dataset-dir` | `dataset` | `musique.json` 与 `musique_corpus.json` 所在目录 |
| `--request-caps` | `results/controls/request_caps.json` | 每道题成功判分请求数的上限 |
| `--env-file` | `.env` | 配置文件 |
| `--concurrency` | 20 | 同时处理的题数，可取 1 到 20 |
| `--jev-base-url` | `JEV_BASE_URL` | 判分服务地址 |
| `--jev-model` | `JEV_MODEL` | 每次请求里发送的模型名 |
| `--expected-model` | 不设 | 只要有一次响应返回的模型名不是这个值，运行就失败；不设时只记录返回的模型名 |

输出目录里每组对照一个子目录，内有 `summary.json`（全部题与 2、3、4 跳题的指标，以及各阶段的指标）、`details.jsonl` 和 `questions/<题号>/result.json`；另有 `manifest.json`、`status.json`、`actual-model.json`、`index-cost.json`、`cost-100.json` 和 `gar-graph-cost.json`。

备注：

- 这个脚本只能在 Linux 或 macOS 上运行（运行锁用的是 `fcntl`）。
- 切块长度固定为 2200，不能更改。脚本在 `<output-dir>/cache/` 下建自己的索引。
- 脚本没有选择判分请求组织方式的选项，它调用 SAG2 时用的是代码默认值（stateful）。
- `manifest.json` 记录源码哈希、服务地址、模型名、并发数和请求上限。其中任何一项变了，再往同一个目录重跑会被拒绝。

## 5. 换判分模型

流程不变（B=100，H=2），只换判分模型。本节涉及的服务和模型本仓库都不提供，需要你自己准备。

### 5.1 换一个兼容 JEV 接口的服务

通过 `.env` 或 shell 把运行指向这个服务。详细说明见 [configuration-CN.md](configuration-CN.md)。

| 变量 | 含义 |
|---|---|
| `JEV_BASE_URL` | 服务的 base URL，或完整的 `/decisions` 地址 |
| `JEV_MODEL` | 每次请求里发送的模型名 |
| `OPENROUTER_API_KEY` 或 `JEV_API_KEY` | key；两个都设时用前一个 |
| `JEV_CONTEXT_BUDGET` | 单次请求的输入 token 上限，默认 64000；设得比服务端的硬上限小一些 |
| `JEV_QUESTION_LIMIT` | 单次请求最多带几个候选；0 或不设表示不限 |
| `JEV_COST_FIELD` | 响应的 `usage` 里表示本次请求费用的字段名。`.env.example` 里填的是 `cost`，即默认端点所用的字段；换成不上报费用的服务时留空，费用记为 `null` |

```bash
JEV_BASE_URL=<endpoint> JEV_MODEL=<model> \
$RUN $BASE --output-dir output/sag2/<other-judge>
```

`--jev-base-url` 和 `--jev-model` 可以在命令行上覆盖这两个变量。如果这个服务应当配合 stateful 方式使用，把 `inline` 换成 `--jev-payload-style stateful`；如果分数要取 `true` 选项的概率，加 `--jev-question-type choice`。

### 5.2 `--scorer embedding`、`qwen-chat`、`qwen-rank`

`--scorer` 在同一套流程里替换 JEV 客户端，只能在 `--mode sag2` 下使用。

| 取值 | 打分方式 | 需要的配置 |
|---|---|---|
| `jev`（默认） | JEV | `.env` 的 JEV 一节 |
| `embedding` | 向量的余弦相似度 | `EMBEDDING_BASE_URL`、`EMBEDDING_MODEL_NAME`、`EMBEDDING_API_KEY`；`--embedding-model` 可覆盖模型名 |
| `qwen-chat` | 由 OpenAI 兼容的 chat 模型给每个候选打分 | `QWEN_BASE_URL`、`QWEN_MODEL`、`QWEN_API_KEY` |
| `qwen-rank` | 同一个 chat 模型输出候选的排序，再按名次换算成分数 | 与 `qwen-chat` 相同 |

```bash
$RUN --datasets musique --chunk-chars 2200 --concurrency 20 \
  --scorer embedding --output-dir output/sag2/<scorer-embedding>
$RUN --datasets musique --chunk-chars 2200 --concurrency 20 \
  --scorer qwen-rank --output-dir output/sag2/<scorer-qwen-rank>
```

这三种打分方式不接受取值与代码默认值不同的 JEV 选项：`--jev-base-url`、`--jev-model`、`--jev-question-type`、`--jev-payload-style`、`--jev-instruction-style`、`--jev-criterion`、`--hop2-no-score-context`、`--hop2-no-rescore-history`。所以这里不能用 `$BASE`（它含有 `--jev-payload-style inline`）。使用 `--scorer embedding` 时，`--jev-concurrency` 限制同时在途的 embedding 请求数；两种 chat 打分方式忽略这个选项。

### 5.3 `--mode local`

`--mode local` 用本地权重加载的 reranker 打分（`--model-path`、`--reranker qwen|jina`、`--backend transformers|mlx`），或者用一个 HTTP `/rerank` 服务打分（`--backend http`、`RERANK_BASE_URL`、`RERANK_MODEL_NAME`、`RERANK_API_KEY`）。安装、权重和命令见 [local-rerank-CN.md](local-rerank-CN.md)。

```bash
$RUN --mode local --reranker qwen --backend http \
  --datasets musique --chunk-chars 2200 --output-dir output/sag2/<local-http>
```

### 5.4 参考分数

MuSiQue，1,000 题，除注明外 B=100。「做法」一列写的是适用的小节。

| 判分模型 | 做法 | R@1 | R@2 | R@5 | R@10 | AE@10 | 判断数 |
|---|---|---:|---:|---:|---:|---:|---:|
| JEV 1.14（baseline） | — | 34.96 | 62.94 | 80.75 | 87.33 | 70.7 | 331,029 |
| d1-ultra | 5.1 | 37.57 | 68.93 | 86.12 | 89.72 | 76.2 | 330,583 |
| knowline-35b，stateful 方式 | 5.1 | 32.58 | 60.85 | 81.14 | 86.80 | 70.1 | 331,429 |
| elephant-9B | 5.1 | 34.91 | 63.23 | 79.68 | 84.38 | 66.6 | — |
| knowline-4b，stateful 方式 | 5.1 | 32.67 | 57.73 | 75.98 | 81.73 | 61.8 | 332,780 |
| Qwen3-Reranker-8B，HTTP `/rerank` | 5.3 | 33.30 | 56.11 | 73.66 | 81.27 | 59.5 | 331,268 |
| Qwen3.6-35B-A3B，输出排序 | 5.2 `qwen-rank` | 33.38 | 56.49 | 72.90 | 76.90 | 53.4 | 327,215 |
| Qwen3-Reranker-0.6B | 5.3 | — | — | 62.54 | 74.18 | — | — |
| d1-3B，`--candidate-k 79` | 5.1 | 24.04 | 40.99 | 61.57 | 72.98 | 49.3 | 269,511 |
| Jina v3.5 | 5.3 | — | — | 65.61 | 72.13 | — | — |
| qwen3-rerank（托管服务，权重未公开） | — | — | — | 55.55 | 71.61 | — | — |
| bge-large-en-v1.5，余弦相似度 | 5.2 `embedding` | 28.73 | 41.22 | 57.12 | 66.31 | 36.4 | 329,647 |

按题目跳数拆开的 R@10（用第 9 节的 `metrics_by_hops.py` 计算）：

| 判分模型 | 2 跳（518 题） | 3 跳（316 题） | 4 跳（166 题） |
|---|---:|---:|---:|
| JEV 1.14（baseline） | 93.34 | 86.50 | 70.18 |
| Qwen3.6-35B-A3B，输出排序 | 85.04 | 74.05 | 56.93 |
| bge-large-en-v1.5，余弦相似度 | 77.22 | 63.40 | 37.80 |

表中除 JEV 以外的每个模型都运行在你自己准备的服务或权重上。reranker 各组保留下来的记录见 [results/rerank/README.md](../results/rerank/README.md)。

## 6. 200 题小样本

小规模的消融用 MuSiQue 的前 100 题和后 100 题。同一个配置跑两次，题目范围不同，输出目录不同：

```bash
$RUN $BASE --hop2-incoming-cap 10 --jev-criterion relevance \
  --offset 0   --limit 100 --output-dir output/sag2/<relevance-first100>
$RUN $BASE --hop2-incoming-cap 10 --jev-criterion relevance \
  --offset 900 --limit 100 --output-dir output/sag2/<relevance-last100>
```

`scripts/merge_runs.py` 按题目 id 把两次运行合并，输出一个分数：

```bash
uv run python scripts/merge_runs.py \
  output/sag2/<relevance-first100> output/sag2/<relevance-last100> \
  --dataset musique \
  --json output/sag2/<relevance-first100>/merged-200.json \
  --out-details output/sag2/<relevance-first100>/merged-200.jsonl
```

| 参数 | 含义 |
|---|---|
| 位置参数 `runs` | 运行目录或 `details.jsonl` 文件（包括 `--out-details` 和 `run_sag2_badcase.py` 写出的）。`sag2_badcase.jsonl` 不能当输入，传入会报错：它一行是一个没召回的标准证据段落，不是一题一行 |
| `--dataset` | 数据集名，默认 `musique` |
| `--base` | 以这次运行的逐题结果为起点，其余输入里出现的题替换它（第 7 节） |
| `--prefer-last` | 同一题出现在多个输入里时，取命令行上靠后的那个输入，而不是报错停止 |
| `--json` | 把输出的汇总写成 JSON |
| `--out-details` | 写出合并后的逐题行；这个文件可以代替运行目录传给其他脚本 |

输出包括：题数，每个输入贡献了多少题，`metrics`、`all_evidence_metrics`、`bm25_metrics` 三组指标的均值（百分数），以及请求数、判断数、输入 token、输出 token 的合计。合计只统计合并后保留下来的行。

200 题上的参考分数（jev-1.14，`--hop2-incoming-cap 10`）：

| 组 | 配置 | R@1 | R@2 | R@5 | R@10 | AE@10 | 判断数 |
|---|---|---:|---:|---:|---:|---:|---:|
| 判分标准 | `necessity`（对照） | 34.08 | 63.42 | 80.96 | 87.42 | 71.0 | 66,097 |
| 判分标准 | `relevance` | 33.88 | 59.21 | 77.50 | 84.71 | 65.5 | 65,546 |
| 候选来源 | BM25 第一阶段 + BM25 扩展（对照） | 34.38 | 63.04 | 81.42 | 87.63 | 71.5 | 65,939 |
| 候选来源 | 稠密第一阶段 + BM25 扩展 | 32.83 | 62.00 | 80.17 | 86.54 | 71.0 | 65,764 |
| 候选来源 | 稠密第一阶段 + 稠密扩展 | 34.00 | 63.46 | 80.54 | 87.46 | 70.0 | 66,589 |

200 题上的同题差值 `relevance` − `necessity`：R@1 −0.21 [−2.10, +1.68]，R@2 −4.21 [−7.16, −1.25]，R@5 −3.46 [−6.08, −0.84]，R@10 −2.71 [−5.12, −0.30]，AE@10 −5.50 [−10.92, −0.08]。

同一配置在这 200 题上跑两次，R@10 会相差约 ±1.25 个百分点（第 12 节）。

## 7. 难题重跑

`scripts/run_sag2_badcase.py` 读取一次已完成运行的 `details.jsonl`，挑出 Recall@10 小于 1 的题重新跑一遍。它往 `--output-dir` 写出：

- `sag2_badcase.jsonl`：每个仍然没进最终前 k 名的标准证据段落一行，带它在每一轮的位置和归类出的原因；
- `sag2_badcase_summary.md`：这些原因的计数，以及这次重跑的 JEV 用量；
- `details.jsonl`：这次重跑成功的每道题一行，格式与 `run_sag2_benchmark.py` 的相同。重跑失败的题不写进这个文件。

```bash
# 与原运行相同的参数
uv run python scripts/run_sag2_badcase.py --dataset musique \
  --run-dir output/sag2/<base> --output-dir output/sag2/<rerun> --no-langfuse
# 更大的候选池
uv run python scripts/run_sag2_badcase.py --dataset musique \
  --run-dir output/sag2/<base> --output-dir output/sag2/<rerun-k200> \
  --candidate-k 200 --no-langfuse
# 更大的末轮新候选上限
uv run python scripts/run_sag2_badcase.py --dataset musique \
  --run-dir output/sag2/<base> --output-dir output/sag2/<rerun-cap100> \
  --hop2-incoming-cap 100 --no-langfuse
# 重跑原运行的全部题，而不只是没召回全的题
uv run python scripts/run_sag2_badcase.py --dataset musique \
  --run-dir output/sag2/<base> --output-dir output/sag2/<rerun-all-cap100> \
  --hop2-incoming-cap 100 --all-questions --no-langfuse
```

| 选项 | 默认值 | 含义 |
|---|---|---|
| `--dataset` | `musique` | 数据集名 |
| `--dataset-dir` | `dataset` | 语料与题目文件所在目录 |
| `--run-dir` | `output/sag2/` 下最新的目录 | 从这次运行读取 `<数据集>/details.jsonl` 和 `<数据集>/config.json` |
| `--output-dir` | `output/sag2/badcase` | 输出目录；里面已有的文件会被覆盖 |
| `--all-questions` | 关 | 重跑原运行的全部题 |
| `--max-questions` | 0 | 只重跑挑出的前 N 题；0 表示全部 |
| `--candidate-k` | 100 | 每轮候选数 |
| `--hop2-incoming-cap` | 20 | 末轮新候选上限 |
| `--sag2-max-hops` | 2 | 扩展轮数 |
| `--top-k` / `--k-values` | 10 / `1,2,5,10` | 输出条数与评测的各个 k；挑题按其中最大的 k |
| `--max-concurrency` / `--bench-size` | 8 / 16 | 同时处理的题数；每批写盘的题数 |
| `--sag2-cache-dir` | `.cache/sag2` | 索引目录 |
| `--env-file` | `.env` | 配置文件 |
| `--langfuse-run-tag` | `badcase-<日期>` | trace 的批次名 |
| `--no-langfuse` | 关 | 只写文件。不传时，如果配置了 Langfuse 凭据并装了 `langfuse` extra，脚本还会写 trace |

把重跑结果与原运行里其余的题合并，得到全部题上的分数，再与原运行比较：

```bash
uv run python scripts/merge_runs.py --base output/sag2/<base> \
  output/sag2/<rerun-all-cap100>/details.jsonl \
  --out-details output/sag2/<rerun-all-cap100>/merged.jsonl
uv run python scripts/paired_difference.py \
  --a output/sag2/<base> --b output/sag2/<rerun-all-cap100>/merged.jsonl
```

**重跑参数与原运行保持一致方面的限制。** 重跑只从原运行的 `config.json` 里沿用两项：题型（`jev_question_type`）和名称短语抽取方式（`name_extractor`）。其余全部来自重跑脚本自己的选项或代码默认值：切块长度 1200、切词器 `current`、stateful 的判分请求组织方式、判分标准 `necessity`、10 个起点段落、20 个扩展词，以及重跑启动时生效的 `JEV_BASE_URL` 和 `JEV_MODEL`。脚本提供了候选数、末轮上限、扩展轮数的选项，没有提供切块长度、切词器、请求组织方式、判分标准的选项。所以只有当原运行在这四项上用的是代码默认值时，重跑结果才能与它合并。用 `$BASE` 跑出的运行（切块 2200、inline 方式）无法做到一致，它的重跑结果不能与它合并。请改用一次按代码默认值跑的运行作为原运行：

```bash
$RUN --datasets musique --concurrency 20 --output-dir output/sag2/<base>
```

重跑脚本按切块长度 1200 打开 `<cache-dir>/<数据集>.sqlite`；如果这个文件是按别的切块长度建的，它会被重建。想保留原来的索引，传 `--sag2-cache-dir` 另用一个目录。

参考结果。原运行为 B=100、末轮上限 20，它的 1,000 题里有 272 题 Recall@10 小于 1。平均 Recall@10 以百分数给出。

| 题集 | 配置 | 平均 Recall@10 | 全部召回的题数 | 仍漏掉的标准证据段落 | 判断数 | 输入 token |
|---|---|---:|---:|---:|---:|---:|
| 272 道难题 | 原运行（B=100，上限 20） | 56.37 | 0 | 374 | — | — |
| 272 道难题 | 同参数重跑 | 58.21 | 14 | 360 | 90,650 | 28,444,058 |
| 272 道难题 | B=200，上限 20 | 61.40 | 31 | 329 | 169,092 | 53,066,366 |
| 272 道难题 | B=100，上限 100 | 59.59 | 25 | 351 | 90,535 | 28,680,959 |
| 其余 728 题 | B=100，上限 20 | 98.25 | 693 | 35 | 239,748 | 74,411,781 |
| 其余 728 题 | B=100，上限 100 | 96.53 | 664 | 66 | 240,325 | 75,554,626 |
| 全部 1,000 题 | 原运行（B=100，上限 20） | 87.42 | 711 | 394 | — | — |
| 全部 1,000 题 | B=100，上限 20（272 题取原运行，728 题取重跑） | 87.36 | 707 | 395 | — | — |
| 全部 1,000 题 | B=100，上限 100（272 题取原运行，728 题取重跑） | 86.48 | 689 | 417 | — | — |

| 同题对比 | 题数 | 差值均值（百分点） | 95% 区间 | 升 / 降 / 不变 |
|---|---:|---:|---|---|
| B=200 − B=100 | 272 | +3.19 | — | 49 / 21 / 202 |
| 同参数重跑 − 原运行 | 272 | +1.84 | [+0.52, +3.19] | 25 / 12 / 235 |
| 上限 100 − 上限 20 | 272 | +1.38 | [−0.58, +3.34] | 36 / 24 / 212 |
| 上限 100 − 上限 20 | 728 | −1.72 | [−2.66, −0.85] | 21 / 50 / 657 |
| 上限 100 − 上限 20 | 1,000 | −0.88 | [−1.74, −0.03] | — |

这 272 题是因为没召回全才被挑出来的，它们的均值不能当作整个数据集上的增益。对比表的第二行显示了同样的参数在这些题上重跑一次会变动多少。

## 8. 三种检索后端的 Agentic 检索

在 `--mode agentic` 下，由一个 LLM 调用检索工具，自己决定下一次查什么，最后选出十个段落。`--agentic-search` 决定工具做什么：`sag2`（默认，完整的 SAG2，包括 JEV）、`bm25`（按 FTS5 BM25 的顺序返回，不调用 JEV）、`dense`（按 Elasticsearch 向量索引的余弦相似度顺序返回，不调用 JEV；前置条件与 4.8 相同）。模型配置、请求记录与恢复方式见 [agentic-CN.md](agentic-CN.md)。

参考运行使用本地部署的 Qwen3.6-35B-A3B，走 chat 接口，每题最多 3 次成功检索，每次返回 20 段，每次 SAG2 调用扩展 1 轮，切块长度 2200。`--max-tool-calls` 的代码默认值是 6，所以必须显式传 3。`prompts/agentic_sag2.txt` 里的 agent 提示词写的也是三次检索、每次二十段。

```bash
AGENT="--mode agentic --datasets musique --chunk-chars 2200 \
  --expansions 1 --max-tool-calls 3 --return-k 20 --top-k 10 \
  --llm-api chat --llm-base-url <llm-base-url> \
  --llm-model <llm-model-name> --reasoning-effort default"

$RUN $AGENT --agentic-search sag2  --output-dir output/sag2/<agentic-sag2>
$RUN $AGENT --agentic-search bm25  --output-dir output/sag2/<agentic-bm25>
$RUN $AGENT --agentic-search dense --output-dir output/sag2/<agentic-dense>
```

`<llm-base-url>` 是以 `/v1` 结尾的 OpenAI 兼容 base URL。LLM 的 key 先从 `--llm-api-key-env` 指定的变量读（默认 `LLM_API_KEY`），再从 `OPENAI_API_KEY` 读，两者至少有一个非空。`bm25` 和 `dense` 两种后端不需要 JEV 的 key。第一次试跑可以加 `--limit 10`。

| 方法 | R@1 | R@2 | R@5 | R@10 | AE@10 | 成功检索次数 | Agent 请求数 | Agent 输入 token（百万） | JEV 请求数 | JEV 输入 token（百万） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Agentic + SAG2 检索 | 36.03 | 67.03 | 87.21 | 91.62 | 79.8 | 2,648 | 5,614 | 35.78 | 5,296 | 185.67 |
| Agentic + BM25 检索 | 35.49 | 63.33 | 81.21 | 83.85 | 63.9 | 2,790 | 6,147 | 37.29 | 0 | 0 |
| Agentic + bge 稠密检索 | 35.15 | 62.73 | 80.72 | 84.20 | 65.1 | 2,702 | 6,056 | 38.34 | 0 | 0 |
| SAG2 baseline（非 agentic） | 34.96 | 62.94 | 80.75 | 87.33 | 70.7 | — | — | — | 2,999 | 103.03 |
| BM25（非 agentic） | 28.71 | 37.50 | 47.66 | 54.50 | 17.5 | — | — | — | 0 | 0 |
| 论文的 agentic 运行（gpt-6.1-sol） | 38.21 | 71.99 | 92.20 | 95.39 | 89.1 | — | — | — | — | — |

Agentic + SAG2 那次运行共做了 555,729 次 JEV 判断。agentic 模式下，`metrics.json` 还多出 `search_calls` 和 `llm_usage` 两项。

按题目跳数拆开的 R@10（第 9 节的 `metrics_by_hops.py`）：

| 跳数 | 题数 | Agentic + SAG2 检索 | SAG2 baseline | 论文的 agentic 运行 | Agentic − baseline [95% 区间] |
|---|---:|---:|---:|---:|---|
| 2 | 518 | 95.75 | 93.34 | 98.07 | +2.41 [+1.06, +3.86] |
| 3 | 316 | 92.09 | 86.50 | 97.36 | +5.59 [+3.27, +7.91] |
| 4 | 166 | 77.86 | 70.18 | 83.28 | +7.68 [+4.52, +10.99] |
| 全部 | 1,000 | 91.62 | 87.33 | 95.39 | +4.29 [+3.16, +5.46] |

论文的 agentic 运行保存在 `results/agentic/`，可以用 `uv run python scripts/verify_agentic_results.py` 离线核对；它的设置见 [agentic-CN.md](agentic-CN.md)。

备注：

- agentic 模式下，工具里的 SAG2 调用固定使用 stateful 的判分请求组织方式。`--jev-payload-style` 会被写进 `config.json`，但不改变发出的请求。
- 每道题的最终输出里带一个简短的答案字符串。`scripts/score_agentic_answers.py` 离线给它算精确匹配（EM）和 token 级 F1，不调用任何模型。它的参数是各次运行的数据集子目录：

```bash
uv run python scripts/score_agentic_answers.py \
  output/sag2/<agentic-sag2>/musique output/sag2/<agentic-bm25>/musique \
  --dataset musique --write
```

它对每个目录输出 `rows`、`scored`、`missing_answer_field`、`empty_answer`、`metrics.exact_match`、`metrics.f1`，以及按检索次数分组的同样两个指标（`by_search_calls`）。加 `--write` 时，还把汇总和逐题得分写进各目录的 `qa_answer_metrics.json`。比较之前先把答案归一化：转小写、去掉标点、去掉 a/an/the 三个词、合并空白。

## 9. 统计量的计算

两个脚本都接受运行目录或 `details.jsonl` 文件（包括 `merge_runs.py --out-details` 写出的文件），并按题目 id 把各次运行对应起来。

### 9.1 同题差值与 95% 区间

```bash
uv run python scripts/paired_difference.py \
  --a output/sag2/<control> --b output/sag2/<changed> \
  --dataset musique --resamples 5000 --seed 0 \
  --json output/sag2/<changed>/paired.json
```

| 选项 | 默认值 | 含义 |
|---|---|---|
| `--a`、`--b` | 必填 | 两次运行；差值为 b − a |
| `--dataset` | `musique` | 数据集名 |
| `--metrics` | `Recall@1 Recall@2 Recall@5 Recall@10 AllEvidence@10` | 要比较的指标 |
| `--resamples` | 5000 | bootstrap 重采样次数 |
| `--seed` | 0 | 随机数种子；每个指标都从这个种子开始 |
| `--json` | 不设 | 把结果写成 JSON |

两次运行的题目集合必须相同，否则脚本停止，并报告两边各多出多少题。每个指标输出以下各项（括号内是 JSON 里的字段名），单位是百分点：

- a 的均值与 b 的均值（`mean_a`、`mean_b`）；
- 逐题差值 b − a 的均值（`difference`）；
- 百分位 bootstrap 95% 区间（`ci_low`、`ci_high`）：把逐题差值有放回地重采样 `--resamples` 次，每次取均值，报告这些均值的第 2.5 和第 97.5 百分位；
- b 高于、低于、等于 a 的题数（`improved`、`worsened`、`unchanged`），以及题数（`questions`）。

### 9.2 按跳数拆分

```bash
uv run python scripts/metrics_by_hops.py \
  output/sag2/<baseline> output/sag2/<agentic-sag2> \
  --dataset musique --k 10 --json output/sag2/<agentic-sag2>/by-hops.json
```

| 选项 | 默认值 | 含义 |
|---|---|---|
| 位置参数 `runs` | 必填 | 一次或多次运行 |
| `--dataset` | `musique` | 数据集名 |
| `--dataset-dir` | `dataset` | 题目文件所在目录 |
| `--k` | 10 | Recall@k 的 k，可以给多个 |
| `--resamples`、`--seed` | 5000、0 | bootstrap 设置，恰好给两次运行时使用 |
| `--json` | 不设 | 把结果写成 JSON |

跳数从 `<dataset-dir>/<dataset>.json` 的题目 id 读取：MuSiQue 的题目 id 以 `2hop`、`3hop` 或 `4hop` 开头。题目 id 没有这种前缀的数据集，脚本会拒绝处理。输出里，每次运行各有一张表，列出每个跳数以及全部题的题数和 Recall@k（百分数）（JSON 里的 `runs`）。恰好给两次运行时，还输出每个跳数上「第二个减第一个」的同题差值，字段与 9.1 相同（`paired_difference`）；这时两次运行的题目集合必须相同。

## 10. 成本与耗时

不同运行测得的耗时不能相互比较：各次运行的日期不同，服务负载不同，重试次数也不同。所以文中报告的 JEV 耗时是用一个固定公式由输入 token 数换算出来的。

### 10.1 公式

- 输入 token 数为 N 的一次请求，平均耗时 μ(N) = 0.00624075 · N + 260.519 毫秒。N 是服务返回的输入 token 数，输出 token 不进入公式。
- 单次请求耗时的标准差 σ(N) = max(309.7907 − 0.00771606 · N, 30) 毫秒。
- 一道题的 JEV 耗时 = 这道题各次成功请求的 μ 之和（同一道题的请求先后执行）。
- 整批的 JEV 耗时 = 各题之和 ÷ 并发数。换算时并发数取 10。
- 端到端每题耗时 = 每题 JEV 耗时的均值 + M，其中 M 是每题本地步骤耗时的中位数（BM25 查询、选扩展词、读 SQLite、合并候选）。端到端整批耗时 = 整批 JEV 耗时 + M · n ÷ 并发数。

μ 是一条直线，所以对全部请求求和时，只需要输入 token 总数 ΣN、成功请求数 R 和题数 n：

```text
每题 JEV 耗时（秒） = (0.00624075 · ΣN + 260.519 · R) / (1000 · n)
整批 JEV 耗时（秒） = (0.00624075 · ΣN + 260.519 · R) / (1000 · 10)
端到端每题         = 每题 JEV 耗时 + M
端到端整批         = 整批 JEV 耗时 + M · n / 10
```

**适用范围。** 这条直线由并发 10 下的两组测得的均值确定：每次请求 21,499.7 输入 token 时 394.6933 毫秒，37,738.7 输入 token 时 496.0368 毫秒。它覆盖每次请求约 21,500 到 37,739 输入 token 的范围；这个范围以外的值是沿直线延伸得到的。两个系数只对测出它们的那个判分服务成立。换了判分服务，要自己测两个点，用 `--slope` 和 `--intercept` 传入新的直线。

### 10.2 `jev_timing.py`

脚本有三个子命令。它们都接受 `--slope`（默认 0.00624075 毫秒每 token）、`--intercept`（默认 260.519 毫秒）、`--concurrency`（默认 10，用于换算整批耗时）和 `--json`。

```bash
# 论文数据集的一次或多次运行：实测值与换算值
uv run python scripts/jev_timing.py musique output/sag2/<baseline> --local-median 0.049

# 若干个 EnterpriseRAG-Bench 评测目录合并统计；见 enterprise-CN.md
uv run python scripts/jev_timing.py enterprise <evaluation-dir> [<evaluation-dir> ...]

# 只按公式由 ΣN、R、n 计算
uv run python scripts/jev_timing.py formula \
  --input-tokens 103031322 --requests 2999 --questions 1000 --local-median 0.049
```

- `musique <run>...`（可加 `--dataset`，默认 `musique`）读取 `details.jsonl` 和 `metrics.json`。实测值：每题耗时的均值与中位数（`measured_per_question_mean_s`、`measured_per_question_median_s`）、各题耗时之和（`measured_elapsed_sum_s`）、最后一次启动的整批耗时（`measured_wall_last_invocation_s`，续跑过的运行这个值偏小）以及两者之比（`implied_concurrency`）。换算用的输入：`questions`、`requests`、`input_tokens`。换算值：`jev_per_question_s`、`jev_batch_s`；传了 `--local-median` 时还有 `end_to_end_per_question_s` 和 `end_to_end_batch_s`。
- `enterprise <eval_dir>...` 读取 EnterpriseRAG-Bench 评测的逐题文件和保存下来的每次请求尝试。这类运行保存了每次尝试的 HTTP 耗时，所以脚本自己算出本地步骤中位数，并输出全部四个换算值。
- `formula` 不读任何运行结果。`--input-tokens`、`--requests`、`--questions` 必填；`--local-median` 让它多输出两个端到端的值；`--request-tokens N` 让它另外输出单次请求的 μ(N) 与 σ(N)。

### 10.3 用 `replay_local_timing.py` 得到本地步骤中位数

论文数据集上的运行不保存每次请求的 HTTP 耗时，所以本地步骤耗时不能用减法得到。`replay_local_timing.py` 根据一次已完成运行的 `config.json` 和 `details.jsonl` 里的 `trace`，把本地检索调用重新执行一遍并计时，不发任何模型请求：

```bash
uv run python scripts/replay_local_timing.py output/sag2/<baseline> \
  --dataset musique --json output/sag2/<baseline>/local_timing.json
```

选项：`--dataset`（默认 `musique`）、`--dataset-dir`（默认 `dataset`）、`--cache-dir`（默认 `.cache/sag2`）、`--limit N`（只回放题号最小的 N 题）、`--json`。脚本按 `config.json` 记录的切块器、切块长度和切词器打开索引，文件不存在时先建索引。它输出每题耗时的中位数、均值、最小值、最大值（`median_s`、`mean_s`、`min_s`、`max_s`），各类调用单次耗时的中位数，以及「回放得到的第 0 轮候选与记录的 trace 相同」的题数。这个题数如果小于总题数，说明索引与那次运行所用的不是同一份。用稠密检索的轮次不在本地执行，不计时。把 `median_s` 传给 `jev_timing.py musique --local-median`。

### 10.4 算例

baseline：ΣN = 103,031,322 输入 token，R = 2,999 次请求，n = 1,000 题，M = 0.049 秒。

```text
0.00624075 × 103,031,322 + 260.519 × 2,999 = 1,424,289 毫秒
每题 JEV 耗时 = 1,424,289 / (1000 × 1000) = 1.42 秒
整批 JEV 耗时 = 1,424,289 / 10,000       = 142.43 秒
端到端每题   = 1.42 + 0.049              = 1.47 秒
端到端整批   = 142.43 + 0.049 × 1000/10  = 147.3 秒
```

作为对照，baseline 那次运行本身同时处理 20 题，测得每题 10.20 秒、整批 515.59 秒；这两个数包含等待请求名额和重试的时间。

MuSiQue 两次全量运行的参考用量：

| 运行 | JEV | 题数 | 请求数 | 判断数 | 输入 token | 输出 token | 本地步骤中位（秒） | 换算的每题 JEV 耗时（秒） | 换算的端到端每题（秒） | 换算的端到端整批（秒） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 论文运行 | 1.13 | 1,000 | 3,000 | 331,325 | 103,009,024 | 6,966,868 | 0.05 | 1.42 | 1.47 | 147.29 |
| baseline | 1.14 | 1,000 | 2,999 | 331,029 | 103,031,322 | 6,958,993 | 0.049 | 1.42 | 1.47 | 147.3 |

建 MuSiQue 的索引不调用任何模型：11,656 个段落，8 个进程约 2 到 3 秒，文件约 26 MiB。

## 11. 无法用当前仓库复现的实验

下表前五项的情况相同：结果保留，代码已删除，无法用当前仓库复现。

| 实验 | 是什么 | 参考结果 | 为什么不能复现 |
|---|---|---|---|
| 最终前 10 名的多样性重排（DPP） | 对最终的十个段落做一次多样性重排 | 带重排：R@1/2/5/10 = 34.45 / 62.86 / 80.73 / 87.14，AE@10 70.7。不带重排（baseline）：34.96 / 62.94 / 80.75 / 87.33，AE@10 70.7 | 代码已删除 |
| 只测第 0 轮 BM25 的两种切词方案 | spaCy 切词加 spaCy 停用词表；jieba 与 spaCy 混合 | R@1/2/5/10 与 R@100：现行方案 28.71 / 37.50 / 47.66 / 54.50 与 73.15；spaCy 加 spaCy 停用词 26.92 / 35.63 / 46.00 / 53.21 与 72.88；jieba 与 spaCy 混合 26.75 / 35.27 / 45.58 / 52.82 与 72.60 | 代码已删除 |
| 第 0 轮打分公式的五种换法 | 各词分数相加；前 50 名融合后其余按 IDF 交错；RRF（k=60）；逐词交错召回；只用最稀有的词召回 | 2,648 条标准证据段落中进入前 100 名的条数：现行公式 1,886；前 50 名融合加 IDF 交错 1,830；RRF 1,803；逐词交错 1,550 与 1,539（两种做法）；只用最稀有的词 1,053 | 代码已删除 |
| 问答判分时开启 reasoning effort | 给答案质量判分模型加上 reasoning effort 设置 | — | 代码已删除 |
| 六个一次性检查脚本 | 对照作者本地的运行结果逐项复核个别数值的脚本 | — | 脚本已移除；它们依赖未随仓库发布的运行结果 |
| 稠密检索（4.8，以及第 8 节的 `--agentic-search dense`） | 候选来自向量索引 | 见 4.8 与第 8 节 | 代码在仓库里，但需要你自己准备 Elasticsearch 向量索引和 embedding 服务 |
| 其他判分模型（第 5 节） | 兼容 JEV 接口的服务、chat 模型、reranker、向量相似度 | 见 5.4 | 代码在仓库里，但服务与权重不提供 |
| Agentic 运行（第 8 节） | 由 LLM 主导的检索 | 见第 8 节 | 代码在仓库里，但需要你自己准备 LLM 服务；论文那次运行用的是 gpt-6.1-sol |
| 主表的其余各行 | 稠密检索方法、原 SAG、HippoRAG 2 | 见 [README](../README-CN.md) 的主表 | 引自其他论文，或由其他代码库跑出；本仓库没有代码。原 SAG：https://github.com/Zleap-AI/SAG |

## 12. 重复运行之间的波动

判分服务不是确定性的。两次设置完全相同的运行，聚合分数接近，逐题结果会有差别。

- 1,000 题上的聚合分数在同一配置的多次运行之间是稳定的。
- 逐题结果会变。把一次全量运行里没召回全的 272 题用同样的参数重跑，25 题变好、12 题变差、235 题不变（第 7 节）。
- 在 200 题小样本上，同一配置跑两次，R@10 会相差约 ±1.25 个百分点。200 题上这么大的差别不能说明所测的改动有没有效果。
- 比较改动后的运行与对照运行时，看同题差值及其区间（9.1 节），不要只看两个聚合分数，也不要逐题比较两次运行。
- JEV 版本不同、切块长度不同或判分请求组织方式不同的运行是不同的实验。两行相减之前，先核对 `config.json` 和 `actual_jev_models`。
