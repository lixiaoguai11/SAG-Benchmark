<p align="center"><img src="assets/logo.svg" alt="Zleap AI" width="220" /></p>

# SAG2

[English](README.md) | **简体中文**

**SAG2：无需嵌入模型的多跳证据检索。** 使用 SQLite FTS5、BM25 和 JEV，在查询时沿“问题 → 段落 → 词项 → 新段落”寻找证据。导入阶段只构建本地词法索引；Agentic SAG2 和本地 Rerank 是可选扩展。

| 你要复现的方法 | 文档与代码位置 |
|---|---|
| **SAG2**：BM25、JEV 与词项扩展 | 当前文档与 `scripts/` |
| **原 SAG 论文**：事件、实体与图检索 | **[原 SAG 复现指南](https://github.com/Zleap-AI/SAG)**；另一个独立仓库 |

[原 SAG 论文](https://arxiv.org/abs/2606.15971) · [SAG 项目](https://github.com/Zleap-AI/SAG) · [论文结果与来源](results/README.md)

**目录**

- **SAG2**
  - [Benchmark 分数复现](#benchmark-分数复现)
  - [方法流程](#方法流程)
  - [快速开始](#快速开始)
  - [数据集](#数据集)
  - [检索配置与参数](#检索配置与参数)
  - [输出与恢复](#输出与恢复)
  - [常用脚本](#常用脚本)
- **扩展方法**
  - [Agentic SAG2](#agentic-sag2)
  - [本地 Rerank](#本地-rerank)
  - [运行其他项目](https://github.com/Zleap-AI/SAG)
- **代码与复现**
  - [文档](#文档)
  - [代码与数据目录](#代码与数据目录)
  - [复现说明与消融](#复现说明与消融)
  - [原 SAG 论文读者](#原-sag-论文读者)
  - [索引与费用](#索引与费用)
  - [索引与实验设置](#索引与实验设置)
  - [离线核对](#离线核对)

## Benchmark 分数复现

SAG2 在 MuSiQue、2WikiMultiHopQA、HotpotQA 各评测1,000题。R@10 分别为 **86.62%、97.43%、99.00%**；EnterpriseRAG-Bench 覆盖 **511,962篇源文档**，470道有标签问题的文档R@5为 **77.16%**（R@10 81.12%）。

下表为论文主表，实验设置见[复现说明](#索引与实验设置)。数值为百分比，粗体表示该列最高值。R@k 衡量前k个去重结果找回的标准证据比例；AE@k 衡量是否找齐全部证据。**表中R@k为证据召回率。**

<table>
  <thead>
    <tr><th rowspan="2">方法</th><th colspan="4">MuSiQue</th><th colspan="4">2WikiMultiHopQA</th><th colspan="4">HotpotQA</th></tr>
    <tr><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th></tr>
  </thead>
  <tbody>
    <tr><th colspan="13">基础检索</th></tr>
    <tr><td>BM25</td><td align="right">28.71</td><td align="right">37.50</td><td align="right">47.66</td><td align="right">54.50</td><td align="right">40.10</td><td align="right">57.93</td><td align="right">67.05</td><td align="right">71.50</td><td align="right">39.75</td><td align="right">57.95</td><td align="right">74.40</td><td align="right">86.90</td></tr>
    <tr><td>Contriever</td><td align="right">24.50</td><td align="right">33.54</td><td align="right">45.32</td><td align="right">53.58</td><td align="right">34.40</td><td align="right">48.60</td><td align="right">59.25</td><td align="right">65.20</td><td align="right">39.30</td><td align="right">57.45</td><td align="right">74.85</td><td align="right">82.75</td></tr>
    <tr><th colspan="13">大规模嵌入模型</th></tr>
    <tr><td>BGE-Large-EN-v1.5</td><td align="right">29.42</td><td align="right">41.68</td><td align="right">56.32</td><td align="right">64.08</td><td align="right">41.48</td><td align="right">62.28</td><td align="right">69.83</td><td align="right">73.75</td><td align="right">45.45</td><td align="right">76.20</td><td align="right">89.20</td><td align="right">93.35</td></tr>
    <tr><td>GTE-Qwen2-7B</td><td align="right">35.19</td><td align="right">48.06</td><td align="right">61.92</td><td align="right">70.80</td><td align="right">43.45</td><td align="right">65.58</td><td align="right">74.18</td><td align="right">78.63</td><td align="right">46.40</td><td align="right">73.95</td><td align="right">88.45</td><td align="right">93.55</td></tr>
    <tr><td>GritLM-7B</td><td align="right">34.86</td><td align="right">50.70</td><td align="right">66.22</td><td align="right">75.19</td><td align="right">41.85</td><td align="right">66.23</td><td align="right">75.62</td><td align="right">79.40</td><td align="right">46.40</td><td align="right">81.15</td><td align="right">93.40</td><td align="right">97.20</td></tr>
    <tr><td>NV-Embed-v2</td><td align="right">34.02</td><td align="right">51.08</td><td align="right">68.84</td><td align="right">77.27</td><td align="right">43.23</td><td align="right">68.93</td><td align="right">77.00</td><td align="right">80.75</td><td align="right">46.90</td><td align="right">85.55</td><td align="right">95.25</td><td align="right">97.70</td></tr>
    <tr><th colspan="13">结构增强检索</th></tr>
    <tr><td>HippoRAG 2</td><td align="right">30.65</td><td align="right">49.52</td><td align="right">65.13</td><td align="right">73.76</td><td align="right">42.38</td><td align="right">76.55</td><td align="right">90.35</td><td align="right">93.40</td><td align="right">44.40</td><td align="right">78.35</td><td align="right">94.35</td><td align="right">97.15</td></tr>
    <tr><td>SAG (Ours)</td><td align="right"><strong>36.82</strong></td><td align="right"><strong>63.62</strong></td><td align="right">80.36</td><td align="right">83.37</td><td align="right"><strong>43.81</strong></td><td align="right">83.93</td><td align="right">93.34</td><td align="right">93.57</td><td align="right">47.80</td><td align="right">91.55</td><td align="right">96.50</td><td align="right">97.70</td></tr>
    <tr><td><strong>SAG2 (Ours)</strong></td><td align="right">34.30</td><td align="right">62.18</td><td align="right"><strong>80.68</strong></td><td align="right"><strong>86.62</strong></td><td align="right">43.55</td><td align="right"><strong>85.50</strong></td><td align="right"><strong>97.35</strong></td><td align="right"><strong>97.43</strong></td><td align="right"><strong>48.30</strong></td><td align="right"><strong>93.60</strong></td><td align="right"><strong>98.45</strong></td><td align="right"><strong>99.00</strong></td></tr>
  </tbody>
</table>

主表的BM25为论文固定参考值，其他基线来源见 [主表数据](results/paper/main-results.json)。三个多跳数据集使用固定开发集子集，MuSiQue含518道两跳、316道三跳、166道四跳，且用于方法开发。企业文档结果见下表；[消融](#复现说明与消融)与Agentic结果在后文单独报告。

EnterpriseRAG-Bench共511,962篇源文档，下表为470道有标签问题的文档R@10（%）。SAG2的运行配置：切块器 `legacy-boundaries-v0`、`--chunk-chars 1000`、JEV版本jev-1.14、并发10。「同轮BM25」是同一次运行在同一索引上记录的初始BM25排序，未经JEV评分。

| 问题类型 | n | BM25† | Vector† | Bash Agent† | 同轮BM25 | **SAG2 (Ours)** |
| --- | --- | --- | --- | --- | --- | --- |
| 基础检索 | 175 | 77.7 | 48.6 | 61.7 | 76.00 | 89.71 |
| 语义检索 | 125 | 43.2 | 24.8 | 29.6 | 38.40 | 56.80 |
| 文档内推理 | 40 | 90.0 | 57.5 | 75.0 | 97.50 | 100.00 |
| 项目关联 | 40 | 65.5 | 49.2 | 43.2 | 58.52 | 79.14 |
| 限定条件 | 30 | 85.0 | 83.3 | 78.3 | 90.00 | 96.67 |
| 信息冲突 | 20 | 82.5 | 55.0 | 72.5 | 87.50 | 90.00 |
| 完整性 | 20 | 46.5 | 33.4 | 59.0 | 56.64 | 73.10 |
| 其他 | 20 | 90.0 | 75.0 | 100.0 | 90.00 | 100.00 |
| 总体 | 470 | 68.4 | 46.0 | 55.8 | 67.50 | 81.12 |

† 引自[数据集论文](https://arxiv.org/abs/2605.05253)，不是本仓库运行的结果。Bash Agent返回的文档数不固定，其余各列取前十篇文档。总体文档R@5：SAG2为77.16，同轮BM25为59.66。运行命令见 [EnterpriseRAG-Bench 指南](docs/enterprise-CN.md)。

## 方法流程

![SAG2 索引与检索流程](assets/sag2-workflow.png)

1. **索引原文。** 分词后写入SQLite FTS5，保留来源、章节与词频；无需嵌入或离线语义抽取。
2. **问题检索段落。** BM25取最多100个候选，JEV `noul` 根据原问题及已有证据判断每段的证据价值。
3. **段落提取词项。** 从最多10个扩展起点选出最多20个词项，综合词频、稀有度、问题联系及JEV评分。
4. **检索更多证据。** 按词项分别查询、交错合并和去重，加入保留证据后重新评分；默认追加两轮。
5. **输出来源。** 按每段的 JEV 评分与词项融合分排序，取前十，不增加模型请求。

JSON语料默认按纯文本分段；提供`path`时按文件后缀识别Markdown或代码。原文不添加生成式批注。标准答案与证据标注只用于评测，不传入检索模型。算法、提示词与优化实现位于 [scripts/sag2.py](scripts/sag2.py)；原 SAG 的事件／实体路线见 [SAG 项目](https://github.com/Zleap-AI/SAG)。

## 快速开始

以下命令均在仓库根目录执行。原 SAG 读者请先看 [SAG 项目](https://github.com/Zleap-AI/SAG)，使用它自己的依赖和配置。

### 1. 安装

需要 Python **3.11+**、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和 C 编译器。首次使用会编译SQLite评分扩展；macOS使用Xcode Command Line Tools，Linux使用GCC或Clang，Windows使用MSVC Build Tools。SAG2默认安装不需要Docker、MySQL、Elasticsearch或GPU。Shell示例使用Bash（Linux、macOS或WSL）；PowerShell可用Copy-Item复制配置。论文对照脚本目前要求类Unix环境。

```bash
git clone https://github.com/Zleap-AI/SAG-Benchmark.git
cd SAG-Benchmark
uv sync --frozen
```

已有仓库时，后续SAG2命令都在仓库根目录运行，使用 `.venv/`。

默认安装可在全部数据集上运行 BM25 + JEV。其他功能需要可选依赖，用 `uv sync --frozen --extra <名称>` 安装（要装多个时重复写 `--extra`）：

| 可选依赖 | 用在哪里 |
|---|---|
| `langfuse` | `--langfuse-trace` |
| `crud` | `scripts/run_crud_judge.py` |
| `bge` | `--chunk-policy bge-tokens-v1` |
| `parquet` | `scripts/convert_decisionrag_datasets.py`、`scripts/materialize_enterprise_tier.py` |
| `paper-bm25` | `scripts/enterprise_paper_bm25.py` |
| `stem` | `--tokenizer anserini` |
| `ner` | `--name-extractor spacy`，以及 `--tokenizer regex_stop`、`regex_clean`、`spacy`；还需安装 `en_core_web_sm` 模型 wheel |

本地Rerank使用的是依赖组 `local` 与 `local-mlx`（见[本地 Rerank](#本地-rerank)）。全部环境变量见[配置说明](docs/configuration-CN.md)。

### 2. 配置 JEV

首次运行复制配置；已有配置请保留：

```bash
test -f .env || cp .env.example .env
```

在仓库根目录的 `.env` 中填写：

```dotenv
OPENROUTER_API_KEY=your_api_key
JEV_BASE_URL=https://openrouter.ai/api/alpha/decisions
JEV_MODEL=typesafe/jev-1.13
```

密钥可以写成 `OPENROUTER_API_KEY` 或 `JEV_API_KEY`，两个都填时用 `OPENROUTER_API_KEY`。默认评分类型为 `noul`。论文运行记录的实际返回模型为 `typesafe/jev-1.13-20260917`；服务商的模型版本可能变化，请以自己输出里记录的模型为准。密钥通过环境变量或 `--env-file` 读取，不放在命令行中。`.env.example` 里还有各项可选功能的配置段，只填用到的即可。要改用其他兼容JEV接口的服务，见[配置说明](docs/configuration-CN.md)。

### 3. 准备数据和索引

```bash
# 下载三个论文数据集缺少的文件并建索引；不请求模型
uv run python scripts/run_sag2_benchmark.py --datasets paper --download --index-only
```

`--datasets paper` 表示 `musique`、`2wikimultihopqa`、`hotpotqa` 三个数据集。默认值 `--datasets all` 表示[数据集](#数据集)表中除 `limit_*` 以外的十个数据集。`--download` 只下载三个论文数据集；其余数据集必须已经放在 `dataset/` 下（见[数据集](#数据集)），否则运行会报错退出，并列出每个缺少的文件及生成它的脚本。已存在的同语料、同切片配置索引会被复用。终端显示各数据集的原文数、片段数、题数，汇总状态为 `indexed`。默认索引位于 `.cache/sag2/`。只需要一个数据集时用 `--dataset musique`。

### 4. 先跑10题

```bash
uv run python scripts/run_sag2_benchmark.py \
  --dataset musique --limit 10 --concurrency 10 \
  --output-dir output/sag2/musique-smoke
```

`--limit` 只限制评测题数，检索仍覆盖完整语料。此步骤会产生Jev API费用；完成后终端输出Recall指标。逐题结果位于 `output/sag2/musique-smoke/musique/details.jsonl`，分数位于同目录的 `metrics.json`。

### 5. 全量运行

```bash
# 三个论文数据集各1,000题
uv run python scripts/run_sag2_benchmark.py --datasets paper --concurrency 10

# 或只运行指定数据集
uv run python scripts/run_sag2_benchmark.py \
  --datasets hotpotqa 2wikimultihopqa --concurrency 10
```

需要明确保存位置时，加 `--output-dir output/sag2/my-run`；新运行要求该目录尚不存在。检查依赖、数据和小规模结果后再运行全量。不写 `--datasets` 时会运行全部十个数据集，要求它们的文件都已在 `dataset/` 下。

### 代码默认值与表中结果所用配置

上面的命令使用代码默认值：`--chunk-chars 1200`、`--jev-payload-style stateful`、`--concurrency 10`、`JEV_MODEL=typesafe/jev-1.13`。表中结果的运行在这几项上用的是别的取值：

| 结果 | 配置 |
|---|---|
| 主表三个数据集（MuSiQue R@10 86.62） | jev-1.13 |
| [复现指南](docs/reproduction-CN.md)中各项消融所对照的 MuSiQue baseline：R@1/2/5/10 = 34.96 / 62.94 / 80.75 / 87.33，AE@10 70.7 | `--chunk-chars 2200 --jev-payload-style inline --concurrency 20`，jev-1.14；初始候选100、扩展2轮、末轮新候选上限20这三项是代码默认值 |
| EnterpriseRAG-Bench 表 | 切块器 `legacy-boundaries-v0`、`--chunk-chars 1000`、jev-1.14、并发10 |

复现 MuSiQue baseline 时，把 `JEV_MODEL` 设成 jev-1.14 版本的模型，并显式传入这些选项。并发只影响耗时，不影响分数。各项消融都是在这个 baseline 上只改一项，每项的命令见[复现指南](docs/reproduction-CN.md)。

```bash
uv run python scripts/run_sag2_benchmark.py --dataset musique \
  --chunk-chars 2200 --jev-payload-style inline --concurrency 20 \
  --output-dir output/sag2/musique-baseline
```

## 数据集

| 数据集参数 | 题数 | 原文段落／文档数 | 评测单位 |
|---|---:|---:|---|
| `musique` | 1,000 | 11,656 | 支持段落 |
| `2wikimultihopqa` | 1,000 | 6,119 | 支持段落 |
| `hotpotqa` | 1,000 | 9,811 | 支持段落 |
| `crud_1doc` | 800 | 86,834 | 支持段落 |
| `crud_2docs` | 797 | 86,834 | 支持段落 |
| `crud_3docs` | 797 | 86,834 | 支持段落 |
| `multidoc2dial` | 4,496 | 35,659 | 支持段落 |
| `conditionalqa` | 271 | 69,195 | 支持段落 |
| `mtrag_cloud` | 188 | 72,439 | 支持段落 |
| `naturalquestions` | 3,610 | 2,681,511 | 支持段落 |
| `limit_full` | 1,000 | 50,000 | 支持段落 |
| `limit_small` | 1,000 | 46 | 支持段落 |
| `limit_small_synonyms` | 1,000 | 46 | 支持段落 |
| EnterpriseRAG-Bench，独立入口 | 470道有标签问题 | 511,962 | 源文档 |

`--datasets paper` 选前三行，`--datasets all` 选前十行；三个 `limit_*` 数据集只有点名时才运行，EnterpriseRAG-Bench 使用下方独立入口。

**数据文件从哪里取。** 作者的 HuggingFace 主页：<https://huggingface.co/XiaoGuaiLi>。

- [`XiaoGuaiLi/RAG-dataset`](https://huggingface.co/datasets/XiaoGuaiLi/RAG-dataset)：七个数据集（`musique`、`2wikimultihopqa`、`hotpotqa`、`multidoc2dial`、`conditionalqa`、`mtrag_cloud`、`naturalquestions`）已转换好的 `<name>.json` 与 `<name>_corpus.json`，下载到 `dataset/` 即可直接使用。
- [`XiaoGuaiLi/ERrag-Corpus-growth`](https://huggingface.co/datasets/XiaoGuaiLi/ERrag-Corpus-growth)：EnterpriseRAG-Bench 的28档语料，每档一个 `corpus.parquet`，另有 `questions.jsonl`；用 `scripts/materialize_enterprise_tier.py` 把某一档展开成建索引脚本能读的目录。

三个论文数据集也可以用 `--download` 从 HippoRAG 2 的发布 `osunlp/HippoRAG_2` 下载，固定修订为 `5ec05b38deecc3318bb432c69865959c56058990`。CRUD 三个切分的 gold 标题是字面量 `news1`/`news2`/`news3`，与语料标题对不上，因此 recall 不算数；这几个数据集由 `scripts/run_crud_judge.py` 评分（`run_sag2_benchmark.py` 里的 `NO_RECALL_DATASETS`）。四个 DecisionRAG 数据集（`multidoc2dial`、`conditionalqa`、`mtrag_cloud`、`naturalquestions`）可用 `scripts/convert_decisionrag_datasets.py` 从源数据重新生成，CRUD 用 `scripts/convert_crud_dataset.py`，LIMIT 用 `scripts/convert_limit_dataset.py`。数据来源、下载与转换命令见[数据集说明](docs/datasets-CN.md)；文件格式与许可见 [dataset/README-CN.md](dataset/README-CN.md)。

### EnterpriseRAG-Bench

把官方数据集（[`onyx-dot-app/EnterpriseRAG-Bench`](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench)）下载到一个目录，其中包含 `documents/`、`questions.jsonl`、`download_manifest.json`。把这个目录传给 `--dataset-dir`，或者先 `export SAG_ENTERPRISE_DIR`，之后就不用再写这个选项；该变量只从 shell 环境读取，写在 `.env` 里不生效。

```bash
export SAG_ENTERPRISE_DIR=/path/to/EnterpriseRAG-Bench

# 构建全库索引；不请求模型
uv run python scripts/build_enterprise_index.py \
  --chunk-policy legacy-boundaries-v0 --chunk-chars 1000 \
  --index-path .cache/sag2/enterprise-legacy-c1000.sqlite \
  --output-dir output/enterprise/index-legacy-c1000

# 在该索引上评测470道有标签问题
uv run python scripts/run_enterprise.py \
  --index-summary output/enterprise/index-legacy-c1000/summary.json \
  --output-dir output/enterprise/evaluation-legacy-c1000 --concurrency 10
```

`--chunk-policy legacy-boundaries-v0`（`scripts/chunking_legacy.py`）在离目标长度最近的段落、句子或空白处切开，长度不超过目标的120%；上文企业数据集表用的就是这个切块方法。不传这些选项时，建索引脚本使用 `desktop-sentences-v1`、1,200字符，并写到 `.cache/sag2/enterprise.sqlite` 与 `output/enterprise/index`。`run_enterprise.py` 的默认值是 `--index-summary output/enterprise/index/summary.json` 与 `--output-dir output/enterprise/evaluation`，索引不在该处时两个都要传。它的检索参数写在脚本里（候选100、起点10、扩展2轮、扩展词20、inline 装法），没有命令行选项。`--concurrency` 取值1到20。

评测入口只读打开索引，输出 `progress.json`、`summary.json`、`questions.json`、逐题 `qst_*.json` 和 `requests/`。再次运行相同命令会复用已保存结果；模型、数据或配置变化时使用新输出目录。`run_enterprise.py` 从 env 文件读取 JEV 密钥、`JEV_BASE_URL` 和 `JEV_MODEL`，但 `JEV_CONTEXT_BUDGET`、`JEV_QUESTION_LIMIT`、`JEV_COST_FIELD` 只从 shell 环境读取，这三项要用 `export` 设置。28档语料规模实验、问答总分和论文口径的 BM25 基线见 [EnterpriseRAG-Bench 指南](docs/enterprise-CN.md)。

## 检索配置与参数

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--mode` | `sag2` | 可选 `sag2`、`agentic`、`local` |
| `--dataset` / `--datasets` | `all` | `all`（十个数据集，须单独使用）、`paper`（三个），或任意数据集名列表 |
| `--dataset-dir` | `dataset/` | 存放 `<name>_corpus.json` 与 `<name>.json` 的目录 |
| `--download` | 关 | 下载三个论文数据集缺少的文件；其余数据集不会被下载 |
| `--index-only` | 关 | 只准备并校验索引，不请求模型 |
| `--limit` / `--offset` | 全部 / `0` | 题目范围，语料保持完整 |
| `--concurrency` | `10` | 问题并发上限 |
| `--jev-concurrency` | `JEV_MAX_CONCURRENCY` 或 `10` | 所有问题合计的 Jev 在途请求上限 |
| `--index-workers` | `8` | 建库进程数，和问题并发分开 |
| `--candidate-k` | `100` | 每轮词法候选上限 |
| `--seed-k` | `10` | 每轮扩展起点上限 |
| `--expansions` / `--max-hops` | SAG2为`2`；Agentic为`1` | 初始检索后的追加轮数，可设0到4 |
| `--expansion-term-limit` | `20` | 每轮扩展词项上限 |
| `--top-k` / `--k-list` | `10` / `1 2 5 10` | 输出与评测截点 |
| `--chunk-chars` | `1200` | 切片目标长度，按UTF-16单位计数 |
| `--chunk-policy` | `desktop-sentences-v1` | 切块方法。`bge-tokens-v1` 改按 BGE 分词器的 token 数切，需要 `uv sync --extra bge`；两种切法各建一份索引 |
| `--bge-body-tokens` | `410` | 仅 `bge-tokens-v1`：每段正文的 token 上限 |
| `--bge-overlap-tokens` | `100` | 仅 `bge-tokens-v1`：段间重叠的 token 上限 |
| `--bge-content-tokens` | `510` | 仅 `bge-tokens-v1`：重叠加正文的 token 上限 |
| `--jev-base-url` / `--jev-model` | `JEV_BASE_URL` / `JEV_MODEL` | 覆盖 env 文件里的 JEV 接口地址与模型名 |
| `--jev-question-type` | `noul` | `noul` 取0到1的分数；`choice` 取 true 选项的概率 |
| `--timeout` | `300` | 单次模型请求的超时秒数 |
| `--cache-dir` | `.cache/sag2` | SQLite索引目录 |
| `--output-dir` | 自动时间目录 | 新运行保存位置 |
| `--resume` | 无 | 使用原配置继续已有运行 |
| `--env-file` | 仓库根目录的 `.env` | 配置文件位置；在 shell 里 `export SAG_ENV_FILE` 可改默认值 |

```bash
# 示例：追加一轮扩展，仍保留100个候选和10个起点
uv run python scripts/run_sag2_benchmark.py \
  --dataset musique --limit 10 --expansions 1 --candidate-k 100 --seed-k 10

uv run python scripts/run_sag2_benchmark.py --help
```

改变模型、切片或检索参数会改变实验条件。要比较论文分数，请同时核对模型版本、语料、题目、切片和指标单位。

### 消融与替换选项

下面每个选项只改流程中的一处。命令与结果见[复现指南](docs/reproduction-CN.md)。

| 参数 | 默认值 | 改的是什么 |
|---|---|---|
| `--tokenizer` | `current` | 整套切词方案替换，共八档，每档各建一份索引。`anserini` 需要可选依赖 `stem`；`regex_stop`、`regex_clean`、`spacy` 需要可选依赖 `ner` |
| `--jev-payload-style` | `stateful` | JEV 请求里候选的装法：`stateful` 把候选放进共享的 state，`inline` 把每个候选的正文写进各自的 instruction |
| `--jev-criterion` | `necessity` | 判分标准：`relevance` 只判主题相关；`no_entity_constraint` 保留必要性，去掉实体与关系约束 |
| `--jev-instruction-style` | `numbered` | stateful 装法下问题的写法：`natural` 用一句自然语言 |
| `--hop2-incoming-cap` | `20` | 第二轮扩展最多放进评分池的新候选数 |
| `--hop2-no-rescore-history` | 关 | 最后一轮评分只判新候选，之前的候选保留上一轮的分数 |
| `--hop2-no-score-context` | 关 | 最后一轮评分的证据段落不带暂定分数 |
| `--expansion-seed-query` | 关 | 不做选词：把前 `--seed-k` 个起点正文的全部去重词元直接当作扩展查询 |
| `--name-extractor` | `regex` | 扩展词里名称短语的抽法：`spacy` 用 spaCy NER（可选依赖 `ner`） |
| `--first-stage` | `bm25` | `dense` 时初始候选来自你自备的 embedding 服务与 Elasticsearch kNN |
| `--expansion-retrieval` | `bm25` | `dense` 时每个扩展词经同一 embedding 服务与 Elasticsearch 索引取候选 |
| `--scorer` | `jev` | 用 `embedding`、`qwen-chat` 或 `qwen-rank` 代替 JEV 评分；各自需要对应的服务 |
| `--agentic-search` | `sag2` | Agentic 工具背后的搜索引擎：`bm25` 或 `dense` 不经 JEV 直接返回结果 |

稠密检索选项和替代评分器需要本仓库不提供的服务：Elasticsearch 向量索引、embedding 服务或 chat 模型。所需字段与变量见 `.env.example` 和[配置说明](docs/configuration-CN.md)。

## 输出与恢复

以下输出路径相对于仓库根目录。默认结构：

```text
output/sag2/<时间>/
├── summary.json
└── <数据集>/
    ├── config.json
    ├── details.jsonl
    ├── metrics.json
    ├── search_results.json
    ├── bm25_results.json
    └── requests/          # Agentic / 本地Rerank模式
```

| 文件 | 内容与成功标志 |
|---|---|
| `summary.json` | 各数据集的最终汇总；仅建库时状态为 `indexed` |
| `config.json` | 模型、参数、数据和代码校验值 |
| `details.jsonl` | 每行一道已完成题目，含检索结果、召回和用量 |
| `metrics.json` | 该数据集完成后的整体指标、全部证据召回和用量 |
| `search_results.json` | 每题最终检索原文，供后续问答或分析读取 |
| `bm25_results.json` | 同题初始BM25检索结果，供对照分析 |
| `requests/` | Agentic和本地模式的请求、响应与恢复记录 |

```bash
# 使用原数据集、范围、模型与参数，继续未完成的运行
uv run python scripts/run_sag2_benchmark.py \
  --dataset musique --limit 10 --concurrency 10 \
  --resume output/sag2/musique-smoke
```

普通SAG2复用已完成题目；Agentic和本地模式还会复用相同请求的成功响应。普通SAG2不保存逐个Jev请求的恢复日志，题目中途失败后可能需要重新请求该题。不要将不同模型或参数的结果混入同一输出目录。`config.json` 记录数据与源码文件的校验值，其中任何一项不同时 `--resume` 拒绝续跑，所以代码改动后不能续跑原来的运行。

`metrics.json` 记录 Jev 用量：`requests`（成功完成的评分请求）、`judgments`（送进 Jev 的候选段落数）、`input_tokens`、`output_tokens` 以及两者之和 `total_tokens`，数据集跑完时打印其中的前四项。逐题用量在 `details.jsonl` 每一行的 `jev_usage` 里（`--mode local` 下字段名为 `reranker_usage`），其中 `batches` 保留每个请求的 token 数和模型名。`run_sag2_badcase.py` 把重跑时发出的请求与 token 合计写进 `sag2_badcase_summary.md` 的「JEV 用量」一节，失败题已判完的那几轮也计入。

### 逐题检索记录（可选）

`--langfuse-trace` 把每题的检索过程写进 [Langfuse](https://langfuse.com)。一条 trace 按跳拆成几类 span：`hop{j}·retrieve` 是这一跳用了哪些词、召回哪些候选，`hop{j}·judge` 是 JEV 判了哪些候选、各多少分、带着哪些证据段，`hop{j}·pool` 是这一跳的候选池名单，`gold{n}·situation` 是每条标准答案证据落在第几跳、排第几，以及它标题和正文上的词各自够不够得着。召回指标作为 trace 上的 score 记录。trace id 由数据集名、`--langfuse-run-tag` 和题目 id 算出，同一批次重跑是**更新同一条 trace**，不是新增。

```bash
# 先把 .env 里的 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST 填好
uv sync --extra langfuse
uv run --extra langfuse python scripts/run_sag2_benchmark.py --dataset musique --limit 10 \
  --langfuse-trace --langfuse-run-tag my-batch
```

不装 langfuse 或不设凭据时该选项是空操作，检索与评测不受影响；写 trace 只读已经算完的结果，不改变任何指标。

## 常用脚本

| 脚本 | 用途 |
|---|---|
| `scripts/run_sag2_benchmark.py` | 上表各数据集的建库、SAG2、Agentic与本地Rerank评测 |
| `scripts/build_enterprise_index.py` | Enterprise全库建库 |
| `scripts/run_enterprise.py` | Enterprise只读索引评测 |
| `scripts/materialize_enterprise_tier.py` | 把某一档的 `corpus.parquet` 展开成 Enterprise 建索引脚本能读的目录 |
| `scripts/enterprise_source_recall.py` | Enterprise 按文档来源分四类的文档级与片段级召回 |
| `scripts/run_paper_controls.py` | MuSiQue论文对照，包含模型调用 |
| `scripts/verify_paper_results.py` | 从逐题记录复核论文主实验、八组对照与企业检索结果 |
| `scripts/verify_agentic_results.py` | 重算保留的3,000条Agentic逐题记录 |
| `scripts/verify_rerank_results.py` | 重算保留的Rerank结果 |
| `scripts/search_local.py` | 使用本地Rerank查询自有JSON语料 |
| `scripts/run_sag2_badcase.py` | 重跑 Recall@10 没满的题（加 `--all-questions` 时重跑全部题），把漏掉的 gold 逐条归类，并写出 `details.jsonl` |
| `scripts/analyze_sag2_badcase.py` | 不重跑检索，从 Langfuse trace 还原每题的漏召回原因 |
| `scripts/sweep_sag2_expansion.py` | 离线扫描扩展词这一步：换公式、加名额、加召回深度 |
| `scripts/merge_runs.py` | 合并分段完成的运行，或以某次运行为底覆盖重跑的题 |
| `scripts/paired_difference.py` | 两次运行的同题差值与 bootstrap 95% 区间 |
| `scripts/metrics_by_hops.py` | 按题目跳数拆分 Recall@k |
| `scripts/jev_timing.py` | 耗时的实测值、换算参数与换算值；子命令 `musique`、`enterprise`、`formula` |
| `scripts/replay_local_timing.py` | 回放一次运行的本地检索步骤并计时，不请求模型 |

SAG2当前入口返回证据，不包含原SAG的答案生成和LLM Judge流程。原论文的上传、检索、问答和Judge命令完整保留在 [SAG 项目](https://github.com/Zleap-AI/SAG)。

`scripts/` 下每个脚本的输入、输出与必填参数见 [scripts/README-CN.md](scripts/README-CN.md)。

## Agentic SAG2

**可选扩展。** LLM保留原问题和检索历史，将SAG2作为工具调用，决定后续查询、停止和最终十段排序；不在索引阶段添加生成内容。

三个数据集各1,000题的保留结果如下。MuSiQue **R@5达到92.20%**，比单次SAG2提高11.53个百分点（按未四舍五入值计算）；R@10达到95.39%。2WikiMultiHopQA和HotpotQA的R@5分别为99.88%和99.30%。

<table>
  <thead>
    <tr><th rowspan="2">方法</th><th colspan="4">MuSiQue</th><th colspan="4">2WikiMultiHopQA</th><th colspan="4">HotpotQA</th></tr>
    <tr><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th></tr>
  </thead>
  <tbody>
    <tr><td>SAG2</td><td align="right">34.30</td><td align="right">62.18</td><td align="right">80.68</td><td align="right">86.62</td><td align="right">43.55</td><td align="right">85.50</td><td align="right">97.35</td><td align="right">97.43</td><td align="right">48.30</td><td align="right">93.60</td><td align="right">98.45</td><td align="right">99.00</td></tr>
    <tr><td><strong>Agentic SAG2</strong></td><td align="right"><strong>38.21</strong></td><td align="right"><strong>71.99</strong></td><td align="right"><strong>92.20</strong></td><td align="right"><strong>95.39</strong></td><td align="right"><strong>44.08</strong></td><td align="right"><strong>88.00</strong></td><td align="right"><strong>99.88</strong></td><td align="right"><strong>99.88</strong></td><td align="right"><strong>49.10</strong></td><td align="right"><strong>96.45</strong></td><td align="right"><strong>99.30</strong></td><td align="right"><strong>99.65</strong></td></tr>
  </tbody>
</table>

评测设置：`gpt-6.1-sol`、`high`，每次SAG2追加1轮扩展，每题最多3次工具调用，每次返回20段，最终选10段。

**分数的来源。** 保留的分数由 Codex CLI 把 SAG2 作为原生 MCP 工具调用得到；[`results/agentic/provenance.json`](results/agentic/provenance.json) 里记为 `"evaluation_harness": "Native MCP (Codex CLI)"`。本仓库的 `--mode agentic` 入口直接调用模型 API，不需要 Codex 账号或 CLI，但保留的分数不是经这个入口跑出来的。因此用这个入口运行得到的是一次新的运行，分数可能与表中不同。`scripts/verify_agentic_results.py` 可在不调用模型的情况下，用保留的逐题记录重算表中数值。

```dotenv
LLM_API_KEY=your_llm_key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-6.1-sol
LLM_API=responses
LLM_REASONING_EFFORT=high
```

```bash
uv run python scripts/run_sag2_benchmark.py --mode agentic \
  --dataset musique --limit 10 --expansions 1 --max-tool-calls 3 --return-k 20
```

支持 `--llm-model`、`--llm-base-url`、`--llm-api responses|chat`、`--llm-api-key-env`、`--reasoning-effort`；不传时取 `LLM_MODEL`、`LLM_BASE_URL`、`LLM_API`、`LLM_API_KEY`、`LLM_REASONING_EFFORT`。`--max-tool-calls` 默认6，`--return-k` 默认20。服务商须支持对应工具调用格式。完整配置、Token和费用见 [Agentic指南](docs/agentic-CN.md)及[保留结果](results/agentic/README.md)。

## 本地 Rerank

**可选扩展。** 用本机模型替代每轮Jev评分，保留BM25、词项扩展与最终评分排序。权重和数据准备完成后可以离线运行。

以下结果每个数据集1,000题。其中Rerank模型各行经托管的 rerank 接口评分，不是用本地权重跑的；两次扩展的Rerank各行在运行时还对最终前十名做了多样性重排，这一步的代码已删除，当前仓库无法精确复现这几行。

<table>
  <thead>
    <tr><th rowspan="2">方法</th><th colspan="4">MuSiQue</th><th colspan="4">2WikiMultiHopQA</th><th colspan="4">HotpotQA</th></tr>
    <tr><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th><th>R@1</th><th>R@2</th><th>R@5</th><th>R@10</th></tr>
  </thead>
  <tbody>
    <tr><td>BM25</td><td align="right">28.71</td><td align="right">37.50</td><td align="right">47.66</td><td align="right">54.50</td><td align="right">40.25</td><td align="right">58.18</td><td align="right">67.08</td><td align="right">71.58</td><td align="right">39.75</td><td align="right">58.05</td><td align="right">74.45</td><td align="right">86.95</td></tr>
    <tr><td>SAG2 + Jev（同批对照）</td><td align="right">34.24</td><td align="right">62.34</td><td align="right">80.59</td><td align="right">86.61</td><td align="right">43.55</td><td align="right">85.50</td><td align="right">97.35</td><td align="right">97.43</td><td align="right">48.30</td><td align="right">93.60</td><td align="right">98.45</td><td align="right">99.00</td></tr>
    <tr><td>SAG2 + Jina（两次扩展）</td><td align="right">31.03</td><td align="right">50.38</td><td align="right">65.61</td><td align="right">72.13</td><td align="right">43.10</td><td align="right">70.15</td><td align="right">80.80</td><td align="right">86.95</td><td align="right">46.75</td><td align="right">85.55</td><td align="right">94.35</td><td align="right">97.00</td></tr>
  </tbody>
</table>

<details>
<summary>MuSiQue：模型与流程消融</summary>

| MuSiQue 消融 | R@1 | R@2 | R@5 | R@10 | 全部证据@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 28.71 | 37.50 | 47.66 | 54.50 | 17.50 |
| BM25＋Qwen 单轮评分 | 31.66 | 45.44 | 60.17 | 66.88 | 32.50 |
| BM25＋Jina 单轮评分 | 35.01 | 52.18 | 63.04 | 67.43 | 34.70 |
| SAG2＋Qwen 两次扩展 | 22.64 | 34.75 | 55.55 | 71.61 | 44.60 |
| SAG2＋Qwen 0.6B 两次扩展 | 25.67 | 40.81 | 62.54 | 74.18 | 48.40 |
| SAG2＋Jina 两次扩展 | 31.03 | 50.38 | 65.61 | 72.13 | 43.80 |
| SAG2＋Jev 基线 | 34.24 | 62.34 | 80.59 | 86.61 | 69.00 |

单轮使用原问题与标准相关性提示词；两次扩展使用SAG2证据提示词和上下文。差值同时包含流程与提示词差异。`qwen3-rerank` 与Qwen 0.6B为不同型号。
</details>

```bash
# 有网络时准备依赖和固定修订权重
uv sync --frozen --group local
uv run --group local hf download Qwen/Qwen3-Reranker-0.6B \
  --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 --local-dir models/qwen3-reranker-0.6b

# 数据与权重齐备后，离线跑10题
uv run --offline --group local python scripts/run_sag2_benchmark.py \
  --mode local --reranker qwen --model-path models/qwen3-reranker-0.6b \
  --dataset musique --limit 10 --expansions 2 --concurrency 10
```

上面的 `hf download` 命令需要 `huggingface_hub`，它不是项目依赖，需单独安装（`uv pip install huggingface_hub`）。

支持Qwen Transformers、Jina Transformers和Apple Silicon的Jina MLX后端；`--backend http` 经你自备的 HTTP `/rerank` 服务评分（`RERANK_BASE_URL`）。Qwen权重为Apache-2.0；Jina为CC BY-NC 4.0，商业使用另需许可。自有语料、显存与批大小、完整消融见 [本地Rerank指南](docs/local-rerank-CN.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/datasets-CN.md](docs/datasets-CN.md) | 数据来源、下载与转换脚本 |
| [docs/reproduction-CN.md](docs/reproduction-CN.md) | 主实验与各项消融的复现命令；结果汇总脚本 |
| [docs/enterprise-CN.md](docs/enterprise-CN.md) | EnterpriseRAG-Bench：全库、28档、问答总分、论文口径 BM25 |
| [docs/configuration-CN.md](docs/configuration-CN.md) | `.env`、全部环境变量、改用其他评分服务 |
| [docs/agentic-CN.md](docs/agentic-CN.md) | Agentic SAG2 |
| [docs/local-rerank-CN.md](docs/local-rerank-CN.md) | 本地 Rerank |
| [scripts/README-CN.md](scripts/README-CN.md) | 全部脚本的索引 |
| [dataset/README-CN.md](dataset/README-CN.md) | 数据文件格式与许可 |
| [results/README.md](results/README.md) | 保留的结果记录及重算方法 |
| [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) | 开发环境与改动记录 |

## 代码与数据目录

```text
SAG-Benchmark/                  # 本仓库
├── README.md / README-CN.md    # 英文与中文说明
├── CHANGELOG.md / CONTRIBUTING.md / CODE_OF_CONDUCT.md / SECURITY.md
├── CITATION.cff / LICENSE / NOTICE
├── pyproject.toml / uv.lock / requirements.txt / .env.example
├── .github/                    # CI 配置、issue 与 pull request 模板
├── scripts/                    # 全部模块与入口脚本，索引见 scripts/README-CN.md
├── prompts/                    # SAG2 与 Agentic 提示词
├── tests/                      # pytest 测试
├── dataset/                    # 数据文件放在这里；只有 README 文件入库
├── datasets_enterprise_frozen/ # EnterpriseRAG-Bench 的分档划分与参考结果（入库）
├── docs/                       # datasets、reproduction、enterprise、configuration、agentic、local-rerank
├── assets/                     # logo 与图片
├── results/                    # 保留的论文 / Agentic / Rerank 结果记录（入库）
├── output/                     # 运行产物，运行时生成（gitignored）
└── .cache/sag2/                # SQLite 索引，运行时生成（gitignored）
```

本仓库只包含 SAG2。原 SAG 实现位于另一个 [SAG 项目](https://github.com/Zleap-AI/SAG)，它使用自己的环境、数据和输出路径。

## 复现说明与消融

各项消融的命令，以及结果保留但代码已不在仓库中的实验清单，见[复现指南](docs/reproduction-CN.md)。

### 原 SAG 论文读者

原SAG把文本组织成段落、事件和实体，通过共享实体关联证据，并结合SQL、稠密检索与LLM筛选。论文实现使用MySQL／Elasticsearch、BGE-Large-EN-v1.5和Qwen3.6-Flash。SAG2延续查询时扩展证据的思路，使用词法索引和JEV评分。

从 [SAG 项目](https://github.com/Zleap-AI/SAG) 开始，按安装、数据库初始化、上传、检索、问答、Judge、消融顺序运行。它保留原代码和原文档，使用BGE-Large-EN-v1.5与Qwen3.6-Flash等原配置；SAG2的Jev配置不能替代该配置。默认Docker容器名和存储凭据属于原项目，已有服务时先核对端口和卷。

### 索引与费用

| MuSiQue索引与费用 | 论文记录 |
|---|---:|
| 原文段落／索引单元 | 11,656 / 11,656 |
| 索引构建 | 2.36秒 |
| SQLite文件 | 25.87 MiB |
| 离线模型调用／费用 | 0 / USD 0 |
| 模型费用／100题 | USD 0.433769 |
| 模型费用／1,000题 | USD 4.326379 |

建库时间来自Apple M4 Pro、64GiB、8进程的三次中位数，包含分词、索引写入、统计和查询初始化，不含模块导入、语料加载及验证，未清系统文件缓存。费用是论文运行的接口响应里报告的金额，未包含机器与答案生成。详见[论文数据](results/paper/)。

<details>
<summary>MuSiQue完整对照实验（各1,000题）</summary>

| 方法 | R@1 | R@2 | R@5 | R@10 | AE@5 | AE@10 |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 | 28.71 | 37.50 | 47.66 | 54.50 | 12.20 | 17.50 |
| BM25+JEV (H=0) | 31.13 | 46.79 | 60.78 | 67.93 | 26.60 | 36.00 |
| SAG2 (Ours), H=1 | 34.35 | 61.44 | 77.89 | 83.36 | 54.60 | 63.10 |
| SAG2 (Ours), H=2 | 34.30 | 62.18 | 80.68 | 86.62 | 59.00 | 69.50 |
| BM25+JEV，预算匹配 | 30.64 | 46.58 | 61.57 | 69.82 | 29.10 | 39.60 |
| SAG2 (Ours)，去上下文 | 31.20 | 48.04 | 66.32 | 76.25 | 37.20 | 52.20 |
| 词项扩展，仅最终 JEV | 31.23 | 45.43 | 57.17 | 61.34 | 25.50 | 29.60 |
| RM3 | 21.79 | 28.50 | 39.69 | 47.83 | 9.80 | 15.70 |
| RM3+final JEV | 30.88 | 45.76 | 60.19 | 66.93 | 29.80 | 37.20 |
| GAR-BM25+final JEV | 30.91 | 48.61 | 64.63 | 73.11 | 34.70 | 46.10 |

H表示初始检索后的追加轮数，H0/H1/H2来自同次运行；预算匹配对照匹配段落判断数，未匹配tokens与费用。[对照数据](results/paper/controlled-study.json) · [统计分析](results/paper/controlled-analysis.json)
</details>

### 索引与实验设置

默认切块方法 `desktop-sentences-v1`（`scripts/chunking.py`）把文本切成完整句子，再把句子装进片段。目标长度 `--chunk-chars` 默认1,200个UTF-16单位，不是硬上限：句子不会被切开，所以比目标长的句子会单独成为一个超长片段。目标长度不小于160时，每个片段开头还会带上同一章节下前一片段末尾至多80个单位的完整句子。索引保存原文位置，不添加LLM批注。按默认目标长度，MuSiQue 的11,656段语料切成12,125个片段；`--chunk-chars 2200` 时为11,656个，每段一个。

索引签名包含语料校验值、索引格式版本、切块方法与目标长度，以及非默认的切词方案。配置相同时复用索引；其他配置各自在 `--cache-dir` 下建一个文件。改变切片会改变候选边界与分数。Enterprise 读取器拒绝格式版本与当前不一致的索引，需用 `scripts/build_enterprise_index.py` 重建。

### 离线核对

以下命令在仓库根目录执行。三个 `verify_*` 脚本不请求模型；它们要对照语料和题目文件检查保留的记录，所以需要 `dataset/` 下已有三个论文数据集（快速开始第3步）。

```bash
uv run python scripts/verify_paper_results.py
uv run python scripts/verify_agentic_results.py
uv run python scripts/verify_rerank_results.py
uv run pytest -q
uv run ruff check scripts tests
```

主论文核验需要固定 HippoRAG 2 修订 `5ec05b38deecc3318bb432c69865959c56058990` 的三个问题文件（`musique.json`、`2wikimultihopqa.json`、`hotpotqa.json`）。默认读取 `dataset/`；已有数据可用 `--dataset-dir /path/to/dataset` 指定。脚本使用 Python 标准库，离线复算已保存结果，并更新 `results/verification.json`。核验范围为保留的论文运行记录，当前算法的质量需另行运行 benchmark。

JEV 请求返回 HTTP 499 时会一直重试；500、超时等其他临时失败有重试次数上限。每个保留结果目录的内容见 [results/README.md](results/README.md)。
