# EnterpriseRAG-Bench：全部实验的复现方法

[English](enterprise.md) | **简体中文**

本页给出本仓库在 EnterpriseRAG-Bench 上全部实验的命令：全库检索召回、28 档语料阶梯、问答总分、论文 *BM25 Wins at Scale* 的 BM25 基线，以及在最小一档上换切词器的对照。所有命令都在仓库根目录下运行。

**目录**

1. [概述](#1-概述)
2. [准备数据](#2-准备数据)
3. [全库检索召回（baseline）](#3-全库检索召回baseline)
4. [28 档语料阶梯](#4-28-档语料阶梯)
5. [问答总分](#5-问答总分)
6. [复现论文的 BM25](#6-复现论文的-bm25)
7. [在最小一档上换切词器](#7-在最小一档上换切词器)
8. [用量与耗时](#8-用量与耗时)
9. [限制与注意](#9-限制与注意)

## 1. 概述

EnterpriseRAG-Bench 是一家虚构公司的内部文档语料，约 51 万篇（源文件 511,962 个），配 500 道题。其中 470 道题列出了支持答案的文档（`expected_doc_ids`，下文称「标准证据文档」）；其余 30 道（`high_level` 与 `info_not_found` 两类）没有标准证据文档。

- **评测的是什么。** 召回按文档计：一道题的标准证据文档中，出现在前 k 篇检索结果里的比例。只有 470 道有标注的题参与计分。
- **SAG2 怎么得到文档。** SAG2 建索引和检索的单位是片段。排好序的片段映射回所属文档，同一篇文档只保留名次最靠前的那个片段，取前 10 篇文档。
- **每次运行有两个排名。** `run_enterprise.py` 每次运行都报告 `sag2`（SAG2 的最终排名）和 `bm25`（同一索引上第 0 轮 BM25 的排名，此时还没有调用 JEV）。本页把后者称为「同轮 BM25」。
- **检索参数固定。** `run_enterprise.py` 没有调整检索参数的命令行选项，参数写在脚本里：初始候选 100 个、起点段落 10 个、扩展 2 轮、扩展词 20 个，JEV 请求用 `inline` 方式组织（每个候选的正文写进请求里它自己的那一问）。

本页用到的脚本：

| 脚本 | 作用 | 是否调用模型 |
|---|---|---|
| `scripts/build_enterprise_index.py` | 建索引并做校验 | 否 |
| `scripts/run_enterprise.py` | 在一个索引上检索并计算文档召回 | JEV |
| `scripts/prepare_enterprise_tiers.py` | 从上游语料写出每一档的文档清单 | 否 |
| `scripts/run_enterprise_tiers.py` | 依次对若干档建索引并评测 | JEV |
| `scripts/summarize_enterprise_tiers.py` | 把各档结果汇总成一个 CSV | 否 |
| `scripts/materialize_enterprise_tier.py` | 把某一档的 parquet 文件展开成目录 | 否 |
| `scripts/enterprise_paper_bm25.py` | 在某一档上跑论文的 BM25 | 否 |
| `scripts/enterprise_combined_judge.py` | reader 写答案，judge 判分 | reader 与 judge |
| `scripts/enterprise_source_recall.py` | 按标准证据文档的来源分组计算召回 | 否 |
| `scripts/jev_timing.py enterprise` | 耗时的实测值与换算值 | 否 |

JEV 的 key、服务地址和模型名从 env 文件或进程环境读，见 [configuration-CN.md](configuration-CN.md)。

## 2. 准备数据

有两条路径。路径 A 从上游发布的原始数据出发，全库实验只能走这条路径。路径 B 下载已经切好的某一档，是做分档实验最短的做法。

### 路径 A：上游原始数据

上游是 [`onyx-dot-app/EnterpriseRAG-Bench`](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench)（代码与发布文件在 <https://github.com/onyx-dot-app/EnterpriseRAG-Bench>）。本仓库的脚本要求语料是「每篇文档一个文本文件」，文件名为 `<dsid>__<slug>.txt`，这也是上游文档压缩包里的文件命名方式。本仓库没有把上游 parquet 文件转成这种目录的脚本。

本地目录按下面的结构放置：

```
/path/to/EnterpriseRAG-Bench/
├── documents/               每篇文档一个 <dsid>__<slug>.txt
├── questions.jsonl          500 道题
├── download_manifest.json   只有建全库索引时需要
└── scaffolds/               只有 28 档阶梯和论文 BM25 需要
```

各脚本需要其中哪几项：

| 脚本 | `documents/` | `questions.jsonl` | `download_manifest.json` | `scaffolds/` |
|---|:---:|:---:|:---:|:---:|
| `build_enterprise_index.py`（不带 `--documents-jsonl`） | 需要（可以有子目录） | 需要 | 需要 | 不需要 |
| `build_enterprise_index.py --documents-jsonl` | 需要 | 需要 | 不需要 | 文档清单里含两篇背景文档时需要 |
| `run_enterprise.py` | 需要（索引在查询时从这些文件读片段正文） | 需要 | 不需要 | 与所用索引相同 |
| `prepare_enterprise_tiers.py` | 需要（文件直接放在 `documents/` 下，不能有子目录） | 需要 | 不需要 | 需要 |
| `enterprise_paper_bm25.py` | 不需要 | 需要 | 不需要 | 需要 |
| `enterprise_combined_judge.py` | `--context document` 时需要 | 需要 | 不需要 | 与所用索引相同 |

`questions.jsonl` 就是上游仓库里的同名文件（commit `d36685e2…` 下 sha256 为 `f9524b91…`，记录在 `datasets_enterprise_frozen/benchmark_source.json`）。

`download_manifest.json` 是一个描述本次下载的小 JSON 文件。本仓库和它的脚本都不生成这个文件，需要在解压文档之后自己写。`build_enterprise_index.py` 只读其中两个字段：

```json
{"release": "<你下载的上游发布版本名>", "extraction": {"documents": 511962}}
```

`extraction.documents` 必须等于 `documents/` 下 `.txt` 文件的个数，否则建索引中止。`release` 会原样写进索引的 `config.json`。

`scaffolds/` 放两篇公司背景文档。它们属于最小一档，但不在 `documents/` 里。从上游仓库的指定 commit 取出并改名：

| 上游文件 | 放到 `scaffolds/` 下的文件名 | sha256 |
|---|---|---|
| `generated_data/company_overview.md` | `__scaffold_company_overview__company-overview.txt` | `a889c45be24c8075c605e83771e704a437ccf60b33d4841f1dec7185333168d2` |
| `generated_data/initiatives.md` | `__scaffold_initiatives__initiatives.txt` | `b65f6fdc8956accb7266cfc7c2b2f72897bcb0995843e40bdc38d09c43199625` |

`prepare_enterprise_tiers.py` 会核对这两个 sha256，不一致就中止。

企业数据集的每个脚本都用 `--dataset-dir` 接收这个目录。不传该选项时取环境变量 `SAG_ENTERPRISE_DIR` 的值：

```bash
export SAG_ENTERPRISE_DIR=/path/to/EnterpriseRAG-Bench
```

`SAG_ENTERPRISE_DIR` 只从进程环境读，写在 `.env` 里不生效。

### 路径 B：作者整理好的 28 档数据

[`XiaoGuaiLi/ERrag-Corpus-growth`](https://huggingface.co/datasets/XiaoGuaiLi/ERrag-Corpus-growth) 里每一档都有一份完整语料 `tiers/tier_XX_N<文档数>/corpus.parquet`，另有 `questions.jsonl`。下载某一档、展开、再建索引：

```bash
uv sync --extra parquet

hf download XiaoGuaiLi/ERrag-Corpus-growth --repo-type dataset \
  --include "tiers/tier_01_N1144/*" "questions.jsonl" \
  --local-dir /path/to/enterprise-tiers

uv run python scripts/materialize_enterprise_tier.py \
  --parquet /path/to/enterprise-tiers/tiers/tier_01_N1144/corpus.parquet \
  --questions /path/to/enterprise-tiers/questions.jsonl \
  --out-dir /path/to/enterprise-tier-1144

uv run python scripts/build_enterprise_index.py \
  --dataset-dir /path/to/enterprise-tier-1144 \
  --documents-jsonl /path/to/enterprise-tier-1144/documents.jsonl \
  --chunk-policy legacy-boundaries-v0 --chunk-chars 1000 \
  --index-path .cache/sag2/<run>/enterprise-tier-1144.sqlite \
  --output-dir output/enterprise/<run>/1144/index
```

`materialize_enterprise_tier.py` 在 `--out-dir` 下写出三样东西：`documents/<filename>`（每篇文档一个文本文件，包含两篇背景文档）、`documents.jsonl`（每篇文档一行，含 `dsid`、`path`、`sha256`，顺序与 parquet 相同）、`questions.jsonl` 的副本。脚本先检查全部行，全部通过后才写文件。检查的内容：`text` 的 sha256 等于 `sha256` 列；`filename` 是单个文件名，并且以 `<dsid>__` 开头；`dsid` 与 `filename` 都不重复；`position` 逐行递增。

之后的每一步都把这个展开后的目录作为该档的 `--dataset-dir`。

**已验证的范围。** 第 1 档（1,144 篇）按上面的命令建索引，得到 1,143 篇入库文档（有一篇与另一篇完全相同，被跳过）、7,633 个片段，与分档实验参考结果所用的索引逐片段相同。其余 27 档格式相同，但没有逐档验证。

## 3. 全库检索召回（baseline）

baseline 用旧切块器、目标 1,000 字符、JEV 模型 1.14 版、并发 10。代码里 `JEV_MODEL` 的默认值是 `typesafe/jev-1.13`，所以要在 env 文件或 shell 里把 `JEV_MODEL` 设成你的判分服务上 1.14 版的模型名。

**第 1 步：建索引。** 不调用任何模型。

```bash
uv run python scripts/build_enterprise_index.py \
  --dataset-dir /path/to/EnterpriseRAG-Bench \
  --chunk-policy legacy-boundaries-v0 --chunk-chars 1000 \
  --index-path .cache/sag2/enterprise-<run>.sqlite \
  --output-dir output/enterprise/<run>/index
```

`--index-workers`（默认 8）是建索引的进程数。脚本写出 `config.json`、`documents.jsonl`（每个源文件在索引里的文档编号）、`progress.json`，构建和校验都通过后写出 `summary.json`。校验内容：SQLite 与 FTS5 的完整性；每道题的每篇标准证据文档都在索引里；每个被跳过的文件都与某篇已入库文档完全相同（标题相同、字节相同）。参考构建把 511,962 个源文件中的 510,650 篇入库，共 2,615,744 个片段，用 6 个进程约 650 秒，索引文件约 2 GB。

**第 2 步：评测 470 道有标注的题。**

```bash
uv run python scripts/run_enterprise.py \
  --dataset-dir /path/to/EnterpriseRAG-Bench \
  --index-summary output/enterprise/<run>/index/summary.json \
  --output-dir output/enterprise/<run>/evaluation \
  --concurrency 10
```

`--concurrency` 是同时进行的题数（1 到 20，默认 10）。`--limit N` 只评测前 N 道题。不传 `--index-summary` 和 `--output-dir` 时，脚本用 `output/enterprise/index/summary.json` 和 `output/enterprise/evaluation`。

**第 3 步：看结果。** `--output-dir` 下的文件：

| 文件 | 内容 |
|---|---|
| `summary.json` | 总体与按问题类型的召回（`by_category`）、JEV 用量（`jev`）、服务上报的费用、HTTP 状态码计数 |
| `metrics_by_category.csv` | 每个问题类型一行，另有一行 `overall`；列为 `sag2_Recall@1/2/5/10` 与 `bm25_Recall@1/2/5/10` |
| `qst_<题号>.json` | 每题一个文件：两个文档排名、每一轮检索的过程记录、JEV 用量、`elapsed_ms` |
| `qst_<题号>.error.json` | 某题失败时写出；该题之后成功时删除 |
| `requests/<题号>/round_<n>/` | 请求体、响应，以及每次 HTTP 尝试的一条计时记录 |
| `config.json`、`questions.json`、`not_applicable.json`、`runtime.json`、`progress.json` | 运行设置、题目副本、30 道无标注的题、进程信息、进度 |

再次运行同一条命令时，已完成的题和已保存的响应会直接沿用，只补跑缺的部分。

**参考数值**（文档召回，%，470 题）：

| | R@5 | R@10 |
|---|---:|---:|
| SAG2 | 77.16 | 81.12 |
| 同轮 BM25 | 59.66 | 67.50 |

按问题类型的 R@10：

| 问题类型（`question_type`） | 题数 | SAG2 | 同轮 BM25 |
|---|---:|---:|---:|
| 基础检索（`basic`） | 175 | 89.71 | 76.00 |
| 语义检索（`semantic`） | 125 | 56.80 | 38.40 |
| 文档内推理（`intra_document_reasoning`） | 40 | 100.00 | 97.50 |
| 项目关联（`project_related`） | 40 | 79.14 | 58.52 |
| 限定条件（`constrained`） | 30 | 96.67 | 90.00 |
| 信息冲突（`conflicting_info`） | 20 | 90.00 | 87.50 |
| 完整性（`completeness`） | 20 | 73.10 | 56.64 |
| 其他（`miscellaneous`） | 20 | 100.00 | 90.00 |
| **总体** | 470 | 81.12 | 67.50 |

参考运行共 1,427 次 JEV 请求、157,692 次判断、70,366,833 个输入 token。

### 切块器与切块大小的对照

`build_enterprise_index.py` 有两个选项控制切块。每种设置各建一个索引，各用各的 `--index-path` 和 `--output-dir`，再用第 2 步的命令分别评测。

| `--chunk-policy` | 源文件 | 切法 |
|---|---|---|
| `legacy-boundaries-v0`（旧切块器） | `scripts/chunking_legacy.py` | 在离目标长度最近的边界处切开，依次尝试段落分隔、句末标点、空白。边界只在目标长度的 80% 到 120% 之间才被接受，所以没有片段超过目标的 120%。 |
| `desktop-sentences-v1`（默认） | `scripts/chunking.py` | 先把正文切成完整的句子，再把句子装进片段。目标长度按 UTF-16 码元计，只是软上限：句子不会被切开，所以比目标长的句子自成一个超长片段。目标不小于 160 时，片段开头还会带上同一标题下前一个片段末尾至多 80 个码元的句子。 |

`--chunk-chars` 是目标长度（默认 1,200）。该选项还接受第三种切法 `bge-tokens-v1`，企业数据集的实验没有用它。

以默认切块器、2,200 字符为例：

```bash
uv run python scripts/build_enterprise_index.py \
  --dataset-dir /path/to/EnterpriseRAG-Bench \
  --chunk-policy desktop-sentences-v1 --chunk-chars 2200 \
  --index-path .cache/sag2/enterprise-<run>.sqlite \
  --output-dir output/enterprise/<run>/index
```

参考数值（470 题，JEV 1.14，文档召回为 %）：

| 切块器 | `--chunk-chars` | 每题 JEV 请求数 | JEV 输入 token（百万） | SAG2 R@5 | SAG2 R@10 | 同轮 BM25 R@5 |
|---|---:|---:|---:|---:|---:|---:|
| `desktop-sentences-v1` | 1,000 | 3.87 | 79.51 | 75.36 | 78.62 | 59.33 |
| `desktop-sentences-v1` | 1,100 | 4.24 | 84.21 | 75.80 | 79.07 | 60.69 |
| `desktop-sentences-v1` | 1,200 | 4.54 | 88.76 | 76.65 | 79.60 | 60.87 |
| `desktop-sentences-v1` | 2,200 | 6.00 | 128.56 | 78.25 | 80.87 | 63.20 |
| `legacy-boundaries-v0`（baseline） | 1,000 | 3.04 | 70.37 | 77.16 | 81.12 | 59.66 |

两个切块器选边界的方式不同，所以最后一行不能接在前四行的切块大小序列后面比较。

## 4. 28 档语料阶梯

阶梯实验固定 500 道题，把语料从 1,144 篇逐档扩大到 511,959 篇。分档方式来自论文 *BM25 Wins at Scale* 的配套仓库，定义分档的文件在 `datasets_enterprise_frozen/`。最小一档已经包含全部有标注题的全部标准证据文档，所以每一档都能回答 470 道有标注的题。第 N 档 = 第 1 档的 1,144 篇 + 按固定顺序加入的前 N − 1,144 篇。

28 档的文档数（也是命令里传的档位值）：

| 档 | 文档数 | 档 | 文档数 | 档 | 文档数 | 档 | 文档数 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,144 | 8 | 5,568 | 15 | 27,097 | 22 | 131,876 |
| 2 | 1,434 | 9 | 6,980 | 16 | 33,970 | 23 | 165,327 |
| 3 | 1,798 | 10 | 8,750 | 17 | 42,587 | 24 | 207,263 |
| 4 | 2,254 | 11 | 10,970 | 18 | 53,389 | 25 | 259,837 |
| 5 | 2,826 | 12 | 13,753 | 19 | 66,932 | 26 | 325,746 |
| 6 | 3,543 | 13 | 17,241 | 20 | 83,909 | 27 | 408,373 |
| 7 | 4,441 | 14 | 21,614 | 21 | 105,193 | 28 | 511,959 |

有问答总分参考值的是九档：第 1、4、9、14、17、19、22、25、28 档（1,144、2,254、6,980、21,614、42,587、66,932、131,876、259,837、511,959 篇）。论文报告了 BM25 结果的也是这九档。

### 路径 A：从上游语料出发的三步

**第 1 步：写出每一档的文档清单。**

```bash
uv run python scripts/prepare_enterprise_tiers.py --dataset-dir /path/to/EnterpriseRAG-Bench
```

每一档写出 `output/enterprise/tiers/<N>/documents.jsonl`（有序，每篇文档一行，含 `dsid`、`path`、`sha256`）和 `tier.json`。`--tier N`（可重复）只写指定的档；已有清单的档会跳过。写之前脚本会检查：

- `datasets_enterprise_frozen/` 下 `tier_sizes.json`、`bedrock_dsids.txt`、`ocean_order.txt.gz` 的 sha256；
- 基础集合有 1,144 个已排序、不重复的 id，其中包含两篇背景文档；其余 510,815 个 id 不重复，且与基础集合没有交集；共 28 档；
- 每一档按顺序的 id 列表的哈希、排序后 id 列表的哈希，都等于 `reference_checks.json` 里的值；
- 每个 id 都能找到唯一一个本地文件。有四个 id 各对应两个本地文件，用哪一个写在脚本的常量 `LADDER_FILE` 里；
- 两篇背景文档在 `scaffolds/` 下，sha256 与固定值相同（见[第 2 节的路径 A](#路径-a上游原始数据)）；
- 共 500 道题，其中 470 道有标注，涉及 722 篇不同的标准证据文档，且每一档都包含它们。

脚本对每个语料文件只算一次 sha256，结果缓存在 `output/enterprise/tiers/local_content_hashes.json`。

**第 2 步：建索引并评测。**

```bash
uv run python scripts/run_enterprise_tiers.py \
  --dataset-dir /path/to/EnterpriseRAG-Bench \
  --only 1144 --only 2254 --only 6980 --only 21614 --only 42587 \
  --only 66932 --only 131876 --only 259837 --only 511959 \
  --chunk-policy legacy-boundaries-v0 --chunk-chars 1000 \
  --with-unlabeled --concurrency 10 \
  --output-root output/enterprise/<run> \
  --index-cache-dir .cache/sag2/<run>
```

对每一档，这个脚本先运行 `build_enterprise_index.py --documents-jsonl …`，再运行 `run_enterprise.py --tier <N>`，各是一个独立进程，所以某一档失败不会让其余各档停下。

| 选项 | 含义 | 默认 |
|---|---|---|
| `--only N` | 只跑这一档；要跑多档就重复写 | 全部 28 档 |
| `--chunk-policy`、`--chunk-chars`、`--tokenizer` | 传给 `build_enterprise_index.py` | 建索引脚本自己的默认值（`desktop-sentences-v1`、1,200、`current`） |
| `--with-unlabeled` | 某一档有标注题评测完之后，再对 30 道无标注题做检索，结果写到 `<N>/evaluation_unlabeled`。算问答总分需要它。有标注题评测失败的档跳过这一步。 | 关 |
| `--output-root` | `<N>/index`、`<N>/evaluation`、`<N>/evaluation_unlabeled` 写到哪里 | `output/enterprise/tiers` |
| `--index-cache-dir` | 各档索引文件 `enterprise-tier-<N>.sqlite` 所在目录 | `.cache/sag2` |
| `--concurrency` | 传给 `run_enterprise.py` | 10 |
| `--env-file` | 传给 `run_enterprise.py` | 仓库根目录的 `.env` |
| `--skip-build` | 只评测；各档索引必须已经存在 | 关 |
| `--skip-eval` | 只建索引 | 关 |

需要知道的三件事：

- 无论 `--output-root` 是什么，脚本都从 `output/enterprise/tiers/<N>/documents.jsonl` 读文档清单。没有清单的档会被跳过。
- 无论 `--output-root` 是什么，脚本都把进度追加到 `output/enterprise/tiers/driver.log`，每一步的状态各追加一行到 `output/enterprise/tiers/status.jsonl`。每次评测的输出写到 `<output-root>/<N>/evaluation.log`。
- 索引文件名只取决于档位大小。要让不同切块器或不同切词器的索引同时保留，每种设置各用一个 `--index-cache-dir` 和 `--output-root`。在已有索引文件上用另一种设置建索引，会把那个文件原地重建。

**第 3 步：汇总结果。**

```bash
uv run python scripts/summarize_enterprise_tiers.py \
  --tiers-dir output/enterprise/<run> \
  --output output/enterprise/<run>/scaling_summary.csv
```

评测已完成的每一档写一行（各列见[第 8 节](#8-用量与耗时)），列出缺结果的档，并打印语料每翻一倍各项数值的变化量（对档位大小的 log2 做最小二乘得到的斜率）。`--status-file`（默认 `output/enterprise/tiers/status.jsonl`）是读各档评测墙钟时间的来源。要把一次已完成的全库运行当作某一档的那一行，传 `--anchor-tier N --anchor-index-summary <summary.json> --anchor-evaluation-dir <目录>`。

### 路径 B：下载好的某一档

按[第 2 节的路径 B](#路径-b作者整理好的-28-档数据) 下载、展开、建索引，然后直接评测：

```bash
# 470 道有标注的题
uv run python scripts/run_enterprise.py \
  --dataset-dir /path/to/enterprise-tier-1144 --tier 1144 \
  --index-summary output/enterprise/<run>/1144/index/summary.json \
  --output-dir output/enterprise/<run>/1144/evaluation

# 30 道无标注的题，只有算问答总分时需要
uv run python scripts/run_enterprise.py \
  --dataset-dir /path/to/enterprise-tier-1144 --tier 1144 --unlabeled \
  --index-summary output/enterprise/<run>/1144/index/summary.json \
  --output-dir output/enterprise/<run>/1144/evaluation_unlabeled
```

`--tier N` 告诉 `run_enterprise.py` 这个索引是 N 篇文档的那一档。脚本会检查索引的 `indexed_documents` 加 `duplicate_full_documents_skipped` 等于 N。不传 `--index-summary` 和 `--output-dir` 时，`--tier N` 把它们设为 `output/enterprise/tiers/<N>/index/summary.json` 和 `output/enterprise/tiers/<N>/evaluation`（带 `--unlabeled` 时为 `evaluation_unlabeled`）。

`run_enterprise_tiers.py` 和 `prepare_enterprise_tiers.py` 处理的是路径 A 的目录。走路径 B 时，对下载的每一档各运行一遍上面的命令。

## 5. 问答总分

问答总分的算法是：取已保存的检索结果，先由 reader 模型读检索到的文本写出答案，再由 judge 模型用 EnterpriseRAG-Bench 官方提示词判分，做法与论文 *BM25 Wins at Scale* 相同。两步都由 `scripts/enterprise_combined_judge.py` 完成。每道题：

- `aligned`：judge 是否认为答案与标准答案一致（一次调用）；
- `completeness_pct`：该题 `answer_facts` 中被 judge 认定出现在答案里的比例（每条事实一次调用）；
- `combined`：`aligned` 为真时取 `completeness_pct`，否则为 0。**问答总分**是 500 道题 `combined` 的平均；
- `doc_recall_pct`：检索到的文档中属于标准证据文档的篇数，除以标准证据文档总数。不调用模型。

### 事先要有什么

- 该档全部 500 道题的检索结果：470 道有标注的题在 `<档>/evaluation`，30 道无标注的题在 `<档>/evaluation_unlabeled`。后一个目录由 `run_enterprise_tiers.py --with-unlabeled` 或 `run_enterprise.py --unlabeled` 产生。论文 BM25 一侧只有一个目录 `evaluation_paper_bm25`，其中已含全部 500 道题（见[第 6 节](#6-复现论文的-bm25)）。
- 该档的 `documents.jsonl`（`--context document` 时需要）。
- 五个变量，写在 env 文件里或在进程环境里设置都可以。`enterprise_combined_judge.py` 把 `--env-file` 指向的文件加载进进程环境，已经设置的变量不会被文件覆盖，所以 shell 里的值优先于文件。五项缺任何一项脚本都会中止：

| 变量 | 含义 |
|---|---|
| `ANSWER_LLM_BASE_URL` | reader 的地址，OpenAI 风格，写到 `/v1` 为止；脚本会在后面加 `/chat/completions` |
| `ANSWER_LLM_API_KEY` | reader 的 key |
| `ANSWER_LLM_MODEL` | reader 的模型名 |
| `JUDGE_LLM_BASE_URL` | judge 的地址，写法相同 |
| `JUDGE_LLM_API_KEY` | judge 的 key |

judge 的模型名由 `--judge-model` 给，不读 `JUDGE_LLM_MODEL`。其余 `ANSWER_LLM_*`、`JUDGE_LLM_*` 变量这个脚本不用。调用 reader 时 temperature 为 0、`max_tokens` 为 8192、`seed` 为 42，并带 `chat_template_kwargs: {"enable_thinking": false}`；调用 judge 时 temperature 为 0、`max_tokens` 为 1024。

### 选项

| 选项 | 含义 | 默认 |
|---|---|---|
| `--tier N` | 档位大小。必填。 | — |
| `--method` | 对哪个已保存的排名判分：`sag2`（SAG2 最终排名）、`bm25`（同轮 BM25）、`paper_bm25`（`enterprise_paper_bm25.py` 的输出）。必填。 | — |
| `--top-k` | 取前几个检索结果给 reader | 5 |
| `--context` | `document`：前 k 篇文档的全文；`chunk`：只给检索到的片段。`paper_bm25` 必须用 `chunk`。 | `document` |
| `--doc-char-budget` | `--context document` 时，每篇文档最多保留这么多字符，以检索到的片段为中心截取 | 不限 |
| `--judge-model` | 发给 `JUDGE_LLM_BASE_URL` 的模型名 | `deepseek-v4-flash`，即论文判分脚本的默认值 |
| `--reader-concurrency`、`--judge-concurrency` | 同时在途的请求数 | 8、32 |
| `--dataset-dir` | 含 `questions.jsonl` 与 `documents/` 的目录 | `$SAG_ENTERPRISE_DIR` |
| `--manifest-dir` | 该档 `documents.jsonl` 所在目录 | `output/enterprise/tiers/<N>` |
| `--retrieval-dir` | `evaluation/`、`evaluation_unlabeled/` 或 `evaluation_paper_bm25/` 所在目录 | `output/enterprise/tiers/<N>` |
| `--output-dir` | 结果写到哪里 | `output/enterprise/tiers/<N>/combined/<method>_<后缀>` |
| `--limit N` | 只对前 N 道已保存的题判分 | 全部 |
| `--env-file` | env 文件 | 仓库根目录的 `.env` |

默认输出目录的后缀：`--context document` 时是 `doc<k>`，带 `--doc-char-budget` 时是 `doc<k>_cap<字符数>`，`--context chunk` 时是 `k<k>`。默认输出位置不随 `--retrieval-dir` 变化，所以当该档不是评测到 `output/enterprise/tiers` 下时，要显式传 `--output-dir`。

### SAG2 一侧

参考设置把前 5 篇文档给 reader，每篇以检索到的片段为中心截到 5,100 字符：

```bash
uv run python scripts/enterprise_combined_judge.py \
  --tier 1144 --method sag2 --top-k 5 \
  --context document --doc-char-budget 5100 \
  --judge-model <judge-model> \
  --dataset-dir /path/to/EnterpriseRAG-Bench \
  --retrieval-dir output/enterprise/<run>/1144 \
  --output-dir output/enterprise/<run>/1144/combined/sag2_doc5_cap5100
```

走路径 B 时，`--dataset-dir` 和 `--manifest-dir` 都传展开后的那个目录。

### 论文 BM25 一侧

先用 `enterprise_paper_bm25.py` 产生检索结果（[第 6 节](#6-复现论文的-bm25)），再对它的前 5 个片段判分：

```bash
uv run python scripts/enterprise_combined_judge.py \
  --tier 1144 --method paper_bm25 --top-k 5 --context chunk \
  --judge-model <judge-model> \
  --dataset-dir /path/to/EnterpriseRAG-Bench
```

### 输出

每道判完的题写成输出目录下的 `qst_<题号>.json`（答案、`aligned`、逐条事实的结果、`completeness_pct`、`combined`、`doc_recall_pct`、给 reader 的字符数）。`summary.json` 含 `overall` 与 `by_question_type`，各有 `n`、`combined`、`correctness`（`aligned` 为真的题所占百分比）、`completeness`、`doc_recall`，另有本次运行中 reader 与 judge 的调用次数和 token 数。再次运行同一条命令时，只对没有结果文件的题判分；reader 或 judge 调用失败的题会打印 `FAIL`，下次运行时重试。

### 参考数值

九档，500 题，数值为 %。SAG2 的检索用旧切块器、1,000 字符，判分设置如上。两个「我们的」列用同一个 reader（本地部署的 Qwen3.6-27B），judge 都是 `gpt-5.4`。

| 文档数 | SAG2 索引的片段数 | SAG2 问答总分 | SAG2 答对率 | SAG2 事实覆盖 | SAG2 文档召回@5 | 我们的 BM25 问答总分 | 论文 BM25 问答总分† | BM25 文档召回@5（我们的 = 论文†） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,144 | 7,633 | 77.302 | 91.2 | 81.808 | 97.54 | 74.44 | 74.70 | 90.264 |
| 2,254 | 13,317 | 77.896 | 91.2 | 81.985 | 97.27 | 70.98 | 71.43 | 87.054 |
| 6,980 | 37,379 | 74.736 | 88.4 | 79.061 | 96.03 | 68.03 | 70.10 | 84.596 |
| 21,614 | 112,180 | 74.288 | 86.8 | 79.362 | 92.85 | 62.87 | 64.89 | 79.849 |
| 42,587 | 219,011 | 72.178 | 84.2 | 77.237 | 89.59 | 60.53 | 61.16 | 76.092 |
| 66,932 | 343,145 | 71.182 | 83.6 | 76.365 | 88.33 | 59.43 | 59.45 | 74.000 |
| 131,876 | 674,870 | 68.288 | 79.4 | 73.745 | 85.24 | 55.27 | 55.24 | 70.520 |
| 259,837 | 1,328,825 | 65.626 | 76.0 | 72.618 | 81.54 | 52.14 | 53.03 | 66.003 |
| 511,959 | 2,615,744 | 62.528 | 74.0 | 69.389 | 77.16 | 50.17 | 50.46 | 62.395 |
| **九档均值** | — | 71.558 | — | — | — | — | 62.275 | — |

† 引自论文 *BM25 Wins at Scale* 的结果文件，位于 `datasets_enterprise_frozen/paper_results/`（`canonical_matrix.csv` 中 `bm25,BM25` 各行）。「我们的 BM25」是用 `enterprise_paper_bm25.py` 重跑该论文的 BM25、再用 `enterprise_combined_judge.py` 判分得到的；它的文档召回在九档上都与论文的值相同。

reader 与 judge 的输出不能逐字重现。对 42,587 篇这一档的同一批 BM25 答案再判一次得到 61.190，第一次是 60.527。

### 喂给 reader 的文本量对照

1,144 档，500 题。改 `--doc-char-budget` 即可（不传就是全文）：

| 喂给 reader 的内容 | 命令选项 | 问答总分 | 答对率 | 事实覆盖 | 每题 reader 输入 token |
|---|---|---:|---:|---:|---:|
| SAG2 前 5 篇，每篇 4,500 字符 | `--method sag2 --context document --doc-char-budget 4500` | 78.348 | 92.6 | 81.469 | 5,165 |
| SAG2 前 5 篇，每篇 5,100 字符（参考设置） | `--method sag2 --context document --doc-char-budget 5100` | 77.520 | 92.8 | 81.332 | 5,696 |
| SAG2 前 5 篇，每篇 6,000 字符 | `--method sag2 --context document --doc-char-budget 6000` | 79.810 | 93.4 | 83.190 | 6,403 |
| SAG2 前 5 篇全文 | `--method sag2 --context document` | 82.142 | 94.8 | 84.672 | 9,678 |
| 论文 BM25 前 5 个片段 | `--method paper_bm25 --context chunk` | 74.438 | 86.2 | 78.447 | 5,600 |

预算为 5,100 字符时，每题 reader 输入（5,696 token）与论文五个片段的输入（5,600 token）接近。本表 5,100 字符这一行与九档表里 1,144 那一行是两次独立的判分运行。

## 6. 复现论文的 BM25

`scripts/enterprise_paper_bm25.py` 在某一档上重跑 *BM25 Wins at Scale* 的 BM25 基线，文本、切块、切词、打分都按论文的做法：

- 文本：论文的 `enterprise_corpus_meta.parquet` 的 `text` 列，两篇背景文档从 `<dataset-dir>/scaffolds/` 读，文档顺序是该档的顺序；
- 切块：每片 1,200 个 `o200k_base` token，重叠 100 个 token，不跨文档。片段总数必须等于论文给该档的 `reference_N_chunks`（在 `datasets_enterprise_frozen/reference_checks.json` 里），否则脚本中止；
- 检索：对全部片段用 `rank_bm25.BM25Okapi`，切词为小写 `[a-z0-9]+` 再去掉论文的 28 词停用表，取前 k 个片段，不按文档去重。

```bash
uv sync --extra paper-bm25

uv run python scripts/enterprise_paper_bm25.py \
  --tier 1144 \
  --corpus-meta /path/to/enterprise_corpus_meta.parquet \
  --dataset-dir /path/to/EnterpriseRAG-Bench
```

| 选项 | 含义 | 默认 |
|---|---|---|
| `--tier N` | 档位大小。必填。 | — |
| `--corpus-meta` | 论文的语料 parquet。必填。 | — |
| `--top-k` | 每题保留的片段数 | 5 |
| `--dataset-dir` | 含 `questions.jsonl` 与 `scaffolds/` 的目录 | `$SAG_ENTERPRISE_DIR` |
| `--output-dir` | 结果写到哪里 | `output/enterprise/tiers/<N>/evaluation_paper_bm25` |

**`--corpus-meta` 从哪里取。** `datasets_enterprise_frozen/benchmark_source.json` 里有记录：HuggingFace 仓库 `Bstwpy/rag-scaling-rebuttal-artifacts`、修订号 `e565526a73f1195e59a4055599f3a9fbe50eb67d` 下的文件 `reconstruction_seed/enterprise_corpus_meta.parquet`，sha256 为 `41d8191e44616227a9be173a6e4a09340b873a07a8f03e3f283ecbde85547cd6`。脚本会计算该文件的 sha256，不一致就中止。这个仓库不接受匿名访问，需要向论文作者取得访问权限；本仓库不再分发该文件。

走路径 B 时，两篇背景文档在 `documents/` 里而不在 `scaffolds/` 里，复制过去即可（字节与上游固定版本相同）：

```bash
mkdir -p /path/to/enterprise-tier-1144/scaffolds
cp /path/to/enterprise-tier-1144/documents/__scaffold_* /path/to/enterprise-tier-1144/scaffolds/
```

脚本为每道题（共 500 道）写一个 `qst_<题号>.json`，内含前 k 个片段；`summary.json` 含 `doc_recall`（470 道有标注题的平均）、`doc_recall_by_type`、片段数、建索引用时和平均单题检索用时。`uv sync --extra paper-bm25` 只安装命令里列出的 extra；还需要别的就写在同一条命令里，例如 `uv sync --extra paper-bm25 --extra parquet`。

## 7. 在最小一档上换切词器

这个实验把语料固定为第 1 档（1,144 篇），只换切词器。切词器在建索引和查询两侧都起作用：建索引时用 `--tokenizer` 选定，`run_enterprise.py` 从索引里读出同一个切词器用于查询。

| `--tokenizer` | 做法 | 需要的 extra |
|---|---|---|
| `current`（默认） | 先做 NFKC 归一化并转小写，再用 jieba 分词；含 `.`、`_`、`-` 的词另外按这些字符拆开；词内属于词典词的 2 字、3 字子串也加入；最后去掉自带的停用词表 | 无 |
| `regex` | 小写后取 `[a-z0-9]+`。不去停用词。 | 无 |
| `regex_stop` | 在 `regex` 之后去掉 spaCy `en_core_web_sm` 的 326 词停用表 | `ner` 与 spaCy 模型 |
| `regex_clean` | 先去掉代码样式的内容（围栏代码块、行内代码、URL、长十六进制串和类似 base64 的串），再按 `regex_stop` 处理 | `ner` 与 spaCy 模型 |
| `paper_stop` | 在 `regex` 之后去掉论文 BM25 的 28 词停用表（与 `enterprise_paper_bm25.py` 的切词相同） | 无 |
| `anserini` | 先去掉所有格 `'s`，取 `regex` 的词，去掉 Lucene 英文的 33 词停用表，再做 Snowball English（Porter2）词干化 | `stem` |
| `spacy` | spaCy 的分词器，转小写。不去停用词。 | `ner` 与 spaCy 模型 |
| `jieba_official` | 原样设置的 jieba。不去停用词。 | 无 |

extra 用 `uv sync --extra ner` 或 `uv sync --extra stem` 安装。spaCy 模型不在 PyPI 上，要另外安装，见 [configuration-CN.md](configuration-CN.md#5-可选依赖一览)。

参考运行用默认切块器、2,200 字符，第 1 档得到 4,231 个片段。走路径 A：

```bash
uv run python scripts/run_enterprise_tiers.py \
  --dataset-dir /path/to/EnterpriseRAG-Bench --only 1144 \
  --chunk-chars 2200 --tokenizer regex \
  --output-root output/enterprise/<run>-regex \
  --index-cache-dir .cache/sag2/<run>-regex
```

走路径 B 时，在 `build_enterprise_index.py` 的命令里加上 `--chunk-chars 2200 --tokenizer regex`，并去掉 `--chunk-policy`。每个切词器各用一个索引文件和一个输出目录。

### 按标准证据文档的来源分组的召回

`scripts/enterprise_source_recall.py` 按标准证据文档的来源，把每道有标注的题归入四组之一：

| 组 | 规则 |
|---|---|
| `chat` | 全部来自 `slack`、`gmail`、`fireflies` |
| `prose` | 全部来自 `confluence`、`jira`、`linear`、`google_drive`、`hubspot` |
| `github` | 至少一篇来自 `github` |
| `mixed` | 其余 |

```bash
uv run python scripts/enterprise_source_recall.py \
  output/enterprise/<run>-regex/1144/evaluation \
  --index-summary output/enterprise/<run>-regex/1144/index/summary.json \
  --json output/enterprise/<run>-regex/1144/source_recall.json
```

| 参数 | 含义 |
|---|---|
| `eval_dir` | 评测目录，里面有 `qst_*.json` |
| `--questions` | 带 `source_types` 字段的题目文件（默认用评测目录里的 `questions.json`） |
| `--doc-sources` | 文档 id 到来源的对照表（JSON 对象；含 `dsid` 或 `source_id` 以及 `source` 的 JSON 数组或 JSONL；或含 `dsid`、`source` 两列的 parquet）。给了它，就逐篇标准证据文档查来源，不再用 `source_types`。 |
| `--index-summary` | 索引的 `summary.json`；用来找索引的 `documents.jsonl`，算片段级召回要用 |
| `--documents-manifest` | 直接给这份 `documents.jsonl`（每行含 `document_id` 与 `source_id`） |
| `--json` | 把结果另写成 JSON 文件 |

对每一组以及全部有标注的题，分别对 `sag2` 和 `bm25` 输出：

- 文档级 R@10：把排好序的片段按所属文档去重，取前 10 篇文档计算；
- 片段级 R@1、R@2、R@5、R@10：不去重，取前 k 个片段，计算它们覆盖的标准证据文档比例。BM25 的顺序是第 0 轮候选的顺序，SAG2 的顺序是最后一轮 JEV 判分后的顺序。不给 `--index-summary` 也不给 `--documents-manifest` 时只输出文档级。

### 参考数值

1,144 档，470 题，默认切块器 2,200 字符，数值为 %。三次 SAG2 运行的并发是 20。`paper_stop` 和 `anserini` 两档只测了 BM25 的排名。

| `--tokenizer` | 排名 | 文档级 R@10，`chat`（121 题） | `github`（60 题） | `mixed`（23 题） | `prose`（266 题） | 全部（470 题） | 片段 R@1 | 片段 R@2 | 片段 R@5 | 片段 R@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `current` | SAG2 | 99.9 | 99.8 | 100.0 | 99.8 | 99.8 | 84.84 | 93.19 | 98.20 | 99.84 |
| `current` | BM25 | 94.5 | 94.5 | 91.5 | 95.5 | 94.9 | 70.61 | 81.43 | 91.45 | 94.92 |
| `regex` | SAG2 | 99.8 | 100.0 | 99.3 | 99.8 | 99.8 | 85.16 | 92.31 | 97.93 | 99.82 |
| `regex` | BM25 | 92.0 | 93.5 | 92.0 | 95.8 | 94.4 | 70.58 | 82.20 | 90.35 | 94.35 |
| `regex_clean` | SAG2 | 99.0 | 99.6 | 100.0 | 99.8 | 99.6 | 85.48 | 92.66 | 97.82 | 99.59 |
| `regex_clean` | BM25 | 94.5 | 91.9 | 94.5 | 94.9 | 94.4 | 70.47 | 80.11 | 90.17 | 94.42 |
| `paper_stop` | BM25 | 93.7 | 95.7 | 92.0 | 95.8 | 95.0 | 70.12 | 78.40 | 87.80 | 92.92 |
| `anserini` | BM25 | 96.3 | 94.2 | 89.2 | 94.2 | 94.5 | 73.20 | 80.34 | 88.39 | 93.23 |

这些索引的切块器和切块大小都与第 5 节九档表不同，两组数值不能直接比较。

## 8. 用量与耗时

### `summarize_enterprise_tiers.py` 的输出列

| 列 | 含义 |
|---|---|
| `tier` | 档位大小 |
| `indexed_documents`、`index_chunks` | 索引里的文档数与片段数 |
| `index_mb` | 索引文件大小，MiB |
| `build_seconds` | 建索引用时 |
| `eval_wall_seconds` | 有标注题评测的墙钟时间，取自 `status.jsonl` |
| `questions` | 有结果文件的题数 |
| `mean_question_seconds` | 各题 `elapsed_ms` 的平均 |
| `jev_requests`、`jev_judgments` | 成功的 JEV 请求数与候选判断数 |
| `input_tokens`、`output_tokens` | 服务上报的 JEV token 数 |
| `cost_usd` | 服务上报的费用，取自该次评测的 `reported_cost_usd`：每个 JEV 响应都上报了费用时是各响应之和；有任何一个响应没上报时为空 |
| `models` | 服务返回的模型名 |
| `sag2_R@1/2/5/10`、`bm25_R@1/2/5/10` | 文档召回，% |

这个 CSV 只统计每一档的 470 道有标注题。

### `jev_timing.py enterprise`

```bash
uv run python scripts/jev_timing.py enterprise \
  output/enterprise/<run>/1144/evaluation \
  output/enterprise/<run>/1144/evaluation_unlabeled \
  --json output/enterprise/<run>/1144/timing.json
```

多个评测目录合并成一组数值；同一道题不能出现在两个目录里。脚本读每题的 `qst_*.json` 和 `requests/` 下每次 HTTP 尝试的计时记录。选项：`--slope` 与 `--intercept`（换算直线的两个系数，默认 0.00624075 毫秒每 token 与 260.519 毫秒）、`--concurrency`（换算整批耗时用的并发数，默认 10）、`--json`。

输出字段（JSON 的键；终端上显示同样的数值并带中文标签）：

| 字段 | 含义 |
|---|---|
| `directories` | 每个目录的题数、从首个请求开始到最后一个请求结束的时间跨度、该次运行所用的并发 |
| `questions`、`requests`、`input_tokens` | 合计：题数 n、成功请求数 R、输入 token 总数 ΣN |
| `successful_http_rounds` | 有成功 HTTP 尝试的轮数 |
| `measured_jev_request_per_question_mean_s` | 成功请求的 HTTP 秒数，每题平均 |
| `measured_per_question_mean_s`、`measured_per_question_median_s` | 每题 `elapsed_ms` 的实测值 |
| `measured_wall_s` | 墙钟时间：各目录请求时间跨度之和 |
| `failed_attempt_seconds` | 失败的 HTTP 尝试所花的秒数 |
| `local_median_s`、`local_mean_s` | 每题本地步骤的耗时：总耗时减去成功请求和失败尝试的时间 |
| `slope_ms_per_token`、`intercept_ms`、`concurrency` | 所用的换算参数 |
| `jev_per_question_s`、`jev_batch_s` | 换算得到的每题 JEV 耗时与整批 JEV 耗时 |
| `end_to_end_per_question_s`、`end_to_end_batch_s` | 换算的 JEV 耗时加上本地步骤的中位数 |

输出里还有一项：成功与失败请求秒数之和超过该题总耗时的题数。

换算是按一次 JEV 请求的输入 token 数 N 估计它的耗时：μ(N) = 0.00624075·N + 260.519 毫秒，这样在不同网络和负载条件下跑出的结果可以放在一起比较；这两个系数属于某一个判分服务，可以用 `--slope`、`--intercept` 换掉。方法说明见 [reproduction-CN.md](reproduction-CN.md)。

### 九档的参考数值

SAG2 对全部 500 道题的检索（旧切块器，1,000 字符）。墙钟时间是有标注题与无标注题两次运行之和。

| 文档数 | 判断数 | JEV 请求数 | JEV 输入 token | 建索引（秒） | 本地步骤每题中位数（秒） | 测得的每题耗时（秒） | 墙钟时间（秒） |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,144 | 166,316 | 1,500 | 73,898,715 | 2.27 | 0.156 | 10.60 | 558.8 |
| 2,254 | 166,607 | 1,500 | 74,370,816 | 3.29 | 0.182 | 10.75 | 553.7 |
| 6,980 | 166,875 | 1,502 | 74,720,530 | 7.37 | 0.219 | 11.12 | 564.7 |
| 21,614 | 167,085 | 1,505 | 74,875,920 | 21.18 | 0.317 | 10.68 | 550.1 |
| 42,587 | 167,207 | 1,513 | 74,932,090 | 40.41 | 0.422 | 12.28 | 630.5 |
| 66,932 | 167,326 | 1,511 | 74,952,113 | 65.07 | 0.546 | 11.83 | 610.7 |
| 131,876 | 167,430 | 1,512 | 74,882,211 | 129.15 | 0.923 | 11.74 | 601.4 |
| 259,837 | 167,612 | 1,509 | 74,799,522 | 260.03 | 1.849 | 12.77 | 653.0 |
| 511,959 | 167,752 | 1,517 | 74,811,139 | 652.79 | 3.592 | 18.51 | 975.7 |

各档的 JEV 用量几乎不变，因为每题判断的候选数是固定的；本地步骤的耗时随语料变大而增加。

## 9. 限制与注意

- **检索参数固定。** `run_enterprise.py` 不能改候选数、起点数、扩展轮数、扩展词数和 JEV 请求的组织方式。
- **续跑。** 只有当设置与已保存的 `config.json` 完全相同时，才能在已有输出目录里接着跑。比较的内容包括：服务地址、模型、`--concurrency`、`--limit`、`--tier`、固定的检索参数、单次请求的 token 上限（`JEV_CONTEXT_BUDGET`）、索引签名、`questions.jsonl` 的 sha256，以及 `scripts/run_enterprise.py`、`scripts/sag2.py`、`scripts/enterprise_index.py` 三个文件的 sha256。其中任何一项变了（包括更新代码），运行都会以「Resume configuration differs」中止；这时换一个新的输出目录。
- **`run_enterprise.py` 读 env 文件的方式。** 它把文件加载进进程环境，已经设置的变量不会被文件覆盖，所以 shell 里的值优先于文件。key、`JEV_BASE_URL`、`JEV_MODEL`、`JEV_CONTEXT_BUDGET`、`JEV_QUESTION_LIMIT`、`JEV_COST_FIELD` 写在哪一处都可以；脚本没有对应的命令行选项。它不用 `JEV_MAX_CONCURRENCY`；每道题同时最多发 10 个 JEV 请求。
- **费用数值。** 每个响应的费用取自 `usage` 里以 `JEV_COST_FIELD` 为名的字段（`.env.example` 里是 `cost`）。每个响应都上报了费用时，`summary.json` 的 `reported_cost_usd` 是各响应之和；变量留空，或者有任何一个响应没有该字段时，它是 `null`。
- **`SAG_ENTERPRISE_DIR`** 只从进程环境读。
- **索引依赖源文件。** 索引不保存文档正文，查询时从 `documents/` 下的文件读片段正文。索引签名里包含 `documents/` 的绝对路径以及每个文件的大小和修改时间。从建索引到评测，数据目录要留在原处且不能改动；移动之后需要重新建索引。
- **不同切块器是不同的实验。** `legacy-boundaries-v0` 与 `desktop-sentences-v1` 两种索引的结果不应放在同一条切块大小的轴上比较。
- **未验证的档。** 已发布的 28 档文件里，只有第 1 档与参考索引逐片段核对过。
- **论文 BM25 的输入。** `enterprise_paper_bm25.py` 要求的语料 parquet 不能匿名下载。
- **reader 请求。** `enterprise_combined_judge.py` 给 reader 的请求里总是带 `seed` 和 `chat_template_kwargs`；遇到拒绝未知字段的 reader 服务，不改脚本就不能用。
- **已删除的实验。** 问答判分时开启 judge 的 reasoning effort：结果保留，代码已删除，无法用当前仓库复现。
- **`datasets_enterprise_frozen/` 的再分发。** 该目录保存约 10 MB 的上游文件，按字节原样保留，因为实验依赖它们的确切内容（`ocean_order.txt.gz` 决定文档顺序；`paper_results/` 是论文的对照基线）。许可以各上游为准，本仓库不改变其许可：分档文件来自 HuggingFace 仓库 `Bstwpy/rag-scaling-rebuttal-artifacts` 与上游 `onyx-dot-app/EnterpriseRAG-Bench`，`paper_results/` 来自 <https://github.com/BstWPY/BM25-Wins-at-Scale>。任何人以本仓库名义发布这些文件之前，须自行确认有权再分发。逐个文件的出处与校验值见 [`datasets_enterprise_frozen/README.md`](../datasets_enterprise_frozen/README.md)。
