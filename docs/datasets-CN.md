# 数据集：来源与转换

[English](datasets.md) | **简体中文**

本页说明每个数据集从哪里来、怎样放到 `dataset/` 下、怎样建索引。所有命令都在仓库根目录运行。

**目录**

1. [总览](#1-总览)
2. [文件格式](#2-文件格式)
3. [作者提供的已转换文件](#3-作者提供的已转换文件)
4. [逐个数据集的准备方法](#4-逐个数据集的准备方法)
5. [EnterpriseRAG-Bench](#5-enterpriserag-bench)
6. [建索引](#6-建索引)
7. [许可](#7-许可)

## 1. 总览

每个数据集是 `dataset/` 下的两个文件：`<name>.json`（题目）和 `<name>_corpus.json`（语料）。`<name>` 就是传给 `scripts/run_sag2_benchmark.py` 的 `--datasets` 的取值。

| `--datasets` 取值 | 题数 | 语料行数 | 来源 | 怎么得到 | 在 `all` 里 | 在 `paper` 里 |
|---|---:|---:|---|---|:---:|:---:|
| `musique` | 1,000 | 11,656 | HippoRAG 2 发布 `osunlp/HippoRAG_2` | `--download`，或作者提供的已转换文件 | 是 | 是 |
| `2wikimultihopqa` | 1,000 | 6,119 | 同上 | 同上 | 是 | 是 |
| `hotpotqa` | 1,000 | 9,811 | 同上 | 同上 | 是 | 是 |
| `crud_1doc` | 800 | 86,834 | CRUD-RAG，经原 SAG 项目预处理 | `scripts/convert_crud_dataset.py` | 是 | 否 |
| `crud_2docs` | 797 | 86,834（同一个文件） | 同上 | 同上 | 是 | 否 |
| `crud_3docs` | 797 | 86,834（同一个文件） | 同上 | 同上 | 是 | 否 |
| `multidoc2dial` | 4,496 | 35,659 | MultiDoc2Dial | `scripts/convert_decisionrag_datasets.py`，或作者提供的已转换文件 | 是 | 否 |
| `conditionalqa` | 271 | 69,195 | ConditionalQA，DAPR 打包版（`UKPLab/dapr`） | 同上 | 是 | 否 |
| `mtrag_cloud` | 188 | 72,439 | MTRAG（`IBM/mt-rag-benchmark`）的 Cloud 语料 | 同上 | 是 | 否 |
| `naturalquestions` | 3,610 | 2,681,511 | NaturalQuestions，DAPR 打包版（`UKPLab/dapr`） | 同上 | 是 | 否 |
| `limit_full` | 1,000 | 50,000 | `orionweller/LIMIT` | `scripts/convert_limit_dataset.py` | 否 | 否 |
| `limit_small` | 1,000 | 46 | `orionweller/LIMIT-small` | 同上 | 否 | 否 |
| `limit_small_synonyms` | 1,000 | 46 | `orionweller/LIMIT-small-synonyms` | 同上 | 否 | 否 |

- `--datasets all`（默认值）是前十行，只能单独使用。`--datasets paper` 是前三行。三个 `limit_*` 数据集只有在命令里写出名字时才会运行。
- `--download` 只下载三个论文数据集。其余数据集的两个文件必须事先放在 `dataset/` 下；缺文件时，程序在调用任何模型之前报错退出，并指出该用哪个转换脚本。
- CRUD 三个切分在 `run_sag2_benchmark.py` 里只做检索，不计算召回率，评分由 `scripts/run_crud_judge.py` 完成。
- EnterpriseRAG-Bench 不是 `--datasets` 的取值。它有单独的脚本和目录结构，见[第 5 节](#5-enterpriserag-bench)。

## 2. 文件格式

### 语料文件 `<name>_corpus.json`

一个 JSON 数组。每行必须有：

- `title`：去掉首尾空白后不能为空。
- `text`：不能为空。

建索引时遇到标题或正文为空的行会报错停止。`title` + `"\n"` + `text` 完全相同的行只入库一次，所以入库的文档数可能少于行数（例如 `multidoc2dial`：35,659 行，32,795 篇不同的文档）。

本仓库转换脚本写出的语料文件，每行还带一个不重复的 `id`，并按数据集带若干额外字段（`doc_id`、`url` 等），检索不读这些额外字段。

### 题目文件 `<name>.json` 的统一格式

一个 JSON 数组。每行有：

| 字段 | 含义 |
|---|---|
| `id` | 在数据集内不重复；读取文件时发现重复会报错 |
| `question` | 查询文本 |
| `gold_docs` | 标准证据段落，每条是一个字符串 |
| `gold_ids` | 每条标准证据段落对应的语料行 `id`，顺序与 `gold_docs` 相同 |
| `question_type` | 可选；`naturalquestions` 写的是 `nq` |

`multidoc2dial`、`conditionalqa`、`mtrag_cloud`、`naturalquestions` 和三个 `limit_*` 数据集使用这种格式。

### `gold_docs` 怎样拼出来

`gold_docs` 的每一条，精确等于 `gold_ids` 中对应那个 id 所指语料行的 `f"{title}\n{text}"`。转换脚本是在自己刚生成的语料里查每个标准证据 id，而不是回到原始数据里查，所以这些字符串与读取程序从语料文件得到的字符串相同。召回率就是拿检索结果中每篇文档的 `title\ntext` 字符串与 `gold_docs` 比较。

读取时（`scripts/benchmark_data.py`、`scripts/run_sag2_benchmark.py`）：

- 某道题的 `gold_docs` 为空，报错；
- 某条标准证据段落在语料里找不到完全相同的文档，打印警告，并按未召回计。

### 与统一格式不同的几种格式

`scripts/benchmark_data.py`（`DatasetLoader.get_question_records`）在题目文件第一行同时有 `question` 和 `gold_docs` 时，按统一格式读取；否则按数据集名称在读取时转换。磁盘上的文件不会被改写。

| 数据集 | 磁盘上的字段 | 读取时做什么 |
|---|---|---|
| `musique` | `id`、`question`、`answer`、`answer_aliases`、`paragraphs`（每段有 `title`、`paragraph_text`、`is_supporting`）等 | 取 `is_supporting` 为真的段落作为标准证据，拼成 `title\nparagraph_text`。`answer` 和 `answer_aliases` 保留为 `gold_answers`。 |
| `2wikimultihopqa` | `_id`、`question`、`context`（由 `[标题, 句子列表]` 组成）、`supporting_facts` 等 | 取 `context` 中标题出现在 `supporting_facts` 里的条目作为标准证据；句子之间用一个空格连接。 |
| `hotpotqa` | 字段名与 2WikiMultiHopQA 相同 | 选取方法相同；句子之间直接连接，不加分隔符。 |
| `crud_1doc`、`crud_2docs`、`crud_3docs` | `id`、`question`、`answer`（只含一个字符串的列表）、`answerable`、`paragraphs`（每段有 `title`、`paragraph_text`） | `gold_docs` 由全部 `paragraphs` 拼出；`gold_answer` 取 `answer` 的第一个元素；`gold_evidence` 是各段 `paragraph_text` 的列表。 |

三个论文数据集的语料行只有 `title` 和 `text`（HotpotQA 另外保留了上游的 `idx`）。这些文件按上游发布的原样使用。

CRUD 题目文件里各段的标题是字面量 `news1`、`news2`、`news3`，与语料里的标题对不上，算出的召回率没有意义，所以不计算；`gold_answer` 和 `gold_evidence` 供 `scripts/run_crud_judge.py` 的 LLM 评分使用。

## 3. 作者提供的已转换文件

作者把转换好的文件发布在 HuggingFace：<https://huggingface.co/XiaoGuaiLi>。

数据集仓库 [`XiaoGuaiLi/RAG-dataset`](https://huggingface.co/datasets/XiaoGuaiLi/RAG-dataset) 里有七个数据集的 `<name>.json` 和 `<name>_corpus.json`：

`musique`、`2wikimultihopqa`、`hotpotqa`、`multidoc2dial`、`conditionalqa`、`mtrag_cloud`、`naturalquestions`

这 14 个文件与用本仓库生成的文件字节数相同（前三个对应 `--download`，后四个对应 `scripts/convert_decisionrag_datasets.py`），放进 `dataset/` 即可直接使用。该仓库另外还有本仓库不使用的 `narrativeqa`，以及它自己的 `README.md`。

`hf` 命令来自 `huggingface_hub`，它不是本项目的依赖，需要单独安装：

```bash
uv pip install huggingface_hub
```

把七个数据集下载到 `dataset/`（约 1.8 GB，其中 `naturalquestions_corpus.json` 占 1.6 GB）：

```bash
hf download XiaoGuaiLi/RAG-dataset --repo-type dataset \
  --include "*.json" --exclude "narrativeqa*" --local-dir dataset
```

`--include "*.json"` 这个过滤条件不要去掉：去掉后，下载会把 HuggingFace 仓库的 `README.md` 写到 `dataset/README.md` 上，覆盖原文件。

只下载其中几个文件：

```bash
hf download XiaoGuaiLi/RAG-dataset --repo-type dataset \
  --include "multidoc2dial*" "conditionalqa*" --local-dir dataset
```

CRUD 和 LIMIT 不在这个仓库里，按第 4 节用脚本准备。

同一账号下还有两个与 EnterpriseRAG-Bench 有关的数据集仓库：`XiaoGuaiLi/ERrag-Corpus-growth`（[第 5 节](#5-enterpriserag-bench)会用到）和 `XiaoGuaiLi/ERrag`（全库的 JSON 转换版，本仓库没有脚本读取它）。

## 4. 逐个数据集的准备方法

### 4.1 MuSiQue、2WikiMultiHopQA、HotpotQA

来源：HippoRAG 2 发布 [`osunlp/HippoRAG_2`](https://huggingface.co/datasets/osunlp/HippoRAG_2)，固定在修订号 `5ec05b38deecc3318bb432c69865959c56058990`。

```bash
uv run python scripts/run_sag2_benchmark.py --datasets paper --download --index-only
```

- `--download` 只下载 `--dataset-dir`（默认 `dataset/`）下缺少的那些文件（共六个），已有的文件不动。它不会下载其他任何数据集。
- `--index-only` 建好三个索引后退出，不调用模型，所以不需要 API 密钥。
- 这些文件不经过转换。标准证据段落由读取程序在读取时得出（见第 2 节）。

### 4.2 CRUD：`crud_1doc`、`crud_2docs`、`crud_3docs`

脚本：`scripts/convert_crud_dataset.py`。

```bash
uv run python scripts/convert_crud_dataset.py --source /path/to/crud-source --dest dataset
```

| 选项 | 默认值 | 含义 |
|---|---|---|
| `--source` | 必填 | 存放下列输入文件的目录 |
| `--dest` | `dataset/` | 输出目录；不存在时新建 |
| `--skip-row-check` | 关 | 跳过下文说明的两项语料规模检查 |

**输入**（都在 `--source` 下）：

- `crud_corpus.json`：JSON 数组，每行有 `title` 和 `text`。
- `crud_1doc.json`、`crud_2docs.json`、`crud_3docs.json`：题目的 JSON 数组，每题有 `id`、`question`、`answer`、`answerable`、`paragraphs`。

脚本要求的输入是原 SAG 项目（<https://github.com/Zleap-AI/SAG>）预处理过的 CRUD 语料。CRUD-RAG 基准本身发布在 <https://github.com/IAAR-Shanghai/CRUD_RAG>，但目录结构不同，本脚本不能直接读取。本仓库未提供这些预处理后输入文件的下载地址。

**输出**（在 `--dest` 下）：

- `crud_1doc_corpus.json`：语料，只写一份。
- `crud_2docs_corpus.json`、`crud_3docs_corpus.json`：指向 `crud_1doc_corpus.json` 的软链。三个切分共用同一份语料。同名的已有文件或软链会被替换。
- `crud_1doc.json`、`crud_2docs.json`、`crud_3docs.json`：题目。

**脚本做的变换**

- 语料标题：去掉首尾空白后为空的标题，补成 `title = text[:40]`（再去掉首尾空白）。这条规则没有选项可调。在脚本要求的那份源语料里，有 7,971 行按此规则补了标题。
- 输出的语料行只保留 `title` 和 `text`。
- 题目：`question` 去掉首尾空白；`id`、`answer`、`answerable`、`paragraphs` 原样复制。

**校验**

- 语料行正文为空，或补完后标题仍为空，报错。
- 语料必须是 86,834 行，补完标题后按 `title` + `text` 去重必须是 86,832 篇。`--skip-row-check` 关闭这两项检查；源语料是其他版本时使用。
- 每道题的 `answer` 必须是非空列表，且第一个元素是字符串。

在不支持软链的文件系统上，请手动把 `crud_1doc_corpus.json` 复制成另外两个文件名。

### 4.3 DecisionRAG：`multidoc2dial`、`conditionalqa`、`mtrag_cloud`、`naturalquestions`

脚本：`scripts/convert_decisionrag_datasets.py`。它要读 parquet 文件，先安装对应的可选依赖：

```bash
uv sync --extra parquet
```

每次运行转换一个数据集：

```bash
uv run python scripts/convert_decisionrag_datasets.py --dataset multidoc2dial --raw-root /path/to/decisionrag-raw
uv run python scripts/convert_decisionrag_datasets.py --dataset conditionalqa --raw-root /path/to/decisionrag-raw
uv run python scripts/convert_decisionrag_datasets.py --dataset mtrag --raw-root /path/to/decisionrag-raw
uv run python scripts/convert_decisionrag_datasets.py --dataset naturalquestions --raw-root /path/to/decisionrag-raw
```

| 选项 | 默认值 | 含义 |
|---|---|---|
| `--dataset` | 必填 | `multidoc2dial`、`conditionalqa`、`mtrag` 或 `naturalquestions` |
| `--raw-root` | 环境变量 `SAG_DECISIONRAG_RAW` 的值 | 原始文件的根目录。没有设置环境变量 `SAG_DECISIONRAG_RAW` 时必填；这个变量只从进程环境读取，写在 `.env` 里不起作用 |
| `--out-dir` | `dataset/` | 输出目录；不存在时新建 |
| `--split` | `test` | 仅用于 `naturalquestions`：`test` 或 `dev`，决定读哪一组查询和相关性标注文件 |
| `--limit-questions` | 无 | 仅用于 `naturalquestions`：只保留前 N 道题（语料仍然完整写出） |

**`--raw-root` 下需要的原始文件，以及输出文件名**

| `--dataset` | 读取的文件（相对 `--raw-root`） | 输出 |
|---|---|---|
| `multidoc2dial` | `multidoc2dial/extracted/multidoc2dial/multidoc2dial_doc.json`<br>`multidoc2dial/extracted/multidoc2dial/multidoc2dial_dial_validation.json` | `multidoc2dial.json`、`multidoc2dial_corpus.json` |
| `conditionalqa` | `dapr/ConditionalQA/corpus/0000.parquet`<br>`dapr/ConditionalQA/queries/dev.parquet`<br>`dapr/ConditionalQA/qrels/dev.parquet` | `conditionalqa.json`、`conditionalqa_corpus.json` |
| `mtrag` | `mtrag/repo/corpora/passage_level/cloud.jsonl.zip`<br>`mtrag/repo/mtrag-human/retrieval_tasks/cloud/cloud_questions.jsonl`<br>`mtrag/repo/mtrag-human/retrieval_tasks/cloud/qrels/dev.tsv` | `mtrag_cloud.json`、`mtrag_cloud_corpus.json` |
| `naturalquestions` | `dapr/NaturalQuestions/corpus/0000.parquet`<br>`dapr/NaturalQuestions/queries/<split>.parquet`<br>`dapr/NaturalQuestions/qrels/<split>.parquet` | `naturalquestions.json`、`naturalquestions_corpus.json` |

注意：`--dataset mtrag` 写出的文件名是 `mtrag_cloud`，之后传给 `--datasets` 的名字也是 `mtrag_cloud`。

**原始文件从哪里来**

- `multidoc2dial/extracted/`：把 MultiDoc2Dial v1.0 的压缩包 <https://doc2dial.github.io/multidoc2dial/file/multidoc2dial.zip> 解压到这个目录；压缩包的顶层文件夹就是 `multidoc2dial/`。
- `dapr/`：HuggingFace 数据集 [`UKPLab/dapr`](https://huggingface.co/datasets/UKPLab/dapr)，它的相对路径与上表相同：

  ```bash
  hf download UKPLab/dapr --repo-type dataset \
    --include "ConditionalQA/corpus/*" "ConditionalQA/queries/dev.parquet" "ConditionalQA/qrels/dev.parquet" \
              "NaturalQuestions/corpus/*" "NaturalQuestions/queries/test.parquet" "NaturalQuestions/qrels/test.parquet" \
    --local-dir /path/to/decisionrag-raw/dapr
  ```

- `mtrag/repo/`：<https://github.com/IBM/mt-rag-benchmark> 的克隆：

  ```bash
  git clone https://github.com/IBM/mt-rag-benchmark /path/to/decisionrag-raw/mtrag/repo
  ```

**脚本对每个数据集做的变换**

`multidoc2dial`

- 语料：文档里的每个片段（span）一行。`id` 是 `{doc_id}:{id_sp}`，`title` 是文档标题（去首尾空白），`text` 是片段文本（去首尾空白）。文本为空的片段跳过。额外字段：`doc_id`、`span_id`、`section_id`、`domain`、`tag`。
- 题目：验证集对话中每个带引用的用户发言一道题。`id` 是 `{dial_id}_{turn_id}`；`question` 只是这一句发言，不拼接之前的对话。标准证据 id 是被引用且保留在语料里的片段，去掉重复。一句发言的引用全都指向被跳过的片段时，这道题丢弃，脚本会打印丢弃的数量。额外字段：`domain`、`dial_id`、`turn_id`、`n_turns`。

`conditionalqa`

- 语料：parquet 的每行一行；`id` 取源数据的 `_id`，`title` 去首尾空白。正文为空的行跳过。额外字段：`doc_id`、`paragraph_no`。
- 题目：dev 切分的查询。标准证据 id 是相关性标注中 `score >= 1` 的行，去掉重复。

`mtrag`（输出为 `mtrag_cloud`）

- 语料：`cloud.jsonl.zip` 里的那一个文件（压缩包里不止一个文件时脚本报错停止）。正文为空的行跳过。额外字段：`url`、`product`（URL 中 `/docs/` 之后的那一段路径）、`page`（URL 的 `topic` 查询参数，没有则取 URL 的 `#` 之后部分）。
- 标题：源标题非空就用源标题；否则用 `page`；再否则用 `product`；再否则用 URL 的 `tab` 参数拼成 `IBM Cloud <tab>`；最后依次退到 URL 路径、主机名、`IBM Cloud`。
- 题目：查询文本每行开头的 `|user|:` 去掉，各行用一个空格连接。标准证据 id 是 `dev.tsv` 中分数不小于 1 的行。
- 有 8 道题的两个标准证据 id 指向 `title` + `text` 完全相同的两行。这两条在 `gold_docs` 里都保留，使它与 `gold_ids` 逐位对应；召回率按字符串集合比较，重复的那条只算一次。

`naturalquestions`

- 语料：268 万行，从 parquet 每批 50,000 行流式读取、逐行写出，全程不把整份语料放进内存。正文为空的行跳过（506 行；脚本会打印数量）。标题为空的行报错。额外字段：`doc_id`、`paragraph_no`。
- 题目：所选切分的查询。标准证据 id 是相关性标注中 `score >= 1` 的行。每道题写入 `question_type: "nq"`。
- 总览表里的数字（3,610 道题、2,681,511 行语料）对应 `--split test` 且不加 `--limit-questions`。

**四个数据集共同的校验**

- 每个标准证据 id 都在刚生成的语料里查找。查不到的 id 计数，并且不写进 `gold_ids`。
- 两个文件写完后，脚本打印语料行数、题数、每题标准证据段落数的最小值 / 中位数 / 最大值，以及查不到的标准证据 id 数量。这个数量不为零时，脚本报错退出。

### 4.4 LIMIT：`limit_full`、`limit_small`、`limit_small_synonyms`

脚本：`scripts/convert_limit_dataset.py`。上游：HuggingFace 数据集 [`orionweller/LIMIT`](https://huggingface.co/datasets/orionweller/LIMIT)、[`orionweller/LIMIT-small`](https://huggingface.co/datasets/orionweller/LIMIT-small)、[`orionweller/LIMIT-small-synonyms`](https://huggingface.co/datasets/orionweller/LIMIT-small-synonyms)。

`--raw-root` 下每个版本要有一个子目录，每个子目录里有 `corpus.jsonl`、`queries.jsonl`、`qrels.jsonl`：

| 输出名 | `--raw-root` 下的子目录 |
|---|---|
| `limit_full` | `LIMIT/` |
| `limit_small` | `LIMIT-small/` |
| `limit_small_synonyms` | `LIMIT-small-synonyms/` |

```bash
hf download orionweller/LIMIT --repo-type dataset --include "*.jsonl" --local-dir /path/to/limit-raw/LIMIT
hf download orionweller/LIMIT-small --repo-type dataset --include "*.jsonl" --local-dir /path/to/limit-raw/LIMIT-small
hf download orionweller/LIMIT-small-synonyms --repo-type dataset --include "*.jsonl" --local-dir /path/to/limit-raw/LIMIT-small-synonyms

uv run python scripts/convert_limit_dataset.py --raw-root /path/to/limit-raw
```

| 选项 | 默认值 | 含义 |
|---|---|---|
| `--raw-root` | 必填 | 含有上述子目录的目录 |
| `--out-dir` | `dataset/` | 输出目录；不存在时新建 |
| `--datasets` | 三个都转 | `limit_full`、`limit_small`、`limit_small_synonyms` 中的一个或多个。写了名字但对应子目录不存在会报错，所以只写已经下载的版本 |

**输出**：每个版本的 `<name>.json` 和 `<name>_corpus.json`，使用统一格式。

**脚本做的变换**

- 语料：源数据每行一行。源数据每行的 `title` 都是空的，所以把源数据的 `_id`（人名）同时写进 `id` 和 `title`。
- 题目：`question` 是去掉首尾空白的查询文本。标准证据 id 是相关性标注中 `score >= 1` 的行，去掉重复。在已发布的数据里，每道题恰好有两条。

**校验**：语料 `_id` 重复、某道题没有标准证据 id、标准证据 id 不在语料里，都会报错。

这三个数据集不在 `--datasets all` 里，要写出名字：

```bash
uv run python scripts/run_sag2_benchmark.py --datasets limit_full limit_small limit_small_synonyms --index-only
```

## 5. EnterpriseRAG-Bench

EnterpriseRAG-Bench 是一份 511,962 篇企业文档的语料，配 500 道题，其中 470 道题标注了支撑答案的文档。它不使用 `dataset/` 的格式：语料是一个装满文本文件的目录，由单独的脚本建索引和评测（`build_enterprise_index.py`、`run_enterprise.py` 以及分档脚本）。用到它的实验有两个：在全部语料上检索；28 档实验，题目不变，语料从 1,144 篇逐档增加到 511,959 篇。

获取数据有两条路径。

**上游原始数据。** [`onyx-dot-app/EnterpriseRAG-Bench`](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) 是原始数据集。用 `--dataset-dir /path/to/EnterpriseRAG-Bench` 或导出环境变量 `SAG_ENTERPRISE_DIR`（只从进程环境读取，写在 `.env` 里不起作用）把脚本指向本地副本。全库实验走这条路径；分档脚本也可以根据 `datasets_enterprise_frozen/` 里的文件从它切出 28 档。

**28 档的 parquet 文件。** [`XiaoGuaiLi/ERrag-Corpus-growth`](https://huggingface.co/datasets/XiaoGuaiLi/ERrag-Corpus-growth) 为每一档提供一份完整语料，路径是 `tiers/tier_XX_N<文档数>/corpus.parquet`，另有 `questions.jsonl`。下载某一档，再把它展开成 `build_enterprise_index.py` 能读的目录：

```bash
uv sync --extra parquet

hf download XiaoGuaiLi/ERrag-Corpus-growth --repo-type dataset \
  --include "tiers/tier_01_N1144/*" "questions.jsonl" --local-dir /path/to/enterprise-tiers

uv run python scripts/materialize_enterprise_tier.py \
  --parquet /path/to/enterprise-tiers/tiers/tier_01_N1144/corpus.parquet \
  --questions /path/to/enterprise-tiers/questions.jsonl \
  --out-dir /path/to/enterprise-tier-01
```

`materialize_enterprise_tier.py` 写出 `documents/<filename>`（每篇文档一个文本文件）、`documents.jsonl`（每篇文档一行，含 `dsid`、`path`、`sha256`，顺序与 parquet 相同）和 `questions.jsonl` 的副本。写每一行之前，它检查：`text` 的 sha256 等于 `sha256` 列；`filename` 是单个文件名；`dsid` 和 `filename` 不重复；`position` 逐行递增。

第 1 档（1,144 篇）已经完整验证过：用 `legacy-boundaries-v0` 切块器、1,000 字符建索引，得到 1,143 篇文档、7,633 个片段，与分档结果所用的索引逐片段相同。其余 27 档格式相同，但没有逐档验证。

完整流程（建索引、全库运行、28 档、问答评分、论文的 BM25 基线）见 [enterprise-CN.md](enterprise-CN.md)。

### `datasets_enterprise_frozen/` 目录里是什么

这个目录由 git 跟踪，存放定义 28 档划分的小文件，以及已发表的对照结果。里面没有文档正文。

| 文件 | 内容 |
|---|---|
| `tier_sizes.json` | 28 档的文档数，从 1,144 到 511,959 |
| `bedrock_dsids.txt` | 最小一档的 1,144 个文档 id |
| `ocean_order.txt.gz` | 其余 510,815 个文档 id，按加入的先后排列；第 N 档 = 1,144 个基础 id + 这个列表的前 N − 1,144 个 id |
| `reference_checks.json`、`tier_manifest_summary.json` | 每一档 id 列表的哈希值，用来核对重新切出的档 |
| `benchmark_source.json` | 这些文件的出处：仓库、修订号、上游文件的哈希值 |
| `paper_results/` | 论文 *BM25 Wins at Scale* 发布的结果，以及该论文评分脚本的副本 |

28 档的划分来自该论文的配套仓库。出处和校验值列在 [`datasets_enterprise_frozen/README.md`](../datasets_enterprise_frozen/README.md)。

## 6. 建索引

`scripts/run_sag2_benchmark.py` 在第一次用到某个数据集时为它建索引，之后重复使用。只建索引、不跑题：

```bash
uv run python scripts/run_sag2_benchmark.py --datasets multidoc2dial conditionalqa --index-only
```

加了 `--index-only` 就不调用模型，也不需要 API 密钥。脚本为每个数据集打印原文段数、索引片段数和题数。

**索引放在哪里。** 每个数据集一个 SQLite 文件，位于 `--cache-dir`（默认是仓库根目录下的 `.cache/sag2/`）：

```
<cache-dir>/<name><suffix>.sqlite
```

`<suffix>` 由两个选项决定：

| 选项 | `musique` 的索引文件 |
|---|---|
| 默认（`--chunk-policy desktop-sentences-v1`、`--tokenizer current`） | `musique.sqlite` |
| `--chunk-policy bge-tokens-v1` | `musique.bge-tokens-v1.sqlite` |
| `--tokenizer regex` | `musique.tok-regex.sqlite` |
| 两者都改 | `musique.bge-tokens-v1.tok-regex.sqlite` |

也就是说，每种切块方法、每个切词档各有一份索引文件，来回切换不会影响其他几份。

**什么时候重建索引。** 每个索引文件里记录了建它时的设置：语料文件的 sha256、切块大小（`--chunk-chars`；`bge-tokens-v1` 下是 `--bge-body-tokens`）、切块方法及其选项、切词档。下次运行时只要有一项不同，就在同一个文件里重建。`--chunk-chars` 不进文件名，所以同一个 `--cache-dir` 下两种切块大小会互相覆盖；想同时保留，就给它们各用一个 `--cache-dir`。

**`--index-workers`**（默认 8）是切块和切词使用的进程数，与 `--concurrency` 无关。`--index-workers 1` 时全部在主进程里完成。

**C 编译器。** 首次使用时，程序会编译 `scripts/native/sag_rank.c` 里的 SQLite 评分扩展，并缓存到 `$XDG_CACHE_HOME/sag2/native/`（没有设置 `XDG_CACHE_HOME` 时是 `~/.cache/sag2/native/`）。编译器依次取自环境变量 `CC`、构建 Python 时所用的编译器、`cc`；Windows 上没有设置 `CC` 时用 `cl`。

**非默认设置需要的可选依赖。** `--chunk-policy bge-tokens-v1` 需要 `uv sync --extra bge`。切词档 `regex_stop`、`regex_clean`、`spacy` 需要 `uv sync --extra ner` 并安装 spaCy 模型的 wheel；`anserini` 需要 `uv sync --extra stem`。

大语料耗时长、占内存多：`naturalquestions` 的语料有 268 万行，JSON 文件 1.6 GB，建索引前会整个读进内存。

EnterpriseRAG-Bench 的索引由 `scripts/build_enterprise_index.py` 建立，见 [enterprise-CN.md](enterprise-CN.md)。

## 7. 许可

第三方数据沿用各自上游发布的许可，本仓库不改变这些条款。`dataset/` 下的数据集 JSON 文件被 git 忽略，不属于本仓库的内容。使用时请引用上游数据集。
