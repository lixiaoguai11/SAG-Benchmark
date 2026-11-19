# dataset/

[English](README.md) | **简体中文**

这个目录存放 `scripts/run_sag2_benchmark.py` 读取的评测数据。其中的 JSON 文件被 git 忽略，所以刚克隆下来的仓库里只有两个 README 文件，数据需要自己下载或生成。

每个数据集是两个文件：

- `<name>.json`：题目。
- `<name>_corpus.json`：语料。

`<name>` 就是传给 `--datasets` 的取值：`musique`、`2wikimultihopqa`、`hotpotqa`、`crud_1doc`、`crud_2docs`、`crud_3docs`、`multidoc2dial`、`conditionalqa`、`mtrag_cloud`、`naturalquestions`、`limit_full`、`limit_small`、`limit_small_synonyms`。

数据来源、题数与语料行数、文件格式、转换脚本和建索引的说明见 [docs/datasets-CN.md](../docs/datasets-CN.md)。EnterpriseRAG-Bench 不放在这里，见 [docs/enterprise-CN.md](../docs/enterprise-CN.md)。

## 常用命令

在仓库根目录运行。

从固定修订号的 HippoRAG 2 发布下载 MuSiQue、2WikiMultiHopQA、HotpotQA，并建好索引：

```bash
uv run python scripts/run_sag2_benchmark.py --datasets paper --download --index-only
```

下载作者发布的七个数据集的已转换文件（上面三个，加上 `multidoc2dial`、`conditionalqa`、`mtrag_cloud`、`naturalquestions`）：

```bash
uv pip install huggingface_hub
hf download XiaoGuaiLi/RAG-dataset --repo-type dataset \
  --include "*.json" --exclude "narrativeqa*" --local-dir dataset
```

`--include "*.json"` 不要去掉；去掉后下载会覆盖本目录的 README.md。

两个文件齐全的任意数据集，都可以只建索引、不调用模型：

```bash
uv run python scripts/run_sag2_benchmark.py --datasets multidoc2dial --index-only
```

CRUD 和 LIMIT 分别用 `scripts/convert_crud_dataset.py`、`scripts/convert_limit_dataset.py` 生成；DecisionRAG 四个数据集也可以用 `scripts/convert_decisionrag_datasets.py` 从原始数据重新生成。见 [docs/datasets-CN.md](../docs/datasets-CN.md#4-逐个数据集的准备方法)。

第三方数据沿用各自上游发布的许可。
