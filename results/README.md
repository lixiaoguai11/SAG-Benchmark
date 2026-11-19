# 保留的结果记录

本目录保存论文各表所依据的结果记录。每个子目录对应一组运行，下面逐一说明它是什么、来自哪次运行、能否在本仓库内重算。

| 子目录 / 文件 | 内容 | 来自哪次运行 | 能否重算 |
|---|---|---|---|
| `paper/` | 论文各表的数据快照：主表（`main-results.json`）、固定的 BM25 参考值（`bm25-reference.json`）、MuSiQue 对照实验及其统计分析（`controlled-study.json`、`controlled-analysis.json`）、企业数据集结果（`enterprise-results.json`）、各项结果的汇总（`latest-results.json`） | 由下面几个子目录的记录汇总而成 | 没有脚本；各文件里记有来源文件的 SHA256 |
| `benchmarks/` | 2WikiMultiHopQA 与 HotpotQA 各 1,000 题的逐题记录（`questions.jsonl`）、汇总（`summary.json`）与核对记录（`verification.json`） | SAG2，JEV 返回模型 `typesafe/jev-1.13-20260917`，并发 20 | `uv run python scripts/verify_paper_results.py` |
| `controls/` | MuSiQue 的八组对照，各 1,000 题：完整 SAG2（`sag2_h2`）、匹配判断预算的 BM25+JEV、去掉上下文、仅最终 JEV、RM3、RM3+最终 JEV、GAR-BM25、GAR-BM25+最终 JEV。另有建索引与费用记录（`index-cost.json`、`cost-100.json`、`gar-graph-cost.json`）和 `request_caps.json` | JEV 返回模型同为 `typesafe/jev-1.13-20260917`；主表的 MuSiQue 一列取自 `sag2_h2`，H0/H1/H2 分阶段结果来自这同一次运行 | `scripts/run_paper_controls.py` 可以重新运行这八组（要请求 JEV，并读取 `request_caps.json`），得到的是一次新的运行 |
| `enterprise/` | EnterpriseRAG-Bench 全库 470 道有标签题的汇总（`summary.json`）、题目（`questions.json`、`questions.jsonl`）、30 道无召回标签的题（`not_applicable.json`）与一份核对记录（`replay-verification.json`） | SAG2，JEV 返回模型 `typesafe/jev-1.13-20260917` | 没有脚本；重新运行的命令见 [EnterpriseRAG-Bench 指南](../docs/enterprise-CN.md) |
| `agentic/` | Agentic SAG2 在三个数据集上各 1,000 题的逐题记录与汇总，见 [agentic/README.md](agentic/README.md) | `gpt-6.1-sol`、`high`，由 Codex CLI 经原生 MCP 调用 SAG2（见 `agentic/provenance.json`） | `uv run python scripts/verify_agentic_results.py` |
| `rerank/` | 七组 Rerank 实验的汇总与其中六组的逐题记录，见 [rerank/README.md](rerank/README.md) | 经托管的 rerank 接口评分；其中做两次扩展的各组还对最终前十名做了多样性重排，这一步的代码已不在仓库中 | `uv run python scripts/verify_rerank_results.py` 重算有逐题记录的六组 |
| `provenance.json` | `benchmarks/` 与 `controls/` 各文件的来源与校验值 | — | — |
| `verification.json` | 对三个论文数据集、八组对照与企业检索的逐题记录做核对后保存的结果 | — | `uv run python scripts/verify_paper_results.py` 重算并更新 |

三个 `verify_*` 脚本不请求模型。它们要对照语料与题目文件检查逐题记录，所以运行前 `dataset/` 下必须已有三个论文数据集：

```bash
uv run python scripts/run_sag2_benchmark.py --datasets paper --download --index-only
uv run python scripts/verify_paper_results.py
uv run python scripts/verify_agentic_results.py
uv run python scripts/verify_rerank_results.py
```

## 论文结果

下表是本目录所保留记录里的 SAG2 数值，单位为百分比。

| 指标 | MuSiQue | 2WikiMultiHopQA | HotpotQA | EnterpriseRAG |
|---|---:|---:|---:|---:|
| 评测题数 | 1,000 | 1,000 | 1,000 | 470 |
| R@1 | 34.30 | 43.55 | 48.30 | 63.05 |
| R@2 | 62.18 | 85.50 | 93.60 | 71.68 |
| R@5 | 80.68 | 97.35 | 98.45 | 77.74 |
| R@10 | 86.62 | 97.43 | 99.00 | 81.10 |

EnterpriseRAG 按源文档 ID 计算召回，其余三组按支持段落计算。EnterpriseRAG 另外 30 题没有召回标签，不进入分母。

这四列都是 jev-1.13 的运行。仓库首页的 EnterpriseRAG-Bench 表用的是另一次运行（切块器 `legacy-boundaries-v0`、`--chunk-chars 1000`、jev-1.14、并发 10，文档 R@5 77.16、R@10 81.12），那次运行的逐题记录不在本目录中。首页「代码默认值与表中结果所用配置」一节里的 MuSiQue baseline（R@10 87.33，jev-1.14）同样不在本目录中。

## 对照与参考值

`paper/main-results.json` 保留论文主表，包括引用的原 SAG 及其他基线分数。`paper/bm25-reference.json` 为论文采用的固定 BM25 参考值。它们与对照运行中记录的 BM25 结果分别保存，不混用。

## 校验值

`provenance.json` 用仓库内的相对路径列出结果来源。`sha256` 是本目录中文件的校验值，`source_sha256` 是导出前原始汇总文件的校验值；逐题记录里的 `source_record_sha256` 是原始结果记录的校验值。评测字段保持原值。
