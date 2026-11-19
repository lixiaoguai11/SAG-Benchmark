# datasets_enterprise_frozen

本目录冻结 EnterpriseRAG-Bench 企业语料的复现输入，以及 BM25-Wins-at-Scale 论文的
结果对照文件。全部文件按字节进库，因为离线复现需要同样字节的输入（每一档包含哪些文档、
按什么顺序排列，都由这些文件决定；`scripts/prepare_enterprise_tiers.py` 运行前会核对
`tier_sizes.json`、`bedrock_dsids.txt`、`ocean_order.txt.gz` 三个文件的 sha256；`paper_results/` 是论文
对照基线）。

许可以各上游为准，本仓库不改变其许可：

- 语料 / 复现输入出处见 `benchmark_source.json`：HF `Bstwpy/rag-scaling-rebuttal-artifacts`
  @ `e565526a73f1195e59a4055599f3a9fbe50eb67d`，上游 `onyx-dot-app/EnterpriseRAG-Bench`
  @ `d36685e273713975ee20299bbf1ab64165575b3c`。
- `paper_results/` 出处见其内 `source.json`：https://github.com/BstWPY/BM25-Wins-at-Scale
  @ `0626d4f4019c6a04b891b7453dd93a3491999584`。

任何人以本仓库名义发布这约 10 MB 数据前，须自行确认有权再分发。

## 文件清单

| 文件 | 出处 | 许可 | sha256 | 说明 |
| --- | --- | --- | --- | --- |
| `benchmark_source.json` | `Bstwpy/rag-scaling-rebuttal-artifacts` @ `e565526a…`（见文件内字段） | 上游 | `23ed515448ed6b8df802449c77b6715219c854433156279884e553da05372422` | 出处元数据：HF 仓库 / revision / 上游 commit、各上游文件 sha256 |
| `bedrock_dsids.txt` | EnterpriseRAG-Bench 语料 | 上游 | `c203be6dfe1dd60bb9f0a86a828a0b76786d2dccbb1db413723fffb40b07173c` | 最小一档（1,144 篇）的 dsid 列表，按 dsid 升序，每行一个（含 `__scaffold_company_overview`、`__scaffold_initiatives` 两条） |
| `ocean_order.txt.gz` | EnterpriseRAG-Bench 语料 | 上游 | `8d0f240af16ee362c0c5ac34ae6746967ff2f4d21d85c59463400ae18863a1d7` | 其余 510,815 个 dsid 加入各档的先后顺序（每行一个 dsid，gzip 压缩）；第 N 档 = `bedrock_dsids.txt` 的 1,144 个 + 本文件的前 N − 1,144 个 |
| `tier_sizes.json` | EnterpriseRAG-Bench 语料 | 上游 | `d3647cdf54d23b9cae7fab311d9f49146f4c2f4e2784b68b1cbdeec4bcc544ec` | 28 档的文档数列表（1,144 到 511,959） |
| `tier_manifest_summary.json` | EnterpriseRAG-Bench 语料 | 上游 | `a1de1f61c64d3ff911ca11a44d8880622fa768a3ce25ba8a995a59c8c5a45316` | 每档 `{tier, N_docs, manifest_sha256, dsids_omitted}` |
| `reference_checks.json` | EnterpriseRAG-Bench 语料 | 上游 | `1e2d4b32ac36af45d360f710054858fc4f999a534e3bee7969c7a4c603b857b2` | 每档 dsid 集合 / 顺序的校验记录（sha256 比对、嵌套、唯一、chunk 数） |
| `paper_results/source.json` | `BstWPY/BM25-Wins-at-Scale` @ `0626d4f…` | 上游 | `784ae7fca3e23932cda2abe3761ed5db5d0fee76b8fe2c82199b5b5be972692d` | `paper_results/` 各文件的仓库路径与 sha256 |
| `paper_results/canonical_matrix.csv` | `BstWPY/BM25-Wins-at-Scale` | 上游 | `9f00af03ef376bc581b872d864a5b89219d1c8784210cfc68a4e45c7e51c4d71` | 各方法各档指标矩阵（combined / correctness / completeness / doc_recall） |
| `paper_results/canonical_ci.csv` | `BstWPY/BM25-Wins-at-Scale` | 上游 | `23fb3c08f7172fa58f3530f835d285bc29785daae9ae05eb6a2c3b2249f33781` | 各方法各档 bootstrap 置信区间 |
| `paper_results/judge_topk10_allmethods_summary.json` | `BstWPY/BM25-Wins-at-Scale` | 上游 | `0abfb3d13dfdf2efc8acbc4dacaa588ea0376d9823c3fd9247620a1eb11b817a` | topk10 各方法 summary（correctness / completeness / combined / doc_recall） |
| `paper_results/judge_official.py.txt` | `BstWPY/BM25-Wins-at-Scale` | 上游 | `00038a3d91f6d667ba2ab0386149a7c47cc63523961166ed325df87ec4f2fd59` | 论文官方 judge 脚本副本 |

sha256 用 `sha256sum` 现算得出。
