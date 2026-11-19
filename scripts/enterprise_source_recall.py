#!/usr/bin/env python3
"""
企业数据集：按标准证据文档的来源把题分成四类，报文档级 R@10 与片段级 R@1/2/5/10。

用法示例：
    python scripts/enterprise_source_recall.py output/enterprise/<tier>/evaluation \\
        --index-summary output/enterprise/<tier>/index/summary.json \\
        --json output/enterprise/<tier>/source_recall.json

同时给出 SAG2 的最终结果和同一索引上第 0 轮纯 BM25 的结果。没有标准证据文档的题不计入。

题的分类（按该题标准证据文档的来源集合）：
  - chat：全部来自 slack、gmail、fireflies；
  - prose：全部来自 confluence、jira、linear、google_drive、hubspot；
  - github：至少一个来自 github；
  - mixed：其余。

来源从哪里读：
  - 默认读评测目录里的 `questions.json`（`run_enterprise.py` 写出的题目副本），用每题的
    `source_types` 字段，它列出该题标准证据文档涉及的来源；`--questions` 可换成别的题目
    文件（JSON 数组或 JSONL）。
  - 传 `--doc-sources` 时改为逐个标准证据文档查来源。文件可以是 JSON 对象
    （文档 id -> 来源）、JSON 数组 / JSONL（每行含 `dsid` 或 `source_id`，以及 `source`），
    或带 `dsid`、`source` 两列的 parquet（需要安装 pyarrow）。查不到来源的文档记作
    other，所在的题不会归入 chat 或 prose。

两种召回的算法（分母都是该题标准证据文档数）：
  - 文档级 R@10：把排名里的片段按所属文档去重，取前 10 个不同的文档，算其中标准证据
    文档的占比。直接用 qst_*.json 的 `candidates`（SAG2）与 `baseline`（BM25），这两个
    列表在评测时已经按文档去重并截到 10 个。
  - 片段级 R@k：不去重，取排名前 k 个片段，算它们所属文档覆盖的标准证据文档占比。
    片段排名取自 qst_*.json 的 trace：BM25 用第 0 轮记录的候选顺序，SAG2 用最后一轮
    判分后的排序。trace 只记片段所属文档的整数编号，要换成文档 id 需要索引的文档清单
    `documents.jsonl`（每行含 `document_id` 与 `source_id`）：用 `--documents-manifest`
    直接给，或用 `--index-summary` 给索引的 summary.json（先找它旁边的 documents.jsonl，
    没有再用其中 `documents_manifest` 字段指向的文件）。后一种文件每行是 `dsid`、`path`、
    `sha256`，没有编号，按行号（从 1 起）作文档编号。两个参数都不给时只输出文档级。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import fileio

CHAT_SOURCES = frozenset({"slack", "gmail", "fireflies"})
PROSE_SOURCES = frozenset({"confluence", "jira", "linear", "google_drive", "hubspot"})
CATEGORIES = ("chat", "prose", "github", "mixed")
K_LIST = (1, 2, 5, 10)
DOC_TOP = 10
UNKNOWN_SOURCE = "other"


def classify(sources: Iterable[str]) -> str:
    """由一题标准证据文档的来源集合得到类别。"""
    sources = set(sources)
    if sources and sources <= CHAT_SOURCES:
        return "chat"
    if sources and sources <= PROSE_SOURCES:
        return "prose"
    if "github" in sources:
        return "github"
    return "mixed"


def _read_rows(path: Path) -> Any:
    return fileio.read_jsonl(path) if path.suffix == ".jsonl" else fileio.read_json(path)


def load_question_sources(path: Path) -> Dict[str, List[str]]:
    """题号 -> 题目文件里的 source_types。"""
    sources = {}
    for row in _read_rows(Path(path)):
        if "source_types" not in row:
            raise ValueError(
                f"{path} 里题目 {row.get('question_id')} 没有 source_types 字段；"
                "请改用 --doc-sources 提供每个文档的来源"
            )
        sources[row["question_id"]] = list(row["source_types"])
    return sources


def load_document_sources(path: Path) -> Dict[str, str]:
    """文档 id -> 来源。"""
    path = Path(path)
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as parquet
        except ImportError as error:
            raise RuntimeError("读 parquet 需要安装 pyarrow（项目的 parquet 可选依赖）") from error
        mapping = {}
        for batch in parquet.ParquetFile(path).iter_batches(
            batch_size=4096, columns=["dsid", "source"]
        ):
            for row in batch.to_pylist():
                mapping[row["dsid"]] = row["source"]
        return mapping
    data = _read_rows(path)
    if isinstance(data, dict):
        return {str(key): value for key, value in data.items()}
    mapping = {}
    for row in data:
        key = row.get("dsid", row.get("source_id"))
        if key is None or "source" not in row:
            raise ValueError(f"{path} 的每行都要有 dsid（或 source_id）和 source")
        mapping[key] = row["source"]
    return mapping


def manifest_path(index_summary: Path) -> Path:
    """由索引的 summary.json 找到文档清单。"""
    index_summary = Path(index_summary)
    sibling = index_summary.with_name("documents.jsonl")
    if sibling.is_file():
        return sibling
    recorded = fileio.read_json(index_summary).get("documents_manifest")
    if recorded and Path(recorded).is_file():
        return Path(recorded)
    raise FileNotFoundError(
        f"{index_summary} 旁边没有 documents.jsonl，它的 documents_manifest 字段也没有指向"
        "存在的文件；请用 --documents-manifest 直接给文档清单"
    )


def load_manifest(path: Path) -> Dict[int, str]:
    """索引里的文档编号 -> 文档 id。

    两种清单都能读：索引目录里的 documents.jsonl 每行有 `document_id` 与 `source_id`；
    建索引时用 `--documents-jsonl` 给的清单每行是 `dsid`、`path`、`sha256`，没有编号，
    这时按行号（从 1 起）作文档编号、`dsid` 作文档 id，与建索引时的编号顺序相同。
    """
    path = Path(path)
    mapping: Dict[int, str] = {}
    for line_number, row in enumerate(fileio.read_jsonl(path), 1):
        if "document_id" in row:
            if "source_id" not in row:
                raise ValueError(f"{path} 第 {line_number} 行有 document_id 但没有 source_id")
            mapping[row["document_id"]] = row["source_id"]
        elif "dsid" in row:
            mapping[line_number] = row["dsid"]
        else:
            raise ValueError(
                f"{path} 第 {line_number} 行既没有 document_id / source_id，也没有 dsid"
            )
    return mapping


def recall(gold: set, ranked_source_ids: Sequence[str], k: int) -> float:
    return len(gold.intersection(ranked_source_ids[:k])) / len(gold)


def unique_in_order(values: Iterable[Any]) -> List[Any]:
    return list(dict.fromkeys(values))


def chunk_rankings(trace: Sequence[Dict[str, Any]]) -> Dict[str, List[int]]:
    """由 trace 得到两种排名里各片段所属的文档编号（按名次，不去重）。

    bm25：第 0 轮检索记录的候选顺序；sag2：最后一轮判分后的排序。
    """
    document_of: Dict[int, int] = {}
    first = None
    last_scores = None
    for entry in trace:
        if entry["stage"] == "jev":
            last_scores = entry["scores"]
            continue
        document_of.update(zip(entry["candidate_ids"], entry["candidate_document_ids"]))
        if entry["hop"] == 0:
            first = entry
    rankings: Dict[str, List[int]] = {}
    if first is not None:
        rankings["bm25"] = list(first["candidate_document_ids"])
    if last_scores is not None:
        rankings["sag2"] = [document_of[item["id"]] for item in last_scores]
    return rankings


def question_metrics(
    question: Dict[str, Any], manifest: Dict[int, str] | None = None
) -> Dict[str, Dict[str, float]]:
    """一题两种方法的文档级 R@10 与（给了文档清单时）片段级 R@k。"""
    gold = set(question["gold_document_ids"])
    result: Dict[str, Dict[str, float]] = {}
    for method, field in (("sag2", "candidates"), ("bm25", "baseline")):
        documents = unique_in_order(row["source_id"] for row in question[field])
        result[method] = {f"doc_Recall@{DOC_TOP}": recall(gold, documents, DOC_TOP)}
    if manifest is not None:
        rankings = chunk_rankings(question["trace"])
        for method in ("sag2", "bm25"):
            source_ids = [manifest[document] for document in rankings.get(method, [])]
            for k in K_LIST:
                result[method][f"chunk_Recall@{k}"] = recall(gold, source_ids, k)
    return result


def load_questions(eval_dir: Path) -> List[Dict[str, Any]]:
    paths = sorted(
        path for path in Path(eval_dir).glob("qst_*.json") if not path.name.endswith(".error.json")
    )
    if not paths:
        raise FileNotFoundError(f"评测目录里没有 qst_*.json：{eval_dir}")
    return [fileio.read_json(path) for path in paths]


def source_recall(
    questions: Sequence[Dict[str, Any]],
    *,
    question_sources: Dict[str, List[str]] | None = None,
    document_sources: Dict[str, str] | None = None,
    manifest: Dict[int, str] | None = None,
) -> Dict[str, Any]:
    """按来源分类汇总。question_sources 与 document_sources 至少给一个，后者优先。"""
    if question_sources is None and document_sources is None:
        raise ValueError("需要题目的 source_types 或文档来源表，二者至少给一个")
    per_category: Dict[str, List[Dict[str, Dict[str, float]]]] = {
        name: [] for name in CATEGORIES
    }
    unlabeled = 0
    without_source = 0
    for question in questions:
        gold = question["gold_document_ids"]
        if not gold:
            unlabeled += 1
            continue
        if document_sources is not None:
            without_source += sum(1 for document in gold if document not in document_sources)
            sources = {document_sources.get(document, UNKNOWN_SOURCE) for document in gold}
        else:
            if question["question_id"] not in question_sources:
                raise ValueError(f"题目文件里没有 {question['question_id']}")
            sources = set(question_sources[question["question_id"]])
        per_category[classify(sources)].append(question_metrics(question, manifest))

    def average(items: Sequence[Dict[str, Dict[str, float]]]) -> Dict[str, Any]:
        row: Dict[str, Any] = {"questions": len(items)}
        for method in ("sag2", "bm25"):
            row[method] = (
                {name: sum(item[method][name] for item in items) / len(items) for name in items[0][method]}
                if items
                else {}
            )
        return row

    everything = [item for items in per_category.values() for item in items]
    return {
        "source_field": "document_sources" if document_sources is not None else "source_types",
        "chunk_level": manifest is not None,
        "labeled_questions": len(everything),
        "unlabeled_questions_skipped": unlabeled,
        "gold_documents_without_source": without_source,
        "categories": {
            **{name: average(per_category[name]) for name in CATEGORIES},
            "all": average(everything),
        },
    }


def format_result(result: Dict[str, Any]) -> str:
    names = [f"doc_Recall@{DOC_TOP}"]
    if result["chunk_level"]:
        names += [f"chunk_Recall@{k}" for k in K_LIST]
    lines = [
        f"有标准证据文档的题: {result['labeled_questions']}  "
        f"没有标准证据文档、未计入的题: {result['unlabeled_questions_skipped']}",
        "数值为百分数；doc = 文档级，chunk = 片段级",
        f"{'类别':<8}{'题数':>5}  {'方法':<6}" + "".join(f"{name:>17}" for name in names),
    ]
    for category, row in result["categories"].items():
        for method in ("sag2", "bm25"):
            values = "".join(
                f"{row[method][name] * 100:>17.2f}" if row[method] else f"{'无':>17}"
                for name in names
            )
            lines.append(f"{category:<10}{row['questions']:>7}  {method:<8}{values}")
    if not result["chunk_level"]:
        lines.append("未给文档清单，只输出文档级；片段级需要 --index-summary 或 --documents-manifest")
    if result["gold_documents_without_source"]:
        lines.append(f"查不到来源的标准证据文档数: {result['gold_documents_without_source']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="企业数据集按标准证据文档的来源把题分成 chat / prose / github / mixed，"
        "输出 SAG2 与第 0 轮 BM25 的文档级 R@10 和片段级 R@1/2/5/10。",
    )
    parser.add_argument("eval_dir", type=Path, help="评测目录（含 qst_*.json）")
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="带 source_types 字段的题目文件（默认用评测目录里的 questions.json）",
    )
    parser.add_argument(
        "--doc-sources",
        type=Path,
        default=None,
        help="文档 id 到来源的对照表（JSON、JSONL 或 parquet）；给了就逐个文档查来源",
    )
    parser.add_argument(
        "--index-summary",
        type=Path,
        default=None,
        help="索引的 summary.json，用来找文档清单 documents.jsonl（算片段级召回要用）",
    )
    parser.add_argument(
        "--documents-manifest",
        type=Path,
        default=None,
        help="直接给文档清单 documents.jsonl（每行含 document_id 与 source_id）",
    )
    parser.add_argument("--json", type=Path, default=None, help="把输出内容写成 JSON 文件")
    return parser


def main(argv: Sequence[str] | None = None) -> Dict[str, Any]:
    args = build_parser().parse_args(argv)
    manifest = None
    if args.documents_manifest is not None:
        manifest = load_manifest(args.documents_manifest)
    elif args.index_summary is not None:
        manifest = load_manifest(manifest_path(args.index_summary))
    document_sources = question_sources = None
    if args.doc_sources is not None:
        document_sources = load_document_sources(args.doc_sources)
    else:
        questions_path = args.questions or args.eval_dir / "questions.json"
        if not questions_path.is_file():
            raise FileNotFoundError(
                f"找不到题目文件 {questions_path}；用 --questions 或 --doc-sources 提供来源"
            )
        question_sources = load_question_sources(questions_path)
    result = source_recall(
        load_questions(args.eval_dir),
        question_sources=question_sources,
        document_sources=document_sources,
        manifest=manifest,
    )
    output = {"eval_dir": str(args.eval_dir), **result}
    print(format_result(result))
    if args.json:
        fileio.write_json(args.json, output, trailing_newline=True)
    return output


if __name__ == "__main__":
    main()
