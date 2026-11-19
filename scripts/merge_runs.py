#!/usr/bin/env python3
"""
把同一配置分段跑的几次运行合并成一个分数。

用法示例：
    python scripts/merge_runs.py output/sag2/<run-first100> output/sag2/<run-last100> \\
        --dataset musique --json output/sag2/<merged>.json

    python scripts/merge_runs.py --base output/sag2/<run-full> output/sag2/<run-rerun> \\
        --out-details output/sag2/<merged>/details.jsonl

每个输入可以是两种之一：
  - 运行目录：读 `<run>/<dataset>/details.jsonl`；
  - 一个 details.jsonl 文件（例如本脚本 `--out-details` 或 `run_sag2_badcase.py` 写出的）。

`run_sag2_badcase.py` 写出的 `sag2_badcase.jsonl` 不能当输入：它一行是一个没召回的 gold，
全部 gold 都召回的题不在里面。传入这种文件时报错。

合并按 `dataset_sample_id` 进行，不看 `question_index`。同一题出现在多个输入里时报错；
传 `--prefer-last` 时取命令行里排在后面的那个输入。传 `--base` 时，以它的逐题结果为底，
其余输入里出现的题覆盖它；其余输入之间的重复仍按上面的规则处理。

判断数、请求数、token 合计只统计合并后留下来的那些行，被覆盖掉的行不计入。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import fileio

USAGE_FIELDS = ("requests", "judgments", "input_tokens", "output_tokens")
METRIC_GROUPS = ("metrics", "all_evidence_metrics", "bm25_metrics")


def details_path(source: Path, dataset: str) -> Path:
    """输入是目录时返回其中的 details.jsonl，是文件时原样返回。"""
    source = Path(source)
    if source.is_dir():
        path = source / dataset / "details.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"运行目录里没有 {dataset}/details.jsonl：{source}")
        return path
    if not source.is_file():
        raise FileNotFoundError(f"找不到输入：{source}")
    return source


def load_rows(source: Path, dataset: str = "musique") -> List[Dict[str, Any]]:
    """读一个输入的逐题结果，一题一行。同一输入内题目 id 重复时报错。"""
    path = details_path(source, dataset)
    rows = fileio.read_jsonl(path)
    if any("hop_metrics" in row and "metrics" not in row for row in rows):
        raise ValueError(
            f"{path} 一行是一个没召回的 gold（sag2_badcase.jsonl 的格式），不是一题一行的"
            "逐题结果；请改用 run_sag2_badcase.py 写出的 details.jsonl"
        )
    seen = set()
    for row in rows:
        sample_id = row.get("dataset_sample_id")
        if sample_id is None:
            raise ValueError(f"{path} 里有一行没有 dataset_sample_id，无法按题目 id 合并")
        if sample_id in seen:
            raise ValueError(f"{path} 里题目 {sample_id} 出现了不止一次")
        seen.add(sample_id)
    return rows


def rows_by_id(source: Path, dataset: str = "musique") -> Dict[str, Dict[str, Any]]:
    return {row["dataset_sample_id"]: row for row in load_rows(source, dataset)}


def metric_value(row: Dict[str, Any], name: str) -> float:
    """按指标名取一题的值：Recall@k 在 metrics 里，AllEvidence@k 在 all_evidence_metrics 里。"""
    for group in ("metrics", "all_evidence_metrics"):
        values = row.get(group) or {}
        if name in values:
            return float(values[name])
    raise KeyError(f"题目 {row.get('dataset_sample_id')} 没有指标 {name}")


def merge_rows(
    sources: Sequence[Path],
    *,
    dataset: str = "musique",
    base: Path | None = None,
    prefer_last: bool = False,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """返回 (合并后的逐题行, 每个输入的统计)。行按 question_index、题目 id 排序。"""
    merged: Dict[str, Dict[str, Any]] = {}
    owner: Dict[str, int] = {}
    report: List[Dict[str, Any]] = []
    base_ids: set = set()
    if base is not None:
        base_rows = rows_by_id(base, dataset)
        base_ids = set(base_rows)
        merged.update(base_rows)
        report.append({"source": str(base), "role": "base", "questions": len(base_rows)})
    for position, source in enumerate(sources):
        rows = rows_by_id(source, dataset)
        repeated = sorted(sample_id for sample_id in rows if sample_id in owner)
        if repeated and not prefer_last:
            raise ValueError(
                f"{len(repeated)} 道题同时出现在 {sources[owner[repeated[0]]]} 和 {source} 里"
                f"（例如 {repeated[0]}）；确认要以后一个为准时传 --prefer-last"
            )
        for sample_id, row in rows.items():
            merged[sample_id] = row
            owner[sample_id] = position
        report.append(
            {
                "source": str(source),
                "role": "run",
                "questions": len(rows),
                "replaced_base_questions": len(base_ids.intersection(rows)),
                "replaced_earlier_run_questions": len(repeated),
            }
        )
    for entry in report:
        if entry["role"] == "base":
            entry["kept_questions"] = sum(1 for sample_id in base_ids if sample_id not in owner)
    for position, entry in enumerate(e for e in report if e["role"] == "run"):
        entry["kept_questions"] = sum(1 for value in owner.values() if value == position)
    ordered = sorted(
        merged.values(),
        key=lambda row: (
            row.get("question_index") is None,
            row.get("question_index") or 0,
            str(row["dataset_sample_id"]),
        ),
    )
    return ordered, report


def mean_metrics(rows: Iterable[Dict[str, Any]], group: str) -> Dict[str, float]:
    """对一组指标逐个求均值。有的行缺这一组时报错，不把缺的当 0。"""
    rows = list(rows)
    present = [row for row in rows if row.get(group)]
    if not present:
        return {}
    if len(present) != len(rows):
        missing = next(row for row in rows if not row.get(group))
        raise ValueError(
            f"{len(rows) - len(present)} 道题没有 {group}（例如 {missing['dataset_sample_id']}），"
            "无法求均值"
        )
    names = list(present[0][group])
    return {name: sum(float(row[group][name]) for row in rows) / len(rows) for name in names}


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """合并后的题数、各组指标均值、JEV 用量合计。"""
    if not rows:
        raise ValueError("没有可合并的题")
    summary: Dict[str, Any] = {"question_count": len(rows)}
    for group in METRIC_GROUPS:
        values = mean_metrics(rows, group)
        if values:
            summary[group] = values
    for field in USAGE_FIELDS:
        summary[field] = sum((row.get("jev_usage") or {}).get(field) or 0 for row in rows)
    return summary


def format_summary(summary: Dict[str, Any]) -> str:
    lines = [f"题数: {summary['question_count']}"]
    for entry in summary.get("sources", []):
        role = "底" if entry["role"] == "base" else "输入"
        lines.append(
            f"  {role} {entry['source']}: 共 {entry['questions']} 题，"
            f"合并后保留 {entry['kept_questions']} 题"
        )
    for group, label in (
        ("metrics", "Recall"),
        ("all_evidence_metrics", "AllEvidence"),
        ("bm25_metrics", "BM25 Recall"),
    ):
        if group in summary:
            text = "  ".join(f"{name}={value * 100:.2f}" for name, value in summary[group].items())
            lines.append(f"{label}（百分数）: {text}")
    lines.append(
        f"请求数: {summary['requests']}  判断数: {summary['judgments']}  "
        f"输入 token: {summary['input_tokens']}  输出 token: {summary['output_tokens']}"
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="按题目 id 合并几次运行的逐题结果，输出合并后的分数与 JEV 用量合计。",
    )
    parser.add_argument(
        "runs",
        nargs="*",
        type=Path,
        help="运行目录或 details.jsonl 文件，可以给多个",
    )
    parser.add_argument("--dataset", default="musique", help="数据集名（默认 musique）")
    parser.add_argument(
        "--base",
        type=Path,
        default=None,
        help="以这次运行的逐题结果为底，其余输入里出现的题覆盖它",
    )
    parser.add_argument(
        "--prefer-last",
        action="store_true",
        help="同一题出现在多个输入里时不报错，取命令行里排在后面的那个",
    )
    parser.add_argument("--json", type=Path, default=None, help="把输出内容写成 JSON 文件")
    parser.add_argument(
        "--out-details", type=Path, default=None, help="写出合并后的 details.jsonl"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> Dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.runs and args.base is None:
        parser.error("至少给一个运行目录，或传 --base")
    rows, report = merge_rows(
        args.runs, dataset=args.dataset, base=args.base, prefer_last=args.prefer_last
    )
    summary = summarize(rows)
    summary = {"dataset": args.dataset, "sources": report, **summary}
    print(format_summary(summary))
    if args.json:
        fileio.write_json(args.json, summary, trailing_newline=True)
    if args.out_details:
        fileio.write_jsonl(args.out_details, rows)
    return summary


if __name__ == "__main__":
    main()
