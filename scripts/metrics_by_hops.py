#!/usr/bin/env python3
"""
按题目跳数拆分 Recall@k。

用法示例：
    python scripts/metrics_by_hops.py output/sag2/<run-a> output/sag2/<run-b> \\
        --dataset musique --k 10

跳数从题目文件 `<dataset-dir>/<dataset>.json` 读：MuSiQue 的题目 id 以 `2hop`、`3hop`、
`4hop` 开头，开头的数字就是跳数。题目 id 没有这种开头的数据集没有跳数信息，脚本会报错。

输出每个跳数的题数与各运行的 Recall@k（百分数）。恰好传两个运行时，再输出每个跳数上
第二个减第一个的同题差值与 bootstrap 95% 区间（算法见 `paired_difference.py`），
此时要求两个运行的题目集合相同。
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence

import fileio
from merge_runs import metric_value, rows_by_id
from paired_difference import DEFAULT_RESAMPLES, DEFAULT_SEED, align, paired_summary
from sag2_common import DEFAULT_DATASET_DIR

HOP_PREFIX = re.compile(r"^(\d+)hop")


def hops_from_id(sample_id: str) -> int | None:
    match = HOP_PREFIX.match(str(sample_id))
    return int(match.group(1)) if match else None


def load_hops(dataset: str, dataset_dir: Path) -> Dict[str, int]:
    """题目 id -> 跳数。题目文件里有题目读不出跳数时报错。"""
    path = Path(dataset_dir) / f"{dataset}.json"
    if not path.is_file():
        raise FileNotFoundError(f"找不到题目文件：{path}")
    hops: Dict[str, int] = {}
    without = 0
    for sample in fileio.read_json(path):
        sample_id = sample.get("id", sample.get("_id"))
        value = hops_from_id(sample_id)
        if value is None:
            without += 1
        else:
            hops[sample_id] = value
    if without:
        raise ValueError(
            f"{path} 有 {without} 道题的 id 不以「数字+hop」开头，读不出跳数；"
            "这个脚本只适用于题目 id 带跳数前缀的数据集（如 musique）"
        )
    return hops


def group_by_hops(
    rows: Dict[str, Dict[str, Any]], hops: Dict[str, int]
) -> Dict[int, List[str]]:
    """跳数 -> 这次运行里属于该跳数的题目 id（排序后）。"""
    unknown = [sample_id for sample_id in rows if sample_id not in hops]
    if unknown:
        raise ValueError(
            f"运行结果里有 {len(unknown)} 道题不在题目文件里（例如 {unknown[0]}）"
        )
    groups: Dict[int, List[str]] = {}
    for sample_id in sorted(rows):
        groups.setdefault(hops[sample_id], []).append(sample_id)
    return dict(sorted(groups.items()))


def split_by_hops(
    runs: Sequence[Dict[str, Dict[str, Any]]],
    hops: Dict[str, int],
    k_list: Sequence[int] = (10,),
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """runs 是若干个「题目 id -> 逐题行」。返回按跳数拆分的结果。"""
    metrics = [f"Recall@{k}" for k in k_list]
    per_run = []
    for position, rows in enumerate(runs):
        if not rows:
            raise ValueError(f"第 {position + 1} 个运行的逐题结果是空的，没有可统计的题")
        groups = group_by_hops(rows, hops)
        groups_with_all = {**{str(h): ids for h, ids in groups.items()}, "all": sorted(rows)}
        per_run.append(
            {
                label: {
                    "questions": len(ids),
                    **{
                        name: sum(metric_value(rows[i], name) for i in ids) / len(ids) * 100
                        for name in metrics
                    },
                }
                for label, ids in groups_with_all.items()
            }
        )
    result: Dict[str, Any] = {"metrics": metrics, "runs": per_run}
    if len(runs) == 2:
        first, second = runs
        ids = align(first, second)
        groups = group_by_hops(first, hops)
        groups_with_all = {**{str(h): members for h, members in groups.items()}, "all": ids}
        result["paired_difference"] = {
            label: {
                name: paired_summary(
                    [metric_value(first[i], name) for i in members],
                    [metric_value(second[i], name) for i in members],
                    resamples=resamples,
                    seed=seed,
                )
                for name in metrics
            }
            for label, members in groups_with_all.items()
        }
    return result


def format_result(result: Dict[str, Any], names: Sequence[str]) -> str:
    lines = []
    for position, (name, table) in enumerate(zip(names, result["runs"])):
        lines.append(f"运行 {position + 1}: {name}")
        lines.append(f"  {'跳数':<6}{'题数':>6}" + "".join(f"{m:>12}" for m in result["metrics"]))
        for label, row in table.items():
            lines.append(
                f"  {label:<8}{row['questions']:>8}"
                + "".join(f"{row[m]:>12.2f}" for m in result["metrics"])
            )
    if "paired_difference" in result:
        lines.append("同题差值（运行 2 − 运行 1，百分点）与 bootstrap 95% 区间")
        for label, by_metric in result["paired_difference"].items():
            for metric, row in by_metric.items():
                lines.append(
                    f"  {label:<6}{metric:<12}题数 {row['questions']:>5}  "
                    f"差值 {row['difference']:+.2f}  "
                    f"区间 [{row['ci_low']:+.2f}, {row['ci_high']:+.2f}]  "
                    f"升 {row['improved']} 降 {row['worsened']} 不变 {row['unchanged']}"
                )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="按题目跳数拆分 Recall@k；传两个运行时附带每个跳数上的同题差值与区间。",
    )
    parser.add_argument(
        "runs", nargs="+", type=Path, help="运行目录或 details.jsonl 文件，可以给多个"
    )
    parser.add_argument("--dataset", default="musique", help="数据集名（默认 musique）")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="题目文件所在目录（默认仓库的 dataset/）",
    )
    parser.add_argument(
        "--k", type=int, nargs="+", default=[10], help="Recall@k 的 k，可以给多个（默认 10）"
    )
    parser.add_argument(
        "--resamples", type=int, default=DEFAULT_RESAMPLES, help="重采样次数（默认 %(default)s）"
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="随机数种子（默认 %(default)s）"
    )
    parser.add_argument("--json", type=Path, default=None, help="把输出内容写成 JSON 文件")
    return parser


def main(argv: Sequence[str] | None = None) -> Dict[str, Any]:
    args = build_parser().parse_args(argv)
    hops = load_hops(args.dataset, args.dataset_dir)
    runs = [rows_by_id(run, args.dataset) for run in args.runs]
    result = split_by_hops(runs, hops, args.k, resamples=args.resamples, seed=args.seed)
    names = [str(run) for run in args.runs]
    output = {"dataset": args.dataset, "run_paths": names, **result}
    print(format_result(result, names))
    if args.json:
        fileio.write_json(args.json, output, trailing_newline=True)
    return output


if __name__ == "__main__":
    main()
