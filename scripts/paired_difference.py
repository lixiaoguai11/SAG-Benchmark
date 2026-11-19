#!/usr/bin/env python3
"""
两次运行的同题差值与 bootstrap 95% 区间。

用法示例：
    python scripts/paired_difference.py --a output/sag2/<run-a> --b output/sag2/<run-b> \\
        --dataset musique --resamples 5000 --seed 0

`--a`、`--b` 可以是运行目录，也可以是 `merge_runs.py --out-details` 写出的 details.jsonl。
两边按 `dataset_sample_id` 对齐；题目集合不一致时报错，并列出各自多出的题数。

对每个指标输出（均值与差值的单位都是百分点）：
  - a 均值、b 均值；
  - b − a 的同题差值的均值；
  - 百分位 bootstrap 95% 区间：把逐题差值有放回地重采样 `--resamples` 次，每次取均值，
    取这些均值的 2.5 与 97.5 百分位（相邻两个值之间线性插值）；
  - b 高于 a、低于 a、相同的题数。

每个指标各自用 `--seed` 新建一个随机数发生器，所以结果与指标的先后顺序无关。
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence

import fileio
from merge_runs import metric_value, rows_by_id

DEFAULT_METRICS = ("Recall@1", "Recall@2", "Recall@5", "Recall@10", "AllEvidence@10")
DEFAULT_RESAMPLES = 5000
DEFAULT_SEED = 0


def percentile(ordered: Sequence[float], fraction: float) -> float:
    """已排好序的数列在 fraction（0–1）处的值，相邻两个值之间线性插值。"""
    if not ordered:
        raise ValueError("空数列没有百分位")
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def bootstrap_interval(
    differences: Sequence[float],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """逐题差值的均值的百分位 bootstrap 区间。"""
    if resamples < 1:
        raise ValueError("重采样次数至少为 1")
    rng = random.Random(seed)
    values = list(differences)
    n = len(values)
    if n == 0:
        raise ValueError("没有逐题差值，无法计算 bootstrap 区间")
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    tail = (1 - confidence) / 2
    return percentile(means, tail), percentile(means, 1 - tail)


def paired_summary(
    a_values: Sequence[float],
    b_values: Sequence[float],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """两列同题数值（0–1）的均值、b − a 差值与区间，单位换成百分点。"""
    if len(a_values) != len(b_values):
        raise ValueError("两列数值的题数不同")
    if not a_values:
        raise ValueError("没有可比较的题")
    n = len(a_values)
    differences = [b - a for a, b in zip(a_values, b_values)]
    low, high = bootstrap_interval(differences, resamples=resamples, seed=seed)
    return {
        "questions": n,
        "mean_a": sum(a_values) / n * 100,
        "mean_b": sum(b_values) / n * 100,
        "difference": sum(differences) / n * 100,
        "ci_low": low * 100,
        "ci_high": high * 100,
        "improved": sum(1 for d in differences if d > 0),
        "worsened": sum(1 for d in differences if d < 0),
        "unchanged": sum(1 for d in differences if d == 0),
    }


def align(
    a_rows: Dict[str, Dict[str, Any]], b_rows: Dict[str, Dict[str, Any]]
) -> List[str]:
    """返回两边共有的题目 id（排序后）。两边题目集合不一致时报错。"""
    only_a = set(a_rows) - set(b_rows)
    only_b = set(b_rows) - set(a_rows)
    if only_a or only_b:
        raise ValueError(
            f"两边题目集合不一致：a 多出 {len(only_a)} 题，b 多出 {len(only_b)} 题，"
            f"共有 {len(set(a_rows) & set(b_rows))} 题"
        )
    return sorted(a_rows)


def compare_rows(
    a_rows: Dict[str, Dict[str, Any]],
    b_rows: Dict[str, Dict[str, Any]],
    metrics: Sequence[str] = DEFAULT_METRICS,
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Dict[str, Any]]:
    """对每个指标做同题比较。"""
    ids = align(a_rows, b_rows)
    return {
        name: paired_summary(
            [metric_value(a_rows[i], name) for i in ids],
            [metric_value(b_rows[i], name) for i in ids],
            resamples=resamples,
            seed=seed,
        )
        for name in metrics
    }


def format_table(result: Dict[str, Dict[str, Any]]) -> str:
    header = (
        f"{'指标':<16}{'a 均值':>9}{'b 均值':>9}{'b-a':>9}{'95% 区间':>20}"
        f"{'升':>6}{'降':>6}{'不变':>6}"
    )
    lines = [header]
    for name, row in result.items():
        interval = f"[{row['ci_low']:+.2f}, {row['ci_high']:+.2f}]"
        lines.append(
            f"{name:<18}{row['mean_a']:>9.2f}{row['mean_b']:>9.2f}{row['difference']:>+9.2f}"
            f"{interval:>22}{row['improved']:>7}{row['worsened']:>7}{row['unchanged']:>8}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="两次运行按题目 id 对齐，输出各指标的同题差值（b − a，百分点）与 "
        "bootstrap 95% 区间。",
    )
    parser.add_argument("--a", type=Path, required=True, help="运行目录或 details.jsonl 文件")
    parser.add_argument("--b", type=Path, required=True, help="运行目录或 details.jsonl 文件")
    parser.add_argument("--dataset", default="musique", help="数据集名（默认 musique）")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(DEFAULT_METRICS),
        help="要比较的指标名（默认 %(default)s）",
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
    result = compare_rows(
        rows_by_id(args.a, args.dataset),
        rows_by_id(args.b, args.dataset),
        args.metrics,
        resamples=args.resamples,
        seed=args.seed,
    )
    output = {
        "a": str(args.a),
        "b": str(args.b),
        "dataset": args.dataset,
        "resamples": args.resamples,
        "seed": args.seed,
        "unit": "percentage_points",
        "metrics": result,
    }
    print(f"a = {args.a}\nb = {args.b}\n题数 = {next(iter(result.values()))['questions']}")
    print(format_table(result))
    if args.json:
        fileio.write_json(args.json, output, trailing_newline=True)
    return output


if __name__ == "__main__":
    main()
