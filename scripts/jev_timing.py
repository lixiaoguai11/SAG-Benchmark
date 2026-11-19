#!/usr/bin/env python3
"""
耗时的实测值、换算参数和换算值。

用法示例：
    python scripts/jev_timing.py musique output/sag2/<run> --local-median 0.049
    python scripts/jev_timing.py enterprise output/enterprise/<tier>/evaluation \\
        output/enterprise/<tier>/evaluation_unlabeled
    python scripts/jev_timing.py formula --input-tokens 103031322 --requests 2999 \\
        --questions 1000 --local-median 0.049

换算公式
--------
- 单次 JEV 请求平均耗时 μ(N) = 0.00624075·N + 260.519 毫秒，N 为该请求的实际输入
  token 数。这条直线由并发 10 下两组实测均值 (21499.7 token, 394.6933 ms) 与
  (37738.7 token, 496.0368 ms) 连成。
- 单次请求耗时的标准差 σ(N) = max(309.7907 − 0.00771606·N, 30) 毫秒。
- 每题 JEV 耗时 = 该题各次成功请求 μ 之和；每题 JEV 均值 = 各题平均；
  整批 JEV 耗时 = 各题之和 ÷ 并发数（默认 10）。
- 每题本地步骤耗时 O_q（企业数据集）= elapsed_ms/1000 − J_q − F_q，其中 J_q 是该题
  成功请求实测 HTTP 秒数之和，F_q 是失败尝试秒数之和；当 J_q + F_q > elapsed 时只减
  J_q。取各题 O_q 的中位数 M。
- 端到端每题 = 每题 JEV 均值 + M；端到端整批 = 整批 JEV 耗时 + M·n ÷ 并发数。
- 因为 μ 是直线，Σμ = 0.00624075·ΣN + 260.519·R（R 为成功请求数），所以只要输入
  token 总数 ΣN 和请求数 R 即可。

四个系数是模块常量；不同判分服务的系数不同，可用 `--slope`、`--intercept` 覆盖直线的
两个系数。

三个子命令
----------
- `musique <run>...`：每个运行各输出一组。成功请求数与输入 token 取自 details.jsonl 每题
  `jev_usage.batches`；实测每题耗时取 `elapsed_ms`；实测整批墙钟取 metrics.json 的
  `wall_seconds_this_invocation`，这个字段只记最后一次启动，续跑过的运行会偏小。
  这类运行不保存逐次 HTTP 秒数，本地步骤中位数 M 要另行得到（见
  `replay_local_timing.py`），用 `--local-median` 传入后才输出端到端两项。
- `enterprise <eval_dir>...`：多个评测目录合并统计。每题读 `qst_*.json`，逐次 HTTP 尝试读
  `requests/<题号>/round_*/attempt_*.json`。同一 round 有多个 status=200 的尝试时取最后
  一个。实测整批墙钟 = 每个目录内「首个请求开始」到「最后一个请求结束」的跨度，再把各
  目录相加；请求开始时间 = finished_at − seconds。输出里的
  `questions_requests_exceed_elapsed` 是 J_q + F_q 超过 elapsed 的题数（这些题的 O_q 只
  减了 J_q）。续跑过的评测目录会使本地步骤耗时与整批墙钟有偏差：一题的 requests/ 里
  留有上一次启动的尝试，它们计入 J_q 与 F_q，而 `elapsed_ms` 只记该题最后一次执行；
  请求时间跨度则包含两次启动之间的停顿。
- `formula`：只按公式由 ΣN、R、n 算四个换算值，便于手算核对。
"""

from __future__ import annotations

import argparse
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

import fileio

# μ(N) = MEAN_SLOPE_MS_PER_TOKEN·N + MEAN_INTERCEPT_MS
MEAN_SLOPE_MS_PER_TOKEN = 0.00624075
MEAN_INTERCEPT_MS = 260.519
# σ(N) = max(STD_INTERCEPT_MS − STD_SLOPE_MS_PER_TOKEN·N, STD_FLOOR_MS)
STD_INTERCEPT_MS = 309.7907
STD_SLOPE_MS_PER_TOKEN = 0.00771606
STD_FLOOR_MS = 30.0
DEFAULT_CONCURRENCY = 10


def request_mean_ms(
    input_tokens: float,
    *,
    slope: float = MEAN_SLOPE_MS_PER_TOKEN,
    intercept: float = MEAN_INTERCEPT_MS,
) -> float:
    """输入 token 数为 input_tokens 的单次请求的平均耗时（毫秒）。"""
    return slope * input_tokens + intercept


def request_std_ms(input_tokens: float) -> float:
    """输入 token 数为 input_tokens 的单次请求耗时的标准差（毫秒）。"""
    return max(STD_INTERCEPT_MS - STD_SLOPE_MS_PER_TOKEN * input_tokens, STD_FLOOR_MS)


def converted_times(
    input_tokens: int,
    requests: int,
    questions: int,
    *,
    local_median: float | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    slope: float = MEAN_SLOPE_MS_PER_TOKEN,
    intercept: float = MEAN_INTERCEPT_MS,
) -> Dict[str, Any]:
    """由 ΣN、R、n 算换算值（秒）。没有 local_median 时不输出端到端两项。"""
    if questions <= 0:
        raise ValueError("题数必须大于 0")
    if concurrency <= 0:
        raise ValueError("并发数必须大于 0")
    total_seconds = (slope * input_tokens + intercept * requests) / 1000
    result: Dict[str, Any] = {
        "slope_ms_per_token": slope,
        "intercept_ms": intercept,
        "concurrency": concurrency,
        "jev_per_question_s": total_seconds / questions,
        "jev_batch_s": total_seconds / concurrency,
    }
    if local_median is not None:
        result["local_median_s"] = local_median
        result["end_to_end_per_question_s"] = result["jev_per_question_s"] + local_median
        result["end_to_end_batch_s"] = result["jev_batch_s"] + local_median * questions / concurrency
    return result


def _usage_totals(usage: Dict[str, Any]) -> tuple[int, int]:
    """一题的 (成功请求数, 输入 token 数)。有 batches 时逐个请求累加。"""
    batches = usage.get("batches")
    if batches:
        return len(batches), sum(batch["input_tokens"] for batch in batches)
    return usage.get("requests") or 0, usage.get("input_tokens") or 0


def musique_run(run: Path, dataset: str = "musique") -> Dict[str, Any]:
    """一次运行的实测值：题数、请求数、输入 token、每题耗时、整批墙钟、实际并发。"""
    directory = Path(run) / dataset
    details = directory / "details.jsonl"
    if not details.is_file():
        raise FileNotFoundError(f"运行目录里没有 {dataset}/details.jsonl：{run}")
    rows = fileio.read_jsonl(details)
    if not rows:
        raise ValueError(f"{details} 是空的")
    requests = input_tokens = 0
    for row in rows:
        count, tokens = _usage_totals(row.get("jev_usage") or {})
        requests += count
        input_tokens += tokens
    elapsed = [row["elapsed_ms"] / 1000 for row in rows]
    metrics_path = directory / "metrics.json"
    wall = (
        fileio.read_json(metrics_path).get("wall_seconds_this_invocation")
        if metrics_path.is_file()
        else None
    )
    return {
        "run": str(run),
        "questions": len(rows),
        "requests": requests,
        "input_tokens": input_tokens,
        "measured_per_question_mean_s": statistics.mean(elapsed),
        "measured_per_question_median_s": statistics.median(elapsed),
        "measured_elapsed_sum_s": sum(elapsed),
        "measured_wall_last_invocation_s": wall,
        "implied_concurrency": sum(elapsed) / wall if wall else None,
    }


def _question_attempts(directory: Path, question_id: str) -> Dict[str, Any]:
    """一题的 HTTP 尝试：成功请求秒数、成功 round 数、失败尝试秒数、各尝试的起止时刻。"""
    success_seconds = failed_seconds = 0.0
    success_rounds = 0
    starts: List[float] = []
    ends: List[float] = []
    for round_dir in sorted((directory / "requests" / question_id).glob("round_*")):
        attempts = [fileio.read_json(path) for path in sorted(round_dir.glob("attempt_*.json"))]
        successful = [attempt for attempt in attempts if attempt.get("status") == 200]
        if successful:
            success_seconds += successful[-1]["seconds"]
            success_rounds += 1
        failed_seconds += sum(
            attempt.get("seconds") or 0.0 for attempt in attempts if attempt.get("status") != 200
        )
        for attempt in attempts:
            if attempt.get("finished_at"):
                end = datetime.fromisoformat(attempt["finished_at"]).timestamp()
                ends.append(end)
                starts.append(end - (attempt.get("seconds") or 0.0))
    return {
        "success_seconds": success_seconds,
        "success_rounds": success_rounds,
        "failed_seconds": failed_seconds,
        "starts": starts,
        "ends": ends,
    }


def enterprise_directory(directory: Path) -> Dict[str, Any]:
    """一个评测目录的逐题记录与该目录的请求时间跨度。"""
    directory = Path(directory)
    paths = sorted(
        path for path in directory.glob("qst_*.json") if not path.name.endswith(".error.json")
    )
    if not paths:
        raise FileNotFoundError(f"评测目录里没有 qst_*.json：{directory}")
    if not (directory / "requests").is_dir():
        raise FileNotFoundError(f"评测目录里没有 requests/，无法读逐次 HTTP 尝试：{directory}")
    questions = []
    starts: List[float] = []
    ends: List[float] = []
    for path in paths:
        question = fileio.read_json(path)
        attempts = _question_attempts(directory, question["question_id"])
        starts.extend(attempts["starts"])
        ends.extend(attempts["ends"])
        elapsed = question["elapsed_ms"] / 1000
        jev, failed = attempts["success_seconds"], attempts["failed_seconds"]
        requests, input_tokens = _usage_totals(question.get("jev_usage") or {})
        questions.append(
            {
                "question_id": question["question_id"],
                "elapsed_s": elapsed,
                "jev_request_s": jev,
                "failed_attempt_s": failed,
                "local_s": elapsed - jev - failed if jev + failed <= elapsed else elapsed - jev,
                "requests_exceed_elapsed": jev + failed > elapsed,
                "requests": requests,
                "success_rounds": attempts["success_rounds"],
                "input_tokens": input_tokens,
            }
        )
    config_path = directory / "config.json"
    config = fileio.read_json(config_path) if config_path.is_file() else {}
    return {
        "directory": str(directory),
        "questions": questions,
        "span_s": max(ends) - min(starts) if ends else None,
        "run_concurrency": config.get("concurrency"),
    }


def enterprise_measured(directories: Sequence[Path]) -> Dict[str, Any]:
    """若干评测目录合并后的实测值与本地步骤中位数。"""
    loaded = [enterprise_directory(directory) for directory in directories]
    questions = [question for item in loaded for question in item["questions"]]
    ids = [question["question_id"] for question in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("同一题出现在多个评测目录里，不能合并统计")
    spans = [item["span_s"] for item in loaded]
    return {
        "directories": [
            {
                "directory": item["directory"],
                "questions": len(item["questions"]),
                "span_s": item["span_s"],
                "run_concurrency": item["run_concurrency"],
            }
            for item in loaded
        ],
        "questions": len(questions),
        "requests": sum(question["requests"] for question in questions),
        "successful_http_rounds": sum(question["success_rounds"] for question in questions),
        "input_tokens": sum(question["input_tokens"] for question in questions),
        "measured_jev_request_per_question_mean_s": statistics.mean(
            question["jev_request_s"] for question in questions
        ),
        "measured_per_question_mean_s": statistics.mean(
            question["elapsed_s"] for question in questions
        ),
        "measured_per_question_median_s": statistics.median(
            question["elapsed_s"] for question in questions
        ),
        "measured_wall_s": sum(spans) if all(span is not None for span in spans) else None,
        "failed_attempt_seconds": sum(question["failed_attempt_s"] for question in questions),
        "questions_requests_exceed_elapsed": sum(
            question["requests_exceed_elapsed"] for question in questions
        ),
        "local_median_s": statistics.median(question["local_s"] for question in questions),
        "local_mean_s": statistics.mean(question["local_s"] for question in questions),
    }


LABELS = {
    "run": "运行目录",
    "questions": "题数 n",
    "requests": "成功请求数 R",
    "successful_http_rounds": "有成功 HTTP 尝试的 round 数",
    "input_tokens": "输入 token 总数 ΣN",
    "measured_jev_request_per_question_mean_s": "实测每题 JEV 请求秒数均值",
    "measured_per_question_mean_s": "实测每题耗时均值 (s)",
    "measured_per_question_median_s": "实测每题耗时中位数 (s)",
    "measured_elapsed_sum_s": "实测各题耗时之和 (s)",
    "measured_wall_last_invocation_s": "实测整批墙钟，仅最后一次启动 (s)",
    "implied_concurrency": "各题耗时之和 ÷ 整批墙钟（实际并发）",
    "measured_wall_s": "实测整批墙钟，各目录请求时间跨度之和 (s)",
    "failed_attempt_seconds": "失败尝试秒数合计",
    "questions_requests_exceed_elapsed": "J_q + F_q 超过 elapsed 的题数",
    "local_median_s": "本地步骤每题中位数 M (s)",
    "local_mean_s": "本地步骤每题均值 (s)",
    "slope_ms_per_token": "直线斜率 (ms/token)",
    "intercept_ms": "直线截距 (ms)",
    "concurrency": "换算用并发数",
    "jev_per_question_s": "换算每题 JEV 均值 (s)",
    "jev_batch_s": "换算整批 JEV 耗时 (s)",
    "end_to_end_per_question_s": "换算端到端每题 (s)",
    "end_to_end_batch_s": "换算端到端整批 (s)",
    "request_tokens": "单次请求输入 token 数 N",
    "request_mean_ms": "该请求平均耗时 μ(N) (ms)",
    "request_std_ms": "该请求耗时标准差 σ(N) (ms)",
}


def format_values(values: Dict[str, Any]) -> str:
    lines = []
    for key, value in values.items():
        if key == "directories":
            for item in value:
                span = "无" if item["span_s"] is None else f"{item['span_s']:.1f}"
                lines.append(
                    f"  目录 {item['directory']}: {item['questions']} 题，请求时间跨度 {span} s，"
                    f"运行时并发 {item['run_concurrency']}"
                )
            continue
        label = LABELS.get(key, key)
        if value is None:
            text = "无"
        elif key in ("slope_ms_per_token", "intercept_ms"):
            text = repr(value)
        elif isinstance(value, float):
            text = f"{value:.3f}" if abs(value) < 1 else f"{value:.2f}"
        else:
            text = str(value)
        lines.append(f"{label}: {text}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--slope",
        type=float,
        default=MEAN_SLOPE_MS_PER_TOKEN,
        help="μ(N) 的斜率，毫秒每 token（默认 %(default)s）",
    )
    common.add_argument(
        "--intercept",
        type=float,
        default=MEAN_INTERCEPT_MS,
        help="μ(N) 的截距，毫秒（默认 %(default)s）",
    )
    common.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help="换算整批耗时用的并发数（默认 %(default)s）",
    )
    common.add_argument("--json", type=Path, default=None, help="把输出内容写成 JSON 文件")

    parser = argparse.ArgumentParser(
        description="输出耗时的实测值，并按 μ(N) = 斜率·N + 截距 把输入 token 数换算成 JEV 耗时。",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    musique = commands.add_parser(
        "musique",
        parents=[common],
        help="论文数据集的运行目录（details.jsonl + metrics.json）",
        description="对每个运行目录输出实测值与换算值。",
    )
    musique.add_argument("runs", nargs="+", type=Path, help="运行目录，可以给多个")
    musique.add_argument("--dataset", default="musique", help="数据集名（默认 musique）")
    musique.add_argument(
        "--local-median",
        type=float,
        default=None,
        help="本地步骤每题耗时中位数 M（秒）；传入后输出端到端两项",
    )

    enterprise = commands.add_parser(
        "enterprise",
        parents=[common],
        help="企业数据集的评测目录（qst_*.json + requests/）",
        description=(
            "把若干评测目录合并统计，输出实测值、本地步骤中位数与四个换算值。"
            "输出项 questions_requests_exceed_elapsed 是「成功请求秒数 + 失败尝试秒数」"
            "超过该题 elapsed 的题数。续跑过的评测目录会使本地步骤耗时与整批墙钟有偏差。"
        ),
    )
    enterprise.add_argument("eval_dirs", nargs="+", type=Path, help="评测目录，可以给多个")

    formula = commands.add_parser(
        "formula",
        parents=[common],
        help="只按公式由 ΣN、R、n 算换算值",
        description="只按公式算换算值，不读任何运行结果。",
    )
    formula.add_argument("--input-tokens", type=int, required=True, help="输入 token 总数 ΣN")
    formula.add_argument("--requests", type=int, required=True, help="成功请求数 R")
    formula.add_argument("--questions", type=int, required=True, help="题数 n")
    formula.add_argument(
        "--local-median",
        type=float,
        default=None,
        help="本地步骤每题耗时中位数 M（秒）；传入后输出端到端两项",
    )
    formula.add_argument(
        "--request-tokens",
        type=float,
        default=None,
        help="另外输出输入 token 数为该值的单次请求的 μ 与 σ",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> Any:
    args = build_parser().parse_args(argv)
    line = {"slope": args.slope, "intercept": args.intercept, "concurrency": args.concurrency}
    if args.command == "musique":
        output: Any = []
        for run in args.runs:
            measured = musique_run(run, args.dataset)
            measured.update(
                converted_times(
                    measured["input_tokens"],
                    measured["requests"],
                    measured["questions"],
                    local_median=args.local_median,
                    **line,
                )
            )
            output.append(measured)
            print(format_values(measured))
            print()
    elif args.command == "enterprise":
        output = enterprise_measured(args.eval_dirs)
        output.update(
            converted_times(
                output["input_tokens"],
                output["requests"],
                output["questions"],
                local_median=output["local_median_s"],
                **line,
            )
        )
        print(format_values(output))
    else:
        output = {
            "questions": args.questions,
            "requests": args.requests,
            "input_tokens": args.input_tokens,
            **converted_times(
                args.input_tokens,
                args.requests,
                args.questions,
                local_median=args.local_median,
                **line,
            ),
        }
        if args.request_tokens is not None:
            output["request_tokens"] = args.request_tokens
            output["request_mean_ms"] = request_mean_ms(
                args.request_tokens, slope=args.slope, intercept=args.intercept
            )
            output["request_std_ms"] = request_std_ms(args.request_tokens)
        print(format_values(output))
    if args.json:
        fileio.write_json(args.json, output, trailing_newline=True)
    return output


if __name__ == "__main__":
    main()
