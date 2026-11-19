#!/usr/bin/env python3
"""
给 CRUD 的答案和检索上下文打 LLM judge 分。

输入：<suite>/<dataset>/judge/answers.jsonl（run_crud_answers.py 写出的）
      以及 dataset/<dataset>.json 里的标准答案和参考证据
输出：<suite>/<dataset>/judge/judge_results.jsonl、judge_metrics.json

四个指标（crud_judge/metrics/，实现与原 SAG 项目（https://github.com/Zleap-AI/SAG）
相同，只有 import 路径不同）：

  answer_correctness  生成答案 vs 标准答案，抽句后分 TP/FP/FN 算 F1（3 次模型调用）
  coverage_score      标准答案里的事实有多少被生成答案覆盖（2 次）
  context_relevancy   检索到的上下文与问题的相关度，独立评两次取平均（2 次）
  evidence_recall     参考证据有多少被上下文支持（1 次）

不报 qa_em / qa_f1：答案归一化按英文空白分词，对中文答案不适用。

crud_1doc 默认不算 evidence_recall：它的 gold 正文是改写过的、不在语料里，拿它当参考
证据去判断上下文覆盖，判的不是检索质量。要算就显式写进 --metrics。

指标在解析不出结果时抛错而不是记 0 分（0 分会被当成「答错了」平均进去）。失败的题
单独记进 judge_metrics.json 的 failures，不只体现为样本数变少。

--only-failed 只重判已有 judge_metrics.json 的 failures 里的题，判完并进已有的
judge_results.jsonl，不动已经判出分的行。判分调用是 temperature=0.0 seed=42，请求体
不变时 RequestJournal 直接返回缓存；重判前先删掉这些题的缓存文件，否则会读回上一次
运行缓存的响应。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path

import aiohttp
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_data import DatasetLoader
from crud_judge.chat import ChatClient
from crud_judge.metrics.answer_correctness import compute_answer_correctness
from crud_judge.metrics.context_relevance import compute_context_relevance
from crud_judge.metrics.coverage import compute_coverage_score
from crud_judge.metrics.evidence_recall import compute_evidence_recall
from model_api import RequestJournal
from sag2 import compact_json

ALL_METRICS = ("answer_correctness", "coverage_score", "context_relevancy", "evidence_recall")
# crud_1doc 的参考证据不在语料里，evidence_recall 在它上面判的不是检索质量。
DEFAULT_METRICS = {
    "crud_1doc": ("answer_correctness", "coverage_score", "context_relevancy"),
}


async def score_one(row: dict, record: dict, metrics: tuple[str, ...], client: ChatClient) -> dict:
    scores: dict[str, float] = {}
    details: dict[str, object] = {}
    if "answer_correctness" in metrics:
        score, intermediate = await compute_answer_correctness(
            row["question"], row["answer"], record["gold_answer"], client, return_intermediate=True
        )
        scores["answer_correctness"], details["answer_correctness"] = score, intermediate
    if "coverage_score" in metrics:
        score, intermediate = await compute_coverage_score(
            row["question"], record["gold_answer"], row["answer"], client, return_intermediate=True
        )
        scores["coverage_score"], details["coverage_score"] = score, intermediate
    if "context_relevancy" in metrics:
        score, intermediate = await compute_context_relevance(
            row["question"], row["context"], client, return_intermediate=True
        )
        scores["context_relevancy"], details["context_relevancy"] = score, intermediate
    if "evidence_recall" in metrics:
        score, intermediate = await compute_evidence_recall(
            row["question"],
            row["context"],
            record["gold_evidence"],
            client,
            return_intermediate=True,
        )
        scores["evidence_recall"], details["evidence_recall"] = score, intermediate
    for metric, value in scores.items():
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{metric} returned a non-finite score: {value!r}")
    return {"scores": scores, "details": details}


async def judge(args: argparse.Namespace) -> None:
    output = args.suite / args.dataset
    judge_dir = output / "judge"
    rows = [
        json.loads(line)
        for line in (judge_dir / "answers.jsonl").read_text().splitlines()
        if line.strip()
    ]
    previous: dict | None = None
    if args.only_failed:
        if args.limit is not None or args.offset:
            raise ValueError("--only-failed 自己挑题，不能和 --limit / --offset 一起用")
        previous = json.loads((judge_dir / "judge_metrics.json").read_text())
        retry_ids = {f["dataset_sample_id"] for f in previous["failures"]}
        selected = [r for r in rows if r["dataset_sample_id"] in retry_ids]
        if len(selected) != len(retry_ids):
            raise ValueError(
                f"judge_metrics.json 记了 {len(retry_ids)} 道失败题，"
                f"answers.jsonl 里只找到 {len(selected)} 道"
            )
    else:
        selected = rows[args.offset : None if args.limit is None else args.offset + args.limit]
    if not selected:
        raise ValueError("requested question range is empty")

    loader = DatasetLoader(args.dataset, str(args.dataset_dir))
    loader.validate_source_pair()
    records = {r["id"]: r for r in loader.get_question_records()}
    missing = [r["dataset_sample_id"] for r in selected if r["dataset_sample_id"] not in records]
    if missing:
        raise ValueError(
            f"{len(missing)} answers have no matching question in {args.dataset}.json; "
            f"first: {missing[0]}"
        )

    if args.metrics:
        metrics = tuple(args.metrics)
    elif previous is not None:
        # 重判沿用已有 judge_metrics.json 里的指标组：两批行的 scores 字段要一致才能算平均分。
        metrics = tuple(previous["metrics"])
    else:
        metrics = DEFAULT_METRICS.get(args.dataset, ALL_METRICS)
    load_dotenv(args.env_file)
    base_url = args.base_url or os.getenv("JUDGE_LLM_BASE_URL")
    model = args.model or os.getenv("JUDGE_LLM_MODEL")
    api_key = os.getenv("JUDGE_LLM_API_KEY", "")
    if not base_url or not model:
        raise ValueError(
            "请设置 JUDGE_LLM_BASE_URL 与 JUDGE_LLM_MODEL（项目 .env、--env-file 或环境变量）"
        )
    if not api_key:
        raise ValueError("请设置 JUDGE_LLM_API_KEY（项目 .env、--env-file 或环境变量）")
    concurrency = args.concurrency or int(os.getenv("JUDGE_LLM_MAX_ASYNC") or "32")
    timeout = args.timeout or float(os.getenv("JUDGE_LLM_TIMEOUT") or "180")
    max_tokens = os.getenv("JUDGE_LLM_MAX_TOKENS")
    thinking = os.getenv("JUDGE_LLM_ENABLE_THINKING")

    print(
        f"{args.dataset}: {len(selected)} 题 × {len(metrics)} 个指标，"
        f"判分模型 {model}，并发 {concurrency}",
        flush=True,
    )
    started = time.perf_counter()
    results: dict[int, dict] = {}
    failures: list[dict] = []
    connector = aiohttp.TCPConnector(limit=concurrency)
    async with aiohttp.ClientSession(
        connector=connector, timeout=aiohttp.ClientTimeout(total=timeout)
    ) as session:
        journal = RequestJournal(session, judge_dir / "requests")
        client = ChatClient(
            journal,
            "judge",
            base_url,
            model,
            api_key,
            max_concurrency=concurrency,
            max_tokens=int(max_tokens) if max_tokens else None,
            enable_thinking=bool(int(thinking)) if thinking else None,
        )
        # 每题一个任务；一题内部四个指标顺序跑，并发上限由 ChatClient 的信号量兜着。
        semaphore = asyncio.Semaphore(concurrency)

        async def worker(index: int, row: dict) -> None:
            async with semaphore:
                try:
                    scored = await score_one(
                        row, records[row["dataset_sample_id"]], metrics, client
                    )
                except Exception as error:  # 判分失败的题单独记，不混进平均值
                    failures.append(
                        {
                            "question_index": row["question_index"],
                            "dataset_sample_id": row["dataset_sample_id"],
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
                else:
                    results[index] = {
                        "question_index": row["question_index"],
                        "dataset_sample_id": row["dataset_sample_id"],
                        **scored,
                    }
            done = len(results) + len(failures)
            if done % 10 == 0 or done == len(selected):
                print(
                    f"{args.dataset}: 已判分 {done}/{len(selected)}"
                    f"（失败 {len(failures)}），累计 {time.perf_counter() - started:.1f} 秒",
                    flush=True,
                )

        async with asyncio.TaskGroup() as group:
            for index, row in enumerate(selected):
                group.create_task(worker(index, row))

        usage = journal.summary("judge")

    scored_rows = [results[i] for i in sorted(results)]
    if previous is not None:
        kept = [
            json.loads(line)
            for line in (judge_dir / "judge_results.jsonl").read_text().splitlines()
            if line.strip()
        ]
        retried = {row["dataset_sample_id"] for row in scored_rows}
        ordered = [r for r in kept if r["dataset_sample_id"] not in retried] + scored_rows
        ordered.sort(key=lambda r: r["question_index"])
    else:
        ordered = scored_rows
    with (judge_dir / "judge_results.jsonl").open("w", encoding="utf-8") as stream:
        for row in ordered:
            stream.write(compact_json(row) + "\n")

    averages = {
        metric: sum(row["scores"][metric] for row in ordered) / len(ordered)
        for metric in metrics
    } if ordered else {}
    summary = {
        "dataset": args.dataset,
        "question_count": previous["question_count"] if previous is not None else len(selected),
        "scored_count": len(ordered),
        "failed_count": len(failures),
        "metrics": metrics,
        "judge_metrics": averages,
        "judge_model": model,
        "qa_top_k": json.loads((judge_dir / "answers_meta.json").read_text())["qa_top_k"],
        "wall_seconds": round(time.perf_counter() - started, 3),
        "usage": usage,
        "failures": failures,
    }
    if previous is not None:
        # 这一轮只判了 selected 这些题，usage 也只是这一轮的；上几轮的花费单独留一份，
        # 不然合并写回后就看不出总共调了多少次模型。
        summary["retried_count"] = len(selected)
        summary["earlier_runs"] = [
            *previous.get("earlier_runs", []),
            {
                key: previous[key]
                for key in ("scored_count", "failed_count", "wall_seconds", "usage")
            },
        ]
    (judge_dir / "judge_metrics.json").write_text(compact_json(summary), encoding="utf-8")
    print(f"{args.dataset}: {averages}", flush=True)
    print(
        f"{args.dataset}: 判分成功 {len(ordered)}/{summary['question_count']}，"
        f"本轮重判 {len(selected)} 题、失败 {len(failures)}，"
        f"请求 {usage['requests']}（复用 {usage['reused_requests']}），"
        f"输入 {usage['input_tokens']} / 输出 {usage['output_tokens']} tokens",
        flush=True,
    )
    print(f"结果文件：{judge_dir / 'judge_metrics.json'}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True, help="run_sag2_benchmark 的输出目录")
    parser.add_argument("--dataset", required=True, help="crud_1doc / crud_2docs / crud_3docs")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=list(ALL_METRICS),
        help="默认 crud_1doc 跳过 evidence_recall，其余三个数据集算全部四个",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--only-failed",
        action="store_true",
        help="只重判已有 judge_metrics.json 的 failures 里的题，结果并进已有的 judge_results.jsonl",
    )
    parser.add_argument("--concurrency", type=int, help="默认读 JUDGE_LLM_MAX_ASYNC，再回落 32")
    parser.add_argument("--timeout", type=float, help="默认读 JUDGE_LLM_TIMEOUT，再回落 180")
    parser.add_argument("--base-url", help="覆盖 JUDGE_LLM_BASE_URL")
    parser.add_argument("--model", help="覆盖 JUDGE_LLM_MODEL")
    parser.add_argument(
        "--env-file", type=Path, default=Path(os.getenv("SAG_ENV_FILE", ROOT / ".env"))
    )
    return parser


def main() -> None:
    asyncio.run(judge(build_parser().parse_args()))


if __name__ == "__main__":
    main()
