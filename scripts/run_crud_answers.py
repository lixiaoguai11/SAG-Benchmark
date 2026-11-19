#!/usr/bin/env python3
"""
读 CRUD 检索结果，用中文 prompt 生成答案，供 run_crud_judge.py 判分。

输入：<suite>/<dataset>/search_results.json（run_sag2_benchmark.py 写出的）
输出：<suite>/<dataset>/judge/answers.jsonl

prompt 用 crud_judge/quest_answer.txt，内容与原 SAG 项目（https://github.com/Zleap-AI/SAG）
的同名文件一致；答案取最后一个 <response> 与其后第一个 </response> 之间的文本，去掉
首尾空白。prompt 里的字数要求（「150 字左右」）不做强制，超出的答案原样保留。

所有响应经 model_api.RequestJournal 按请求内容的 sha256 落盘，重跑同一条直接复用。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import aiohttp
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from crud_judge.chat import ChatClient, LLMMessage, LLMRole
from crud_judge.context_utils import preprocess_context
from model_api import RequestJournal
from sag2 import compact_json

PROMPT_PATH = ROOT / "scripts" / "crud_judge" / "quest_answer.txt"


def build_prompt(question: str, retrieved_docs: list[str], qa_top_k: int, template: str) -> str:
    context = preprocess_context(retrieved_docs, qa_top_k)
    return template.format(question=question, search_documents=context)


def extract_response(text: str) -> str:
    """取最后一个 <response> 与其后第一个 </response> 之间的文本，去掉首尾空白。"""
    return text.split("<response>")[-1].split("</response>")[0].strip()


async def generate(args: argparse.Namespace) -> None:
    output = args.suite / args.dataset
    rows = json.loads((output / "search_results.json").read_text())
    selected = rows[args.offset : None if args.limit is None else args.offset + args.limit]
    if not selected:
        raise ValueError("requested question range is empty")
    template = PROMPT_PATH.read_text(encoding="utf-8")
    judge_dir = output / "judge"
    judge_dir.mkdir(parents=True, exist_ok=True)
    target = judge_dir / "answers.jsonl"

    load_dotenv(args.env_file)
    # 用 ANSWER_LLM_* 而不是 LLM_*：后者是 run_sag2_benchmark.py --mode agentic 的配置，
    # 两个用途的接口和模型不同，各用一组键。
    base_url = args.base_url or os.getenv("ANSWER_LLM_BASE_URL")
    model = args.model or os.getenv("ANSWER_LLM_MODEL")
    api_key = os.getenv("ANSWER_LLM_API_KEY", "")
    if not base_url or not model:
        raise ValueError(
            "请设置 ANSWER_LLM_BASE_URL 与 ANSWER_LLM_MODEL（项目 .env、--env-file 或环境变量）"
        )
    thinking = os.getenv("ANSWER_LLM_ENABLE_THINKING")
    temperature = float(os.getenv("ANSWER_LLM_TEMPERATURE") or "0.7")
    max_tokens = os.getenv("ANSWER_LLM_MAX_TOKENS")

    started = time.perf_counter()
    answers: dict[int, dict] = {}
    connector = aiohttp.TCPConnector(limit=args.concurrency)
    async with aiohttp.ClientSession(
        connector=connector, timeout=aiohttp.ClientTimeout(total=args.timeout)
    ) as session:
        journal = RequestJournal(session, judge_dir / "requests")
        client = ChatClient(
            journal,
            "answer",
            base_url,
            model,
            api_key,
            max_concurrency=args.concurrency,
            max_tokens=int(max_tokens) if max_tokens else None,
            enable_thinking=bool(int(thinking)) if thinking else None,
        )

        async def worker(index: int, row: dict) -> None:
            prompt = build_prompt(row["question"], row["retrieved_docs"], args.qa_top_k, template)
            response = await client.chat(
                [LLMMessage(role=LLMRole.USER, content=prompt)], temperature=temperature
            )
            answers[index] = {
                "question_index": row["question_index"],
                "dataset_sample_id": row["dataset_sample_id"],
                "question": row["question"],
                "context": preprocess_context(row["retrieved_docs"], args.qa_top_k),
                "answer": extract_response(response.content),
                "raw_answer": response.content,
                "answer_model": response.model,
            }
            done = len(answers)
            if done % 10 == 0 or done == len(selected):
                print(
                    f"{args.dataset}: 已生成 {done}/{len(selected)}，"
                    f"累计 {time.perf_counter() - started:.1f} 秒",
                    flush=True,
                )

        async with asyncio.TaskGroup() as group:
            for index, row in enumerate(selected):
                group.create_task(worker(index, row))

        usage = journal.summary("answer")

    ordered = [answers[i] for i in range(len(selected))]
    empty = sum(1 for row in ordered if not row["answer"])
    with target.open("w", encoding="utf-8") as stream:
        for row in ordered:
            stream.write(compact_json(row) + "\n")
    meta = {
        "dataset": args.dataset,
        "question_count": len(ordered),
        "empty_answers": empty,
        "qa_top_k": args.qa_top_k,
        "answer_model": model,
        "temperature": temperature,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "usage": usage,
    }
    (judge_dir / "answers_meta.json").write_text(compact_json(meta), encoding="utf-8")
    print(
        f"{args.dataset}: {len(ordered)} 条答案，空答案 {empty} 条，"
        f"请求 {usage['requests']}（复用 {usage['reused_requests']}），"
        f"输入 {usage['input_tokens']} / 输出 {usage['output_tokens']} tokens",
        flush=True,
    )
    print(f"结果文件：{target}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True, help="run_sag2_benchmark 的输出目录")
    parser.add_argument("--dataset", required=True, help="crud_1doc / crud_2docs / crud_3docs")
    parser.add_argument("--qa-top-k", type=int, default=5, help="送进 prompt 的检索段数")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--base-url", help="覆盖 ANSWER_LLM_BASE_URL")
    parser.add_argument("--model", help="覆盖 ANSWER_LLM_MODEL")
    parser.add_argument(
        "--env-file", type=Path, default=Path(os.getenv("SAG_ENV_FILE", ROOT / ".env"))
    )
    return parser


def main() -> None:
    asyncio.run(generate(build_parser().parse_args()))


if __name__ == "__main__":
    main()
