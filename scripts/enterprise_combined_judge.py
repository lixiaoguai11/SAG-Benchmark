"""EnterpriseRAG official combined score for saved retrieval results of one scaling tier.

Feeds the top-k retrieved chunks of each saved question (SAG2 ``candidates`` or BM25
``baseline``) to a reader LLM, then scores the answer with the EnterpriseRAG-Bench
official prompts the way BM25 Wins at Scale does (``scripts/judge_official.py`` and
``scripts/finalize_canonical_judge.py`` there):

- aligned: ANSWER_WHOLISTIC_EVALUATION_PROMPT (query, gold answer, candidate answer)
- completeness_pct: share of answer_facts accepted by INDIVIDUAL_FACT_VALIDATOR_PROMPT
- combined: completeness_pct if aligned else 0, averaged over questions
- doc_recall_pct: retrieved source ids ∩ gold ids / gold ids (no model call)

Reader prompt, generation settings and judge parsing follow the paper's
``unified_config.py`` / ``judge_official.py``.
"""

import argparse
import asyncio
import json
import os
import random
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import aiohttp
from dotenv import load_dotenv

from enterprise_official_prompts import (
    ANSWER_WHOLISTIC_EVALUATION_PROMPT,
    INDIVIDUAL_FACT_VALIDATOR_PROMPT,
)

ROOT = Path(__file__).resolve().parents[1]
FIELDS = {"sag2": "candidates", "bm25": "baseline", "paper_bm25": "chunks"}
# paper_bm25 来自 enterprise_paper_bm25.py：论文切法的片段，不按文档去重，已覆盖全部 500 题。
DIRECTORIES = {
    "sag2": ("evaluation", "evaluation_unlabeled"),
    "bm25": ("evaluation", "evaluation_unlabeled"),
    "paper_bm25": ("evaluation_paper_bm25",),
}
READER_SYSTEM_PROMPT = (
    "You are a retrieval-based QA assistant. Answer the QUESTION using ONLY the information in the "
    "CONTEXT. Do not use outside knowledge or invent facts. If the CONTEXT does not contain enough "
    "information to answer, say so explicitly. Answer in the same language as the QUESTION; be concise."
)
CITE = re.compile(r"\[\d+\](\(\S+\))?")


def reader_user_msg(context, question):
    return f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:"


def truncate_around(text, start_char, end_char, budget):
    """Keep at most `budget` chars of `text`, centered on [start_char, end_char]."""
    if budget is None or len(text) <= budget:
        return text
    center = (start_char + end_char) // 2
    lo = max(0, center - budget // 2)
    hi = lo + budget
    if hi > len(text):
        hi = len(text)
        lo = max(0, hi - budget)
    return text[lo:hi]


class Chat:
    def __init__(self, session, base_url, api_key, model, limit, extra=None):
        self.session = session
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.model = model
        self.semaphore = asyncio.Semaphore(limit)
        self.extra = extra or {}
        self.usage = defaultdict(int)

    async def once(self, messages, max_tokens):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            **self.extra,
        }
        async with self.semaphore:
            async with self.session.post(
                self.url, json=payload, headers=self.headers, timeout=aiohttp.ClientTimeout(total=300)
            ) as response:
                if response.status in (429, 500, 502, 503, 504):
                    raise aiohttp.ClientResponseError(
                        response.request_info, (), status=response.status
                    )
                response.raise_for_status()
                body = await response.json()
        usage = body.get("usage") or {}
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += usage.get("prompt_tokens") or 0
        self.usage["completion_tokens"] += usage.get("completion_tokens") or 0
        self.usage["reasoning_tokens"] += (usage.get("completion_tokens_details") or {}).get(
            "reasoning_tokens"
        ) or 0
        choice = body["choices"][0]
        message = choice["message"]
        return (
            (message.get("content") or "").strip(),
            choice.get("finish_reason"),
            (message.get("reasoning_content") or "").strip(),
        )

    async def call(self, messages, max_tokens, tries=5):
        """Empty content after a length stop is retried once with 4x budget; then reasoning tail."""
        for attempt in range(tries):
            try:
                out, finish, reasoning = await self.once(messages, max_tokens)
                if not out and finish == "length":
                    out, finish, reasoning = await self.once(messages, max_tokens * 4)
                if not out and reasoning:
                    return "[[reasoning-tail]] " + reasoning[-400:]
                return out
            except aiohttp.ClientResponseError as error:
                # 429（限流）与所有 5xx（含 524 Cloudflare 超时）可重试；4xx 直接抛。
                if error.status < 500 and error.status != 429:
                    raise
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
            await asyncio.sleep(min(1.6**attempt + random.random(), 8))
        return None


async def eval_wholistic(judge, query, gold, pred):
    prompt = ANSWER_WHOLISTIC_EVALUATION_PROMPT.format(
        query=query, gold_answer=gold, candidate_answer=pred
    )
    out = await judge.call([{"role": "user", "content": prompt}], 1024)
    if not out:
        return None, ""
    reason = ""
    match = re.search(r'"reason"\s*:\s*"([^"]*)"', out)
    if match:
        reason = match.group(1)
    match = re.search(r'"aligned"\s*:\s*"?\s*(yes|no)\b', out, re.I)
    if match:
        return int(match.group(1).lower() == "yes"), reason
    match = re.search(r"\b(yes|no)\b", out, re.I)
    return (int(match.group(1).lower() == "yes"), reason) if match else (None, "")


async def eval_fact(judge, pred, statement):
    prompt = INDIVIDUAL_FACT_VALIDATOR_PROMPT.format(answer=pred, statement=statement)
    out = await judge.call([{"role": "user", "content": prompt}], 1024)
    if not out:
        return None
    match = re.search(r"\b(yes|no)\b", out, re.I)
    return int(match.group(1).lower() == "yes") if match else None


async def score_question(saved, question, method, top_k, reader, judge, path, documents, doc_char_budget=None):
    chunks = saved[FIELDS[method]][:top_k]
    if documents is None:
        context = "\n\n".join(chunk["content"] for chunk in chunks)
    else:
        # 召回按整篇文档计，reader 也拿前 k 篇文档的全文；可加字符预算以命中片段为中心截断。
        context = "\n\n".join(
            truncate_around(
                documents[chunk["source_id"]].read_text(encoding="utf-8"),
                chunk["start_char"],
                chunk["end_char"],
                doc_char_budget,
            )
            for chunk in chunks
        )
    answer = await reader.call(
        [
            {"role": "system", "content": READER_SYSTEM_PROMPT},
            {"role": "user", "content": reader_user_msg(context, question["question"])},
        ],
        8192,
    )
    if answer is None:
        raise RuntimeError(f"{question['question_id']}: reader failed")
    pred = CITE.sub("", answer)[:6000]
    facts = question.get("answer_facts") or []
    if pred.strip():
        aligned, reason = await eval_wholistic(
            judge, question["question"], question["gold_answer"], pred
        )
        results = await asyncio.gather(*(eval_fact(judge, pred, fact) for fact in facts))
        ok = [x for x in results if x is not None]
        if not facts:
            completeness = 100.0
        elif len(ok) == len(facts):
            completeness = 100.0 * sum(ok) / len(facts)
        else:
            completeness = None
    else:
        aligned, reason, completeness, results = 0, "empty prediction", 0.0, []
    if aligned is None or completeness is None:
        raise RuntimeError(f"{question['question_id']}: judge returned no verdict")
    retrieved = {chunk["source_id"] for chunk in chunks}
    gold = set(question["expected_doc_ids"])
    row = {
        "question_id": question["question_id"],
        "question_type": question["question_type"],
        "method": method,
        "top_k": top_k,
        "context": "chunk" if documents is None else "document",
        "doc_char_budget": doc_char_budget,
        "retrieved_source_ids": [chunk["source_id"] for chunk in chunks],
        "context_characters": len(context),
        "predicted_answer": answer,
        "aligned": aligned,
        "reason": reason[:300],
        "fact_results": results,
        "n_facts": len(facts),
        "completeness_pct": completeness,
        "combined": completeness if aligned else 0.0,
        "doc_recall_pct": 100.0 * len(retrieved & gold) / len(gold) if gold else None,
    }
    path.write_text(json.dumps(row, ensure_ascii=False, indent=1) + "\n")
    return row


def summarize(rows):
    def mean(values):
        values = [v for v in values if v is not None]
        return round(statistics.mean(values), 3) if values else None

    return {
        "n": len(rows),
        "combined": mean(r["combined"] for r in rows),
        "correctness": mean(100.0 * r["aligned"] for r in rows),
        "completeness": mean(r["completeness_pct"] for r in rows),
        "doc_recall": mean(r["doc_recall_pct"] for r in rows),
    }


LLM_VARIABLES = (
    "ANSWER_LLM_BASE_URL",
    "ANSWER_LLM_API_KEY",
    "ANSWER_LLM_MODEL",
    "JUDGE_LLM_BASE_URL",
    "JUDGE_LLM_API_KEY",
)


def llm_settings(env_file):
    """Load the env file without overriding variables already set, then read the reader and
    judge settings from the process environment (which therefore wins over the env file)."""
    load_dotenv(env_file)
    missing = [name for name in LLM_VARIABLES if os.getenv(name) is None]
    if missing:
        raise ValueError(
            "missing " + ", ".join(missing) + " (set them in the environment or in --env-file)"
        )
    return {name: os.environ[name] for name in LLM_VARIABLES}


async def run(args, questions, saved_rows, output, documents):
    env = llm_settings(args.env_file)
    async with aiohttp.ClientSession() as session:
        reader = Chat(
            session,
            env["ANSWER_LLM_BASE_URL"],
            env["ANSWER_LLM_API_KEY"],
            env["ANSWER_LLM_MODEL"],
            args.reader_concurrency,
            {"seed": 42, "chat_template_kwargs": {"enable_thinking": False}},
        )
        judge = Chat(
            session,
            env["JUDGE_LLM_BASE_URL"],
            env["JUDGE_LLM_API_KEY"],
            args.judge_model,
            args.judge_concurrency,
        )
        started = time.perf_counter()
        done = failed = 0

        async def one(saved):
            nonlocal done, failed
            qid = saved["question_id"]
            path = output / f"{qid}.json"
            try:
                await score_question(
                    saved, questions[qid], args.method, args.top_k, reader, judge, path, documents,
                    args.doc_char_budget,
                )
                done += 1
                print(f"DONE {done}/{len(saved_rows)} {qid}", flush=True)
            except Exception as error:
                failed += 1
                print(f"FAIL {qid}: {type(error).__name__}: {error}", flush=True)

        await asyncio.gather(*(one(saved) for saved in saved_rows))
        return {
            "seconds_this_invocation": round(time.perf_counter() - started, 1),
            "failed_this_invocation": failed,
            "reader_model": reader.model,
            "reader_usage": dict(reader.usage),
            "judge_model": judge.model,
            "judge_usage": dict(judge.usage),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", type=int, required=True)
    parser.add_argument("--method", choices=sorted(FIELDS), required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--context",
        choices=("document", "chunk"),
        default="document",
        help="document: full text of the top-k retrieved documents; chunk: their top-ranked chunk only",
    )
    parser.add_argument(
        "--doc-char-budget",
        type=int,
        default=None,
        help="with --context document, keep at most this many chars per document, centered on the hit chunk",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--reader-concurrency", type=int, default=8)
    parser.add_argument("--judge-concurrency", type=int, default=32)
    parser.add_argument(
        "--judge-model",
        default="deepseek-v4-flash",
        help=(
            "Judge model name sent to JUDGE_LLM_BASE_URL (default: the default of the paper's "
            "judge script, datasets_enterprise_frozen/paper_results/judge_official.py.txt)"
        ),
    )
    parser.add_argument(
        "--env-file", type=Path, default=Path(os.getenv("SAG_ENV_FILE", ROOT / ".env"))
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=os.environ.get("SAG_ENTERPRISE_DIR") or None,
        help="Downloaded EnterpriseRAG-Bench directory (default: $SAG_ENTERPRISE_DIR)",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=None,
        help="Directory holding the tier documents.jsonl (default: output/enterprise/tiers/<N>)",
    )
    parser.add_argument(
        "--retrieval-dir",
        type=Path,
        default=None,
        help=(
            "Directory holding the tier's qst_*.json retrieval results "
            "(default: output/enterprise/tiers/<N>; set this when the tier was "
            "evaluated into a different tree, e.g. output/enterprise/<run>/<N>)"
        ),
    )
    args = parser.parse_args()
    if args.dataset_dir is None:
        parser.error(
            "pass --dataset-dir or set SAG_ENTERPRISE_DIR to the downloaded "
            "EnterpriseRAG-Bench directory"
        )
    if args.method == "paper_bm25" and args.context != "chunk":
        parser.error("paper_bm25 is scored on its retrieved chunks: pass --context chunk")
    tier_dir = args.manifest_dir or ROOT / f"output/enterprise/tiers/{args.tier}"
    retrieval_dir = args.retrieval_dir or tier_dir
    suffix = f"doc{args.top_k}" if args.context == "document" else f"k{args.top_k}"
    if args.context == "document" and args.doc_char_budget is not None:
        suffix += f"_cap{args.doc_char_budget}"
    output = args.output_dir or (
        ROOT / f"output/enterprise/tiers/{args.tier}/combined/{args.method}_{suffix}"
    )
    documents = None
    if args.context == "document":
        source = args.dataset_dir / "documents"
        documents = {
            row["dsid"]: source / row["path"]
            for row in map(json.loads, (tier_dir / "documents.jsonl").read_text().splitlines())
        }
    output.mkdir(parents=True, exist_ok=True)
    questions = {
        q["question_id"]: q
        for q in map(json.loads, (args.dataset_dir / "questions.jsonl").read_text().splitlines())
    }
    # evaluation/ 是 470 道有 gold 文档的题，evaluation_unlabeled/ 是其余 30 道（run_enterprise.py --unlabeled）。
    paths = sorted(
        (
            p
            for directory in DIRECTORIES[args.method]
            for p in (retrieval_dir / directory).glob("qst_*.json")
            if not p.name.endswith(".error.json")
        ),
        key=lambda p: p.name,
    )
    if args.limit is not None:
        paths = paths[: args.limit]
    todo = [
        json.loads(p.read_text()) for p in paths if not (output / p.name).is_file()
    ]
    print(f"tier {args.tier} {args.method} top-{args.top_k}: {len(paths)} saved, {len(todo)} to score")
    runtime = asyncio.run(run(args, questions, todo, output, documents))
    rows = [json.loads((output / p.name).read_text()) for p in paths if (output / p.name).is_file()]
    by_type = defaultdict(list)
    for row in rows:
        by_type[row["question_type"]].append(row)
    summary = {
        "tier": args.tier,
        "method": args.method,
        "top_k": args.top_k,
        "context": args.context,
        "doc_char_budget": args.doc_char_budget,
        "saved_questions": len(paths),
        "overall": summarize(rows),
        "by_question_type": {k: summarize(v) for k, v in sorted(by_type.items())},
        **runtime,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: summary[k] for k in ("overall", "reader_usage", "judge_usage")}, indent=1))


if __name__ == "__main__":
    main()
