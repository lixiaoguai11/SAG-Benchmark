"""Full official EnterpriseRAG recall evaluation, with per-category reports."""

import argparse
import asyncio
import csv
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path

import aiohttp
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from enterprise_index import ReadOnlyIndex, save  # noqa: E402
from sag2 import (  # noqa: E402
    JevClient,
    corpus_fingerprint,
    jev_context_budget,
    jev_usage,
    search_sag2,
)
import sag2_common  # noqa: E402

ENDPOINT = sag2_common.JEV_ENDPOINT
MODEL = sag2_common.JEV_MODEL
PARAMETERS = {
    "candidate_k": 100,
    "seed_k": 10,
    "max_hops": 2,
    "expansion_term_limit": 20,
    # 企业语料的候选正文长：stateful 装法把全部候选正文放进 state，会超过 sag2.py
    # 对单次请求 state 的 32000 token 上限检查，所以这里用 inline 装法。
    "payload_style": "inline",
}
KS = sag2_common.K_LIST


def jev_connection(env_file):
    """Load the env file without overriding variables already set, then read the JEV settings.

    The process environment wins over the env file. JEV_CONTEXT_BUDGET, JEV_QUESTION_LIMIT
    and JEV_COST_FIELD are read later by sag2.py from the same process environment.
    """
    load_dotenv(env_file)
    return {
        "api_key": os.getenv("OPENROUTER_API_KEY") or os.getenv("JEV_API_KEY"),
        "base_url": os.getenv("JEV_BASE_URL") or ENDPOINT,
        "model": os.getenv("JEV_MODEL") or MODEL,
    }


def batching_policy(endpoint):
    """Config label for how candidates are split into requests, with the token limit in effect."""
    return f"sequential_candidate_batches_{jev_context_budget(endpoint)}_tokens"



def aggregate(questions, results, failures):
    groups = {"overall": questions}
    groups.update(
        {
            kind: [q for q in questions if q["question_type"] == kind]
            for kind in dict.fromkeys(q["question_type"] for q in questions)
        }
    )
    report = {}
    for kind, members in groups.items():
        eligible = [q for q in members if q["expected_doc_ids"]]
        finished = [results[q["question_id"]] for q in eligible if q["question_id"] in results]
        report[kind] = {
            "total_questions": len(members),
            "eligible_questions": len(eligible),
            "completed_questions": len(finished),
            "failed_questions": sum(q["question_id"] in failures for q in eligible),
            "not_applicable_questions": len(members) - len(eligible),
            "recall": {
                method: {
                    f"Recall@{k}": sum(r["metrics"][method][f"Recall@{k}"] for r in finished)
                    / len(finished)
                    if finished
                    else None
                    for k in KS
                }
                for method in ("sag2", "bm25")
            },
        }
    return report


class EnterpriseJev(JevClient):
    def __init__(self, api_key, directory, activity):
        super().__init__(None, ENDPOINT, MODEL, api_key)
        self.directory, self.activity = directory, activity
        self.request_lock = asyncio.Lock()
        self.round = 0
        self.costs, self.reused = [], 0

    async def request_started(self, session, context, params):
        self.attempt += 1
        self.attempt_started = time.perf_counter()
        with self.activity["lock"]:
            self.activity["http_active"] += 1
            self.activity["http_started"] += 1
            self.activity["peak_http"] = max(
                self.activity["peak_http"], self.activity["http_active"]
            )

    async def request_finished(self, session, context, params):
        save(
            self.round_dir / f"attempt_{self.attempt:05}.json",
            {
                "status": params.response.status,
                "seconds": time.perf_counter() - self.attempt_started,
                "finished_at": datetime.now(UTC).isoformat(),
            },
        )
        with self.activity["lock"]:
            self.activity["http_active"] -= 1
            self.activity["statuses"][str(params.response.status)] += 1

    async def request_exception(self, session, context, params):
        kind = (
            "timeout"
            if isinstance(params.exception, TimeoutError)
            else type(params.exception).__name__
        )
        save(
            self.round_dir / f"attempt_{self.attempt:05}.json",
            {
                "error_type": kind,
                "seconds": time.perf_counter() - self.attempt_started,
                "finished_at": datetime.now(UTC).isoformat(),
            },
        )
        with self.activity["lock"]:
            self.activity["http_active"] -= 1
            self.activity["statuses"][kind] += 1

    async def request(self, payload):
        async with self.request_lock:
            self.round += 1
            self.round_dir = self.directory / f"round_{self.round}"
            self.round_dir.mkdir(parents=True, exist_ok=True)
            saved_payload = self.round_dir / "payload.json"
            if saved_payload.exists():
                if json.loads(saved_payload.read_text()) != payload:
                    raise ValueError("Resume payload differs from the saved request")
            else:
                save(saved_payload, payload)
            response_path = self.round_dir / "response.json"
            if response_path.exists():
                response = json.loads(response_path.read_text())
                self.reused += 1
            else:
                self.attempt = len(list(self.round_dir.glob("attempt_*.json")))
                response = await super().request(payload)
                save(response_path, response)
            self.costs.append(
                jev_usage(self.endpoint, response.get("usage", {}))["provider_cost_usd"]
            )
            return response


def run_question(question, build, shared, api_key, activity, output, options):
    index = ReadOnlyIndex(
        Path(build["index_path"]).resolve(),
        build["index_signature"],
        Path(build["source_directory"]).resolve(),
        shared[0],
        lexical_statistics=shared[1],
    )

    async def execute():
        client = EnterpriseJev(api_key, output / "requests" / question["question_id"], activity)
        if options.get("jev_base_url"):
            client.endpoint = options["jev_base_url"].rstrip("/")
        if options.get("jev_model"):
            client.model = options["jev_model"]
        trace = aiohttp.TraceConfig()
        trace.on_request_start.append(client.request_started)
        trace.on_request_end.append(client.request_finished)
        trace.on_request_exception.append(client.request_exception)
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=300), trace_configs=[trace]
        ) as session:
            client.session = session
            result = await search_sag2(
                index,
                client,
                question["question"],
                **PARAMETERS,
            )
        assert sum(row["stage"] == "jev" for row in result["trace"]) <= 3
        gold = set(question["expected_doc_ids"])
        result["metrics"] = {}
        for method, field in (("sag2", "candidates"), ("bm25", "baseline")):
            unique = {}
            for candidate in result[field]:
                unique.setdefault(candidate["source_id"], candidate)
            result[field] = list(unique.values())[:10]
            result["metrics"][method] = {
                f"Recall@{k}": len(gold.intersection(row["source_id"] for row in result[field][:k]))
                / len(gold)
                if gold
                else None
                for k in KS
            }
        result.update(
            question_id=question["question_id"],
            question=question["question"],
            question_type=question["question_type"],
            gold_document_ids=sorted(gold),
            response_costs_usd=client.costs,
            reused_successful_requests=client.reused,
        )
        return result

    try:
        return asyncio.run(execute())
    finally:
        index.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument(
        "--env-file", type=Path, default=Path(os.getenv("SAG_ENV_FILE", ROOT / ".env"))
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=os.environ.get("SAG_ENTERPRISE_DIR") or None,
        help="Downloaded EnterpriseRAG-Bench directory (default: $SAG_ENTERPRISE_DIR)",
    )
    parser.add_argument(
        "--tier",
        type=int,
        default=None,
        help=(
            "Scaling-study tier size (number of documents in the tier index). Sets the "
            "default --index-summary and --output-dir to output/enterprise/tiers/<N>/..., "
            "and skips the full-corpus question-count and resume checks that are "
            "hardcoded for the 511,962-document index."
        ),
    )
    parser.add_argument(
        "--index-summary",
        type=Path,
        default=None,
        help="Builder summary.json of the index to evaluate (default: tier path, else the full index)",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only evaluate the first N eligible questions (smoke runs)",
    )
    parser.add_argument(
        "--unlabeled",
        action="store_true",
        help=(
            "Only the 30 questions without expected_doc_ids (no recall; retrieval kept for "
            "answer scoring). Default output: <tier>/evaluation_unlabeled"
        ),
    )
    args = parser.parse_args()
    if args.dataset_dir is None:
        parser.error(
            "pass --dataset-dir or set SAG_ENTERPRISE_DIR to the downloaded "
            "EnterpriseRAG-Bench directory"
        )
    if not 1 <= args.concurrency <= 20:
        parser.error("Concurrency must be between 1 and 20")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.index_summary is None:
        args.index_summary = (
            ROOT / f"output/enterprise/tiers/{args.tier}/index/summary.json"
            if args.tier is not None
            else ROOT / "output/enterprise/index/summary.json"
        )
    if args.output_dir is None:
        args.output_dir = (
            ROOT / f"output/enterprise/tiers/{args.tier}/evaluation"
            if args.tier is not None
            else ROOT / "output/enterprise/evaluation"
        )
        if args.unlabeled:
            args.output_dir = args.output_dir.with_name(args.output_dir.name + "_unlabeled")
    source = args.dataset_dir / "questions.jsonl"
    questions = [json.loads(line) for line in source.read_text().splitlines()]
    assert len(questions) == 500 and len({q["question_id"] for q in questions}) == 500
    eligible = [q for q in questions if bool(q["expected_doc_ids"]) != args.unlabeled]
    if args.tier is None and args.limit is None and len(eligible) != (30 if args.unlabeled else 470):
        raise ValueError(f"unexpected question count {len(eligible)}")
    if args.limit is not None:
        eligible = eligible[: args.limit]
    build = json.loads(args.index_summary.read_text())
    if args.tier is not None:
        indexed = build.get("indexed_documents")
        dedup = build.get("duplicate_full_documents_skipped", 0)
        if indexed + dedup != args.tier:
            raise ValueError(
                f"--tier {args.tier} but {args.index_summary} reports "
                f"indexed_documents={indexed} + duplicates_skipped={dedup}"
            )
    connection = jev_connection(args.env_file)
    api_key = connection["api_key"]
    if not api_key:
        raise ValueError(
            "JEV API key is missing: set OPENROUTER_API_KEY or JEV_API_KEY "
            "(environment or --env-file)"
        )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    jev_base_url = connection["base_url"]
    jev_model = connection["model"]
    config = {
        "algorithm": "SAG2",
        "endpoint": jev_base_url,
        "model": jev_model,
        "question_type": "noul",
        "jev_batching_policy": batching_policy(jev_base_url),
        "concurrency": args.concurrency,
        "parameters": PARAMETERS,
        "tier_documents": args.tier,
        "limit": args.limit,
        **({"question_set": "unlabeled (no expected_doc_ids)"} if args.unlabeled else {}),
        "scope": (
            f"Official 500-question main set on the {args.tier:,}-document scaling tier; "
            f"{len(eligible)} {'without' if args.unlabeled else 'with'} recall labels; "
            "no answer generation"
            if args.tier is not None
            else "Official 500-question main set; 470 with recall labels; no answer generation"
        ),
        "question_types": dict(Counter(q["question_type"] for q in questions)),
        "question_file_sha256": corpus_fingerprint(source),
        "index_signature": build["index_signature"],
        "index": build["index_path"],
        "source_sha256": {
            p.name: corpus_fingerprint(p)
            for p in [
                Path(__file__),
                ROOT / "scripts/sag2.py",
                ROOT / "scripts/enterprise_index.py",
            ]
        },
    }
    if (output / "config.json").exists():
        if json.loads((output / "config.json").read_text()) != config:
            raise ValueError("Resume configuration differs")
    else:
        save(output / "config.json", config)
        save(output / "questions.json", questions)
        save(output / "not_applicable.json", [q for q in questions if not q["expected_doc_ids"]])
    save(
        output / "runtime.json",
        {
            "pid": os.getpid(),
            "python": sys.executable,
            "started_at": datetime.now(UTC).isoformat(),
            "endpoint": jev_base_url,
            "concurrency": args.concurrency,
        },
    )
    save(
        output / "progress.json",
        {"phase": "loading_index", "completed": 0, "total": len(eligible)},
    )
    print("Loading existing full index and lexical statistics", flush=True)
    master = ReadOnlyIndex(
        Path(build["index_path"]).resolve(),
        build["index_signature"],
        Path(build["source_directory"]).resolve(),
    )
    shared = ((master.frequencies, master.total, master.document_count), master.lexical_statistics)
    master.close()
    activity = {
        "lock": threading.Lock(),
        "http_active": 0,
        "http_started": 0,
        "peak_http": 0,
        "statuses": Counter(),
    }
    results = {
        q["question_id"]: json.loads((output / f"{q['question_id']}.json").read_text())
        for q in eligible
        if (output / f"{q['question_id']}.json").exists()
    }
    failures = {}
    started = time.perf_counter()
    options = {
        "jev_base_url": jev_base_url,
        "jev_model": jev_model,
    }

    def report(phase):
        categories = aggregate(questions, results, failures)
        with activity["lock"]:
            requests = {
                key: dict(value) if isinstance(value, Counter) else value
                for key, value in activity.items()
                if key != "lock"
            }
        summary = {
            "phase": phase,
            "completed": len(results),
            "total": len(eligible),
            "failed": len(failures),
            "failures": failures,
            "by_category": categories,
            "http": requests,
            "seconds_this_invocation": time.perf_counter() - started,
            "reported_cost_usd": sag2_common.total_cost(
                cost for result in results.values() for cost in result["response_costs_usd"]
            ),
            "actual_models": sorted(
                {batch["model"] for r in results.values() for batch in r["jev_usage"]["batches"]}
            ),
            "jev": {
                field: sum(
                    (result.get("jev_usage") or {}).get(field, 0) or 0
                    for result in results.values()
                )
                for field in ("requests", "judgments", "input_tokens", "output_tokens")
            },
        }
        save(output / "summary.json", summary)
        save(output / "progress.json", {k: v for k, v in summary.items() if k != "by_category"})
        temporary = output / "metrics_by_category.tmp"
        with temporary.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "category",
                    "total",
                    "eligible",
                    "completed",
                    "failed",
                    "not_applicable",
                    *[f"{m}_Recall@{k}" for m in ("sag2", "bm25") for k in KS],
                ]
            )
            for kind, row in categories.items():
                writer.writerow(
                    [
                        kind,
                        *[
                            row[key]
                            for key in (
                                "total_questions",
                                "eligible_questions",
                                "completed_questions",
                                "failed_questions",
                                "not_applicable_questions",
                            )
                        ],
                        *[row["recall"][m][f"Recall@{k}"] for m in ("sag2", "bm25") for k in KS],
                    ]
                )
        temporary.replace(output / "metrics_by_category.csv")
        return summary

    report("running")
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {
            executor.submit(run_question, q, build, shared, api_key, activity, output, options): q
            for q in eligible
            if q["question_id"] not in results
        }
        while futures:
            done, _ = wait(futures, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                question = futures.pop(future)
                identifier = question["question_id"]
                try:
                    result = future.result()
                except (aiohttp.ClientError, TimeoutError, ValueError, OSError) as error:
                    failures[identifier] = {
                        "question_type": question["question_type"],
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                    save(output / f"{identifier}.error.json", failures[identifier])
                    print(f"FAILED {identifier}: {type(error).__name__}: {error}", flush=True)
                else:
                    results[identifier] = result
                    save(output / f"{identifier}.json", result)
                    (output / f"{identifier}.error.json").unlink(missing_ok=True)
                    print(
                        f"DONE {len(results)}/{len(eligible)} {identifier} {question['question_type']}",
                        flush=True,
                    )
            report("running")
    summary = report("complete" if not failures else "incomplete")
    cost = summary["reported_cost_usd"]
    print(
        f"JEV 用量: 请求 {summary['jev']['requests']}，判断 {summary['jev']['judgments']}，"
        f"输入 {summary['jev']['input_tokens']} / 输出 {summary['jev']['output_tokens']} tokens，"
        f"上报费用 {'未上报' if cost is None else f'${cost:.4f}'}",
        flush=True,
    )
    if failures:
        raise RuntimeError(f"{len(failures)} questions failed; see saved error records")


if __name__ == "__main__":
    main()
