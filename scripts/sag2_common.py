#!/usr/bin/env python3
"""
离线分析共用：算法参数、索引打开、JEV 客户端、按跳还原指标。

`run_sag2_badcase.py`、`analyze_sag2_badcase.py`、`sweep_sag2_expansion.py` 三个脚本
共用这里，避免各写一份索引参数和「按跳还原 h0/h1/h2」的口径。跑批入口
`run_sag2_benchmark.py` 只用这里的 `RecordingJev` 与索引文件名后缀 `index_suffix`
（`replay_local_timing.py` 也取同一个），参数解析与结果目录布局仍是它自己的。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import sag2
from chunking import DEFAULT_CHUNK_CHARS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = ROOT / "dataset"
DEFAULT_CACHE_DIR = ROOT / ".cache" / "sag2"

# 与 run_sag2_benchmark.py 的默认参数一致；直接取 chunking 的值，免得两处各写一份。
CHUNK_CHARS = DEFAULT_CHUNK_CHARS
CANDIDATE_K = 100
SEED_K = 10
EXPANSION_TERM_LIMIT = 20
MAX_HOPS = 2

# 决策模型的默认端点与模型名。用环境变量覆盖时见 jev_settings()。
JEV_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
JEV_MODEL = "typesafe/jev-1.13"
# 报告 recall@k 时用的 k。离线脚本、跑批入口、企业评测都取这一份。
K_LIST = (1, 2, 5, 10)


def load_dataset(
    dataset_name: str, dataset_dir: Path | str | None = None
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """返回 (语料行, 题目记录)。题目记录的 gold_docs 就是评测用的 full_doc 字符串。"""
    from benchmark_data import DatasetLoader

    directory = Path(dataset_dir) if dataset_dir else DEFAULT_DATASET_DIR
    loader = DatasetLoader(dataset_name, str(directory))
    loader.validate_source_pair()
    return loader.load_corpus(), loader.get_question_records()


def gold_docs_by_id(records: Sequence[Mapping[str, Any]]) -> Dict[str, List[str]]:
    """题目 id -> 这道题的全部 gold 段落。按 id 取，不靠行号对得上。"""
    return {record["id"]: list(record["gold_docs"]) for record in records}


def row_index_by_id(records: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """题目 id -> 它在问题文件里的位置。跑批的 question_index 就是这个位置。"""
    return {record["id"]: i for i, record in enumerate(records)}


def open_index(
    dataset_name: str,
    corpus: Sequence[Mapping[str, Any]] | None = None,
    *,
    dataset_dir: Path | str | None = None,
    cache_dir: Path | str | None = None,
    chunk_chars: int = CHUNK_CHARS,
) -> "sag2.CorpusIndex":
    """打开（必要时新建）该数据集的 SQLite 索引。"""
    directory = Path(dataset_dir) if dataset_dir else DEFAULT_DATASET_DIR
    if corpus is None:
        corpus, _records = load_dataset(dataset_name, directory)
    cache = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
    return sag2.CorpusIndex(
        cache / f"{dataset_name}.sqlite",
        list(corpus),
        sag2.corpus_fingerprint(directory / f"{dataset_name}_corpus.json"),
        chunk_chars,
    )


def index_suffix(policy: str, tokenizer: str = "current") -> str:
    """默认切法与默认切词档的索引文件名不带后缀；其余组合各用各的文件名。"""
    suffix = "" if policy == sag2.CHUNK_POLICY else f".{policy}"
    if tokenizer != "current":
        suffix += f".tok-{tokenizer}"
    return suffix


def jev_settings(env_file: Path | str | None = None) -> Dict[str, str]:
    """读 JEV 连接信息，优先级与 run_sag2_benchmark.py 一致。

    .env 里的键：JEV_BASE_URL / JEV_MODEL / JEV_MAX_CONCURRENCY，以及
    OPENROUTER_API_KEY（或 JEV_API_KEY）。
    """
    from dotenv import load_dotenv

    load_dotenv(Path(env_file) if env_file else Path(os.getenv("SAG_ENV_FILE", ROOT / ".env")))
    return {
        "base_url": os.getenv("JEV_BASE_URL", JEV_ENDPOINT),
        "model": os.getenv("JEV_MODEL", JEV_MODEL),
        "api_key": os.getenv("OPENROUTER_API_KEY") or os.getenv("JEV_API_KEY", ""),
        "max_concurrency": int(os.getenv("JEV_MAX_CONCURRENCY") or sag2.JEV_CONCURRENCY),
    }


def make_jev_client(session, settings: Mapping[str, str], *, base_url=None, model=None, question_type="noul"):
    api_key = settings.get("api_key") or ""
    if not api_key:
        raise ValueError("请设置 JEV_API_KEY 或 OPENROUTER_API_KEY（项目 .env、--env-file 或环境变量）")
    return sag2.JevClient(
        session,
        base_url or settings["base_url"],
        model or settings["model"],
        api_key,
        question_type=question_type,
        max_concurrency=settings.get("max_concurrency", sag2.JEV_CONCURRENCY),
    )


class RecordingJev:
    """把每一轮判分的入参和结果按顺序记下来。

    search_sag2 只调用 client.score，所以这里不继承 JevClient，直接包住一个已有的客户端。
    **每题要包一个新实例**：stages 记在实例上，跨题共用一个会把别题的候选记进来。
    """

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.stages: List[Dict[str, Any]] = []

    async def score(self, query, candidates, evidence, **kwargs):
        scored, usage = await self.inner.score(query, candidates, evidence, **kwargs)
        self.stages.append(
            {
                "round": len(self.stages),
                "candidates": candidates,
                "evidence": evidence,
                "scored_candidates": scored,
                "usage": usage,
            }
        )
        return scored, usage


USAGE_FIELDS = ("requests", "judgments", "input_tokens", "output_tokens")


def empty_usage() -> Dict[str, int]:
    return {field: 0 for field in USAGE_FIELDS}


def add_usage(total: Dict[str, int], usage: Mapping[str, Any] | None) -> None:
    """把一份 usage 累加进 total；total 是自己新建的，别传 search_sag2 的 originals。"""
    if not usage:
        return
    for field in USAGE_FIELDS:
        total[field] += usage.get(field, 0) or 0


def total_cost(costs) -> float | None:
    """各次费用之和；有任何一项是 None（没上报费用）时返回 None。空序列返回 0。"""
    costs = list(costs)
    return sum(costs) if all(cost is not None for cost in costs) else None


def usage_from_stages(stages: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """已经判完的那几跳实际用掉的量，形状与 search_sag2 的 jev_usage 相同。

    检索中途失败时拿不到 jev_usage，但每一跳的 usage 都在 client.stages 里，
    已发出的请求同样是真花掉的 token，不能因为失败就不记。
    """
    total = empty_usage()
    for stage in stages:
        add_usage(total, stage.get("usage"))
    return total


def final_rank(candidates, index):
    """按 (jev_score, fusion_score, id) 排序。

    与 search_sag2 的收尾排法一致（`sag2.search_sag2` 的 `final`）。
    """
    return sorted(
        candidates, key=lambda c: (-c["jev_score"], -c["fusion_score"], c["id"])
    )


def stage_metrics(gold_docs, candidates, k_list=(1, 2, 5, 10)) -> Dict[str, float]:
    """对 full_doc 字符串算 Recall@k / AllEvidence@k。

    gold 为空时返回空表：这种情况算不出指标，调用方要把它单独报出来，
    不能当成 0 分混进均值。
    """
    docs = list(dict.fromkeys(c["full_doc"] for c in candidates))
    gold = set(gold_docs)
    if not gold:
        return {}
    out: Dict[str, float] = {}
    for k in k_list:
        head = docs[:k]
        out[f"Recall@{k}"] = round(len(gold.intersection(head)) / len(gold), 4)
        out[f"AllEvidence@{k}"] = float(gold.issubset(head))
    return out


def bm25_row(gold_docs, index, client: RecordingJev, baseline, k_list=(1, 2, 5, 10)):
    """第一轮词法排名那一档（bm25）。

    baseline 是 search_sag2 返回的第一轮候选；检索中途失败时拿不到它，但 hop 0
    的候选与它是同一个列表对象（sag2.py 里 hop 0 的 pool 就是 candidates，判分在
    之后才发生），所以这时改从 client.stages[0] 取，两者是同一份内容。
    连 hop 0 都没走到时返回 None。
    """
    if baseline is None:
        baseline = client.stages[0]["candidates"] if client.stages else None
    if baseline is None:
        return None
    return {
        "metrics": stage_metrics(gold_docs, baseline, k_list),
        "candidate_judgments": 0,
    }


def hop_rows(gold_docs, index, client: RecordingJev, hop_count: int, k_list=(1, 2, 5, 10)):
    """把 client.stages 里已经判完的前 hop_count 跳还原成 h0..h{hop_count-1}。

    判到一半就失败时，已经判完的那几跳照样能出数；跳数不够的不在这里补，
    由调用方记进 affected_stages。
    """
    rows: Dict[str, Any] = {}
    for j, stage in enumerate(client.stages[:hop_count]):
        ranked = final_rank(stage["scored_candidates"], index)
        rows[f"h{j}"] = {
            "metrics": stage_metrics(gold_docs, ranked, k_list),
            "candidate_judgments": sum(
                s["usage"].get("judgments", 0) for s in client.stages[: j + 1]
            ),
        }
    return rows


def stage_rows(
    gold_docs, index, client: RecordingJev, result: Dict[str, Any] | None, k_list=(1, 2, 5, 10)
):
    """一次检索的结果还原成四档。

    - bm25：第一轮词法排名，不判分；
    - h{j}：第 j 跳判分后的排名，candidate_judgments 是前 j+1 跳的累计判分数。

    result 为 None 表示这次检索中途失败，这时按 client.stages 里已经判完的跳出数。
    """
    stages: Dict[str, Any] = {}
    row = bm25_row(gold_docs, index, client, (result or {}).get("baseline"), k_list)
    if row is not None:
        stages["bm25"] = row
    stages.update(hop_rows(gold_docs, index, client, len(client.stages), k_list))
    return stages
