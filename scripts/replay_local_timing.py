#!/usr/bin/env python3
"""
回放一次运行的本地检索步骤并计时，得到每题本地步骤耗时的中位数。

用法示例：
    python scripts/replay_local_timing.py output/sag2/<run> --dataset musique \\
        --json output/sag2/<run>/local_timing.json

论文数据集的运行不保存逐次 HTTP 秒数，所以不能像企业数据集那样用「每题耗时 − 请求秒数」
得到本地步骤耗时。这个脚本读 `<run>/<dataset>/config.json` 与 details.jsonl 里每题的
trace（每轮的候选片段 id、扩展词、JEV 分数），用同样的索引参数（切词档、切块策略与
长度）把本地检索调用重新执行一遍并计时。整个过程不发任何模型请求。

每题计时的分段：
  - match_query：把问题切词并拼成 FTS5 查询表达式；
  - hop0_retrieve：第 0 轮 BM25 检索；
  - chunk_lookup：按 trace 里的片段 id 取回片段正文（回放时扩展词抽取需要种子正文）；
  - expansion_terms：从种子片段抽扩展词；
  - retrieve_expansion：用 trace 记录的扩展词做扩展检索。
第 0 轮或扩展轮用向量检索的运行，对应分段不在本地执行，不计时。

回放只计上面这五段本地检索调用，不含判分请求体的拼装、token 计数和结果排序，所以得到的
数值比当时运行里一题的全部本地步骤耗时少这几项。

自检：回放的第 0 轮候选片段 id 与 trace 记录逐一相同的题数会打印出来；不一致说明索引
与当时运行所用的不是同一份（语料、切块或切词档不同）。

索引文件在 `--cache-dir` 下，文件名规则与 `run_sag2_benchmark.py` 相同；文件不存在时会
先按 config.json 的参数建索引。输出的中位数可传给 `jev_timing.py musique --local-median`。
"""

from __future__ import annotations

import argparse
import sqlite3
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import fileio
import sag2
import sag2_common

SEGMENTS = (
    "match_query",
    "hop0_retrieve",
    "chunk_lookup",
    "expansion_terms",
    "retrieve_expansion",
)
DEFAULT_TOKENIZER_LABEL_PREFIX = "python-jieba-search"


def tokenizer_name(config: Dict[str, Any]) -> str:
    """由 config.json 的 tokenizer 描述得到切词档名。"""
    label = config.get("tokenizer") or ""
    if not label or label.startswith(DEFAULT_TOKENIZER_LABEL_PREFIX):
        return "current"
    name = label.split(";", 1)[0].strip()
    if name in sag2.TOKENIZERS:
        return name
    raise ValueError(f"认不出 config.json 里的切词档描述：{label!r}")


def index_settings(config: Dict[str, Any]) -> Dict[str, Any]:
    """由 config.json 得到建索引 / 开索引所需的参数。"""
    tokenizer = tokenizer_name(config)
    policy = config.get("chunk_policy") or sag2.CHUNK_POLICY
    if policy == sag2.CHUNK_POLICY:
        target = config.get("chunk_chars", sag2_common.CHUNK_CHARS)
        options: Dict[str, Any] = {}
    else:
        target = config["chunk_body_tokens"]
        options = {
            "overlap_tokens": config["chunk_overlap_tokens"],
            "content_tokens": config["chunk_content_tokens"],
        }
    return {
        "tokenizer": tokenizer,
        "chunk_policy": policy,
        "chunk_target": target,
        "chunk_options": options,
        "index_suffix": sag2_common.index_suffix(policy, tokenizer),
    }


def open_index(
    dataset: str, config: Dict[str, Any], dataset_dir: Path, cache_dir: Path
) -> "sag2.CorpusIndex":
    settings = index_settings(config)
    corpus, _records = sag2_common.load_dataset(dataset, dataset_dir)
    return sag2.CorpusIndex(
        Path(cache_dir) / f"{dataset}{settings['index_suffix']}.sqlite",
        corpus,
        sag2.corpus_fingerprint(Path(dataset_dir) / f"{dataset}_corpus.json"),
        settings["chunk_target"],
        chunk_policy=settings["chunk_policy"],
        chunk_options=settings["chunk_options"],
        tokenizer=settings["tokenizer"],
    )


def chunk_lookup(db: sqlite3.Connection, ids: Sequence[int]) -> Dict[int, Dict[str, Any]]:
    """按片段 id 取回片段正文等字段。"""
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    rows = db.execute(
        "SELECT id, document_id, title, heading, content, full_doc FROM chunks "
        f"WHERE id IN ({marks})",
        list(ids),
    ).fetchall()
    return {
        row[0]: {
            "id": row[0],
            "document_id": row[1],
            "title": row[2],
            "heading": row[3],
            "content": row[4],
            "full_doc": row[5],
        }
        for row in rows
    }


def seed_query_terms(seeds: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    """config 里 expansion_seed_query 打开时的扩展词：种子正文的全部切词结果。"""
    return [
        {"term": token, "kind": "word"}
        for token in dict.fromkeys(
            token for seed in seeds for token in sag2.tokenize(seed["content"])
        )
    ]


def replay_settings(config: Dict[str, Any]) -> Dict[str, Any]:
    """由 config.json 得到回放检索调用所需的参数。"""
    return {
        "candidate_k": config.get("candidate_k", sag2_common.CANDIDATE_K),
        "seed_k": config.get("seed_k", sag2_common.SEED_K),
        "term_limit": config.get("expansion_term_limit", sag2_common.EXPANSION_TERM_LIMIT),
        "max_hops": config.get("max_hops", sag2_common.MAX_HOPS),
        "name_extractor": config.get("name_extractor") or "regex",
        "seed_query": bool(config.get("expansion_seed_query")),
        "hop0_dense": (config.get("first_stage_retrieval") or "") == "es_knn_cosine",
        "expansion_dense": "dense" in (config.get("expansion_retrieval_method") or ""),
    }


def replay_question(index, row: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    """回放一题的本地检索调用。返回各分段的耗时（毫秒）与第 0 轮候选是否与 trace 一致。"""
    timings: Dict[str, List[float]] = {name: [] for name in SEGMENTS}

    def timed(name, call):
        started = time.perf_counter()
        value = call()
        timings[name].append((time.perf_counter() - started) * 1000)
        return value

    stages: Dict[int, Dict[str, Any]] = {}
    scores: Dict[int, List[tuple]] = {}
    for entry in row["trace"]:
        if entry["stage"] == "jev":
            scores[entry["hop"]] = [(item["id"], item["score"]) for item in entry["scores"]]
        else:
            stages[entry["hop"]] = entry

    query = row["question"]
    expression = timed("match_query", lambda: index.match_query(query))
    hop0_matches = None
    empty_hop0 = False
    if not settings["hop0_dense"]:
        hits = timed(
            "hop0_retrieve", lambda: index.retrieve(expression, set(), settings["candidate_k"])
        )
        if 0 in stages:
            hop0_matches = [hit["id"] for hit in hits] == list(stages[0]["candidate_ids"])
        empty_hop0 = not hits

    retained: Dict[int, Dict[str, Any]] = {}
    seen: set = set()
    expanded: set = set()
    if not empty_hop0 and 0 in scores:
        ids = [chunk_id for chunk_id, _ in scores[0]]
        info = timed("chunk_lookup", lambda: chunk_lookup(index.db, ids))
        score_map = dict(scores[0])
        retained = {i: {**info[i], "jev_score": score_map[i]} for i in ids if i in info}
        seen.update(retained)

    expansion_rounds = 0
    for hop in range(1, settings["max_hops"] + 1):
        entry = stages.get(hop)
        if empty_hop0 or entry is None:
            break
        ranked_ids = [chunk_id for chunk_id, _ in scores.get(hop - 1, [])]
        seed_ids = [i for i in ranked_ids if i not in expanded][: settings["seed_k"]]
        info = timed("chunk_lookup", lambda: chunk_lookup(index.db, seed_ids))
        seeds = [retained[i] for i in seed_ids if i in retained and i in info]
        if not seeds:
            break
        expansion_rounds += 1
        if not settings["expansion_dense"]:
            if settings["seed_query"]:
                timed("expansion_terms", lambda: seed_query_terms(seeds))
            else:
                timed(
                    "expansion_terms",
                    lambda: index.expansion_terms(
                        query,
                        seeds,
                        settings["term_limit"],
                        name_extractor=settings["name_extractor"],
                    ),
                )
            recorded = entry.get("term_scores") or []
            timed(
                "retrieve_expansion",
                lambda: index.retrieve_expansion(
                    expression, recorded, seen, settings["candidate_k"]
                ),
            )
        expanded.update(seed_ids)
        next_ids = [chunk_id for chunk_id, _ in scores.get(hop, [])]
        if next_ids:
            missing = [i for i in next_ids if i not in retained]
            next_info = timed("chunk_lookup", lambda: chunk_lookup(index.db, missing))
            score_map = dict(scores[hop])
            for i in next_ids:
                if i in next_info:
                    retained[i] = {**next_info[i], "jev_score": score_map[i]}
            seen.update(next_ids)

    return {
        "total_ms": sum(sum(values) for values in timings.values()),
        "segments_ms": timings,
        "hop0_matches_trace": hop0_matches,
        "empty_hop0": empty_hop0,
        "expansion_rounds": expansion_rounds,
    }


def replay_rows(index, rows: Sequence[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, Any]:
    """回放若干题并汇总。"""
    if not rows:
        raise ValueError("没有可回放的题")
    settings = replay_settings(config)
    totals: List[float] = []
    segments: Dict[str, List[float]] = {name: [] for name in SEGMENTS}
    rounds: Dict[int, int] = {}
    compared = matched = empty = 0
    for row in rows:
        result = replay_question(index, row, settings)
        totals.append(result["total_ms"])
        for name, values in result["segments_ms"].items():
            segments[name].extend(values)
        rounds[result["expansion_rounds"]] = rounds.get(result["expansion_rounds"], 0) + 1
        empty += result["empty_hop0"]
        if result["hop0_matches_trace"] is not None:
            compared += 1
            matched += result["hop0_matches_trace"]
    return {
        "questions": len(totals),
        "median_s": statistics.median(totals) / 1000,
        "mean_s": statistics.mean(totals) / 1000,
        "min_s": min(totals) / 1000,
        "max_s": max(totals) / 1000,
        "segment_median_ms": {
            name: (statistics.median(values) if values else None)
            for name, values in segments.items()
        },
        "segment_calls": {name: len(values) for name, values in segments.items()},
        "hop0_compared_questions": compared,
        "hop0_matching_questions": matched,
        "empty_hop0_questions": empty,
        "expansion_rounds_histogram": {str(k): v for k, v in sorted(rounds.items())},
        "hop0_dense": settings["hop0_dense"],
        "expansion_dense": settings["expansion_dense"],
        "seed_query": settings["seed_query"],
    }


def replay_run(
    run: Path,
    *,
    dataset: str = "musique",
    dataset_dir: Path = sag2_common.DEFAULT_DATASET_DIR,
    cache_dir: Path = sag2_common.DEFAULT_CACHE_DIR,
    limit: int | None = None,
) -> Dict[str, Any]:
    directory = Path(run) / dataset
    for name in ("config.json", "details.jsonl"):
        if not (directory / name).is_file():
            raise FileNotFoundError(f"运行目录里没有 {dataset}/{name}：{run}")
    config = fileio.read_json(directory / "config.json")
    rows = sorted(fileio.read_jsonl(directory / "details.jsonl"), key=lambda r: r["question_index"])
    if limit:
        rows = rows[:limit]
    index = open_index(dataset, config, Path(dataset_dir), Path(cache_dir))
    try:
        result = replay_rows(index, rows, config)
    finally:
        index.close()
    settings = index_settings(config)
    return {
        "run": str(run),
        "dataset": dataset,
        "tokenizer": settings["tokenizer"],
        "chunk_policy": settings["chunk_policy"],
        "chunk_target": settings["chunk_target"],
        **result,
    }


def format_result(result: Dict[str, Any]) -> str:
    lines = [
        f"运行目录: {result['run']}",
        f"切词档: {result['tokenizer']}  切块策略: {result['chunk_policy']}  "
        f"切块长度: {result['chunk_target']}",
        f"题数: {result['questions']}",
        f"每题本地步骤耗时 中位数: {result['median_s']:.4f} s  均值: {result['mean_s']:.4f} s  "
        f"最小: {result['min_s']:.4f} s  最大: {result['max_s']:.4f} s",
        "各分段单次调用耗时中位数 (ms):",
    ]
    for name in SEGMENTS:
        value = result["segment_median_ms"][name]
        text = "未执行" if value is None else f"{value:.3f}"
        lines.append(f"  {name}: {text}（{result['segment_calls'][name]} 次调用）")
    lines.append(
        f"第 0 轮候选与 trace 记录一致的题数: {result['hop0_matching_questions']}"
        f"/{result['hop0_compared_questions']}"
    )
    lines.append(f"第 0 轮没有检索到候选的题数: {result['empty_hop0_questions']}")
    lines.append(f"回放的扩展轮数分布: {result['expansion_rounds_histogram']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="按运行目录里记录的 trace 回放本地检索调用并计时，不发任何模型请求。",
    )
    parser.add_argument("run_dir", type=Path, help="运行目录")
    parser.add_argument("--dataset", default="musique", help="数据集名（默认 musique）")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=sag2_common.DEFAULT_DATASET_DIR,
        help="语料与题目文件所在目录（默认仓库的 dataset/）",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=sag2_common.DEFAULT_CACHE_DIR,
        help="索引文件所在目录（默认仓库的 .cache/sag2/）",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="只回放 question_index 最小的前若干题"
    )
    parser.add_argument("--json", type=Path, default=None, help="把输出内容写成 JSON 文件")
    return parser


def main(argv: Sequence[str] | None = None) -> Dict[str, Any]:
    args = build_parser().parse_args(argv)
    result = replay_run(
        args.run_dir,
        dataset=args.dataset,
        dataset_dir=args.dataset_dir,
        cache_dir=args.cache_dir,
        limit=args.limit,
    )
    print(format_result(result))
    if args.json:
        fileio.write_json(args.json, result, trailing_newline=True)
    return result


if __name__ == "__main__":
    main()
