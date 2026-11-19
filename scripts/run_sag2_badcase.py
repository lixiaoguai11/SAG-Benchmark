#!/usr/bin/env python3
"""
SAG2 badcase：重跑没召回全的题，写进 Langfuse，并落成文件。

上一次 H=2 跑批的结果里，每题最终 top-k 的指标已经在 `<run-dir>/<dataset>/details.jsonl`，
但检索过程（每一跳召回什么、判了什么分、gold 站在哪、gold 的实体够不够得着）没有落盘，
只有最终排名。这个脚本把那些题挑出来重跑一遍，过程中：

  1. 每题往 Langfuse 写一条 trace（--langfuse-run-tag 区分批次）；凭据缺失就跳过，
     只出文件；
  2. 往下写 <output-dir>/sag2_badcase.jsonl，一行一个「没进最终 top-k 的 gold」，
     带它每一跳的处境、实体的处境、以及归类的没召回原因；
  3. 往下写 <output-dir>/sag2_badcase_summary.md，把上面那些原因数一数；
  4. 往下写 <output-dir>/details.jsonl，本次重跑成功的每一题一行（不论 gold 是否全部
     召回），行格式与 run_sag2_benchmark.py 的 details.jsonl 相同，可以交给
     `merge_runs.py --base <run-dir> <output-dir>/details.jsonl` 与原运行其余题的结果
     合并成全量分数。重跑失败的题不写进这个文件。

挑题的口径：上一次跑批里 Recall@10 < 1.0 —— 也就是最终 top-10 没盖住全部 gold 段落的题；
传 `--all-questions` 时重跑原运行里的全部题。
重跑默认用同一套参数（candidate_k=100、seed_k=10、两轮扩展）；`--candidate-k` 可以改候选池大小，
用来比较不同候选池下的最终召回。
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import sag2  # noqa: E402
import sag2_common as common  # noqa: E402
import sag2_langfuse as langfuse_tracing  # noqa: E402
from run_sag2_benchmark import (  # noqa: E402
    NO_RECALL_DATASETS,
    recall_metrics,
    unique_documents,
)

# gold 在 hop 0 排到第几名算「差一点就进 seed」。seed_k 是 10，这里留 5 名余量，
# 用来数「再往前挪几名就能被扩展轮到」的那一批。
NEAR_MISS_MARGIN = 5


def _load_missed_rows(
    details_path: Path, *, k_index: int = 10, all_questions: bool = False
) -> List[Dict[str, Any]]:
    """上一次跑批里 final Recall@k < 1.0 的题；all_questions 为真时返回全部题。

    details.jsonl 的 `metrics` 就是最终那一档（H=2 跑完的排名），所以直接看它。
    行里叫 `question_index`（等于题目在问题文件里的位置）；下面统一补一个
    `dataset_row_index`，与按跳还原结果里的字段名对齐。
    """
    rows = []
    with details_path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            metrics = record.get("metrics") or {}
            if all_questions or metrics.get(f"Recall@{k_index}", 1.0) < 1.0:
                record["dataset_row_index"] = record["question_index"]
                rows.append(record)
    return rows


def newest_run_dir(dataset: str) -> Path:
    """output/sag2/ 下最近一个含该数据集 details.jsonl 的运行目录。"""
    candidates = sorted(
        (path for path in (ROOT / "output" / "sag2").glob("*") if path.is_dir()),
        key=lambda path: path.name,
    )
    for path in reversed(candidates):
        if (path / dataset / "details.jsonl").is_file():
            return path
    raise FileNotFoundError(
        f"output/sag2/ 下没有含 {dataset}/details.jsonl 的运行目录，用 --run-dir 指定"
    )


def details_row(
    record: Mapping[str, Any],
    gold: Sequence[str],
    result: Mapping[str, Any],
    *,
    dataset: str,
    top_k: int,
    k_list: Sequence[int],
) -> Dict[str, Any]:
    """由一题的重跑结果拼出 details.jsonl 的一行，字段与 run_sag2_benchmark.py 写的相同。

    result 里的 candidates / baseline 不写进行里，其余键（trace、jev_usage、elapsed_ms、
    algorithm）原样带上。是否算分与 run_sag2_benchmark.py 相同：数据集在
    `NO_RECALL_DATASETS` 里时三组指标都是空表，其余数据集都算；要算分而 gold 为空时报错。
    """
    retrieved = unique_documents(result["candidates"], top_k)
    baseline = unique_documents(result["baseline"], top_k)
    retrieved_docs = [c["full_doc"] for c in retrieved]
    baseline_docs = [c["full_doc"] for c in baseline]
    scored = dataset not in NO_RECALL_DATASETS
    if scored and not gold:
        raise ValueError(f"Question {record['dataset_sample_id']} has no gold retrieval documents")
    return {
        "question_index": record["dataset_row_index"],
        "dataset_sample_id": record["dataset_sample_id"],
        "question": record["question"],
        "retrieved_docs": retrieved_docs,
        "bm25_docs": baseline_docs,
        "retrieved_source_ids": [c["source_id"] for c in retrieved],
        "metrics": recall_metrics(list(gold), retrieved_docs, list(k_list)) if scored else {},
        "all_evidence_metrics": {
            f"AllEvidence@{k}": int(set(gold) <= set(retrieved_docs[:k])) for k in k_list
        }
        if scored
        else {},
        "bm25_metrics": recall_metrics(list(gold), baseline_docs, list(k_list)) if scored else {},
        **{key: value for key, value in result.items() if key not in ("candidates", "baseline")},
    }


def classify_pool_mechanism(record: Dict[str, Any], *, top_k: int, seed_k: int) -> Dict[str, Any]:
    """gold 是在哪一段掉出去的。"""
    hops = record["per_hop"]
    in_pool = [h["hop"] for h in hops if h["in_candidate_pool"]]
    scored = [h for h in hops if h["jev_score"] is not None]
    ranks = {h["hop"]: h["rank_in_hop"] for h in hops if h["rank_in_hop"] is not None}

    if not in_pool:
        mechanism = "never_in_any_pool"
    elif not scored:
        mechanism = "in_pool_but_never_scored"
    else:
        mechanism = "scored_but_below_top_k"

    # hop 0 差一点点进 seed：seed_k 之内才算被扩展轮用到，刚刚超出就是漏掉的那一类。
    hop0_rank = ranks.get(0)
    near_seed_cut = (
        hop0_rank is not None and seed_k < hop0_rank <= seed_k + NEAR_MISS_MARGIN
    )
    # 进了 hop0 的池子、后面某一跳却没进来（被挤出去了）
    dropped_after_first = bool(in_pool) and in_pool != list(range(min(in_pool), len(hops)))

    return {
        "mechanism": mechanism,
        "hops_in_pool": in_pool,
        "hops_scored": [h["hop"] for h in scored],
        "rank_by_hop": ranks,
        "hop0_rank": hop0_rank,
        "hop0_near_seed_cut": near_seed_cut,
        "dropped_after_first_pool": dropped_after_first,
    }


def classify_entity_reason(record: Dict[str, Any]) -> str:
    """gold 的抓手有没有出现在够得着的地方。

    抓手是 expansion_terms 真能考虑的那些东西：标题里大写词连成的短语，以及抠掉
    短语后剩下的词（见 sag2_langfuse.candidate_terms）。标题的**词的**出现与否不能
    用来判断够不够得着——被短语吞掉的词它永远看不到。

    `title_handles_in_seed_content` 只算**别的** seed 文档：gold 自己在 hop 0 的
    frontier 里时，它的标题当然出现在 seed 内容里，那是自己跟自己比。这一档单独
    归成 `gold_was_a_hop0_seed`——它 hop 0 就已经被找到了，掉出去跟够不够得着无关。

    分档按「从最接近成功到最没得救」排：选了却没上来 > 够得着但被问题词规则丢掉 >
    够得着但没进前 20 > 标题够不着但正文够得着 > 什么都够不着。
    """
    entities = record.get("entities") or {}
    if not entities:
        return "no_corpus_row"
    if entities.get("own_doc_was_a_seed"):
        return "gold_was_a_hop0_seed"
    if entities.get("title_handles_chosen"):
        return "title_handle_chosen_but_still_missed"
    if entities.get("title_handles_in_seed_and_dropped"):
        return "title_handle_in_seed_but_dropped_as_query_words"
    if entities.get("title_handles_in_seed_content"):
        return "title_handle_in_seed_not_chosen"
    if entities.get("body_handles_in_seed_content"):
        return "title_handle_absent_but_body_handle_reaches_seed"
    return "no_handle_reaches_seed"


async def run(args: argparse.Namespace) -> int:
    import aiohttp

    dataset_name = args.dataset
    k_list = tuple(int(k) for k in args.k_values.split(","))
    details_path = Path(args.run_dir) / dataset_name / "details.jsonl"
    missed = _load_missed_rows(
        details_path, k_index=max(k_list), all_questions=args.all_questions
    )
    if args.max_questions:
        missed = missed[: args.max_questions]
    if args.all_questions:
        print(f"重跑上次跑批里的全部题: {len(missed)}（来自 {details_path}）", flush=True)
    else:
        print(
            f"上次跑批里 final Recall@{max(k_list)} 没召回全的题: {len(missed)}"
            f"（来自 {details_path}）",
            flush=True,
        )

    corpus, records = common.load_dataset(dataset_name, args.dataset_dir)
    gold_by_id = common.gold_docs_by_id(records)
    position_by_id = common.row_index_by_id(records)
    for record in missed:
        sample_id = record["dataset_sample_id"]
        position = record["dataset_row_index"]
        if position != position_by_id.get(sample_id):
            raise ValueError(
                f"{sample_id}: details 里的位置 {position} 与问题文件里的 "
                f"{position_by_id.get(sample_id)} 不一致，跑批与当前数据不是同一份"
            )
    gold_rows = langfuse_tracing.gold_rows_for(corpus)

    config_path = Path(args.run_dir) / dataset_name / "config.json"
    question_type = "noul"
    name_extractor = "regex"
    if config_path.exists():
        run_config = json.loads(config_path.read_text())
        question_type = run_config.get("jev_question_type", "noul")
        name_extractor = run_config.get("name_extractor", "regex")
    elif args.run_dir is not None:
        print(f"警告: {config_path} 不存在，JEV 题型按默认 noul 处理", flush=True)

    index = common.open_index(
        dataset_name, corpus, dataset_dir=args.dataset_dir, cache_dir=args.sag2_cache_dir
    )
    print(f"SAG2 索引: {index.document_count} 篇 / {index.total} 段", flush=True)
    print(
        f"参数: candidate_k={args.candidate_k}，第 2 跳新候选上限={args.hop2_incoming_cap}，"
        f"JEV 题型={question_type}，名称抽取={name_extractor}",
        flush=True,
    )

    # 先读 .env：jev_settings 会把它加载进进程环境，下面的 Langfuse 凭据也来自同一份。
    settings = common.jev_settings(args.env_file)

    tracer = None
    if not args.no_langfuse:
        tracer = langfuse_tracing.Sag2Tracer.from_env(
            dataset_name=dataset_name,
            backend="sqlite",
            max_hops=args.sag2_max_hops,
            top_k=args.top_k,
            run_tag=args.langfuse_run_tag or f"badcase-{time.strftime('%Y%m%d')}",
            corpus=corpus,
        )
        if tracer.enabled:
            print(f"Langfuse 记录已开启: run_tag={tracer.run_tag}", flush=True)
        else:
            print("未启用 Langfuse 记录（缺凭据或未安装 langfuse），本次只出文件", flush=True)

    semaphore = asyncio.Semaphore(max(1, args.max_concurrency))
    out_rows: List[Dict[str, Any]] = []
    detail_rows: List[Dict[str, Any]] = []
    recovered_in_replay = 0
    failures = 0
    jev_usage = common.empty_usage()
    recorded_sample_id: Optional[str] = None
    started = time.perf_counter()

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as session:

        async def one(record: Dict[str, Any]) -> None:
            nonlocal recovered_in_replay, failures, recorded_sample_id
            async with semaphore:
                row_index = record["dataset_row_index"]
                question = record["question"]
                gold = gold_by_id[record["dataset_sample_id"]]
                client = common.RecordingJev(
                    common.make_jev_client(session, settings, question_type=question_type)
                )
                try:
                    result = await sag2.search_sag2(
                        index,
                        client,
                        question,
                        candidate_k=args.candidate_k,
                        seed_k=common.SEED_K,
                        max_hops=args.sag2_max_hops,
                        expansion_term_limit=common.EXPANSION_TERM_LIMIT,
                        hop2_incoming_cap=args.hop2_incoming_cap,
                        name_extractor=name_extractor,
                    )
                except Exception as exc:  # noqa: BLE001 - 单题失败不影响整批
                    failures += 1
                    # 中途失败时 result 拿不到，但已判完的跳实际花掉的量要算进来。
                    common.add_usage(jev_usage, common.usage_from_stages(client.stages))
                    print(f"第 {row_index} 题重跑失败: {type(exc).__name__}: {exc}", flush=True)
                    if tracer is not None:
                        tracer.record_question(
                            question=question,
                            sample_id=record["dataset_sample_id"],
                            row_index=row_index,
                            gold_docs=gold,
                            result=None,
                            stages=client.stages,
                            index=index,
                            gold_rows=gold_rows,
                            error=f"{type(exc).__name__}: {exc}",
                        )
                        if tracer.enabled and recorded_sample_id is None:
                            recorded_sample_id = record["dataset_sample_id"]
                    return

                situation = langfuse_tracing.gold_situation(
                    gold,
                    client.stages,
                    result,
                    index,
                    question=question,
                    gold_rows=gold_rows,
                    top_k=args.top_k,
                )
                stage_results = common.stage_rows(gold, index, client, result, k_list)
                question_usage = {field: result["jev_usage"][field] for field in common.USAGE_FIELDS}
                common.add_usage(jev_usage, question_usage)
                detail_rows.append(
                    details_row(
                        record, gold, result, dataset=dataset_name, top_k=args.top_k, k_list=k_list
                    )
                )
                if tracer is not None:
                    tracer.record_question(
                        question=question,
                        sample_id=record["dataset_sample_id"],
                        row_index=row_index,
                        gold_docs=gold,
                        result=result,
                        stages=client.stages,
                        index=index,
                        gold_rows=gold_rows,
                        stage_results=stage_results,
                    )
                    if tracer.enabled and recorded_sample_id is None:
                        recorded_sample_id = record["dataset_sample_id"]

                missed_here = [s for s in situation if not s["recovered_at_top_k"]]
                if not missed_here:
                    recovered_in_replay += 1
                final_key = f"h{args.sag2_max_hops}"
                for item in missed_here:
                    out_rows.append(
                        {
                            "dataset_row_index": row_index,
                            "dataset_sample_id": record["dataset_sample_id"],
                            "question": question,
                            "gold_title": item["title"],
                            "gold_doc": item["gold_doc"],
                            "final_rank": item["final_rank"],
                            "top_k": args.top_k,
                            "gold_count": len(gold),
                            "pool": classify_pool_mechanism(
                                item,
                                top_k=args.top_k,
                                seed_k=common.SEED_K,
                            ),
                            "entity_reason": classify_entity_reason(item),
                            "entities": item.get("entities") or {},
                            "per_hop": item["per_hop"],
                            "hop_metrics": stage_results.get(final_key, {}).get("metrics"),
                            "replay_metrics": {
                                name: entry.get("metrics")
                                for name, entry in stage_results.items()
                            },
                            "jev_usage": question_usage,
                        }
                    )

        # 逐块落盘：整批跑完再写的话，中途断掉前面全白跑。
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = out_dir / "sag2_badcase.jsonl"
        details_out_path = out_dir / "details.jsonl"
        written = 0
        details_written = 0
        with (
            jsonl_path.open("w", encoding="utf-8") as handle,
            details_out_path.open("w", encoding="utf-8") as details_handle,
        ):
            for start in range(0, len(missed), max(1, args.bench_size)):
                chunk = missed[start : start + max(1, args.bench_size)]
                if args.max_concurrency <= 1:
                    for record in chunk:
                        await one(record)
                else:
                    await asyncio.gather(*(one(record) for record in chunk))
                for row in out_rows[written:]:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                written = len(out_rows)
                handle.flush()
                for row in detail_rows[details_written:]:
                    details_handle.write(sag2.compact_json(row) + "\n")
                details_written = len(detail_rows)
                details_handle.flush()
                print(f"进度 {min(start + len(chunk), len(missed))}/{len(missed)}", flush=True)

    try:
        if tracer is not None:
            try:
                tracer.flush()
            finally:
                if tracer.failures:
                    print(f"Langfuse 有 {tracer.failures} 题没写成功", flush=True)
                if recorded_sample_id is not None:
                    written = tracer.check_written(recorded_sample_id)
                    if written is False:
                        print(
                            "Langfuse 回读失败——记录没有落地，检查 LANGFUSE_HOST 与密钥"
                            "（SDK 只在后台线程报错）",
                            flush=True,
                        )
                tracer.close()
    finally:
        index.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "sag2_badcase_summary.md"
    summary_path.write_text(
        render_summary(
            out_rows,
            questions_replayed=len(missed) - failures,
            failures=failures,
            recovered_in_replay=recovered_in_replay,
            elapsed_s=time.perf_counter() - started,
            run_dir=str(details_path),
            dataset=dataset_name,
            max_hops=args.sag2_max_hops,
            jev_usage=jev_usage,
            all_questions=args.all_questions,
        ),
        encoding="utf-8",
    )
    print(f"写出 {jsonl_path}（{len(out_rows)} 行）与 {summary_path}", flush=True)
    print(f"写出 {details_out_path}（{len(detail_rows)} 题）", flush=True)
    print(
        f"JEV 用量: 请求 {jev_usage['requests']}，判断 {jev_usage['judgments']}，"
        f"输入 {jev_usage['input_tokens']} tokens，输出 {jev_usage['output_tokens']} tokens",
        flush=True,
    )
    return 0


POOL_MECHANISM_LABELS = {
    "never_in_any_pool": "三跳的候选池里从来没有它",
    "in_pool_but_never_scored": "进了池子但没送到 JEV",
    "scored_but_below_top_k": "判了分，但最终排名在 top-k 之外",
}

ENTITY_REASON_LABELS = {
    "gold_was_a_hop0_seed": "hop 0 的 top-10 里就有它，最终仍没排进 top-k（纯排名问题）",
    "title_handle_chosen_but_still_missed": "标题抓手被选成扩展词了，仍然没排上来",
    "title_handle_in_seed_but_dropped_as_query_words": "标题抓手在别的 seed 里够得着，但它的词问题里都有，被 expansion_terms 的问题词规则丢掉",
    "title_handle_in_seed_not_chosen": "标题抓手在别的 seed 里够得着，却没进前 20 个扩展词",
    "title_handle_absent_but_body_handle_reaches_seed": "标题抓手在 seed 内容里一个都没有，只有正文抓手够得着",
    "no_handle_reaches_seed": "标题和正文的抓手都跟别的 seed 内容没有交集",
    "no_corpus_row": "语料里找不到这篇 gold",
}


def question_detail_lines(rows: Sequence[Dict[str, Any]]) -> List[str]:
    """逐题明细：每道题下每条 gold 的处境，以及它标题抓手的处境。"""
    lines: List[str] = []
    by_question: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        by_question[row["dataset_row_index"]].append(row)
    for row_index in sorted(by_question):
        group = by_question[row_index]
        lines.append(f"### 第 {row_index} 题 · {group[0]['dataset_sample_id']}")
        lines.append("")
        lines.append(f"{group[0]['question']}")
        lines.append("")
        for row in group:
            ranks = row["pool"]["rank_by_hop"] or {}
            rank_text = ", ".join(f"hop{k}={v}" for k, v in sorted(ranks.items())) or "无"
            lines.append(
                f"- **{row['gold_title']}** — {row['pool']['mechanism']} / "
                f"{row['entity_reason']}；各跳名次 {rank_text}；"
                f"最终第 {row['final_rank']}"
            )
            handles = row["entities"].get("title_handles") or []
            if handles:
                parts = []
                for handle in handles:
                    if handle["chosen_as_expansion_term"]:
                        where = "chosen@hop" + ",".join(
                            str(h) for h in handle["chosen_at_hop"]
                        )
                    elif handle["dropped_as_query_overlap"]:
                        where = "dropped:its-words-are-in-the-question"
                    elif handle["in_seed_content"]:
                        where = "in-another-seed"
                    else:
                        where = "not-in-any-seed"
                    ranked = handle.get("rank_in_scored_terms")
                    if ranked:
                        where += f",rank={ranked}/"
                        where += str(handle.get("scored_term_count") or "?")
                        where += f",ctx={handle['query_context_score']:.2f}"
                    parts.append(
                        f"{handle['term']}({handle['kind']},df="
                        f"{handle['document_frequency']},{where},"
                        f"lone={handle['lone_query_rank_of_gold']})"
                    )
                lines.append(f"  - 标题抓手：{', '.join(parts)}")
        lines.append("")
    return lines


def render_summary(
    rows: Sequence[Dict[str, Any]],
    *,
    questions_replayed: int,
    failures: int,
    recovered_in_replay: int,
    elapsed_s: float,
    run_dir: str,
    dataset: str,
    max_hops: int,
    jev_usage: Mapping[str, int] | None = None,
    all_questions: bool = False,
) -> str:
    mechanisms = collections.Counter(row["pool"]["mechanism"] for row in rows)
    entity_reasons = collections.Counter(row["entity_reason"] for row in rows)
    near_cut = sum(1 for row in rows if row["pool"]["hop0_near_seed_cut"])
    dropped = sum(1 for row in rows if row["pool"]["dropped_after_first_pool"])
    questions = {row["dataset_row_index"] for row in rows}

    lines = [
        "# SAG2 badcase：H=2 仍然没召回全的 gold",
        "",
        f"- 数据集：{dataset}，扩展轮数 {max_hops}",
        f"- 重跑题数：{questions_replayed}（重跑失败 {failures}）",
        f"- 重跑后一轮就召回全的题：{recovered_in_replay}"
        + (
            "（本次重跑的是原运行的全部题，其中包括上次已经召回全的题）"
            if all_questions
            else "（说明这部分上次没召回是 JEV 判分的随机性，不是稳定的漏召回）"
        ),
        f"- 仍然没进最终 top-k 的 gold：{len(rows)} 条，落在 {len(questions)} 道题上",
        f"- 用时：{elapsed_s:.0f} s",
        f"- 来源跑批：{run_dir}",
        "",
    ]
    if jev_usage:
        lines += [
            "## JEV 用量",
            "",
            "这次重跑真实发出的请求与消耗（失败题已判完的那几跳也计入）：",
            "",
            "| 请求 | 判断 | 输入 tokens | 输出 tokens |",
            "|---:|---:|---:|---:|",
            f"| {jev_usage.get('requests', 0)} | {jev_usage.get('judgments', 0)} | "
            f"{jev_usage.get('input_tokens', 0)} | {jev_usage.get('output_tokens', 0)} |",
            "",
        ]
    lines += [
        "## 掉在哪一段",
        "",
        "| 归类 | 条数 | 含义 |",
        "|---|---:|---|",
    ]
    for key, label in POOL_MECHANISM_LABELS.items():
        lines.append(f"| {key} | {mechanisms.get(key, 0)} | {label} |")
    lines += [
        "",
        f"- 其中 hop 0 排在 seed_k 之后 {NEAR_MISS_MARGIN} 名以内的「差一点」：{near_cut} 条",
        f"- 其中进了 hop 0 的池子、后面某一跳又被挤出去的：{dropped} 条",
        "",
        "## 抓手够不够得着",
        "",
        "| 归类 | 条数 | 含义 |",
        "|---|---:|---|",
    ]
    for key, label in ENTITY_REASON_LABELS.items():
        lines.append(f"| {key} | {entity_reasons.get(key, 0)} | {label} |")

    lines += ["", "## 逐题明细", ""]
    lines += question_detail_lines(rows)
    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, default="musique")
    parser.add_argument("--dataset-dir", type=Path, default=common.DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="上一次跑批的输出目录（里面有 <dataset>/details.jsonl）；缺省取 output/sag2/ 下最新的一份",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "output" / "sag2" / "badcase"
    )
    parser.add_argument("--max-questions", type=int, default=0, help="只跑前若干题（0=全部）")
    parser.add_argument(
        "--all-questions",
        action="store_true",
        help="重跑原运行里的全部题，而不只是 Recall@k < 1 的题（k 取 --k-values 里最大的）",
    )
    parser.add_argument("--max-concurrency", type=int, default=8)
    parser.add_argument("--bench-size", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--k-values", type=str, default="1,2,5,10")
    parser.add_argument("--sag2-cache-dir", type=Path, default=None)
    parser.add_argument("--sag2-max-hops", type=int, default=common.MAX_HOPS)
    parser.add_argument("--candidate-k", type=int, default=common.CANDIDATE_K)
    parser.add_argument(
        "--hop2-incoming-cap",
        type=int,
        default=sag2.HOP2_INCOMING_CAP,
        help="第 2 跳最多送入多少条本跳新候选（会等量换掉已判过的旧候选）",
    )
    parser.add_argument(
        "--env-file", type=Path, default=Path(os.getenv("SAG_ENV_FILE", ROOT / ".env"))
    )
    parser.add_argument("--langfuse-run-tag", type=str, default=None)
    parser.add_argument("--no-langfuse", action="store_true", help="不发 Langfuse，只出文件")
    args = parser.parse_args(argv)
    if args.run_dir is None:
        args.run_dir = newest_run_dir(args.dataset)
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    return asyncio.run(run(parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
