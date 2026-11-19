#!/usr/bin/env python3
"""
不重跑检索，量「SAG2 漏掉的 gold 卡在扩展词这一步的哪里」。

分两段：

  1. 建快照（--build-snapshot）：从 Langfuse 的 trace 里把每题还原成「hop-0 的 10 个
     seed + 全量候选扩展词及分项 + 每条 gold 的抓手」，落成一个 jsonl。只有这一段用网络，
     凭据从 LANGFUSE_HOST / LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY 读（--env-file
     缺省读项目根目录的 .env），不打印不落盘。
  2. 离线扫描（默认）：只读快照 + 本地 SQLite 索引，回答下面这些问题，输出 markdown。

    - 漏掉的 gold 分档：抓手够不够得着、是不是候选、在候选里排第几；
    - 换扩展词打分公式，抓手能进前 20 的能多几条；
    - 只加大扩展词名额、以及名额和召回深度一起加，gold 能不能进 hop-1 候选池；
    - gold 在原始问题的 BM25 表达式下排第几。

第 2 段开头有一次自检：用快照里记的 hop-1 实际扩展词重放 hop-1 召回，池成员必须与 trace
里记的一致。对不上就只出自检结果，后面的数不出——重放错了的话那些数没法用。

hop-1 的池 = 保护候选（hop-0 前 5）∪ 携带（hop-0 的 10 个 seed）∪ 本跳新召回。漏掉前两项
会让自检对不上。
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import sag2  # noqa: E402

DEFAULT_SNAPSHOT = ROOT / "output" / "sag2" / "sweep_snapshot.jsonl"
DEEP = 600
LONE_WINDOW = 300
TOP_K = 10

BUCKET_IN_SEED_NOT_CHOSEN = "title_handle_in_seed_not_chosen"
BUCKET_ABSENT_BODY_REACHES = "title_handle_absent_but_body_handle_reaches_seed"
BUCKET_CHOSEN_BUT_MISSED = "title_handle_chosen_but_still_missed"
BUCKET_HOP0_SEED = "gold_was_a_hop0_seed"
BUCKET_DROPPED = "title_handle_in_seed_but_dropped_as_query_words"
BUCKET_NONE = "no_handle_reaches_seed"
BUCKET_NO_CORPUS_ROW = "no_corpus_row"

BUCKET_ORDER = [
    BUCKET_ABSENT_BODY_REACHES,
    BUCKET_IN_SEED_NOT_CHOSEN,
    BUCKET_CHOSEN_BUT_MISSED,
    BUCKET_HOP0_SEED,
    BUCKET_DROPPED,
    BUCKET_NONE,
    BUCKET_NO_CORPUS_ROW,
]


# ---------------------------------------------------------------- 建快照


def build_snapshot(args: argparse.Namespace, out_path: Path) -> int:
    import analyze_sag2_badcase as ana  # noqa: PLC0415
    import sag2_common as common  # noqa: PLC0415
    import sag2_langfuse  # noqa: PLC0415
    from run_sag2_badcase import _load_missed_rows  # noqa: PLC0415

    reader = ana.TraceReader.from_env(args.env_file)
    if reader is None:
        print(
            "缺 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY，读不了 trace。"
            "把三项写进 .env 或用 --env-file 指定。",
            flush=True,
        )
        return 2

    corpus, question_records = common.load_dataset(args.dataset, args.dataset_dir)
    gold_by_id = common.gold_docs_by_id(question_records)
    gold_rows = sag2_langfuse.gold_rows_for(corpus)
    index = common.open_index(
        args.dataset, corpus, dataset_dir=args.dataset_dir, cache_dir=args.sag2_cache_dir
    )
    print(f"SAG2 索引：{index.document_count} 篇 / {index.total} 段", flush=True)

    details_path = Path(args.run_dir) / args.dataset / "details.jsonl"
    missed = _load_missed_rows(details_path)
    if args.max_questions:
        missed = missed[: args.max_questions]
    print(f"上次跑批里 final Recall@10 没召回全的题：{len(missed)}", flush=True)

    snapshot: List[Dict[str, Any]] = []
    missing: List[int] = []
    for position, record in enumerate(missed, 1):
        trace = reader.fetch(
            sag2_langfuse.trace_id_for(
                args.dataset, args.langfuse_run_tag, record["dataset_sample_id"]
            )
        )
        if trace is None:
            missing.append(record["dataset_row_index"])
            continue
        observations = ana.observations_by_name(trace)
        if "hop0·judge" not in observations:
            missing.append(record["dataset_row_index"])
            continue

        seeds = ana.frontier_from_trace(observations, index)
        scored = index.expansion_terms(
            record["question"],
            [{k: v for k, v in seed.items() if k != "_full_doc"} for seed in seeds],
            DEEP,
        )
        recorded = list(
            (observations.get("hop1·retrieve") or {}).get("input", {}).get("terms") or []
        )
        rows, _rebuild = ana.rebuild_question(
            trace,
            index=index,
            record=record,
            gold_docs=gold_by_id[record["dataset_sample_id"]],
            gold_rows=gold_rows,
            deep=DEEP,
            lone_window=LONE_WINDOW,
            top_k=TOP_K,
            scored_terms=scored,
        )
        snapshot.append(
            {
                "dataset_row_index": record["dataset_row_index"],
                "dataset_sample_id": record["dataset_sample_id"],
                "question": record["question"],
                "seeds": [
                    {
                        "chunk_id": seed["id"],
                        # expansion_terms 会在每个候选词上记 seed_document_id，缺了会 KeyError。
                        "document_id": seed["document_id"],
                        "title": seed["title"],
                        "content": seed["content"],
                        # 判池成员要用 full_doc：chunk 正文经过分句整理，拼出来的
                        # `title\ncontent` 与 full_doc 在多段文档上并不相等。
                        "full_doc": seed["_full_doc"],
                        "jev_score": seed["jev_score"],
                    }
                    for seed in seeds
                ],
                "scored_terms": [
                    {
                        "term": item["term"],
                        "kind": item["kind"],
                        "score": item["score"],
                        "unweighted_score": item["unweighted_score"],
                        "term_frequency": item["term_frequency"],
                        "document_frequency": item["document_frequency"],
                        "query_context_score": item["query_context_score"],
                        "seed_weight": item["seed_weight"],
                    }
                    for item in scored
                ],
                "rebuild_exact": (
                    [item["term"] for item in scored[: common.EXPANSION_TERM_LIMIT]]
                    == recorded
                ),
                "golds": [
                    {
                        "gold_doc": row["gold_doc"],
                        "final_rank": row["final_rank"],
                        "per_hop": row["per_hop"],
                        "handles": row["entities"],
                        "pool": row["pool"],
                    }
                    for row in rows
                ],
            }
        )
        if position % 50 == 0:
            print(f"进度 {position}/{len(missed)}", flush=True)

    index.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for item in snapshot:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    exact = sum(1 for item in snapshot if item["rebuild_exact"])
    print(
        f"写出 {out_path}：{len(snapshot)} 题 / "
        f"{sum(len(item['golds']) for item in snapshot)} 条 gold / "
        f"扩展词重建相等 {exact} / trace 取不到 {len(missing)}",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------- 离线扫描


def title_handles(gold: Dict[str, Any]) -> List[Dict[str, Any]]:
    return (gold["handles"] or {}).get("title_handles") or []


def useful_handles(gold: Dict[str, Any]) -> List[Dict[str, Any]]:
    """单独拿它一个去查，就能把 gold 送进前 TOP_K 的标题抓手。"""
    return [
        handle
        for handle in title_handles(gold)
        if handle.get("lone_query_rank_of_gold") is not None
        and handle["lone_query_rank_of_gold"] <= TOP_K
    ]


def bucket_of(gold: Dict[str, Any]) -> str:
    """与 run_sag2_badcase.classify_entity_reason 同一口径。"""
    entities = gold["handles"]
    if not entities:
        return BUCKET_NO_CORPUS_ROW
    if entities.get("own_doc_was_a_seed"):
        return BUCKET_HOP0_SEED
    if entities.get("title_handles_chosen"):
        return BUCKET_CHOSEN_BUT_MISSED
    if entities.get("title_handles_in_seed_and_dropped"):
        return BUCKET_DROPPED
    if entities.get("title_handles_in_seed_content"):
        return BUCKET_IN_SEED_NOT_CHOSEN
    if entities.get("body_handles_in_seed_content"):
        return BUCKET_ABSENT_BODY_REACHES
    return BUCKET_NONE


class Replay:
    """离线重放用到的索引读法，与 sag2.search_sag2 的 hop-1 一致。"""

    def __init__(self, index, snapshot: Sequence[Dict[str, Any]], candidate_k: int) -> None:
        self.index = index
        self.candidate_k = candidate_k
        self.by_row = {item["dataset_row_index"]: item for item in snapshot}
        self.terms: Dict[int, List[dict]] = {}
        self.expression: Dict[int, str] = {}
        self.hop0: Dict[int, List[dict]] = {}
        for item in snapshot:
            row_index = item["dataset_row_index"]
            self.expression[row_index] = index.match_query(item["question"])
            self.hop0[row_index] = index.retrieve(
                self.expression[row_index], set(), candidate_k
            )
            self.terms[row_index] = index.expansion_terms(
                item["question"], item["seeds"], DEEP
            )

    def hop1_pool(self, row_index: int, limit: int, retrieve_k: int) -> set:
        item = self.by_row[row_index]
        pool = {hit["full_doc"] for hit in self.hop0[row_index][:5]}
        pool |= {seed["full_doc"] for seed in item["seeds"]}
        terms = self.terms[row_index][:limit]
        if not terms:
            return pool
        seen = {hit["id"] for hit in self.hop0[row_index]}
        hits, _queries = self.index.retrieve_expansion(
            self.expression[row_index], terms, seen, retrieve_k
        )
        pool |= {hit["full_doc"] for hit in hits}
        return pool


def self_check(replay: Replay, snapshot: Sequence[Dict[str, Any]]) -> Tuple[int, int, List[tuple]]:
    agree = disagree = 0
    mismatch: List[tuple] = []
    for item in snapshot:
        row_index = item["dataset_row_index"]
        pool = replay.hop1_pool(row_index, limit=20, retrieve_k=replay.candidate_k)
        for gold in item["golds"]:
            recorded = next(
                (
                    entry["in_candidate_pool"]
                    for entry in (gold["per_hop"] or [])
                    if entry["hop"] == 1
                ),
                None,
            )
            if recorded is None:
                continue
            if (gold["gold_doc"] in pool) == recorded:
                agree += 1
            else:
                disagree += 1
                mismatch.append((row_index, recorded, gold["gold_doc"] in pool))
    return agree, disagree, mismatch


def restore_components(term: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """从快照的分项还原 (tf, idf, ctx, seed 权重)。"""
    tf = term["term_frequency"]
    ctx = term["query_context_score"]
    unweighted = term["unweighted_score"]
    # tf >= 1、ctx >= 0，所以 (1+ln tf)*(1+ctx) >= 1，不需要再判 0。
    base = (1 + math.log(tf)) * (1 + ctx)
    idf = unweighted / base
    return tf, idf, ctx, term["seed_weight"]


SCORING_VARIANTS: Dict[str, Callable[[float, float, float, float], float]] = {
    "基线 (1+ctx)": lambda tf, idf, ctx, w: (1 + math.log(tf)) * idf * (1 + ctx) * w,
    "去掉 ctx": lambda tf, idf, ctx, w: (1 + math.log(tf)) * idf * w,
    "ctx×0.25": lambda tf, idf, ctx, w: (1 + math.log(tf)) * idf * (1 + 0.25 * ctx) * w,
    "sqrt(1+ctx)": lambda tf, idf, ctx, w: (1 + math.log(tf)) * idf * math.sqrt(1 + ctx) * w,
    "ctx 封顶 3": lambda tf, idf, ctx, w: (1 + math.log(tf)) * idf * (1 + min(ctx, 3)) * w,
    "ctx 封顶 8": lambda tf, idf, ctx, w: (1 + math.log(tf)) * idf * (1 + min(ctx, 8)) * w,
    "idf 平方": lambda tf, idf, ctx, w: (1 + math.log(tf)) * idf * idf * (1 + ctx) * w,
    "idf^1.5 + ctx 封顶 8": lambda tf, idf, ctx, w: (
        (1 + math.log(tf)) * idf**1.5 * (1 + min(ctx, 8)) * w
    ),
}


def render(snapshot: Sequence[Dict[str, Any]], replay: Replay, check: Tuple[int, int, List]) -> str:
    agree, disagree, mismatch = check
    golds = [(item, gold) for item in snapshot for gold in item["golds"]]
    counters = collections.Counter(bucket_of(gold) for _item, gold in golds)

    lines = [
        "# SAG2 扩展词这一步的离线扫描",
        "",
        f"- 题数 {len(snapshot)}，漏掉的 gold {len(golds)} 条",
        "- 来源：Langfuse trace 还原的快照 + 本地索引；没有调用判分服务",
        "",
        "## 重放自检",
        "",
        f"用快照里记的 hop-1 实际扩展词重放 hop-1 召回，池成员与 trace 记的一致 "
        f"**{agree}** 条、不一致 **{disagree}** 条。",
        "",
    ]
    if disagree:
        lines += ["> 自检没过，下面的数不能用。前几条不一致：", ""]
        lines += [
            f"- 第 {row_index} 题：trace 记 {recorded}，重放得 {got}"
            for row_index, recorded, got in mismatch[:10]
        ]
        lines += [""]
        return "\n".join(lines) + "\n"

    lines += [
        "## 一、漏掉的 gold 分档",
        "",
        "| 档 | 条数 | 抓手够得着(单独查进前10) | 其中抓手是候选 |",
        "|---|---:|---:|---:|",
    ]
    for key in BUCKET_ORDER:
        group = [gold for _item, gold in golds if bucket_of(gold) == key]
        if not group:
            continue
        reachable = sum(1 for gold in group if useful_handles(gold))
        as_candidate = sum(
            1
            for gold in group
            if any(handle["in_seed_content"] for handle in useful_handles(gold))
        )
        lines.append(f"| `{key}` | {counters[key]} | {reachable} | {as_candidate} |")

    # ---- 二、换打分公式 ----
    lines += [
        "",
        "## 二、换扩展词打分公式，A 档的抓手能进前 20 的能多几条",
        "",
        "| 改法 | A 档进来 | 全部进来 |",
        "|---|---:|---:|",
    ]
    for name, rescore in SCORING_VARIANTS.items():
        stats = collections.Counter()
        for item in snapshot:
            rescored = []
            for term in item["scored_terms"]:
                tf, idf, ctx, weight = restore_components(term)
                rescored.append((rescore(tf, idf, ctx, weight), term["term"]))
            rescored.sort(key=lambda pair: (-pair[0], sag2.COLLATOR.sort_key(pair[1])))
            top = {term for _score, term in rescored[:20]}
            for gold in item["golds"]:
                if any(
                    handle["term"] in top
                    for handle in useful_handles(gold)
                    if handle["in_seed_content"]
                ):
                    stats[bucket_of(gold)] += 1
        lines.append(
            f"| {name} | {stats[BUCKET_IN_SEED_NOT_CHOSEN]} | {sum(stats.values())} |"
        )

    # ---- 三、只加大名额 ----
    lines += [
        "",
        "## 三、只加大扩展词名额（`expansion_term_limit`），gold 进 hop-1 池的变化",
        "",
        "`retrieve_expansion` 把扩展词按名次交错合并，`candidate_k` 的位置由所有词轮流分，",
        "所以词越多每个词分到的名次越浅——这一列要看住「抓手已经被选中」那批有没有掉。",
        "",
        "| 名额 | gold 进 hop-1 池 | A 档 | B 档 | 抓手已被选中那批 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for limit in (20, 25, 30, 40, 60, 100):
        in_pool = collections.Counter()
        totals = collections.Counter()
        for item in snapshot:
            row_index = item["dataset_row_index"]
            pool = replay.hop1_pool(row_index, limit, replay.candidate_k)
            for gold in item["golds"]:
                key = bucket_of(gold)
                totals[key] += 1
                if gold["gold_doc"] in pool:
                    in_pool[key] += 1
        label = f"{limit}（基线）" if limit == 20 else str(limit)
        lines.append(
            f"| {label} | {sum(in_pool.values())}/{sum(totals.values())} | "
            f"{in_pool[BUCKET_IN_SEED_NOT_CHOSEN]}/{totals[BUCKET_IN_SEED_NOT_CHOSEN]} | "
            f"{in_pool[BUCKET_ABSENT_BODY_REACHES]}/{totals[BUCKET_ABSENT_BODY_REACHES]} | "
            f"{in_pool[BUCKET_CHOSEN_BUT_MISSED]}/{totals[BUCKET_CHOSEN_BUT_MISSED]} |"
        )

    # ---- 四、名额 + 召回深度 ----
    lines += [
        "",
        "## 四、名额和召回深度（`candidate_k`）一起加",
        "",
        "| 名额 / candidate_k | gold 进 hop-1 池 | A 档 | B 档 | 抓手已被选中那批 |",
        "|---|---:|---:|---:|---:|",
    ]
    for limit, retrieve_k in ((20, 100), (40, 200), (60, 300), (100, 500)):
        in_pool = collections.Counter()
        totals = collections.Counter()
        for item in snapshot:
            row_index = item["dataset_row_index"]
            pool = replay.hop1_pool(row_index, limit, retrieve_k)
            for gold in item["golds"]:
                key = bucket_of(gold)
                totals[key] += 1
                if gold["gold_doc"] in pool:
                    in_pool[key] += 1
        lines.append(
            f"| {limit} / {retrieve_k} | {sum(in_pool.values())}/{sum(totals.values())} | "
            f"{in_pool[BUCKET_IN_SEED_NOT_CHOSEN]}/{totals[BUCKET_IN_SEED_NOT_CHOSEN]} | "
            f"{in_pool[BUCKET_ABSENT_BODY_REACHES]}/{totals[BUCKET_ABSENT_BODY_REACHES]} | "
            f"{in_pool[BUCKET_CHOSEN_BUT_MISSED]}/{totals[BUCKET_CHOSEN_BUT_MISSED]} |"
        )

    # ---- 五、gold 在原始问题上的 BM25 名次 ----
    lines += [
        "",
        "## 五、gold 在原始问题的 BM25 表达式下排第几（窗口 1000）",
        "",
        "| 档 | 条数 | 前 1000 内 | 名次中位 | 前 100 内 |",
        "|---|---:|---:|---:|---:|",
    ]
    per_bucket: Dict[str, List[Optional[int]]] = collections.defaultdict(list)
    for item in snapshot:
        positions = {
            hit["full_doc"]: rank
            for rank, hit in enumerate(
                replay.index.retrieve(
                    replay.expression[item["dataset_row_index"]], set(), 1000
                ),
                1,
            )
        }
        for gold in item["golds"]:
            per_bucket[bucket_of(gold)].append(positions.get(gold["gold_doc"]))
    for key in BUCKET_ORDER:
        ranks = per_bucket.get(key) or []
        if not ranks:
            continue
        found = sorted(rank for rank in ranks if rank)
        median = f"{statistics.median(found):.0f}" if found else "—"
        lines.append(
            f"| `{key}` | {len(ranks)} | {len(found)} | {median} | "
            f"{sum(1 for rank in found if rank <= 100)} |"
        )

    # ---- 六、进池不等于召回 ----
    judged = [gold for _item, gold in golds if gold.get("final_rank")]
    lines += [
        "",
        "## 六、进池不等于召回",
        "",
        "`final_rank` 是 gold 在**最后一跳判分后的候选列表**里的位置；中间跳过、但没进最后"
        "一跳候选的 gold 这里是空的，所以空值不等于「三跳都没进过池」。",
        "",
        f"漏掉的 {len(golds)} 条里有 **{len(judged)}** 条出现在最终候选列表里。",
        "",
        "| 最终名次 | 条数 |",
        "|---|---:|",
    ]
    ranked = sorted(gold["final_rank"] for gold in judged)
    for low, high in ((11, 11), (12, 15), (16, 20), (21, 30), (31, 50), (51, 100)):
        count = sum(1 for rank in ranked if low <= rank <= high)
        label = str(low) if low == high else f"{low}–{high}"
        lines.append(f"| {label} | {count} |")
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    snapshot_path = Path(args.snapshot)
    if args.build_snapshot:
        if not args.langfuse_run_tag:
            print("--build-snapshot 要配 --langfuse-run-tag（跟写 trace 时用的那个一致）", flush=True)
            return 2
        if args.run_dir is None:
            from run_sag2_badcase import newest_run_dir  # noqa: PLC0415

            args.run_dir = newest_run_dir(args.dataset)
        return build_snapshot(args, snapshot_path)

    if not snapshot_path.exists():
        print(f"没有快照 {snapshot_path}，先跑 --build-snapshot", flush=True)
        return 2
    with snapshot_path.open(encoding="utf-8") as handle:
        snapshot = [json.loads(line) for line in handle]

    import sag2_common as common  # noqa: PLC0415

    corpus, _records = common.load_dataset(args.dataset, args.dataset_dir)
    index = common.open_index(
        args.dataset, corpus, dataset_dir=args.dataset_dir, cache_dir=args.sag2_cache_dir
    )
    print(f"SAG2 索引：{index.document_count} 篇 / {index.total} 段", flush=True)

    replay = Replay(index, snapshot, common.CANDIDATE_K)
    check = self_check(replay, snapshot)
    report = render(snapshot, replay, check)
    index.close()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"写出 {out_path}（自检 一致 {check[0]} / 不一致 {check[1]}）", flush=True)
    return 0 if check[1] == 0 else 1


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, default="musique")
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "sag2" / "sweep_report.md")
    parser.add_argument("--sag2-cache-dir", type=Path, default=None)
    parser.add_argument(
        "--build-snapshot", action="store_true", help="先从 Langfuse 建快照（需要凭据）"
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="上一次跑批的输出目录，读它的 <dataset>/details.jsonl；缺省取最新的一份",
    )
    parser.add_argument("--langfuse-run-tag", type=str, default=None)
    parser.add_argument(
        "--env-file", type=Path, default=Path(os.getenv("SAG_ENV_FILE", ROOT / ".env"))
    )
    parser.add_argument("--max-questions", type=int, default=0, help="只建前若干题的快照")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
