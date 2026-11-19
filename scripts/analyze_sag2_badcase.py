#!/usr/bin/env python3
"""
SAG2 badcase 分析：不重跑检索，从已经写进 Langfuse 的 trace 里算「H=2 为什么还漏这么多」。

为什么不用重跑：每一题每一跳召回了什么、判了谁、选了哪些扩展词、gold 站在哪，都已经
在 trace 里；唯一 trace 里没有的是「gold 的标题抓手在全部候选词里排第几」，而这个用本地
索引重算一次 expansion_terms 就有——纯 SQLite，不花 JEV 的钱。所以这个脚本在 JEV 不可用
或不想再花钱的时候都能跑。

自检放在最前面：拿 trace 里记的 frontier 重算 expansion_terms，把它的前 20 个扩展词跟
trace 里 hop-1 实际用的词逐一对照。对不上就说明重建错了，那一题的抓手名次、上下文分、
「单独查这个词能不能召回」都不写进统计，只在报告里计数。这一步是整篇结论的支点。

抓手的取法与 expansion_terms 一致（sag2_langfuse.candidate_terms）：大写词连成的短语，
以及抠掉短语后剩下的词。用词而不是用短语会得出相反的结论，所以两边共用同一份代码。

凭据从 LANGFUSE_HOST / LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY 读（--env-file 缺省读
项目根目录的 .env），不打印、不落盘。只需要标准库，不需要 langfuse 包。

输出：
  <output-dir>/sag2_badcase_analysis.jsonl  一行一条没进最终 top-k 的 gold
  <output-dir>/sag2_badcase_analysis.md     上面那份的汇总，以及逐题明细
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import sag2  # noqa: E402
import sag2_common as common  # noqa: E402
import sag2_langfuse  # noqa: E402
from run_sag2_badcase import (  # noqa: E402
    ENTITY_REASON_LABELS,
    POOL_MECHANISM_LABELS,
    _load_missed_rows,
    classify_entity_reason,
    classify_pool_mechanism,
    newest_run_dir,
    question_detail_lines,
)

# 与 sag2_langfuse 的写侧默认地址一致。
DEFAULT_LANGFUSE_HOST = "http://localhost:3000"


class TraceReader:
    """按 trace id 从 Langfuse 的 HTTP API 取 trace。缺凭据时返回 None。"""

    def __init__(self, host: str, public_key: str, secret_key: str) -> None:
        self.host = host.rstrip("/")
        self._auth = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
        self.failures = 0

    @classmethod
    def from_env(cls, env_file: Optional[Path] = None) -> Optional["TraceReader"]:
        """读凭据。给了 env_file 就先把它加载进进程环境（已存在的变量不覆盖）。"""
        if env_file is not None:
            from dotenv import load_dotenv

            load_dotenv(Path(env_file))
        public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
        secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
        if not (public_key and secret_key):
            return None
        return cls(
            os.environ.get("LANGFUSE_HOST") or DEFAULT_LANGFUSE_HOST,
            public_key,
            secret_key,
        )

    def fetch(self, trace_id: str) -> Optional[Dict[str, Any]]:
        request = urllib.request.Request(
            f"{self.host}/api/public/traces/{trace_id}",
            headers={"Authorization": f"Basic {self._auth}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read())
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
            self.failures += 1
            return None


def chunk_row(index, chunk_id: int) -> Optional[Dict[str, Any]]:
    """按 id 取段落。按标题取是不行的：musique 一个标题会跨好几个段落。"""
    row = index.db.execute(
        "SELECT title, content, full_doc, document_id FROM chunks WHERE id = ?", (chunk_id,)
    ).fetchone()
    if row is None:
        return None
    return {"title": row[0], "content": row[1], "full_doc": row[2], "document_id": row[3]}


def observations_by_name(trace) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for observation in trace.get("observations") or []:
        out.setdefault(observation["name"], observation)
    return out


def frontier_from_trace(observations, index):
    """trace 里记的 hop-0 frontier = expansion_terms 实际拿到的 seeds。

    `sag2.py` 把 `jev` 这一跳的 `scores` 按 `ranked()`（-jev_score, -fusion_score,
    id）排好写出来，`hop0·judge` 记的就是它的前 10 个，也就是 `search_sag2` 里
    `frontier[:seed_k]` 的那一批。所以这不需要猜。
    """
    scores = (observations["hop0·judge"].get("output") or {}).get("top_scores") or []
    seeds = []
    for entry in scores[: common.SEED_K]:
        row = chunk_row(index, entry["id"])
        if row is None:
            continue
        seeds.append(
            {
                "id": entry["id"],
                "document_id": row["document_id"],
                "title": row["title"],
                "content": row["content"],
                "jev_score": entry["score"],
                "_full_doc": row["full_doc"],
            }
        )
    return seeds


def chosen_terms_by_hop(observations) -> Dict[int, Dict[str, float]]:
    """每一跳实际用的扩展词及其分（hop 0 是 BM25，没有扩展词）。"""
    chosen: Dict[int, Dict[str, float]] = {}
    for name, observation in observations.items():
        if not (name.startswith("hop") and name.endswith("·retrieve")):
            continue
        entry = observation.get("input") or {}
        if entry.get("stage") not in ("bm25", "expansion") or not entry.get("terms"):
            continue
        hop = int(name[len("hop") : -len("·retrieve")])
        chosen[hop] = {
            term["term"]: float(term.get("score") or 0.0)
            for term in (observation.get("metadata") or {}).get("term_scores") or []
        }
    return chosen


def rebuild_question(
    trace,
    *,
    index,
    record: Dict[str, Any],
    gold_docs: Sequence[str],
    gold_rows: Dict[str, Dict[str, str]],
    deep: int,
    lone_window: int,
    top_k: int,
    scored_terms: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """把一条 trace 还原成一行行 gold 处境，外加这道题的重建自检结果。

    gold 段落与 `gold{n}·situation` 的顺序一一对应（gold_situation 就是这么发的），
    但仍用 span 里的标题核对一次，对不上就不认这条，免得把结论安到别的 gold 上。

    `scored_terms` 是这道题同一批 seed、同一 `deep` 下的 `expansion_terms` 结果。
    调用方已经算过时传进来，省掉重复计算；不传就现算。
    """
    observations = observations_by_name(trace)
    question = record["question"]
    seeds = frontier_from_trace(observations, index)
    chosen = chosen_terms_by_hop(observations)
    scored = (
        list(scored_terms)
        if scored_terms is not None
        else index.expansion_terms(
            question,
            [{k: v for k, v in s.items() if k != "_full_doc"} for s in seeds],
            deep,
        )
    )
    positioned = {item["term"]: i for i, item in enumerate(scored, 1)}
    # 按原序比，不排序：分相同的时候 expansion_terms 用 COLLATOR 决定先后，排序比较会
    # 把这个信息丢掉，等于放宽了自检。顺序一致才算重建对了。
    offline = [item["term"] for item in scored[: common.EXPANSION_TERM_LIMIT]]
    recorded = list(
        (observations.get("hop1·retrieve") or {}).get("input", {}).get("terms") or []
    )
    rebuild = {
        "exact": offline == recorded,
        "no_expansion": "hop1·retrieve" not in observations,
        "offline": offline,
        "recorded": recorded,
        "frontier": [
            {"id": s["id"], "title": s["title"], "jev_score": s["jev_score"]}
            for s in seeds
        ],
        "scored_term_count": len(scored),
        "chosen_context_scores": [
            item["query_context_score"] for item in scored[: common.EXPANSION_TERM_LIMIT]
        ],
        "chosen_terms": {str(hop): sorted(terms) for hop, terms in chosen.items()},
    }

    query_terms = set(sag2.tokenize(question))
    rows: List[Dict[str, Any]] = []
    for position, gold_doc in enumerate(gold_docs, 1):
        observation = observations.get(f"gold{position}·situation")
        if observation is None:
            # span 缺失的 gold 不进统计，但要报出来：否则它会无声地从报告里消失。
            rebuild.setdefault("missing_situation_spans", []).append(position)
            continue
        output = observation.get("output") or {}
        if output.get("title") != gold_doc.split("\n", 1)[0]:
            rebuild.setdefault("gold_title_mismatch", []).append(position)
            continue
        final_rank = output.get("final_rank")
        if final_rank is not None and final_rank <= top_k:
            continue
        per_hop = output.get("per_hop") or []
        own_is_seed = any(s["_full_doc"] == gold_doc for s in seeds)

        if gold_doc not in gold_rows:
            entities: Dict[str, Any] = {}
        else:
            others = [
                sag2_langfuse.handle_set(s["content"])
                for s in seeds
                if s["_full_doc"] != gold_doc
            ]
            entities = sag2_langfuse.gold_entities(
                gold_rows[gold_doc],
                index,
                query_terms=query_terms,
                seed_terms=set().union(*others) if others else set(),
                own_doc_in_seeds=own_is_seed,
                chosen_by_hop=chosen,
                lone_k=lone_window,
            )
            for handle in entities.get("title_handles") or []:
                rank = positioned.get(handle["term"])
                handle["rank_in_scored_terms"] = rank
                handle["scored_term_count"] = len(scored)
                if rank:
                    item = scored[rank - 1]
                    handle["score"] = item["score"]
                    handle["term_frequency"] = item["term_frequency"]
                    handle["query_context_score"] = item["query_context_score"]

        item = {
            "gold_doc": gold_doc,
            "title": gold_doc.split("\n", 1)[0],
            "per_hop": per_hop,
            "final_rank": final_rank,
            "recovered_at_top_k": False,
            "entities": entities,
        }
        rows.append(
            {
                "dataset_row_index": record["dataset_row_index"],
                "dataset_sample_id": record["dataset_sample_id"],
                "question": question,
                "gold_title": item["title"],
                "gold_doc": gold_doc,
                "final_rank": final_rank,
                "top_k": top_k,
                "gold_count": len(gold_docs),
                "pool": classify_pool_mechanism(item, top_k=top_k, seed_k=common.SEED_K),
                "entity_reason": classify_entity_reason(item),
                "entities": entities,
                "per_hop": per_hop,
                "rebuild_exact": rebuild["exact"],
            }
        )
    return rows, rebuild


def useful_handles(row: Dict[str, Any], top_k: int) -> List[Dict[str, Any]]:
    """单独拿它一个去查就能把 gold 拉进前 top_k 条的标题抓手。

    `lone_query_rank_of_gold` 是拿这一个词去查时 gold 的排名，窗口 300。它是「这个抓手
    值不值得用」的直接证据，不是间接推断。

    这里**不**排除被 sag2.py 扩展词规则丢掉的那些：它们本来能把 gold 拉进池子，是被
    规则挡掉的，那正是要报出来的一档。
    """
    handles = (row["entities"] or {}).get("title_handles") or []
    return [
        handle
        for handle in handles
        if handle["lone_query_rank_of_gold"] is not None
        and handle["lone_query_rank_of_gold"] <= top_k
    ]


def one_term_away(row: Dict[str, Any], top_k: int) -> bool:
    """这条 gold 是不是「一个标题抓手就能拉进候选池」。"""
    return bool(useful_handles(row, top_k))


OUTCOME_LABELS = {
    "chosen": "抓手已经当扩展词用了，仍然没排上来",
    "dropped_as_query_words": "抓手的词问题里都有，被扩展词规则丢掉了",
    "in_seed_ranked_past_limit": "抓手在 seed 里，但扩展词打分排在前 20 之外",
    "in_seed_but_not_scored": "抓手在 seed 里却没被打分（不该发生，出现就是重建有问题）",
    "absent_from_all_seeds": "抓手不在 hop-0 那 10 个 seed 的任何一段里，expansion_terms 看不到它",
}


def handle_outcome(row: Dict[str, Any], top_k: int) -> Optional[str]:
    """这条 gold 那个能用的抓手当时是什么下场。优先级＝离成功从近到远。"""
    handles = useful_handles(row, top_k)
    if not handles:
        return None
    if any(handle["chosen_as_expansion_term"] for handle in handles):
        return "chosen"
    if any(handle["dropped_as_query_overlap"] for handle in handles):
        return "dropped_as_query_words"
    if any(handle.get("rank_in_scored_terms") for handle in handles):
        return "in_seed_ranked_past_limit"
    if any(handle["in_seed_content"] for handle in handles):
        return "in_seed_but_not_scored"
    return "absent_from_all_seeds"


def render_analysis(
    rows: Sequence[Dict[str, Any]],
    rebuilds: Sequence[Dict[str, Any]],
    *,
    dataset: str,
    run_tag: str,
    run_dir: str,
    top_k: int,
    lone_window: int,
    questions_total: int,
    missing_traces: List[str],
    elapsed_s: float,
) -> str:
    exact = [r for r in rebuilds if r["exact"]]
    no_expansion = [r for r in rebuilds if not r["exact"] and r.get("no_expansion")]
    inexact = [r for r in rebuilds if not r["exact"] and not r.get("no_expansion")]
    missing_spans = sum(len(r.get("missing_situation_spans") or []) for r in rebuilds)
    title_mismatch = sum(len(r.get("gold_title_mismatch") or []) for r in rebuilds)
    trusted = [row for row in rows if row["rebuild_exact"]]
    questions = {row["dataset_row_index"] for row in rows}
    questions_trusted = {row["dataset_row_index"] for row in trusted}

    lines = [
        "# SAG2 badcase 分析：H=2 漏掉的 gold 卡在哪",
        "",
        "这份报告不重跑检索：每一跳召回什么、判了谁、选了什么扩展词、gold 排第几，都从"
        "Langfuse 的 trace 里读；只用本地索引重算了一次 `expansion_terms`，没有调 JEV。",
        "",
        f"- 数据集：{dataset}，run tag：`{run_tag}`",
        f"- 来源跑批：{run_dir}",
        f"- 漏掉的题：{questions_total} 道，其中 {len(missing_traces)} 道在 Langfuse 里没找到"
        "可用的 trace",
        f"- 仍然没进最终 top-{top_k} 的 gold：{len(rows)} 条，落在 {len(questions)} 道题上",
        f"- 单独查一个抓手时看多深：{lone_window}；用时：{elapsed_s:.0f} s",
        "",
        "## 重建自检（这份报告可信度的那道闸）",
        "",
        "拿 trace 里的 frontier 重算 `expansion_terms`，把它排出的前 20 个扩展词按原序跟"
        "trace 里 hop-1 实际用的词比。相等说明重建用的 seed 就是算法当时用的 seed。",
        "",
        f"- 完全相等：{len(exact)} 道题",
        f"- 那几跳根本没扩展（hop-1 没发生，也就无从对照）：{len(no_expansion)} 道题",
        f"- 对不上：{len(inexact)} 道题",
        f"- 缺失或核对不上的 gold 行（未计入统计）：situation span 缺失 {missing_spans} 条，"
        f"标题与 gold 不一致 {title_mismatch} 条",
        f"- 因此抓手名次/上下文分/单词召回这些结论只算在 {len(trusted)} 条 gold（"
        f"{len(questions_trusted)} 道题）上",
        "",
    ]
    if inexact:
        lines += ["对不上的题（其余统计已排除它们）：", ""]
        for rebuild in inexact[:20]:
            lines.append(
                f"- 第 {rebuild['dataset_row_index']} 题："
                f"重建 {rebuild['offline'][:4]}… vs 实际 {rebuild['recorded'][:4]}…"
            )
        if len(inexact) > 20:
            lines.append(f"- …另有 {len(inexact) - 20} 道")
        lines.append("")

    mechanisms = collections.Counter(row["pool"]["mechanism"] for row in rows)
    reasons = collections.Counter(row["entity_reason"] for row in rows)
    lines += ["## 一、gold 掉在哪一段", "", "| 归类 | 条数 | 含义 |", "|---|---:|---|"]
    for key, label in POOL_MECHANISM_LABELS.items():
        lines.append(f"| {key} | {mechanisms.get(key, 0)} | {label} |")

    lines += [
        "",
        "## 二、gold 的抓手够不够得着",
        "",
        "| 归类 | 条数 | 含义 |",
        "|---|---:|---|",
    ]
    for key, label in ENTITY_REASON_LABELS.items():
        lines.append(f"| {key} | {reasons.get(key, 0)} | {label} |")

    # ---- 三、一个抓手就能救回来 ----
    useful_rows = [row for row in trusted if one_term_away(row, top_k)]
    outcomes = collections.Counter(handle_outcome(row, top_k) for row in useful_rows)
    lines += [
        "",
        "## 三、离成功有多远：一个标题抓手就能救回来的有多少",
        "",
        f"「能救回来」的判据是：把 gold 标题上的某个抓手**单独**拿去查索引，gold 落在前"
        f"{top_k} 名之内。窗口是 {lone_window}，所以这只是个下界（更深的召回看不到）。",
        "",
        f"- 这类 gold：**{len(useful_rows)} 条**，占可信样本 {len(trusted)} 条的 "
        f"{len(useful_rows) / max(1, len(trusted)):.1%}",
        "",
        "这些抓手当时的下场（每条 gold 只算离成功最近的那一档）：",
        "",
        "| 下场 | 条数 | 含义 |",
        "|---|---:|---|",
    ]
    for key, label in OUTCOME_LABELS.items():
        lines.append(f"| {key} | {outcomes.get(key, 0)} | {label} |")

    worst = max(OUTCOME_LABELS, key=lambda key: outcomes.get(key, 0), default=None)
    if worst == "absent_from_all_seeds" and outcomes.get(worst, 0):
        lines += [
            "",
            f"占多数的是 `{worst}`：这些抓手字面上就不在 hop-0 那 10 个 seed 段落的正文里，"
            "`expansion_terms` 只从 seed 正文里取词，所以它连被考虑的资格都没有。"
            "要让它进得来，得先改变那 10 个 seed 是谁——也就是 hop-0 的排名。",
        ]

    # ---- 四、在 seed 里、却排在 20 名之外的，差在哪个乘数上 ----
    ranked_lost = [
        row for row in useful_rows if handle_outcome(row, top_k) == "in_seed_ranked_past_limit"
    ]
    handle_contexts: List[float] = []
    flat: List[Dict[str, Any]] = []
    for row in ranked_lost:
        ranked_handles = [
            handle for handle in useful_handles(row, top_k) if handle.get("rank_in_scored_terms")
        ]
        best = min(ranked_handles, key=lambda handle: handle["rank_in_scored_terms"])
        value = float(best.get("query_context_score") or 0.0)
        handle_contexts.append(value)
        if value == 0.0:
            flat.append(row)

    chosen_contexts: List[float] = []
    chosen_by_question = {
        rebuild["dataset_row_index"]: rebuild.get("chosen_context_scores") or []
        for rebuild in rebuilds
    }
    for row in ranked_lost:
        scores = sorted(
            float(value) for value in chosen_by_question.get(row["dataset_row_index"], [])
        )
        if scores:
            chosen_contexts.append(scores[len(scores) // 2])

    lines += [
        "",
        "## 四、够得着却排在前 20 之外：分差在哪",
        "",
        "扩展词的分是 `(1 + log tf) * idf * (1 + 同句问题词上下文) * seed 权重`"
        "（`sag2.py` 的 `expansion_terms`）。只看那些「抓手在 seed 里、也打了分，但没进前 "
        f"{common.EXPANSION_TERM_LIMIT}」的 gold：",
        "",
        f"- 这一档 gold：{len(ranked_lost)} 条",
    ]
    if handle_contexts:
        contexts = sorted(handle_contexts)
        lines += [
            f"- 其中名次最好的那个抓手，上下文分等于 0 的：{len(flat)} 条"
            f"（占 {len(flat) / len(contexts):.1%}）",
            f"- 这些抓手的上下文分：中位数 {contexts[len(contexts) // 2]:.1f}，"
            f"最低 {contexts[0]:.1f}，最高 {contexts[-1]:.1f}",
        ]
    if chosen_contexts:
        chosen = sorted(chosen_contexts)
        lines.append(
            f"- 同样这些题里，实际被选中的那 20 个扩展词的上下文分：中位数 "
            f"{chosen[len(chosen) // 2]:.1f}，最低 {chosen[0]:.1f}，最高 {chosen[-1]:.1f}"
        )
    lines += [
        "",
        "上下文分等于 0 只是这一档里的一小部分——抓手所在句子恰好一个已知问题词都没有，"
        "`(1 + context)` 退化成 1。多数情况不是这样：抓手所在的句子照样有问题词，它输掉"
        "的是 20 个名额里的比大小——同一批候选里总有若干词，要么 tf 更高，要么所在句子"
        "挤的问题词更多，乘出来的分更大。",
        "",
    ]

    lines += [
        "## 逐题明细",
        "",
        "每条 gold 后面列出它标题上的抓手：短语还是词、语料词频、在 10 个 seed 里的处境、"
        "在全部候选词里的名次、上下文分，以及单独拿它一个去查时 gold 排第几。",
        "",
    ]
    lines += question_detail_lines(rows)
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    reader = TraceReader.from_env(args.env_file)
    if reader is None:
        print(
            "缺 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY，读不了 trace。"
            "把三项写进 .env 或用 --env-file 指定。",
            flush=True,
        )
        return 2

    dataset = args.dataset
    run_tag = args.langfuse_run_tag
    details_path = Path(args.run_dir) / dataset / "details.jsonl"

    missed = _load_missed_rows(details_path)
    if args.max_questions:
        missed = missed[: args.max_questions]
    print(f"上次跑批里 final Recall@10 没召回全的题：{len(missed)}（来自 {details_path}）", flush=True)

    corpus, records = common.load_dataset(dataset, args.dataset_dir)
    gold_by_id = common.gold_docs_by_id(records)
    gold_rows = sag2_langfuse.gold_rows_for(corpus)
    index = common.open_index(
        dataset, corpus, dataset_dir=args.dataset_dir, cache_dir=args.sag2_cache_dir
    )
    print(f"SAG2 索引：{index.document_count} 篇 / {index.total} 段", flush=True)

    started = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    rebuilds: List[Dict[str, Any]] = []
    missing: List[str] = []
    for position, record in enumerate(missed, 1):
        trace_id = sag2_langfuse.trace_id_for(dataset, run_tag, record["dataset_sample_id"])
        trace = reader.fetch(trace_id)
        if trace is None:
            missing.append(record["dataset_sample_id"])
            continue
        observations = observations_by_name(trace)
        # 只要求 hop-0 判过分：没有扩展轮的题也是有效样本，rebuild_question 会把
        # 它记成 no_expansion，不能再当成「trace 没找到」。
        if "hop0·judge" not in observations:
            missing.append(record["dataset_sample_id"])
            continue
        question_rows, rebuild = rebuild_question(
            trace,
            index=index,
            record=record,
            gold_docs=gold_by_id[record["dataset_sample_id"]],
            gold_rows=gold_rows,
            deep=args.deep,
            lone_window=args.lone_window,
            top_k=args.top_k,
        )
        rebuild["dataset_row_index"] = record["dataset_row_index"]
        rebuilds.append(rebuild)
        rows.extend(question_rows)
        if position % 50 == 0:
            print(f"进度 {position}/{len(missed)}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "sag2_badcase_analysis.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = render_analysis(
        rows,
        rebuilds,
        dataset=dataset,
        run_tag=run_tag,
        run_dir=str(details_path),
        top_k=args.top_k,
        lone_window=args.lone_window,
        questions_total=len(missed),
        missing_traces=missing,
        elapsed_s=time.perf_counter() - started,
    )
    md_path = out_dir / "sag2_badcase_analysis.md"
    md_path.write_text(report, encoding="utf-8")

    index.close()
    print(
        f"写出 {jsonl_path}（{len(rows)} 行）与 {md_path}；"
        f"trace 取不到 {len(missing)} 道、重建对不上 "
        f"{sum(1 for r in rebuilds if not r['exact'])} 道、读取失败 {reader.failures} 次",
        flush=True,
    )
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, default="musique")
    parser.add_argument("--dataset-dir", type=Path, default=common.DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="上一次跑批的输出目录，读它的 <dataset>/details.jsonl 挑题；缺省取最新的一份",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output" / "sag2" / "badcase",
    )
    parser.add_argument(
        "--langfuse-run-tag",
        type=str,
        required=True,
        help="trace id 的一部分，要跟当初写 trace 时的 run tag 一致",
    )
    parser.add_argument("--max-questions", type=int, default=0, help="只跑前若干题（0=全部）")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--deep", type=int, default=600, help="expansion_terms 要多深的排名")
    parser.add_argument("--lone-window", type=int, default=300)
    parser.add_argument("--sag2-cache-dir", type=Path, default=None)
    parser.add_argument(
        "--env-file", type=Path, default=Path(os.getenv("SAG_ENV_FILE", ROOT / ".env"))
    )
    args = parser.parse_args(argv)
    if args.run_dir is None:
        args.run_dir = newest_run_dir(args.dataset)
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
