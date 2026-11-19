#!/usr/bin/env python3
"""
SAG2 检索过程的 Langfuse 记录。

一次 search_sag2 调用记成一条 Langfuse trace，按跳拆成 span：

    hop{j}·retrieve    这一跳用哪些词召回（含这一跳选出的扩展词）、拿到哪些候选
    hop{j}·judge       JEV 判了哪些候选、各多少分、带着哪些证据段
    hop{j}·pool        这一跳的候选池名单（id / 标题 / 融合名次）
    gold{n}·situation  gold 文档在每一跳的位置，以及它标题和正文上抓手的处境

gold 的处境是给 badcase 看的：它每一跳在不在候选池、判没判到分、排第几、最终排第几；
它的抓手各自的语料词频、在不在问题里、在不在 seed 正文里、有没有被选成扩展词、
单独拿它去查时 gold 排第几。这些字段回答「这道题为什么是这个结果」。

「抓手」按 expansion_terms 的口径取（见 candidate_terms）：大写词连成的短语，以及
抠掉这些短语后剩下的词。这个区别不是咬文嚼字——"Yuma County Library District"
四个词全大写，算法能考虑的就只有那一个四词短语，四个词里的任何一个它都看不到。

写侧用 langfuse 2.x（`client.trace` / `trace.span` / `client.score`）。2.x 把记录发到
`/api/public/ingestion`；3.x 起改用 OTLP（`/api/public/otel/v1/traces`），服务端不一起
升级就收不到，所以这里钉 2.x。读侧只要 REST（`/api/public/traces/{id}`），不必装 langfuse。

trace id 按题固定，同一题同一档重跑落在同一条 trace 上，是更新不是新增；id 由 sha256
算出（见 trace_id_for），所以读侧不必装 langfuse 也能算出同一个 id。

只在 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY 都存在、并且装得上 langfuse 包时才发请求；
否则全部方法都是空操作，检索路径的行为不受影响。
"""

from __future__ import annotations

import base64
import hashlib
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import sag2
import sag2_common

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = ROOT / "dataset"
# langfuse 自带的默认地址。真实实例的地址由 LANGFUSE_HOST 给，见 from_env。
DEFAULT_LANGFUSE_HOST = "http://localhost:3000"

# 一条 trace 里最多带多少个候选的明细。候选池就是 candidate_k（100），
# 这里留同样的量，超过说明调用方给的池子比算法默认的大。
_MAX_CANDIDATE_DETAIL = 128
# 正文词只报最稀有的前若干个，整篇正文几十个词全带上没有可读性。
_BODY_HANDLE_LIMIT = 8
# 单独查一个词时看多深的召回窗口。
_LONE_TERM_WINDOW = 300


def corpus_full_doc(row: Mapping[str, Any]) -> str:
    """语料行在索引里的 full_doc：标题去首尾空白，正文原样。

    与 `sag2._prepare_index_document` 和 `benchmark_data.DatasetLoader.get_docs` 拼法一致。
    两处都要按这个键去 index 里找 gold，写错就会静默匹配不上。
    """
    return f"{row['title'].strip()}\n{row['text']}"


def final_rank(candidates: Sequence[Mapping[str, Any]], index) -> List[Mapping[str, Any]]:
    """按 (jev_score, fusion_score, id) 排序。

    与 search_sag2 的收尾排法一致，也用在了 h0/h1/h2 三档指标上。
    实现放在 sag2_common，读侧脚本也用那一份，避免两处各写一遍。
    """
    return sag2_common.final_rank(candidates, index)


def _rank_of(candidates: Sequence[Mapping[str, Any]], index, doc_key: str) -> Optional[int]:
    """doc_key 在该候选列表里排第几（1 起）；列表按 final_rank 的口径排序。"""
    for position, candidate in enumerate(final_rank(list(candidates), index), 1):
        if candidate["full_doc"] == doc_key:
            return position
    return None


def candidate_terms(text: str) -> tuple[List[str], List[str]]:
    """一段文字里 expansion_terms 能考虑的抓手：人名短语 + 余下的词。

    expansion_terms 先把每个句子里的「连续两个以上的大写词」整段抠出来当一个词
    （`sag2.CorpusIndex.expansion_terms`），再从抠剩下的文字里分词，所以被抠走的
    那些词根本不会作为
    单个词参与打分，参与打分的是那个短语。标题全大写时尤其明显：
    "Yuma County Library District" 的抓手只有这一个四词短语，四个词里的任何一个
    都不是抓手。

    因此判断「某个词够不够得着」必须用这个函数，不能用 tokenize()——tokenize 会
    把算法永远看不到的词报成看得见。

    返回 (短语列表, 词列表)，两者可能有重复，调用方一般取并集。
    """
    matches = list(sag2.NAMES.finditer(text))
    names = [" ".join(sag2.tokenize(match[0])) for match in matches]
    ungrouped, end = "", 0
    for match in matches:
        ungrouped += text[end : match.start()] + " "
        end = match.end()
    return names, sag2.tokenize(ungrouped + text[end:])


def handle_set(text: str) -> set:
    """一段文字里全部抓手（短语与词）的并集。"""
    names, words = candidate_terms(text)
    return set(names) | set(words)


def gold_entities(
    gold_row: Mapping[str, Any],
    index,
    *,
    query_terms: Iterable[str],
    seed_terms: Iterable[str],
    own_doc_in_seeds: bool,
    chosen_by_hop: Mapping[int, Mapping[str, float]],
    lone_k: int = _LONE_TERM_WINDOW,
) -> Dict[str, Any]:
    """gold 文档的实体处境。

    抓手取法与 expansion_terms 一致（见 candidate_terms）：标题里大写词连成的短语，
    以及抠掉这些短语之后剩下的词。标题里的那个短语就是这篇文档讲的实体（Acornsoft、
    Flyin' the Koop 之类），也是别名表、扩展词能碰到的抓手。正文同理，单独统计，
    只列出最稀有的几个，用来判断这篇文档还有没有别的入口。

    `in_seed_content` 说的是「作为**别的** seed 文档里的抓手出现」。调用方传进来的
    seed_terms 已经把 gold 自己那一篇排除掉了：gold 自己在 frontier 里时，它的标题
    词当然出现在「seed 内容」里，那是自己跟自己比，说明不了任何事。

    每个抓手都带：短语还是词、语料词频、在不在问题里、会不会因为「每个词都已经在
    问题里」被 expansion_terms 丢掉、在别的 seed 里够不够得着、有没有被选成扩展词、
    以及**单独拿它一个去查时 gold 排第几**——最后这项是判断这个抓手值不值得用的
    直接证据，比任何间接推断都硬。
    """
    query_set = set(query_terms)
    seed_set = set(seed_terms)
    chosen_all = {term for hop in chosen_by_hop.values() for term in hop}
    gold_full_doc = corpus_full_doc(gold_row)

    def row_for(term: str, kind: str) -> Dict[str, Any]:
        hits = index.retrieve(sag2.quote_term(term), set(), lone_k)
        lone_rank = next(
            (i for i, hit in enumerate(hits, 1) if hit["full_doc"] == gold_full_doc), None
        )
        words = sag2.tokenize(term)
        return {
            "term": term,
            "kind": kind,
            "document_frequency": index.frequency(term),
            "in_query": term in query_set,
            # expansion_terms 的规则：每个词都已经在问题里的候选词会被丢掉，哪怕它就是标题本身。
            "dropped_as_query_overlap": bool(words) and all(word in query_set for word in words),
            "in_seed_content": term in seed_set,
            "chosen_as_expansion_term": term in chosen_all,
            "chosen_at_hop": sorted(
                hop for hop, terms in chosen_by_hop.items() if term in terms
            ),
            "lone_query_rank_of_gold": lone_rank,
            "lone_query_window": lone_k,
        }

    def kinds_of(text: str) -> Dict[str, str]:
        names, words = candidate_terms(text)
        kinds = dict.fromkeys(names, "name_phrase")
        for term in words:
            kinds.setdefault(term, "word")
        return kinds

    title_kinds = kinds_of(gold_row["title"])
    body_kinds = kinds_of(gold_row["text"])
    title_rows = [row_for(term, kind) for term, kind in title_kinds.items()]
    body_rows = [
        row_for(term, kind)
        for term, kind in sorted(
            body_kinds.items(), key=lambda item: index.frequency(item[0])
        )[:_BODY_HANDLE_LIMIT]
    ]

    dropped = {row["term"]: row["dropped_as_query_overlap"] for row in title_rows}

    return {
        "own_doc_was_a_seed": own_doc_in_seeds,
        "title_handles": title_rows,
        "title_handles_in_seed_content": sorted(
            term for term in title_kinds if term in seed_set
        ),
        # 够得着却被问题词规则丢掉的：这是「本来能用的抓手被规则挡掉」那一档。
        "title_handles_in_seed_and_dropped": sorted(
            term for term in title_kinds if term in seed_set and dropped[term]
        ),
        "title_handles_dropped_as_query_overlap": sorted(
            term for term in title_kinds if dropped[term]
        ),
        "title_handles_chosen": sorted(term for term in title_kinds if term in chosen_all),
        "title_handles_absent_from_seed_content": sorted(
            term for term in title_kinds if term not in seed_set
        ),
        "body_handle_count": len(body_kinds),
        "body_handles_in_query": sorted(term for term in body_kinds if term in query_set),
        "body_handles_in_seed_content": sorted(term for term in body_kinds if term in seed_set),
        "body_rarest_handles": body_rows,
    }


def gold_situation(
    gold_docs: Sequence[str],
    stages: Sequence[Mapping[str, Any]],
    result: Optional[Mapping[str, Any]],
    index,
    *,
    question: str = "",
    gold_rows: Optional[Mapping[str, Mapping[str, Any]]] = None,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """每个 gold 文档在每一跳的处境 + 最终排名。

    stages 是 RecordingJev.stages（按跳记录判分），result 是 search_sag2 的返回值；
    result 为 None 表示这次检索中途失败，此时只报已经判完的那几跳。
    """
    frontier_pool = list((stages[0].get("scored_candidates") or [])) if stages else []
    seed_doc_terms: List[tuple] = []
    if frontier_pool:
        seed_docs = sag2_common.final_rank(frontier_pool, None)[:10]
        seed_doc_terms = [
            (doc["full_doc"], handle_set(doc["content"])) for doc in seed_docs
        ]

    query_terms = set(sag2.tokenize(question))
    chosen_by_hop: Dict[int, Dict[str, float]] = {}
    if result is not None:
        for entry in result.get("trace") or ():
            if entry.get("stage") not in ("bm25", "expansion", "dense"):
                continue
            hop = entry.get("hop")
            if not entry.get("terms"):
                continue
            chosen_by_hop[int(hop)] = {
                term["term"]: float(term.get("score") or 0.0)
                for term in entry.get("term_scores") or []
            }

    final_docs: List[str] = []
    if result is not None:
        final_docs = [c["full_doc"] for c in result.get("candidates") or []]

    rows: List[Dict[str, Any]] = []
    for gold_doc in gold_docs:
        per_hop: List[Dict[str, Any]] = []
        for hop, stage in enumerate(stages):
            pool = list(stage.get("candidates") or [])
            judged = list(stage.get("scored_candidates") or [])
            match = next((c for c in pool if c["full_doc"] == gold_doc), None)
            scored = next((c for c in judged if c["full_doc"] == gold_doc), None)
            evidence_ids = {c["id"] for c in stage.get("evidence") or []}
            per_hop.append(
                {
                    "hop": hop,
                    "in_candidate_pool": match is not None,
                    "candidate_id": match["id"] if match else None,
                    # 这一跳判出来的分在 scored_candidates 上；candidates 是送分前的入参，
                    # 只有上一跳带过来的候选才自带分数。
                    "jev_score": scored.get("jev_score") if scored else None,
                    "rank_in_hop": _rank_of(judged, index, gold_doc),
                    "rank_reference": "final_rank over this hop's judged candidates",
                    "used_as_evidence": bool(match) and match["id"] in evidence_ids,
                }
            )

        final_rank_position = next(
            (i for i, d in enumerate(final_docs, 1) if d == gold_doc), None
        )
        record: Dict[str, Any] = {
            "gold_doc": gold_doc,
            "title": (gold_rows or {}).get(gold_doc, {}).get("title"),
            "per_hop": per_hop,
            "final_rank": final_rank_position,
            "final_top_k": top_k,
            "recovered_at_top_k": final_rank_position is not None and final_rank_position <= top_k,
            "hops_judged": len(stages),
        }
        if gold_rows and gold_doc in gold_rows:
            others = [terms for key, terms in seed_doc_terms if key != gold_doc]
            record["entities"] = gold_entities(
                gold_rows[gold_doc],
                index,
                query_terms=query_terms,
                seed_terms=set().union(*others) if others else set(),
                own_doc_in_seeds=any(key == gold_doc for key, _ in seed_doc_terms),
                chosen_by_hop=chosen_by_hop,
            )
        rows.append(record)
    return rows


def gold_rows_for(corpus: Iterable[Mapping[str, Any]]) -> Dict[str, Dict[str, str]]:
    """full_doc 字符串 -> 语料行。gold 给的是 full_doc，标题和正文要从这里反查。"""
    return {
        corpus_full_doc(row): {"title": row["title"], "text": row["text"]}
        for row in corpus
    }


def trace_id_for(dataset_name: str, run_tag: str, sample_id: str) -> str:
    """按题固定的 trace id。

    用的是 langfuse 5.x `Langfuse.create_trace_id(seed=...)` 的同一个算法：seed 的
    sha256 前 16 字节的十六进制。这里自己算，是为了让读侧不必装 langfuse 也能算出
    同一个 id——否则读侧要靠 langfuse 才能定位 trace。
    """
    seed = f"sag2/{dataset_name}/{run_tag}/{sample_id}"
    return hashlib.sha256(seed.encode("utf-8")).digest()[:16].hex()


class Sag2Tracer:
    """把每题一次 SAG2 检索写进 Langfuse。凭据缺失或没装包时是空操作。"""

    def __init__(
        self,
        client: Optional[Any] = None,
        *,
        dataset_name: str = "musique",
        backend: str = "sqlite",
        max_hops: int = 2,
        top_k: int = 10,
        run_tag: Optional[str] = None,
        corpus: Optional[Sequence[Mapping[str, Any]]] = None,
        dataset_dir: Optional[Path] = None,
    ) -> None:
        self._client = client
        self.dataset_name = dataset_name
        self.backend = backend
        self.max_hops = max_hops
        self.top_k = top_k
        self.run_tag = run_tag or f"{backend}-h{max_hops}"
        self.failures = 0
        self._corpus = corpus
        self.dataset_dir = Path(dataset_dir) if dataset_dir else DEFAULT_DATASET_DIR
        self._gold_rows: Optional[Dict[str, Dict[str, str]]] = None
        # 只有 from_env 建出的实例才有这两项，用来回读校验。
        self._host: Optional[str] = None
        self._auth: Optional[str] = None

    @property
    def gold_rows(self) -> Dict[str, Dict[str, str]]:
        """语料只在第一次写 trace 时读一遍，之后复用。"""
        if self._gold_rows is None:
            corpus = self._corpus
            if corpus is None:
                from benchmark_data import DatasetLoader

                corpus = DatasetLoader(self.dataset_name, str(self.dataset_dir)).load_corpus()
            self._gold_rows = gold_rows_for(corpus)
        return self._gold_rows

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @classmethod
    def from_env(cls, **kwargs) -> "Sag2Tracer":
        """凭据从 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST 读。"""
        public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
        secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
        if not (public_key and secret_key):
            return cls(None, **kwargs)
        try:
            from langfuse import Langfuse
        except Exception:
            return cls(None, **kwargs)
        host = os.environ.get("LANGFUSE_HOST") or DEFAULT_LANGFUSE_HOST
        print(f"Langfuse 写入地址：{host}", flush=True)
        tracer = cls(
            Langfuse(public_key=public_key, secret_key=secret_key, host=host), **kwargs
        )
        # 回读校验要用（见 check_written）：SDK 的发送在后台线程，HTTP 被拒不会抛给调用方。
        tracer._host = host.rstrip("/")
        tracer._auth = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
        return tracer

    def trace_id_for(self, sample_id: str) -> str:
        """同一题同一档重复跑落在同一条 trace 上，重跑是更新不是新增。"""
        return trace_id_for(self.dataset_name, self.run_tag, sample_id)

    def record_question(
        self,
        *,
        question: str,
        sample_id: str,
        row_index: int,
        gold_docs: Sequence[str],
        result: Optional[Mapping[str, Any]],
        stages: Sequence[Mapping[str, Any]],
        index,
        gold_rows: Optional[Mapping[str, Mapping[str, Any]]] = None,
        stage_results: Optional[Mapping[str, Any]] = None,
        error: Optional[str] = None,
    ) -> Optional[str]:
        """写一题的 trace，返回 trace id；未启用时返回 None。"""
        if not self.enabled:
            return None
        trace_id = self.trace_id_for(sample_id)
        try:
            self._record(
                trace_id=trace_id,
                question=question,
                sample_id=sample_id,
                row_index=row_index,
                gold_docs=gold_docs,
                result=result,
                stages=stages,
                index=index,
                gold_rows=gold_rows if gold_rows is not None else self.gold_rows,
                stage_results=stage_results,
                error=error,
            )
        except Exception:
            # 记录本身不能把检索带崩：失败只计数，由收尾日志报出来。
            self.failures += 1
            return None
        return trace_id

    def _record(
        self,
        *,
        trace_id: str,
        question: str,
        sample_id: str,
        row_index: int,
        gold_docs: Sequence[str],
        result: Optional[Mapping[str, Any]],
        stages: Sequence[Mapping[str, Any]],
        index,
        gold_rows: Optional[Mapping[str, Mapping[str, Any]]],
        stage_results: Optional[Mapping[str, Any]],
        error: Optional[str],
    ) -> None:
        # 只有启用时才会走到这里（enabled 意味着 from_env 已经导入过 langfuse）。
        client = self._client
        situation = gold_situation(
            gold_docs,
            stages,
            result,
            index,
            question=question,
            gold_rows=gold_rows,
            top_k=self.top_k,
        )
        missed = [r["gold_doc"] for r in situation if not r["recovered_at_top_k"]]

        metadata: Dict[str, Any] = {
            "dataset": self.dataset_name,
            "backend": self.backend,
            "max_hops": self.max_hops,
            "top_k": self.top_k,
            "row_index": row_index,
            "run_tag": self.run_tag,
            "gold_doc_count": len(gold_docs),
            "gold_missed_at_top_k": [t.split("\n", 1)[0] for t in missed],
            "hop_metrics": {
                name: entry.get("metrics")
                for name, entry in (stage_results or {}).items()
            },
        }
        if result is not None:
            metadata["jev_usage"] = result.get("jev_usage")
            metadata["elapsed_ms"] = result.get("elapsed_ms")
        if error:
            metadata["error"] = error
        # gold 段落写进 trace metadata 的 golden_docs 键（标题 + 正文的列表）；
        # 一段都查不到时不写这个键，不写空数组。
        if gold_rows:
            golden = [
                {"title": gold_rows[d]["title"], "text": gold_rows[d]["text"]}
                for d in gold_docs
                if d in gold_rows
            ]
            if golden:
                metadata["golden_docs"] = golden

        trace_entries = (result.get("trace") or ()) if result is not None else ()

        trace = client.trace(
            id=trace_id,
            name=f"sag2-{self.backend}-h{self.max_hops}",
            session_id=f"{self.dataset_name}-{sample_id}",
            input={"question": question, "sample_id": sample_id, "row_index": row_index},
            metadata=metadata,
            tags=["sag2", self.backend, self.dataset_name],
        )

        for entry in trace_entries:
            hop = int(entry.get("hop") or 0)
            stage_name = entry.get("stage")
            # dense 是第 0 跳换成 ES kNN 时 trace 里的阶段名。
            if stage_name in ("bm25", "expansion", "dense"):
                term_scores = [
                    {k: v for k, v in term.items() if k not in ("name",)}
                    for term in (entry.get("term_scores") or [])
                ]
                trace.span(
                    id=f"{trace_id}-h{hop}-retrieve",
                    name=f"hop{hop}·retrieve",
                    input={
                        "stage": stage_name,
                        "terms": entry.get("terms"),
                        "expansion_queries": entry.get("expansion_queries"),
                    },
                    output={
                        "candidate_count": entry.get("count"),
                        "candidate_ids": (entry.get("candidate_ids") or [])[
                            :_MAX_CANDIDATE_DETAIL
                        ],
                        "candidate_document_ids": (entry.get("candidate_document_ids") or [])[
                            :_MAX_CANDIDATE_DETAIL
                        ],
                    },
                    metadata={"term_scores": term_scores},
                )
            elif stage_name == "jev":
                scores = entry.get("scores") or []
                trace.span(
                    id=f"{trace_id}-h{hop}-judge",
                    name=f"hop{hop}·judge",
                    input={
                        "candidate_count": entry.get("count"),
                        "evidence_count": len(entry.get("evidence_ids") or []),
                    },
                    output={
                        "judged": len(scores),
                        "top_scores": scores[:10],
                        "min_score": min((s["score"] for s in scores), default=None),
                        "max_score": max((s["score"] for s in scores), default=None),
                    },
                    metadata={
                        "carried_seed_count": entry.get("carried_seed_count"),
                        "protected_bm25_count": entry.get("protected_bm25_count"),
                        "evidence_ids": (entry.get("evidence_ids") or [])[
                            :_MAX_CANDIDATE_DETAIL
                        ],
                        "batches": entry.get("batches"),
                    },
                )

        for hop, stage in enumerate(stages):
            pool = list(stage.get("candidates") or [])
            trace.span(
                id=f"{trace_id}-h{hop}-pool",
                name=f"hop{hop}·pool",
                output={
                    "pool_size": len(pool),
                    "evidence_size": len(stage.get("evidence") or []),
                    "candidates": [
                        {
                            "id": c["id"],
                            "title": c.get("title"),
                            "fused_rank": i,
                        }
                        for i, c in enumerate(pool, 1)
                    ][:_MAX_CANDIDATE_DETAIL],
                },
                metadata={"usage": stage.get("usage")},
            )

        for number, record in enumerate(situation, 1):
            missing_handles = not (
                record.get("entities", {}).get("title_handles_in_seed_content")
                or record.get("entities", {}).get("title_handles_chosen")
            )
            trace.span(
                id=f"{trace_id}-gold{number}-situation",
                name=f"gold{number}·situation",
                level="WARNING" if not record["recovered_at_top_k"] else "DEFAULT",
                status_message=(
                    None if record["recovered_at_top_k"] else "not in final top-k"
                ),
                output={
                    "title": record["title"],
                    "final_rank": record["final_rank"],
                    "per_hop": record["per_hop"],
                },
                metadata={
                    "title_reachable_from_seed_content": not missing_handles,
                    **record.get("entities", {}),
                },
            )

        for name, entry in (stage_results or {}).items():
            metrics = entry.get("metrics") or {}
            for metric, value in metrics.items():
                score_name = f"sag2-{name}-{metric}"
                client.score(
                    name=score_name,
                    value=float(value),
                    trace_id=trace_id,
                    id=f"score-{score_name}-{trace_id}",
                )
        if gold_docs:
            client.score(
                name=f"sag2-h{self.max_hops}-gold-recovered",
                value=float(not missed),
                data_type="BOOLEAN",
                trace_id=trace_id,
                id=f"score-sag2-recovered-{trace_id}",
                comment="; ".join(t.split("\n", 1)[0] for t in missed) or "none",
            )

    def flush(self) -> None:
        if self.enabled:
            self._client.flush()

    def check_written(
        self, sample_id: str, *, attempts: int = 3, delay_s: float = 0.5
    ) -> Optional[bool]:
        """flush 之后回读一条 trace，确认记录真的落地。

        SDK 把请求交给后台线程，密钥错、地址不通时只写日志，不会抛给调用方；
        只看 `failures` 计数会把「整批没写进去」报成成功。返回 None 表示无法回读
        （未启用，或实例不是 from_env 建的、没有地址与凭据）。
        """
        if not self.enabled or not self._host or not self._auth:
            return None
        request = urllib.request.Request(
            f"{self._host}/api/public/traces/{self.trace_id_for(sample_id)}",
            headers={"Authorization": f"Basic {self._auth}"},
        )
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(request, timeout=15) as response:
                    if response.status == 200:
                        return True
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    return False
            except (urllib.error.URLError, TimeoutError):
                return False
            if attempt + 1 < attempts:
                time.sleep(delay_s)
        return False

    def close(self) -> None:
        if not self.enabled:
            return
        try:
            self._client.flush()
        finally:
            self._client = None
