"""SAG2 的 ES kNN 稠密检索器（embedding_JEV）。

用建 ES ``source_chunks`` 向量时的同一个 embedding 模型把文本向量化，在限定
单个 data source 的 ES kNN 里取前 ``limit`` 个 chunk id。可替换两处候选来源：

- 第 0 跳（``retrieve``）：问题原文进 embedding，取 kNN 前 ``limit`` 个。
- 扩展轮（``retrieve_expansion``）：每个扩展词各做一次 embedding + kNN，
  按名次轮转交错合并、去重、取满 ``limit``。扩展词的挑选和 IDF 仍来自
  SQLite 的 FTS 统计，这里只替换"用扩展词取候选"这一步。

JEV 判分不变；chunk 文本、统计量和召回用的 ``source_id`` 仍以本地
SQLite 为准。

ES id 到本地 chunk id 的映射在每次运行开头按 ``(title, content)`` 连接建一次：
ES 里 ``content = "# " + heading + "\\n" + body``，本地语料每篇一个 chunk，
有两行正文自带杂散的 ``"# "`` 前缀，归一化时会剥掉。
"""

from __future__ import annotations

import asyncio
import base64
import logging
import sqlite3
from collections import OrderedDict
from typing import Any

import aiohttp
logger = logging.getLogger(__name__)

DENSE_EXPANSION_METHOD = "per_term_dense_knn_rank_interleave"
DENSE_EXPANSION_TEXTS = ("term", "query_term")


class EmbeddingClient:
    """OpenAI-compatible /v1/embeddings client (no query instruction prefix)."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        base_url: str,
        model: str,
        api_key: str,
        *,
        max_concurrency: int = 20,
        max_cache: int = 4096,
    ):
        self.session = session
        self.endpoint = base_url.rstrip("/") + "/embeddings"
        self.model = model
        self.api_key = api_key
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.max_cache = max_cache
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self.usage = {"requests": 0, "input_tokens": 0}

    async def embed(self, text: str) -> list[float]:
        if text in self._cache:
            self._cache.move_to_end(text)
            return self._cache[text]
        async with self.semaphore:
            async with self.session.post(
                self.endpoint,
                json={"model": self.model, "input": [text]},
                headers={"Authorization": f"Bearer {self.api_key}"},
            ) as response:
                body = await response.json()
                if response.status != 200:
                    raise RuntimeError(
                        f"embedding request failed ({response.status}): "
                        f"{str(body)[:200]}"
                    )
                data = body["data"][0]["embedding"]
                usage = body.get("usage") or {}
                self.usage["requests"] += 1
                self.usage["input_tokens"] += usage.get("prompt_tokens") or 0
                self._cache[text] = data
                if len(self._cache) > self.max_cache:
                    self._cache.popitem(last=False)
                return data

    def cached(self, text: str) -> bool:
        return text in self._cache

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        vectors, _, _ = await self._embed_batch_counted(texts)
        return vectors

    async def _embed_batch_counted(
        self, texts: list[str]
    ) -> tuple[list[list[float]], int, int]:
        """同 embed_batch，额外返回本次调用自己发出的请求数与输入 token 数。"""
        if not texts:
            return [], 0, 0
        requests, tokens = 0, 0
        slots: dict[str, list[int]] = {}
        for position, text in enumerate(texts):
            slots.setdefault(text, []).append(position)
        results: list[list[float] | None] = [None] * len(texts)
        misses: list[str] = []
        for text, positions in slots.items():
            if text in self._cache:
                self._cache.move_to_end(text)
                for position in positions:
                    results[position] = self._cache[text]
            else:
                misses.append(text)
        if misses:
            async with self.semaphore:
                async with self.session.post(
                    self.endpoint,
                    json={"model": self.model, "input": misses},
                    headers={"Authorization": f"Bearer {self.api_key}"},
                ) as response:
                    body = await response.json()
                    if response.status != 200:
                        raise RuntimeError(
                            f"embedding request failed ({response.status}): "
                            f"{str(body)[:200]}"
                        )
                    data = body["data"]
                    if len(data) != len(misses):
                        raise RuntimeError(
                            f"embedding batch returned {len(data)} of {len(misses)} vectors"
                        )
                    by_index = {row["index"]: row["embedding"] for row in data}
                    if set(by_index) != set(range(len(misses))):
                        raise RuntimeError("embedding batch indices do not cover the request")
                    usage = body.get("usage") or {}
                    requests, tokens = 1, usage.get("prompt_tokens") or 0
                    self.usage["requests"] += 1
                    self.usage["input_tokens"] += usage.get("prompt_tokens") or 0
                    for index, text in enumerate(misses):
                        vector = by_index[index]
                        self._cache[text] = vector
                        for position in slots[text]:
                            results[position] = vector
                    while len(self._cache) > self.max_cache:
                        self._cache.popitem(last=False)
        return results, requests, tokens


class DenseRetriever:
    """第 0 跳与扩展轮的 ES kNN 检索；chunk 文本与统计量仍读本地 SQLite。"""

    def __init__(
        self,
        index: Any,
        session: aiohttp.ClientSession,
        settings: dict[str, Any],
    ):
        self.index = index
        self.session = session
        self.settings = settings
        self.base = f"{settings['es_scheme']}://{settings['es_host']}:{settings['es_port']}"
        self.embedder = EmbeddingClient(
            session,
            settings["embedding_base_url"],
            settings["embedding_model"],
            settings["embedding_api_key"],
        )
        self._es_to_local: dict[str, int] = {}
        self._knn_semaphore = asyncio.Semaphore(20)

    async def prepare(self) -> int:
        """Build the ES-id -> local chunk-id map; must run once before retrieval."""
        self._es_to_local = await build_es_chunk_map(self, self.index)
        return len(self._es_to_local)

    async def _es_knn(self, vector: list[float], limit: int) -> list[tuple[str, float]]:
        body = {
            "knn": {
                "field": "content_vector",
                "query_vector": vector,
                "k": limit,
                # ES 8.x rejects num_candidates above 10,000; matching the
                # project's own storage layer keeps recall comparable.
                "num_candidates": min(10_000, max(100, limit * 2)),
                "filter": {"term": {"data_source_id": self.settings["es_data_source_id"]}},
            },
            "size": limit,
            # _id is not a docvalue field on this index; ask for an empty
            # _source and read the hit _id, which ES always returns.
            "_source": False,
        }
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                async with self._knn_semaphore, self.session.post(
                    f"{self.base}/{self.settings['es_index']}/_search",
                    json=body,
                    headers=self._headers(),
                ) as response:
                    payload = await response.json()
                    if response.status != 200:
                        raise RuntimeError(
                            f"ES kNN failed ({response.status}): {str(payload)[:300]}"
                        )
                    return [(hit["_id"], hit["_score"]) for hit in payload["hits"]["hits"]]
            except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError) as error:
                last_error = error
                logger.warning("ES kNN attempt %d failed: %s", attempt + 1, error)
                await asyncio.sleep(min(2**attempt, 5))
        raise RuntimeError(f"ES kNN failed after retries: {last_error}") from last_error

    def _headers(self) -> dict[str, str]:
        token = base64.b64encode(
            f"{self.settings['es_username']}:{self.settings['es_password']}".encode()
        ).decode()
        return {"Authorization": f"Basic {token}"}

    def _unexcluded(
        self, pairs: list[tuple[str, float]], excluded: set[int], limit: int
    ) -> list[tuple[int, float]]:
        """ES 命中转成 (本地 id, 分数)，跳过映射不到的和已见的，取前 limit 个。"""
        wanted = []
        for es_id, score in pairs:
            local_id = self._es_to_local.get(es_id)
            if local_id is None or local_id in excluded:
                continue
            wanted.append((local_id, score))
            if len(wanted) == limit:
                break
        return wanted

    def _rows(self, local_ids) -> dict[int, dict]:
        """按本地 id 取完整 chunk 行；有 id 查不到就抛错。"""
        local_ids = list(dict.fromkeys(local_ids))
        if not local_ids:
            return {}
        db: sqlite3.Connection = self.index.db
        placeholders = ",".join("?" * len(local_ids))
        rows = {
            row["id"]: dict(row)
            for row in db.execute(
                f"SELECT * FROM chunks WHERE id IN ({placeholders})", local_ids
            )
        }
        missing = [local_id for local_id in local_ids if local_id not in rows]
        if missing:
            raise RuntimeError(f"ES hit maps to unknown local chunk ids: {missing[:5]}")
        return rows

    async def retrieve(self, query: str, excluded: set[int], limit: int) -> list[dict]:
        """Same contract as ``CorpusIndex.retrieve`` for hop 0."""
        if not self._es_to_local:
            raise RuntimeError("DenseRetriever.prepare() must run before retrieval")
        vector = await self.embedder.embed(query)
        pairs = await self._es_knn(vector, limit + len(excluded))
        wanted = self._unexcluded(pairs, excluded, limit)
        if not wanted:
            return []
        rows = self._rows(local_id for local_id, _ in wanted)
        # ES cosine scores are similarities in (0, 1]; SAG2 sorts candidates by
        # score descending downstream only through the fusion rank, so the raw
        # score is carried as-is for the trace.
        return [{**rows[local_id], "score": score} for local_id, score in wanted]

    async def retrieve_expansion(
        self,
        query: str,
        terms: list[dict],
        excluded: set[int],
        limit: int,
        *,
        text_mode: str = "term",
    ) -> tuple[list[dict], list[dict]]:
        """扩展轮：每个扩展词各做一次 embedding + kNN，按名次轮转交错合并。"""
        if text_mode not in DENSE_EXPANSION_TEXTS:
            raise ValueError(f"unknown dense expansion text mode: {text_mode!r}")
        if not self._es_to_local:
            raise RuntimeError("DenseRetriever.prepare() must run before retrieval")
        texts = []
        for term in terms:
            text = term.get("name", term["term"]) if term["kind"] == "name_phrase" else term["term"]
            texts.append(f"{query} {text}" if text_mode == "query_term" else text)
        k = limit + len(excluded)

        async def one(text: str) -> list[tuple[int, float]]:
            pairs = await self._es_knn(await self.embedder.embed(text), k)
            return self._unexcluded(pairs, excluded, limit)

        lists = await asyncio.gather(*(one(text) for text in texts))
        rows = self._rows(local_id for pairs in lists for local_id, _ in pairs)
        queries = [
            {
                "term": term["term"],
                "term_rank": i + 1,
                "kind": term["kind"],
                "embedding_text": texts[i],
                "retrieved_count": len(lists[i]),
                "selected": [],
            }
            for i, term in enumerate(terms)
        ]
        hits, seen = [], set()
        for rank in range(limit):
            for i, pairs in enumerate(lists):
                if rank >= len(pairs) or pairs[rank][0] in seen:
                    continue
                local_id, score = pairs[rank]
                hit = {
                    **rows[local_id],
                    "score": score,
                    "expansion_term": terms[i]["term"],
                    "expansion_term_rank": i + 1,
                    "expansion_dense_rank": rank + 1,
                }
                seen.add(local_id)
                hits.append(hit)
                queries[i]["selected"].append(
                    {
                        "document_id": hit["document_id"],
                        "dense_rank": rank + 1,
                        "dense_score": score,
                    }
                )
                if len(hits) == limit:
                    return hits, queries
        return hits, queries


async def build_es_chunk_map(retriever: DenseRetriever, index: Any) -> dict[str, int]:
    """Scroll the ES data source once and join it to local chunk ids.

    The join key is the normalized (title, content) pair, which is unique on
    both sides for the musique corpus (one chunk per article). Unmapped ES
    documents or unmapped local chunks both abort the run: a partial map would
    silently turn vector hits into recall misses.
    """
    es_index = retriever.settings["es_index"]
    data_source_id = retriever.settings["es_data_source_id"]
    body = {
        "query": {"term": {"data_source_id": data_source_id}},
        "_source": ["heading", "content"],
    }
    scroll = f"{retriever.base}/{es_index}/_search?scroll=2m&size=2000"
    headers = retriever._headers()
    mappings: dict[str, int] = {}

    db: sqlite3.Connection = index.db
    local_keys: dict[tuple[str, str], int] = {}
    for row in db.execute("SELECT id, title, content FROM chunks"):
        local_keys[(row["title"], row["content"])] = row["id"]

    async with retriever.session.post(scroll, json=body, headers=headers) as response:
        payload = await response.json()
        if response.status != 200:
            raise RuntimeError(f"ES scroll failed ({response.status}): {str(payload)[:300]}")
        scroll_id = payload["_scroll_id"]
        hits = payload["hits"]["hits"]
    matched_local: set[int] = set()
    while hits:
        for hit in hits:
            source = hit["_source"]
            heading, es_content = source["heading"], source["content"]
            # ES content is "# heading\nbody"; the matching local row holds
            # just the body -- with a stray leading '# ' on two corpus rows.
            _, _, body = es_content.partition("\n")
            local_id = None
            for candidate in (body, f"# {body}" if not body.startswith("# ") else body):
                local_id = local_keys.get((heading, candidate))
                if local_id is not None:
                    break
            if local_id is None:
                raise RuntimeError(
                    f"ES document {hit['_id']} has no local chunk "
                    f"(heading={source['heading']!r})"
                )
            mappings[hit["_id"]] = local_id
            matched_local.add(local_id)
        async with retriever.session.post(
            f"{retriever.base}/_search/scroll",
            json={"scroll": "2m", "scroll_id": scroll_id},
            headers=headers,
        ) as response:
            payload = await response.json()
            if response.status != 200:
                raise RuntimeError(f"ES scroll failed ({response.status}): {str(payload)[:300]}")
            scroll_id = payload.get("_scroll_id", scroll_id)
            hits = payload["hits"]["hits"]
    try:
        await retriever.session.delete(
            f"{retriever.base}/_search/scroll",
            json={"scroll_id": scroll_id},
            headers=headers,
        )
    except aiohttp.ClientError:
        logger.warning("ES scroll context was not deleted cleanly")
    if len(mappings) != len(local_keys) or matched_local != set(local_keys.values()):
        missing = set(local_keys.values()) - matched_local
        raise RuntimeError(
            f"ES data source maps {len(mappings)} of {len(local_keys)} local chunks; "
            f"missing local ids: {sorted(missing)[:5]}"
        )
    return mappings
