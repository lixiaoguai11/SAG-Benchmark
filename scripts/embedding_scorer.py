"""用 BGE embedding 的余弦相似度替代 JEV 判分（--scorer embedding）。

query 与候选各自过 embedding，余弦相似度直接当 jev_score（clamp 到 [0,1]，
不重标定）。检索侧不变，trace 的 stage 名仍叫 ``jev``。候选文本 = 标题 +
换行 + 正文。服务端单条输入上限 512 token：候选超 500 token 只截正文、保留标题，
query 超限同样截断。
"""

from __future__ import annotations

import asyncio
import math
from typing import Any

import aiohttp

from chunking_bge import TokenCounter
from dense_retriever import EmbeddingClient

MAX_EMBED_TOKENS = 500


def _cosine_clamped(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if not norm_a or not norm_b:
        return 0.0
    return min(1.0, max(0.0, dot / (norm_a * norm_b)))


class EmbeddingScorer:
    """与 JevClient 同形的打分器：score(query, candidates, evidence, **kwargs)。"""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        base_url: str,
        model: str,
        api_key: str,
        *,
        max_concurrency: int = 20,
        batch_size: int = 16,
    ):
        self.session = session
        self.model = model
        self.batch_size = batch_size
        self._client = EmbeddingClient(
            session, base_url, model, api_key, max_concurrency=max_concurrency
        )
        self._counter = TokenCounter()

    def _fit(self, text: str) -> str:
        """返回不超过 MAX_EMBED_TOKENS 的最长前缀；不超限原样返回。"""
        if self._counter.count(text) <= MAX_EMBED_TOKENS:
            return text
        low, high = 0, len(text)
        while low < high:
            middle = (low + high + 1) // 2
            if self._counter.count(text[:middle]) <= MAX_EMBED_TOKENS:
                low = middle
            else:
                high = middle - 1
        return text[:low]

    def _build_text(self, candidate: dict) -> str:
        title = candidate.get("title") or ""
        body = candidate.get("content") or candidate.get("heading") or ""
        text = title + "\n" + body
        if self._counter.count(text) <= MAX_EMBED_TOKENS:
            return text
        # 超预算只截正文，标题整段保留
        low, high = 0, len(body)
        while low < high:
            middle = (low + high + 1) // 2
            if self._counter.count(title + "\n" + body[:middle]) <= MAX_EMBED_TOKENS:
                low = middle
            else:
                high = middle - 1
        if low > 0:
            return title + "\n" + body[:low]
        # 正文全砍还超限，说明标题自身过长：整段文本按字符截断
        return self._fit(text)

    async def score(
        self,
        query: str,
        candidates: list[dict],
        evidence: list[dict] | None = None,
        **kwargs: Any,
    ) -> tuple[list[dict], dict]:
        if not candidates:
            return [], {
                "requests": 0,
                "judgments": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "provider_cost_usd": None,
                "batches": [],
            }
        texts = [self._fit(query)] + [self._build_text(candidate) for candidate in candidates]
        unique = list(dict.fromkeys(texts))
        cache_hits = sum(1 for text in unique if self._client.cached(text))
        groups = [
            unique[start : start + self.batch_size]
            for start in range(0, len(unique), self.batch_size)
        ]
        vectors: dict[str, list[float]] = {}
        requests = 0
        input_tokens = 0
        for group, (group_vectors, group_requests, group_tokens) in zip(
            groups,
            await asyncio.gather(
                *(self._client._embed_batch_counted(g) for g in groups)
            ),
        ):
            vectors.update(zip(group, group_vectors))
            requests += group_requests
            input_tokens += group_tokens
        query_vector = vectors[texts[0]]
        scored = [
            {
                **candidate,
                "jev_score": _cosine_clamped(query_vector, vectors[text]),
                "jev_model": self.model,
            }
            for candidate, text in zip(candidates, texts[1:])
        ]
        return scored, {
            "requests": requests,
            "judgments": len(candidates),
            "input_tokens": input_tokens,
            "output_tokens": 0,
            "provider_cost_usd": None,
            "batches": [
                {
                    "model": self.model,
                    "count": len(candidates),
                    "embedding_requests": requests,
                    "cache_hits": cache_hits,
                }
            ],
        }
