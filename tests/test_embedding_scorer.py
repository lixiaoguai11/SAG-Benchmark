"""embedding 判分（--scorer embedding）：EmbeddingClient.embed_batch 与 EmbeddingScorer。

假 embedding 服务全部跑在本地 aiohttp 上：按文本查规则返回固定向量，记录每次请求收到的
input 列表；可选开启 512 token 上限（超限回 400，和真实 BGE 服务一致）。
"""

import asyncio
import contextlib
import math

import aiohttp
import pytest
from aiohttp import web

pytest.importorskip("tokenizers")

from chunking_bge import TokenCounter  # noqa: E402

sag2 = __import__("sag2")
dense_retriever = __import__("dense_retriever")
embedding_scorer = __import__("embedding_scorer")

MODEL = "fake-bge"
COUNTER = TokenCounter()


def default_vector(text):
    """确定性向量：由文本长度派生，不同文本向量不同。"""
    return [1.0, float(len(text) % 7)]


@contextlib.asynccontextmanager
async def fake_service(
    vector=default_vector, *, limit=None, reverse=False, status=200, mangle=None, delay=0.0
):
    """起假 /v1/embeddings 服务，产出 (base_url, 记录)。"""
    record = {"inputs": [], "requests": 0}

    async def embeddings(request):
        payload = await request.json()
        inputs = payload["input"]
        record["requests"] += 1
        record["inputs"].append(list(inputs))
        if delay:
            await asyncio.sleep(delay)
        if status != 200:
            return web.json_response({"error": "boom"}, status=status)
        if limit is not None:
            for text in inputs:
                if COUNTER.count(text) > limit:
                    return web.json_response({"error": "input too long"}, status=400)
        rows = [{"index": i, "embedding": vector(text)} for i, text in enumerate(inputs)]
        if reverse:
            rows.reverse()
        if mangle == "short":
            rows = rows[:-1]
        elif mangle == "skip_index":
            rows[-1]["index"] = 5
        tokens = sum(COUNTER.count(text) for text in inputs)
        return web.json_response({"data": rows, "usage": {"prompt_tokens": tokens}})

    app = web.Application()
    app.router.add_post("/v1/embeddings", embeddings)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}/v1", record
    finally:
        await runner.cleanup()


def run_scorer(coro_factory, **service_options):
    """起服务与 session，把 (session, base_url, record) 交给 coro_factory 跑完。"""

    async def scenario():
        async with fake_service(**service_options) as (base_url, record):
            async with aiohttp.ClientSession() as session:
                return await coro_factory(session, base_url, record)

    return asyncio.run(scenario())


def make_scorer(session, base_url, **options):
    return embedding_scorer.EmbeddingScorer(session, base_url, MODEL, "1", **options)


def words(n, word="alpha"):
    return " ".join([word] * n)


def test_embed_batch_alignment():
    async def body(session, base_url, record):
        client = dense_retriever.EmbeddingClient(session, base_url, MODEL, "1")
        texts = ["a", "bb", "ccc", "dddd"]
        vectors = await client.embed_batch(texts)
        assert vectors == [default_vector(text) for text in texts]
        assert all(client.cached(text) for text in texts)
        assert client.usage["requests"] == 1
        assert client.usage["input_tokens"] == sum(COUNTER.count(text) for text in texts)

    run_scorer(body, reverse=True)


def test_embed_batch_error():
    async def body(session, base_url, record):
        client = dense_retriever.EmbeddingClient(session, base_url, MODEL, "1")
        with pytest.raises(RuntimeError):
            await client.embed_batch(["a", "b"])

    run_scorer(body, status=500)


def test_embed_batch_cache():
    async def body(session, base_url, record):
        client = dense_retriever.EmbeddingClient(session, base_url, MODEL, "1")
        first = await client.embed_batch(["a", "bb"])
        assert record["requests"] == 1
        again = await client.embed_batch(["a", "bb"])
        assert record["requests"] == 1
        assert again == first
        # 批内混合命中与未命中：只发未命中的，返回仍与输入同序。
        mixed = await client.embed_batch(["bb", "ccc", "a"])
        assert record["requests"] == 2
        assert record["inputs"][-1] == ["ccc"]
        assert mixed == [default_vector("bb"), default_vector("ccc"), default_vector("a")]

    run_scorer(body)


def test_score_shape_order_range():
    candidates = [
        {"id": 1, "title": "T1", "content": "alpha one", "extra": "keep1"},
        {"id": 2, "title": "T2", "content": "beta two", "extra": "keep2"},
        {"id": 3, "title": "T3", "content": "gamma three", "extra": "keep3"},
    ]

    async def body(session, base_url, record):
        scorer = make_scorer(session, base_url)
        scored, usage = await scorer.score("query text", candidates, [])
        assert [c["id"] for c in scored] == [1, 2, 3]
        for original, row in zip(candidates, scored):
            assert 0.0 <= row["jev_score"] <= 1.0
            assert row["jev_model"] == MODEL
            assert row["extra"] == original["extra"]
            assert row["title"] == original["title"]
        for key in ("requests", "judgments", "input_tokens", "output_tokens"):
            assert key in usage
        assert usage["judgments"] == 3
        assert usage["output_tokens"] == 0
        assert usage["requests"] == 1
        assert usage["provider_cost_usd"] is None
        assert usage["batches"][0]["model"] == MODEL

    run_scorer(body)


def test_score_cosine_values():
    vectors = {
        "query": [1.0, 0.0],
        "D0\nx": [0.0, 1.0],
        "D1\nx": [1.0, 1.0],
        "D2\nx": [-1.0, 0.0],
        "D3\nx": [3.0, 0.0],
    }
    candidates = [{"title": f"D{i}", "content": "x"} for i in range(4)]

    async def body(session, base_url, record):
        scorer = make_scorer(session, base_url)
        scored, _ = await scorer.score("query", candidates, [])
        assert scored[0]["jev_score"] == pytest.approx(0.0)
        assert scored[1]["jev_score"] == pytest.approx(math.sqrt(2) / 2)
        assert scored[2]["jev_score"] == 0.0  # 负余弦 clamp 到 0
        assert scored[3]["jev_score"] == pytest.approx(1.0)

    run_scorer(body, vector=lambda text: vectors[text])


def test_score_truncates_long_text():
    candidate = {"title": "Long Title", "content": words(700)}

    async def body(session, base_url, record):
        scorer = make_scorer(session, base_url)
        scored, _ = await scorer.score("query", [candidate], [])
        assert len(scored) == 1
        sent = [text for batch in record["inputs"] for text in batch]
        assert all(COUNTER.count(text) <= 500 for text in sent)
        doc_text = next(text for text in sent if text.startswith("Long Title\n"))
        assert doc_text.startswith("Long Title\nalpha")
        assert len(doc_text) < len("Long Title\n" + candidate["content"])

    run_scorer(body, limit=512)


def test_score_title_overlong():
    candidate = {"title": words(700, "beta"), "content": "short body"}

    async def body(session, base_url, record):
        scorer = make_scorer(session, base_url)
        scored, _ = await scorer.score("query", [candidate], [])
        assert len(scored) == 1
        sent = [text for batch in record["inputs"] for text in batch]
        assert all(COUNTER.count(text) <= 500 for text in sent)

    run_scorer(body, limit=512)


def test_score_cache_second_call():
    candidates = [{"title": "A", "content": "alpha"}, {"title": "B", "content": "beta"}]

    async def body(session, base_url, record):
        scorer = make_scorer(session, base_url)
        first, first_usage = await scorer.score("query", candidates, [])
        count = record["requests"]
        assert first_usage["batches"][0]["cache_hits"] == 0
        second, usage = await scorer.score("query", candidates, [])
        assert record["requests"] == count
        assert usage["requests"] == 0
        assert usage["input_tokens"] == 0
        assert usage["batches"][0]["cache_hits"] > 0
        assert [c["jev_score"] for c in second] == [c["jev_score"] for c in first]

    run_scorer(body)


def test_score_duplicate_candidates():
    candidates = [
        {"title": "A", "content": "same"},
        {"title": "A", "content": "same"},
        {"title": "B", "content": "other"},
    ]

    async def body(session, base_url, record):
        scorer = make_scorer(session, base_url)
        scored, _ = await scorer.score("query", candidates, [])
        sent = [text for batch in record["inputs"] for text in batch]
        assert set(sent) == {"A\nsame", "B\nother", "query"}
        assert len(sent) == 3
        assert sent.count("A\nsame") == 1
        assert scored[0]["jev_score"] == scored[1]["jev_score"]

    run_scorer(body)


def test_score_batching():
    candidates = [{"title": f"T{i}", "content": f"body {i}"} for i in range(10)]

    async def body(session, base_url, record):
        scorer = make_scorer(session, base_url, batch_size=4)
        scored, usage = await scorer.score("query", candidates, [])
        assert len(scored) == 10
        # query + 10 条文本共 11 个，按 4 一组发 3 次。
        assert record["requests"] == 3
        assert usage["requests"] == 3
        assert usage["batches"][0]["embedding_requests"] == 3
        assert all(len(batch) <= 4 for batch in record["inputs"])

    run_scorer(body)


def test_score_ignores_kwargs():
    candidates = [{"title": "A", "content": "alpha"}, {"title": "B", "content": "beta"}]

    async def body(session, base_url, record):
        scorer = make_scorer(session, base_url)
        plain, _ = await scorer.score("query", candidates, [])
        extra, _ = await scorer.score(
            "query",
            candidates,
            [],
            context={"k": "v"},
            payload_style="inline",
            instruction_style="numbered",
            criterion="necessity",
            previous_jev_score=0.5,
        )
        assert extra == plain

    run_scorer(body)


def test_score_empty_candidates():
    async def body(session, base_url, record):
        scorer = make_scorer(session, base_url)
        scored, usage = await scorer.score("query", [], [])
        assert scored == []
        assert record["requests"] == 0
        for key in ("requests", "judgments", "input_tokens", "output_tokens"):
            assert usage[key] == 0
        assert usage["provider_cost_usd"] is None
        assert usage["batches"] == []

    run_scorer(body)


def test_score_heading_fallback():
    candidates = [{"title": "H", "heading": "heading words here"}]

    async def body(session, base_url, record):
        scorer = make_scorer(session, base_url)
        await scorer.score("query", candidates, [])
        sent = [text for batch in record["inputs"] for text in batch]
        assert "H\nheading words here" in sent

    run_scorer(body)


def count_vector(text):
    """按 alpha/beta 出现次数当二维向量。"""
    lowered = text.lower()
    return [float(lowered.count("alpha")), float(lowered.count("beta"))]


E2E_CORPUS = [
    {"title": "Anchor", "text": "alpha alpha alpha story with Bob Smith."},
    {"title": "Bridge", "text": "alpha beta story where Bob Smith visited Carol Jones."},
    {"title": "Side", "text": "beta beta beta story about Carol Jones."},
    {"title": "Noise", "text": "unrelated words only here."},
]


def run_search(tmp_path, max_hops):
    async def body(session, base_url, record):
        index = sag2.CorpusIndex(tmp_path / "e2e.sqlite", E2E_CORPUS, "fixture", chunk_chars=10000)
        try:
            scorer = make_scorer(session, base_url)
            return await sag2.search_sag2(
                index,
                scorer,
                "alpha story",
                candidate_k=10,
                seed_k=4,
                max_hops=max_hops,
                expansion_term_limit=4,
            )
        finally:
            index.close()

    return run_scorer(body, vector=count_vector)


def test_search_sag2_end_to_end_hop0(tmp_path):
    result = run_search(tmp_path, 0)
    stages = [entry["stage"] for entry in result["trace"]]
    assert stages.count("jev") == 1
    scores = [row["jev_score"] for row in result["candidates"]]
    assert scores == sorted(scores, reverse=True)
    assert all(row["jev_model"] == MODEL for row in result["candidates"])
    assert result["candidates"][0]["title"] == "Anchor"


def test_search_sag2_end_to_end_two_hops(tmp_path):
    result = run_search(tmp_path, 2)
    stages = [entry["stage"] for entry in result["trace"]]
    # 4 篇语料第 0 跳已全部入选，扩展轮没有新候选可判，只剩第 0 跳一条 jev（上限 3）。
    assert stages.count("jev") == 1
    assert stages[-1] == "expansion"
    scores = [row["jev_score"] for row in result["candidates"]]
    assert scores == sorted(scores, reverse=True)
    assert all(row["jev_model"] == MODEL for row in result["candidates"])


def test_score_concurrent_usage_isolated():
    candidates_a = [{"title": f"A{i}", "content": f"alpha {i}"} for i in range(3)]
    candidates_b = [{"title": f"B{i}", "content": f"beta number {i}"} for i in range(5)]

    async def body(session, base_url, record):
        shared = make_scorer(session, base_url)
        (_, usage_a), (_, usage_b) = await asyncio.gather(
            shared.score("query a", candidates_a, []),
            shared.score("query b", candidates_b, []),
        )
        baseline_a = (await make_scorer(session, base_url).score("query a", candidates_a, []))[1]
        baseline_b = (await make_scorer(session, base_url).score("query b", candidates_b, []))[1]
        for usage, baseline in ((usage_a, baseline_a), (usage_b, baseline_b)):
            assert usage["requests"] == baseline["requests"] == 1
            assert usage["input_tokens"] == baseline["input_tokens"] > 0
        assert usage_a["input_tokens"] != usage_b["input_tokens"]

    run_scorer(body, delay=0.05)


def test_embed_batch_lru_eviction():
    async def body(session, base_url, record):
        client = dense_retriever.EmbeddingClient(session, base_url, MODEL, "1", max_cache=2)
        await client.embed_batch(["a"])
        await client.embed_batch(["bb"])
        await client.embed_batch(["ccc"])
        assert not client.cached("a")
        assert client.cached("bb")
        assert client.cached("ccc")
        before = record["requests"]
        await client.embed_batch(["a"])
        assert record["requests"] == before + 1
        assert record["inputs"][-1] == ["a"]

    run_scorer(body)


@pytest.mark.parametrize("mangle", ["short", "skip_index"])
def test_embed_batch_bad_response_shapes(mangle):
    async def body(session, base_url, record):
        client = dense_retriever.EmbeddingClient(session, base_url, MODEL, "1")
        with pytest.raises(RuntimeError):
            await client.embed_batch(["a", "bb", "ccc"])

    run_scorer(body, mangle=mangle)


def test_score_truncates_long_query():
    async def body(session, base_url, record):
        scorer = make_scorer(session, base_url)
        scored, _ = await scorer.score(words(700, "gamma"), [{"title": "T", "content": "x"}], [])
        assert len(scored) == 1
        sent = [text for batch in record["inputs"] for text in batch]
        assert all(COUNTER.count(text) <= 500 for text in sent)

    run_scorer(body, limit=512)
