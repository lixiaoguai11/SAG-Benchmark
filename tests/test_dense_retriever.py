"""第 0 跳换成 ES kNN 稠密检索（--first-stage dense，embedding_JEV 分支）。

四个关注点：
1. ES id → 本地 chunk id 的映射：常规行、正文自带杂散 ``# `` 前缀的行、对不上的行直接报错；
2. kNN 检索：embedding 请求体、es kNN 请求体、排除已见片段、命中的是完整 chunk 行；
3. ``search_sag2`` 的第 0 跳替换：trace 第一条 stage 是 dense、后续轮照旧走扩展检索，
   JEV 判分输入与 BM25 模式同形；
4. CLI：config.json 记 first_stage=dense、bm25 模式的 config 不带 dense 字段、
   ``bm25_metrics`` 一列在 dense 模式下承载第 0 跳 dense 排名。

ES 文档形状按线上 source_chunks 的真实口径造：heading = 文章标题（即本地
chunks 表的 title 列），content = "# 标题\\n正文"，其中正文就是本地 content 列
（个别行自带杂散 ``# `` 前缀）。映射按 (title, content) 连接。
"""

import asyncio
import json

import aiohttp
import pytest
from aiohttp import web

from scripts import run_sag2_benchmark as benchmark

sag2 = __import__("sag2")
dense_retriever = __import__("dense_retriever")

CORPUS = [
    {"title": "Anchor", "text": "Anchor birthplace depicts Alice Paul. Bob Smith."},
    {"title": "Bridge", "text": "Bob Smith settled in New Jersey. Carol Jones."},
    {"title": "Stray", "text": "# Stray table row content."},
    {"title": "Unmapped", "text": "This one is only in SQLite."},
]


def es_documents(index):
    """按线上 source_chunks 的口径造 ES 文档：heading = 标题，content = "# 标题\\n正文"。"""
    rows = list(index.db.execute("SELECT id,title,content FROM chunks ORDER BY id"))
    return {
        f"es-{row['id']}": {
            "heading": row["title"],
            "content": f"# {row['title']}\n{row['content']}",
        }
        for row in rows
    }


def make_settings(port, data_source_id="test-source", model="text-embedding-bge-large-en-v1.5"):
    return {
        "es_host": "127.0.0.1",
        "es_port": port,
        "es_scheme": "http",
        "es_index": "source_chunks",
        "es_username": "elastic",
        "es_password": "test-pass",
        "es_data_source_id": data_source_id,
        "embedding_base_url": f"http://127.0.0.1:{port}/v1",
        "embedding_model": model,
        "embedding_api_key": "1",
    }


def es_scroll_response(documents):
    """prepare() 首轮 scroll 请求的应答体。"""
    return {
        "_scroll_id": "scroll-1",
        "hits": {"hits": [{"_id": key, "_source": source} for key, source in documents.items()]},
    }


@pytest.fixture
def index(tmp_path):
    built = sag2.CorpusIndex(tmp_path / "dense.sqlite", CORPUS, "fixture", chunk_chars=10000)
    try:
        yield built
    finally:
        built.close()


def test_es_chunk_map_joins_normal_and_stray_hash_rows(index):
    documents = es_documents(index)
    # Stray 的本地正文以 '# ' 开头——线上语料里有两行这样的（表格行被当成正文）。
    stray = [
        key
        for key, source in documents.items()
        if source["content"].partition("\n")[2].startswith("# ")
    ]
    assert stray, "fixture should contain a body that starts with '# '"

    async def scenario():
        async def scroll(request):
            return web.json_response(es_scroll_response(documents))

        async def scroll_continue(request):
            # 续滚没有更多文档，返回空命中让 while hits 结束。
            return web.json_response({"_scroll_id": "scroll-1", "hits": {"hits": []}})

        async def scroll_delete(request):
            return web.json_response({"succeeded": True})

        app = web.Application()
        app.router.add_post("/source_chunks/_search", scroll)
        app.router.add_post("/_search/scroll", scroll_continue)
        app.router.add_delete("/_search/scroll", scroll_delete)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                retriever = dense_retriever.DenseRetriever(index, session, make_settings(port))
                mapped = await retriever.prepare()
                assert mapped == index.total
                # 每条 ES 文档映射到 (标题, 正文) 都一致的本地 chunk。
                for key, source in documents.items():
                    local_id = retriever._es_to_local[key]
                    row = index.db.execute(
                        "SELECT title,content FROM chunks WHERE id=?", (local_id,)
                    ).fetchone()
                    _, _, body = source["content"].partition("\n")
                    assert row["title"] == source["heading"]
                    assert row["content"] == body
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_es_chunk_map_aborts_when_a_local_chunk_has_no_es_document(index):
    documents = es_documents(index)
    dropped = next(key for key, source in documents.items() if source["heading"] == "Stray")
    del documents[dropped]

    async def scenario():
        async def scroll(request):
            return web.json_response(es_scroll_response(documents))

        async def scroll_continue(request):
            return web.json_response({"_scroll_id": "scroll-1", "hits": {"hits": []}})

        async def scroll_delete(request):
            return web.json_response({"succeeded": True})

        app = web.Application()
        app.router.add_post("/source_chunks/_search", scroll)
        app.router.add_post("/_search/scroll", scroll_continue)
        app.router.add_delete("/_search/scroll", scroll_delete)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                retriever = dense_retriever.DenseRetriever(index, session, make_settings(port))
                # ES 少一篇：3/4 映射不上，直接抛错，不带着残缺映射跑分。
                with pytest.raises(RuntimeError, match="of .* local chunks"):
                    await retriever.prepare()
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_knn_retrieve_embeds_query_skips_excluded_and_returns_full_rows(index):
    documents = es_documents(index)
    order = ["es-1", "es-3", "es-2", "es-4"]  # ES 相似度名次
    seen_inputs = []

    async def scenario():
        knn_bodies = []

        async def embeddings(request):
            assert request.headers["Authorization"] == "Bearer 1"
            payload = await request.json()
            seen_inputs.append(payload["input"])
            assert payload["model"] == "text-embedding-bge-large-en-v1.5"
            return web.json_response(
                {
                    "data": [{"embedding": [0.1, 0.2, 0.3, 0.4], "index": 0}],
                    "usage": {"prompt_tokens": 7},
                }
            )

        async def search(request):
            assert request.headers["Authorization"].startswith("Basic ")
            knn_bodies.append(await request.json())
            return web.json_response(
                {
                    "hits": {
                        "hits": [
                            {"_id": key, "_score": 0.9 - 0.1 * position}
                            for position, key in enumerate(order)
                        ]
                    }
                }
            )

        app = web.Application()
        app.router.add_post("/v1/embeddings", embeddings)
        app.router.add_post("/source_chunks/_search", search)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                retriever = dense_retriever.DenseRetriever(index, session, make_settings(port))
                retriever._es_to_local = {key: int(key.split("-")[1]) for key in documents}
                hits = await retriever.retrieve("Where was Alice born?", {1}, 3)
                # 排除 1 号后按 ES 名次取 3 个；请求量按 limit+excluded 扩。
                assert [hit["id"] for hit in hits] == [3, 2, 4]
                assert knn_bodies[0]["knn"]["k"] == 4
                assert knn_bodies[0]["knn"]["filter"] == {"term": {"data_source_id": "test-source"}}
                # 进 embedding 的是问题原文，不带任何前缀。
                assert seen_inputs == [["Where was Alice born?"]]
                assert retriever.embedder.usage == {"requests": 1, "input_tokens": 7}
                row = index.db.execute("SELECT * FROM chunks WHERE id=3").fetchone()
                for key in row.keys():
                    assert hits[0][key] == row[key]
                # es-3 在 order 里排第二，分数是 0.9 - 0.1*1。
                assert hits[0]["score"] == pytest.approx(0.8)
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


class DenseOracleJev(sag2.JevClient):
    """判分固定：Anchor 0.8、Bridge 0.6、其余 0.05。"""

    def __init__(self):
        super().__init__(None, "http://localhost/decisions", "oracle", "local-test")
        self.payloads = []

    async def score(self, query, candidates, evidence, **kwargs):
        self.payloads.append((query, candidates, evidence))
        scored = [
            {
                **candidate,
                "jev_score": {"Anchor": 0.8, "Bridge": 0.6}.get(candidate["title"], 0.05),
            }
            for candidate in candidates
        ]
        return scored, {
            "requests": 1,
            "judgments": len(candidates),
            "input_tokens": 100,
            "output_tokens": 10,
            "provider_cost_usd": 0.0,
            "batches": [{"model": "oracle"}],
        }


def test_search_sag2_dense_hop0_swaps_only_first_round(index):
    documents = es_documents(index)

    async def scenario():
        seen_knn_queries = []

        async def embeddings(request):
            return web.json_response(
                {"data": [{"embedding": [0.1, 0.2, 0.3, 0.4]}], "usage": {"prompt_tokens": 7}}
            )

        async def search(request):
            body = await request.json()
            if "knn" not in body:
                # prepare() 的首轮 scroll 请求与 kNN 同路径，按请求体区分。
                return web.json_response(es_scroll_response(documents))
            seen_knn_queries.append(body)
            # 第 0 跳：两篇按 dense 名次回来。
            return web.json_response(
                {"hits": {"hits": [{"_id": "es-1", "_score": 0.9}, {"_id": "es-2", "_score": 0.8}]}}
            )

        async def scroll_continue(request):
            return web.json_response({"_scroll_id": "scroll-1", "hits": {"hits": []}})

        async def scroll_delete(request):
            return web.json_response({"succeeded": True})

        app = web.Application()
        app.router.add_post("/v1/embeddings", embeddings)
        app.router.add_post("/source_chunks/_search", search)
        app.router.add_post("/_search/scroll", scroll_continue)
        app.router.add_delete("/_search/scroll", scroll_delete)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                retriever = dense_retriever.DenseRetriever(index, session, make_settings(port))
                await retriever.prepare()
                client = DenseOracleJev()
                result = await sag2.search_sag2(
                    index,
                    client,
                    "Anchor birthplace",
                    candidate_k=10,
                    seed_k=5,
                    max_hops=1,
                    expansion_term_limit=2,
                    hop0_retriever=retriever,
                )
                stages = [entry["stage"] for entry in result["trace"]]
                # 第 0 跳 dense；后续轮照旧（扩展检索 + 判分）。
                assert stages[0] == "dense"
                assert "bm25" not in stages
                assert "expansion" in stages
                # 第 0 跳的基线（bm25 列）就是 dense 名次。
                assert [row["title"] for row in result["baseline"]] == ["Anchor", "Bridge"]
                # 判分请求的候选行含 SQLite 的完整字段（id/title/content/…）。
                query, candidates, evidence = client.payloads[0]
                assert query == "Anchor birthplace"
                assert [c["title"] for c in candidates] == ["Anchor", "Bridge"]
                assert all("content" in c and "full_doc" in c for c in candidates)
                # 每条 kNN 请求都只查这个 data source。
                assert all(
                    body["knn"]["filter"]["term"]["data_source_id"] == "test-source"
                    for body in seen_knn_queries
                )
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_cli_dense_mode_writes_first_stage_config_and_dense_baseline(tmp_path):
    # run_dataset 会用这份数据集自己建索引，ES 文档必须按它的语料造，不是外层 fixture。
    corpus = [{"title": "Anchor", "text": "Anchor evidence", "idx": "source_0"}]
    samples = [
        {
            "id": "musique",
            "question": "Anchor?",
            "answer": "yes",
            "paragraphs": [{"title": "Anchor", "text": "Anchor evidence", "is_supporting": True}],
        }
    ]
    (tmp_path / "musique.json").write_text(json.dumps(samples))
    (tmp_path / "musique_corpus.json").write_text(json.dumps(corpus))
    documents = {"es-1": {"heading": "Anchor", "content": "# Anchor\nAnchor evidence"}}

    async def scenario():
        async def embeddings(request):
            return web.json_response(
                {"data": [{"embedding": [0.1, 0.2, 0.3, 0.4]}], "usage": {"prompt_tokens": 7}}
            )

        async def search(request):
            body = await request.json()
            if "knn" not in body:
                return web.json_response(es_scroll_response(documents))
            return web.json_response({"hits": {"hits": [{"_id": "es-1", "_score": 0.9}]}})

        async def scroll_continue(request):
            return web.json_response({"_scroll_id": "scroll-1", "hits": {"hits": []}})

        async def scroll_delete(request):
            return web.json_response({"succeeded": True})

        app = web.Application()
        app.router.add_post("/v1/embeddings", embeddings)
        app.router.add_post("/source_chunks/_search", search)
        app.router.add_post("/_search/scroll", scroll_continue)
        app.router.add_delete("/_search/scroll", scroll_delete)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                client = sag2.JevClient(
                    session, f"http://127.0.0.1:{port}/decisions", "oracle", "local-test"
                )

                async def fixed_score(query, candidates, evidence, **kwargs):
                    return (
                        [{**c, "jev_score": 0.7} for c in candidates],
                        {
                            "requests": 1,
                            "judgments": len(candidates),
                            "input_tokens": 10,
                            "output_tokens": 1,
                            "provider_cost_usd": 0.0,
                            "batches": [{"model": "oracle"}],
                        },
                    )

                client.score = fixed_score
                settings = make_settings(port)
                args = benchmark.build_parser().parse_args(
                    [
                        "--dataset-dir",
                        str(tmp_path),
                        "--max-hops",
                        "0",
                        "--cache-dir",
                        str(tmp_path / "cache"),
                        "--first-stage",
                        "dense",
                        "--es-data-source-id",
                        settings["es_data_source_id"],
                        "--embedding-model",
                        settings["embedding_model"],
                    ]
                )
                args.dense_settings = settings
                summary = await benchmark.run_dataset("musique", args, client, tmp_path / "output")
                config = json.loads((tmp_path / "output/musique/config.json").read_text())
                assert config["first_stage"] == "dense"
                assert config["first_stage_retrieval"] == "es_knn_cosine"
                assert config["es_data_source_id"] == settings["es_data_source_id"]
                assert config["embedding_model"] == settings["embedding_model"]
                assert config["dense_retriever_sha256"]
                assert config["algorithm"] == "SAG2"
                # bm25 模式的 config 不带任何 dense 字段。
                args_bm25 = benchmark.build_parser().parse_args(
                    ["--dataset-dir", str(tmp_path), "--max-hops", "0", "--cache-dir", str(tmp_path / "cache2")]
                )
                await benchmark.run_dataset("musique", args_bm25, client, tmp_path / "output-bm25")
                config_bm25 = json.loads((tmp_path / "output-bm25/musique/config.json").read_text())
                assert "first_stage" not in config_bm25
                assert "es_data_source_id" not in config_bm25
                # dense 模式下 bm25_metrics 一列记的就是第 0 跳 dense 排名。
                detail = json.loads(
                    (tmp_path / "output/musique/details.jsonl").read_text().splitlines()[0]
                )
                assert detail["bm25_docs"] == ["Anchor\nAnchor evidence"]
                assert summary["bm25_metrics"]["Recall@5"] == 1
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


BM25_CONFIG_KEYS = [
    "dataset", "algorithm", "metric_unit", "corpus_sha256", "questions_sha256",
    "algorithm_sha256", "chunking_sha256", "candidate_k", "seed_k", "max_hops",
    "expansion_term_limit", "chunk_chars", "chunk_policy", "top_k", "k_list",
    "offset", "limit", "jev_base_url", "jev_model", "jev_question_type",
    "jev_criterion", "jev_payload_style", "jev_instruction_style",
    "expansion_term_method", "expansion_retrieval_method", "final_ranking",
    "carried_bm25_top_k", "extra_final_rerank", "local_final_ranking",
    "jev_filtering", "tokenizer",
]


def test_main_rejects_dense_flags_in_wrong_combinations(monkeypatch, capsys):
    cases = [
        # --dense-expansion-text 只在 --expansion-retrieval dense 时可用。
        (["--dense-expansion-text", "query_term"], "--dense-expansion-text"),
        # 两个 dense 开关都只支持 --mode sag2（默认 sag2 之外要显式报错）。
        (["--first-stage", "dense", "--mode", "agentic"], "--first-stage dense"),
        (["--expansion-retrieval", "dense", "--mode", "agentic"], "--expansion-retrieval dense"),
    ]
    for argv, message in cases:
        monkeypatch.setattr("sys.argv", ["run_sag2_benchmark.py", *argv])
        with pytest.raises(SystemExit) as excinfo:
            benchmark.main()
        assert excinfo.value.code == 2
        assert message in capsys.readouterr().err


def write_tiny_dataset(tmp_path):
    corpus = [{"title": "Anchor", "text": "Anchor evidence", "idx": "source_0"}]
    samples = [
        {
            "id": "musique",
            "question": "Anchor?",
            "answer": "yes",
            "paragraphs": [{"title": "Anchor", "text": "Anchor evidence", "is_supporting": True}],
        }
    ]
    (tmp_path / "musique.json").write_text(json.dumps(samples))
    (tmp_path / "musique_corpus.json").write_text(json.dumps(corpus))
    return {"es-1": {"heading": "Anchor", "content": "# Anchor\nAnchor evidence"}}


async def run_config_scenario(tmp_path, extra_args):
    """起本地 mock 的 ES/embedding 服务，按 extra_args 跑一次 run_dataset，返回 config.json。"""
    documents = write_tiny_dataset(tmp_path)

    async def embeddings(request):
        return web.json_response(
            {"data": [{"embedding": [0.1, 0.2, 0.3, 0.4]}], "usage": {"prompt_tokens": 7}}
        )

    async def search(request):
        body = await request.json()
        if "knn" not in body:
            return web.json_response(es_scroll_response(documents))
        return web.json_response({"hits": {"hits": [{"_id": "es-1", "_score": 0.9}]}})

    async def scroll_continue(request):
        return web.json_response({"_scroll_id": "scroll-1", "hits": {"hits": []}})

    async def scroll_delete(request):
        return web.json_response({"succeeded": True})

    app = web.Application()
    app.router.add_post("/v1/embeddings", embeddings)
    app.router.add_post("/source_chunks/_search", search)
    app.router.add_post("/_search/scroll", scroll_continue)
    app.router.add_delete("/_search/scroll", scroll_delete)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        async with aiohttp.ClientSession() as session:
            client = sag2.JevClient(
                session, f"http://127.0.0.1:{port}/decisions", "oracle", "local-test"
            )

            async def fixed_score(query, candidates, evidence, **kwargs):
                return (
                    [{**c, "jev_score": 0.7} for c in candidates],
                    {
                        "requests": 1,
                        "judgments": len(candidates),
                        "input_tokens": 10,
                        "output_tokens": 1,
                        "provider_cost_usd": 0.0,
                        "batches": [{"model": "oracle"}],
                    },
                )

            client.score = fixed_score
            args = benchmark.build_parser().parse_args(
                [
                    "--dataset-dir", str(tmp_path),
                    "--max-hops", "0",
                    "--cache-dir", str(tmp_path / "cache"),
                    *extra_args,
                ]
            )
            args.dense_settings = make_settings(port)
            await benchmark.run_dataset("musique", args, client, tmp_path / "output")
            return json.loads((tmp_path / "output/musique/config.json").read_text())
    finally:
        await runner.cleanup()


def test_bm25_config_keys_unchanged(tmp_path):
    config = asyncio.run(run_config_scenario(tmp_path, []))
    assert list(config) == BM25_CONFIG_KEYS
    assert config["expansion_retrieval_method"] == sag2.RETRIEVAL_METHOD
    assert "dense_expansion_text" not in config


def test_dense_hop0_config_keys_unchanged(tmp_path):
    config = asyncio.run(
        run_config_scenario(
            tmp_path,
            ["--first-stage", "dense", "--es-data-source-id", "test-source"],
        )
    )
    assert list(config) == BM25_CONFIG_KEYS + [
        "first_stage", "first_stage_retrieval", "es_index", "es_data_source_id",
        "embedding_model", "embedding_base_url", "dense_retriever_sha256",
    ]
    assert config["expansion_retrieval_method"] == sag2.RETRIEVAL_METHOD
    assert "dense_expansion_text" not in config


def test_all_dense_config_records_expansion_fields(tmp_path):
    config = asyncio.run(
        run_config_scenario(
            tmp_path,
            [
                "--first-stage", "dense",
                "--expansion-retrieval", "dense",
                "--es-data-source-id", "test-source",
            ],
        )
    )
    assert config["first_stage"] == "dense"
    assert config["expansion_retrieval_method"] == dense_retriever.DENSE_EXPANSION_METHOD
    assert config["dense_expansion_text"] == "term"
    assert config["es_data_source_id"] == "test-source"
    assert config["dense_retriever_sha256"]
    # expansion_retrieval_method 原位覆盖，dense_expansion_text 追加在末尾。
    assert list(config) == BM25_CONFIG_KEYS + [
        "first_stage", "first_stage_retrieval", "es_index", "es_data_source_id",
        "embedding_model", "embedding_base_url", "dense_retriever_sha256",
        "dense_expansion_text",
    ]


def test_bm25_hop0_with_dense_expansion_config(tmp_path):
    config = asyncio.run(
        run_config_scenario(
            tmp_path,
            [
                "--expansion-retrieval", "dense",
                "--dense-expansion-text", "query_term",
                "--es-data-source-id", "test-source",
            ],
        )
    )
    assert "first_stage" not in config
    assert "first_stage_retrieval" not in config
    assert config["es_data_source_id"] == "test-source"
    assert config["embedding_model"]
    assert config["expansion_retrieval_method"] == dense_retriever.DENSE_EXPANSION_METHOD
    assert config["dense_expansion_text"] == "query_term"
    assert list(config) == BM25_CONFIG_KEYS + [
        "es_index", "es_data_source_id", "embedding_model", "embedding_base_url",
        "dense_retriever_sha256", "dense_expansion_text",
    ]


EXPANSION_ORDERS = {
    "alpha": ["es-1", "es-2", "es-3", "es-4"],
    "Bob Smith": ["es-3", "es-2", "es-1", "es-4"],
}


async def with_expansion_retriever(index, body, *, orders=EXPANSION_ORDERS):
    """起 mock 服务：embedding 按文本长度出不同向量，kNN 按向量对应的词返回固定名次。"""
    documents = es_documents(index)
    embedded, knn_bodies, by_length = [], [], {}
    for text, order in orders.items():
        by_length[float(len(text))] = order

    async def embeddings(request):
        payload = await request.json()
        text = payload["input"][0]
        embedded.append(text)
        return web.json_response(
            {"data": [{"embedding": [float(len(text)), 0, 0, 0]}], "usage": {"prompt_tokens": 1}}
        )

    async def search(request):
        payload = await request.json()
        if "knn" not in payload:
            return web.json_response(es_scroll_response(documents))
        knn_bodies.append(payload)
        order = by_length.get(payload["knn"]["query_vector"][0], [])
        return web.json_response(
            {
                "hits": {
                    "hits": [
                        {"_id": key, "_score": 0.9 - 0.1 * pos} for pos, key in enumerate(order)
                    ]
                }
            }
        )

    async def scroll_continue(request):
        return web.json_response({"_scroll_id": "scroll-1", "hits": {"hits": []}})

    async def scroll_delete(request):
        return web.json_response({"succeeded": True})

    app = web.Application()
    app.router.add_post("/v1/embeddings", embeddings)
    app.router.add_post("/source_chunks/_search", search)
    app.router.add_post("/_search/scroll", scroll_continue)
    app.router.add_delete("/_search/scroll", scroll_delete)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        async with aiohttp.ClientSession() as session:
            retriever = dense_retriever.DenseRetriever(index, session, make_settings(port))
            await retriever.prepare()
            return await body(retriever, embedded, knn_bodies)
    finally:
        await runner.cleanup()


def test_retrieve_expansion_round_robin_interleave(index):
    terms = [
        {"term": "alpha", "kind": "word"},
        {"term": "bob smith", "kind": "name_phrase", "name": "Bob Smith"},
    ]

    async def body(retriever, embedded, knn_bodies):
        hits, queries = await retriever.retrieve_expansion("q", terms, {1}, 3)
        # 两个词各嵌一次；名字词用原写法，不用去停用词后的 term。
        assert set(embedded) == {"alpha", "Bob Smith"}
        assert all(b["knn"]["k"] == 4 for b in knn_bodies)
        assert all(
            b["knn"]["filter"] == {"term": {"data_source_id": "test-source"}}
            for b in knn_bodies
        )
        # alpha: 2,3,4（排除 1）；Bob Smith: 3,2,4。交错：2(t1r1), 3(t2r1), 4(t1r3)。
        assert [h["id"] for h in hits] == [2, 3, 4]
        assert 1 not in [h["id"] for h in hits]
        assert [(h["expansion_term"], h["expansion_term_rank"], h["expansion_dense_rank"]) for h in hits] == [
            ("alpha", 1, 1),
            ("bob smith", 2, 1),
            ("alpha", 1, 3),
        ]
        assert all("ranking_expression" not in h and "expansion_bm25_rank" not in h for h in hits)
        assert queries[0]["embedding_text"] == "alpha"
        assert queries[1]["embedding_text"] == "Bob Smith"
        assert queries[0]["kind"] == "word" and queries[1]["kind"] == "name_phrase"
        assert [q["term_rank"] for q in queries] == [1, 2]
        assert queries[0]["retrieved_count"] == 3
        assert [s["dense_rank"] for s in queries[0]["selected"]] == [1, 3]
        assert [s["dense_rank"] for s in queries[1]["selected"]] == [1]
        assert queries[0]["selected"][0]["document_id"] == hits[0]["document_id"]
        assert all("match_expression" not in q for q in queries)
        # limit=2：第一圈名次（2、3）就取满，直接返回，不进第二圈。
        hits2, queries2 = await retriever.retrieve_expansion("q", terms, {1}, 2)
        assert [h["id"] for h in hits2] == [2, 3]
        assert len(queries2[0]["selected"]) == 1
        assert queries2[0]["selected"][0]["dense_rank"] == 1

    asyncio.run(with_expansion_retriever(index, body))


def test_retrieve_expansion_query_term_text_and_unknown_mode(index):
    terms = [{"term": "bob smith", "kind": "name_phrase", "name": "Bob Smith"}]

    async def body(retriever, embedded, knn_bodies):
        hits, queries = await retriever.retrieve_expansion(
            "Who?", terms, set(), 2, text_mode="query_term"
        )
        assert embedded == ["Who? Bob Smith"]
        assert queries[0]["embedding_text"] == "Who? Bob Smith"
        with pytest.raises(ValueError):
            await retriever.retrieve_expansion("Who?", terms, set(), 2, text_mode="bogus")

    asyncio.run(with_expansion_retriever(index, body, orders={"Who? Bob Smith": ["es-1", "es-2"]}))


def test_empty_expression_still_expands_only_with_dense_expansion(index):
    query = "what is the"
    # 全停用词的问题拼不出 FTS 表达式：BM25 扩展会在这里断掉，dense 扩展不依赖表达式。
    assert index.match_query(query) == ""
    # 第 0 跳 kNN 按问题原文回 Anchor、Bridge；扩展轮的词是 Alice Paul / anchor
    # （从两篇种子里选出），kNN 回 Stray、Unmapped。
    orders = {
        query: ["es-1", "es-2"],
        "Alice Paul": ["es-3", "es-4"],
        "anchor": ["es-4", "es-3"],
    }

    async def run_search(expansion):
        async def body(retriever, embedded, knn_bodies):
            return await sag2.search_sag2(
                index,
                DenseOracleJev(),
                query,
                candidate_k=3,
                seed_k=3,
                max_hops=1,
                expansion_term_limit=2,
                hop0_retriever=retriever,
                expansion_retriever=retriever if expansion else None,
            )

        return await with_expansion_retriever(index, body, orders=orders)

    result_dense = asyncio.run(run_search(True))
    stages = [entry["stage"] for entry in result_dense["trace"]]
    assert stages == ["dense", "jev", "expansion", "jev"]
    expansion = result_dense["trace"][2]
    assert expansion["expansion_queries"][0]["embedding_text"]
    # 扩展轮带回的是 Stray、Unmapped 两篇新候选（第 0 跳的 Anchor、Bridge 已在 seen 里）。
    assert expansion["candidate_ids"] == [3, 4]

    # 同一个问题换成 BM25 扩展：表达式为空，第 1 跳直接断掉，只剩第 0 跳。
    result_bm25 = asyncio.run(run_search(False))
    assert [entry["stage"] for entry in result_bm25["trace"]] == ["dense", "jev"]


def test_dense_expansion_end_to_end_records_query_term_texts(tmp_path):
    """run_dataset 全链路：--max-hops 1 + 双 dense 开关 + query_term，读 details.jsonl。"""
    question = "Where was Alice Paul born?"
    corpus = [
        {"title": "Anchor", "text": "Alice Paul founded the National Woman Party.", "idx": "source_0"},
        {"title": "Bridge", "text": "Alice Paul was born in New Jersey.", "idx": "source_1"},
        {"title": "Aside", "text": "Suffrage history in the United States.", "idx": "source_2"},
    ]
    samples = [
        {
            "id": "musique",
            "question": question,
            "answer": "New Jersey",
            "paragraphs": [
                {
                    "title": "Anchor",
                    "text": "Alice Paul founded the National Woman Party.",
                    "is_supporting": False,
                },
                {"title": "Bridge", "text": "Alice Paul was born in New Jersey.", "is_supporting": True},
            ],
        }
    ]
    (tmp_path / "musique.json").write_text(json.dumps(samples))
    (tmp_path / "musique_corpus.json").write_text(json.dumps(corpus))
    documents = {
        f"es-{position}": {
            "heading": document["title"],
            "content": f"# {document['title']}\n{document['text']}",
        }
        for position, document in enumerate(corpus, start=1)
    }
    # embedding 向量按文本长度取值，kNN 名次按该长度查表：第 0 跳用问题原文，
    # 扩展轮用「问题 + 扩展词」。
    orders = {
        len(question): ["es-1", "es-2"],
        len(f"{question} New Jersey"): ["es-3", "es-2"],
        len(f"{question} founded"): ["es-2", "es-3"],
        len(f"{question} National Woman Party"): ["es-3"],
    }

    async def embeddings(request):
        text = (await request.json())["input"][0]
        return web.json_response(
            {"data": [{"embedding": [float(len(text)), 0, 0, 0]}], "usage": {"prompt_tokens": 1}}
        )

    async def search(request):
        payload = await request.json()
        if "knn" not in payload:
            return web.json_response(es_scroll_response(documents))
        order = orders.get(payload["knn"]["query_vector"][0], [])
        return web.json_response(
            {
                "hits": {
                    "hits": [
                        {"_id": key, "_score": 0.9 - 0.1 * position}
                        for position, key in enumerate(order)
                    ]
                }
            }
        )

    async def scroll_continue(request):
        return web.json_response({"_scroll_id": "scroll-1", "hits": {"hits": []}})

    async def scroll_delete(request):
        return web.json_response({"succeeded": True})

    async def scenario():
        app = web.Application()
        app.router.add_post("/v1/embeddings", embeddings)
        app.router.add_post("/source_chunks/_search", search)
        app.router.add_post("/_search/scroll", scroll_continue)
        app.router.add_delete("/_search/scroll", scroll_delete)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                client = sag2.JevClient(
                    session, f"http://127.0.0.1:{port}/decisions", "oracle", "local-test"
                )

                async def fixed_score(query, candidates, evidence, **kwargs):
                    return (
                        [{**c, "jev_score": 0.7} for c in candidates],
                        {
                            "requests": 1,
                            "judgments": len(candidates),
                            "input_tokens": 10,
                            "output_tokens": 1,
                            "provider_cost_usd": 0.0,
                            "batches": [{"model": "oracle"}],
                        },
                    )

                client.score = fixed_score
                args = benchmark.build_parser().parse_args(
                    [
                        "--dataset-dir", str(tmp_path),
                        "--max-hops", "1",
                        "--cache-dir", str(tmp_path / "cache"),
                        "--first-stage", "dense",
                        "--expansion-retrieval", "dense",
                        "--dense-expansion-text", "query_term",
                        "--es-data-source-id", "test-source",
                    ]
                )
                args.dense_settings = make_settings(port)
                await benchmark.run_dataset("musique", args, client, tmp_path / "output")
        finally:
            await runner.cleanup()

    asyncio.run(scenario())
    row = json.loads((tmp_path / "output/musique/details.jsonl").read_text().splitlines()[0])
    stages = [entry["stage"] for entry in row["trace"]]
    assert stages == ["dense", "jev", "expansion", "jev"]
    expansion = row["trace"][2]
    # 扩展词是从两篇种子（Anchor、Bridge）里挑出的，query_term 档下每条
    # embedding_text 都是「问题原文 + 词」：问题文本被原样送进 embedding 服务。
    assert expansion["terms"] == ["new jersey", "founded", "national woman party"]
    assert len(expansion["expansion_queries"]) == 3
    for query_entry in expansion["expansion_queries"]:
        assert query_entry["embedding_text"].startswith(question)
    # 「New Jersey」词的 kNN 回 Aside、Bridge；Bridge 已在第 0 跳见过，
    # 扩展轮只带回 Aside 一篇新候选。
    assert expansion["candidate_ids"] == [3]
    assert expansion["expansion_queries"][0]["selected"] == [
        {"document_id": 3, "dense_rank": 1, "dense_score": pytest.approx(0.9)}
    ]


def test_expansion_seed_query_rejected_with_any_dense_retriever(index):
    async def body(retriever, embedded, knn_bodies):
        with pytest.raises(ValueError, match="dense 检索"):
            await sag2.search_sag2(
                index,
                DenseOracleJev(),
                "Where was Alice born?",
                max_hops=1,
                hop0_retriever=retriever,
                expansion_seed_query=True,
            )
        with pytest.raises(ValueError, match="dense 检索"):
            await sag2.search_sag2(
                index,
                DenseOracleJev(),
                "Where was Alice born?",
                max_hops=1,
                expansion_retriever=retriever,
                expansion_seed_query=True,
            )

    asyncio.run(with_expansion_retriever(index, body, orders={}))


def test_embedding_cache_evicts_least_recently_used_entry():
    async def scenario():
        counts = []

        async def embeddings(request):
            counts.append((await request.json())["input"][0])
            return web.json_response(
                {"data": [{"embedding": [0.1, 0.2, 0.3, 0.4]}], "usage": {"prompt_tokens": 3}}
            )

        app = web.Application()
        app.router.add_post("/v1/embeddings", embeddings)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                client = dense_retriever.EmbeddingClient(
                    session, f"http://127.0.0.1:{port}/v1", "test-model", "1", max_cache=2
                )
                await client.embed("first")
                await client.embed("second")
                # 命中缓存不产生请求，并把 first 挪回最近使用。
                assert await client.embed("first") == [0.1, 0.2, 0.3, 0.4]
                await client.embed("third")
                # 容量 2：third 进来时逐出的是 second（最久未用）。
                await client.embed("first")
                await client.embed("second")
                assert counts == ["first", "second", "third", "second"]
                assert client.usage == {"requests": 4, "input_tokens": 12}
        finally:
            await runner.cleanup()

    asyncio.run(scenario())
