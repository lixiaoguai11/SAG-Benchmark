"""Offline protocol tests; the HTTP server is local and makes no paid calls."""

import asyncio
import json
from unittest.mock import patch

import aiohttp
import pytest
from aiohttp import web
from scripts import run_paper_controls as run

SERVED_MODEL = "local-jev-build-7"


async def verify(directory):
    calls = []
    statuses = iter([499, 500, 200])

    async def handler(request):
        payload = await request.json()
        calls.append(payload)
        status = next(statuses)
        if status != 200:
            return web.json_response({"error": "test failure"}, status=status)
        return web.json_response(
            {
                "model": SERVED_MODEL,
                "answers": {key: {"type": "noul", "noul": 0.7} for key in payload["questions"]},
                "usage": {"input_tokens": 10, "output_tokens": 2, "cost": 0.01},
            }
        )

    app = web.Application()
    app.router.add_post("/decisions", handler)
    server = web.AppRunner(app)
    await server.setup()
    site = web.TCPSite(server, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    async with aiohttp.ClientSession() as session:
        client = run.Client(
            session,
            "test",
            directory / "question",
            asyncio.Semaphore(20),
            directory / "model.json",
            endpoint=f"http://127.0.0.1:{port}/decisions",
            model="local-jev",
            success_cap=1,
            no_context=True,
        )
        candidate = {
            "id": 1,
            "title": "Anchor",
            "content": "Query anchor bridge.",
            "fusion_score": 0.1,
            "full_doc": "Anchor\nQuery anchor bridge.",
            "document_id": 1,
        }

        async def no_wait(seconds):
            pass

        with patch.object(run.asyncio, "sleep", no_wait):
            scored, usage = await client.score(
                "Query", [candidate], [{**candidate, "previous_jev_score": 0.9}]
            )
        assert scored[0]["jev_score"] == 0.7 and usage["judgments"] == 1
        assert len(calls) == 3 and len(client.successes) == 1
        assert all(json.loads(p["state"])["previously_retrieved_evidence"] == [] for p in calls)
        assert [
            json.loads(p.read_text())["status"]
            for p in sorted((directory / "question").glob("requests/*/attempt-*.json"))
        ] == [499, 500, 200]
        await client.score("Query", [candidate], [])
        assert len(calls) == 3, "Successful response was not reused"
        try:
            await client.score("Changed question", [candidate], [])
        except ValueError as error:
            assert "budget exhausted" in str(error)
        else:
            raise AssertionError("Successful request cap was not enforced")
        client.success_cap = 3
        candidates = [
            {**candidate, "id": i, "content": "ordinary evidence " * 100} for i in range(340)
        ]
        batches = client.pack("Query", candidates)
        assert sum(map(len, batches)) == 340 and len(batches) <= 3
        oversized = [{**c, "content": "ordinary evidence " * 180} for c in candidates]
        try:
            client.pack("Query", oversized)
        except ValueError as error:
            assert "success cap" in str(error)
        else:
            raise AssertionError("Token packing exceeded successful request cap")
    await server.cleanup()

    corpus = [{"title": f"Title {i}", "text": f"queryword bridge evidence {i}"} for i in range(20)]
    index = run.sag2.CorpusIndex(directory / "index.sqlite", corpus, "fixture", 2200)
    candidates = [
        {**row, "jev_score": 1 - i / 100, "fusion_score": 1 / (61 + i)}
        for i, row in enumerate(index.retrieve(index.match_query("queryword"), set(), 20))
    ]
    ranked = run.final_rank(candidates, index)
    assert ranked[0]["id"] == candidates[0]["id"]
    assert {c["id"] for c in ranked[:10]} == {c["id"] for c in candidates[:10]}
    assert ranked[10:] == candidates[10:]
    index.close()


def test_paper_client_retry_cache_budget_and_ranking(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "OUT", tmp_path / "output")
    asyncio.run(verify(tmp_path))


async def serve(handler):
    app = web.Application()
    app.router.add_post("/decisions", handler)
    server = web.AppRunner(app)
    await server.setup()
    site = web.TCPSite(server, "127.0.0.1", 0)
    await site.start()
    return server, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/decisions"


USAGE = {"input_tokens": 10, "output_tokens": 2, "cost": 0.01}


def answer(payload, model=SERVED_MODEL, usage=USAGE):
    return web.json_response(
        {
            "model": model,
            "answers": {key: {"type": "noul", "noul": 0.7} for key in payload["questions"]},
            "usage": usage,
        }
    )


CANDIDATE = {
    "id": 1,
    "title": "Anchor",
    "content": "Query anchor bridge.",
    "fusion_score": 0.1,
    "full_doc": "Anchor\nQuery anchor bridge.",
    "document_id": 1,
}


def test_client_records_the_served_model_when_none_is_expected(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "OUT", tmp_path / "output")

    async def scenario():
        requested = []

        async def handler(request):
            payload = await request.json()
            requested.append(payload["model"])
            return answer(payload)

        server, endpoint = await serve(handler)
        try:
            async with aiohttp.ClientSession() as session:
                client = run.Client(
                    session,
                    "test",
                    tmp_path / "question",
                    asyncio.Semaphore(1),
                    tmp_path / "model.json",
                    endpoint=endpoint,
                    model="requested-jev",
                    success_cap=1,
                )
                scored, _ = await client.score("Query", [CANDIDATE], [])
        finally:
            await server.cleanup()
        assert requested == ["requested-jev"]
        assert scored[0]["jev_model"] == SERVED_MODEL
        assert client.actual_model == SERVED_MODEL
        assert json.loads((tmp_path / "model.json").read_text()) == {"actual_model": SERVED_MODEL}

    asyncio.run(scenario())


def test_client_rejects_a_served_model_other_than_the_expected_one(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "OUT", tmp_path / "output")

    async def scenario(expected):
        async def handler(request):
            return answer(await request.json())

        server, endpoint = await serve(handler)
        try:
            async with aiohttp.ClientSession() as session:
                client = run.Client(
                    session,
                    "test",
                    tmp_path / expected / "question",
                    asyncio.Semaphore(1),
                    tmp_path / expected / "model.json",
                    endpoint=endpoint,
                    model="requested-jev",
                    expected_model=expected,
                    success_cap=1,
                )
                return await client.score("Query", [CANDIDATE], [])
        finally:
            await server.cleanup()

    with pytest.raises(ValueError) as error:
        asyncio.run(scenario("pinned-jev"))
    assert "expected pinned-jev" in str(error.value)
    assert f"received {SERVED_MODEL}" in str(error.value)
    assert not (tmp_path / "pinned-jev" / "model.json").exists()
    scored, _ = asyncio.run(scenario(SERVED_MODEL))
    assert scored[0]["jev_score"] == 0.7


def configure(monkeypatch, tmp_path, *arguments, env_text=""):
    for name in (
        "OUT", "DATA", "CAPS", "CONCURRENCY", "ENDPOINT", "MODEL", "API_KEY", "EXPECTED_MODEL",
    ):
        monkeypatch.setattr(run, name, getattr(run, name))
    env_file = tmp_path / "test.env"
    env_file.write_text(env_text)
    run.configure(
        run.build_parser().parse_args(
            ["--env-file", str(env_file), "--output-dir", str(tmp_path / "output"), *arguments]
        )
    )


def clear_jev_environment(monkeypatch):
    # setenv 再 delenv：变量原本不存在时，monkeypatch 也会在用例结束后把 env 文件
    # 写进 os.environ 的值清掉。
    for name in ("JEV_BASE_URL", "JEV_MODEL", "JEV_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def test_configure_reads_endpoint_and_model_from_the_environment(tmp_path, monkeypatch):
    clear_jev_environment(monkeypatch)
    monkeypatch.setenv("JEV_API_KEY", "local-key")
    configure(monkeypatch, tmp_path)
    assert run.ENDPOINT == run.sag2_common.JEV_ENDPOINT
    assert run.MODEL == run.sag2_common.JEV_MODEL
    assert run.API_KEY == "local-key" and run.EXPECTED_MODEL is None

    monkeypatch.setenv("JEV_BASE_URL", "http://127.0.0.1:9/v1/systemone")
    monkeypatch.setenv("JEV_MODEL", "env-jev")
    configure(monkeypatch, tmp_path)
    assert run.ENDPOINT == "http://127.0.0.1:9/v1/systemone" and run.MODEL == "env-jev"

    configure(
        monkeypatch,
        tmp_path,
        "--jev-base-url", "http://127.0.0.1:10/decisions",
        "--jev-model", "cli-jev",
        "--expected-model", "cli-jev-build-1",
    )
    assert run.ENDPOINT == "http://127.0.0.1:10/decisions" and run.MODEL == "cli-jev"
    assert run.EXPECTED_MODEL == "cli-jev-build-1"


def test_env_file_defaults_to_sag_env_file_at_parse_time(tmp_path, monkeypatch):
    monkeypatch.setenv("SAG_ENV_FILE", str(tmp_path / "other.env"))
    assert run.build_parser().parse_args([]).env_file == tmp_path / "other.env"
    monkeypatch.delenv("SAG_ENV_FILE")
    assert run.build_parser().parse_args([]).env_file == run.ROOT / ".env"
    assert not hasattr(run, "ENV_FILE")


def test_configure_reads_the_env_file_and_requires_a_key(tmp_path, monkeypatch):
    clear_jev_environment(monkeypatch)
    with pytest.raises(ValueError, match="JEV_API_KEY"):
        configure(monkeypatch, tmp_path)
    configure(
        monkeypatch,
        tmp_path,
        env_text="JEV_BASE_URL=http://127.0.0.1:11/decisions\nJEV_MODEL=file-jev\nJEV_API_KEY=file-key\n",
    )
    assert run.ENDPOINT == "http://127.0.0.1:11/decisions"
    assert run.MODEL == "file-jev" and run.API_KEY == "file-key"


def run_variant(tmp_path, monkeypatch, usage=USAGE):
    """Run one three-question variant against a local server; return (models requested, summary)."""
    clear_jev_environment(monkeypatch)
    monkeypatch.setattr(run, "ROOT", tmp_path)

    async def scenario():
        requested = []

        async def handler(request):
            payload = await request.json()
            requested.append(payload["model"])
            return answer(payload, usage=usage)

        server, endpoint = await serve(handler)
        monkeypatch.setenv("JEV_BASE_URL", endpoint)
        monkeypatch.setenv("JEV_MODEL", "requested-jev")
        monkeypatch.setenv("JEV_API_KEY", "local-key")
        configure(monkeypatch, tmp_path, "--concurrency", "2")
        corpus = [
            {"title": f"Title {i}", "text": f"queryword bridge evidence {i}"} for i in range(20)
        ]
        index = run.sag2.CorpusIndex(tmp_path / "index.sqlite", corpus, "fixture", 2200)
        data = [
            {
                "question_index": i,
                "dataset_sample_id": f"{hops}hop__{i}",
                "question": f"queryword evidence {i}",
                "gold_docs": [f"Title {i}\nqueryword bridge evidence {i}"],
                "problem_hops": hops,
            }
            for i, hops in enumerate((2, 3, 4))
        ]
        caps = {row["dataset_sample_id"]: 1 for row in data}
        state = {"status": "running", "actual_model": None, "variants": {}}
        try:
            async with aiohttp.ClientSession() as session:
                await run.variant(
                    "lexical_final_jev",
                    "final_only",
                    index,
                    data,
                    caps,
                    session,
                    asyncio.Semaphore(2),
                    state,
                )
        finally:
            index.close()
            await server.cleanup()
        return requested, json.loads(
            (run.OUT / "lexical_final_jev" / "summary.json").read_text()
        )

    return asyncio.run(scenario())


def test_variant_sends_requests_to_jev_base_url_and_records_the_served_model(
    tmp_path, monkeypatch
):
    requested, summary = run_variant(tmp_path, monkeypatch)
    assert requested == ["requested-jev"] * 3
    status = json.loads((run.OUT / "status.json").read_text())
    assert status["actual_model"] == SERVED_MODEL
    assert "host" not in status
    assert json.loads((run.OUT / "actual-model.json").read_text()) == {
        "actual_model": SERVED_MODEL
    }
    assert summary["question_count"] == 3 and summary["successful_scoring_requests"] == 3


def question_usage(index):
    path = run.OUT / "lexical_final_jev" / "questions" / f"{index:06d}" / "result.json"
    return json.loads(path.read_text())["logical_usage"]


def test_cost_is_null_when_no_cost_field_is_named(tmp_path, monkeypatch):
    _, summary = run_variant(tmp_path, monkeypatch)
    assert question_usage(0) == {"input_tokens": 10, "output_tokens": 2, "reported_cost_usd": None}
    assert summary["logical_usage_including_reused_responses"] == {
        "input_tokens": 30,
        "output_tokens": 6,
        "reported_cost_usd": None,
    }
    assert summary["request_totals"]["reported_cost_usd"] is None
    assert summary["request_totals"]["input_tokens"] == 30


def test_cost_is_read_from_the_field_named_in_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("JEV_COST_FIELD", "fee")
    _, summary = run_variant(
        tmp_path, monkeypatch, usage={"input_tokens": 10, "output_tokens": 2, "fee": 0.25}
    )
    assert question_usage(0)["reported_cost_usd"] == 0.25
    assert summary["logical_usage_including_reused_responses"]["reported_cost_usd"] == 0.75
    assert summary["request_totals"]["reported_cost_usd"] == 0.75


def test_a_response_without_the_cost_field_is_accepted(tmp_path, monkeypatch):
    monkeypatch.setenv("JEV_COST_FIELD", "cost")
    _, summary = run_variant(
        tmp_path, monkeypatch, usage={"input_tokens": 10, "output_tokens": 2}
    )
    assert summary["successful_scoring_requests"] == 3
    assert summary["logical_usage_including_reused_responses"]["reported_cost_usd"] is None
    assert summary["request_totals"]["reported_cost_usd"] is None


def test_an_invalid_cost_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("JEV_COST_FIELD", "cost")
    with pytest.raises(ExceptionGroup) as caught:
        run_variant(
            tmp_path, monkeypatch, usage={"input_tokens": 10, "output_tokens": 2, "cost": -1}
        )
    assert "Invalid API usage cost" in str(caught.value.exceptions[0])


def test_total_cost_is_none_unless_every_cost_is_reported():
    assert run.total_cost([]) == 0
    assert run.total_cost([None, None]) is None
    assert run.total_cost([None, 0.25, 0.5]) is None
    assert run.total_cost([0, None]) is None
    assert run.total_cost([0.25, 0.5]) == 0.75
    assert run.total_cost(cost for cost in (0.25, 0)) == 0.25


def test_manifest_identity_records_the_cost_field(tmp_path, monkeypatch):
    for name in ("musique.json", "caps.json"):
        (tmp_path / name).write_text("{}")
    monkeypatch.setattr(run, "DATA", tmp_path)
    monkeypatch.setattr(run, "CAPS", tmp_path / "caps.json")

    unset = run.run_identity({}, "corpus-signature")
    monkeypatch.setenv("JEV_COST_FIELD", " cost ")
    named = run.run_identity({}, "corpus-signature")

    assert unset["jev_cost_field"] == ""
    assert named["jev_cost_field"] == "cost"
    assert {key: value for key, value in unset.items() if key != "jev_cost_field"} == {
        key: value for key, value in named.items() if key != "jev_cost_field"
    }


def test_records_reports_an_unexpected_question_file(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "DATA", tmp_path)
    sample = {
        "id": "2hop__1",
        "question": "Question?",
        "paragraphs": [{"title": "T", "paragraph_text": "P", "is_supporting": True}],
    }
    (tmp_path / "musique.json").write_text(json.dumps([sample]))
    with pytest.raises(ValueError, match="1000-question MuSiQue sample"):
        run.records()
