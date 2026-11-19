"""qwen-chat 判分（--scorer qwen-chat）：parse_scores 与 QwenChatScorer。

假 chat 服务跑在本地 aiohttp 上：按候选键查规则返回分数，记录每次收到的完整请求体。
"""

import asyncio
import contextlib
import json
import math
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

sag2 = __import__("sag2")
qwen_chat_scorer = __import__("qwen_chat_scorer")

MODEL = "fake-qwen"
KEY = "test-key-xyz"


def default_scores(key):
    return 0.9 if int(key.rsplit("_", 1)[1]) % 2 == 0 else 0.1


def make_candidates(n, start=0):
    return [
        {"id": i, "title": f"T{i}", "content": f"passage number {i}", "extra": f"keep{i}"}
        for i in range(start, start + n)
    ]


def candidate_keys(payload):
    """从 user message 的 CANDIDATES 段取出本轮候选键。"""
    user = payload["messages"][1]["content"]
    section = user.split("CANDIDATES:\n", 1)[1].split("\n\nScore every", 1)[0]
    return [json.loads(line)["candidate_id"] for line in section.split("\n")]


def render(payload, scores, wrap, bad):
    keys = candidate_keys(payload)
    values = {key: scores(key) for key in keys}
    if bad == "partial":
        values = dict(list(values.items())[: len(keys) // 2])
    elif bad == "nan":
        values[keys[0]] = float("nan")
    elif bad == "out_of_range":
        values[keys[0]] = 1.5
        values[keys[-1]] = -0.2
    elif bad == "string_value":
        values[keys[0]] = "0.9"
    elif bad == "bool_value":
        values[keys[0]] = True
    elif bad == "extra_keys":
        values["candidate_999"] = 0.5
        values["note"] = 0.5
    text = json.dumps(values)
    if bad == "truncated":
        # 截在第 3 个键值对中间，前两个完整
        pairs = [f'"{key}": {value}' for key, value in values.items()]
        return "{" + ", ".join(pairs[:2]) + ", " + pairs[2][: len(pairs[2]) - 2]
    if bad == "not_json":
        return "I cannot score these candidates."
    if bad == "empty":
        return ""
    if wrap == "fence":
        return f"```json\n{text}\n```"
    if wrap == "prose":
        return f"Here are the scores:\n{text}\nHope this helps."
    return text


@contextlib.asynccontextmanager
async def fake_service(
    scores=default_scores,
    *,
    wrap="plain",
    bad=None,
    status=200,
    delay=0.0,
    usage=None,
    no_usage=False,
    content_fn=None,
):
    record = {"payloads": [], "headers": []}

    async def chat(request):
        payload = await request.json()
        record["payloads"].append(payload)
        record["headers"].append(dict(request.headers))
        if delay:
            await asyncio.sleep(delay)
        if status != 200:
            return web.json_response({"error": "boom"}, status=status)
        content = content_fn(payload) if content_fn else render(payload, scores, wrap, bad)
        body = {
            "model": "served-" + MODEL,
            "choices": [
                {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ],
        }
        if bad == "no_content":
            body["choices"][0]["message"] = {"role": "assistant"}
        if not no_usage:
            body["usage"] = usage or {"prompt_tokens": 111, "completion_tokens": 22}
        return web.json_response(body)

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}/v1", record
    finally:
        await runner.cleanup()


def run_scorer(coro_factory, *, timeout=None, **service_options):
    async def scenario():
        async with fake_service(**service_options) as (base_url, record):
            kwargs = {"timeout": timeout} if timeout is not None else {}
            async with aiohttp.ClientSession(**kwargs) as session:
                return await coro_factory(session, base_url, record)

    return asyncio.run(scenario())


def make_scorer(session, base_url, **options):
    return qwen_chat_scorer.QwenChatScorer(session, base_url, MODEL, KEY, **options)


USAGE_KEYS = {"requests", "judgments", "input_tokens", "output_tokens", "provider_cost_usd", "batches"}
DETAIL_KEYS = {
    "model", "candidate_count", "parse_failures", "failed_ids", "finish_reason",
    "input_tokens", "output_tokens", "total_tokens", "seconds",
}


def test_shape_order_range():
    candidates = make_candidates(5)

    async def body(session, base_url, record):
        scored, usage = await make_scorer(session, base_url).score("q", candidates, [])
        assert [c["id"] for c in scored] == [0, 1, 2, 3, 4]
        for original, row in zip(candidates, scored):
            assert 0.0 <= row["jev_score"] <= 1.0
            assert row["jev_model"] == MODEL
            assert row["extra"] == original["extra"]
        assert set(usage) == USAGE_KEYS
        assert usage["provider_cost_usd"] is None
        assert usage["judgments"] == 5
        assert len(usage["batches"]) == 1
        assert set(usage["batches"][0]) >= DETAIL_KEYS
        assert usage["batches"][0]["candidate_count"] == 5
        assert usage["batches"][0]["model"] == "served-" + MODEL

    run_scorer(body)


def test_exact_values():
    candidates = make_candidates(4)

    async def body(session, base_url, record):
        scored, _ = await make_scorer(session, base_url).score("q", candidates, [])
        assert [c["jev_score"] for c in scored] == [0.9, 0.1, 0.9, 0.1]

    run_scorer(body)


def test_single_request_payload():
    candidates = make_candidates(200)

    async def body(session, base_url, record):
        scored, usage = await make_scorer(session, base_url).score("q", candidates, [])
        assert len(scored) == 200
        assert len(record["payloads"]) == 1
        payload = record["payloads"][0]
        assert payload["temperature"] == 0
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        assert payload["max_tokens"] == 8192 == qwen_chat_scorer.MAX_TOKENS
        assert payload["model"] == MODEL
        assert "response_format" not in payload
        assert record["headers"][0]["Authorization"] == f"Bearer {KEY}"
        assert usage["requests"] == 1

    run_scorer(body)


@pytest.mark.parametrize("wrap", ["fence", "prose"])
def test_wrapped_output_parses(wrap):
    candidates = make_candidates(4)

    async def body(session, base_url, record):
        scored, usage = await make_scorer(session, base_url).score("q", candidates, [])
        assert [c["jev_score"] for c in scored] == [0.9, 0.1, 0.9, 0.1]
        assert usage["batches"][0]["parse_failures"] == 0
        assert usage["batches"][0]["failed_ids"] == []

    run_scorer(body, wrap=wrap)


def score_with(bad, candidates):
    async def body(session, base_url, record):
        result = await make_scorer(session, base_url).score("q", candidates, [])
        return result, len(record["payloads"])

    return run_scorer(body, bad=bad)


def test_partial_missing_keys_fail():
    candidates = make_candidates(6)
    (scored, usage), requests = score_with("partial", candidates)
    detail = usage["batches"][0]
    assert [c["jev_score"] for c in scored[:3]] == [0.9, 0.1, 0.9]
    assert [c["jev_score"] for c in scored[3:]] == [0.0, 0.0, 0.0]
    assert detail["parse_failures"] == 3
    assert detail["failed_ids"] == ["candidate_3", "candidate_4", "candidate_5"]
    assert requests == 1


@pytest.mark.parametrize("bad", ["nan", "string_value", "bool_value"])
def test_invalid_value_fails_only_that_candidate(bad):
    candidates = make_candidates(4)
    (scored, usage), _ = score_with(bad, candidates)
    assert scored[0]["jev_score"] == 0.0
    assert [c["jev_score"] for c in scored[1:]] == [0.1, 0.9, 0.1]
    assert usage["batches"][0]["failed_ids"] == ["candidate_0"]


def test_out_of_range_fails():
    candidates = make_candidates(4)
    (scored, usage), _ = score_with("out_of_range", candidates)
    assert [c["jev_score"] for c in scored] == [0.0, 0.1, 0.9, 0.0]
    assert usage["batches"][0]["failed_ids"] == ["candidate_0", "candidate_3"]


def test_extra_keys_ignored():
    candidates = make_candidates(4)
    (scored, usage), _ = score_with("extra_keys", candidates)
    assert [c["jev_score"] for c in scored] == [0.9, 0.1, 0.9, 0.1]
    assert usage["batches"][0]["parse_failures"] == 0


def test_truncated_keeps_prefix():
    candidates = make_candidates(5)
    (scored, usage), requests = score_with("truncated", candidates)
    assert [c["jev_score"] for c in scored] == [0.9, 0.1, 0.0, 0.0, 0.0]
    assert usage["batches"][0]["failed_ids"] == ["candidate_2", "candidate_3", "candidate_4"]
    assert requests == 1


@pytest.mark.parametrize("bad", ["not_json", "empty", "no_content"])
def test_unparseable_response_all_zero(bad):
    candidates = make_candidates(4)
    (scored, usage), requests = score_with(bad, candidates)
    assert [c["jev_score"] for c in scored] == [0.0] * 4
    assert all(c["jev_model"] == MODEL for c in scored)
    assert usage["batches"][0]["parse_failures"] == 4
    assert usage["requests"] == 1
    assert requests == 1
    assert usage["input_tokens"] == 111


def test_usage_from_response():
    async def body(session, base_url, record):
        _, usage = await make_scorer(session, base_url).score("q", make_candidates(3), [])
        assert usage["input_tokens"] == 1234
        assert usage["output_tokens"] == 56
        detail = usage["batches"][0]
        assert (detail["input_tokens"], detail["output_tokens"]) == (1234, 56)
        assert detail["finish_reason"] == "stop"
        assert "usage_missing" not in detail

    run_scorer(body, usage={"prompt_tokens": 1234, "completion_tokens": 56})


def test_usage_missing():
    async def body(session, base_url, record):
        _, usage = await make_scorer(session, base_url).score("q", make_candidates(3), [])
        assert usage["input_tokens"] == usage["output_tokens"] == 0
        assert usage["batches"][0]["usage_missing"] is True

    run_scorer(body, no_usage=True)


def test_prompt_content():
    candidates = make_candidates(3)
    candidates[1]["heading"] = "H1"

    async def body(session, base_url, record):
        await make_scorer(session, base_url).score("q", candidates, [])
        system, user = record["payloads"][0]["messages"]
        assert system["role"] == "system" and user["role"] == "user"
        assert system["content"].startswith(sag2.CRITERION)
        assert sag2.CRITERIA["true"] in system["content"]
        assert sag2.CRITERIA["false"] in system["content"]
        for candidate in candidates:
            assert f"candidate_{candidate['id']}" in user["content"]
        assert '"heading":"H1"' in user["content"]

    run_scorer(body)


def jev_state(query, candidates, evidence, context):
    """让真实 JevClient 打分，截下它发出的 state。"""
    client = sag2.JevClient(None, "http://offline/decisions", "m", "k")
    seen = {}

    async def fake_request(payload):
        seen["state"] = payload["state"]
        return {
            "model": "m",
            "answers": {k: {"type": "noul", "noul": 0.5} for k in payload["questions"]},
            "usage": {},
        }

    client.request = fake_request
    asyncio.run(
        client.score(
            query,
            candidates,
            evidence,
            payload_style="inline",
            **({"context": context} if context else {}),
        )
    )
    return seen["state"]


def qwen_state(query, candidates, evidence, context):
    async def body(session, base_url, record):
        scorer = make_scorer(session, base_url)
        await scorer.score(query, candidates, evidence, **({"context": context} if context else {}))
        user = record["payloads"][0]["messages"][1]["content"]
        return user.split("STATE:\n", 1)[1].split("\n\nCANDIDATES:\n", 1)[0]

    return run_scorer(body)


def _evidence_rows():
    return [
        {"id": 10, "title": "E10", "content": "evidence ten"},
        {"id": 11, "title": "E11", "content": "evidence eleven", "heading": "HE"},
    ]


def _context():
    return {
        "original_question": "what is the original?",
        "search_history": ["first query"],
        "previous_decisions": [{"id": 10, "decision": "keep"}],
        "evidence": [{"id": 9, "title": "E9", "content": "nine", "heading": "H9"}, _evidence_rows()[0]],
    }


STATE_CASES = {
    "no_context": (_evidence_rows(), None),
    "empty_evidence": ([], None),
    "context_with_history": (_evidence_rows(), _context()),
    "context_without_history": (
        _evidence_rows(),
        {**_context(), "search_history": []},
    ),
    "previous_score": (
        [{**row, "previous_jev_score": 0.4} for row in _evidence_rows()],
        None,
    ),
    "previous_score_with_history": (
        [{**row, "previous_jev_score": 0.4} for row in _evidence_rows()],
        _context(),
    ),
}


@pytest.mark.parametrize("name", list(STATE_CASES))
def test_state_matches_jev_client(name):
    evidence, context = STATE_CASES[name]
    candidates = [
        {"id": 1, "title": "C1", "content": "cand one", "heading": "HC"},
        {"id": 2, "title": "C2", "content": "cand two"},
    ]
    expected = jev_state("query text", candidates, evidence, context)
    assert qwen_state("query text", candidates, evidence, context) == expected


def test_kwargs_tolerated():
    async def body(session, base_url, record):
        scored, _ = await make_scorer(session, base_url).score(
            "q",
            make_candidates(2),
            [],
            context=None,
            payload_style="stateful",
            instruction_style="natural",
            criterion="relevance",
            previous_jev_score=True,
        )
        assert len(scored) == 2

    run_scorer(body)


def test_empty_candidates():
    async def body(session, base_url, record):
        scored, usage = await make_scorer(session, base_url).score("q", [], [])
        assert scored == []
        assert usage == {
            "requests": 0, "judgments": 0, "input_tokens": 0, "output_tokens": 0,
            "provider_cost_usd": None, "batches": [],
        }
        assert record["payloads"] == []

    run_scorer(body)


def read_all_text(directory):
    return "\n".join(path.read_text(encoding="utf-8") for path in sorted(directory.rglob("*")) if path.is_file())


def test_files_written(tmp_path):
    async def body(session, base_url, record):
        scorer = make_scorer(session, base_url).for_question(tmp_path / "q")
        await scorer.score("q1", make_candidates(3), [])
        await scorer.score("q2", make_candidates(2), [])
        return record

    record = run_scorer(body)
    directory = tmp_path / "q"
    assert sorted(path.name for path in directory.iterdir()) == [
        "round_00.request.json", "round_00.response.json",
        "round_01.request.json", "round_01.response.json",
    ]
    for n in (0, 1):
        request = json.loads((directory / f"round_{n:02d}.request.json").read_text())
        assert request == record["payloads"][n]
        response = json.loads((directory / f"round_{n:02d}.response.json").read_text())
        assert set(response) == {"status", "seconds", "body"}
        assert response["status"] == 200
        assert response["body"]["choices"][0]["message"]["content"]
    assert KEY not in read_all_text(directory)


def test_error_response_written_before_raise(tmp_path):
    async def body(session, base_url, record):
        scorer = make_scorer(session, base_url).for_question(tmp_path / "q")
        with pytest.raises(RuntimeError):
            await scorer.score("q", make_candidates(2), [])

    run_scorer(body, status=500)
    response = json.loads((tmp_path / "q" / "round_00.response.json").read_text())
    assert response["status"] == 500
    assert response["body"] == {"error": "boom"}


def test_no_directory_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    async def body(session, base_url, record):
        await make_scorer(session, base_url).score("q", make_candidates(2), [])

    run_scorer(body)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("status", [500, 400])
def test_http_error_raises(status):
    async def body(session, base_url, record):
        with pytest.raises(RuntimeError) as info:
            await make_scorer(session, base_url).score("q", make_candidates(2), [])
        assert str(status) in str(info.value)
        assert KEY not in str(info.value)
        assert len(record["payloads"]) == 1

    run_scorer(body, status=status)


def test_timeout_propagates():
    async def body(session, base_url, record):
        with pytest.raises(asyncio.TimeoutError):
            await make_scorer(session, base_url).score("q", make_candidates(2), [])

    run_scorer(body, timeout=aiohttp.ClientTimeout(total=0.2), delay=1.0)


def test_concurrent_questions_isolated(tmp_path):
    sizes = [2, 3, 5, 7]

    async def body(session, base_url, record):
        shared = make_scorer(session, base_url)
        results = await asyncio.gather(
            *(
                shared.for_question(tmp_path / str(i)).score(f"q{i}", make_candidates(n), [])
                for i, n in enumerate(sizes)
            )
        )
        for (scored, usage), n in zip(results, sizes):
            assert len(scored) == n
            assert usage["judgments"] == usage["batches"][0]["candidate_count"] == n
            assert usage["requests"] == 1
        assert len(record["payloads"]) == len(sizes)

    run_scorer(body, delay=0.05)
    for i, n in enumerate(sizes):
        request = json.loads((tmp_path / str(i) / "round_00.request.json").read_text())
        assert len(candidate_keys(request)) == n


E2E_CORPUS = [
    {"title": "Anchor", "text": "alpha alpha alpha story with Bob Smith."},
    {"title": "Bridge", "text": "alpha beta story where Bob Smith visited Carol Jones."},
    {"title": "Side", "text": "beta beta beta story about Carol Jones."},
    {"title": "Noise", "text": "unrelated words only here."},
]


@pytest.mark.parametrize("max_hops", [0, 2])
def test_search_sag2_end_to_end(tmp_path, max_hops):
    async def body(session, base_url, record):
        index = sag2.CorpusIndex(tmp_path / "e2e.sqlite", E2E_CORPUS, "fixture", chunk_chars=10000)
        try:
            scorer = make_scorer(session, base_url)
            result = await sag2.search_sag2(
                index, scorer, "alpha story",
                candidate_k=10, seed_k=4, max_hops=max_hops, expansion_term_limit=4,
            )
            return result, len(record["payloads"])
        finally:
            index.close()

    result, requests = run_scorer(body)
    stages = [entry["stage"] for entry in result["trace"]]
    rounds = stages.count("jev")
    assert rounds >= 1
    usage = result["jev_usage"]
    assert usage["requests"] == rounds == requests
    assert usage["provider_cost_usd"] is None
    assert len(usage["batches"]) == rounds
    assert all("hop" in batch and batch["model"] for batch in usage["batches"])
    assert all(row["jev_model"] == MODEL for row in result["candidates"])
    scores = [row["jev_score"] for row in result["candidates"]]
    assert scores == sorted(scores, reverse=True)


def test_parse_scores_fence():
    scores, failed = qwen_chat_scorer.parse_scores(
        '```json\n{"candidate_1": 0.5, "candidate_2": 1}\n```', ["candidate_1", "candidate_2"]
    )
    assert scores == {"candidate_1": 0.5, "candidate_2": 1.0}
    assert failed == []


def test_parse_scores_surrounding_prose_and_nesting():
    text = 'Sure! {"candidate_1": 0.5, "meta": {"a": {"b": 1}}} Done {not json}'
    scores, failed = qwen_chat_scorer.parse_scores(text, ["candidate_1", "candidate_2"])
    assert scores == {"candidate_1": 0.5}
    assert failed == ["candidate_2"]


def test_parse_scores_empty():
    assert qwen_chat_scorer.parse_scores("", ["candidate_1"]) == ({}, ["candidate_1"])
    assert qwen_chat_scorer.parse_scores("no json here", ["a", "b"]) == ({}, ["a", "b"])


def test_parse_scores_value_validation():
    text = '{"a": "0.9", "b": true, "c": NaN, "d": 2, "e": -1, "f": 0, "g": 1}'
    scores, failed = qwen_chat_scorer.parse_scores(text, list("abcdefg"))
    assert scores == {"f": 0.0, "g": 1.0}
    assert failed == list("abcde")
    assert all(not math.isnan(v) for v in scores.values())


def test_parse_scores_truncated_regex_fallback():
    text = '{"candidate_1": 0.25, "candidate_2": 0.75, "candidate_3": 0.'
    scores, failed = qwen_chat_scorer.parse_scores(text, ["candidate_1", "candidate_2", "candidate_3"])
    assert scores == {"candidate_1": 0.25, "candidate_2": 0.75}
    assert failed == ["candidate_3"]


def rank_keys(payload):
    """rank 模式下 user message 的 CANDIDATES 段以 "Rank every" 收尾。"""
    user = payload["messages"][1]["content"]
    section = user.split("CANDIDATES:\n", 1)[1].split("\n\nRank all ", 1)[0]
    return [json.loads(line)["candidate_id"] for line in section.split("\n")]


def served_order(payload):
    """假服务的排序：偶数 id 在前，其余在后，各自按 id 升序。"""
    keys = rank_keys(payload)
    return sorted(keys, key=lambda k: (int(k.rsplit("_", 1)[1]) % 2, int(k.rsplit("_", 1)[1])))


def rank_content(payload):
    return json.dumps(served_order(payload))


KEYS3 = ["candidate_1", "candidate_2", "candidate_3"]


def test_parse_ranking_clean_array():
    scores, failed = qwen_chat_scorer.parse_ranking(
        '["candidate_2", "candidate_3", "candidate_1"]', KEYS3
    )
    assert scores == {"candidate_2": 1.0, "candidate_3": 2 / 3, "candidate_1": 1 / 3}
    assert failed == []


def test_parse_ranking_fence_and_prose():
    expected = {"candidate_3": 1.0, "candidate_1": 2 / 3, "candidate_2": 1 / 3}
    array = '["candidate_3", "candidate_1", "candidate_2"]'
    assert qwen_chat_scorer.parse_ranking(f"```json\n{array}\n```", KEYS3) == (expected, [])
    assert qwen_chat_scorer.parse_ranking(f"Ranking:\n{array}\nDone.", KEYS3) == (expected, [])


def test_parse_ranking_truncated_regex_fallback():
    scores, failed = qwen_chat_scorer.parse_ranking(
        '["candidate_1", "candidate_2", "candid', KEYS3
    )
    assert scores == {"candidate_1": 1.0, "candidate_2": 0.5}
    assert failed == ["candidate_3"]


def test_parse_ranking_duplicates_and_unknown():
    scores, failed = qwen_chat_scorer.parse_ranking(
        '["candidate_2", "candidate_9", "candidate_2", "candidate_1", "x"]', KEYS3
    )
    assert scores == {"candidate_2": 1.0, "candidate_1": 0.5}
    assert failed == ["candidate_3"]


def test_parse_ranking_missing_keys_fail():
    scores, failed = qwen_chat_scorer.parse_ranking('["candidate_3"]', KEYS3)
    assert scores == {"candidate_3": 1.0}
    assert failed == ["candidate_1", "candidate_2"]
    assert "candidate_1" not in scores


def test_parse_ranking_empty_and_garbage():
    for text in ("", None, "no ranking here"):
        assert qwen_chat_scorer.parse_ranking(text, KEYS3) == ({}, KEYS3)


def test_parse_ranking_single_quotes():
    scores, failed = qwen_chat_scorer.parse_ranking("['candidate_3', 'candidate_1']", KEYS3)
    assert scores == {"candidate_3": 1.0, "candidate_1": 0.5}
    assert failed == ["candidate_2"]


def test_parse_ranking_wrapper_dict():
    text = '{"note": "x", "ranking": ["candidate_2", "candidate_1", "candidate_3"]}'
    scores, failed = qwen_chat_scorer.parse_ranking(text, KEYS3)
    assert scores == {"candidate_2": 1.0, "candidate_1": 2 / 3, "candidate_3": 1 / 3}
    assert failed == []


def test_parse_ranking_dict_without_list_all_fail():
    text = '{"candidate_1": 0.1, "candidate_2": 0.9}'
    scores, failed = qwen_chat_scorer.parse_ranking(text, KEYS3)
    assert scores == {}
    assert failed == KEYS3


def test_parse_ranking_prose_bracket_number_before_array():
    keys = [f"candidate_{i}" for i in range(1, 6)]
    text = (
        'Candidate [1] looks weak. '
        '["candidate_3", "candidate_2", "candidate_1", "candidate_4", "candidate_5"]'
    )
    scores, failed = qwen_chat_scorer.parse_ranking(text, keys)
    assert scores == {
        "candidate_3": 1.0,
        "candidate_2": 0.8,
        "candidate_1": 0.6,
        "candidate_4": 0.4,
        "candidate_5": 0.2,
    }
    assert failed == []


def test_parse_ranking_bracket_number_before_single_quoted_array():
    text = "See [1]. ['candidate_2', 'candidate_3', 'candidate_1']"
    scores, failed = qwen_chat_scorer.parse_ranking(text, KEYS3)
    assert scores == {"candidate_2": 1.0, "candidate_3": 2 / 3, "candidate_1": 1 / 3}
    assert failed == []


def test_parse_ranking_prose_quote_before_single_quoted_array():
    text = "I think 'candidate_5' is best. Final: ['candidate_2', 'candidate_5']"
    scores, failed = qwen_chat_scorer.parse_ranking(text, ["candidate_2", "candidate_5"])
    assert scores == {"candidate_2": 1.0, "candidate_5": 0.5}
    assert failed == []


def test_parse_ranking_dict_without_list_plus_array():
    text = '{"note": "recheck"} ["candidate_1", "candidate_2"]'
    scores, failed = qwen_chat_scorer.parse_ranking(text, ["candidate_1", "candidate_2"])
    assert scores == {"candidate_1": 1.0, "candidate_2": 0.5}
    assert failed == []


def test_parse_ranking_multiple_fences():
    text = (
        "```json\nReasoning: [1] is weak\n```\n"
        'Final:\n```json\n["candidate_4", "candidate_3"]\n```'
    )
    scores, failed = qwen_chat_scorer.parse_ranking(text, ["candidate_3", "candidate_4"])
    assert scores == {"candidate_4": 1.0, "candidate_3": 0.5}
    assert failed == []


def test_parse_ranking_falsy_candidate_id():
    scores, failed = qwen_chat_scorer.parse_ranking(
        '[{"candidate_id": 0, "id": 1}]', ["candidate_0", "candidate_1"]
    )
    assert scores == {"candidate_0": 1.0}
    assert failed == ["candidate_1"]


def test_parse_ranking_object_items():
    text = '[{"candidate_id": "candidate_3"}, {"id": "candidate_1"}, {"other": 1}]'
    scores, failed = qwen_chat_scorer.parse_ranking(text, KEYS3)
    assert scores == {"candidate_3": 1.0, "candidate_1": 0.5}
    assert failed == ["candidate_2"]


@pytest.mark.parametrize("text", ['["2", "1"]', "[2, 1]"])
def test_parse_ranking_bare_ids(text):
    scores, failed = qwen_chat_scorer.parse_ranking(text, KEYS3)
    assert scores == {"candidate_2": 1.0, "candidate_1": 0.5}
    assert failed == ["candidate_3"]


def test_parse_ranking_bool_items_ignored():
    scores, failed = qwen_chat_scorer.parse_ranking("[true, 1]", KEYS3)
    assert scores == {"candidate_1": 1.0}


def test_parse_ranking_unrelated_list_before_array():
    text = 'Here is the [note] ranking: ["candidate_2", "candidate_3"] done'
    scores, failed = qwen_chat_scorer.parse_ranking(text, KEYS3)
    assert scores == {"candidate_2": 1.0, "candidate_3": 0.5}
    assert failed == ["candidate_1"]


def test_parse_ranking_list_without_known_ids_falls_back():
    text = '["foo", "bar"] then candidate order: "candidate_3", "candidate_1"'
    scores, failed = qwen_chat_scorer.parse_ranking(text, KEYS3)
    assert scores == {"candidate_3": 1.0, "candidate_1": 0.5}


def test_parse_ranking_scores_strictly_decreasing_positive():
    keys = [f"candidate_{i}" for i in range(20)]
    scores, failed = qwen_chat_scorer.parse_ranking(json.dumps(list(reversed(keys))), keys)
    values = list(scores.values())
    assert failed == []
    assert values == sorted(set(values), reverse=True)
    assert all(v > 0 for v in values)
    assert values[0] == 1.0


def test_mode_validation_and_for_question():
    async def body(session, base_url, record):
        with pytest.raises(ValueError):
            make_scorer(session, base_url, mode="bogus")
        assert make_scorer(session, base_url).mode == "score"
        rank = make_scorer(session, base_url, mode="rank")
        assert rank.for_question(Path("somewhere")).mode == "rank"

    run_scorer(body)


def test_rank_mode_score_end_to_end():
    candidates = make_candidates(5)
    evidence = _evidence_rows()

    async def body(session, base_url, record):
        await make_scorer(session, base_url).score("q", candidates, evidence)
        scored, usage = await make_scorer(session, base_url, mode="rank").score(
            "q", candidates, evidence
        )
        return scored, usage, record["payloads"]

    scored, usage, payloads = run_scorer(body, content_fn=lambda p: (
        rank_content(p) if "Rank all " in p["messages"][1]["content"]
        else render(p, default_scores, "plain", None)
    ))
    score_payload, rank_payload = payloads
    system, user = rank_payload["messages"]
    assert system["content"] == qwen_chat_scorer.RANK_SYSTEM_PROMPT
    assert user["content"].endswith(qwen_chat_scorer.RANK_INSTRUCTION.format(count=5))
    assert "Rank all 5 candidates" in user["content"]
    assert "after the others" in system["content"]

    def state_of(payload):
        return payload["messages"][1]["content"].split("STATE:\n", 1)[1].split("\n\nCANDIDATES:\n", 1)[0]

    assert state_of(rank_payload) == state_of(score_payload)
    assert "response_format" not in rank_payload
    for field in ("temperature", "max_tokens", "chat_template_kwargs", "model"):
        assert rank_payload[field] == score_payload[field]
    # 服务端顺序：0, 2, 4, 1, 3
    assert [c["jev_score"] for c in scored] == [1.0, 0.4, 0.8, 0.2, 0.6]
    assert usage["batches"][0]["parse_failures"] == 0


def test_rank_mode_partial_listing():
    candidates = make_candidates(4)

    async def body(session, base_url, record):
        return await make_scorer(session, base_url, mode="rank").score("q", candidates, [])

    scored, usage = run_scorer(
        body, content_fn=lambda p: json.dumps(["candidate_2", "candidate_0"])
    )
    assert [c["jev_score"] for c in scored] == [0.5, 0.0, 1.0, 0.0]
    detail = usage["batches"][0]
    assert detail["parse_failures"] == 2
    assert detail["failed_ids"] == ["candidate_1", "candidate_3"]


@pytest.mark.parametrize("max_hops", [2])
def test_search_sag2_end_to_end_rank(tmp_path, max_hops):
    async def body(session, base_url, record):
        index = sag2.CorpusIndex(tmp_path / "rank.sqlite", E2E_CORPUS, "fixture", chunk_chars=10000)
        try:
            scorer = make_scorer(session, base_url, mode="rank")
            result = await sag2.search_sag2(
                index, scorer, "alpha story",
                candidate_k=10, seed_k=4, max_hops=max_hops, expansion_term_limit=4,
            )
            return result, len(record["payloads"])
        finally:
            index.close()

    result, requests = run_scorer(body, content_fn=rank_content)
    rounds = [entry["stage"] for entry in result["trace"]].count("jev")
    assert rounds >= 1
    assert result["jev_usage"]["requests"] == rounds == requests
    scores = [row["jev_score"] for row in result["candidates"]]
    assert scores == sorted(scores, reverse=True)
    assert all(row["jev_model"] == MODEL for row in result["candidates"])


def test_parse_ranking_deep_nesting_no_crash():
    keys = ["candidate_1", "candidate_2"]
    for text in ("[" * 3000, '["candidate_1",' * 2000):
        scores, failed = qwen_chat_scorer.parse_ranking(text, keys)
        assert set(scores) | set(failed) == set(keys)
        assert not set(scores) & set(failed)


def test_parse_ranking_truncated_dict_array_recovers_regex():
    text = '[{"candidate_id":"candidate_3"},{"candidate_id":"candidate_1"},{"cand'
    scores, failed = qwen_chat_scorer.parse_ranking(text, KEYS3)
    assert scores == {"candidate_3": 1.0, "candidate_1": 0.5}
    assert failed == ["candidate_2"]


def test_parse_ranking_tie_prefers_later_array():
    text = 'Order [1, 2] is wrong; answer: ["candidate_2", "candidate_1"]'
    scores, failed = qwen_chat_scorer.parse_ranking(text, ["candidate_1", "candidate_2"])
    assert scores == {"candidate_2": 1.0, "candidate_1": 0.5}
    assert failed == []
