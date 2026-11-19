import asyncio
import json

import aiohttp
import pytest

from local_reranker import (
    ContextLengthExceeded,
    HttpReranker,
    LocalScorer,
    QWEN_PREFIX,
    QWEN_SUFFIX,
    STANDARD_INSTRUCTION,
)
from sag2 import CRITERION
from scripts import run_sag2_benchmark as benchmark


class FixtureModel:
    def __init__(self, *args):
        self.model = "jina"
        self.config = {"model": "jina", "weights_sha256": "fixed-local-model"}
        self.device = "cpu"
        self.lock = asyncio.Lock()
        self.requests = []

    def rank(self, query, documents, instruction):
        self.requests.append((query, documents, instruction))
        return {
            "model": "local/jina/test",
            "results": [
                {"index": i, "relevance_score": (i + 1) / len(documents)}
                for i in range(len(documents))
            ],
            "usage": {"input_tokens": 100, "output_tokens": 0},
        }


def test_local_scorer_keeps_context_maps_scores_and_replays(tmp_path):
    async def scenario():
        engine = FixtureModel()
        scorer = LocalScorer(engine, tmp_path)
        candidates = [{"id": 5, "title": "Full title", "content": "Full source text"}]
        evidence = [
            {"title": "Earlier", "content": "Earlier source text", "previous_jev_score": 0.8}
        ]
        first, usage = await scorer.score("Original question", candidates, evidence)
        again, reused = await scorer.score("Original question", candidates, evidence)
        assert len(engine.requests) == 1
        state = json.loads(engine.requests[0][0])
        assert state["original_question"] == "Original question"
        assert state["previously_retrieved_evidence"][0]["previous_jev_score"] == 0.8
        assert "evidence_score_note" in state
        assert engine.requests[0][1] == ["Full title\nFull source text"]
        assert first == again
        assert first[0]["jev_score"] == 1
        assert not usage["batches"][0]["reused"]
        assert reused["batches"][0]["reused"]

    asyncio.run(scenario())


@pytest.mark.parametrize("protocol,hops", [("sag2", 2), ("standard", 0)])
def test_local_benchmark_no_network_or_credentials_and_resume(
    tmp_path, monkeypatch, protocol, hops
):
    import local_reranker

    engine = FixtureModel()
    monkeypatch.setattr(local_reranker, "LocalReranker", lambda *args: engine)

    async def forbidden(*args, **kwargs):
        raise AssertionError("Local mode must not make network requests")

    monkeypatch.setattr(aiohttp.ClientSession, "_request", forbidden)
    for key in ("OPENROUTER_API_KEY", "JEV_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    corpus = [
        {"title": f"Passage {i}", "text": f"Anchor bridge necessary fact {i}."} for i in range(24)
    ]
    (tmp_path / "hotpotqa_corpus.json").write_text(json.dumps(corpus))
    (tmp_path / "hotpotqa.json").write_text(
        json.dumps(
            [
                {
                    "_id": "local-question",
                    "question": "Anchor?",
                    "supporting_facts": [["Passage 0", 0]],
                    "context": [["Passage 0", ["Anchor bridge necessary fact 0."]]],
                }
            ]
        )
    )
    parser = benchmark.build_parser()
    args = parser.parse_args(
        [
            "--mode",
            "local",
            "--model-path",
            str(tmp_path),
            "--dataset",
            "hotpotqa",
            "--dataset-dir",
            str(tmp_path),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--output-dir",
            str(tmp_path / "results"),
            "--index-workers",
            "1",
            "--env-file",
            str(tmp_path / "absent.env"),
            "--rerank-protocol",
            protocol,
            "--expansions",
            str(hops),
        ]
    )
    asyncio.run(benchmark.run(args))
    summary = json.loads((tmp_path / "results/hotpotqa/metrics.json").read_text())
    assert summary["algorithm"] == "Local SAG2"
    assert (
        summary["jev_requests"]
        == summary["model_api_requests"]
        == summary["model_api_cost_usd"]
        == 0
    )
    assert summary["actual_reranker_models"] == ["local/jina/test"]
    record = json.loads((tmp_path / "results/hotpotqa/details.jsonl").read_text())
    assert "reranker_usage" in record and "jev_usage" not in record
    if protocol == "standard":
        assert len(engine.requests) == 1
        assert engine.requests[0][0] == "Anchor?"
        assert engine.requests[0][2] == STANDARD_INSTRUCTION
        assert summary["requests"] == 1
    else:
        assert 1 <= len(engine.requests) <= 3
    count = len(engine.requests)
    args.resume, args.output_dir = tmp_path / "results", None
    asyncio.run(benchmark.run(args))
    assert len(engine.requests) == count


def test_invalid_local_score_fails(tmp_path):
    async def scenario():
        engine = FixtureModel()
        engine.rank = lambda *args: {
            "model": "broken",
            "results": [{"index": 0, "relevance_score": float("nan")}],
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }
        with pytest.raises(ValueError, match="Invalid local reranker score"):
            await LocalScorer(engine, tmp_path).score("query", [{"title": "A", "content": "B"}], [])

    asyncio.run(scenario())


def test_http_reranker_request_body_and_result_validation():
    """替换 _post 后检查请求体形状；返回的 index 不全时报错。"""

    async def scenario():
        engine = HttpReranker(
            None, "http://service/rerank", "Qwen/Qwen3-Reranker-8B", "key", 4
        )
        captured = []

        async def fake_post(url, payload):
            captured.append((url, payload))
            return {
                "model": "Qwen/Qwen3-Reranker-8B",
                "results": [
                    {"index": i, "relevance_score": 0.5} for i in range(len(payload["documents"]))
                ],
                "usage": {"prompt_tokens": 100},
            }

        engine._post = fake_post
        documents = ["Paris is the capital.", "Bananas are yellow."]
        response = await engine.rank("What is the capital?", documents, CRITERION)
        url, payload = captured[0]
        assert url == "http://service/rerank"
        assert set(payload) == {"model", "query", "documents", "top_n", "return_documents"}
        assert payload["model"] == "Qwen/Qwen3-Reranker-8B"
        assert "instruction" not in payload
        assert payload["top_n"] == len(documents)
        assert payload["return_documents"] is False
        assert payload["query"].startswith(QWEN_PREFIX)
        assert f"<Instruct>: {CRITERION}" in payload["query"]
        assert all(
            d.startswith("<Document>: ") and d.endswith(QWEN_SUFFIX) for d in payload["documents"]
        )
        # query 和每篇文档拼起来，正好等于 LocalReranker qwen 分支的整串写法。
        full = QWEN_PREFIX + f"<Instruct>: {CRITERION}\n<Query>: What is the capital?\n"
        expected = [full + f"<Document>: {d}" + QWEN_SUFFIX for d in documents]
        assert [payload["query"] + d for d in payload["documents"]] == expected
        assert response["model"] == "http/Qwen/Qwen3-Reranker-8B"
        assert response["usage"] == {"input_tokens": 100, "output_tokens": 0}

        async def incomplete_post(url, payload):
            return {
                "model": "Qwen/Qwen3-Reranker-8B",
                "results": [{"index": 0, "relevance_score": 0.5}],
                "usage": {"prompt_tokens": 50},
            }

        engine._post = incomplete_post
        with pytest.raises(ValueError, match="incomplete"):
            await engine.rank("What is the capital?", documents, CRITERION)

    asyncio.run(scenario())


class OverflowEngine:
    """证据多于 1 段就抛超长异常的假 HTTP 引擎。"""

    model = "qwen"
    backend = "http"
    config = {"model": "qwen", "backend": "http"}

    def __init__(self):
        self.lock = asyncio.Semaphore(4)
        self.calls = []

    async def rank(self, query, documents, instruction):
        self.calls.append(query)
        state = json.loads(query)
        if len(state["previously_retrieved_evidence"]) > 1:
            raise ContextLengthExceeded("maximum context length exceeded")
        return {
            "model": "http/Qwen/Qwen3-Reranker-8B",
            "results": [
                {"index": i, "relevance_score": 0.5} for i in range(len(documents))
            ],
            "usage": {"input_tokens": 100, "output_tokens": 0},
        }


def test_local_scorer_drops_trailing_evidence_on_overflow(tmp_path):
    async def scenario():
        engine = OverflowEngine()
        scorer = LocalScorer(engine, tmp_path)
        candidates = [{"id": 5, "title": "Full title", "content": "Full source text"}]
        evidence = [{"title": f"Evidence {i}", "content": f"Source {i}"} for i in range(3)]
        ranked, usage = await scorer.score("Question?", candidates, evidence)
        # 三段证据先超长、两段再超长、一段成功：引擎总共被调 3 次。
        assert len(engine.calls) == 3
        final_state = json.loads(engine.calls[-1])
        assert len(final_state["previously_retrieved_evidence"]) == 1
        assert ranked[0]["jev_score"] == 0.5
        assert usage["batches"][0]["evidence_dropped"] == 2
        markers = list(tmp_path.glob("*.overflow.json"))
        assert len(markers) == 2
        for marker in markers:
            assert marker.name.endswith(".overflow.json")

        engine.calls.clear()
        again, reused = await scorer.score("Question?", candidates, evidence)
        assert again == ranked
        # 第二次调用走缓存路径：请求已缓存或已写超长标记，不再请求引擎。
        assert engine.calls == []
        assert reused["batches"][0]["evidence_dropped"] == 2

    asyncio.run(scenario())


def test_cli_flags_reject_invalid_http_and_agentic_search(monkeypatch, capsys):
    cases = [
        (
            ["--mode", "local", "--backend", "http", "--reranker", "jina"],
            "--backend http requires --reranker qwen",
        ),
        (["--mode", "sag2", "--backend", "http"], "--backend http requires --mode local"),
        (["--mode", "sag2", "--agentic-search", "bm25"], "--agentic-search 仅支持 --mode agentic"),
    ]
    for argv, message in cases:
        monkeypatch.setattr("sys.argv", ["run_sag2_benchmark.py", *argv])
        with pytest.raises(SystemExit) as excinfo:
            benchmark.main()
        assert excinfo.value.code == 2
        assert message in capsys.readouterr().err


def test_cli_accepts_local_http_without_model_path(monkeypatch):
    async def run(args):
        return None

    monkeypatch.setattr(benchmark, "run", run)
    monkeypatch.setattr(
        "sys.argv",
        ["run_sag2_benchmark.py", "--mode", "local", "--backend", "http", "--dataset", "musique"],
    )
    benchmark.main()
