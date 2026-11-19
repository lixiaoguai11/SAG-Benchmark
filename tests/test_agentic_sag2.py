import asyncio
from collections import Counter
import json

import aiohttp
from aiohttp import web
import pytest

from agentic_sag2 import SAG2Tool, agent_prompt, relation_state
from model_api import RequestJournal
from scripts import run_sag2_benchmark as benchmark

api_selected = "chat"


@pytest.mark.parametrize("api", ["responses", "chat"])
def test_native_tools_keep_question_history_reasoning_and_resume(tmp_path, monkeypatch, api):
    """Real HTTP and real SAG2, with provider responses fixed at the API boundary."""

    async def scenario():
        calls = Counter()
        payloads, jev_states = [], []
        question = "Anchor?"
        corpus = [
            {"title": f"Passage {i}", "text": f"Anchor bridge evidence {i}."} for i in range(24)
        ]
        (tmp_path / "hotpotqa_corpus.json").write_text(json.dumps(corpus))
        sample = {
            "_id": "question-1",
            "question": question,
            "supporting_facts": [["Passage 0", 0]],
            "context": [["Passage 0", ["Anchor bridge evidence 0."]]],
        }
        (tmp_path / "hotpotqa.json").write_text(json.dumps([sample]))

        async def jev(request):
            calls["jev"] += 1
            payload = await request.json()
            assert request.headers["Authorization"] == "Bearer secret-jev"
            jev_states.append(json.loads(payload["state"]))
            return web.json_response(
                {
                    "model": "test-jev",
                    "answers": {key: {"type": "noul", "noul": 0.7} for key in payload["questions"]},
                    "usage": {"input_tokens": 100, "output_tokens": 20, "cost": 0.001},
                }
            )

        async def llm(request):
            calls["llm"] += 1
            p = await request.json()
            payloads.append(p)
            assert request.headers["Authorization"] == "Bearer secret-llm"
            assert p["model"] == "configured-model"
            history = p["input"] if api == "responses" else p["messages"]
            assert history[1] == {"role": "user", "content": question}
            outputs = [
                json.loads(m["output"] if api == "responses" else m["content"])
                for m in history
                if m.get("type") == "function_call_output" or m.get("role") == "tool"
            ]
            if len(outputs) < 2:
                args = {
                    "query": question if not outputs else "Bridge",
                    "confirmed_relations": [],
                    "unresolved_relations": ["Find the bridge evidence"],
                }
                if outputs:
                    assert len(outputs[0]["passages"]) == 20
                    assert "score" not in outputs[0]["passages"][0]
                    args["confirmed_relations"] = [
                        {
                            "subject": "Anchor",
                            "relation": "has evidence",
                            "object": "bridge",
                            "evidence_ids": [outputs[0]["passages"][0]["id"]],
                        }
                    ]
                call = {
                    "type": "function_call",
                    "name": "sag2_search",
                    "arguments": json.dumps(args),
                    "call_id": f"call-{len(outputs)}",
                }
                if api == "responses":
                    output = [
                        {
                            "type": "reasoning",
                            "id": f"reason-{len(outputs)}",
                            "summary": [],
                            "encrypted_content": "retained",
                        },
                        call,
                    ]
                else:
                    message = {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "retained",
                        "tool_calls": [
                            {
                                "id": call["call_id"],
                                "type": "function",
                                "function": {"name": call["name"], "arguments": call["arguments"]},
                            }
                        ],
                    }
            else:
                assert outputs[1]["confirmed_relations"]
                ids = list(dict.fromkeys(p["id"] for out in outputs for p in out["passages"]))[:10]
                final = json.dumps(
                    {"ranked_ids": ids, "confirmed_relations": [], "unresolved_relations": [], "answer": ""}
                )
                if api == "responses":
                    assert any(item.get("encrypted_content") == "retained" for item in history)
                    output = [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": final}],
                        }
                    ]
                else:
                    assert any(item.get("reasoning_content") == "retained" for item in history)
                    message = {"role": "assistant", "content": final}
            if api == "responses":
                return web.json_response(
                    {
                        "id": "response",
                        "status": "completed",
                        "model": "configured-model",
                        "output": output,
                        "usage": {
                            "input_tokens": 50,
                            "output_tokens": 10,
                            "output_tokens_details": {"reasoning_tokens": 3},
                        },
                    }
                )
            return web.json_response(
                {
                    "model": "configured-model",
                    "choices": [
                        {
                            "message": message,
                            "finish_reason": "tool_calls" if len(outputs) < 2 else "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 10,
                        "completion_tokens_details": {"reasoning_tokens": 3},
                    },
                }
            )

        app = web.Application()
        app.router.add_post("/decisions", jev)
        app.router.add_post("/v1/responses", llm)
        app.router.add_post("/v1/chat/completions", llm)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        monkeypatch.setenv("LLM_API_KEY", "secret-llm")
        monkeypatch.setenv("OPENROUTER_API_KEY", "secret-jev")
        args = benchmark.build_parser().parse_args(
            [
                "--mode",
                "agentic",
                "--dataset",
                "hotpotqa",
                "--dataset-dir",
                str(tmp_path),
                "--output-dir",
                str(tmp_path / "output"),
                "--cache-dir",
                str(tmp_path / "cache"),
                "--index-workers",
                "1",
                "--concurrency",
                "1",
                "--llm-api",
                api,
                "--llm-model",
                "configured-model",
                "--llm-base-url",
                f"http://127.0.0.1:{port}/v1",
                "--jev-base-url",
                f"http://127.0.0.1:{port}/decisions",
                "--max-hops",
                "0",
            ]
        )
        try:
            await benchmark.run(args)
            assert calls == {"jev": 2, "llm": 3}
            assert all(state["original_question"] == question for state in jev_states)
            assert jev_states[1]["current_search_query"] == "Bridge"
            assert jev_states[1]["retrieval_history"][0]["query"] == question
            summary = json.loads((tmp_path / "output/hotpotqa/metrics.json").read_text())
            assert summary["search_calls"] == 2
            assert summary["llm_usage"]["input_tokens"] == 150
            assert summary["llm_usage"]["reasoning_output_tokens"] == 9
            assert summary["llm_provider_cost_usd"] is None
            config = (tmp_path / "output/hotpotqa/config.json").read_text()
            assert "secret-" not in config
            args.resume, args.output_dir = args.output_dir, None
            await benchmark.run(args)
            assert calls == {"jev": 2, "llm": 3}
            # Replay at the request boundary also avoids a new billable call.
            async with aiohttp.ClientSession() as session:
                journal = RequestJournal(session, tmp_path / "output/hotpotqa/requests/0")
                await journal.post(
                    "llm",
                    f"http://127.0.0.1:{port}/v1/"
                    + ("responses" if api == "responses" else "chat/completions"),
                    "secret-llm",
                    payloads[0],
                )
                assert journal.summary("llm")["reused_requests"] == 1
            assert calls["llm"] == 3
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_agentic_bm25_search_never_calls_sag2_or_jev(tmp_path, monkeypatch):
    """bm25 模式：search_sag2 一被调用就让测试失败；JEV 一次都不被调用。"""

    async def scenario():
        calls = Counter()
        question = "Anchor?"

        async def forbidden(*args, **kwargs):
            raise AssertionError("bm25 mode must not run full SAG2 search")

        monkeypatch.setattr("agentic_sag2.search_sag2", forbidden)
        for key in ("OPENROUTER_API_KEY", "JEV_API_KEY"):
            monkeypatch.delenv(key, raising=False)

        corpus = [
            {"title": f"Passage {i}", "text": f"Anchor bridge evidence {i}."} for i in range(24)
        ]
        (tmp_path / "hotpotqa_corpus.json").write_text(json.dumps(corpus))
        sample = {
            "_id": "question-1",
            "question": question,
            "supporting_facts": [["Passage 0", 0]],
            "context": [["Passage 0", ["Anchor bridge evidence 0."]]],
        }
        (tmp_path / "hotpotqa.json").write_text(json.dumps([sample]))

        async def jev(request):
            calls["jev"] += 1
            return web.json_response({"model": "test-jev", "answers": {}})

        async def llm(request):
            calls["llm"] += 1
            p = await request.json()
            history = p["input"] if api_selected == "responses" else p["messages"]
            outputs = [
                json.loads(m["output"] if api_selected == "responses" else m["content"])
                for m in history
                if m.get("type") == "function_call_output" or m.get("role") == "tool"
            ]
            if not outputs:
                args = {
                    "query": question,
                    "confirmed_relations": [],
                    "unresolved_relations": ["Find the bridge evidence"],
                }
                call = {
                    "type": "function_call",
                    "name": "sag2_search",
                    "arguments": json.dumps(args),
                    "call_id": "call-0",
                }
                if api_selected == "responses":
                    output = [call]
                else:
                    message = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": call["call_id"],
                                "type": "function",
                                "function": {
                                    "name": call["name"],
                                    "arguments": call["arguments"],
                                },
                            }
                        ],
                    }
            else:
                assert len(outputs[0]["passages"]) == 20
                assert "score" not in outputs[0]["passages"][0]
                ids = [p["id"] for p in outputs[0]["passages"]][:10]
                final = json.dumps(
                    {"ranked_ids": ids, "confirmed_relations": [], "unresolved_relations": [], "answer": ""}
                )
                if api_selected == "responses":
                    output = [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": final}],
                        }
                    ]
                else:
                    message = {"role": "assistant", "content": final}
            if api_selected == "responses":
                return web.json_response(
                    {
                        "id": "response",
                        "status": "completed",
                        "model": "configured-model",
                        "output": output,
                        "usage": {"input_tokens": 50, "output_tokens": 10},
                    }
                )
            return web.json_response(
                {
                    "model": "configured-model",
                    "choices": [
                        {
                            "message": message,
                            "finish_reason": "tool_calls" if not outputs else "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                }
            )

        app = web.Application()
        app.router.add_post("/decisions", jev)
        app.router.add_post("/v1/responses", llm)
        app.router.add_post("/v1/chat/completions", llm)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        monkeypatch.setenv("LLM_API_KEY", "secret-llm")
        args = benchmark.build_parser().parse_args(
            [
                "--mode",
                "agentic",
                "--agentic-search",
                "bm25",
                "--dataset",
                "hotpotqa",
                "--dataset-dir",
                str(tmp_path),
                "--output-dir",
                str(tmp_path / "output"),
                "--cache-dir",
                str(tmp_path / "cache"),
                "--index-workers",
                "1",
                "--concurrency",
                "1",
                "--llm-api",
                "chat",
                "--llm-model",
                "configured-model",
                "--llm-base-url",
                f"http://127.0.0.1:{port}/v1",
                "--jev-base-url",
                f"http://127.0.0.1:{port}/decisions",
                "--max-hops",
                "0",
            ]
        )
        try:
            await benchmark.run(args)
            assert calls["jev"] == 0
            assert calls["llm"] == 2
            summary = json.loads((tmp_path / "output/hotpotqa/metrics.json").read_text())
            assert summary["search_calls"] == 1
            config = json.loads((tmp_path / "output/hotpotqa/config.json").read_text())
            assert config["agentic_search"] == "bm25"
            record = json.loads((tmp_path / "output/hotpotqa/details.jsonl").read_text())
            assert record["jev_usage"]["requests"] == 0
            assert record["jev_usage"]["input_tokens"] == 0
            first_call = record["trace"][0]
            assert first_call["algorithm"] == "BM25"
            assert first_call["trace"][0]["stage"] == "bm25"
            assert len(first_call["returned"]) == 20
            # 候选全部来自 BM25 名次：返回前 20 条，其余候选在 baseline 里。
            assert [p["id"] for p in first_call["returned"]] == [
                p["id"] for p in first_call["baseline"][:20]
            ]
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_chat_tag_calls_parse_and_roundtrip(tmp_path, monkeypatch):
    """chat 接口返回 Qwen 标签式工具调用：无 response_format，标签原文回传，call_id 合成。"""

    async def scenario():
        calls = Counter()
        question = "Anchor?"
        open_w = "<" + "tool_call" + ">"
        close_w = "</" + "tool_call" + ">"

        corpus = [
            {"title": f"Passage {i}", "text": f"Anchor bridge evidence {i}."} for i in range(24)
        ]
        (tmp_path / "hotpotqa_corpus.json").write_text(json.dumps(corpus))
        sample = {
            "_id": "question-1",
            "question": question,
            "supporting_facts": [["Passage 0", 0]],
            "context": [["Passage 0", ["Anchor bridge evidence 0."]]],
        }
        (tmp_path / "hotpotqa.json").write_text(json.dumps([sample]))

        tag_content = "\n".join(
            [
                open_w,
                "<function=sag2_search>",
                "<parameter=query>",
                question,
                "</parameter>",
                "<parameter=confirmed_relations>",
                "[]",
                "</parameter>",
                "<parameter=unresolved_relations>",
                '["find the anchor"]',
                "</parameter>",
                "</function>",
                close_w,
            ]
        )

        async def llm(request):
            calls["llm"] += 1
            p = await request.json()
            assert "response_format" not in p
            history = p["messages"]
            outputs = [json.loads(m["content"]) for m in history if m.get("role") == "tool"]
            if not outputs:
                message = {"role": "assistant", "content": tag_content}
                finish_reason = "stop"
            else:
                assert history[2] == {"role": "assistant", "content": tag_content}
                tool_messages = [m for m in history if m.get("role") == "tool"]
                assert tool_messages[0]["tool_call_id"].startswith("tag-call-")
                ids = [p["id"] for p in outputs[0]["passages"]][:10]
                final = json.dumps(
                    {"ranked_ids": ids, "confirmed_relations": [], "unresolved_relations": [], "answer": ""}
                )
                message = {
                    "role": "assistant",
                    "content": "Based on the search results, I will output {ranked_ids} "
                    "and the required JSON now.\n\n" + final,
                }
                finish_reason = "stop"
            return web.json_response(
                {
                    "model": "configured-model",
                    "choices": [{"message": message, "finish_reason": finish_reason}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", llm)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        monkeypatch.setenv("LLM_API_KEY", "secret-llm")
        args = benchmark.build_parser().parse_args(
            [
                "--mode",
                "agentic",
                "--agentic-search",
                "bm25",
                "--dataset",
                "hotpotqa",
                "--dataset-dir",
                str(tmp_path),
                "--output-dir",
                str(tmp_path / "output"),
                "--cache-dir",
                str(tmp_path / "cache"),
                "--index-workers",
                "1",
                "--concurrency",
                "1",
                "--llm-api",
                "chat",
                "--llm-model",
                "configured-model",
                "--llm-base-url",
                f"http://127.0.0.1:{port}/v1",
                "--max-hops",
                "0",
            ]
        )
        try:
            await benchmark.run(args)
            assert calls["llm"] == 2
            summary = json.loads((tmp_path / "output/hotpotqa/metrics.json").read_text())
            assert summary["search_calls"] == 1
            record = json.loads((tmp_path / "output/hotpotqa/details.jsonl").read_text())
            assert record["search_calls"] == 1
            assert record["trace"][0]["query"] == question
            assert len(record["trace"][0]["returned"]) == 20
            conversation = json.loads(
                (tmp_path / "output/hotpotqa/requests/0/conversation.json").read_text()
            )
            assert conversation["messages"][2] == {"role": "assistant", "content": tag_content}
            assert conversation["messages"][3]["role"] == "tool"
            assert conversation["messages"][3]["tool_call_id"].startswith("tag-call-")
            assert conversation["tool_trace"][0]["call"]["call_id"].startswith("tag-call-")
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_invalid_final_answer_gets_correction_turn(tmp_path, monkeypatch):
    """最终答案含未检索到的 ID：追加一条用户纠正消息后重答，不中断整题。"""

    async def scenario():
        calls = Counter()
        question = "Anchor?"
        open_w = "<" + "tool_call" + ">"
        close_w = "</" + "tool_call" + ">"

        corpus = [
            {"title": f"Passage {i}", "text": f"Anchor bridge evidence {i}."} for i in range(24)
        ]
        (tmp_path / "hotpotqa_corpus.json").write_text(json.dumps(corpus))
        sample = {
            "_id": "question-1",
            "question": question,
            "supporting_facts": [["Passage 0", 0]],
            "context": [["Passage 0", ["Anchor bridge evidence 0."]]],
        }
        (tmp_path / "hotpotqa.json").write_text(json.dumps([sample]))

        tag_content = "\n".join(
            [
                open_w,
                "<function=sag2_search>",
                "<parameter=query>",
                question,
                "</parameter>",
                "<parameter=confirmed_relations>",
                "[]",
                "</parameter>",
                "<parameter=unresolved_relations>",
                '["find the anchor"]',
                "</parameter>",
                "</function>",
                close_w,
            ]
        )

        async def llm(request):
            calls["llm"] += 1
            p = await request.json()
            assert "response_format" not in p
            history = p["messages"]
            outputs = [json.loads(m["content"]) for m in history if m.get("role") == "tool"]
            if not outputs:
                message = {"role": "assistant", "content": tag_content}
            else:
                ids = [p["id"] for p in outputs[0]["passages"]][:10]
                if calls["llm"] == 2:
                    ids = ids[:9] + [999]
                final = json.dumps(
                    {"ranked_ids": ids, "confirmed_relations": [], "unresolved_relations": [], "answer": ""}
                )
                message = {"role": "assistant", "content": "Final answer:\n\n" + final}
            finish_reason = "stop"
            return web.json_response(
                {
                    "model": "configured-model",
                    "choices": [{"message": message, "finish_reason": finish_reason}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", llm)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        monkeypatch.setenv("LLM_API_KEY", "secret-llm")
        args = benchmark.build_parser().parse_args(
            [
                "--mode",
                "agentic",
                "--agentic-search",
                "bm25",
                "--dataset",
                "hotpotqa",
                "--dataset-dir",
                str(tmp_path),
                "--output-dir",
                str(tmp_path / "output"),
                "--cache-dir",
                str(tmp_path / "cache"),
                "--index-workers",
                "1",
                "--concurrency",
                "1",
                "--llm-api",
                "chat",
                "--llm-model",
                "configured-model",
                "--llm-base-url",
                f"http://127.0.0.1:{port}/v1",
                "--max-hops",
                "0",
            ]
        )
        try:
            await benchmark.run(args)
            assert calls["llm"] == 3
            summary = json.loads((tmp_path / "output/hotpotqa/metrics.json").read_text())
            assert summary["search_calls"] == 1
            record = json.loads((tmp_path / "output/hotpotqa/details.jsonl").read_text())
            assert record["search_calls"] == 1
            assert record["trace"][0]["query"] == question
            assert len(record["trace"][0]["returned"]) == 20
            conversation = json.loads(
                (tmp_path / "output/hotpotqa/requests/0/conversation.json").read_text()
            )
            returned = {p["id"] for p in record["trace"][0]["returned"]}
            assert len(record["ranked_chunk_ids"]) == 10
            assert set(record["ranked_chunk_ids"]) <= returned
            corrections = [
                m
                for m in conversation["messages"]
                if m["role"] == "user" and m["content"].startswith("Your final answer was rejected")
            ]
            assert len(corrections) == 1 and "999" in corrections[0]["content"]
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_relation_state_names_unreturned_evidence_ids():
    link = {"subject": "a", "relation": "r", "object": "b", "evidence_ids": [1, 49]}
    value = {"confirmed_relations": [link], "unresolved_relations": []}
    with pytest.raises(ValueError, match=r"never returned: \[49\]"):
        relation_state(value, available={1, 2})


def test_tool_budget_and_first_query_rejections_do_not_search():
    tool = SAG2Tool(None, None, "Original?", {"max_tool_calls": 1})
    args = {"query": "Rewritten?", "confirmed_relations": [], "unresolved_relations": []}
    assert not asyncio.run(tool.call(json.dumps(args)))["search_executed"]
    tool.calls.append({})
    args["query"] = "Original?"
    assert "budget" in asyncio.run(tool.call(json.dumps(args)))["error"]


def test_best_prompt_unchanged_and_other_budgets_configurable():
    import hashlib

    text = agent_prompt({"max_tool_calls": 3, "return_k": 20, "top_k": 10})
    # Source file includes one terminal newline.
    assert (
        hashlib.sha256((text + "\n").encode()).hexdigest()
        == "64f84d93b71f859cd4f233c569debbc1c443b3bddb7744fba1169bd4454640e2"
    )
    text = agent_prompt({"max_tool_calls": 2, "return_k": 15, "top_k": 5})
    assert "at most 2 times" in text and "15 passages" in text and "exactly 5 distinct IDs" in text


@pytest.mark.parametrize("status,body", [(403, "provider denied secret-value"), (200, "not JSON")])
def test_provider_denial_and_invalid_success_never_retry(tmp_path, status, body):
    async def scenario():
        calls = []

        async def handler(request):
            calls.append(await request.json())
            return web.Response(status=status, text=body)

        app = web.Application()
        app.router.add_post("/responses", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                journal = RequestJournal(session, tmp_path)
                endpoint = f"http://127.0.0.1:{port}/responses"
                with pytest.raises((RuntimeError, ValueError)):
                    await journal.post("llm", endpoint, "secret-value", {"model": "test"})
                assert len(calls) == 1
                assert all("secret-value" not in p.read_text() for p in tmp_path.rglob("*.json"))
                if status == 200:
                    with pytest.raises(ValueError, match="Inspect the saved"):
                        await journal.post("llm", endpoint, "secret-value", {"model": "test"})
                    assert len(calls) == 1
        finally:
            await runner.cleanup()

    asyncio.run(scenario())
