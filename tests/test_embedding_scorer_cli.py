"""--scorer embedding 的命令行接线：参数拒绝、env 解析、config.json 键、完整 run()。

默认路径（--scorer jev）的 config.json 不带任何 embedding 打分字段；
依赖 scripts/embedding_scorer.py 的用例在该文件落地前会失败。
"""

import asyncio
import json

import pytest

pytest.importorskip("tokenizers")
from aiohttp import web

from scripts import run_sag2_benchmark as benchmark


class StubScorer:
    def __init__(self):
        self.session = None

    async def score(self, query, candidates, evidence, **kwargs):
        return (
            [{**c, "jev_score": 0.5} for c in candidates],
            {
                "requests": 1,
                "judgments": len(candidates),
                "input_tokens": 7,
                "output_tokens": 0,
                "provider_cost_usd": None,
                "batches": [{"model": "stub"}],
            },
        )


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


def default_args(tmp_path, extra=()):
    return benchmark.build_parser().parse_args(
        [
            "--dataset-dir",
            str(tmp_path),
            "--max-hops",
            "0",
            "--cache-dir",
            str(tmp_path / "cache"),
            *extra,
        ]
    )


def test_main_rejects_scorer_in_wrong_combos(monkeypatch, capsys):
    cases = [
        (["--mode", "local", "--model-path", "/nonexistent"], "--scorer embedding"),
        (["--mode", "agentic"], "--scorer embedding"),
        (["--jev-question-type", "choice"], "--jev-question-type"),
        (["--jev-payload-style", "inline"], "--jev-payload-style"),
        (["--jev-criterion", "relevance"], "--jev-criterion"),
        (["--jev-base-url", "http://x"], "--jev-base-url"),
        (["--jev-model", "m"], "--jev-model"),
    ]
    for extra, message in cases:
        monkeypatch.setattr(
            "sys.argv", ["run_sag2_benchmark.py", "--scorer", "embedding", *extra]
        )
        with pytest.raises(SystemExit) as excinfo:
            benchmark.main()
        assert excinfo.value.code == 2
        assert message in capsys.readouterr().err


def test_resolve_embedding_scorer_settings(monkeypatch):
    names = ("EMBEDDING_BASE_URL", "EMBEDDING_MODEL_NAME", "EMBEDDING_API_KEY")
    args = benchmark.build_parser().parse_args([])
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "bge-env")
    monkeypatch.setenv("EMBEDDING_API_KEY", "k")
    assert benchmark.resolve_embedding_scorer_settings(args) == {
        "embedding_base_url": "http://127.0.0.1:9/v1",
        "embedding_model": "bge-env",
        "embedding_api_key": "k",
    }
    args.embedding_model = "bge-cli"
    assert benchmark.resolve_embedding_scorer_settings(args)["embedding_model"] == "bge-cli"
    args.embedding_model = None
    for name in names:
        with monkeypatch.context() as patch:
            patch.delenv(name)
            with pytest.raises(ValueError, match="缺少环境变量") as excinfo:
                benchmark.resolve_embedding_scorer_settings(args)
            assert name in str(excinfo.value)
    with monkeypatch.context() as patch:
        for name in names:
            patch.delenv(name)
        with pytest.raises(ValueError, match="缺少环境变量") as excinfo:
            benchmark.resolve_embedding_scorer_settings(args)
        assert all(name in str(excinfo.value) for name in names)


def test_cli_config_default_has_no_scorer_keys(tmp_path):
    write_tiny_dataset(tmp_path)
    args = default_args(tmp_path)
    asyncio.run(benchmark.run_dataset("musique", args, StubScorer(), tmp_path / "out"))
    config = json.loads((tmp_path / "out/musique/config.json").read_text())
    assert "scorer" not in config
    assert "embedding_scorer_sha256" not in config
    assert "embedding_model" not in config


def test_cli_config_embedding_fields(tmp_path):
    write_tiny_dataset(tmp_path)
    args = default_args(tmp_path)
    args.scorer = "embedding"
    args.embedding_scorer_settings = {
        "embedding_base_url": "http://127.0.0.1:9/v1",
        "embedding_model": "bge-test",
        "embedding_api_key": "k",
    }
    asyncio.run(benchmark.run_dataset("musique", args, StubScorer(), tmp_path / "out"))
    config = json.loads((tmp_path / "out/musique/config.json").read_text())
    assert config["scorer"] == "embedding"
    assert config["embedding_model"] == "bge-test"
    assert config["embedding_base_url"] == "http://127.0.0.1:9/v1"
    assert config["embedding_scorer_sha256"]
    assert config["jev_base_url"] is None
    assert config["jev_model"] is None
    assert config["jev_question_type"] is None


def test_run_embedding_skips_jev_key_and_writes_config(tmp_path, monkeypatch):
    write_tiny_dataset(tmp_path)
    env_file = tmp_path / "empty.env"
    env_file.write_text("")
    for name in ("OPENROUTER_API_KEY", "JEV_API_KEY", "JEV_BASE_URL", "JEV_MODEL"):
        monkeypatch.delenv(name, raising=False)

    async def embeddings(request):
        body = await request.json()
        texts = body["input"]
        texts = [texts] if isinstance(texts, str) else texts
        return web.json_response(
            {
                "data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(len(texts))],
                "usage": {"prompt_tokens": 3, "total_tokens": 3},
            }
        )

    def argv(extra):
        return [
            "--dataset-dir", str(tmp_path),
            "--datasets", "musique",
            "--limit", "1",
            "--max-hops", "0",
            "--cache-dir", str(tmp_path / "cache"),
            "--env-file", str(env_file),
            *extra,
        ]

    async def scenario():
        app = web.Application()
        app.router.add_post("/v1/embeddings", embeddings)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            monkeypatch.setenv("EMBEDDING_BASE_URL", f"http://127.0.0.1:{port}/v1")
            monkeypatch.setenv("EMBEDDING_MODEL_NAME", "bge-test")
            monkeypatch.setenv("EMBEDDING_API_KEY", "k")
            out = tmp_path / "out"
            args = benchmark.build_parser().parse_args(
                argv(["--output-dir", str(out), "--scorer", "embedding"])
            )
            await benchmark.run(args)
            config = json.loads(next(out.glob("**/config.json")).read_text())
            assert config["scorer"] == "embedding"
            detail = json.loads(next(out.glob("**/details.jsonl")).read_text().splitlines()[0])
            assert detail["jev_usage"]["output_tokens"] == 0
            models = {c.get("jev_model") for c in detail.get("candidates", []) if "jev_model" in c}
            assert models <= {"bge-test"}
            # 对照：默认 jev 打分且没有 key，必须仍然报缺 key。
            args_jev = benchmark.build_parser().parse_args(
                argv(["--output-dir", str(tmp_path / "out-jev")])
            )
            with pytest.raises(ValueError, match="JEV_API_KEY"):
                await benchmark.run(args_jev)
        finally:
            await runner.cleanup()

    asyncio.run(scenario())
