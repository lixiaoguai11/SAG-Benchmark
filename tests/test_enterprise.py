import argparse
import asyncio
import hashlib
import importlib
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from enterprise_index import ReadOnlyIndex

from scripts import run_enterprise as runner

sag2 = __import__("sag2")

# 每个带 --dataset-dir 的脚本，以及它除 --dataset-dir 外必须给的参数。
DATASET_DIR_SCRIPTS = {
    "build_enterprise_index": [],
    "run_enterprise": [],
    "enterprise_paper_bm25": ["--tier", "1144", "--corpus-meta", "corpus.parquet"],
    "enterprise_combined_judge": ["--tier", "1144", "--method", "sag2"],
    "prepare_enterprise_tiers": [],
    "run_enterprise_tiers": [],
}


class ArgumentsParsed(Exception):
    pass


def parse_only(monkeypatch, name, argv):
    """Run the script's main() up to the end of parse_args and return the namespace."""
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as error:
        pytest.skip(f"{name} needs an optional dependency: {error.name}")
    original = argparse.ArgumentParser.parse_args

    def parse_args(self, *args, **kwargs):
        raise ArgumentsParsed(original(self, *args, **kwargs))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_args)
    monkeypatch.setattr("sys.argv", [name, *argv])
    with pytest.raises(ArgumentsParsed) as caught:
        module.main()
    return caught.value.args[0]


@pytest.mark.parametrize("name", DATASET_DIR_SCRIPTS)
def test_dataset_dir_defaults_to_environment_variable(monkeypatch, tmp_path, name):
    monkeypatch.setenv("SAG_ENTERPRISE_DIR", str(tmp_path / "from-env"))
    args = parse_only(monkeypatch, name, DATASET_DIR_SCRIPTS[name])
    assert args.dataset_dir == tmp_path / "from-env"


@pytest.mark.parametrize("name", DATASET_DIR_SCRIPTS)
def test_dataset_dir_argument_overrides_environment_variable(monkeypatch, tmp_path, name):
    monkeypatch.setenv("SAG_ENTERPRISE_DIR", str(tmp_path / "from-env"))
    argv = [*DATASET_DIR_SCRIPTS[name], "--dataset-dir", str(tmp_path / "from-cli")]
    assert parse_only(monkeypatch, name, argv).dataset_dir == tmp_path / "from-cli"


@pytest.mark.parametrize("name", DATASET_DIR_SCRIPTS)
@pytest.mark.parametrize("value", [None, ""])
def test_missing_dataset_dir_is_a_usage_error(monkeypatch, capsys, name, value):
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as error:
        pytest.skip(f"{name} needs an optional dependency: {error.name}")
    if value is None:
        monkeypatch.delenv("SAG_ENTERPRISE_DIR", raising=False)
    else:
        monkeypatch.setenv("SAG_ENTERPRISE_DIR", value)
    monkeypatch.setattr("sys.argv", [name, *DATASET_DIR_SCRIPTS[name]])
    with pytest.raises(SystemExit) as caught:
        module.main()
    assert caught.value.code == 2
    message = capsys.readouterr().err
    assert "--dataset-dir" in message and "SAG_ENTERPRISE_DIR" in message


ENV_FILE_SCRIPTS = ("run_enterprise", "run_enterprise_tiers", "enterprise_combined_judge")


@pytest.mark.parametrize("name", ENV_FILE_SCRIPTS)
def test_env_file_defaults_to_sag_env_file_at_parse_time(monkeypatch, tmp_path, name):
    monkeypatch.setenv("SAG_ENTERPRISE_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SAG_ENV_FILE", str(tmp_path / "other.env"))
    args = parse_only(monkeypatch, name, DATASET_DIR_SCRIPTS[name])
    assert args.env_file == tmp_path / "other.env"


@pytest.mark.parametrize("name", ENV_FILE_SCRIPTS)
def test_env_file_falls_back_to_the_repository_env_file(monkeypatch, tmp_path, name):
    monkeypatch.setenv("SAG_ENTERPRISE_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("SAG_ENV_FILE")
    args = parse_only(monkeypatch, name, DATASET_DIR_SCRIPTS[name])
    assert args.env_file == importlib.import_module(name).ROOT / ".env"


@pytest.mark.parametrize("name", ENV_FILE_SCRIPTS)
def test_env_file_argument_overrides_sag_env_file(monkeypatch, tmp_path, name):
    monkeypatch.setenv("SAG_ENTERPRISE_DIR", str(tmp_path / "data"))
    argv = [*DATASET_DIR_SCRIPTS[name], "--env-file", str(tmp_path / "cli.env")]
    assert parse_only(monkeypatch, name, argv).env_file == tmp_path / "cli.env"


def run_tier_driver(monkeypatch, tmp_path, argv, exit_codes=()):
    """Run the tier driver on tier 1144 with subprocesses replaced; return their commands.

    ``exit_codes`` are the exit codes of the successive subprocesses; the rest exit 0.
    """
    driver = importlib.import_module("run_enterprise_tiers")
    tiers = tmp_path / "tiers"
    (tiers / "1144").mkdir(parents=True)
    (tiers / "1144/documents.jsonl").write_text("")
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        return argparse.Namespace(returncode=next(codes, 0))

    codes = iter(exit_codes)
    monkeypatch.setattr(driver, "TIERS_DIR", tiers)
    monkeypatch.setattr(driver.subprocess, "run", fake_run)
    monkeypatch.setattr(
        "sys.argv",
        ["run_enterprise_tiers", "--only", "1144", "--index-cache-dir", str(tmp_path / "cache"), *argv],
    )
    driver.main()
    return driver, tiers, commands


def test_tier_driver_default_commands(monkeypatch, tmp_path):
    monkeypatch.setenv("SAG_ENTERPRISE_DIR", str(tmp_path / "data"))
    driver, tiers, (build, evaluate) = run_tier_driver(monkeypatch, tmp_path, [])
    for cmd, script in ((build, "build_enterprise_index.py"), (evaluate, "run_enterprise.py")):
        assert cmd[0] == driver.sys.executable
        assert Path(cmd[1]).name == script
        assert cmd[cmd.index("--dataset-dir") + 1] == str(tmp_path / "data")
    assert "--tokenizer" not in build
    assert "--unlabeled" not in evaluate
    assert evaluate[evaluate.index("--output-dir") + 1] == str(tiers / "1144/evaluation")
    rows = [json.loads(line) for line in (tiers / "status.jsonl").read_text().splitlines()]
    assert [row["phase"] for row in rows] == ["build", "evaluate"]
    assert all("tokenizer" not in row for row in rows)


def test_tier_driver_passes_tokenizer_and_runs_unlabeled(monkeypatch, tmp_path):
    monkeypatch.delenv("SAG_ENTERPRISE_DIR", raising=False)
    argv = ["--dataset-dir", str(tmp_path / "data"), "--tokenizer", "regex", "--with-unlabeled"]
    _, tiers, (build, labeled, unlabeled) = run_tier_driver(monkeypatch, tmp_path, argv)
    assert build[build.index("--tokenizer") + 1] == "regex"
    assert "--unlabeled" not in labeled
    assert unlabeled[-1] == "--unlabeled"
    assert unlabeled[unlabeled.index("--output-dir") + 1] == str(tiers / "1144/evaluation_unlabeled")
    assert unlabeled[:-1] == [
        str(tiers / "1144/evaluation_unlabeled") if item == str(tiers / "1144/evaluation") else item
        for item in labeled
    ]
    rows = [json.loads(line) for line in (tiers / "status.jsonl").read_text().splitlines()]
    assert [row["phase"] for row in rows] == ["build", "evaluate", "evaluate_unlabeled"]
    assert all(row["tokenizer"] == "regex" for row in rows)


def test_tier_driver_skips_unlabeled_after_a_failed_labeled_evaluation(monkeypatch, tmp_path):
    argv = ["--dataset-dir", str(tmp_path / "data"), "--with-unlabeled"]
    _, tiers, commands = run_tier_driver(monkeypatch, tmp_path, argv, exit_codes=(0, 3))
    assert [Path(cmd[1]).name for cmd in commands] == [
        "build_enterprise_index.py",
        "run_enterprise.py",
    ]
    assert "--unlabeled" not in commands[1]
    rows = [json.loads(line) for line in (tiers / "status.jsonl").read_text().splitlines()]
    assert [(row["phase"], row["status"]) for row in rows] == [
        ("build", "ok"),
        ("evaluate", "failed"),
        ("evaluate_unlabeled", "skipped"),
    ]
    assert rows[1]["exit"] == 3
    assert rows[2] == {
        "tier": 1144,
        "phase": "evaluate_unlabeled",
        "status": "skipped",
        "skipped": True,
        "reason": "labeled evaluation failed",
        "chunk_policy": None,
        "chunk_chars": None,
    }


def test_builder_accepts_only_true_duplicates_as_skipped(monkeypatch, tmp_path):
    builder = importlib.import_module("build_enterprise_index")
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "dsid_1__Guide.txt").write_text("Same body.")
    (documents / "dsid_2__Guide.txt").write_text("Same body.")
    (documents / "dsid_3__Other.txt").write_text("Same body.")
    (tmp_path / "download_manifest.json").write_text(
        json.dumps({"extraction": {"documents": 3}, "release": "fixture"})
    )
    (tmp_path / "questions.jsonl").write_text(json.dumps({"expected_doc_ids": ["dsid_1"]}))
    argv = [
        "build_enterprise_index",
        "--dataset-dir", str(tmp_path),
        "--index-workers", "1",
        "--output-dir", str(tmp_path / "output"),
        "--index-path", str(tmp_path / "index.sqlite"),
    ]
    monkeypatch.setattr("sys.argv", argv)
    builder.main()
    summary = json.loads((tmp_path / "output/summary.json").read_text())
    assert summary["indexed_documents"] == 2
    assert summary["duplicate_full_documents_skipped"] == 1
    # 复用已建好的索引时同样通过校验。
    builder.main()
    assert json.loads((tmp_path / "output/summary.json").read_text())["indexed_documents"] == 2


def test_one_request_per_worker_caps_20_workers_at_20_requests(monkeypatch, tmp_path):
    activity = {"active": 0, "peak": 0}

    async def request(self, payload):
        activity["active"] += 1
        activity["peak"] = max(activity["peak"], activity["active"])
        await asyncio.sleep(0.01)
        activity["active"] -= 1
        return {"usage": {"cost": 0.01}}

    monkeypatch.setattr(runner.JevClient, "request", request)
    monkeypatch.setenv("JEV_COST_FIELD", "cost")

    async def execute():
        clients = [runner.EnterpriseJev("test-key", tmp_path / str(i), {}) for i in range(20)]
        await asyncio.gather(*(client.request({}) for client in clients for _ in range(2)))
        assert all(client.costs == [0.01, 0.01] for client in clients)
        assert len(list(tmp_path.glob("*/round_*/response.json"))) == 40

    asyncio.run(execute())
    assert activity["peak"] == 20
    assert activity["active"] == 0


def test_sag2_file_index_matches_corpus_index_and_shares_metadata(tmp_path, monkeypatch):
    oracle = json.loads(Path(__file__).with_name("sag2_reference.json").read_text())
    corpus = [dict(row) for row in oracle["corpus"]]
    for number, row in enumerate(corpus):
        row["path"] = f"dsid_{number}__{row['title'].replace(' ', '-')}.txt"
        raw = row["text"].encode()
        row["sha256"] = hashlib.sha256(raw).hexdigest()
        (tmp_path / row["path"]).write_bytes(raw)
    path = tmp_path / "index.sqlite"
    original = sag2.CorpusIndex(path, corpus, "fixture", source_dir=tmp_path)
    signature = original.db.execute("SELECT signature FROM metadata").fetchone()[0]
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    index = ReadOnlyIndex(path, signature, tmp_path)

    def make_client():
        client = sag2.JevClient(None, "http://offline/decisions", "fixture", "unused")
        client.request = AsyncMock(
            side_effect=lambda payload: {
                "model": "fixture",
                "answers": {
                    key: {"type": "noul", "noul": (int(key.split("_")[1]) % 10 + 1) / 10}
                    for key in payload["questions"]
                },
            }
        )
        return client

    try:
        assert index.title_phrases == original.title_phrases
        assert index.aliases == original.aliases
        clients = [make_client(), make_client()]
        results = [
            asyncio.run(
                sag2.search_sag2(current, client, "anchor multiple", candidate_k=5, seed_k=2)
            )
            for current, client in zip((original, index), clients)
        ]
        for result in results:
            result.pop("elapsed_ms")
        assert results[0] == results[1]
        assert clients[0].request.call_args_list == clients[1].request.call_args_list
        assert len(clients[0].request.call_args_list) <= 3
        assert results[1]["algorithm"] == "SAG2"
        shared = ReadOnlyIndex(
            path,
            signature,
            tmp_path,
            (index.frequencies, index.total, index.document_count),
            lexical_statistics=index.lexical_statistics,
        )
        assert shared.aliases is index.aliases
        shared.close()
        with monkeypatch.context() as patch:
            patch.setattr(
                Path, "read_bytes", lambda _: pytest.fail("cached startup read source text")
            )
            cached = ReadOnlyIndex(
                path, signature, tmp_path, ({}, index.total, index.document_count)
            )
            assert cached.aliases == original.aliases
            cached.close()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == before
        metadata = json.loads(path.with_suffix(".lexical-statistics.json").read_text())
        assert set(metadata) == {
            "index_signature",
            "document_count",
            "title_phrases",
            "aliases",
        }
    finally:
        index.close()
        original.close()


def test_enterprise_cost_is_read_from_the_field_named_in_the_environment(monkeypatch, tmp_path):
    async def request(self, payload):
        return {"usage": {"cost": 0.01, "fee": 0.5}}

    monkeypatch.setattr(runner.JevClient, "request", request)

    async def costs(directory):
        client = runner.EnterpriseJev("test-key", tmp_path / directory, {})
        await client.request({})
        return client.costs

    assert asyncio.run(costs("unset")) == [None]
    monkeypatch.setenv("JEV_COST_FIELD", "fee")
    assert asyncio.run(costs("fee")) == [0.5]
    # 续跑时复用已保存的响应，费用字段同样按当前环境变量读。
    monkeypatch.setenv("JEV_COST_FIELD", "cost")
    assert asyncio.run(costs("fee")) == [0.01]


def test_enterprise_total_cost_needs_every_response_to_report_one():
    assert runner.sag2_common.total_cost([0.25, 0.5]) == 0.75
    assert runner.sag2_common.total_cost([0.25, None]) is None
    assert runner.sag2_common.total_cost([]) == 0


JEV_NAMES = ("OPENROUTER_API_KEY", "JEV_API_KEY", "JEV_BASE_URL", "JEV_MODEL")


def test_enterprise_jev_settings_prefer_the_process_environment(monkeypatch, tmp_path):
    for name in (*JEV_NAMES, "JEV_CONTEXT_BUDGET", "JEV_COST_FIELD"):
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    env_file = tmp_path / "run.env"
    env_file.write_text(
        "JEV_API_KEY=file-key\nJEV_BASE_URL=http://file/decisions\nJEV_MODEL=file-model\n"
        "JEV_CONTEXT_BUDGET=28000\nJEV_COST_FIELD=fee\n"
    )
    monkeypatch.setenv("JEV_MODEL", "process-model")

    assert runner.jev_connection(env_file) == {
        "api_key": "file-key",
        "base_url": "http://file/decisions",
        "model": "process-model",
    }
    assert runner.batching_policy("http://file/decisions") == (
        "sequential_candidate_batches_28000_tokens"
    )
    assert sag2.jev_usage("", {"fee": 0.5})["provider_cost_usd"] == 0.5


def test_enterprise_jev_settings_default_without_an_env_file(monkeypatch, tmp_path):
    for name in JEV_NAMES:
        monkeypatch.delenv(name, raising=False)

    assert runner.jev_connection(tmp_path / "absent.env") == {
        "api_key": None,
        "base_url": runner.ENDPOINT,
        "model": runner.MODEL,
    }
    assert runner.batching_policy(runner.ENDPOINT) == "sequential_candidate_batches_64000_tokens"


def test_combined_judge_settings_prefer_the_process_environment(monkeypatch, tmp_path):
    judge = importlib.import_module("enterprise_combined_judge")
    for name in judge.LLM_VARIABLES:
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    env_file = tmp_path / "judge.env"
    env_file.write_text("".join(f"{name}=file-{name}\n" for name in judge.LLM_VARIABLES[:-1]))
    monkeypatch.setenv("ANSWER_LLM_MODEL", "process-reader")

    with pytest.raises(ValueError, match="JUDGE_LLM_API_KEY"):
        judge.llm_settings(env_file)

    monkeypatch.setenv("JUDGE_LLM_API_KEY", "")
    settings = judge.llm_settings(env_file)
    assert settings["ANSWER_LLM_MODEL"] == "process-reader"
    assert settings["ANSWER_LLM_BASE_URL"] == "file-ANSWER_LLM_BASE_URL"
    assert settings["JUDGE_LLM_API_KEY"] == ""
