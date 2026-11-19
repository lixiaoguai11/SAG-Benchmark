"""replay_local_timing：参数解析、索引参数还原，以及极小语料上的一次回放。"""

import asyncio
import json

import pytest

import replay_local_timing as replay
import sag2
import sag2_common

CORPUS = [
    {"title": "Alice Paul", "text": "Alice Paul was born in Riverton. She studied in Oxford."},
    {"title": "Riverton", "text": "Riverton is a town on the Delaware River in Burlington County."},
    {"title": "Bob Smith", "text": "Bob Smith was born in Oxford and later moved to Riverton."},
    {"title": "Oxford", "text": "Oxford is a city known for the University of Oxford."},
    {"title": "Delaware River", "text": "The Delaware River flows past Riverton to the ocean."},
    {"title": "Burlington County", "text": "Burlington County is a county in New Jersey."},
]
QUESTIONS = [
    {"id": "q1", "question": "Which river is the birthplace of Alice Paul on?", "gold_docs": []},
    {"id": "q2", "question": "Where was Bob Smith born?", "gold_docs": []},
]
CONFIG = {
    "dataset": "tiny",
    "candidate_k": 5,
    "seed_k": 2,
    "max_hops": 2,
    "expansion_term_limit": 20,
    "chunk_chars": 2200,
    "chunk_policy": sag2.CHUNK_POLICY,
    "tokenizer": "python-jieba-search/FTS5-unicode61; zero-hit title repair",
}


class FakeJev:
    """按候选顺序给递减的分数，不发请求。"""

    async def score(self, query, candidates, evidence, **options):
        scored = [
            {**candidate, "jev_score": 1 / (1 + position)}
            for position, candidate in enumerate(candidates)
        ]
        usage = {
            "requests": 1,
            "judgments": len(scored),
            "input_tokens": 10,
            "output_tokens": 1,
            "provider_cost_usd": None,
            "batches": [{"input_tokens": 10, "output_tokens": 1}],
        }
        return scored, usage


@pytest.fixture
def tiny_run(tmp_path):
    """用假判分客户端真实跑一遍检索，把 trace 写成一个运行目录。"""
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "tiny_corpus.json").write_text(json.dumps(CORPUS), encoding="utf-8")
    (dataset_dir / "tiny.json").write_text(json.dumps(QUESTIONS), encoding="utf-8")
    cache_dir = tmp_path / "cache"
    index = replay.open_index("tiny", CONFIG, dataset_dir, cache_dir)
    try:
        rows = []
        for position, question in enumerate(QUESTIONS):
            result = asyncio.run(
                sag2.search_sag2(
                    index,
                    FakeJev(),
                    question["question"],
                    candidate_k=CONFIG["candidate_k"],
                    seed_k=CONFIG["seed_k"],
                    max_hops=CONFIG["max_hops"],
                    expansion_term_limit=CONFIG["expansion_term_limit"],
                )
            )
            rows.append(
                {
                    "question_index": position,
                    "dataset_sample_id": question["id"],
                    "question": question["question"],
                    "trace": result["trace"],
                }
            )
    finally:
        index.close()
    run = tmp_path / "run"
    (run / "tiny").mkdir(parents=True)
    (run / "tiny" / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    (run / "tiny" / "details.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in reversed(rows)), encoding="utf-8"
    )
    return run, dataset_dir, cache_dir


def test_parser_defaults_and_options(tmp_path):
    args = replay.build_parser().parse_args(["some-run"])
    assert args.dataset == "musique"
    assert args.dataset_dir == sag2_common.DEFAULT_DATASET_DIR
    assert args.cache_dir == sag2_common.DEFAULT_CACHE_DIR
    assert args.limit is None and args.json is None

    args = replay.build_parser().parse_args(
        ["some-run", "--dataset", "tiny", "--cache-dir", str(tmp_path), "--limit", "5"]
    )
    assert (args.dataset, args.cache_dir, args.limit) == ("tiny", tmp_path, 5)


def test_tokenizer_and_index_settings_come_from_config():
    assert replay.tokenizer_name(CONFIG) == "current"
    assert replay.tokenizer_name({"tokenizer": "regex; no custom stopwords"}) == "regex"
    with pytest.raises(ValueError, match="切词档"):
        replay.tokenizer_name({"tokenizer": "something-else; x"})

    assert replay.index_settings(CONFIG)["index_suffix"] == ""
    settings = replay.index_settings({**CONFIG, "tokenizer": "regex; x", "chunk_chars": 800})
    assert settings["index_suffix"] == ".tok-regex"
    assert settings["chunk_target"] == 800

    bge = replay.index_settings(
        {
            "chunk_policy": sag2.BGE_CHUNK_POLICY,
            "chunk_body_tokens": 400,
            "chunk_overlap_tokens": 50,
            "chunk_content_tokens": 450,
        }
    )
    assert bge["chunk_target"] == 400
    assert bge["chunk_options"] == {"overlap_tokens": 50, "content_tokens": 450}
    assert bge["index_suffix"] == f".{sag2.BGE_CHUNK_POLICY}"


def test_replay_matches_recorded_hop0_candidates(tiny_run, tmp_path, capsys):
    run, dataset_dir, cache_dir = tiny_run

    try:
        result = replay.main(
            [
                str(run),
                "--dataset",
                "tiny",
                "--dataset-dir",
                str(dataset_dir),
                "--cache-dir",
                str(cache_dir),
                "--json",
                str(tmp_path / "timing.json"),
            ]
        )
    finally:
        sag2.set_tokenizer("current")

    assert result["questions"] == 2
    assert result["hop0_compared_questions"] == 2
    assert result["hop0_matching_questions"] == 2
    assert result["empty_hop0_questions"] == 0
    assert result["segment_calls"]["match_query"] == 2
    assert result["segment_calls"]["hop0_retrieve"] == 2
    assert result["segment_calls"]["expansion_terms"] >= 1
    assert result["segment_calls"]["retrieve_expansion"] == result["segment_calls"]["expansion_terms"]
    assert 0 < result["min_s"] <= result["median_s"] <= result["max_s"]
    assert json.loads((tmp_path / "timing.json").read_text()) == result
    assert "一致的题数: 2/2" in capsys.readouterr().out


def test_limit_takes_the_lowest_question_indexes(tiny_run):
    run, dataset_dir, cache_dir = tiny_run

    result = replay.replay_run(
        run, dataset="tiny", dataset_dir=dataset_dir, cache_dir=cache_dir, limit=1
    )

    assert result["questions"] == 1


def test_changed_index_is_reported_as_a_mismatch(tiny_run):
    run, dataset_dir, cache_dir = tiny_run
    rows = [json.loads(line) for line in (run / "tiny" / "details.jsonl").read_text().splitlines()]
    rows[0]["trace"][0]["candidate_ids"] = list(reversed(rows[0]["trace"][0]["candidate_ids"]))
    (run / "tiny" / "details.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    result = replay.replay_run(run, dataset="tiny", dataset_dir=dataset_dir, cache_dir=cache_dir)

    assert result["hop0_compared_questions"] == 2
    assert result["hop0_matching_questions"] == 1
