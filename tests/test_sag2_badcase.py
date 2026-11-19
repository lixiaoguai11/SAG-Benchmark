"""badcase 读侧离线部分的回归测试：挑题、分档、trace id、按跳还原。"""

import pytest
import json

import run_sag2_badcase as badcase
import sag2_common as common
import sag2_langfuse
import sweep_sag2_expansion as sweep


class _FakeIndex:
    """final_rank 只按 (jev_score, fusion_score, id) 排序，不读索引。"""


def _candidate(chunk_id, full_doc, score=1.0):
    title, _, body = full_doc.partition("\n")
    return {
        "id": chunk_id,
        "full_doc": full_doc,
        "content": body,
        "jev_score": score,
        "fusion_score": 1.0,
    }


def _details_row(index, sample_id, recall10):
    return {
        "question_index": index,
        "dataset_sample_id": sample_id,
        "question": "q",
        "metrics": {"Recall@10": recall10},
    }


def test_load_missed_rows_keeps_only_incomplete_recall(tmp_path):
    path = tmp_path / "details.jsonl"
    rows = [
        _details_row(0, "a", 1.0),
        _details_row(1, "b", 0.5),
        _details_row(2, "c", 0.0),
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    missed = badcase._load_missed_rows(path)

    assert [row["dataset_sample_id"] for row in missed] == ["b", "c"]
    assert [row["dataset_row_index"] for row in missed] == [1, 2]


def test_load_missed_rows_treats_missing_metrics_as_recalled(tmp_path):
    path = tmp_path / "details.jsonl"
    path.write_text(
        json.dumps({"question_index": 0, "dataset_sample_id": "a"}) + "\n", encoding="utf-8"
    )

    assert badcase._load_missed_rows(path) == []


def _hop(hop, *, in_pool, score=None, rank=None):
    return {
        "hop": hop,
        "in_candidate_pool": in_pool,
        "jev_score": score,
        "rank_in_hop": rank,
    }


def test_pool_mechanism_when_never_retrieved():
    record = {
        "per_hop": [
            _hop(0, in_pool=False, rank=1000),
            _hop(1, in_pool=False),
            _hop(2, in_pool=False),
        ]
    }

    result = badcase.classify_pool_mechanism(record, top_k=10, seed_k=10)

    assert result["mechanism"] == "never_in_any_pool"
    assert result["hop0_rank"] == 1000
    assert result["hop0_near_seed_cut"] is False


def test_pool_mechanism_near_seed_cut_and_dropped_later():
    record = {
        "per_hop": [
            _hop(0, in_pool=True, score=0.1, rank=13),
            _hop(1, in_pool=False),
            _hop(2, in_pool=False),
        ]
    }

    result = badcase.classify_pool_mechanism(record, top_k=10, seed_k=10)

    assert result["mechanism"] == "scored_but_below_top_k"
    assert result["hop0_near_seed_cut"] is True
    assert result["dropped_after_first_pool"] is True


def test_entity_reason_prefers_closest_to_success():
    entities = {
        "own_doc_was_a_seed": True,
        "title_handles_chosen": True,
    }

    assert badcase.classify_entity_reason({"entities": entities}) == "gold_was_a_hop0_seed"


def test_entity_reason_without_corpus_row():
    assert badcase.classify_entity_reason({"entities": {}}) == "no_corpus_row"


def test_trace_id_is_stable_and_hex():
    first = sag2_langfuse.trace_id_for("musique", "tag", "sample")
    second = sag2_langfuse.trace_id_for("musique", "tag", "sample")

    assert first == second
    assert len(first) == 32
    int(first, 16)
    assert sag2_langfuse.trace_id_for("musique", "other", "sample") != first


def test_gold_situation_uses_final_candidates_from_result():
    """最终排名要读 result["candidates"]：调用方把它 pop 掉的话这里会全是 None。"""
    gold = "Doc A\nbody a"
    other = "Doc B\nbody b"
    a, b = _candidate(1, gold), _candidate(2, other)
    stages = [{"candidates": [a, b], "evidence": [a], "scored_candidates": [a, b]}]

    recovered = sag2_langfuse.gold_situation(
        [gold], stages, {"candidates": [a, b], "trace": []}, _FakeIndex()
    )
    assert recovered[0]["recovered_at_top_k"] is True
    assert recovered[0]["final_rank"] == 1
    assert recovered[0]["per_hop"][0]["in_candidate_pool"] is True
    assert recovered[0]["per_hop"][0]["used_as_evidence"] is True

    missed = sag2_langfuse.gold_situation(
        [gold], stages, {"candidates": [b], "trace": []}, _FakeIndex()
    )
    assert missed[0]["recovered_at_top_k"] is False
    assert missed[0]["final_rank"] is None


def test_gold_situation_reports_judged_hops_when_result_missing():
    """检索中途失败（result=None）时，已经判过的跳照样各有一条记录。"""
    gold = "Doc A\nbody a"
    a, b = _candidate(1, gold), _candidate(2, "Doc B\nbody b")
    stages = [
        {"candidates": [a, b], "evidence": [], "scored_candidates": [a, b]},
        {"candidates": [a], "evidence": [a], "scored_candidates": [a]},
    ]

    rows = sag2_langfuse.gold_situation([gold], stages, None, _FakeIndex())

    assert [entry["hop"] for entry in rows[0]["per_hop"]] == [0, 1]
    assert rows[0]["per_hop"][0]["in_candidate_pool"] is True
    assert rows[0]["per_hop"][1]["used_as_evidence"] is True
    assert rows[0]["final_rank"] is None
    assert rows[0]["recovered_at_top_k"] is False


def test_gold_situation_reads_hop_score_from_scored_candidates():
    """入参 candidates 没有本跳分数，本跳的 jev_score 只在 scored_candidates 上。"""
    gold = "Doc A\nbody a"
    pool_row = _candidate(1, gold)
    scored_row = {**pool_row, "jev_score": 0.42}
    stages = [{"candidates": [pool_row], "evidence": [], "scored_candidates": [scored_row]}]

    rows = sag2_langfuse.gold_situation([gold], stages, None, _FakeIndex())

    assert rows[0]["per_hop"][0]["in_candidate_pool"] is True
    assert rows[0]["per_hop"][0]["jev_score"] == 0.42


def test_stage_rows_uses_first_stage_as_bm25_baseline_when_result_missing():
    gold = "Doc A\nbody a"
    a = _candidate(1, gold)

    class _Client:
        stages = [
            {
                "candidates": [a],
                "scored_candidates": [a],
                "evidence": [],
                "usage": {"judgments": 3},
            }
        ]

    rows = common.stage_rows([gold], _FakeIndex(), _Client(), None)

    assert rows["bm25"]["metrics"]["Recall@1"] == 1.0
    assert rows["h0"]["candidate_judgments"] == 3


def test_sweep_bucket_matches_classify_entity_reason():
    cases = [
        {},
        {"own_doc_was_a_seed": True},
        {"title_handles_chosen": True},
        {"title_handles_in_seed_and_dropped": True},
        {"title_handles_in_seed_content": True},
        {"body_handles_in_seed_content": True},
    ]

    for entities in cases:
        assert sweep.bucket_of({"handles": entities}) == badcase.classify_entity_reason(
            {"entities": entities}
        )


def test_usage_from_stages_counts_partial_failure():
    stages = [
        {"usage": {"requests": 2, "judgments": 100, "input_tokens": 900, "output_tokens": 40}},
        {"usage": {"requests": 1, "judgments": 20, "input_tokens": 300, "output_tokens": 10}},
    ]

    assert common.usage_from_stages(stages) == {
        "requests": 3,
        "judgments": 120,
        "input_tokens": 1200,
        "output_tokens": 50,
    }


def test_add_usage_accumulates_only_known_fields():
    total = common.empty_usage()
    common.add_usage(total, {"requests": 1, "judgments": 3, "input_tokens": 10, "output_tokens": 2})
    common.add_usage(total, None)
    common.add_usage(total, {"requests": 2, "batches": [{"model": "x"}]})

    assert total == {
        "requests": 3,
        "judgments": 3,
        "input_tokens": 10,
        "output_tokens": 2,
    }


def test_badcase_summary_reports_jev_usage():
    report = badcase.render_summary(
        [],
        questions_replayed=1,
        failures=0,
        recovered_in_replay=0,
        elapsed_s=1.0,
        run_dir="details.jsonl",
        dataset="musique",
        max_hops=2,
        jev_usage={
            "requests": 3,
            "judgments": 120,
            "input_tokens": 1200,
            "output_tokens": 50,
        },
    )

    assert "## JEV 用量" in report
    assert "| 3 | 120 | 1200 | 50 |" in report


REPLAY_CORPUS = [
    {"title": "Alice Paul", "text": "Alice Paul was born in Riverton. She studied in Oxford."},
    {"title": "Riverton", "text": "Riverton is a town on the Delaware River in Burlington County."},
    {"title": "Bob Smith", "text": "Bob Smith was born in Oxford and later moved to Riverton."},
    {"title": "Oxford", "text": "Oxford is a city known for the University of Oxford."},
    {"title": "Delaware River", "text": "The Delaware River flows past Riverton to the ocean."},
    {"title": "Burlington County", "text": "Burlington County is a county in New Jersey."},
]


def _corpus_doc(position):
    row = REPLAY_CORPUS[position]
    return f"{row['title']}\n{row['text']}"


REPLAY_QUESTIONS = [
    {
        "id": "q1",
        "question": "Which river is the birthplace of Alice Paul on?",
        "gold_docs": [_corpus_doc(0), _corpus_doc(1)],
    },
    {"id": "q2", "question": "Where was Bob Smith born?", "gold_docs": [_corpus_doc(2)]},
    {
        "id": "q3",
        "question": "Which county is Riverton in?",
        "gold_docs": [_corpus_doc(1), "Missing Town\nThis passage is not in the corpus."],
    },
]
# 原运行里三题的 Recall@10：q1、q3 没召回全，q2 已召回全。
ORIGINAL_RECALL = {"q1": 0.5, "q2": 1.0, "q3": 0.0}
DETAILS_FIELDS = {
    "question_index",
    "dataset_sample_id",
    "question",
    "retrieved_docs",
    "bm25_docs",
    "retrieved_source_ids",
    "metrics",
    "all_evidence_metrics",
    "bm25_metrics",
    "trace",
    "jev_usage",
    "elapsed_ms",
    "algorithm",
}


class _FakeJev:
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


def _replay(tmp_path, monkeypatch, name, *extra):
    """造一个三题的原运行目录，用假判分客户端重跑，返回 (原运行目录, 输出目录)。"""
    dataset_dir = tmp_path / "dataset"
    run_dir = tmp_path / "run"
    if not dataset_dir.exists():
        dataset_dir.mkdir()
        (dataset_dir / "tiny_corpus.json").write_text(json.dumps(REPLAY_CORPUS), encoding="utf-8")
        (dataset_dir / "tiny.json").write_text(json.dumps(REPLAY_QUESTIONS), encoding="utf-8")
        (run_dir / "tiny").mkdir(parents=True)
        rows = [
            {
                "question_index": position,
                "dataset_sample_id": question["id"],
                "question": question["question"],
                "metrics": {f"Recall@{k}": ORIGINAL_RECALL[question["id"]] for k in (1, 2, 5, 10)},
                "all_evidence_metrics": {f"AllEvidence@{k}": 0 for k in (1, 2, 5, 10)},
                "bm25_metrics": {f"Recall@{k}": 0.0 for k in (1, 2, 5, 10)},
                "jev_usage": {
                    "requests": 100,
                    "judgments": 1000,
                    "input_tokens": 5000,
                    "output_tokens": 50,
                },
                "elapsed_ms": 7,
            }
            for position, question in enumerate(REPLAY_QUESTIONS)
        ]
        (run_dir / "tiny" / "details.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        (run_dir / "tiny" / "config.json").write_text(
            json.dumps({"jev_question_type": "noul", "name_extractor": "regex"}), encoding="utf-8"
        )
    monkeypatch.setattr(common, "make_jev_client", lambda session, settings, **kw: _FakeJev())
    out_dir = tmp_path / name
    assert (
        badcase.main(
            [
                "--dataset", "tiny",
                "--dataset-dir", str(dataset_dir),
                "--run-dir", str(run_dir),
                "--output-dir", str(out_dir),
                "--sag2-cache-dir", str(tmp_path / "cache"),
                "--max-concurrency", "1",
                "--no-langfuse",
                *extra,
            ]
        )
        == 0
    )
    return run_dir, out_dir


def _jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_replay_writes_a_details_row_for_every_replayed_question(tmp_path, monkeypatch):
    import merge_runs

    run_dir, out_dir = _replay(tmp_path, monkeypatch, "replay")

    details = _jsonl(out_dir / "details.jsonl")
    assert sorted(row["dataset_sample_id"] for row in details) == ["q1", "q3"]
    by_id = {row["dataset_sample_id"]: row for row in details}
    for row in details:
        assert set(row) == DETAILS_FIELDS
        assert set(row["metrics"]) == {f"Recall@{k}" for k in (1, 2, 5, 10)}
        assert set(row["all_evidence_metrics"]) == {f"AllEvidence@{k}" for k in (1, 2, 5, 10)}
        assert set(row["bm25_metrics"]) == set(row["metrics"])
        assert row["jev_usage"]["requests"] >= 1 and row["elapsed_ms"] >= 0
    assert (by_id["q1"]["question_index"], by_id["q3"]["question_index"]) == (0, 2)
    # q1 重跑后两条 gold 都进了 top-10：它在 details.jsonl 里，不在 sag2_badcase.jsonl 里。
    assert by_id["q1"]["metrics"]["Recall@10"] == 1.0
    assert by_id["q1"]["all_evidence_metrics"]["AllEvidence@10"] == 1
    assert by_id["q3"]["metrics"]["Recall@10"] == 0.5
    assert by_id["q3"]["all_evidence_metrics"]["AllEvidence@10"] == 0
    badcase_rows = _jsonl(out_dir / "sag2_badcase.jsonl")
    assert [row["dataset_sample_id"] for row in badcase_rows] == ["q3"]
    assert "重跑题数：2" in (out_dir / "sag2_badcase_summary.md").read_text(encoding="utf-8")

    summary = merge_runs.main(
        ["--base", str(run_dir), str(out_dir / "details.jsonl"), "--dataset", "tiny"]
    )
    assert summary["question_count"] == 3
    base, replayed = summary["sources"]
    assert (base["questions"], base["kept_questions"]) == (3, 1)
    assert (replayed["questions"], replayed["replaced_base_questions"]) == (2, 2)
    assert summary["metrics"]["Recall@10"] == (1.0 + ORIGINAL_RECALL["q2"] + 0.5) / 3
    assert summary["all_evidence_metrics"]["AllEvidence@10"] == 1 / 3
    assert summary["requests"] == 100 + sum(row["jev_usage"]["requests"] for row in details)


def test_all_questions_replays_the_fully_recalled_questions_too(tmp_path, monkeypatch):
    _, out_dir = _replay(tmp_path, monkeypatch, "replay-all", "--all-questions")

    details = _jsonl(out_dir / "details.jsonl")
    assert sorted(row["dataset_sample_id"] for row in details) == ["q1", "q2", "q3"]
    assert {row["dataset_sample_id"]: row["metrics"]["Recall@10"] for row in details} == {
        "q1": 1.0,
        "q2": 1.0,
        "q3": 0.5,
    }
    assert [row["dataset_sample_id"] for row in _jsonl(out_dir / "sag2_badcase.jsonl")] == ["q3"]
    assert "重跑题数：3" in (out_dir / "sag2_badcase_summary.md").read_text(encoding="utf-8")


def test_load_missed_rows_returns_every_row_when_asked(tmp_path):
    path = tmp_path / "details.jsonl"
    rows = [_details_row(0, "a", 1.0), _details_row(1, "b", 0.5)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    replayed = badcase._load_missed_rows(path, all_questions=True)

    assert [row["dataset_sample_id"] for row in replayed] == ["a", "b"]


def test_details_row_scores_by_dataset_like_the_main_entry():
    gold = "Gold\nbody"
    hit = {**_candidate(1, gold), "document_id": 1, "source_id": "s1"}
    record = {"dataset_row_index": 0, "dataset_sample_id": "q", "question": "?"}
    result = {"candidates": [hit], "baseline": [hit], "elapsed_ms": 1}

    scored = badcase.details_row(record, [gold], result, dataset="musique", top_k=10, k_list=(1,))
    assert scored["metrics"] == {"Recall@1": 1.0}
    assert scored["all_evidence_metrics"] == {"AllEvidence@1": 1}
    assert scored["bm25_metrics"] == {"Recall@1": 1.0}

    unscored = badcase.details_row(
        record, [gold], result, dataset="crud_1doc", top_k=10, k_list=(1,)
    )
    assert unscored["metrics"] == unscored["all_evidence_metrics"] == unscored["bm25_metrics"] == {}
    assert unscored["retrieved_docs"] == [gold]

    with pytest.raises(ValueError, match="no gold retrieval documents"):
        badcase.details_row(record, [], result, dataset="musique", top_k=10, k_list=(1,))
