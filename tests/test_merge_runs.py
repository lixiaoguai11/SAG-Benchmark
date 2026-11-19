"""merge_runs：按题目 id 合并几次运行的逐题结果。"""

import json

import pytest

import merge_runs


def _row(index, sample_id, recall10, *, all10=0, requests=3, tokens=100):
    return {
        "question_index": index,
        "dataset_sample_id": sample_id,
        "question": f"q{index}",
        "metrics": {"Recall@1": 0.0, "Recall@10": recall10},
        "all_evidence_metrics": {"AllEvidence@10": all10},
        "bm25_metrics": {"Recall@10": 0.5},
        "jev_usage": {
            "requests": requests,
            "judgments": 10 * requests,
            "input_tokens": tokens,
            "output_tokens": 7,
        },
    }


def _write_run(root, name, rows, dataset="musique"):
    directory = root / name / dataset
    directory.mkdir(parents=True)
    (directory / "details.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return root / name


def test_two_segments_merge_into_one_score(tmp_path):
    first = _write_run(tmp_path, "first", [_row(0, "a", 1.0, all10=1), _row(1, "b", 0.5)])
    last = _write_run(tmp_path, "last", [_row(8, "c", 0.0), _row(9, "d", 1.0, all10=1)])

    summary = merge_runs.main(
        [
            str(first),
            str(last),
            "--json",
            str(tmp_path / "merged.json"),
            "--out-details",
            str(tmp_path / "merged" / "details.jsonl"),
        ]
    )

    assert summary["question_count"] == 4
    assert summary["metrics"]["Recall@10"] == pytest.approx(0.625)
    assert summary["all_evidence_metrics"]["AllEvidence@10"] == pytest.approx(0.5)
    assert summary["bm25_metrics"]["Recall@10"] == pytest.approx(0.5)
    assert summary["requests"] == 12
    assert summary["judgments"] == 120
    assert summary["input_tokens"] == 400
    assert summary["output_tokens"] == 28
    assert json.loads((tmp_path / "merged.json").read_text()) == summary
    written = merge_runs.load_rows(tmp_path / "merged" / "details.jsonl")
    assert [row["dataset_sample_id"] for row in written] == ["a", "b", "c", "d"]


def test_repeated_question_is_an_error_unless_prefer_last(tmp_path):
    first = _write_run(tmp_path, "first", [_row(0, "a", 0.0), _row(1, "b", 0.0)])
    second = _write_run(tmp_path, "second", [_row(1, "b", 1.0), _row(2, "c", 1.0)])

    with pytest.raises(ValueError, match="--prefer-last"):
        merge_runs.merge_rows([first, second])

    rows, report = merge_runs.merge_rows([first, second], prefer_last=True)
    assert {row["dataset_sample_id"]: row["metrics"]["Recall@10"] for row in rows} == {
        "a": 0.0,
        "b": 1.0,
        "c": 1.0,
    }
    assert [entry["kept_questions"] for entry in report] == [1, 2]
    assert report[1]["replaced_earlier_run_questions"] == 1


def test_base_rows_are_replaced_by_rerun_rows(tmp_path):
    base = _write_run(
        tmp_path,
        "base",
        [_row(0, "a", 0.0, tokens=100), _row(1, "b", 0.5, tokens=100), _row(2, "c", 1.0, tokens=100)],
    )
    rerun = _write_run(tmp_path, "rerun", [_row(1, "b", 1.0, tokens=900)])

    summary = merge_runs.main([str(rerun), "--base", str(base)])

    assert summary["question_count"] == 3
    assert summary["metrics"]["Recall@10"] == pytest.approx(2 / 3)
    assert summary["input_tokens"] == 1100
    assert summary["sources"][0] == {
        "source": str(base),
        "role": "base",
        "questions": 3,
        "kept_questions": 2,
    }
    assert summary["sources"][1]["replaced_base_questions"] == 1


def test_duplicate_inside_one_run_is_an_error(tmp_path):
    run = _write_run(tmp_path, "run", [_row(0, "a", 0.0), _row(1, "a", 1.0)])

    with pytest.raises(ValueError, match="不止一次"):
        merge_runs.load_rows(run)


def test_badcase_evidence_file_is_rejected(tmp_path):
    path = tmp_path / "sag2_badcase.jsonl"
    rows = [
        {
            "dataset_row_index": 4,
            "dataset_sample_id": "x",
            "question": "q",
            "gold_title": title,
            "hop_metrics": {"Recall@10": 0.5, "AllEvidence@10": 0.0},
            "jev_usage": {"requests": 3},
        }
        for title in ("first gold", "second gold")
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    with pytest.raises(ValueError, match="details.jsonl"):
        merge_runs.load_rows(path)
    with pytest.raises(ValueError, match="run_sag2_badcase.py"):
        merge_runs.main([str(path)])


def test_missing_metric_group_is_not_counted_as_zero(tmp_path):
    rows = [_row(0, "a", 1.0), _row(1, "b", 1.0)]
    del rows[1]["all_evidence_metrics"]

    with pytest.raises(ValueError, match="all_evidence_metrics"):
        merge_runs.summarize(rows)
