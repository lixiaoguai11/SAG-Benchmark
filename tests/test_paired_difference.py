"""paired_difference：同题差值与 bootstrap 区间。"""

import json

import pytest

import paired_difference as paired


def _write_run(root, name, values, dataset="musique"):
    directory = root / name / dataset
    directory.mkdir(parents=True)
    rows = [
        {
            "question_index": index,
            "dataset_sample_id": sample_id,
            "metrics": {"Recall@10": value},
            "all_evidence_metrics": {"AllEvidence@10": float(value == 1.0)},
        }
        for index, (sample_id, value) in enumerate(values.items())
    ]
    (directory / "details.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return root / name


def test_percentile_interpolates_between_neighbours():
    assert paired.percentile([0.0, 10.0], 0.25) == pytest.approx(2.5)
    assert paired.percentile([1.0, 2.0, 3.0], 0.5) == pytest.approx(2.0)
    assert paired.percentile([4.0], 0.975) == 4.0


def test_summary_counts_and_means_are_in_percentage_points():
    summary = paired.paired_summary(
        [0.0, 0.5, 1.0, 1.0], [1.0, 0.5, 0.5, 1.0], resamples=200, seed=0
    )

    assert summary["questions"] == 4
    assert summary["mean_a"] == pytest.approx(62.5)
    assert summary["mean_b"] == pytest.approx(75.0)
    assert summary["difference"] == pytest.approx(12.5)
    assert (summary["improved"], summary["worsened"], summary["unchanged"]) == (1, 1, 2)
    assert summary["ci_low"] <= summary["difference"] <= summary["ci_high"]
    assert -50.0 <= summary["ci_low"] and summary["ci_high"] <= 100.0


def test_identical_runs_give_a_zero_width_interval():
    summary = paired.paired_summary([0.5, 1.0, 0.0], [0.5, 1.0, 0.0], resamples=50, seed=3)

    assert summary["difference"] == 0.0
    assert (summary["ci_low"], summary["ci_high"]) == (0.0, 0.0)
    assert summary["unchanged"] == 3


def test_same_seed_reproduces_and_constant_shift_is_exact():
    a = [0.0, 0.25, 0.5, 0.75, 1.0, 0.5]
    b = [0.5, 0.25, 1.0, 0.5, 1.0, 0.0]

    first = paired.paired_summary(a, b, resamples=300, seed=7)
    second = paired.paired_summary(a, b, resamples=300, seed=7)
    assert first == second

    shifted = paired.paired_summary([0.0, 0.25, 0.5], [0.25, 0.5, 0.75], resamples=100, seed=1)
    assert shifted["ci_low"] == pytest.approx(25.0)
    assert shifted["ci_high"] == pytest.approx(25.0)


def test_runs_are_aligned_by_sample_id_not_by_row_order(tmp_path):
    a = _write_run(tmp_path, "a", {"x": 0.0, "y": 1.0, "z": 0.5})
    b = _write_run(tmp_path, "b", {"z": 0.5, "x": 1.0, "y": 1.0})

    output = paired.main(
        [
            "--a",
            str(a),
            "--b",
            str(b),
            "--metrics",
            "Recall@10",
            "AllEvidence@10",
            "--resamples",
            "100",
            "--json",
            str(tmp_path / "out.json"),
        ]
    )

    recall = output["metrics"]["Recall@10"]
    assert recall["difference"] == pytest.approx(100 / 3)
    assert (recall["improved"], recall["worsened"], recall["unchanged"]) == (1, 0, 2)
    assert output["metrics"]["AllEvidence@10"]["mean_b"] == pytest.approx(200 / 3)
    assert json.loads((tmp_path / "out.json").read_text()) == output


def test_different_question_sets_are_an_error(tmp_path):
    a = _write_run(tmp_path, "a", {"x": 0.0, "y": 1.0})
    b = _write_run(tmp_path, "b", {"y": 1.0, "z": 1.0, "w": 0.0})

    with pytest.raises(ValueError, match="a 多出 1 题，b 多出 2 题"):
        paired.main(["--a", str(a), "--b", str(b), "--metrics", "Recall@10"])


def test_empty_input_is_a_described_error():
    with pytest.raises(ValueError, match="没有逐题差值"):
        paired.bootstrap_interval([])
    with pytest.raises(ValueError, match="没有可比较的题"):
        paired.paired_summary([], [])
