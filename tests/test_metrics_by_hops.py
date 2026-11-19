"""metrics_by_hops：按题目 id 前缀的跳数拆分 Recall@k。"""

import json

import pytest

import metrics_by_hops as by_hops

IDS = ["2hop__1_2", "2hop__3_4", "3hop1__5_6_7", "4hop2__8_9_10_11"]


def _dataset(root, ids=IDS, name="musique"):
    directory = root / "dataset"
    directory.mkdir(exist_ok=True)
    (directory / f"{name}.json").write_text(
        json.dumps([{"id": sample_id, "question": "q"} for sample_id in ids]), encoding="utf-8"
    )
    return directory


def _write_run(root, name, values, dataset="musique"):
    directory = root / name / dataset
    directory.mkdir(parents=True)
    rows = [
        {
            "question_index": index,
            "dataset_sample_id": sample_id,
            "metrics": {"Recall@5": value / 2, "Recall@10": value},
        }
        for index, (sample_id, value) in enumerate(values.items())
    ]
    (directory / "details.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return root / name


def test_hops_come_from_the_id_prefix():
    assert by_hops.hops_from_id("2hop__1_2") == 2
    assert by_hops.hops_from_id("3hop1__5_6_7") == 3
    assert by_hops.hops_from_id("4hop3__1") == 4
    assert by_hops.hops_from_id("5a8b57f25542995d1e6f1371") is None


def test_single_run_is_split_by_hops(tmp_path):
    dataset_dir = _dataset(tmp_path)
    run = _write_run(tmp_path, "run", dict(zip(IDS, [1.0, 0.5, 0.0, 1.0])))

    output = by_hops.main(
        [str(run), "--dataset-dir", str(dataset_dir), "--k", "5", "10", "--resamples", "50"]
    )

    table = output["runs"][0]
    assert list(table) == ["2", "3", "4", "all"]
    assert table["2"] == {"questions": 2, "Recall@5": 37.5, "Recall@10": 75.0}
    assert table["3"]["Recall@10"] == 0.0
    assert table["4"]["Recall@10"] == 100.0
    assert table["all"]["questions"] == 4
    assert table["all"]["Recall@10"] == pytest.approx(62.5)
    assert "paired_difference" not in output


def test_two_runs_add_paired_difference_per_hop(tmp_path):
    dataset_dir = _dataset(tmp_path)
    first = _write_run(tmp_path, "first", dict(zip(IDS, [1.0, 0.5, 0.0, 1.0])))
    second = _write_run(tmp_path, "second", dict(zip(IDS, [1.0, 1.0, 1.0, 0.5])))

    output = by_hops.main(
        [
            str(first),
            str(second),
            "--dataset-dir",
            str(dataset_dir),
            "--resamples",
            "100",
            "--json",
            str(tmp_path / "hops.json"),
        ]
    )

    difference = output["paired_difference"]
    assert difference["2"]["Recall@10"]["questions"] == 2
    assert difference["2"]["Recall@10"]["difference"] == pytest.approx(25.0)
    assert difference["3"]["Recall@10"]["difference"] == pytest.approx(100.0)
    assert difference["4"]["Recall@10"]["worsened"] == 1
    assert difference["all"]["Recall@10"]["difference"] == pytest.approx(25.0)
    assert json.loads((tmp_path / "hops.json").read_text()) == output


def test_dataset_without_hop_prefix_is_an_error(tmp_path):
    dataset_dir = _dataset(tmp_path, ids=["5a8b57f2", "5a8c7595"], name="hotpotqa")

    with pytest.raises(ValueError, match="读不出跳数"):
        by_hops.load_hops("hotpotqa", dataset_dir)


def test_question_missing_from_the_question_file_is_an_error(tmp_path):
    hops = by_hops.load_hops("musique", _dataset(tmp_path))

    with pytest.raises(ValueError, match="不在题目文件里"):
        by_hops.group_by_hops({"2hop__unknown": {}}, hops)


def test_empty_run_is_a_described_error():
    with pytest.raises(ValueError, match="第 1 个运行"):
        by_hops.split_by_hops([{}], {"2hop__a": 2})
