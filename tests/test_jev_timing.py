"""jev_timing：实测值的读取与按输入 token 数的换算。"""

import json
from datetime import datetime, timedelta, timezone

import pytest

import jev_timing


def test_formula_reproduces_the_documented_numbers():
    result = jev_timing.converted_times(103031322, 2999, 1000, local_median=0.049)

    assert round(result["jev_per_question_s"], 2) == 1.42
    assert round(result["jev_batch_s"], 2) == 142.43
    assert round(result["end_to_end_per_question_s"], 2) == 1.47
    assert round(result["end_to_end_batch_s"], 1) == 147.3


def test_line_passes_through_the_two_measured_points():
    assert jev_timing.request_mean_ms(21499.7) == pytest.approx(394.6933, abs=0.01)
    assert jev_timing.request_mean_ms(37738.7) == pytest.approx(496.0368, abs=0.01)


def test_standard_deviation_has_a_floor():
    assert jev_timing.request_std_ms(10000) == pytest.approx(309.7907 - 77.1606)
    assert jev_timing.request_std_ms(60000) == 30.0


def test_formula_command_accepts_other_coefficients(tmp_path, capsys):
    output = jev_timing.main(
        [
            "formula",
            "--input-tokens",
            "1000",
            "--requests",
            "4",
            "--questions",
            "2",
            "--slope",
            "1",
            "--intercept",
            "250",
            "--concurrency",
            "4",
            "--local-median",
            "0.5",
            "--request-tokens",
            "100",
            "--json",
            str(tmp_path / "formula.json"),
        ]
    )

    assert output["jev_per_question_s"] == pytest.approx(1.0)
    assert output["jev_batch_s"] == pytest.approx(0.5)
    assert output["end_to_end_per_question_s"] == pytest.approx(1.5)
    assert output["end_to_end_batch_s"] == pytest.approx(0.75)
    assert output["request_mean_ms"] == pytest.approx(350.0)
    assert json.loads((tmp_path / "formula.json").read_text()) == output
    assert "换算整批 JEV 耗时" in capsys.readouterr().out


def test_formula_without_local_median_has_no_end_to_end_values():
    result = jev_timing.converted_times(1000, 1, 1)

    assert "end_to_end_per_question_s" not in result
    assert "end_to_end_batch_s" not in result


def _musique_run(root, *, wall=4.0):
    directory = root / "run" / "musique"
    directory.mkdir(parents=True)
    rows = [
        {
            "question_index": 0,
            "dataset_sample_id": "a",
            "elapsed_ms": 2000,
            "jev_usage": {
                "requests": 2,
                "input_tokens": 3000,
                "batches": [{"hop": 0, "input_tokens": 1000}, {"hop": 1, "input_tokens": 2000}],
            },
        },
        {
            "question_index": 1,
            "dataset_sample_id": "b",
            "elapsed_ms": 6000,
            "jev_usage": {
                "requests": 1,
                "input_tokens": 5000,
                "batches": [{"hop": 0, "input_tokens": 5000}],
            },
        },
        {
            "question_index": 2,
            "dataset_sample_id": "c",
            "elapsed_ms": 4000,
            "jev_usage": {"requests": 0, "input_tokens": 0, "batches": []},
        },
    ]
    (directory / "details.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    (directory / "metrics.json").write_text(
        json.dumps({"wall_seconds_this_invocation": wall}), encoding="utf-8"
    )
    return root / "run"


def test_musique_measured_and_converted_values(tmp_path):
    run = _musique_run(tmp_path)

    (output,) = jev_timing.main(["musique", str(run), "--local-median", "0.1"])

    assert output["questions"] == 3
    assert output["requests"] == 3
    assert output["input_tokens"] == 8000
    assert output["measured_per_question_mean_s"] == pytest.approx(4.0)
    assert output["measured_per_question_median_s"] == pytest.approx(4.0)
    assert output["measured_wall_last_invocation_s"] == 4.0
    assert output["implied_concurrency"] == pytest.approx(3.0)
    total = (0.00624075 * 8000 + 260.519 * 3) / 1000
    assert output["jev_per_question_s"] == pytest.approx(total / 3)
    assert output["jev_batch_s"] == pytest.approx(total / 10)
    assert output["end_to_end_per_question_s"] == pytest.approx(total / 3 + 0.1)
    assert output["end_to_end_batch_s"] == pytest.approx(total / 10 + 0.1 * 3 / 10)


def test_musique_without_metrics_file_has_no_wall_clock(tmp_path):
    run = _musique_run(tmp_path)
    (run / "musique" / "metrics.json").unlink()

    measured = jev_timing.musique_run(run)

    assert measured["measured_wall_last_invocation_s"] is None
    assert measured["implied_concurrency"] is None


START = datetime.fromtimestamp(0, tz=timezone.utc)


def _attempt(path, status, seconds, finished_offset):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "status": status,
                "seconds": seconds,
                "finished_at": (START + timedelta(seconds=finished_offset)).isoformat(),
            }
        ),
        encoding="utf-8",
    )


def _enterprise_dir(root, name, questions):
    """questions: {题号: (elapsed_ms, [每个 round 的 [(status, seconds, finished_offset)]], tokens)}"""
    directory = root / name
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps({"concurrency": 10}), encoding="utf-8")
    for question_id, (elapsed_ms, rounds, tokens) in questions.items():
        (directory / f"{question_id}.json").write_text(
            json.dumps(
                {
                    "question_id": question_id,
                    "elapsed_ms": elapsed_ms,
                    "jev_usage": {
                        "batches": [{"hop": hop, "input_tokens": t} for hop, t in enumerate(tokens)]
                    },
                }
            ),
            encoding="utf-8",
        )
        for number, attempts in enumerate(rounds, start=1):
            for position, attempt in enumerate(attempts, start=1):
                _attempt(
                    directory
                    / "requests"
                    / question_id
                    / f"round_{number}"
                    / f"attempt_{position:05d}.json",
                    *attempt,
                )
    return directory


def test_enterprise_directories_are_combined(tmp_path):
    labeled = _enterprise_dir(
        tmp_path,
        "evaluation",
        {
            # 两个成功请求 2 s + 3 s，本地步骤 0.5 s。
            "qst_0001": (5500, [[(200, 2.0, 2.0)], [(200, 3.0, 5.5)]], [1000, 2000]),
            # 一次失败 1 s 落在 elapsed 内，本地步骤 4.0 − 2.5 − 1.0 = 0.5 s；
            # 同一 round 两个 200 时取最后一个（2.5 s）。
            "qst_0002": (
                4000,
                [[("TimeoutError", 1.0, 3.0), (200, 9.0, 12.0), (200, 2.5, 14.5)]],
                [4000],
            ),
            # 失败尝试 9 s 超出 elapsed，只减成功请求：3.0 − 2.0 = 1.0 s。
            "qst_0003": (3000, [[(500, 9.0, 20.0), (200, 2.0, 22.0)]], [3000]),
        },
    )
    (labeled / "qst_0009.error.json").write_text("{}", encoding="utf-8")
    unlabeled = _enterprise_dir(
        tmp_path, "evaluation_unlabeled", {"qst_0471": (1200, [[(200, 1.0, 101.0)]], [500])}
    )

    output = jev_timing.main(["enterprise", str(labeled), str(unlabeled)])

    assert output["questions"] == 4
    assert output["requests"] == 5
    assert output["successful_http_rounds"] == 5
    assert output["input_tokens"] == 10500
    assert output["measured_jev_request_per_question_mean_s"] == pytest.approx(
        (5.0 + 2.5 + 2.0 + 1.0) / 4
    )
    assert output["measured_per_question_mean_s"] == pytest.approx((5.5 + 4.0 + 3.0 + 1.2) / 4)
    # 第一个目录：最早开始于 0 s（2.0 − 2.0），最晚结束于 22 s；第二个目录跨度 1 s。
    assert output["measured_wall_s"] == pytest.approx(23.0)
    assert output["failed_attempt_seconds"] == pytest.approx(10.0)
    # 只有 qst_0003 的请求秒数（2 + 9）超过它的 elapsed（3）。
    assert output["questions_requests_exceed_elapsed"] == 1
    # 各题本地步骤 0.5、0.5、1.0、0.2，中位数 0.5。
    assert output["local_median_s"] == pytest.approx(0.5)
    total = (0.00624075 * 10500 + 260.519 * 5) / 1000
    assert output["jev_per_question_s"] == pytest.approx(total / 4)
    assert output["jev_batch_s"] == pytest.approx(total / 10)
    assert output["end_to_end_per_question_s"] == pytest.approx(total / 4 + 0.5)
    assert output["end_to_end_batch_s"] == pytest.approx(total / 10 + 0.5 * 4 / 10)
    assert [item["run_concurrency"] for item in output["directories"]] == [10, 10]


def test_enterprise_same_question_in_two_directories_is_an_error(tmp_path):
    first = _enterprise_dir(tmp_path, "one", {"qst_0001": (1000, [[(200, 0.5, 1.0)]], [10])})
    second = _enterprise_dir(tmp_path, "two", {"qst_0001": (1000, [[(200, 0.5, 1.0)]], [10])})

    with pytest.raises(ValueError, match="多个评测目录"):
        jev_timing.enterprise_measured([first, second])


def test_enterprise_directory_without_requests_is_an_error(tmp_path):
    directory = tmp_path / "evaluation"
    directory.mkdir()
    (directory / "qst_0001.json").write_text(
        json.dumps({"question_id": "qst_0001", "elapsed_ms": 1}), encoding="utf-8"
    )

    with pytest.raises(FileNotFoundError, match="requests"):
        jev_timing.enterprise_directory(directory)
