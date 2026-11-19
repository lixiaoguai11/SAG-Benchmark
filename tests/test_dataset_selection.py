"""--datasets 的展开、--download 的下载范围、缺源文件时的报错。不联网。"""

import asyncio

import pytest

from scripts import run_sag2_benchmark as benchmark

PAPER = ["musique", "2wikimultihopqa", "hotpotqa"]


def parse(tmp_path, *extra):
    return benchmark.build_parser().parse_args(["--dataset-dir", str(tmp_path), *extra])


def touch_pair(directory, name):
    for suffix in (".json", "_corpus.json"):
        (directory / f"{name}{suffix}").write_text("[]")


def test_paper_expands_to_the_three_paper_datasets():
    assert benchmark.resolve_dataset_names(["paper"]) == PAPER
    assert list(benchmark.PAPER_DATASETS) == PAPER


def test_all_keeps_its_ten_datasets():
    names = benchmark.resolve_dataset_names(["all"])
    assert names == list(benchmark.DATASETS)
    assert len(names) == 10
    assert not set(names) & set(benchmark.OPT_IN_DATASETS)


def test_default_is_all(tmp_path):
    assert parse(tmp_path).datasets == ["all"]


def test_paper_combines_with_names_without_duplicates():
    assert benchmark.resolve_dataset_names(["musique", "paper", "crud_1doc"]) == [
        *PAPER,
        "crud_1doc",
    ]


def test_all_must_be_used_alone():
    with pytest.raises(ValueError, match="all must be used alone"):
        benchmark.resolve_dataset_names(["all", "musique"])


def test_every_non_paper_dataset_names_a_converter():
    non_paper = [
        name
        for name in (*benchmark.DATASETS, *benchmark.OPT_IN_DATASETS)
        if name not in benchmark.PAPER_DATASETS
    ]
    assert sorted(benchmark.DATASET_CONVERTERS) == sorted(non_paper)
    for script in set(benchmark.DATASET_CONVERTERS.values()):
        assert (benchmark.ROOT / script).is_file()


class FakeContent:
    async def iter_chunked(self, size):
        yield b"[]"


class FakeResponse:
    content = FakeContent()

    def raise_for_status(self):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeSession:
    urls: list[str] = []

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def get(self, url):
        FakeSession.urls.append(url)
        return FakeResponse()


@pytest.fixture
def fake_session(monkeypatch):
    FakeSession.urls = []
    monkeypatch.setattr(benchmark.aiohttp, "ClientSession", FakeSession)
    return FakeSession


def test_download_only_requests_upstream_datasets(tmp_path, fake_session):
    args = parse(tmp_path)
    names = [*benchmark.DATASETS, *benchmark.OPT_IN_DATASETS]
    asyncio.run(benchmark.download_missing(args, names))

    requested = sorted(url.rsplit("/", 1)[1] for url in fake_session.urls)
    assert requested == sorted(
        f"{name}{suffix}" for name in PAPER for suffix in (".json", "_corpus.json")
    )
    assert all(benchmark.DATA_RELEASE in url for url in fake_session.urls)
    assert sorted(path.name for path in tmp_path.iterdir()) == requested


def test_download_skips_files_already_present(tmp_path, fake_session):
    touch_pair(tmp_path, "musique")
    (tmp_path / "hotpotqa.json").write_text("[]")
    asyncio.run(benchmark.download_missing(parse(tmp_path), PAPER))

    assert sorted(url.rsplit("/", 1)[1] for url in fake_session.urls) == [
        "2wikimultihopqa.json",
        "2wikimultihopqa_corpus.json",
        "hotpotqa_corpus.json",
    ]


def test_download_opens_no_session_for_non_upstream_datasets(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("no network session expected")

    monkeypatch.setattr(benchmark.aiohttp, "ClientSession", forbidden)
    asyncio.run(benchmark.download_missing(parse(tmp_path), ["crud_1doc", "limit_small"]))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "name, script",
    [
        ("crud_1doc", "scripts/convert_crud_dataset.py"),
        ("crud_3docs", "scripts/convert_crud_dataset.py"),
        ("multidoc2dial", "scripts/convert_decisionrag_datasets.py"),
        ("conditionalqa", "scripts/convert_decisionrag_datasets.py"),
        ("mtrag_cloud", "scripts/convert_decisionrag_datasets.py"),
        ("naturalquestions", "scripts/convert_decisionrag_datasets.py"),
        ("limit_full", "scripts/convert_limit_dataset.py"),
        ("limit_small_synonyms", "scripts/convert_limit_dataset.py"),
    ],
)
def test_missing_converted_dataset_names_its_conversion_script(tmp_path, name, script):
    with pytest.raises(FileNotFoundError) as error:
        benchmark.check_source_files([name], tmp_path)
    message = str(error.value)
    assert script in message
    assert "docs/datasets.md" in message
    assert f"{name}.json" in message and f"{name}_corpus.json" in message


def test_missing_paper_dataset_points_to_download(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        benchmark.check_source_files(["musique"], tmp_path)
    message = str(error.value)
    assert "--download" in message
    assert "convert_" not in message


def test_present_files_pass_the_check(tmp_path):
    touch_pair(tmp_path, "musique")
    benchmark.check_source_files(["musique"], tmp_path)


def test_run_with_all_and_download_reports_converters_without_downloading_them(
    tmp_path, fake_session
):
    args = parse(tmp_path, "--download", "--index-only", "--output-dir", str(tmp_path / "out"))
    with pytest.raises(FileNotFoundError) as error:
        asyncio.run(benchmark.run(args))

    downloaded = {url.rsplit("/", 1)[1].split(".")[0].removesuffix("_corpus") for url in fake_session.urls}
    assert downloaded == set(PAPER)
    message = str(error.value)
    for script in ("convert_crud_dataset.py", "convert_decisionrag_datasets.py"):
        assert script in message
    assert "musique" not in message
    assert not (tmp_path / "out").exists()


def test_paper_download_index_only_touches_only_the_three(tmp_path, monkeypatch, fake_session):
    seen = []

    async def fake_run_dataset(name, args, client, suite):
        seen.append(name)
        return {"dataset": name}

    monkeypatch.setattr(benchmark, "run_dataset", fake_run_dataset)
    main_args = [
        "run_sag2_benchmark.py",
        "--datasets",
        "paper",
        "--download",
        "--index-only",
        "--dataset-dir",
        str(tmp_path / "data"),
        "--output-dir",
        str(tmp_path / "out"),
    ]
    monkeypatch.setattr(benchmark.sys, "argv", main_args)
    for name in ("OPENROUTER_API_KEY", "JEV_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    benchmark.main()

    assert seen == PAPER
    assert sorted(path.name for path in (tmp_path / "data").iterdir()) == sorted(
        f"{name}{suffix}" for name in PAPER for suffix in (".json", "_corpus.json")
    )
