"""materialize_enterprise_tier：把一档的 corpus.parquet 展开成建索引要读的目录。"""

import hashlib
import json

import pytest

pytest.importorskip("pyarrow")

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import materialize_enterprise_tier as materialize  # noqa: E402

TEXTS = ("First body.\n", "第二篇，含中文与 emoji 之外的多字节字符：é。", "")
QUESTIONS = '{"id":"qst_0001","expected_doc_ids":["dsid_a"]}\n{"id":"qst_0002"}\n'


def rows():
    return [
        {
            "position": position,
            "dsid": f"dsid_{name}",
            "title": f"Title {name}",
            "filename": f"dsid_{name}__title-{name}.txt",
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
        for position, (name, text) in enumerate(zip("abc", TEXTS))
    ]


def write_inputs(tmp_path, records):
    schema = pa.schema(
        [
            ("position", pa.int32()),
            ("dsid", pa.string()),
            ("title", pa.string()),
            ("filename", pa.string()),
            ("text", pa.string()),
            ("sha256", pa.string()),
        ]
    )
    parquet = tmp_path / "corpus.parquet"
    pq.write_table(pa.Table.from_pylist(records, schema=schema), parquet)
    questions = tmp_path / "questions.jsonl"
    questions.write_text(QUESTIONS, encoding="utf-8")
    return parquet, questions


def run(tmp_path, records):
    parquet, questions = write_inputs(tmp_path, records)
    out_dir = tmp_path / "tier"
    code = materialize.main(
        ["--parquet", str(parquet), "--questions", str(questions), "--out-dir", str(out_dir)]
    )
    return code, out_dir


def test_writes_documents_manifest_and_questions(tmp_path, capsys):
    records = rows()
    code, out_dir = run(tmp_path, records)

    assert code == 0
    assert sorted(path.name for path in (out_dir / "documents").iterdir()) == [
        row["filename"] for row in records
    ]
    for row in records:
        assert (out_dir / "documents" / row["filename"]).read_bytes() == row["text"].encode()
    manifest = (out_dir / "documents.jsonl").read_text(encoding="utf-8")
    assert manifest == "".join(
        json.dumps(
            {"dsid": row["dsid"], "path": row["filename"], "sha256": row["sha256"]},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
        for row in records
    )
    assert (out_dir / "questions.jsonl").read_text(encoding="utf-8") == QUESTIONS
    printed = capsys.readouterr().out
    assert "写出 3 篇文档" in printed
    assert (
        f"python scripts/build_enterprise_index.py --dataset-dir {out_dir} "
        f"--documents-jsonl {out_dir / 'documents.jsonl'}"
    ) in printed


def test_non_ascii_filename_is_written_unescaped(tmp_path):
    records = rows()
    records[1]["filename"] = "dsid_b__标题.txt"
    _, out_dir = run(tmp_path, records)

    lines = (out_dir / "documents.jsonl").read_text(encoding="utf-8").splitlines()
    assert '"path":"dsid_b__标题.txt"' in lines[1]
    assert (out_dir / "documents" / "dsid_b__标题.txt").is_file()


def failure(tmp_path, capsys, records):
    with pytest.raises(SystemExit) as caught:
        run(tmp_path, records)
    assert caught.value.code == 1
    return capsys.readouterr().err


def test_sha256_mismatch_is_an_error(tmp_path, capsys):
    records = rows()
    records[1]["sha256"] = "0" * 64

    message = failure(tmp_path, capsys, records)

    assert "dsid_b" in message and "sha256" in message and "不符" in message


@pytest.mark.parametrize("filename", ["sub/dsid_b__x.txt", "..\\dsid_b__x.txt", ".."])
def test_filename_with_a_path_separator_is_an_error(tmp_path, capsys, filename):
    records = rows()
    records[1]["filename"] = filename

    assert "filename 不是单个文件名" in failure(tmp_path, capsys, records)
    assert not (tmp_path / "dsid_b__x.txt").exists()


def test_duplicate_dsid_is_an_error(tmp_path, capsys):
    records = rows()
    records[2]["dsid"] = records[0]["dsid"]
    records[2]["filename"] = "dsid_a__title-c.txt"

    assert "dsid 重复：dsid_a" in failure(tmp_path, capsys, records)


def test_missing_pyarrow_names_the_install_command(tmp_path, monkeypatch):
    import builtins

    original = builtins.__import__

    def without_pyarrow(name, *args, **kwargs):
        if name.startswith("pyarrow"):
            raise ImportError(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_pyarrow)
    with pytest.raises(RuntimeError, match="uv sync --extra parquet"):
        materialize.open_parquet(tmp_path / "corpus.parquet")


def _null_text(records):
    records[2]["text"] = None


def _wrong_prefix(records):
    records[2]["filename"] = "dsid_other__title-c.txt"


def _duplicate_filename(records):
    records[2]["dsid"] = "dsid_b"
    records[2]["filename"] = records[1]["filename"]


def _position_not_increasing(records):
    records[2]["position"] = records[1]["position"]


def _bad_sha256(records):
    records[2]["sha256"] = "0" * 64


@pytest.mark.parametrize(
    "damage,expected",
    [
        (_null_text, "dsid_c 的 text 是空值"),
        (_wrong_prefix, "filename 不以「dsid_c__」开头"),
        (_duplicate_filename, "重复"),
        (_position_not_increasing, "position 没有逐行递增"),
        (_bad_sha256, "不符"),
    ],
)
def test_a_bad_last_row_is_reported_before_any_file_is_written(
    tmp_path, capsys, damage, expected
):
    records = rows()
    damage(records)

    assert expected in failure(tmp_path, capsys, records)
    assert not (tmp_path / "tier").exists()
