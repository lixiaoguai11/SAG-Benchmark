"""convert_crud_dataset.py：空标题的补法，以及行数校验与 --skip-row-check。"""

import json

import pytest

from scripts import convert_crud_dataset as conv


def write_source(directory):
    corpus = [
        {"title": "", "text": "第一篇正文" * 20},
        {"title": "已有标题", "text": "第二篇正文"},
    ]
    (directory / "crud_corpus.json").write_text(json.dumps(corpus, ensure_ascii=False))
    for name in conv.SPLITS:
        sample = {
            "id": f"{name}-0",
            "question": " 问题 ",
            "answer": ["答案"],
            "answerable": True,
            "paragraphs": [{"title": "news1", "paragraph_text": "第二篇正文"}],
        }
        (directory / f"{name}.json").write_text(json.dumps([sample], ensure_ascii=False))
    return corpus


def test_row_check_rejects_other_corpus_and_names_the_switch(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "dest"
    source.mkdir()
    write_source(source)

    with pytest.raises(ValueError) as error:
        conv.main(["--source", str(source), "--dest", str(dest)])

    message = str(error.value)
    assert "--skip-row-check" in message
    assert "86,834" in message
    assert "原 SAG 项目" in message
    assert not (dest / conv.CANONICAL_CORPUS).exists()


def test_skip_row_check_converts_a_different_corpus(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "dest"
    source.mkdir()
    corpus = write_source(source)

    conv.main(["--source", str(source), "--dest", str(dest), "--skip-row-check"])

    written = json.loads((dest / conv.CANONICAL_CORPUS).read_text(encoding="utf-8"))
    assert [row["title"] for row in written] == [corpus[0]["text"][:40], "已有标题"]
    for name in conv.SPLITS:
        questions = json.loads((dest / f"{name}.json").read_text(encoding="utf-8"))
        assert questions[0]["question"] == "问题"
        assert json.loads((dest / f"{name}_corpus.json").read_text(encoding="utf-8")) == written
    assert (dest / "crud_2docs_corpus.json").is_symlink()


def test_skip_row_check_defaults_to_off():
    args = conv.build_parser().parse_args(["--source", "x"])
    assert args.skip_row_check is False
