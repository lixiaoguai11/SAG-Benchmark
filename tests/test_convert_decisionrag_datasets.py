"""Unit tests for the pure row-building functions in convert_decisionrag_datasets."""

import pytest

pytest.importorskip("pyarrow")

from scripts import convert_decisionrag_datasets as conv  # noqa: E402


def corpus_by_id(corpus):
    return {row["id"]: row for row in corpus}


def assert_gold_docs_match(corpus, questions):
    by_id = corpus_by_id(corpus)
    for q in questions:
        assert len(q["gold_ids"]) == len(q["gold_docs"])
        for gid, gdoc in zip(q["gold_ids"], q["gold_docs"]):
            row = by_id[gid]
            assert gdoc == f"{row['title']}\n{row['text']}"


# --------------------------------------------------------------------------- #
# multidoc2dial
# --------------------------------------------------------------------------- #

DOC_DATA = {
    "ssa": {
        "doc_a": {
            "title": "Doc A Title",
            "doc_id": "doc_a",
            "domain": "ssa",
            "doc_text": "ignored",
            "spans": {
                "1": {"id_sp": "1", "tag": "p", "text_sp": "  span A text  ", "id_sec": "t_0"},
            },
        },
    },
    "dmv": {
        "doc_b": {
            "title": "Doc B Title",
            "doc_id": "doc_b",
            "domain": "dmv",
            "doc_text": "ignored",
            "spans": {
                "2": {"id_sp": "2", "tag": "p", "text_sp": "span B text", "id_sec": "t_1"},
            },
        },
    },
}

DIAL_DATA = {
    "ssa": [
        {
            "dial_id": "dial_1",
            "turns": [
                {
                    "role": "user",
                    "turn_id": 1,
                    "utterance": "  question one?  ",
                    "references": [{"label": "precondition", "id_sp": "1", "doc_id": "doc_a"}],
                },
                {"role": "agent", "turn_id": 2, "utterance": "answer", "references": []},
            ],
        },
    ],
}


def test_multidoc2dial_rows_and_gold_docs():
    corpus = conv.build_multidoc2dial_corpus(DOC_DATA)
    assert len(corpus) == 2
    assert len({row["id"] for row in corpus}) == 2

    questions, missing, dropped = conv.build_multidoc2dial_questions(DIAL_DATA, corpus_by_id(corpus))
    assert missing == 0
    assert dropped == 0
    assert len(questions) == 1
    q = questions[0]
    assert q["id"] == "dial_1_1"
    assert q["question"] == "question one?"
    assert q["gold_ids"] == ["doc_a:1"]
    assert q["n_turns"] == 2
    assert_gold_docs_match(corpus, questions)


def test_multidoc2dial_skips_empty_span_and_drops_all_missing():
    doc_data = {
        "ssa": {
            "doc_a": {
                "title": "Doc A",
                "doc_id": "doc_a",
                "domain": "ssa",
                "doc_text": "ignored",
                "spans": {
                    "1": {"id_sp": "1", "tag": "p", "text_sp": "   ", "id_sec": "t_0"},
                    "2": {"id_sp": "2", "tag": "p", "text_sp": "kept", "id_sec": "t_1"},
                },
            },
        },
    }
    corpus = conv.build_multidoc2dial_corpus(doc_data)
    assert len(corpus) == 1
    assert corpus[0]["id"] == "doc_a:2"

    dial_data = {
        "ssa": [
            {
                "dial_id": "d",
                "turns": [
                    {
                        "role": "user",
                        "turn_id": 1,
                        "utterance": "q?",
                        # one reference to the skipped empty span, one to a kept span
                        "references": [
                            {"label": "x", "id_sp": "1", "doc_id": "doc_a"},
                            {"label": "x", "id_sp": "2", "doc_id": "doc_a"},
                        ],
                    },
                    {
                        "role": "user",
                        "turn_id": 2,
                        "utterance": "q2?",
                        # every reference points at the skipped span
                        "references": [{"label": "x", "id_sp": "1", "doc_id": "doc_a"}],
                    },
                ],
            },
        ],
    }
    questions, missing, dropped = conv.build_multidoc2dial_questions(dial_data, corpus_by_id(corpus))
    assert missing == 2
    assert dropped == 1
    assert len(questions) == 1
    assert questions[0]["gold_ids"] == ["doc_a:2"]


# --------------------------------------------------------------------------- #
# conditionalqa
# --------------------------------------------------------------------------- #

CONDITIONALQA_CORPUS_ROWS = [
    {"_id": "0-0", "text": "Overview paragraph", "title": "Doc X", "doc_id": "0", "paragraph_no": 0},
    {"_id": "0-1", "text": "Second paragraph", "title": "Doc X", "doc_id": "0", "paragraph_no": 1},
]

CONDITIONALQA_QUERY_ROWS = [
    {"_id": "q1", "text": "  first question?  "},
    {"_id": "q2", "text": "second question?"},
]

CONDITIONALQA_QREL_ROWS = [
    {"query_id": "q1", "corpus_id": "0-0", "score": 1},
    {"query_id": "q1", "corpus_id": "0-1", "score": 1},
    {"query_id": "q2", "corpus_id": "0-1", "score": 1},
    {"query_id": "q2", "corpus_id": "0-0", "score": 0},
]


def test_conditionalqa_rows_and_gold_docs():
    corpus = conv.build_conditionalqa_corpus(CONDITIONALQA_CORPUS_ROWS)
    assert len(corpus) == 2
    assert len({row["id"] for row in corpus}) == 2

    questions, missing = conv.build_conditionalqa_questions(
        CONDITIONALQA_QUERY_ROWS, CONDITIONALQA_QREL_ROWS, corpus_by_id(corpus)
    )
    assert missing == 0
    assert [q["id"] for q in questions] == ["q1", "q2"]
    by_qid = {q["id"]: q for q in questions}
    assert by_qid["q1"]["question"] == "first question?"
    assert by_qid["q1"]["gold_ids"] == ["0-0", "0-1"]
    assert by_qid["q2"]["gold_ids"] == ["0-1"]
    assert_gold_docs_match(corpus, questions)


# --------------------------------------------------------------------------- #
# mtrag
# --------------------------------------------------------------------------- #

MTRAG_CORPUS_ROWS = [
    {
        "_id": "id1",
        "url": "https://cloud.ibm.com/docs/CDN?topic=cdn-faq",
        "text": "passage one",
        "title": "",
    },
    {
        "_id": "id2",
        "url": "https://cloud.ibm.com/docs/VPC?topic=vpc-overview",
        "text": "passage two",
        "title": "Explicit Title",
    },
]

MTRAG_QUERY_ROWS = [
    {"_id": "mq1", "text": "|user|: does IBM offer document databases?\n|user|: and JSON objects?"},
    {"_id": "mq2", "text": "|user|: second question?"},
]

MTRAG_QREL_ROWS = [
    {"query_id": "mq1", "corpus_id": "id1", "score": 1},
    {"query_id": "mq2", "corpus_id": "id2", "score": 1},
]


def test_mtrag_rows_and_gold_docs():
    corpus = conv.build_mtrag_corpus(MTRAG_CORPUS_ROWS)
    assert len(corpus) == 2
    assert len({row["id"] for row in corpus}) == 2
    by_id = corpus_by_id(corpus)
    assert by_id["id1"]["title"] == "cdn-faq"
    assert by_id["id1"]["product"] == "CDN"
    assert by_id["id1"]["page"] == "cdn-faq"
    assert by_id["id2"]["title"] == "Explicit Title"

    questions, missing = conv.build_mtrag_questions(MTRAG_QUERY_ROWS, MTRAG_QREL_ROWS, by_id)
    assert missing == 0
    by_qid = {q["id"]: q for q in questions}
    assert by_qid["mq1"]["question"] == "does IBM offer document databases? and JSON objects?"
    assert "|user|:" not in by_qid["mq1"]["question"]
    assert by_qid["mq2"]["question"] == "second question?"
    assert_gold_docs_match(corpus, questions)


# --------------------------------------------------------------------------- #
# naturalquestions
# --------------------------------------------------------------------------- #

NQ_CORPUS_ROWS = [
    {"_id": "doc-0-0", "text": "para one", "title": "Doc One", "doc_id": "doc-0", "paragraph_no": "0"},
    {"_id": "doc-0-1", "text": "para two", "title": "Doc One", "doc_id": "doc-0", "paragraph_no": "1"},
]

NQ_QUERY_ROWS = [
    {"_id": "nq1", "text": "  first nq question?  "},
    {"_id": "nq2", "text": "second nq question?"},
]

NQ_QREL_ROWS = [
    {"query_id": "nq1", "corpus_id": "doc-0-0", "score": 1},
    {"query_id": "nq1", "corpus_id": "doc-0-1", "score": 1},
    {"query_id": "nq2", "corpus_id": "doc-0-1", "score": 1},
    {"query_id": "nq2", "corpus_id": "doc-0-0", "score": 0},
]


def test_naturalquestions_rows_and_gold_docs():
    corpus = [conv.build_naturalquestions_corpus_row(row) for row in NQ_CORPUS_ROWS]
    assert [row["id"] for row in corpus] == ["doc-0-0", "doc-0-1"]
    assert [row["paragraph_no"] for row in corpus] == ["0", "1"]

    gold_by_id = {row["id"]: {"title": row["title"], "text": row["text"]} for row in corpus}
    questions, missing = conv.build_naturalquestions_questions(
        NQ_QUERY_ROWS, NQ_QREL_ROWS, gold_by_id
    )
    assert missing == 0
    assert [q["id"] for q in questions] == ["nq1", "nq2"]
    by_qid = {q["id"]: q for q in questions}
    assert by_qid["nq1"]["question"] == "first nq question?"
    assert by_qid["nq1"]["gold_ids"] == ["doc-0-0", "doc-0-1"]
    assert by_qid["nq2"]["gold_ids"] == ["doc-0-1"]
    assert all(q["question_type"] == "nq" for q in questions)
    assert_gold_docs_match(corpus, questions)


def test_stream_naturalquestions_corpus_skips_empty_text(tmp_path):
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [
        {
            "_id": "a",
            "text": "para one",
            "title": "Doc One",
            "doc_id": "d",
            "paragraph_no": "0",
        },
        {
            "_id": "b",
            "text": "   ",
            "title": "Doc One",
            "doc_id": "d",
            "paragraph_no": "1",
        },
        {
            "_id": "c",
            "text": "para three",
            "title": "Doc One",
            "doc_id": "d",
            "paragraph_no": "2",
        },
    ]
    source = tmp_path / "corpus.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source)
    out = tmp_path / "corpus.json"

    written, skipped = conv._stream_naturalquestions_corpus(source, out)

    assert (written, skipped) == (2, 1)
    assert [row["id"] for row in json.loads(out.read_text(encoding="utf-8"))] == ["a", "c"]


def test_naturalquestions_empty_title_raises():
    row = {"_id": "x", "text": "t", "title": "", "doc_id": "d", "paragraph_no": "0"}
    with pytest.raises(ValueError):
        conv.build_naturalquestions_corpus_row(row)


def test_naturalquestions_split_paths(tmp_path):
    raw_dir = tmp_path / "nq"
    test_paths = conv.naturalquestions_paths(raw_dir, "test")
    assert test_paths["corpus"].name == "0000.parquet"
    assert test_paths["queries"].name == "test.parquet"
    assert test_paths["qrels"].name == "test.parquet"
    dev_paths = conv.naturalquestions_paths(raw_dir, "dev")
    assert dev_paths["queries"].name == "dev.parquet"
    assert dev_paths["qrels"].name == "dev.parquet"


def test_strip_user_turns_prefix():
    assert conv.strip_user_turns("|user|: hello\n|user|: world") == "hello world"
    assert conv.strip_user_turns("|user|:only one") == "only one"
    assert conv.strip_user_turns("plain line\n|user|: turned") == "plain line turned"


def test_unknown_gold_detection_raises():
    by_id = {"0-0": {"title": "Doc X", "text": "Overview paragraph"}}
    with pytest.raises(ValueError):
        conv.gold_docs_from_ids(["0-0", "not-in-corpus"], by_id)


def test_write_dataset_writes_nothing_when_gold_ids_are_missing(tmp_path):
    corpus = [{"id": "a", "title": "T", "text": "x"}]
    questions = [{"id": "q", "question": "?", "gold_ids": ["a"], "gold_docs": ["T\nx"]}]

    with pytest.raises(SystemExit, match="no files were written"):
        conv.write_dataset("demo", corpus, questions, 2, tmp_path / "out")
    assert not (tmp_path / "out").exists()

    conv.write_dataset("demo", corpus, questions, 0, tmp_path / "out")
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == [
        "demo.json",
        "demo_corpus.json",
    ]


def _write_naturalquestions_raw(raw_root, corpus_rows, qrel_rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw_dir = raw_root / "dapr" / "NaturalQuestions"
    for name, rows in (("corpus/0000", corpus_rows), ("queries/test", NQ_QUERY_ROWS), ("qrels/test", qrel_rows)):
        path = raw_dir / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path)


def test_naturalquestions_title_whitespace_is_stripped_on_both_sides(tmp_path):
    import json

    corpus_rows = [{**row, "title": f"  {row['title']}\t"} for row in NQ_CORPUS_ROWS]
    assert conv.build_naturalquestions_corpus_row(corpus_rows[0])["title"] == "Doc One"
    _write_naturalquestions_raw(tmp_path / "raw", corpus_rows, NQ_QREL_ROWS)

    conv.convert_naturalquestions(tmp_path / "raw", tmp_path / "out")

    corpus = json.loads((tmp_path / "out" / "naturalquestions_corpus.json").read_text("utf-8"))
    questions = json.loads((tmp_path / "out" / "naturalquestions.json").read_text("utf-8"))
    assert [row["title"] for row in corpus] == ["Doc One", "Doc One"]
    assert questions[0]["gold_docs"] == ["Doc One\npara one", "Doc One\npara two"]
    assert_gold_docs_match(corpus, questions)


def test_naturalquestions_missing_gold_leaves_no_usable_files(tmp_path):
    qrels = [*NQ_QREL_ROWS, {"query_id": "nq2", "corpus_id": "absent", "score": 1}]
    _write_naturalquestions_raw(tmp_path / "raw", NQ_CORPUS_ROWS, qrels)

    with pytest.raises(SystemExit, match="corpus file was deleted"):
        conv.convert_naturalquestions(tmp_path / "raw", tmp_path / "out")

    assert not (tmp_path / "out" / "naturalquestions.json").exists()
    assert not (tmp_path / "out" / "naturalquestions_corpus.json").exists()
