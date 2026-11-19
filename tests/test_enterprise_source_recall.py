"""enterprise_source_recall：按标准证据文档来源分类的文档级与片段级召回。"""

import json

import pytest

import enterprise_source_recall as source_recall

# 索引里的文档编号 -> 文档 id。
MANIFEST = {1: "d_chat", 2: "d_prose", 3: "d_git", 4: "d_other", 5: "d_noise"}
DOCUMENT_SOURCES = {
    "d_chat": "slack",
    "d_prose": "jira",
    "d_git": "github",
    "d_other": "gmail",
    "d_noise": "confluence",
}


def _question(question_id, gold, *, bm25_documents, sag2_documents):
    """bm25_documents / sag2_documents：按名次排列的片段所属文档编号（片段不去重）。"""
    bm25_ids = list(range(100, 100 + len(bm25_documents)))
    extra_documents = list(sag2_documents)
    extra_ids = list(range(200, 200 + len(extra_documents)))

    def unique(documents):
        return [
            {"document_id": d, "source_id": MANIFEST[d]} for d in dict.fromkeys(documents)
        ][:10]

    return {
        "question_id": question_id,
        "gold_document_ids": gold,
        "candidates": unique(sag2_documents),
        "baseline": unique(bm25_documents),
        "trace": [
            {
                "stage": "bm25",
                "hop": 0,
                "candidate_ids": bm25_ids,
                "candidate_document_ids": bm25_documents,
            },
            {"stage": "jev", "hop": 0, "scores": [{"id": i, "score": 0.5} for i in bm25_ids]},
            {
                "stage": "expansion",
                "hop": 1,
                "candidate_ids": extra_ids,
                "candidate_document_ids": extra_documents,
            },
            {"stage": "jev", "hop": 1, "scores": [{"id": i, "score": 0.9} for i in extra_ids]},
        ],
    }


QUESTIONS = [
    # chat：gold 一篇，BM25 第 3 个片段才命中，SAG2 第 1 个片段命中。
    _question("q_chat", ["d_chat"], bm25_documents=[5, 5, 1], sag2_documents=[1, 5]),
    # prose：两种方法都在第 1 个片段命中。
    _question("q_prose", ["d_prose"], bm25_documents=[2, 5], sag2_documents=[2, 2]),
    # github：gold 两篇（github + slack），BM25 只命中一篇。
    _question(
        "q_git", ["d_git", "d_chat"], bm25_documents=[3, 3, 5], sag2_documents=[3, 5, 1]
    ),
    # mixed：gold 两篇（jira + gmail），SAG2 前两个片段是同一篇文档。
    _question(
        "q_mixed", ["d_prose", "d_other"], bm25_documents=[5, 2, 4], sag2_documents=[2, 2, 4]
    ),
    # 没有标准证据文档的题不计入。
    _question("q_unlabeled", [], bm25_documents=[5], sag2_documents=[5]),
]
QUESTION_SOURCES = {
    "q_chat": ["slack"],
    "q_prose": ["jira"],
    "q_git": ["github", "slack"],
    "q_mixed": ["jira", "gmail"],
    "q_unlabeled": [],
}


def test_classification_rules():
    assert source_recall.classify({"slack", "gmail", "fireflies"}) == "chat"
    assert source_recall.classify({"confluence", "hubspot"}) == "prose"
    assert source_recall.classify({"github"}) == "github"
    assert source_recall.classify({"github", "slack"}) == "github"
    assert source_recall.classify({"slack", "jira"}) == "mixed"
    assert source_recall.classify({"slack", "other"}) == "mixed"


def test_chunk_rankings_follow_the_trace():
    rankings = source_recall.chunk_rankings(QUESTIONS[0]["trace"])

    assert rankings == {"bm25": [5, 5, 1], "sag2": [1, 5]}


def test_document_and_chunk_level_recall_per_category():
    result = source_recall.source_recall(
        QUESTIONS, question_sources=QUESTION_SOURCES, manifest=MANIFEST
    )

    assert result["labeled_questions"] == 4
    assert result["unlabeled_questions_skipped"] == 1
    categories = result["categories"]
    assert [categories[name]["questions"] for name in ("chat", "prose", "github", "mixed")] == [
        1,
        1,
        1,
        1,
    ]
    assert categories["chat"]["bm25"] == {
        "doc_Recall@10": 1.0,
        "chunk_Recall@1": 0.0,
        "chunk_Recall@2": 0.0,
        "chunk_Recall@5": 1.0,
        "chunk_Recall@10": 1.0,
    }
    assert categories["chat"]["sag2"]["chunk_Recall@1"] == 1.0
    assert categories["github"]["bm25"]["doc_Recall@10"] == 0.5
    assert categories["github"]["sag2"]["chunk_Recall@2"] == 0.5
    assert categories["github"]["sag2"]["chunk_Recall@5"] == 1.0
    # 片段级不去重：前两个片段同属一篇文档，R@2 仍是 0.5；文档级去重后两篇都在前 10。
    assert categories["mixed"]["sag2"]["chunk_Recall@2"] == 0.5
    assert categories["mixed"]["sag2"]["chunk_Recall@5"] == 1.0
    assert categories["mixed"]["sag2"]["doc_Recall@10"] == 1.0
    assert categories["all"]["questions"] == 4
    assert categories["all"]["bm25"]["chunk_Recall@1"] == pytest.approx((0 + 1 + 0.5 + 0) / 4)
    assert categories["all"]["bm25"]["doc_Recall@10"] == pytest.approx((1 + 1 + 0.5 + 1) / 4)


def test_document_sources_classify_each_gold_document():
    sources = dict(DOCUMENT_SOURCES)
    del sources["d_other"]

    result = source_recall.source_recall(QUESTIONS, document_sources=sources)

    assert result["source_field"] == "document_sources"
    assert result["gold_documents_without_source"] == 1
    assert result["chunk_level"] is False
    assert result["categories"]["mixed"]["questions"] == 1
    assert list(result["categories"]["chat"]["sag2"]) == ["doc_Recall@10"]


def test_command_reads_the_evaluation_directory(tmp_path, capsys):
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    for question in QUESTIONS:
        (evaluation / f"qst_{question['question_id']}.json").write_text(
            json.dumps(question), encoding="utf-8"
        )
    (evaluation / "qst_broken.error.json").write_text("{}", encoding="utf-8")
    (evaluation / "questions.json").write_text(
        json.dumps(
            [{"question_id": key, "source_types": value} for key, value in QUESTION_SOURCES.items()]
        ),
        encoding="utf-8",
    )
    index = tmp_path / "index"
    index.mkdir()
    (index / "summary.json").write_text("{}", encoding="utf-8")
    (index / "documents.jsonl").write_text(
        "".join(
            json.dumps({"document_id": key, "source_id": value}) + "\n"
            for key, value in MANIFEST.items()
        ),
        encoding="utf-8",
    )

    output = source_recall.main(
        [
            str(evaluation),
            "--index-summary",
            str(index / "summary.json"),
            "--json",
            str(tmp_path / "out.json"),
        ]
    )

    assert output["source_field"] == "source_types"
    assert output["categories"]["all"]["sag2"]["chunk_Recall@10"] == 1.0
    assert json.loads((tmp_path / "out.json").read_text()) == output
    assert "chunk_Recall@10" in capsys.readouterr().out

    doc_sources = tmp_path / "sources.jsonl"
    doc_sources.write_text(
        "".join(
            json.dumps({"dsid": key, "source": value}) + "\n"
            for key, value in DOCUMENT_SOURCES.items()
        ),
        encoding="utf-8",
    )
    by_document = source_recall.main([str(evaluation), "--doc-sources", str(doc_sources)])
    assert by_document["categories"]["github"]["questions"] == 1
    assert "只输出文档级" in capsys.readouterr().out


def test_missing_source_information_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="至少给一个"):
        source_recall.source_recall(QUESTIONS)

    path = tmp_path / "questions.json"
    path.write_text(json.dumps([{"question_id": "q"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="source_types"):
        source_recall.load_question_sources(path)


def test_load_manifest_reads_both_manifest_formats(tmp_path):
    index_manifest = tmp_path / "documents.jsonl"
    index_manifest.write_text(
        "".join(
            json.dumps({"document_id": key, "source_id": value, "path": "p", "sha256": "s"}) + "\n"
            for key, value in MANIFEST.items()
        ),
        encoding="utf-8",
    )
    build_manifest = tmp_path / "tier.jsonl"
    build_manifest.write_text(
        "".join(
            json.dumps({"dsid": value, "path": f"{value}__t.txt", "sha256": "s"}) + "\n"
            for value in MANIFEST.values()
        ),
        encoding="utf-8",
    )

    assert source_recall.load_manifest(index_manifest) == MANIFEST
    assert source_recall.load_manifest(build_manifest) == MANIFEST

    broken = tmp_path / "broken.jsonl"
    broken.write_text(json.dumps({"path": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="第 1 行"):
        source_recall.load_manifest(broken)


def test_manifest_path_prefers_sibling_then_recorded_file(tmp_path):
    recorded = tmp_path / "tier.jsonl"
    recorded.write_text(json.dumps({"dsid": "d_chat", "path": "p", "sha256": "s"}) + "\n")
    index = tmp_path / "index"
    index.mkdir()
    summary = index / "summary.json"
    summary.write_text(json.dumps({"documents_manifest": str(recorded)}), encoding="utf-8")

    assert source_recall.manifest_path(summary) == recorded
    assert source_recall.load_manifest(source_recall.manifest_path(summary)) == {1: "d_chat"}

    sibling = index / "documents.jsonl"
    sibling.write_text(json.dumps({"document_id": 1, "source_id": "d_chat"}) + "\n")
    assert source_recall.manifest_path(summary) == sibling

    sibling.unlink()
    recorded.unlink()
    with pytest.raises(FileNotFoundError, match="--documents-manifest"):
        source_recall.manifest_path(summary)
