"""按 BGE token 数切块（--chunk-policy bge-tokens-v1）。"""

import json

import pytest

import chunking_bge as bge
from sag2 import CHUNKERS, CorpusIndex

pytest.importorskip("tokenizers", reason="按 BGE token 切块需要 tokenizers：uv sync --extra bge")

TEXT = (
    "北京时间今天上午，研究团队公布了第一批观测结果。"
    "数据显示，该区域的碳酸钙饱和度随深度明显下降，钙质生物的分布因此被限制在较浅的水层。"
    "与此同时，软体生物在更深处占据主导。研究人员强调，这一分界并不是一条固定的等深线，"
    "它会随季节和洋流改变位置。后续的航次计划在明年春季出发，届时将补充冬季缺失的样本。"
) * 6


def counter():
    return bge.TokenCounter()


def test_short_document_stays_one_chunk_and_matches_source():
    text = "一句话就说完了。"
    chunks = bge.chunk_document(text)
    assert len(chunks) == 1
    assert chunks[0]["content"] == text
    assert chunks[0]["spans"] == [(0, len(text))]
    assert chunks[0]["heading"] == ""


def test_budgets_hold_and_overlap_is_bounded():
    count = counter().count
    chunks = bge.chunk_document(TEXT)
    assert len(chunks) > 1
    previous_end = None
    for position, chunk in enumerate(chunks):
        (start, end), content = chunk["spans"][0], chunk["content"]
        assert content == TEXT[start:end]
        assert count(content) <= bge.DEFAULT_CONTENT_TOKENS
        body_start = previous_end if position and previous_end is not None else start
        assert count(TEXT[body_start:end]) <= bge.DEFAULT_BODY_TOKENS
        if position:
            assert start <= previous_end, "重叠必须取自前一段的末尾"
            assert count(TEXT[start:previous_end]) <= bge.DEFAULT_OVERLAP_TOKENS
        previous_end = end


def test_bodies_tile_the_source_without_gaps():
    """去掉重叠之后，各段正文首尾相接、正好覆盖原文。"""
    chunks = bge.chunk_document(TEXT)
    covered, cursor = [], 0
    for chunk in chunks:
        start, end = chunk["spans"][0]
        covered.append(TEXT[max(start, cursor) : end])
        cursor = max(end, cursor)
    assert "".join(covered) == TEXT


def test_overlap_zero_gives_disjoint_slices():
    chunks = bge.chunk_document(TEXT, overlap_tokens=0)
    spans = [chunk["spans"][0] for chunk in chunks]
    assert [start for start, _ in spans[1:]] == [end for _, end in spans[:-1]]
    assert "".join(chunk["content"] for chunk in chunks) == TEXT


def test_protected_spans_are_not_cut_open():
    link = "[季节性观测报告](https://example.org/report/2026/spring-cruise-summary)"
    text = "前言。" + "观测数据持续累积。" * 60 + link + "后记。" * 60
    position = text.index(link)
    assert bge.protected_spans(text) == [(position, position + len(link))]
    chunks = bge.chunk_document(text, 64, overlap_tokens=0, content_tokens=64)
    assert len(chunks) > 1
    boundaries = {chunk["spans"][0][1] for chunk in chunks[:-1]}
    inside = [edge for edge in boundaries if position < edge < position + len(link)]
    assert not inside, f"切点落在链接内部: {inside}"


def test_rejects_markdown_and_bad_budgets():
    with pytest.raises(ValueError, match="markdown"):
        bge.chunk_document(TEXT, path="notes.md")
    with pytest.raises(ValueError, match="smaller than the body budget"):
        bge.chunk_document(TEXT, 100, overlap_tokens=100)
    with pytest.raises(ValueError, match="at least the body budget"):
        bge.chunk_document(TEXT, 400, content_tokens=100)


def test_missing_vocab_names_the_env_override(tmp_path):
    with pytest.raises(FileNotFoundError, match="SAG_BGE_VOCAB"):
        bge.chunk_document(TEXT, vocab_path=tmp_path / "nope.txt")


def test_policy_is_registered_and_changes_the_index_signature(tmp_path):
    corpus = [{"title": "观测", "text": TEXT, "idx": "source_0"}]
    assert bge.CHUNK_POLICY in CHUNKERS
    default = CorpusIndex(tmp_path / "default.sqlite", corpus, "fixture", 2200)
    tokens = CorpusIndex(
        tmp_path / "tokens.sqlite",
        corpus,
        "fixture",
        bge.DEFAULT_BODY_TOKENS,
        chunk_policy=bge.CHUNK_POLICY,
        chunk_options={
            "overlap_tokens": bge.DEFAULT_OVERLAP_TOKENS,
            "content_tokens": bge.DEFAULT_CONTENT_TOKENS,
        },
    )
    try:
        assert tokens.total > default.total, "按 token 切应当切出更多片段"
        assert tokens.document_count == default.document_count == 1
        signature = json.loads(
            tokens.db.execute("SELECT signature FROM metadata").fetchone()[0]
        )
        assert signature[4] == bge.CHUNK_POLICY
        assert ["content_tokens", bge.DEFAULT_CONTENT_TOKENS] in signature[-1]
    finally:
        default.close()
        tokens.close()


def test_default_policy_signature_is_unchanged(tmp_path):
    """默认切法的签名不能因为新增参数而改变，否则已建好的索引会全部重建。"""
    corpus = [{"title": "观测", "text": "一句话。", "idx": "source_0"}]
    index = CorpusIndex(tmp_path / "default.sqlite", corpus, "fixture", 2200)
    try:
        signature = index.db.execute("SELECT signature FROM metadata").fetchone()[0]
        assert signature == '["fixture",2200,5,null,"desktop-sentences-v1","plain-text-default"]'
    finally:
        index.close()


def test_file_backed_index_rejects_the_token_policy(tmp_path):
    corpus = [{"title": "观测", "text": TEXT, "path": "a.txt", "sha256": "0" * 64}]
    with pytest.raises(ValueError, match="file-backed"):
        CorpusIndex(
            tmp_path / "file.sqlite",
            corpus,
            "fixture",
            bge.DEFAULT_BODY_TOKENS,
            source_dir=tmp_path,
            chunk_policy=bge.CHUNK_POLICY,
            chunk_options={"overlap_tokens": 100, "content_tokens": 510},
        )
