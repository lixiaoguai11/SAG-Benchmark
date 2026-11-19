#!/usr/bin/env python3
"""
把 CRUD-RAG 的三个切分转成本仓的数据集格式，并补齐缺失的语料标题。

源目录里的 crud_corpus.json 有一部分行的 title 是空字符串，而 sag2.py 的
CorpusIndex.documents() 要求每行 title 和 text 都非空。空标题一律补成
title = text[:40]（去掉首尾空白）；这条规则不接受命令行参数。

默认校验源语料是原 SAG 项目（https://github.com/Zleap-AI/SAG）预处理过的 CRUD 语料：
86,834 行，补完标题后按 title+text 去重为 86,832 篇。源文件版本不同时用
--skip-row-check 跳过这两项校验。

三个切分共用同一份语料（源目录里四份 *_corpus.json 内容相同），所以只写出一份实体
文件，另两份做软链。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from fileio import compact_json

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("crud_1doc", "crud_2docs", "crud_3docs")
TITLE_FILL_CHARS = 40
CANONICAL_CORPUS = f"{SPLITS[0]}_corpus.json"
EXPECTED_ROWS = 86834
EXPECTED_UNIQUE_DOCS = 86832


def fill_titles(corpus: list[dict]) -> tuple[list[dict], int]:
    filled = []
    repaired = 0
    for position, row in enumerate(corpus):
        title, text = row["title"].strip(), row["text"]
        if not text.strip():
            raise ValueError(f"Corpus row {position} has empty text; nothing to derive a title from")
        if not title:
            title = text[:TITLE_FILL_CHARS].strip()
            if not title:
                raise ValueError(f"Corpus row {position} yields an empty title after filling")
            repaired += 1
        filled.append({"title": title, "text": text})
    return filled, repaired


def unique_document_count(corpus: list[dict]) -> int:
    return len({f"{row['title']}\n{row['text']}" for row in corpus})


def convert_questions(samples: list[dict], name: str) -> list[dict]:
    converted = []
    for sample in samples:
        answer = sample["answer"]
        if not (isinstance(answer, list) and answer and isinstance(answer[0], str)):
            raise ValueError(f"{name} question {sample['id']} has an unusable answer field")
        converted.append(
            {
                "id": sample["id"],
                "question": sample["question"].strip(),
                "answer": answer,
                "answerable": sample["answerable"],
                "paragraphs": sample["paragraphs"],
            }
        )
    return converted


def link_corpus(destination: Path, name: str) -> None:
    path = destination / f"{name}_corpus.json"
    if path.is_symlink() or path.exists():
        path.unlink()
    os.symlink(CANONICAL_CORPUS, path)


EXPECTED_CORPUS_HINT = (
    f"期望的是原 SAG 项目预处理过的 CRUD 语料（{EXPECTED_ROWS:,} 行）；"
    "若你的源文件版本不同，用 --skip-row-check 跳过"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Directory holding crud_corpus.json and the three crud_*.json question files",
    )
    parser.add_argument("--dest", type=Path, default=ROOT / "dataset")
    parser.add_argument(
        "--skip-row-check",
        action="store_true",
        help=(
            f"Skip the check that the corpus has {EXPECTED_ROWS:,} rows and "
            f"{EXPECTED_UNIQUE_DOCS:,} unique title+text documents after title filling; "
            "use it when your source corpus is a different version"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    args.dest.mkdir(parents=True, exist_ok=True)
    corpus = json.loads((args.source / "crud_corpus.json").read_text())
    if not args.skip_row_check and len(corpus) != EXPECTED_ROWS:
        raise ValueError(
            f"crud_corpus.json 有 {len(corpus):,} 行，不是 {EXPECTED_ROWS:,} 行。{EXPECTED_CORPUS_HINT}"
        )
    filled, repaired = fill_titles(corpus)
    unique = unique_document_count(filled)
    if not args.skip_row_check and unique != EXPECTED_UNIQUE_DOCS:
        raise ValueError(
            f"补完标题后按 title+text 去重得到 {unique:,} 篇，不是 {EXPECTED_UNIQUE_DOCS:,} 篇。"
            f"{EXPECTED_CORPUS_HINT}"
        )
    canonical = args.dest / CANONICAL_CORPUS
    canonical.write_text(compact_json(filled), encoding="utf-8")
    print(f"{canonical.name}: {len(filled)} 行，补标题 {repaired} 行，去重后 {unique} 篇")

    for name in SPLITS:
        samples = convert_questions(json.loads((args.source / f"{name}.json").read_text()), name)
        (args.dest / f"{name}.json").write_text(compact_json(samples), encoding="utf-8")
        if name != SPLITS[0]:
            link_corpus(args.dest, name)
        print(f"{name}.json: {len(samples)} 题")


if __name__ == "__main__":
    main()
