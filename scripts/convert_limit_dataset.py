#!/usr/bin/env python3
"""Convert the three LIMIT source datasets into this repo's dataset format.

Each source directory is MTEB-shaped and lives under ``--raw-root``:

- ``<raw-root>/LIMIT/{corpus.jsonl,queries.jsonl,qrels.jsonl}`` (50,000 documents)
- ``<raw-root>/LIMIT-small/{corpus.jsonl,queries.jsonl,qrels.jsonl}``
- ``<raw-root>/LIMIT-small-synonyms/{corpus.jsonl,queries.jsonl,qrels.jsonl}``

Output contract (identical for all three):

- ``<out-dir>/<name>_corpus.json`` — a JSON list of rows, each ``{"id", "title",
  "text"}`` with a unique ``id``.
- ``<out-dir>/<name>.json`` — a JSON list of rows, each ``{"id", "question",
  "gold_docs", "gold_ids"}``.

The source ``title`` is empty on every corpus row, so the person name (``_id``) is
stored as ``title`` — ``CorpusIndex.documents()`` rejects empty titles. ``gold_docs``
are exactly ``f"{title}\\n{text}"`` computed from the corpus rows named by ``gold_ids``;
they are built by looking each gold id up in the corpus list we just produced (never by
re-reading the raw source), so they match ``DatasetLoader.get_docs()`` byte-for-byte.
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from fileio import compact_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "dataset"

SOURCE_DIRS = {
    "limit_full": "LIMIT",
    "limit_small": "LIMIT-small",
    "limit_small_synonyms": "LIMIT-small-synonyms",
}


def dedup(values: list) -> list:
    return list(dict.fromkeys(values))


def gold_docs_from_ids(gold_ids: list[str], corpus_by_id: dict) -> list[str]:
    """Return ``title\\ntext`` for each gold id, raising if any id is not in the corpus."""
    docs = []
    for gid in gold_ids:
        row = corpus_by_id.get(gid)
        if row is None:
            raise ValueError(f"gold id {gid!r} is not in the corpus")
        docs.append(f"{row['title']}\n{row['text']}")
    return docs


def build_corpus(corpus_rows: list[dict]) -> tuple[list[dict], dict]:
    """One corpus row per person; the person name is the title (source title is empty)."""
    corpus = []
    by_id = {}
    for row in corpus_rows:
        pid = row["_id"]
        if pid in by_id:
            raise ValueError(f"repeated corpus _id {pid!r}")
        entry = {"id": pid, "title": pid, "text": row["text"]}
        corpus.append(entry)
        by_id[pid] = entry
    return corpus, by_id


def build_questions(
    query_rows: list[dict], qrel_rows: list[dict], corpus_by_id: dict
) -> list[dict]:
    gold_by_query: dict[str, list[str]] = {}
    for row in qrel_rows:
        if row["score"] >= 1:
            gold_by_query.setdefault(row["query-id"], []).append(row["corpus-id"])

    questions = []
    for q in query_rows:
        gold_ids = dedup(gold_by_query.get(q["_id"], []))
        if not gold_ids:
            raise ValueError(f"question {q['_id']!r} has no gold ids")
        questions.append(
            {
                "id": q["_id"],
                "question": q["text"].strip(),
                "gold_ids": gold_ids,
                "gold_docs": gold_docs_from_ids(gold_ids, corpus_by_id),
            }
        )
    return questions


def gold_count_stats(questions: list[dict]) -> tuple[int, str, int]:
    gold_counts = [len(q["gold_docs"]) for q in questions]
    minimum, maximum = min(gold_counts), max(gold_counts)
    median = statistics.median(gold_counts)
    median_str = str(int(median)) if float(median).is_integer() else str(median)
    return minimum, median_str, maximum


def convert(name: str, source_dir: Path, out_dir: Path) -> None:
    corpus_rows = read_jsonl(source_dir / "corpus.jsonl")
    query_rows = read_jsonl(source_dir / "queries.jsonl")
    qrel_rows = read_jsonl(source_dir / "qrels.jsonl")

    corpus, by_id = build_corpus(corpus_rows)
    questions = build_questions(query_rows, qrel_rows, by_id)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}_corpus.json").write_text(compact_json(corpus), encoding="utf-8")
    (out_dir / f"{name}.json").write_text(compact_json(questions), encoding="utf-8")

    minimum, median_str, maximum = gold_count_stats(questions)
    print(
        f"{name}: {len(corpus)} corpus rows, {len(questions)} questions, "
        f"gold passages per question min/median/max = {minimum}/{median_str}/{maximum}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        required=True,
        help="Directory containing LIMIT/, LIMIT-small/ and LIMIT-small-synonyms/, each with "
        "corpus.jsonl, queries.jsonl and qrels.jsonl",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(SOURCE_DIRS),
        default=sorted(SOURCE_DIRS),
        help="Defaults to all three; name only the ones whose source directory exists",
    )
    args = parser.parse_args()

    for name in args.datasets:
        source_dir = args.raw_root / SOURCE_DIRS[name]
        if not source_dir.is_dir():
            parser.error(f"missing source directory: {source_dir}")
        convert(name, source_dir, args.out_dir)


if __name__ == "__main__":
    main()
