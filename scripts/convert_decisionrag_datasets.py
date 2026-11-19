#!/usr/bin/env python3
"""Convert four DecisionRAG source datasets into this repo's dataset format.

Output contract (identical for all four):

- ``<out-dir>/<name>_corpus.json`` — a JSON list of rows, each ``{"id", "title",
  "text", ...extra}`` with a unique ``id``.
- ``<out-dir>/<name>.json`` — a JSON list of rows, each ``{"id", "question",
  "gold_docs", "gold_ids", ...extra}``.

``gold_docs`` are exactly ``f"{title}\\n{text}"`` computed from the corpus rows named
by ``gold_ids``. They are built by looking each gold id up in the corpus list we just
produced (never by re-reading the raw source), so they match
``DatasetLoader.get_docs()`` byte-for-byte.

Run with the repo venv (``pyarrow`` is used for the parquet sources; pandas is not
installed and is never imported).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import zipfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pyarrow.parquet as pq

from fileio import compact_json, read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT_ENV = "SAG_DECISIONRAG_RAW"
DEFAULT_OUT_DIR = ROOT / "dataset"

DOCS_PATH_RE = re.compile(r"/docs/([^/?#]+)")
USER_TURN_PREFIX = "|user|:"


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


def partition_gold_ids(gold_ids: list[str], corpus_by_id: dict) -> tuple[list[str], list[str]]:
    """Split gold ids into (present in corpus, missing from corpus)."""
    present, missing = [], []
    for gid in gold_ids:
        (present if gid in corpus_by_id else missing).append(gid)
    return present, missing


# --------------------------------------------------------------------------- #
# multidoc2dial
# --------------------------------------------------------------------------- #


def build_multidoc2dial_corpus(doc_data: dict) -> list[dict]:
    """One corpus row per span, keyed ``{doc_id}:{id_sp}``; spans with empty text are skipped."""
    corpus = []
    for domain, docs in doc_data.items():
        for doc_id, doc in docs.items():
            title = doc["title"].strip()
            for id_sp, span in doc["spans"].items():
                text = span["text_sp"].strip()
                if not text:
                    continue
                corpus.append(
                    {
                        "id": f"{doc_id}:{id_sp}",
                        "title": title,
                        "text": text,
                        "doc_id": doc_id,
                        "span_id": id_sp,
                        "section_id": span["id_sec"],
                        "domain": domain,
                        "tag": span["tag"],
                    }
                )
    return corpus


def build_multidoc2dial_questions(dial_data: dict, corpus_by_id: dict) -> tuple[list[dict], int, int]:
    """One question per user turn carrying references.

    References pointing at a skipped (empty) span are counted as missing; a turn is
    dropped only when none of its references resolve to a kept span.
    """
    questions = []
    missing = 0
    dropped = 0
    for domain, dials in dial_data.items():
        for dial in dials:
            n_turns = len(dial["turns"])
            for turn in dial["turns"]:
                if turn["role"] != "user" or not turn.get("references"):
                    continue
                gold_ids = []
                for ref in turn["references"]:
                    gid = f"{ref['doc_id']}:{ref['id_sp']}"
                    if gid in corpus_by_id:
                        gold_ids.append(gid)
                    else:
                        missing += 1
                if not gold_ids:
                    dropped += 1
                    continue
                gold_ids = dedup(gold_ids)
                questions.append(
                    {
                        "id": f"{dial['dial_id']}_{turn['turn_id']}",
                        "question": turn["utterance"].strip(),
                        "gold_ids": gold_ids,
                        "gold_docs": gold_docs_from_ids(gold_ids, corpus_by_id),
                        "domain": domain,
                        "dial_id": dial["dial_id"],
                        "turn_id": turn["turn_id"],
                        "n_turns": n_turns,
                    }
                )
    return questions, missing, dropped


# --------------------------------------------------------------------------- #
# conditionalqa
# --------------------------------------------------------------------------- #


def build_conditionalqa_corpus(corpus_rows: list[dict]) -> list[dict]:
    """Rows whose text is empty are skipped: CorpusIndex.documents() rejects them."""
    return [
        {
            "id": row["_id"],
            "title": row["title"].strip(),
            "text": row["text"],
            "doc_id": row["doc_id"],
            "paragraph_no": row["paragraph_no"],
        }
        for row in corpus_rows
        if row["text"].strip()
    ]


def build_conditionalqa_questions(
    query_rows: list[dict], qrel_rows: list[dict], corpus_by_id: dict
) -> tuple[list[dict], int]:
    gold_by_query: dict[str, list[str]] = {}
    for row in qrel_rows:
        if row["score"] >= 1:
            gold_by_query.setdefault(row["query_id"], []).append(row["corpus_id"])

    questions = []
    missing = 0
    for q in query_rows:
        gold_ids = dedup(gold_by_query.get(q["_id"], []))
        present, absent = partition_gold_ids(gold_ids, corpus_by_id)
        missing += len(absent)
        questions.append(
            {
                "id": q["_id"],
                "question": q["text"].strip(),
                "gold_ids": present,
                "gold_docs": gold_docs_from_ids(present, corpus_by_id),
            }
        )
    return questions, missing


# --------------------------------------------------------------------------- #
# mtrag
# --------------------------------------------------------------------------- #


def mtrag_product(url: str) -> str:
    match = DOCS_PATH_RE.search(url)
    return match.group(1) if match else ""


def mtrag_page(url: str) -> str:
    parts = urlsplit(url)
    topic = parse_qs(parts.query).get("topic") or []
    if topic and topic[0]:
        return topic[0]
    return parts.fragment or ""


def mtrag_title(title_field: str, product: str, page: str, url: str) -> str:
    """Corpus rows must carry a non-empty title; the cloud corpus leaves it blank."""
    if title_field and title_field.strip():
        return title_field.strip()
    if page:
        return page
    if product:
        return product
    parts = urlsplit(url)
    tab = parse_qs(parts.query).get("tab") or []
    if tab and tab[0]:
        return f"IBM Cloud {tab[0]}"
    return parts.path.strip("/") or parts.netloc or "IBM Cloud"


def strip_user_turns(text: str) -> str:
    """Remove the ``|user|:`` turn prefix from each line and join with single spaces."""
    parts = []
    for line in text.splitlines():
        if line.startswith(USER_TURN_PREFIX):
            line = line[len(USER_TURN_PREFIX):]
        line = line.strip()
        if line:
            parts.append(line)
    return " ".join(parts)


def build_mtrag_corpus(corpus_rows: list[dict]) -> list[dict]:
    """Rows whose text is empty are skipped: CorpusIndex.documents() rejects them."""
    corpus = []
    for row in corpus_rows:
        if not row["text"].strip():
            continue
        url = row["url"]
        product = mtrag_product(url)
        page = mtrag_page(url)
        corpus.append(
            {
                "id": row["_id"],
                "title": mtrag_title(row.get("title", ""), product, page, url),
                "text": row["text"],
                "url": url,
                "product": product,
                "page": page,
            }
        )
    return corpus


def build_mtrag_questions(
    question_rows: list[dict], qrel_rows: list[dict], corpus_by_id: dict
) -> tuple[list[dict], int]:
    gold_by_query: dict[str, list[str]] = {}
    for row in qrel_rows:
        if row["score"] >= 1:
            gold_by_query.setdefault(row["query_id"], []).append(row["corpus_id"])

    questions = []
    missing = 0
    for q in question_rows:
        gold_ids = dedup(gold_by_query.get(q["_id"], []))
        present, absent = partition_gold_ids(gold_ids, corpus_by_id)
        missing += len(absent)
        questions.append(
            {
                "id": q["_id"],
                "question": strip_user_turns(q["text"]),
                "gold_ids": present,
                "gold_docs": gold_docs_from_ids(present, corpus_by_id),
            }
        )
    return questions, missing


# --------------------------------------------------------------------------- #
# naturalquestions
# --------------------------------------------------------------------------- #


def build_naturalquestions_corpus_row(row: dict) -> dict:
    """One corpus row per parquet row; ``title`` is stripped of surrounding whitespace and
    must not be empty.

    Rows with empty text are skipped by the caller: ``CorpusIndex.documents()`` rejects them.
    """
    title = row["title"].strip()
    if not title:
        raise ValueError(f"naturalquestions corpus row {row['_id']!r} has an empty title")
    return {
        "id": row["_id"],
        "title": title,
        "text": row["text"],
        "doc_id": row["doc_id"],
        "paragraph_no": row["paragraph_no"],
    }


def build_naturalquestions_questions(
    query_rows: list[dict], qrel_rows: list[dict], gold_by_id: dict
) -> tuple[list[dict], int]:
    gold_by_query: dict[str, list[str]] = {}
    for row in qrel_rows:
        if row["score"] >= 1:
            gold_by_query.setdefault(row["query_id"], []).append(row["corpus_id"])

    questions = []
    missing = 0
    for q in query_rows:
        gold_ids = dedup(gold_by_query.get(q["_id"], []))
        present, absent = partition_gold_ids(gold_ids, gold_by_id)
        missing += len(absent)
        questions.append(
            {
                "id": q["_id"],
                "question": q["text"].strip(),
                "gold_ids": present,
                "gold_docs": gold_docs_from_ids(present, gold_by_id),
                "question_type": "nq",
            }
        )
    return questions, missing


# --------------------------------------------------------------------------- #
# raw readers
# --------------------------------------------------------------------------- #


def read_parquet(path: Path) -> list[dict]:
    return pq.read_table(str(path)).to_pylist()


def read_jsonl_zip(path: Path) -> list[dict]:
    with zipfile.ZipFile(str(path)) as zf:
        names = zf.namelist()
        if len(names) != 1:
            raise ValueError(f"expected exactly one file in {path}, found {names}")
        data = zf.read(names[0]).decode("utf-8")
    return [json.loads(line) for line in data.splitlines()]


def read_tsv_qrels(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if parts[0] == "query-id":
            continue
        rows.append({"query_id": parts[0], "corpus_id": parts[1], "score": int(parts[2])})
    return rows


# --------------------------------------------------------------------------- #
# per-dataset conversion
# --------------------------------------------------------------------------- #


def gold_count_stats(questions: list[dict]) -> tuple[int, str, int]:
    gold_counts = [len(q["gold_docs"]) for q in questions]
    if gold_counts:
        minimum, maximum = min(gold_counts), max(gold_counts)
        median = statistics.median(gold_counts)
        median_str = str(int(median)) if float(median).is_integer() else str(median)
    else:
        minimum = maximum = 0
        median_str = "0"
    return minimum, median_str, maximum


def write_dataset(name: str, corpus: list[dict], questions: list[dict], missing: int, out_dir: Path) -> None:
    """Write ``<name>_corpus.json`` and ``<name>.json``; write nothing when ``missing`` is non-zero."""
    minimum, median_str, maximum = gold_count_stats(questions)
    print(
        f"{name}: {len(corpus)} corpus rows, {len(questions)} questions, "
        f"gold passages per question min/median/max = {minimum}/{median_str}/{maximum}, "
        f"qrel ids not found in corpus = {missing}"
    )
    if missing:
        raise SystemExit(
            f"{name}: {missing} qrel ids were not found in the corpus; no files were written"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}_corpus.json").write_text(compact_json(corpus), encoding="utf-8")
    (out_dir / f"{name}.json").write_text(compact_json(questions), encoding="utf-8")


def convert_multidoc2dial(raw_root: Path, out_dir: Path) -> None:
    raw_dir = raw_root / "multidoc2dial" / "extracted" / "multidoc2dial"
    doc_data = read_json(raw_dir / "multidoc2dial_doc.json")["doc_data"]
    dial_data = read_json(raw_dir / "multidoc2dial_dial_validation.json")["dial_data"]

    corpus = build_multidoc2dial_corpus(doc_data)
    by_id = {row["id"]: row for row in corpus}
    questions, missing, dropped = build_multidoc2dial_questions(dial_data, by_id)

    if dropped:
        print(f"multidoc2dial: {dropped} questions dropped (all references missing)")
    write_dataset("multidoc2dial", corpus, questions, missing, out_dir)


def convert_conditionalqa(raw_root: Path, out_dir: Path) -> None:
    raw_dir = raw_root / "dapr" / "ConditionalQA"
    corpus_rows = read_parquet(raw_dir / "corpus" / "0000.parquet")
    query_rows = read_parquet(raw_dir / "queries" / "dev.parquet")
    qrel_rows = read_parquet(raw_dir / "qrels" / "dev.parquet")

    corpus = build_conditionalqa_corpus(corpus_rows)
    by_id = {row["id"]: row for row in corpus}
    questions, missing = build_conditionalqa_questions(query_rows, qrel_rows, by_id)

    write_dataset("conditionalqa", corpus, questions, missing, out_dir)


def convert_mtrag(raw_root: Path, out_dir: Path) -> None:
    raw_dir = raw_root / "mtrag" / "repo"
    corpus_rows = read_jsonl_zip(raw_dir / "corpora" / "passage_level" / "cloud.jsonl.zip")
    question_rows = read_jsonl(
        raw_dir / "mtrag-human" / "retrieval_tasks" / "cloud" / "cloud_questions.jsonl"
    )
    qrel_rows = read_tsv_qrels(raw_dir / "mtrag-human" / "retrieval_tasks" / "cloud" / "qrels" / "dev.tsv")

    corpus = build_mtrag_corpus(corpus_rows)
    by_id = {row["id"]: row for row in corpus}
    questions, missing = build_mtrag_questions(question_rows, qrel_rows, by_id)

    empty_titles = sum(1 for row in corpus if not row["title"])
    gold_ids = {gid for q in questions for gid in q["gold_ids"]}
    empty_title_gold = sum(1 for gid in gold_ids if not by_id[gid]["title"])
    if empty_titles:
        print(
            f"mtrag_cloud: warning — {empty_titles} corpus rows have an empty title "
            f"({empty_title_gold} of them are gold); CorpusIndex.documents() rejects empty titles"
        )
    write_dataset("mtrag_cloud", corpus, questions, missing, out_dir)


def naturalquestions_paths(raw_dir: Path, split: str) -> dict[str, Path]:
    """Parquet paths for naturalquestions; ``split`` picks the query/qrel pair (corpus is fixed)."""
    return {
        "corpus": raw_dir / "corpus" / "0000.parquet",
        "queries": raw_dir / "queries" / f"{split}.parquet",
        "qrels": raw_dir / "qrels" / f"{split}.parquet",
    }


def _stream_naturalquestions_corpus(parquet_path: Path, out_path: Path) -> tuple[int, int]:
    """Stream the corpus parquet into a JSON array, one ``json.dump`` per row.

    The corpus is 2.68M rows; the full list is never materialised — each row group is read
    in 50000-row batches and each row is written straight out. Returns ``(written, skipped)``;
    rows with empty text are skipped because ``CorpusIndex.documents()`` rejects them.
    """
    pf = pq.ParquetFile(str(parquet_path))
    count = 0
    skipped = 0
    with out_path.open("w", encoding="utf-8") as f:
        f.write("[")
        first = True
        for batch in pf.iter_batches(batch_size=50000):
            for row in batch.to_pylist():
                if not row["text"].strip():
                    skipped += 1
                    continue
                if first:
                    first = False
                else:
                    f.write(",\n")
                json.dump(build_naturalquestions_corpus_row(row), f, ensure_ascii=False)
                count += 1
        f.write("]\n")
    return count, skipped


def _collect_naturalquestions_gold_docs(parquet_path: Path, gold_ids: set[str]) -> dict[str, dict]:
    """Second streaming pass: keep title/text only for the (few) gold ids."""
    gold_by_id = {}
    pf = pq.ParquetFile(str(parquet_path))
    for batch in pf.iter_batches(batch_size=50000):
        for row in batch.to_pylist():
            gid = row["_id"]
            if gid in gold_ids:
                gold_by_id[gid] = {"title": row["title"].strip(), "text": row["text"]}
    return gold_by_id


def write_naturalquestions(
    corpus_count: int, questions: list[dict], missing: int, gold_by_id: dict, out_dir: Path
) -> None:
    """Write ``naturalquestions.json`` next to the already streamed corpus file.

    When ``missing`` is non-zero the question file is not written and the corpus file
    ``naturalquestions_corpus.json`` in ``out_dir`` is deleted.
    """
    minimum, median_str, maximum = gold_count_stats(questions)
    print(
        f"naturalquestions: {corpus_count} corpus rows, {len(questions)} questions, "
        f"gold passages per question min/median/max = {minimum}/{median_str}/{maximum}, "
        f"qrel ids not found in corpus = {missing}"
    )
    if missing:
        (out_dir / "naturalquestions_corpus.json").unlink(missing_ok=True)
        raise SystemExit(
            f"naturalquestions: {missing} qrel ids were not found in the corpus; "
            "the question file was not written and the corpus file was deleted"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "naturalquestions.json").write_text(compact_json(questions), encoding="utf-8")
    print(
        f"naturalquestions: corpus written in one streaming pass, peak memory holds one "
        f"50000-row parquet batch plus the {len(gold_by_id)}-row gold title/text dict plus "
        f"the {len(questions)}-row question list; the 2.68M-row corpus is never held in memory"
    )


def convert_naturalquestions(
    raw_root: Path, out_dir: Path, split: str = "test", limit_questions: int | None = None
) -> None:
    raw_dir = raw_root / "dapr" / "NaturalQuestions"
    paths = naturalquestions_paths(raw_dir, split)

    query_rows = read_parquet(paths["queries"])
    qrel_rows = read_parquet(paths["qrels"])

    # Gold ids first, so the second corpus pass stashes title/text for ~4k rows instead
    # of building a 2.68M-entry id -> (title, text) dict.
    gold_ids = {row["corpus_id"] for row in qrel_rows if row["score"] >= 1}

    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_count, skipped = _stream_naturalquestions_corpus(
        paths["corpus"], out_dir / "naturalquestions_corpus.json"
    )
    if skipped:
        print(f"naturalquestions: {skipped} corpus rows skipped (empty text)")
    gold_by_id = _collect_naturalquestions_gold_docs(paths["corpus"], gold_ids)

    questions, missing = build_naturalquestions_questions(query_rows, qrel_rows, gold_by_id)
    if limit_questions is not None:
        questions = questions[:limit_questions]

    write_naturalquestions(corpus_count, questions, missing, gold_by_id, out_dir)


DATASETS = {
    "multidoc2dial": convert_multidoc2dial,
    "conditionalqa": convert_conditionalqa,
    "mtrag": convert_mtrag,
    "naturalquestions": convert_naturalquestions,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(DATASETS),
        help="Which source dataset to convert",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=None,
        help=f"Extracted source tree; required unless {RAW_ROOT_ENV} is set",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--split", choices=["test", "dev"], default="test", help="naturalquestions only"
    )
    parser.add_argument(
        "--limit-questions",
        type=int,
        default=None,
        help="naturalquestions only: keep only the first N questions (smoke runs)",
    )
    args = parser.parse_args()
    args.raw_root = args.raw_root or (
        Path(os.environ[RAW_ROOT_ENV]) if os.environ.get(RAW_ROOT_ENV) else None
    )
    if args.raw_root is None:
        parser.error(f"--raw-root is required (or set {RAW_ROOT_ENV})")
    if args.limit_questions is not None and args.limit_questions <= 0:
        parser.error("--limit-questions must be a positive integer")
    if args.dataset == "naturalquestions":
        convert_naturalquestions(args.raw_root, args.out_dir, args.split, args.limit_questions)
    else:
        DATASETS[args.dataset](args.raw_root, args.out_dir)


if __name__ == "__main__":
    main()
