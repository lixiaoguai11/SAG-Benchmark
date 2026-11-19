"""BM25 Wins at Scale's BM25 baseline, reproduced on one frozen EnterpriseRAG tier.

Same corpus text, chunking, tokenizer and scoring as the paper
(github.com/BstWPY/BM25-Wins-at-Scale @ 0626d4f4):

- text: ``text`` column of the paper's ``enterprise_corpus_meta.parquet`` (sha256 pinned),
  scaffold documents stripped, documents in bedrock + ocean order
  (``scripts/materialize_frozen_tier.py``);
- chunks: 1,200 o200k_base tokens, 100-token overlap, one document per chunk
  (``chunk_body``); the chunk count must equal ``reference_N_chunks``;
- retrieval: ``rank_bm25.BM25Okapi`` over every chunk with the paper's lower-case
  ``[a-z0-9]+`` tokenizer and stopword list, top-k chunks with no per-document
  deduplication (``scripts/adapters/run_bm25.py``).

Writes one ``qst_*.json`` per question (all 500) holding the top-k chunks, for
``enterprise_combined_judge.py --method paper_bm25``.
"""

import argparse
import gzip
import hashlib
import json
import os
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tiktoken
from rank_bm25 import BM25Okapi

from fileio import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "datasets_enterprise_frozen"
CORPUS_SHA256 = "41d8191e44616227a9be173a6e4a09340b873a07a8f03e3f283ecbde85547cd6"
SCAFFOLDS = {
    "__scaffold_company_overview": "__scaffold_company_overview__company-overview.txt",
    "__scaffold_initiatives": "__scaffold_initiatives__initiatives.txt",
}
CHUNK_SIZE, CHUNK_OVERLAP = 1200, 100
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "in", "on", "at", "to",
    "for", "of", "with", "it", "this", "that", "these", "those", "i", "you", "he", "she", "we", "they",
}
WORD = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return [t for t in WORD.findall((text or "").lower()) if t not in STOPWORDS]


def chunk_body(text, enc):
    tokens = enc.encode(text, disallowed_special=())
    if len(tokens) <= CHUNK_SIZE:
        return [text]
    out, i = [], 0
    while i < len(tokens):
        out.append(enc.decode(tokens[i : i + CHUNK_SIZE]))
        if i + CHUNK_SIZE >= len(tokens):
            break
        i += CHUNK_SIZE - CHUNK_OVERLAP
    return out


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", type=int, required=True)
    parser.add_argument("--corpus-meta", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=os.environ.get("SAG_ENTERPRISE_DIR") or None,
        help="Downloaded EnterpriseRAG-Bench directory (default: $SAG_ENTERPRISE_DIR)",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.dataset_dir is None:
        parser.error(
            "pass --dataset-dir or set SAG_ENTERPRISE_DIR to the downloaded "
            "EnterpriseRAG-Bench directory"
        )
    output = args.output_dir or ROOT / f"output/enterprise/tiers/{args.tier}/evaluation_paper_bm25"
    output.mkdir(parents=True, exist_ok=True)

    if file_sha256(args.corpus_meta) != CORPUS_SHA256:
        raise ValueError("corpus parquet sha256 differs from the paper's pinned value")
    bedrock = [x for x in (FROZEN / "bedrock_dsids.txt").read_text().splitlines() if x]
    with gzip.open(FROZEN / "ocean_order.txt.gz", "rt") as stream:
        ocean = [x for x in stream.read().splitlines() if x]
    reference = {r["N_docs"]: r for r in json.loads((FROZEN / "reference_checks.json").read_text())}
    if args.tier not in reference:
        raise ValueError(f"{args.tier} is not a frozen tier size")
    order = bedrock + ocean[: args.tier - len(bedrock)]
    wanted = set(order)

    enc = tiktoken.get_encoding("o200k_base")
    selected = {}
    for batch in pq.ParquetFile(args.corpus_meta).iter_batches(
        batch_size=2048, columns=["dsid", "token_len", "text"]
    ):
        for row in batch.to_pylist():
            if row["dsid"] in wanted:
                if row["dsid"] in selected:
                    raise ValueError(f"duplicate corpus id {row['dsid']}")
                selected[row["dsid"]] = row
    for dsid, name in SCAFFOLDS.items():
        text = (args.dataset_dir / "scaffolds" / name).read_text(encoding="utf-8").strip()
        selected[dsid] = {"dsid": dsid, "text": text, "token_len": None}
    if set(selected) != wanted:
        raise ValueError(f"parquet lacks {len(wanted - set(selected))} tier ids")

    chunks, chunk_dsids = [], []
    for dsid in order:
        row = selected[dsid]
        if row["token_len"] is not None:
            if len(enc.encode(row["text"], disallowed_special=())) != row["token_len"]:
                raise ValueError(f"token length mismatch for {dsid}")
        for piece in chunk_body(row["text"], enc):
            chunks.append(piece)
            chunk_dsids.append(dsid)
    if len(chunks) != reference[args.tier]["reference_N_chunks"]:
        raise ValueError(
            f"{len(chunks)} chunks != paper reference {reference[args.tier]['reference_N_chunks']}"
        )
    print(f"tier {args.tier}: {len(order):,} documents -> {len(chunks):,} chunks", flush=True)

    started = time.perf_counter()
    bm25 = BM25Okapi([tokenize(chunk) for chunk in chunks])
    build_seconds = time.perf_counter() - started

    questions = read_jsonl(args.dataset_dir / "questions.jsonl")
    recalls, by_type, query_seconds = [], defaultdict(list), []
    for question in questions:
        started = time.perf_counter()
        scores = bm25.get_scores(tokenize(question["question"]))
        top = np.argsort(-scores)[: args.top_k].tolist()
        query_seconds.append(time.perf_counter() - started)
        gold = {d for d in question["expected_doc_ids"] if d in wanted}
        retrieved = {chunk_dsids[i] for i in top}
        recall = 100.0 * len(retrieved & gold) / len(gold) if gold else None
        if recall is not None:
            recalls.append(recall)
            by_type[question["question_type"]].append(recall)
        row = {
            "question_id": question["question_id"],
            "question": question["question"],
            "question_type": question["question_type"],
            "gold_document_ids": sorted(gold),
            "chunks": [
                {
                    "chunk_id": i,
                    "source_id": chunk_dsids[i],
                    "score": float(scores[i]),
                    "content": chunks[i],
                }
                for i in top
            ],
            "doc_recall_pct": recall,
        }
        (output / f"{question['question_id']}.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=1) + "\n"
        )
    summary = {
        "tier": args.tier,
        "documents": len(order),
        "chunks": len(chunks),
        "top_k": args.top_k,
        "questions": len(questions),
        "doc_recall": round(statistics.mean(recalls), 3),
        "doc_recall_n": len(recalls),
        "doc_recall_by_type": {k: round(statistics.mean(v), 3) for k, v in sorted(by_type.items())},
        "index_build_seconds": round(build_seconds, 2),
        "mean_query_seconds": round(statistics.mean(query_seconds), 4),
        "corpus_parquet_sha256": CORPUS_SHA256,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
