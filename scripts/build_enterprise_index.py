"""Build and verify the full local EnterpriseRAG-Bench index without model calls."""

import argparse
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

from sag2 import (
    CHUNKERS,
    CHUNK_POLICY,
    DEFAULT_CHUNK_CHARS,
    TOKENIZERS,
    CorpusIndex,
    compact_json,
    corpus_fingerprint,
)
from chunking_legacy import CHUNK_POLICY as LEGACY_CHUNK_POLICY, chunk_document as chunk_document_legacy
from fileio import read_jsonl

ROOT = Path(__file__).resolve().parents[1]

# Registered at import time so spawn workers, which re-import this module, also
# see it.
CHUNKERS[LEGACY_CHUNK_POLICY] = chunk_document_legacy


def split_stem(path):
    """Return (source_id, title) of a ``<dsid>__<slug>.txt`` corpus file."""
    # 脚手架文件名以 "__" 开头；正文标题里也可能带 "__"，所以从第 2 个字符起找第一个。
    cut = path.stem.index("__", 2)
    return path.stem[:cut], path.stem[cut + 2 :].replace("-", " ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=os.environ.get("SAG_ENTERPRISE_DIR") or None,
        help="Downloaded EnterpriseRAG-Bench directory (default: $SAG_ENTERPRISE_DIR)",
    )
    parser.add_argument("--index-workers", type=int, default=8)
    parser.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS)
    parser.add_argument(
        "--chunk-policy",
        choices=sorted(CHUNKERS),
        default=CHUNK_POLICY,
        help="切块方法；非默认档会进索引签名并触发重建",
    )
    parser.add_argument(
        "--tokenizer",
        choices=sorted(TOKENIZERS),
        default="current",
        help="切词档；非默认档会进索引签名并触发重建（默认档索引继续复用）",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/enterprise/index")
    parser.add_argument("--index-path", type=Path, default=ROOT / ".cache/sag2/enterprise.sqlite")
    parser.add_argument(
        "--documents-jsonl",
        type=Path,
        default=None,
        help=(
            "Ordered tier manifest written by prepare_enterprise_tiers.py; builds the index "
            "from exactly these rows instead of rglob-ing documents/. The manifest's own "
            "sha256 is folded into the inventory fingerprint."
        ),
    )
    args = parser.parse_args()
    if args.dataset_dir is None:
        parser.error(
            "pass --dataset-dir or set SAG_ENTERPRISE_DIR to the downloaded "
            "EnterpriseRAG-Bench directory"
        )
    if args.index_workers < 1:
        parser.error("--index-workers must be positive")
    if args.chunk_chars < 2:
        parser.error("--chunk-chars must be at least 2")
    started = time.perf_counter()
    source = args.dataset_dir / "documents"
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    inventory = hashlib.sha256()
    if args.documents_jsonl is not None:
        manifest = args.documents_jsonl.read_bytes()
        manifest_sha256 = hashlib.sha256(manifest).hexdigest()
        inventory.update(b"manifest-sha256:")
        inventory.update(manifest_sha256.encode())
        entries = []
        seen_dsids = set()
        for line in manifest.decode().splitlines():
            row = json.loads(line)
            if row["dsid"] in seen_dsids:
                raise ValueError(f"duplicate dsid in manifest: {row['dsid']}")
            seen_dsids.add(row["dsid"])
            entries.append((source / row["path"], row["dsid"], row["sha256"]))
        paths = None
        print(f"Inventory: {len(entries):,} manifest documents", flush=True)
    else:
        manifest_sha256 = None
        paths = sorted(source.rglob("*.txt"))
        downloaded = json.loads((args.dataset_dir / "download_manifest.json").read_text())
        expected_count = downloaded["extraction"]["documents"]
        if len(paths) != expected_count:
            raise ValueError(f"Expected {expected_count} documents, found {len(paths)}")
        entries = [(path, None, None) for path in paths]
        print(f"Inventory: {len(paths):,} source documents", flush=True)
    for path, _dsid, _sha in entries:
        stat = path.stat()
        inventory.update(
            compact_json([str(path.relative_to(source)), stat.st_size, stat.st_mtime_ns]).encode()
        )
    fingerprint = inventory.hexdigest()
    index_path = args.index_path
    config = {
        "dataset": "EnterpriseRAG-Bench",
        "source_documents": len(entries),
        "source_inventory_sha256": fingerprint,
        "algorithm_sha256": corpus_fingerprint(ROOT / "scripts/sag2.py"),
        "chunking_sha256": corpus_fingerprint(ROOT / "scripts/chunking.py"),
        "index_workers": args.index_workers,
        "chunk_chars": args.chunk_chars,
        "chunk_policy": args.chunk_policy,
        "tokenizer": args.tokenizer,
        "chunk_length_limit": (
            "hard; at most 120% of the target"
            if args.chunk_policy != CHUNK_POLICY
            else "soft; complete sentences may exceed the target"
        ),
        "full_documents_stored": False,
        "chunk_text_stored": False,
        "source_directory": str(source.resolve()),
        "title_source": "Filename slug; complete document body preserved",
        "index_path": str(index_path),
        "started_at": datetime.now(UTC).isoformat(),
    }
    if manifest_sha256 is not None:
        config["documents_manifest"] = str(args.documents_jsonl.resolve())
        config["documents_manifest_sha256"] = manifest_sha256
    else:
        config["release"] = downloaded["release"]
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Building full index with {args.index_workers} processes: {index_path}", flush=True)
    indexed_source_ids = set()
    content_digest = hashlib.sha256()

    def documents():
        last = time.perf_counter()
        with (output / "documents.jsonl").open("w") as mapping:
            for position, (path, manifest_dsid, manifest_sha256) in enumerate(entries):
                raw = path.read_bytes()
                text = raw.decode("utf-8")
                source_id, title = split_stem(path)
                digest = hashlib.sha256(raw).hexdigest()
                if manifest_dsid is not None:
                    if source_id != manifest_dsid:
                        raise ValueError(
                            f"manifest dsid {manifest_dsid} != filename dsid {source_id} ({path})"
                        )
                    if digest != manifest_sha256:
                        raise ValueError(f"content sha256 mismatch for {manifest_dsid} ({path})")
                relative = str(path.relative_to(source))
                record = {
                    "document_id": position + 1,
                    "source_id": source_id,
                    "path": relative,
                    "sha256": digest,
                }
                mapping.write(compact_json(record) + "\n")
                content_digest.update(compact_json([relative, digest]).encode())
                indexed_source_ids.add(source_id)
                # CorpusIndex removes the final chunk suffix when storing source_id.
                yield {
                    "idx": source_id + "_0",
                    "title": title,
                    "text": text,
                    "path": relative,
                    "sha256": digest,
                }
                if time.perf_counter() - last >= 15:
                    elapsed = time.perf_counter() - started
                    progress = {
                        "phase": "indexing",
                        "documents": position + 1,
                        "total_documents": len(entries),
                        "elapsed_seconds": round(elapsed, 1),
                    }
                    (output / "progress.json").write_text(json.dumps(progress) + "\n")
                    print(
                        f"Indexed {position + 1:,}/{len(entries):,} ({(position + 1) / len(entries):.1%}), {elapsed:.1f}s",
                        flush=True,
                    )
                    last = time.perf_counter()
        print(
            "All source documents processed; merging index and loading term statistics...",
            flush=True,
        )

    build_started = time.perf_counter()
    index = CorpusIndex(
        index_path,
        documents(),
        fingerprint,
        args.chunk_chars,
        index_workers=args.index_workers,
        source_dir=source,
        chunk_policy=args.chunk_policy,
        tokenizer=args.tokenizer,
    )
    build_seconds = time.perf_counter() - build_started
    try:
        if not indexed_source_ids:
            indexed_source_ids = {
                row[0] for row in index.db.execute("SELECT DISTINCT source_id FROM chunks")
            }
        print("Verifying SQLite and full-text index integrity...", flush=True)
        integrity = index.db.execute("PRAGMA integrity_check").fetchall()
        if [row[0] for row in integrity] != ["ok"]:
            raise ValueError([tuple(row) for row in integrity])
        with index.db:
            index.db.execute("INSERT INTO chunk_fts(chunk_fts) VALUES('integrity-check')")
        questions = read_jsonl(args.dataset_dir / "questions.jsonl")
        gold_ids = {doc_id for q in questions for doc_id in q["expected_doc_ids"]}
        missing = sorted(gold_ids - indexed_source_ids)
        max_chunk_chars = index.db.execute(
            "SELECT MAX(characters) FROM chunks"
        ).fetchone()[0]
        if missing:
            raise ValueError(f"Missing sources: {missing}")
        result = {
            **config,
            "status": "complete",
            "indexed_documents": index.document_count,
            "unique_source_ids": len(indexed_source_ids),
            "index_chunks": index.total,
            "index_signature": index.db.execute("SELECT signature FROM metadata").fetchone()[0],
            "observed_max_chunk_chars": max_chunk_chars,
            "index_bytes": index_path.stat().st_size,
            "build_seconds": round(build_seconds, 2),
            "total_seconds": round(time.perf_counter() - started, 2),
            "sqlite_integrity": "ok",
            "fts_integrity": "ok",
            "evaluation_questions": len(questions),
            "gold_source_ids": len(gold_ids),
            "missing_gold_source_ids": missing,
        }
        # CorpusIndex 跳过「标题+正文」与前面某篇完全相同的文档，source_files 只登记
        # 留下的那些。这里要求：没登记的篇数等于索引少掉的篇数，且每一篇没登记的
        # 文档都与某篇已登记文档的标题和内容 sha256 相同。
        skipped = len(entries) - index.document_count
        kept_ids, kept_documents = set(), set()
        for row in index.db.execute("SELECT document_id,path,sha256 FROM source_files"):
            kept_ids.add(row[0])
            kept_documents.add((split_stem(Path(row[1]))[1].strip(), row[2]))
        dropped = [
            path for position, (path, _dsid, _sha) in enumerate(entries)
            if position + 1 not in kept_ids
        ]
        not_duplicates = [
            str(path.relative_to(source))
            for path in dropped
            if (
                split_stem(path)[1].strip(),
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            not in kept_documents
        ]
        if len(dropped) != skipped or not_duplicates:
            raise ValueError(
                f"Unexpected document deduplication: {index.document_count}/{len(entries)}; "
                f"{len(dropped)} documents not indexed, {len(not_duplicates)} of them are not "
                f"duplicates of an indexed document: {not_duplicates[:5]}"
            )
        result["duplicate_full_documents_skipped"] = skipped
        if content_digest.hexdigest() != hashlib.sha256().hexdigest():
            result["source_content_sha256"] = content_digest.hexdigest()
        (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        (output / "progress.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
    finally:
        index.close()


if __name__ == "__main__":
    main()
