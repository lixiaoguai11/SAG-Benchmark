"""Materialize per-tier document manifests from the paper's frozen EnterpriseRAG ladder.

Reads the frozen split files in ``datasets_enterprise_frozen/`` (downloaded from the
companion repo of arXiv 2607.26497) and writes, for each of the 28 tiers, an ordered
``output/enterprise/tiers/<N>/documents.jsonl`` manifest. The builder
(``build_enterprise_index.py --documents-jsonl``) consumes exactly these rows, so a
tier index can only ever contain the listed documents.

Checks performed before writing anything:

- sha256 of the three frozen split files (tier_sizes.json, bedrock_dsids.txt,
  ocean_order.txt.gz) -- mismatch means the frozen inputs changed;
- ladder rules: bedrock has 1,144 sorted unique ids (including the 2 scaffold ids),
  ocean has 510,815 unique ids disjoint from bedrock, and tier N ids are
  ``bedrock + ocean[:N-1144]``;
- for every tier, the ordered-id hash and the set hash must equal the paper's
  ``reference_checks.json`` entries (order hash = sha256 of LF-joined ids in order;
  set hash = sha256 of LF-joined sorted ids);
- every non-scaffold dsid must resolve to exactly one local ``<dsid>__<slug>.txt``
  under ``<dataset-dir>/documents``. The local sha256 of every corpus file is
  computed once (cached in ``<output-dir>/local_content_hashes.json``) so reruns
  do not re-read 14 GB of text; the builder independently records each row's
  sha256 into ``source_content_sha256`` at index time. Four dsids exist as two
  local files each; which file the frozen ladder means is recorded in
  ``LADDER_FILE`` below (gold doc of qst_0413 resolved against its gold answer;
  the other three are background-only and take the larger of the two);
- the two scaffold ids must resolve to files under ``scaffolds/`` next to
  ``documents/`` (fetched from the paper's HF repo, renamed to
  ``<dsid>__<slug>.txt``; their content must equal the pinned upstream bytes);
- 28 tiers, sizes exactly as published; 500 questions, 470 of them scored (with
  ``expected_doc_ids``); their 742 gold references name 722 distinct dsids, and
  the 722 is what the script checks; every gold dsid present at every tier (they
  all live in bedrock).
"""

import argparse
import gzip
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fileio import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "datasets_enterprise_frozen"

EXPECTED_FILE_SHA256 = {
    "tier_sizes.json": "d3647cdf54d23b9cae7fab311d9f49146f4c2f4e2784b68b1cbdeec4bcc544ec",
    "bedrock_dsids.txt": "c203be6dfe1dd60bb9f0a86a828a0b76786d2dccbb1db413723fffb40b07173c",
    "ocean_order.txt.gz": "8d0f240af16ee362c0c5ac34ae6746967ff2f4d21d85c59463400ae18863a1d7",
}
SCAFFOLD_IDS = ("__scaffold_company_overview", "__scaffold_initiatives")
BEDROCK_SIZE = 1144
SCAFFOLD_SLUGS = {
    "__scaffold_company_overview": "company-overview",
    "__scaffold_initiatives": "initiatives",
}
# Pinned in datasets_enterprise_frozen/benchmark_source.json (upstream onyx-dot-app
# commit d36685e): byte size and sha256 of the two scaffold documents.
SCAFFOLD_SHA256 = {
    "__scaffold_company_overview": "a889c45be24c8075c605e83771e704a437ccf60b33d4841f1dec7185333168d2",
    "__scaffold_initiatives": "b65f6fdc8956accb7266cfc7c2b2f72897bcb0995843e40bdc38d09c43199625",
}
# 4 dsids exist as two local files each; the frozen ladder records dsids only, so
# the file it means is pinned here by slug. dsid_6df52f... is the gold doc of
# qst_0413 and must be the 72h-window version (the archived-volumes file says 5
# business days, contradicting the gold answer). The other three are background
# (no gold reference); we take the larger file.
LADDER_FILE = {
    "dsid_6df52fdb96ae4edcb76464738bca3340": "Cleanup-stale-test-instances-and-grant-access-for-infra-eco-team",
    "dsid_8a0c5430bac64f8da21c2cee5a7f4df5": "Signal-Peak-Logistics-—-Account-Brief-(Renewal-+-Expansion)-—-2026-03-18",
    "dsid_f292876dbb47462d85997383af306490": "SDK-docs-triage:-quick-wins-sprint-plan-(streaming-tutorial-+-payments-demo-+-docs-lint-CI)",
    "dsid_feb1e9063ebb4947bb4f935393c01f0f": "Incident-Review:-API-Gateway-5xx-Surge-During-Autoscaler-Warmup-(2026-03-10,-us-east-1)",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_ladder(frozen_dir):
    sizes = json.loads((frozen_dir / "tier_sizes.json").read_text())
    bedrock = (frozen_dir / "bedrock_dsids.txt").read_text().split()
    with gzip.open(frozen_dir / "ocean_order.txt.gz", "rt") as file:
        ocean = file.read().split()
    return sizes, bedrock, ocean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=os.environ.get("SAG_ENTERPRISE_DIR") or None,
        help="Downloaded EnterpriseRAG-Bench directory (default: $SAG_ENTERPRISE_DIR)",
    )
    parser.add_argument("--frozen-dir", type=Path, default=FROZEN)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/enterprise/tiers")
    parser.add_argument(
        "--tier",
        type=int,
        action="append",
        default=None,
        help="Only write these tier sizes (default: all 28)",
    )
    args = parser.parse_args()
    if args.dataset_dir is None:
        parser.error(
            "pass --dataset-dir or set SAG_ENTERPRISE_DIR to the downloaded "
            "EnterpriseRAG-Bench directory"
        )

    frozen = args.frozen_dir
    for name, expected in EXPECTED_FILE_SHA256.items():
        actual = sha256_file(frozen / name)
        if actual != expected:
            raise ValueError(f"{name}: sha256 {actual} != expected {expected}")
    print("Frozen split files: sha256 ok", flush=True)

    sizes, bedrock, ocean = load_ladder(frozen)
    if len(bedrock) != BEDROCK_SIZE:
        raise ValueError(f"bedrock has {len(bedrock)} ids, expected {BEDROCK_SIZE}")
    if bedrock != sorted(bedrock):
        raise ValueError("bedrock ids are not sorted")
    if len(set(bedrock)) != len(bedrock):
        raise ValueError("bedrock ids are not unique")
    if len(ocean) != 510815:
        raise ValueError(f"ocean has {len(ocean)} ids, expected 510815")
    if len(set(ocean)) != len(ocean):
        raise ValueError("ocean ids are not unique")
    if set(bedrock) & set(ocean):
        raise ValueError("bedrock and ocean overlap")
    missing_scaffolds = [sid for sid in SCAFFOLD_IDS if sid not in bedrock]
    if missing_scaffolds:
        raise ValueError(f"scaffold ids missing from bedrock: {missing_scaffolds}")
    if len(sizes) != 28 or sizes[0] != BEDROCK_SIZE or sizes != sorted(sizes):
        raise ValueError(f"unexpected tier sizes: {sizes}")

    reference = {row["N_docs"]: row for row in json.loads((frozen / "reference_checks.json").read_text())}
    if sorted(reference) != sizes:
        raise ValueError("reference_checks.json tiers do not match tier_sizes.json")

    documents_dir = args.dataset_dir / "documents"
    scaffolds_dir = args.dataset_dir / "scaffolds"

    # 本地内容哈希缓存：每个语料文件只读一遍，缓存放输出目录而不是冻结
    # 输入目录（冻结目录保持上游文件原样）。上游只发布 dsid 序列，不发布
    # 逐文件哈希，所以「本地文件内容」的锚点就是这份缓存；索引构建时
    # build_enterprise_index.py 会再对每个文件算一次并写进
    # source_content_sha256，两处独立，互相对得上。
    hash_cache_path = args.output_dir / "local_content_hashes.json"
    file_hashes = {}
    if hash_cache_path.is_file():
        file_hashes = json.loads(hash_cache_path.read_text())
        print(f"Local content hashes: {len(file_hashes):,} cached", flush=True)
    scaffold_hashes = {sid: file_hashes.pop(sid, None) for sid in SCAFFOLD_IDS}
    to_hash = [p for p in documents_dir.iterdir() if p.suffix == ".txt" and p.name not in file_hashes]
    if to_hash:
        print(f"Hashing {len(to_hash):,} corpus files once", flush=True)
        with ThreadPoolExecutor(max_workers=16) as pool:
            for offset, (path, digest) in enumerate(
                zip(to_hash, pool.map(sha256_file, to_hash, chunksize=256))
            ):
                file_hashes[path.name] = digest
                if (offset + 1) % 50000 == 0:
                    print(f"hashed {offset + 1:,}/{len(to_hash):,} corpus files", flush=True)
        payload = {**file_hashes, **{k: v for k, v in scaffold_hashes.items() if v is not None}}
        hash_cache_path.parent.mkdir(parents=True, exist_ok=True)
        hash_cache_path.write_text(json.dumps(payload, sort_keys=True) + "\n")
        print(f"Local content hashes cached: {len(file_hashes):,} -> {hash_cache_path}", flush=True)

    # dsid -> 本地文件列表，一次 iterdir 全量分组。不能逐 dsid 调
    # documents_dir.glob(f"{dsid}__*.txt")：每次 glob 都要扫一遍 51 万项的
    # 目录，51 万个 dsid 就是平方级的目录扫描。
    by_dsid = {}
    for entry in documents_dir.iterdir():
        if entry.suffix == ".txt":
            by_dsid.setdefault(entry.name.split("__", 1)[0], []).append(entry)

    def local_row(dsid):
        if dsid in SCAFFOLD_IDS:
            name = f"{dsid}__{SCAFFOLD_SLUGS[dsid]}.txt"
            path = scaffolds_dir / name
            if not path.is_file():
                raise ValueError(f"{dsid}: scaffold file missing: {path}")
            digest = sha256_file(path)
            if digest != SCAFFOLD_SHA256[dsid]:
                raise ValueError(f"{dsid}: scaffold sha256 {digest} != pinned {SCAFFOLD_SHA256[dsid]}")
            rel = f"../scaffolds/{name}"
        else:
            matches = by_dsid.get(dsid, [])
            if len(matches) > 1:
                slug = LADDER_FILE.get(dsid)
                if slug is None:
                    raise ValueError(f"{dsid}: {len(matches)} local files, none pinned in LADDER_FILE")
                matches = [m for m in matches if m.stem == f"{dsid}__{slug}"]
            if len(matches) != 1:
                raise ValueError(f"{dsid}: expected 1 local file, found {len(matches)}")
            path = matches[0]
            rel = path.name
            digest = file_hashes.get(path.name)
            if digest is None:
                digest = sha256_file(path)
        return {"dsid": dsid, "path": rel, "sha256": digest}

    wanted = set(args.tier) if args.tier else set(sizes)
    unknown = wanted - set(sizes)
    if unknown:
        parser.error(f"unknown tier sizes: {sorted(unknown)}")

    questions = read_jsonl(args.dataset_dir / "questions.jsonl")
    gold_ids = {doc_id for q in questions for doc_id in q["expected_doc_ids"]}
    scored = [q for q in questions if q["expected_doc_ids"]]
    if len(questions) != 500 or len(scored) != 470 or len(gold_ids) != 722:
        raise ValueError(
            f"unexpected question set: {len(questions)} questions, "
            f"{len(scored)} scored, {len(gold_ids)} unique gold ids"
        )

    bedrock_rows = {}
    for dsid in bedrock:
        bedrock_rows[dsid] = local_row(dsid)
    print(f"Bedrock resolved: {len(bedrock_rows):,} documents (incl. 2 scaffolds)", flush=True)

    # 已有清单的 tier 不重写。
    have = {s for s in wanted if (args.output_dir / str(s) / "documents.jsonl").is_file()}
    if have:
        print(f"tier manifests already present, skipping: {sorted(have)}", flush=True)
        wanted -= have
    ocean_start = min((size - BEDROCK_SIZE for size in wanted), default=len(ocean))
    ocean_rows = {}
    for offset, dsid in enumerate(ocean):
        ocean_rows[dsid] = local_row(dsid)
        if offset >= ocean_start and (offset + 1) % 25000 == 0:
            print(f"resolved {offset + 1:,}/{len(ocean):,} ocean documents", flush=True)
    print(f"Ocean resolved: {len(ocean_rows):,} documents", flush=True)

    for size in sizes:
        ids = bedrock + ocean[: size - BEDROCK_SIZE]
        row = reference[size]
        order_hash = hashlib.sha256(("\n".join(ids)).encode()).hexdigest()
        if order_hash != row["order_sha256"]:
            raise ValueError(f"tier {size}: order hash {order_hash} != reference {row['order_sha256']}")
        set_hash = hashlib.sha256(("\n".join(sorted(ids))).encode()).hexdigest()
        if set_hash != row["set_sha256"]:
            raise ValueError(f"tier {size}: set hash {set_hash} != reference {row['set_sha256']}")
        missing_gold = sorted(gold_ids - set(ids))
        if missing_gold:
            raise ValueError(f"tier {size}: {len(missing_gold)} gold ids missing")
        if size not in wanted:
            continue
        tier_dir = args.output_dir / str(size)
        tier_dir.mkdir(parents=True, exist_ok=True)
        rows = [bedrock_rows[dsid] if dsid in bedrock_rows else ocean_rows[dsid] for dsid in ids]
        manifest = tier_dir / "documents.jsonl"
        with manifest.open("w") as file:
            for entry in rows:
                file.write(json.dumps(entry, separators=(",", ":")) + "\n")
        meta = {
            "tier_size": size,
            "documents": len(rows),
            "order_sha256": order_hash,
            "set_sha256": set_hash,
            "scored_questions": len(scored),
            "gold_source_ids": len(gold_ids),
        }
        (tier_dir / "tier.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"tier {size}: {len(rows):,} documents -> {manifest}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
