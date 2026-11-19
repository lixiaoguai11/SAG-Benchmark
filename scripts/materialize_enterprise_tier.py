#!/usr/bin/env python3
"""
把 HuggingFace 数据集 XiaoGuaiLi/ERrag-Corpus-growth 里某一档的 corpus.parquet 展开成
build_enterprise_index.py 能直接读的目录。

用法示例：
    python scripts/materialize_enterprise_tier.py --parquet <该档>/corpus.parquet \\
        --questions <数据集根目录>/questions.jsonl --out-dir <目录>

corpus.parquet 的列：position、dsid、title、filename、text、sha256，行按 position 排好。

写出：
  - <out-dir>/documents/<filename>：内容是 text 的 UTF-8 字节；
  - <out-dir>/documents.jsonl：每行 {"dsid","path","sha256"}，path 就是 filename，行的顺序
    与 parquet 相同；
  - <out-dir>/questions.jsonl：--questions 的原样副本。

先把 parquet 从头到尾读一遍，逐行检查：text 不是空值（null；空字符串可以）；text 的
sha256 等于 sha256 列；filename 不含路径分隔符，且以「<dsid>__」开头；dsid 与 filename
都不重复；position 逐行递增。任何一项不满足就报错退出，这时不写任何文件。全部通过后
再读第二遍写文件。

读 parquet 需要 pyarrow（uv sync --extra parquet）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Sequence

COLUMNS = ("position", "dsid", "filename", "text", "sha256")
BATCH_ROWS = 1000


def open_parquet(path: Path):
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise RuntimeError("读 parquet 需要 pyarrow：先运行 uv sync --extra parquet") from error
    return parquet.ParquetFile(path)


def validate(table) -> None:
    """读一遍全部行并逐行检查，不写文件。有一行不满足就报错。"""
    dsids: set[str] = set()
    filenames: set[str] = set()
    previous_position = None
    for batch in table.iter_batches(batch_size=BATCH_ROWS, columns=list(COLUMNS)):
        for row in batch.to_pylist():
            dsid, filename, position = row["dsid"], row["filename"], row["position"]
            if previous_position is not None and position <= previous_position:
                raise ValueError(
                    f"position 没有逐行递增：{previous_position} 之后是 {position}（{dsid}）"
                )
            previous_position = position
            if not filename or "/" in filename or "\\" in filename or filename in (".", ".."):
                raise ValueError(f"filename 不是单个文件名：{filename!r}（{dsid}）")
            if not dsid or not filename.startswith(f"{dsid}__"):
                raise ValueError(f"filename 不以「{dsid}__」开头：{filename!r}")
            if dsid in dsids:
                raise ValueError(f"dsid 重复：{dsid}")
            if filename in filenames:
                raise ValueError(f"filename 重复：{filename}")
            if row["text"] is None:
                raise ValueError(f"{dsid} 的 text 是空值（null），无法写出文档")
            digest = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
            if digest != row["sha256"]:
                raise ValueError(
                    f"{dsid} 的 text 的 sha256 是 {digest}，与 sha256 列的 {row['sha256']} 不符"
                )
            dsids.add(dsid)
            filenames.add(filename)


def materialize(parquet_path: Path, questions_path: Path, out_dir: Path) -> int:
    """展开一档语料，返回写出的文档数。"""
    parquet_path, questions_path, out_dir = Path(parquet_path), Path(questions_path), Path(out_dir)
    if not questions_path.is_file():
        raise FileNotFoundError(f"找不到题目文件：{questions_path}")
    table = open_parquet(parquet_path)
    missing = [name for name in COLUMNS if name not in table.schema_arrow.names]
    if missing:
        raise ValueError(f"{parquet_path} 缺少列：{', '.join(missing)}")
    validate(table)
    documents = out_dir / "documents"
    documents.mkdir(parents=True, exist_ok=True)
    count = 0
    with (out_dir / "documents.jsonl").open("w", encoding="utf-8") as manifest:
        for batch in table.iter_batches(batch_size=BATCH_ROWS, columns=list(COLUMNS)):
            for row in batch.to_pylist():
                (documents / row["filename"]).write_bytes(row["text"].encode("utf-8"))
                manifest.write(
                    json.dumps(
                        {"dsid": row["dsid"], "path": row["filename"], "sha256": row["sha256"]},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                count += 1
    target = out_dir / "questions.jsonl"
    if questions_path.resolve() != target.resolve():
        shutil.copyfile(questions_path, target)
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "把 XiaoGuaiLi/ERrag-Corpus-growth 某一档的 corpus.parquet 展开成 "
            "build_enterprise_index.py 需要的目录（documents/、documents.jsonl、questions.jsonl）。"
        ),
    )
    parser.add_argument("--parquet", type=Path, required=True, help="该档的 corpus.parquet")
    parser.add_argument(
        "--questions", type=Path, required=True, help="数据集根目录的 questions.jsonl"
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="输出目录，不存在时新建")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        count = materialize(args.parquet, args.questions, args.out_dir)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        parser.exit(1, f"错误：{error}\n")
    print(f"写出 {count} 篇文档到 {args.out_dir / 'documents'}")
    print(f"写出 {args.out_dir / 'documents.jsonl'} 与 {args.out_dir / 'questions.jsonl'}")
    print("下一步建索引：")
    print(
        f"  python scripts/build_enterprise_index.py --dataset-dir {args.out_dir} "
        f"--documents-jsonl {args.out_dir / 'documents.jsonl'} "
        "--index-path <索引文件.sqlite> --output-dir <索引输出目录>"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
