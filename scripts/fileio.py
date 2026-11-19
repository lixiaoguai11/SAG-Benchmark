"""Shared JSON/JSONL I/O helpers.

Callers import this the same way they import other local modules
(``sys.path`` already contains ``scripts/`` when a script is run directly).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable


def compact_json(value: Any) -> str:
    """Serialize with no spaces and no ASCII escaping."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    """One JSON object per physical line, matching ``for line in open(path)``.

    Splitting on ``"\\n"`` rather than ``str.splitlines()`` keeps U+2028 and the
    other separators ``splitlines`` treats as line breaks inside string values.
    """
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [json.loads(line) for line in lines]


def write_json(
    path: Path,
    value: Any,
    *,
    indent: int | None = 2,
    trailing_newline: bool = False,
    fsync: bool = False,
    make_parents: bool = True,
) -> None:
    """Write JSON through a sibling temp file then replace the target.

    ``indent=None`` writes compact output (same bytes as ``compact_json``).
    Every default preserves the behaviour of the helper it replaces; call sites
    pass the flags their old helper used.
    """
    if make_parents:
        path.parent.mkdir(parents=True, exist_ok=True)
    if indent is None:
        text = compact_json(value)
    else:
        text = json.dumps(value, ensure_ascii=False, indent=indent)
    if trailing_newline:
        text += "\n"
    temporary = path.with_name(path.name + ".tmp")
    if fsync:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
    else:
        temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: Iterable[Any], *, make_parents: bool = True) -> None:
    if make_parents:
        path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(compact_json(row) + "\n" for row in rows)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
