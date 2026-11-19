"""Boundary chunker registered as the ``legacy-boundaries-v0`` chunk policy.

Cuts each chunk at the boundary nearest the target length (``--chunk-chars``,
default ``DEFAULT_CHUNK_CHARS``), trying paragraph breaks first, then sentence
punctuation, then whitespace; a boundary is only accepted between 80% and 120%
of the target, so no chunk is longer than 120% of it. Returns the same chunk
dicts as ``chunking.chunk_document`` so the file-backed index can store spans.

This is the policy used to reproduce the EnterpriseRAG-Bench table in the README.
"""

import re

from chunking import DEFAULT_CHUNK_CHARS, source_content

CHUNK_POLICY = "legacy-boundaries-v0"

PARAGRAPHS = re.compile(r"\n\s*\n")
CHUNK_BOUNDARIES = (
    PARAGRAPHS,
    re.compile(r"[.!?。！？；;](?:\s+|(?=[^\x00-\x7f]))|\n+"),
    re.compile(r"\s+"),
)


def _normalize(source):
    """Return LF text and, for each normalized char, its index in `source`."""
    chars, origin = [], []
    i, size = 0, len(source)
    while i < size:
        if source[i] == "\r":
            chars.append("\n")
            origin.append(i)
            i += 2 if i + 1 < size and source[i + 1] == "\n" else 1
        else:
            chars.append(source[i])
            origin.append(i)
            i += 1
    return "".join(chars), origin


def chunk_document(source, target=DEFAULT_CHUNK_CHARS, path=None, **options):
    """Split by paragraph/sentence boundaries near `target`; never past 120%."""
    if target < 2:
        raise ValueError("Chunk target must be at least two characters")
    text, origin = _normalize(source)

    paragraphs, last = [], 0
    for match in PARAGRAPHS.finditer(text):
        paragraphs.append((last, match.start()))
        last = match.end()
    paragraphs.append((last, len(text)))

    # Virtual text joins paragraphs with "\n\n". A fabricated newline carries no
    # source position; it is skipped when the chunk is mapped back to spans.
    pieces, positions = [], []
    for position, (start, end) in enumerate(paragraphs):
        if position:
            pieces.append("\n\n")
            positions.extend([None, None])
        pieces.append(text[start:end])
        positions.extend(origin[start:end])
    virtual = "".join(pieces)

    maximum = target * 6 // 5
    minimum = target * 4 // 5
    groups, start = [], 0
    while len(virtual) - start > maximum:
        window = virtual[start : start + maximum]
        end = target
        for pattern in CHUNK_BOUNDARIES:
            boundaries = [
                match.end() for match in pattern.finditer(window) if match.end() >= minimum
            ]
            if boundaries:
                end = min(boundaries, key=lambda value: abs(value - target))
                break
        groups.append((start, start + end))
        start += end
    groups.append((start, len(virtual)))

    chunks = []
    for begin, finish in groups:
        real = [value for value in positions[begin:finish] if value is not None]
        if not real:
            continue
        left, right = real[0], real[-1] + 1
        if right <= left:
            continue
        spans = [(left, right)]
        chunks.append(
            {"heading": "", "spans": spans, "content": source_content(source, spans)}
        )
    return chunks
