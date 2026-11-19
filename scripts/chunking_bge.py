"""按 BGE WordPiece 分词器的 token 数切块。

每段正文最多 410 个 token；第二段起，段首带上前一段末尾最多 100 个 token 的重叠；
重叠加正文整段最多 510 个 token（BGE 输入上限 512 减去 [CLS] 与 [SEP]）。三个数都
可以由调用方改。

对外接口与 chunking.chunk_document 相同：同样的 `[{heading, spans, content}]`，
所以 sag2.CorpusIndex 的两个调用点不用改形状。

切点与重叠规则：

1. 先按 PRIMARY_DELIMITERS 切；超过正文预算的片段再按 SECONDARY_DELIMITERS 切；
   还超就对字符前缀做二分硬切。链接、公式、行内代码是受保护区间，不从中间切开。
2. 把片段贪心装进一段，装不下就起新的一段，每段正文 ≤ body_tokens。
3. 第二段起，在前一段正文的末尾取最长后缀作为重叠：后缀 ≤ overlap_tokens，
   且后缀加正文 ≤ content_tokens。

重叠和正文之间不插分隔符，每段 content 是原文的一个连续切片，恒等于
source_content(source, spans)；文件入库模式和 chunks.characters 依赖这个等式。
token 预算是对实际 content 数的。

headings 一律是空串：这个切法只处理纯文本语料（JSON 的 title/text），markdown 的
标题层级交给 chunking.py 的默认切法。
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path

CHUNK_POLICY = "bge-tokens-v1"
# 正文 410、重叠 100、重叠加正文整段 510；510 = BGE 输入上限 512 - [CLS] - [SEP]。
DEFAULT_BODY_TOKENS = 410
DEFAULT_OVERLAP_TOKENS = 100
DEFAULT_CONTENT_TOKENS = 510

VOCAB_ENV = "SAG_BGE_VOCAB"
DEFAULT_VOCAB_PATH = Path(__file__).resolve().parent / "assets" / "bge-large-en-v1.5-vocab.txt"

PRIMARY_DELIMITERS = ("\r\n\r\n", "\n\n", "\r\n", "\n", "\r", "。", "！", "？", "!", "?", ". ")
SECONDARY_DELIMITERS = ("，", ",", "、", "；", ";")
LINK_PATTERN = re.compile(r"\[[^\]\n]*\]\([^)\n]*\)")
AUTOLINK_PATTERN = re.compile(r"<(?:https?://|mailto:)[^>\n]+>")
BLOCK_DOLLAR_MATH_PATTERN = re.compile(r"\$\$[\s\S]*?\$\$")
BLOCK_BRACKET_MATH_PATTERN = re.compile(r"\\\[[\s\S]*?\\\]")
LATEX_ENV_MATH_PATTERN = re.compile(
    r"\\begin\{(equation\*?|align\*?|gather\*?|multline\*?)\}[\s\S]*?\\end\{\1\}"
)
INLINE_PAREN_MATH_PATTERN = re.compile(r"\\\([^\n]*?\\\)")
MAX_INLINE_PROTECTED_LEN = 200
MARKDOWN_SUFFIXES = {".md", ".markdown"}


class TokenCounter:
    """BERT WordPiece 计数，只读 vocab.txt，与 bge 服务端的 /tokenize 同源。

    bge-large-en-v1.5 的词表里只有 244 个单汉字，中文正文绝大部分走 [UNK]。
    WordPiece 对中日韩字符逐字切，命中与否都记 1 个 token，所以对中文这个预算
    等价于「数汉字个数」。这里只用它数 token，不依赖它的中文分词能力。
    """

    _cache: dict[str, object] = {}
    _lock = threading.Lock()

    def __init__(self, vocab_path: str | Path | None = None):
        self.vocab_path = self.resolve_vocab_path(vocab_path)
        self.tokenizer = self._load(self.vocab_path)

    @staticmethod
    def resolve_vocab_path(vocab_path: str | Path | None = None) -> Path:
        if vocab_path is not None:
            return Path(vocab_path).expanduser().resolve()
        value = os.getenv(VOCAB_ENV)
        if value:
            return Path(value).expanduser().resolve()
        return DEFAULT_VOCAB_PATH

    @classmethod
    def _load(cls, vocab_path: Path):
        key = str(vocab_path)
        with cls._lock:
            if key in cls._cache:
                return cls._cache[key]
            if not vocab_path.exists():
                raise FileNotFoundError(
                    f"BGE 词表不存在: {vocab_path}；放一份 vocab.txt 到该路径，"
                    f"或用环境变量 {VOCAB_ENV} 指到别处"
                )
            try:
                from tokenizers import BertWordPieceTokenizer
            except ImportError as error:
                raise ImportError(
                    "按 BGE token 数切块需要 tokenizers 包，先装它："
                    "uv sync --extra bge（或 uv pip install 'tokenizers>=0.20'）"
                ) from error
            tokenizer = BertWordPieceTokenizer(str(vocab_path), lowercase=True, strip_accents=True)
            tokenizer.add_special_tokens(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])
            cls._cache[key] = tokenizer
            return tokenizer

    def count(self, text: str) -> int:
        """add_special_tokens=False：bge 服务端只在显式要求时才加 [CLS]/[SEP]。"""
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def _inline_code_spans(text: str) -> list[tuple[int, int]]:
    spans, index = [], 0
    while index < len(text):
        if text[index] != "`":
            index += 1
            continue
        ticks = 1
        while index + ticks < len(text) and text[index + ticks] == "`":
            ticks += 1
        fence = "`" * ticks
        closing = text.find(fence, index + ticks)
        if closing == -1:
            index += ticks
            continue
        if "\n" in text[index + ticks : closing] or closing - index > MAX_INLINE_PROTECTED_LEN:
            index += ticks
            continue
        spans.append((index, closing + ticks))
        index = closing + ticks
    return spans


def _inline_dollar_math_spans(text: str) -> list[tuple[int, int]]:
    spans, index = [], 0
    while index < len(text):
        if text[index] != "$":
            index += 1
            continue
        if (index > 0 and text[index - 1] == "\\") or (
            index + 1 < len(text) and text[index + 1] == "$"
        ):
            index += 1
            continue
        end, closed = index + 1, False
        while end < len(text):
            if text[end] == "\n":
                break
            if (
                text[end] == "$"
                and text[end - 1] != "\\"
                and not (end + 1 < len(text) and text[end + 1] == "$")
            ):
                if end - index <= MAX_INLINE_PROTECTED_LEN:
                    spans.append((index, end + 1))
                index, closed = end + 1, True
                break
            end += 1
        if not closed:
            index += 1
    return spans


def protected_spans(text: str) -> list[tuple[int, int]]:
    """链接、公式、行内代码这些不该从中间切开的区间。

    统一受 MAX_INLINE_PROTECTED_LEN 约束：跨度过长的更可能是正文里落单的
    `$`/反引号被误配对，真当成不可切分会让整段突破正文预算。
    """
    spans: list[tuple[int, int]] = []
    for pattern in (
        LINK_PATTERN,
        AUTOLINK_PATTERN,
        BLOCK_DOLLAR_MATH_PATTERN,
        BLOCK_BRACKET_MATH_PATTERN,
        LATEX_ENV_MATH_PATTERN,
        INLINE_PAREN_MATH_PATTERN,
    ):
        spans.extend(
            (match.start(), match.end())
            for match in pattern.finditer(text)
            if match.end() - match.start() <= MAX_INLINE_PROTECTED_LEN
        )
    spans.extend(_inline_code_spans(text))
    spans.extend(_inline_dollar_math_spans(text))
    return [
        (start, end)
        for start, end in _merge_spans(spans)
        if end - start <= MAX_INLINE_PROTECTED_LEN
    ]


def _is_ordered_list_marker(text: str, dot_position: int) -> bool:
    """`1. ` 这种有序列表序号里的 '. ' 不当分隔符。"""
    if dot_position == 0:
        return False
    window_start = max(0, dot_position - 16)
    newline = text.rfind("\n", window_start, dot_position)
    if newline != -1:
        line_start = newline + 1
    elif dot_position <= 16:
        line_start = 0
    else:
        return False
    segment = text[line_start:dot_position]
    stripped = segment.lstrip(" \t")
    return bool(stripped) and stripped.isdigit() and len(segment) - len(stripped) <= 4


def split_sections(text: str, budget: int, counter: TokenCounter) -> list[tuple[int, int]]:
    """把 text 切成首尾相接、各自 ≤ budget 个 token 的片段，返回 (start, end) 列表。"""
    if not text:
        return []
    spans = protected_spans(text)
    pieces = _split_by_delimiters(text, 0, len(text), PRIMARY_DELIMITERS, spans)
    sections: list[tuple[int, int]] = []
    for start, end in pieces:
        if counter.count(text[start:end]) <= budget:
            sections.append((start, end))
            continue
        second = _split_by_delimiters(text, start, end, SECONDARY_DELIMITERS, spans)
        if len(second) <= 1:
            sections.extend(_force_split(text, start, end, budget, counter, spans))
            continue
        for inner_start, inner_end in second:
            if counter.count(text[inner_start:inner_end]) <= budget:
                sections.append((inner_start, inner_end))
            else:
                sections.extend(_force_split(text, inner_start, inner_end, budget, counter, spans))
    return sections


def _split_by_delimiters(
    text: str,
    begin: int,
    finish: int,
    delimiters: tuple[str, ...],
    spans: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    pieces: list[tuple[int, int]] = []
    start, index = begin, begin
    while index < finish:
        inside = next((end for s, end in spans if s <= index < end), None)
        if inside is not None:
            index = min(inside, finish)
            continue
        next_span_start = next((s for s, _ in spans if s > index), finish + 1)
        matched = None
        for delimiter in delimiters:
            if not text.startswith(delimiter, index) or index + len(delimiter) > finish:
                continue
            if index + len(delimiter) > next_span_start:
                continue
            if delimiter == ". " and _is_ordered_list_marker(text, index):
                continue
            matched = delimiter
            break
        if matched:
            end = index + len(matched)
            pieces.append((start, end))
            start = index = end
        else:
            index += 1
    if start < finish:
        pieces.append((start, finish))
    if not pieces:
        return [(begin, finish)]
    # 只有空白的片段并进邻居：片段必须首尾相接、完整覆盖 [begin, finish)。
    merged: list[tuple[int, int]] = []
    leading: int | None = None
    for start, end in pieces:
        if not text[start:end].strip():
            if merged:
                merged[-1] = (merged[-1][0], end)
            elif leading is None:
                leading = start
            continue
        if leading is not None:
            start, leading = leading, None
        merged.append((start, end))
    if leading is not None:
        merged.append((leading, pieces[-1][1]))
    return merged


def _force_split(
    text: str,
    begin: int,
    finish: int,
    budget: int,
    counter: TokenCounter,
    spans: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """二分字符前缀找切点；切点落在受保护区间里就让整段进下一片。"""
    pieces: list[tuple[int, int]] = []
    position = begin
    while position < finish:
        if counter.count(text[position:finish]) <= budget:
            pieces.append((position, finish))
            break
        low, high, best = 1, finish - position, 0
        while low <= high:
            middle = (low + high) // 2
            if counter.count(text[position : position + middle]) <= budget:
                best, low = middle, middle + 1
            else:
                high = middle - 1
        if best <= 0:
            raise ValueError(
                f"单个 token 就超过正文预算 {budget}，切不出来：{text[position : position + 20]!r}"
            )
        cut = position + best
        for span_start, span_end in spans:
            if span_start < cut < span_end:
                cut = span_start if span_start > position else span_end
                break
        cut = min(max(cut, position + 1), finish)
        pieces.append((position, cut))
        position = cut
    return pieces


def chunk_document(
    source: str,
    target: int = DEFAULT_BODY_TOKENS,
    path: str | Path | None = None,
    *,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    content_tokens: int = DEFAULT_CONTENT_TOKENS,
    vocab_path: str | Path | None = None,
) -> list[dict]:
    """返回 [{heading, spans, content}]，与 chunking.chunk_document 同形。"""
    if target < 1:
        raise ValueError("body token budget must be at least 1")
    if overlap_tokens < 0:
        raise ValueError("overlap token budget must not be negative")
    if overlap_tokens >= target:
        raise ValueError("overlap token budget must be smaller than the body budget")
    if content_tokens < target:
        raise ValueError("content token budget must be at least the body budget")
    if path is not None and Path(path).suffix.lower() in MARKDOWN_SUFFIXES:
        raise ValueError(
            f"{CHUNK_POLICY} 只切纯文本，不解析 markdown 标题层级；markdown 请用默认切法"
        )
    if not source.strip():
        return []

    counter = TokenCounter(vocab_path)
    sections = split_sections(source, target, counter)
    bodies: list[tuple[int, int]] = []
    for start, end in sections:
        if bodies and counter.count(source[bodies[-1][0] : end]) <= target:
            bodies[-1] = (bodies[-1][0], end)
        else:
            bodies.append((start, end))

    chunks: list[dict] = []
    for position, (start, end) in enumerate(bodies):
        begin = start
        if position and overlap_tokens:
            begin = _overlap_start(source, bodies[position - 1], (start, end), counter,
                                   overlap_tokens, content_tokens)
        chunks.append({"heading": "", "spans": [(begin, end)], "content": source[begin:end]})
    return chunks


def _overlap_start(
    source: str,
    previous: tuple[int, int],
    body: tuple[int, int],
    counter: TokenCounter,
    overlap_tokens: int,
    content_tokens: int,
) -> int:
    """前一段正文里取最长后缀，满足后缀 ≤ overlap_tokens 且整段 ≤ content_tokens。"""
    previous_start, previous_end = previous
    start, end = body
    low, high, best = 0, previous_end - previous_start, 0
    while low <= high:
        length = (low + high) // 2
        suffix_start = previous_end - length
        suffix_ok = counter.count(source[suffix_start:previous_end]) <= overlap_tokens
        content_ok = counter.count(source[suffix_start:end]) <= content_tokens
        if suffix_ok and content_ok:
            best, low = length, length + 1
        else:
            high = length - 1
    return previous_end - best if best else start
